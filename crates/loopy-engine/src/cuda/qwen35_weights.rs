//! GPU weight loader for Qwen3.5 Dense Hybrid / SenseNova-Decision-4B GGUF checkpoints.
//!
//! Reuses `Qwen4Uploader` & `Qwen4MatrixWeight` so `Q8_0`, `Q4_K`, `Q6_K`, `BF16`, `FP8`, `NVFP4`,
//! `F16`, and `F32` linear layers automatically use our fastest packed MMQ / Tensor-Core GEMM
//! kernels, packing `attn_q + attn_k + attn_v` and `ffn_gate + ffn_up` (`[18432, 2560]`) into
//! single matrices so each sublayer quantizes activations ONCE, while uploading the 255-class
//! `cls.output` and 4 `ScalarHead` localization MLPs in exact FP32 on GPU.

use std::sync::Arc;

use loopy_core::Qwen35DecisionConfig;
use loopy_cuda::{CudaBuffer, CudaBufferView, CudaDevice, CudaQuantType};
use loopy_gguf::{GgmlType, GgufFile};

use super::qwen4_weights::{Qwen4MatrixWeight, Qwen4Uploader};
use crate::error::{EngineError, Result};

/// GPU-resident exact FP32 buffers for a `ScalarHead` localization MLP.
#[derive(Clone)]
pub struct Qwen35ScalarHeadGpu {
    pub norm_w: CudaBufferView,
    pub norm_b: CudaBufferView,
    pub in_w: CudaBufferView,
    pub in_b: CudaBufferView,
    pub out_w: CudaBufferView,
}

/// Exact FP32 `ScalarHead` MLP (`LayerNorm(eps=1e-5) -> Linear -> SiLU -> Linear -> Sigmoid`).
#[derive(Clone)]
pub struct Qwen35ScalarHeadWeights {
    pub hidden: usize,
    pub slots: usize,
    pub width: usize,
    pub norm_w: Vec<f32>, // [hidden]
    pub norm_b: Vec<f32>, // [hidden]
    pub in_w: Vec<f32>,   // [width, slots * hidden] row-major
    pub in_b: Vec<f32>,   // [width]
    pub out_w: Vec<f32>,  // [width]
    pub out_b: f32,
    pub gpu: Option<Qwen35ScalarHeadGpu>,
}

impl std::fmt::Debug for Qwen35ScalarHeadWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen35ScalarHeadWeights")
            .field("hidden", &self.hidden)
            .field("slots", &self.slots)
            .field("width", &self.width)
            .field("out_b", &self.out_b)
            .field("has_gpu", &self.gpu.is_some())
            .finish()
    }
}

impl Qwen35ScalarHeadWeights {
    /// Load one `ScalarHead` from GGUF (`{prefix}.{norm,in,out}.{weight,bias}`).
    pub fn load_optional(
        gguf: &GgufFile,
        prefix: &str,
        hidden: usize,
        slots: usize,
    ) -> Result<Option<Self>> {
        let in_name = format!("{prefix}.in.weight");
        let Some(in_info) = gguf.tensor(&in_name) else {
            return Ok(None);
        };
        let expected_in = hidden * slots;
        if in_info.dims.len() < 2 || in_info.dims[0] as usize != expected_in {
            return Err(EngineError::TensorError {
                name: in_name,
                reason: format!("expected dims [{expected_in}, width], got {:?}", in_info.dims),
            });
        }
        let width = in_info.dims[1] as usize;
        let norm_w = gguf.dequantize_tensor(&format!("{prefix}.norm.weight"))?;
        let norm_b = gguf.dequantize_tensor(&format!("{prefix}.norm.bias"))?;
        let in_w = gguf.dequantize_tensor(&in_name)?;
        let in_b = gguf.dequantize_tensor(&format!("{prefix}.in.bias"))?;
        let out_w = gguf.dequantize_tensor(&format!("{prefix}.out.weight"))?;
        let out_b_vec = gguf.dequantize_tensor(&format!("{prefix}.out.bias"))?;

        if norm_w.len() != hidden
            || norm_b.len() != hidden
            || in_w.len() != width * expected_in
            || in_b.len() != width
            || out_w.len() != width
            || out_b_vec.len() != 1
        {
            return Err(EngineError::TensorError {
                name: prefix.to_string(),
                reason: format!(
                    "ScalarHead tensor shape mismatch (hidden={hidden}, slots={slots}, width={width})"
                ),
            });
        }
        Ok(Some(Self {
            hidden,
            slots,
            width,
            norm_w,
            norm_b,
            in_w,
            in_b,
            out_w,
            out_b: out_b_vec[0],
            gpu: None,
        }))
    }

    pub(crate) fn upload_gpu(&mut self, up: &mut Qwen4Uploader, prefix: &str) -> Result<()> {
        self.gpu = Some(Qwen35ScalarHeadGpu {
            norm_w: up.upload_f32_slice(&self.norm_w, &format!("{prefix}.norm.w"))?,
            norm_b: up.upload_f32_slice(&self.norm_b, &format!("{prefix}.norm.b"))?,
            in_w: up.upload_f32_slice(&self.in_w, &format!("{prefix}.in.w"))?,
            in_b: up.upload_f32_slice(&self.in_b, &format!("{prefix}.in.b"))?,
            out_w: up.upload_f32_slice(&self.out_w, &format!("{prefix}.out.w"))?,
        });
        Ok(())
    }

    /// Evaluate exact FP32 `ScalarHead` on `n_rows` hidden vectors (`states.len() == n_rows * hidden`).
    pub fn forward_sigmoid(&self, states: &[f32]) -> Result<Vec<f32>> {
        let n_rows = states.len() / self.hidden;
        if states.len() != n_rows * self.hidden || n_rows == 0 {
            return Err(EngineError::InvalidArgument(format!(
                "ScalarHead expected multiple of hidden={}, got len={}",
                self.hidden,
                states.len()
            )));
        }
        let mut normed = vec![0.0f32; states.len()];
        let inv_h = 1.0f64 / (self.hidden as f64);
        for r in 0..n_rows {
            let row = &states[r * self.hidden..(r + 1) * self.hidden];
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() * inv_h;
            let var = row
                .iter()
                .map(|&v| {
                    let d = (v as f64) - mean;
                    d * d
                })
                .sum::<f64>()
                * inv_h;
            let inv_std = (1.0f64 / (var + 1e-5f64).sqrt()) as f32;
            let mean_f = mean as f32;
            let dst = &mut normed[r * self.hidden..(r + 1) * self.hidden];
            for i in 0..self.hidden {
                dst[i] = (row[i] - mean_f) * inv_std * self.norm_w[i] + self.norm_b[i];
            }
        }

        let in_dim = self.hidden * self.slots;
        let out_count = if self.slots == 1 {
            n_rows
        } else {
            if n_rows != self.slots {
                return Err(EngineError::InvalidArgument(format!(
                    "ScalarHead with slots={} requires {} rows, got {}",
                    self.slots, self.slots, n_rows
                )));
            }
            1
        };

        let mut outputs = Vec::with_capacity(out_count);
        for o in 0..out_count {
            let feat = &normed[o * in_dim..(o + 1) * in_dim];
            let mut acc = self.out_b as f64;
            for j in 0..self.width {
                let w_row = &self.in_w[j * in_dim..(j + 1) * in_dim];
                let mut dot = self.in_b[j] as f64;
                for i in 0..in_dim {
                    dot += (feat[i] as f64) * (w_row[i] as f64);
                }
                let h = dot as f32;
                let silu = h / (1.0f32 + (-h).exp());
                acc += (silu as f64) * (self.out_w[j] as f64);
            }
            let z = acc as f32;
            let sig = if z >= 0.0 {
                1.0f32 / (1.0f32 + (-z).exp())
            } else {
                let ez = z.exp();
                ez / (1.0f32 + ez)
            };
            outputs.push(sig);
        }
        Ok(outputs)
    }
}

pub enum Qwen35GdnQkvGateWeight {
    Fused(Qwen4MatrixWeight),
    Split {
        qkv: Qwen4MatrixWeight,
        gate: Qwen4MatrixWeight,
    },
}

pub enum Qwen35GdnBetaAlphaWeight {
    Fused(Qwen4MatrixWeight),
    Split {
        beta: Qwen4MatrixWeight,
        alpha: Qwen4MatrixWeight,
    },
}

pub struct Qwen35GdnLayerWeights {
    pub qkv_gate: Qwen35GdnQkvGateWeight,
    pub beta_alpha: Qwen35GdnBetaAlphaWeight,
    pub ssm_a: CudaBufferView,       // [h_v] f32
    pub ssm_dt_bias: CudaBufferView, // [h_v] f32
    pub ssm_conv1d: CudaBufferView,  // [conv_ch * conv_kernel] f32
    pub ssm_norm: CudaBufferView,    // [head_v_dim] f32
    pub ssm_out: Qwen4MatrixWeight,  // [hidden, h_v * head_v_dim]
}

pub enum Qwen35FullAttnQkvWeight {
    Packed(Qwen4MatrixWeight),
    Split {
        attn_q: Qwen4MatrixWeight,
        attn_k: Qwen4MatrixWeight,
        attn_v: Qwen4MatrixWeight,
    },
}

pub struct Qwen35FullAttnLayerWeights {
    pub qkv: Qwen35FullAttnQkvWeight,
    pub attn_q_norm: CudaBufferView,    // [head_dim] f32
    pub attn_k_norm: CudaBufferView,    // [head_dim] f32
    pub attn_output: Qwen4MatrixWeight, // [hidden, n_heads * head_dim]
}

pub enum Qwen35AttnKind {
    Gdn(Qwen35GdnLayerWeights),
    FullAttn(Qwen35FullAttnLayerWeights),
}

pub enum Qwen35FfnGateUpWeight {
    Packed(Qwen4MatrixWeight),
    Split {
        ffn_gate: Qwen4MatrixWeight,
        ffn_up: Qwen4MatrixWeight,
    },
}

pub struct Qwen35LayerWeights {
    pub attn_norm: CudaBufferView,      // [hidden] f32
    pub attn: Qwen35AttnKind,
    pub post_attn_norm: CudaBufferView, // [hidden] f32
    pub ffn_gu: Qwen35FfnGateUpWeight,  // Packed [2 * intermediate, hidden] or Split
    pub ffn_down: Qwen4MatrixWeight,    // [hidden, intermediate]
}

pub struct Qwen35DecisionWeights {
    config: Qwen35DecisionConfig,
    device: CudaDevice,
    pub token_embd: Qwen4MatrixWeight,
    pub token_embd_raw: Option<(CudaQuantType, CudaBufferView)>,
    pub layers: Vec<Qwen35LayerWeights>,
    pub output_norm: CudaBufferView, // [hidden] f32
    /// Exact FP32 `[num_classes, hidden]` classifier projection (`cls.output.weight`).
    pub cls_output_f32: Option<Vec<f32>>,
    pub cls_output_gpu: Option<CudaBufferView>,
    pub bbox_head: Option<Qwen35ScalarHeadWeights>,
    pub bbox_quality_head: Option<Qwen35ScalarHeadWeights>,
    pub time_head: Option<Qwen35ScalarHeadWeights>,
    pub time_quality_head: Option<Qwen35ScalarHeadWeights>,
    vram_bytes: u64,
    _owned_bufs: Vec<Arc<CudaBuffer>>,
}

fn ggml_to_cuda_qtype(gt: GgmlType) -> Option<CudaQuantType> {
    CudaQuantType::from_ggml(gt).ok()
}

impl Qwen35DecisionWeights {
    pub fn from_gguf(device: &CudaDevice, gguf: &GgufFile) -> Result<Self> {
        let config = Qwen35DecisionConfig::from_gguf(gguf)?;
        let mut up = Qwen4Uploader::new(device.clone(), gguf)?;

        let d = config.hidden_size;
        let ff = config.intermediate_size;
        let h_k = config.ssm_group_count;
        let h_v = config.ssm_time_step_rank;
        let head_k = config.ssm_state_size;
        let head_v = config.ssm_inner_size / h_v.max(1);
        let qkv_dim = 2 * h_k * head_k + h_v * head_v;
        let z_dim = h_v * head_v;
        let conv_k = config.ssm_conv_kernel;

        // 1. Token embeddings
        let emb_info = gguf.require_tensor("token_embd.weight")?;
        let emb_gt = emb_info.ggml_type;
        let token_embd = up.upload_matrix_2d(gguf, "token_embd.weight", d, config.vocab_size)?;
        let token_embd_raw = match &token_embd {
            Qwen4MatrixWeight::Q8_0(_) | Qwen4MatrixWeight::Q6_K(_) => None,
            _ => {
                let raw_qt = ggml_to_cuda_qtype(emb_gt).ok_or_else(|| {
                    EngineError::Unsupported(format!(
                        "unsupported token_embd type {:?} for Qwen3.5",
                        emb_gt
                    ))
                })?;
                let raw_view = up.upload_bytes(gguf.tensor_data(emb_info), "token_embd.raw")?;
                Some((raw_qt, raw_view))
            }
        };

        // 2. 32 hybrid layers (24 GDN + 8 Full Attention) with packed QKV and packed FFN Gate+Up!
        let mut layers = Vec::with_capacity(config.block_count);
        for lc in &config.layers {
            let il = lc.layer_idx;
            let pfx = format!("blk.{il}");
            let attn_norm = up.upload_1d_f32(gguf, &format!("{pfx}.attn_norm.weight"), d)?;
            let post_attn_norm =
                up.upload_1d_f32(gguf, &format!("{pfx}.post_attention_norm.weight"), d)?;

            let attn = if lc.is_recurrent {
                let qkvg_name = format!("{pfx}.attn_qkv_gate.weight");
                let qkv_name = format!("{pfx}.attn_qkv.weight");
                let gate_name = format!("{pfx}.attn_gate.weight");
                let qkv_gate = if gguf.tensor(&qkvg_name).is_some() {
                    Qwen35GdnQkvGateWeight::Fused(up.upload_matrix_2d(
                        gguf,
                        &qkvg_name,
                        d,
                        qkv_dim + z_dim,
                    )?)
                } else if let Some(packed) = up.try_upload_concat_matrices_2d(
                    gguf,
                    &[(&qkv_name, qkv_dim), (&gate_name, z_dim)],
                    d,
                    &qkvg_name,
                )? {
                    Qwen35GdnQkvGateWeight::Fused(packed)
                } else {
                    let qkv = up.upload_matrix_2d(gguf, &qkv_name, d, qkv_dim)?;
                    let gate = up.upload_matrix_2d(gguf, &gate_name, d, z_dim)?;
                    Qwen35GdnQkvGateWeight::Split { qkv, gate }
                };

                let ba_name = format!("{pfx}.ssm_beta_alpha.weight");
                let b_name = format!("{pfx}.ssm_beta.weight");
                let a_name = format!("{pfx}.ssm_alpha.weight");
                let beta_alpha = if gguf.tensor(&ba_name).is_some() {
                    Qwen35GdnBetaAlphaWeight::Fused(up.upload_matrix_2d(
                        gguf,
                        &ba_name,
                        d,
                        2 * h_v,
                    )?)
                } else if let Some(packed) = up.try_upload_concat_matrices_2d(
                    gguf,
                    &[(&b_name, h_v), (&a_name, h_v)],
                    d,
                    &ba_name,
                )? {
                    Qwen35GdnBetaAlphaWeight::Fused(packed)
                } else {
                    let beta = up.upload_matrix_2d(gguf, &b_name, d, h_v)?;
                    let alpha = up.upload_matrix_2d(gguf, &a_name, d, h_v)?;
                    Qwen35GdnBetaAlphaWeight::Split { beta, alpha }
                };

                let ssm_a = up.upload_1d_f32(gguf, &format!("{pfx}.ssm_a"), h_v)?;
                let ssm_dt_bias = up.upload_1d_f32(gguf, &format!("{pfx}.ssm_dt.bias"), h_v)?;
                let conv_f32 = gguf.dequantize_tensor(&format!("{pfx}.ssm_conv1d.weight"))?;
                if conv_f32.len() != conv_k * qkv_dim {
                    return Err(EngineError::TensorError {
                        name: format!("{pfx}.ssm_conv1d.weight"),
                        reason: format!(
                            "expected {} elems ({conv_k}x{qkv_dim}), got {}",
                            conv_k * qkv_dim,
                            conv_f32.len()
                        ),
                    });
                }
                let ssm_conv1d = up.upload_f32_slice(&conv_f32, &format!("{pfx}.ssm_conv1d"))?;
                let ssm_norm = up.upload_1d_f32(gguf, &format!("{pfx}.ssm_norm.weight"), head_v)?;
                let ssm_out = up.upload_matrix_2d(gguf, &format!("{pfx}.ssm_out.weight"), z_dim, d)?;
                Qwen35AttnKind::Gdn(Qwen35GdnLayerWeights {
                    qkv_gate,
                    beta_alpha,
                    ssm_a,
                    ssm_dt_bias,
                    ssm_conv1d,
                    ssm_norm,
                    ssm_out,
                })
            } else {
                let q_rows = config.n_heads * 2 * config.head_dim;
                let kv_rows = config.n_kv_heads * config.head_dim;
                let o_cols = config.n_heads * config.head_dim;
                let q_name = format!("{pfx}.attn_q.weight");
                let k_name = format!("{pfx}.attn_k.weight");
                let v_name = format!("{pfx}.attn_v.weight");
                let qkv = if let Some(packed) = up.try_upload_concat_matrices_2d(
                    gguf,
                    &[(&q_name, q_rows), (&k_name, kv_rows), (&v_name, kv_rows)],
                    d,
                    &format!("{pfx}.attn_qkv.packed"),
                )? {
                    Qwen35FullAttnQkvWeight::Packed(packed)
                } else {
                    let attn_q = up.upload_matrix_2d(gguf, &q_name, d, q_rows)?;
                    let attn_k = up.upload_matrix_2d(gguf, &k_name, d, kv_rows)?;
                    let attn_v = up.upload_matrix_2d(gguf, &v_name, d, kv_rows)?;
                    Qwen35FullAttnQkvWeight::Split {
                        attn_q,
                        attn_k,
                        attn_v,
                    }
                };
                let attn_q_norm =
                    up.upload_1d_f32(gguf, &format!("{pfx}.attn_q_norm.weight"), config.head_dim)?;
                let attn_k_norm =
                    up.upload_1d_f32(gguf, &format!("{pfx}.attn_k_norm.weight"), config.head_dim)?;
                let attn_output =
                    up.upload_matrix_2d(gguf, &format!("{pfx}.attn_output.weight"), o_cols, d)?;
                Qwen35AttnKind::FullAttn(Qwen35FullAttnLayerWeights {
                    qkv,
                    attn_q_norm,
                    attn_k_norm,
                    attn_output,
                })
            };

            let fg_name = format!("{pfx}.ffn_gate.weight");
            let fu_name = format!("{pfx}.ffn_up.weight");
            let ffn_gu = if let Some(packed) = up.try_upload_concat_matrices_2d(
                gguf,
                &[(&fg_name, ff), (&fu_name, ff)],
                d,
                &format!("{pfx}.ffn_gate_up.packed"),
            )? {
                Qwen35FfnGateUpWeight::Packed(packed)
            } else {
                let ffn_gate = up.upload_matrix_2d(gguf, &fg_name, d, ff)?;
                let ffn_up = up.upload_matrix_2d(gguf, &fu_name, d, ff)?;
                Qwen35FfnGateUpWeight::Split { ffn_gate, ffn_up }
            };
            let ffn_down = up.upload_matrix_2d(gguf, &format!("{pfx}.ffn_down.weight"), ff, d)?;

            layers.push(Qwen35LayerWeights {
                attn_norm,
                attn,
                post_attn_norm,
                ffn_gu,
                ffn_down,
            });
        }

        // 3. Final norm + GPU & CPU exact FP32 classification & localization heads
        let output_norm = up.upload_1d_f32(gguf, "output_norm.weight", d)?;

        let (cls_output_f32, cls_output_gpu) = if gguf.tensor("cls.output.weight").is_some() {
            let f32s = gguf.dequantize_tensor("cls.output.weight")?;
            let expected = config.num_classes * d;
            if f32s.len() != expected {
                return Err(EngineError::TensorError {
                    name: "cls.output.weight".into(),
                    reason: format!("expected {expected} elems, got {}", f32s.len()),
                });
            }
            let gpu_view = up.upload_f32_slice(&f32s, "cls.output.weight")?;
            (Some(f32s), Some(gpu_view))
        } else {
            (None, None)
        };

        let mut bbox_head = Qwen35ScalarHeadWeights::load_optional(gguf, "decision.bbox", d, 1)?;
        if let Some(ref mut h) = bbox_head {
            h.upload_gpu(&mut up, "decision.bbox")?;
        }
        let mut bbox_quality_head =
            Qwen35ScalarHeadWeights::load_optional(gguf, "decision.bbox_quality", d, 4)?;
        if let Some(ref mut h) = bbox_quality_head {
            h.upload_gpu(&mut up, "decision.bbox_quality")?;
        }
        let mut time_head = Qwen35ScalarHeadWeights::load_optional(gguf, "decision.time", d, 1)?;
        if let Some(ref mut h) = time_head {
            h.upload_gpu(&mut up, "decision.time")?;
        }
        let mut time_quality_head =
            Qwen35ScalarHeadWeights::load_optional(gguf, "decision.time_quality", d, 2)?;
        if let Some(ref mut h) = time_quality_head {
            h.upload_gpu(&mut up, "decision.time_quality")?;
        }

        up.stream.synchronize()?;

        Ok(Self {
            config,
            device: device.clone(),
            token_embd,
            token_embd_raw,
            layers,
            output_norm,
            cls_output_f32,
            cls_output_gpu,
            bbox_head,
            bbox_quality_head,
            time_head,
            time_quality_head,
            vram_bytes: up.vram_bytes,
            _owned_bufs: up.owned_bufs,
        })
    }

    pub fn config(&self) -> &Qwen35DecisionConfig {
        &self.config
    }

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }

    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Evaluate exact FP32 `cls.output` logits on one normalized hidden vector `[hidden]`.
    pub fn eval_cls_logits(&self, hidden_row: &[f32], n_classes: usize) -> Result<Vec<f32>> {
        let Some(ref w) = self.cls_output_f32 else {
            return Err(EngineError::Unsupported(
                "loaded Qwen3.5 checkpoint has no cls.output.weight classifier head".into(),
            ));
        };
        let d = self.config.hidden_size;
        if hidden_row.len() != d {
            return Err(EngineError::InvalidArgument(format!(
                "hidden row len {} != hidden_size {d}",
                hidden_row.len()
            )));
        }
        let k = n_classes.min(self.config.num_classes);
        let mut logits = Vec::with_capacity(k);
        for c in 0..k {
            let row = &w[c * d..(c + 1) * d];
            let mut acc = 0.0f64;
            for i in 0..d {
                acc += (hidden_row[i] as f64) * (row[i] as f64);
            }
            logits.push(acc as f32);
        }
        Ok(logits)
    }
}
