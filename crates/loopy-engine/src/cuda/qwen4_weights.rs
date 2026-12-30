use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use loopy_core::{ParamStats, Qwen4Config};
use loopy_cuda::{
    evict_file_cache_outside, evict_uploaded_tensor_pages, is_file_backed_mmap,
    optimize_mmap_for_host_table, total_host_ram_bytes,
    pack_f32_to_f16_bytes, CudaBuffer, CudaBufferView, CudaDevice, CudaKernels, CudaPackedQ4View,
    CudaPackedQ6KView, CudaQuantType, CudaQwen4MoeWeightView, CudaStream, HostRegistration,
    CUDA_Q6K_BLOCK_SIZE, CUDA_Q6K_D_BYTES, CUDA_Q6K_QH_BYTES, CUDA_Q6K_QL_BYTES,
    CUDA_Q6K_SCALES_BYTES,
};
use loopy_gguf::{dequantize_row, GgmlType, GgufFile, TensorInfo};

use crate::cuda::qwen4_tp::{
    can_tp2_symmetric, make_tp2_local_config, Qwen4TpPeer, Qwen4TpPeerLayer, Qwen4TpPeerShexp,
};
use crate::cuda::weights::{CudaPackedQ4Parts, CudaPackedQ6KParts};
use crate::error::{EngineError, Result};

const REPACK_CHUNK_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone)]
pub struct CudaPackedQ8_0Parts {
    pub qs: CudaBufferView,
    pub scales: CudaBufferView,
    pub n_rows: usize,
    pub n_cols: usize,
    pub byte_size: usize,
}

#[derive(Clone)]
pub struct CudaPackedQ4KParts {
    pub qs: CudaBufferView,
    pub scales: CudaBufferView,
    pub dm: CudaBufferView,
    pub n_rows: usize,
    pub n_cols: usize,
    pub byte_size: usize,
}

#[derive(Clone)]
pub struct CudaPackedNvfp4Parts {
    pub qs: CudaBufferView,
    pub scales: CudaBufferView,
    pub tensor_scales: Option<CudaBufferView>,
    pub rows_per_exp: usize,
    pub n_rows: usize,
    pub n_cols: usize,
    pub byte_size: usize,
}

#[derive(Clone)]
pub struct CudaPackedFp8Parts {
    pub qs: CudaBufferView,
    pub scales: Option<CudaBufferView>,
    pub n_rows: usize,
    pub n_cols: usize,
    pub byte_size: usize,
}

#[allow(non_camel_case_types)]
#[derive(Clone)]
pub enum Qwen4MatrixWeight {
    Q8_0(CudaPackedQ8_0Parts),
    Q4_K(CudaPackedQ4KParts),
    Q6_K(CudaPackedQ6KParts),
    Q4_0(CudaPackedQ4Parts),
    NVFP4(CudaPackedNvfp4Parts),
    FP8(CudaPackedFp8Parts),
    BF16 {
        view: CudaBufferView,
        n_rows: usize,
        n_cols: usize,
        byte_size: usize,
    },
    F32 {
        view: CudaBufferView,
        n_rows: usize,
        n_cols: usize,
        byte_size: usize,
    },
    Raw {
        qtype: CudaQuantType,
        view: CudaBufferView,
        n_rows: usize,
        n_cols: usize,
        byte_size: usize,
    },
}

impl Qwen4MatrixWeight {
    pub fn n_rows(&self) -> usize {
        match self {
            Self::Q8_0(p) => p.n_rows,
            Self::Q4_K(p) => p.n_rows,
            Self::Q6_K(p) => p.n_rows,
            Self::Q4_0(p) => p.n_rows,
            Self::NVFP4(p) => p.n_rows,
            Self::FP8(p) => p.n_rows,
            Self::BF16 { n_rows, .. } | Self::F32 { n_rows, .. } | Self::Raw { n_rows, .. } => {
                *n_rows
            }
        }
    }

    pub fn n_cols(&self) -> usize {
        match self {
            Self::Q8_0(p) => p.n_cols,
            Self::Q4_K(p) => p.n_cols,
            Self::Q6_K(p) => p.n_cols,
            Self::Q4_0(p) => p.n_cols,
            Self::NVFP4(p) => p.n_cols,
            Self::FP8(p) => p.n_cols,
            Self::BF16 { n_cols, .. } | Self::F32 { n_cols, .. } | Self::Raw { n_cols, .. } => {
                *n_cols
            }
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            Self::Q8_0(p) => p.byte_size,
            Self::Q4_K(p) => p.byte_size,
            Self::Q6_K(p) => p.byte_size,
            Self::Q4_0(p) => p.byte_size,
            Self::NVFP4(p) => p.byte_size,
            Self::FP8(p) => p.byte_size,
            Self::BF16 { byte_size, .. }
            | Self::F32 { byte_size, .. }
            | Self::Raw { byte_size, .. } => *byte_size,
        }
    }

    pub fn qtype(&self) -> CudaQuantType {
        match self {
            Self::Q8_0(_) => CudaQuantType::Q8_0,
            Self::Q4_K(_) => CudaQuantType::Q4_K,
            Self::Q6_K(_) => CudaQuantType::Q6_K,
            Self::Q4_0(_) => CudaQuantType::Q4_0,
            Self::NVFP4(_) => CudaQuantType::NVFP4,
            Self::FP8(_) => CudaQuantType::FP8,
            Self::BF16 { .. } => CudaQuantType::BF16,
            Self::F32 { .. } => CudaQuantType::F32,
            Self::Raw { qtype, .. } => *qtype,
        }
    }

    pub fn encode_gemm(
        &self,
        kernels: &CudaKernels,
        stream: &CudaStream,
        x: u64,
        n_tok: u32,
        out: u64,
    ) -> Result<()> {
        match self {
            Self::Q8_0(p) => kernels.q8_0_gemm_packed(
                stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                p.n_rows as u32,
                p.n_cols as u32,
                x,
                n_tok,
                out,
            )?,
            Self::Q4_K(p) => kernels.q4_k_gemm_packed(
                stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                p.dm.dev_ptr(),
                p.n_rows as u32,
                p.n_cols as u32,
                x,
                n_tok,
                out,
            )?,
            Self::Q6_K(p) => kernels.q6_k_gemm_packed(stream, p.as_view(), x, n_tok, out)?,
            Self::Q4_0(p) => {
                if n_tok == 1 {
                    kernels.gemv_q4(stream, p.as_view(), x, out)?;
                } else {
                    kernels.gemm_q4(
                        stream,
                        p.as_view(),
                        x,
                        n_tok,
                        p.n_rows as u32,
                        0,
                        0,
                        false,
                        out,
                        0,
                        0,
                    )?;
                }
            }
            Self::BF16 {
                view,
                n_rows,
                n_cols,
                ..
            } => kernels.bf16_gemm(
                stream,
                view.dev_ptr(),
                *n_rows as u32,
                *n_cols as u32,
                x,
                n_tok,
                out,
            )?,
            Self::NVFP4(p) => kernels.nvfp4_gemm_packed(
                stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                p.tensor_scales.as_ref().map_or(0, CudaBufferView::dev_ptr),
                p.n_rows as u32,
                p.n_cols as u32,
                x,
                n_tok,
                out,
            )?,
            Self::FP8(p) => kernels.fp8_gemm_packed(
                stream,
                p.qs.dev_ptr(),
                p.scales.as_ref().map_or(0, CudaBufferView::dev_ptr),
                p.n_rows as u32,
                p.n_cols as u32,
                x,
                n_tok,
                out,
            )?,
            Self::F32 {
                view,
                n_rows,
                n_cols,
                ..
            } => kernels.f32_gemm(
                stream,
                view.dev_ptr(),
                *n_rows as u32,
                *n_cols as u32,
                x,
                n_tok,
                out,
            )?,
            Self::Raw {
                qtype,
                view,
                n_rows,
                n_cols,
                ..
            } => {
                if n_tok == 1 {
                    kernels.gemv_raw(
                        stream,
                        *qtype,
                        view.dev_ptr(),
                        *n_rows as u32,
                        *n_cols as u32,
                        x,
                        out,
                    )?;
                } else {
                    kernels.gemm_raw(
                        stream,
                        *qtype,
                        view.dev_ptr(),
                        *n_rows as u32,
                        *n_cols as u32,
                        x,
                        n_tok,
                        *n_rows as u32,
                        0,
                        0,
                        false,
                        out,
                        0,
                        0,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub fn as_moe_view(&self) -> Result<CudaQwen4MoeWeightView> {
        match self {
            Self::Q4_K(p) => Ok(CudaQwen4MoeWeightView {
                qtype: CudaQuantType::Q4_K,
                p0: p.qs.dev_ptr(),
                p1: p.scales.dev_ptr(),
                p2: p.dm.dev_ptr(),
                p3: 0,
            }),
            Self::Q6_K(p) => Ok(CudaQwen4MoeWeightView {
                qtype: CudaQuantType::Q6_K,
                p0: p.ql.dev_ptr(),
                p1: p.qh.dev_ptr(),
                p2: p.scales.dev_ptr(),
                p3: p.d.dev_ptr(),
            }),
            Self::Q8_0(p) => Ok(CudaQwen4MoeWeightView {
                qtype: CudaQuantType::Q8_0,
                p0: p.qs.dev_ptr(),
                p1: p.scales.dev_ptr(),
                p2: 0,
                p3: 0,
            }),
            Self::Q4_0(p) => Ok(CudaQwen4MoeWeightView {
                qtype: CudaQuantType::Q4_0,
                p0: p.qs.dev_ptr(),
                p1: p.scales.dev_ptr(),
                p2: 0,
                p3: 0,
            }),
            Self::BF16 { view, .. } => Ok(CudaQwen4MoeWeightView {
                qtype: CudaQuantType::BF16,
                p0: view.dev_ptr(),
                p1: 0,
                p2: 0,
                p3: 0,
            }),
            Self::NVFP4(p) => Ok(CudaQwen4MoeWeightView {
                qtype: CudaQuantType::NVFP4,
                p0: p.qs.dev_ptr(),
                p1: p.scales.dev_ptr(),
                p2: p.tensor_scales.as_ref().map_or(0, CudaBufferView::dev_ptr),
                p3: p.rows_per_exp as u64,
            }),
            Self::FP8(p) => Ok(CudaQwen4MoeWeightView {
                qtype: CudaQuantType::FP8,
                p0: p.qs.dev_ptr(),
                p1: p.scales.as_ref().map_or(0, CudaBufferView::dev_ptr),
                p2: 0,
                p3: 0,
            }),
            other => Err(EngineError::Unsupported(format!(
                "Qwen4 routed MoE experts require Q4_K/Q6_K/Q8_0/Q4_0/BF16/NVFP4/FP8, got {:?}",
                other.qtype()
            ))),
        }
    }

    pub fn as_shexp_ptrs(&self) -> Option<(CudaQuantType, u64, u64)> {
        match self {
            Self::Q8_0(p) => Some((CudaQuantType::Q8_0, p.qs.dev_ptr(), p.scales.dev_ptr())),
            Self::Q4_0(p) => Some((CudaQuantType::Q4_0, p.qs.dev_ptr(), p.scales.dev_ptr())),
            Self::BF16 { view, .. } => Some((CudaQuantType::BF16, view.dev_ptr(), 0)),
            Self::FP8(p) => Some((
                CudaQuantType::FP8,
                p.qs.dev_ptr(),
                p.scales.as_ref().map_or(0, CudaBufferView::dev_ptr),
            )),
            Self::NVFP4(p) if p.tensor_scales.is_none() => {
                Some((CudaQuantType::NVFP4, p.qs.dev_ptr(), p.scales.dev_ptr()))
            }
            _ => None,
        }
    }

    pub fn as_q4_view(&self) -> Option<CudaPackedQ4View<'_>> {
        match self {
            Self::Q4_0(p) => Some(p.as_view()),
            _ => None,
        }
    }

    pub fn as_q6k_view(&self) -> Option<CudaPackedQ6KView<'_>> {
        match self {
            Self::Q6_K(p) => Some(p.as_view()),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub enum Qwen4HcDownProj {
    Merged(Qwen4MatrixWeight),
    Split {
        down: Qwen4MatrixWeight,
        inject: Option<Qwen4MatrixWeight>,
    },
}

#[derive(Clone)]
pub struct Qwen4HcWeights {
    pub norm: CudaBufferView,
    pub down_proj: Qwen4HcDownProj,
    pub up: Qwen4MatrixWeight,
}

#[derive(Clone)]
pub struct Qwen4PleWeights {
    pub ple_key: Qwen4MatrixWeight,
    pub ple_value: Qwen4MatrixWeight,
    pub ple_kv: Option<Qwen4MatrixWeight>,
    pub norm_key: CudaBufferView,
    pub norm_query: CudaBufferView,
    pub norm_conv: CudaBufferView,
    /// `[hc_dim, ple_conv_kernel]` stored in FP16 (`__half`).
    pub conv1d_f16: CudaBufferView,
}

#[derive(Clone)]
pub enum Qwen4GdnQkvGate {
    Merged(Qwen4MatrixWeight),
    Split {
        qkv: Qwen4MatrixWeight,
        gate: Qwen4MatrixWeight,
    },
}

#[derive(Clone)]
pub enum Qwen4GdnBetaAlpha {
    Merged(Qwen4MatrixWeight),
    Split {
        beta: Qwen4MatrixWeight,
        alpha: Qwen4MatrixWeight,
    },
}

#[derive(Clone)]
pub struct Qwen4GdnWeights {
    pub qkv_gate: Qwen4GdnQkvGate,
    pub beta_alpha: Qwen4GdnBetaAlpha,
    pub conv1d: CudaBufferView,
    pub dt_bias: CudaBufferView,
    pub ssm_a: CudaBufferView,
    pub ssm_norm: CudaBufferView,
    pub ssm_out: Qwen4MatrixWeight,
}

#[derive(Clone)]
pub struct Qwen4IndexerWeights {
    pub q_proj: Qwen4MatrixWeight,
    pub k_proj: Qwen4MatrixWeight,
    pub q_norm: CudaBufferView,
    pub k_norm: CudaBufferView,
}

#[derive(Clone)]
pub struct Qwen4QsaWeights {
    pub attn_qkv: Option<Qwen4MatrixWeight>,
    pub attn_q: Qwen4MatrixWeight,
    pub attn_k: Qwen4MatrixWeight,
    pub attn_v: Qwen4MatrixWeight,
    pub attn_q_norm: CudaBufferView,
    pub attn_k_norm: CudaBufferView,
    pub attn_output: Qwen4MatrixWeight,
    pub indexer: Option<Qwen4IndexerWeights>,
}

#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
pub enum Qwen4AttentionWeights {
    Gdn(Qwen4GdnWeights),
    Qsa(Qwen4QsaWeights),
}

#[derive(Clone)]
pub struct Qwen4MoeWeights {
    pub router: Qwen4MatrixWeight,
    pub local_n_experts: usize,
    pub gate_exps: Qwen4MatrixWeight,
    pub up_exps: Qwen4MatrixWeight,
    pub down_exps: Qwen4MatrixWeight,
    pub tp_peer_layer: Option<Qwen4TpPeerLayer>,
    pub shexp_gate_inp: CudaBufferView,
    pub shexp_gate: Qwen4MatrixWeight,
    pub shexp_up: Qwen4MatrixWeight,
    pub shexp_down: Qwen4MatrixWeight,
}

#[derive(Clone)]
pub struct Qwen4LayerWeights {
    pub layer_idx: usize,
    pub ple: Option<Qwen4PleWeights>,
    pub hc_attn: Qwen4HcWeights,
    pub attn: Qwen4AttentionWeights,
    pub hc_ffn: Qwen4HcWeights,
    pub moe: Qwen4MoeWeights,
}

#[derive(Clone)]
pub struct Qwen4MtpWeights {
    pub enorm: CudaBufferView,
    pub hnorm: CudaBufferView,
    pub eh_proj: Qwen4MatrixWeight,
    pub layer: Qwen4LayerWeights,
    pub hc_head: Qwen4HcWeights,
}

/// GPU-resident CUDA weights for Qwen4-35B-A3B (`qwen4exp`).
///
/// The giant `per_layer_token_embd.weight` table (13.11 GiB Q5_0) is intentionally kept
/// host-mmap'd via `gguf` and NEVER uploaded to VRAM.
/// Host-resident PLE table, page-locked and mapped so kernels gather rows zero-copy.
pub struct Qwen4PleGpu {
    _regs: Vec<HostRegistration>,
    /// Device alias of the first table byte.
    pub table_dev: u64,
    /// GGML type id of the table rows (F32, F16, Q5_0 or Q8_0).
    pub ggml_type: i32,
    pub row_bytes: u64,
    pub n_rows: u64,
    pub scale: f32,
    /// u64 hash params: `[ngram_size multipliers][n_heads offsets][n_heads vocab sizes]`.
    pub params: CudaBufferView,
}

pub struct Qwen4BitPlane4 {
    pub w_hi: CudaBufferView,
    pub r_norm: CudaBufferView,
}

#[inline]
pub fn lmh_exact_prune_enabled() -> bool {
    std::env::var("LOOPY_QWEN4_LMH_EXACT_PRUNE").map_or(true, |v| v.trim() != "0")
}

pub struct Qwen4Weights {
    device: CudaDevice,
    /// Declared before `gguf` so the pinned registration drops before the mmap goes away.
    ple_gpu: Option<Qwen4PleGpu>,
    gguf: Arc<GgufFile>,
    config: Qwen4Config,
    param_stats: ParamStats,
    owned_bufs: Vec<Arc<CudaBuffer>>,
    vram_bytes: u64,
    tp_peer: Option<Arc<Qwen4TpPeer>>,
    peer_owned_bufs: Vec<Arc<CudaBuffer>>,
    peer_vram_bytes: u64,
    pub token_embd: Qwen4MatrixWeight,
    /// Raw GGUF fallback for `token_embd` when not `Q8_0` or `Q6_K`.
    pub token_embd_raw: Option<(CudaQuantType, CudaBufferView)>,
    pub output_weight: Option<Qwen4MatrixWeight>,
    /// Raw GGUF fallback for `output.weight` (or tied `token_embd`) when not `Q8_0` or `Q6_K`.
    pub output_weight_raw: Option<(CudaQuantType, CudaBufferView)>,
    pub lm_head_bp4: Option<Qwen4BitPlane4>,
    pub output_hc: Qwen4HcWeights,
    pub trunk_layers: Vec<Qwen4LayerWeights>,
    pub mtp: Option<Qwen4MtpWeights>,
}

pub(crate) struct Qwen4Uploader {
    pub(crate) device: CudaDevice,
    pub(crate) stream: CudaStream,
    pub(crate) kernels: CudaKernels,
    raw_scratch: Option<Arc<CudaBuffer>>,
    pub(crate) owned_bufs: Vec<Arc<CudaBuffer>>,
    pub(crate) vram_bytes: u64,
    shard_file_backed: Vec<bool>,
    ple_loc: Option<(usize, Range<usize>)>,
}

impl Qwen4Uploader {
    pub(crate) fn new(device: CudaDevice, gguf: &GgufFile) -> Result<Self> {
        let stream = CudaStream::new()?;
        let shard_file_backed: Vec<bool> = (0..gguf.shard_count())
            .map(|i| is_file_backed_mmap(gguf.shard_raw_bytes(i)))
            .collect();
        let ple_loc = gguf.tensor("per_layer_token_embd.weight").map(|info| {
            let sidx = gguf.tensor_shard_index(info);
            let start = gguf.tensor_abs_offset(info);
            (sidx, start..start.saturating_add(info.byte_size))
        });
        Ok(Self {
            device,
            stream,
            kernels: CudaKernels::new(),
            raw_scratch: None,
            owned_bufs: Vec::new(),
            vram_bytes: 0,
            shard_file_backed,
            ple_loc,
        })
    }

    fn evict_tensor_pages(&self, gguf: &GgufFile, raw: &[u8]) {
        for (sidx, &backed) in self.shard_file_backed.iter().enumerate() {
            if !backed {
                continue;
            }
            let keep = self
                .ple_loc
                .as_ref()
                .and_then(|(ps, r)| if *ps == sidx { Some(r) } else { None });
            if evict_uploaded_tensor_pages(gguf.shard_raw_bytes(sidx), raw, keep, true) > 0 {
                break;
            }
        }
    }

    fn alloc_buf(&mut self, bytes: usize, label: &str) -> Result<Arc<CudaBuffer>> {
        let buf = self.device.alloc_uninit(bytes.max(16), Some(label))?;
        self.vram_bytes += buf.len() as u64;
        self.owned_bufs.push(Arc::clone(&buf));
        Ok(buf)
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<Arc<CudaBuffer>> {
        let realloc = self.raw_scratch.as_ref().is_none_or(|b| b.len() < needed);
        if realloc {
            self.raw_scratch =
                Some(self.device.alloc_uninit(needed.max(4096), Some("qwen4_repack_tmp"))?);
        }
        Ok(Arc::clone(self.raw_scratch.as_ref().unwrap()))
    }

    pub(crate) fn upload_f32_slice(&mut self, data: &[f32], label: &str) -> Result<CudaBufferView> {
        let bytes = std::mem::size_of_val(data);
        let buf = self.alloc_buf(bytes, label)?;
        if !data.is_empty() {
            let raw = unsafe {
                std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes)
            };
            buf.upload_sync(&self.stream, raw)?;
        }
        Ok(buf.full_view())
    }

    pub(crate) fn upload_bytes(&mut self, data: &[u8], label: &str) -> Result<CudaBufferView> {
        let buf = self.alloc_buf(data.len(), label)?;
        if !data.is_empty() {
            buf.upload_sync(&self.stream, data)?;
        }
        Ok(buf.full_view())
    }

    pub(crate) fn upload_1d_f32(
        &mut self,
        gguf: &GgufFile,
        name: &str,
        expected_len: usize,
    ) -> Result<CudaBufferView> {
        self.upload_1d_f32_ranges(gguf, name, expected_len, &[(0, expected_len)])
    }

    pub(crate) fn upload_1d_f32_ranges(
        &mut self,
        gguf: &GgufFile,
        name: &str,
        expected_len: usize,
        ranges: &[(usize, usize)],
    ) -> Result<CudaBufferView> {
        let info = gguf.require_tensor(name)?;
        if info.n_elements() != expected_len {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{name}' element count {} != expected {expected_len}",
                info.n_elements()
            )));
        }
        let f32s = gguf.dequantize_tensor(name)?;
        let out_len: usize = ranges.iter().map(|&(_, len)| len).sum();
        let mut sliced = Vec::with_capacity(out_len);
        for &(off, len) in ranges {
            sliced.extend_from_slice(&f32s[off..off + len]);
        }
        self.upload_f32_slice(&sliced, name)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_matrix_2d_submatrix(
        &mut self,
        gguf: &GgufFile,
        name: &str,
        expected_cols: usize,
        expected_rows: usize,
        row_ranges: &[(usize, usize)],
        col_ranges: &[(usize, usize)],
        evict: bool,
    ) -> Result<Qwen4MatrixWeight> {
        let is_full = row_ranges == [(0, expected_rows)] && col_ranges == [(0, expected_cols)];
        if is_full && evict {
            return self.upload_matrix_2d(gguf, name, expected_cols, expected_rows);
        }
        let info = gguf.require_tensor(name)?;
        if info.dims[0] as usize != expected_cols || info.dims[1] as usize != expected_rows {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{name}' dims {:?} != [{expected_cols}, {expected_rows}]",
                info.dims
            )));
        }
        let raw = gguf.tensor_data(info);
        let out_rows: usize = row_ranges.iter().map(|&(_, len)| len).sum();
        let out_cols: usize = col_ranges.iter().map(|&(_, len)| len).sum();
        let full_row_bytes = info.ggml_type.row_byte_size(expected_cols as u64)?;
        let out_row_bytes = info.ggml_type.row_byte_size(out_cols as u64)?;

        let mut sliced_raw: Vec<u8> = Vec::new();
        let use_full_raw = is_full;
        if !use_full_raw {
            sliced_raw.reserve(out_rows * out_row_bytes);
            let mut byte_col_ranges = Vec::with_capacity(col_ranges.len());
            for &(c_off, c_len) in col_ranges {
                let b_off = info.ggml_type.row_byte_size(c_off as u64)?;
                let b_len = info.ggml_type.row_byte_size(c_len as u64)?;
                byte_col_ranges.push((b_off, b_len));
            }
            for &(r_off, r_len) in row_ranges {
                for r in r_off..(r_off + r_len) {
                    let src_row = &raw[r * full_row_bytes..(r + 1) * full_row_bytes];
                    for &(b_off, b_len) in &byte_col_ranges {
                        sliced_raw.extend_from_slice(&src_row[b_off..b_off + b_len]);
                    }
                }
            }
        }
        let active_raw: &[u8] = if use_full_raw { raw } else { &sliced_raw };

        if info.ggml_type == GgmlType::F8_E4M3 {
            if out_cols % 16 != 0 {
                return Err(EngineError::InvalidArgument(format!(
                    "FP8 submatrix '{name}' out_cols={out_cols} must be a multiple of 16"
                )));
            }
            let qs_view = self.upload_bytes(active_raw, name)?;
            let scale_name = name
                .strip_suffix(".weight")
                .map(|stem| format!("{stem}.scale"));
            let scales = if let Some(ref sn) = scale_name {
                if gguf.tensor(sn).is_some() {
                    if expected_cols % 64 != 0 || out_cols % 64 != 0 {
                        return Err(EngineError::InvalidArgument(format!(
                            "block-64 FP8 submatrix '{name}' cols ({expected_cols}->{out_cols}) must align to 64"
                        )));
                    }
                    let full_sc_cols = expected_cols / 64;
                    let out_sc_cols = out_cols / 64;
                    let s_info = gguf.require_tensor(sn)?;
                    if s_info.n_elements() != expected_rows * full_sc_cols {
                        return Err(EngineError::InvalidArgument(format!(
                            "tensor '{sn}' element count {} != expected {}",
                            s_info.n_elements(),
                            expected_rows * full_sc_cols
                        )));
                    }
                    let f32s = gguf.dequantize_tensor(sn)?;
                    let mut sc_sliced = Vec::with_capacity(out_rows * out_sc_cols);
                    for &(r_off, r_len) in row_ranges {
                        for r in r_off..(r_off + r_len) {
                            let srow = &f32s[r * full_sc_cols..(r + 1) * full_sc_cols];
                            for &(c_off, c_len) in col_ranges {
                                sc_sliced.extend_from_slice(&srow[c_off / 64..(c_off + c_len) / 64]);
                            }
                        }
                    }
                    Some(self.upload_f32_slice(&sc_sliced, sn)?)
                } else {
                    None
                }
            } else {
                None
            };
            let sc_bytes = scales.as_ref().map_or(0, |v| v.len);
            if evict {
                self.evict_tensor_pages(gguf, raw);
            }
            return Ok(Qwen4MatrixWeight::FP8(CudaPackedFp8Parts {
                qs: qs_view,
                scales,
                n_rows: out_rows,
                n_cols: out_cols,
                byte_size: active_raw.len() + sc_bytes,
            }));
        }

        if info.ggml_type == GgmlType::NVFP4 {
            let scale_name = name
                .strip_suffix(".weight")
                .map(|stem| format!("{stem}.scale"));
            let tensor_scales = if let Some(ref sn) = scale_name {
                if gguf.tensor(sn).is_some() {
                    let f32s = gguf.dequantize_tensor(sn)?;
                    let slice = if f32s.len() == expected_rows && !use_full_raw {
                        let mut v = Vec::with_capacity(out_rows);
                        for &(r_off, r_len) in row_ranges {
                            v.extend_from_slice(&f32s[r_off..r_off + r_len]);
                        }
                        v
                    } else {
                        f32s
                    };
                    Some(self.upload_f32_slice(&slice, sn)?)
                } else {
                    None
                }
            } else {
                None
            };
            let mat = self.upload_nvfp4_moe_rows(
                active_raw,
                out_rows,
                out_cols,
                out_rows,
                tensor_scales,
                name,
            )?;
            if evict {
                self.evict_tensor_pages(gguf, raw);
            }
            return Ok(mat);
        }

        let mat = self.upload_matrix_rows(info.ggml_type, active_raw, out_rows, out_cols, name)?;
        if evict {
            self.evict_tensor_pages(gguf, raw);
        }
        Ok(mat)
    }

    /// Concatenates 2 or more row-major 2D GGUF matrices `[(name, expected_rows), ...]` sharing
    /// the same `expected_cols` and quantization format into ONE packed `Qwen4MatrixWeight` so a
    /// sublayer quantizes activations once and launches 1 GEMM instead of 2-3 separate GEMMs.
    /// Returns `Ok(None)` if tensors have mixed quantization types (allowing clean split fallback).
    pub(crate) fn try_upload_concat_matrices_2d(
        &mut self,
        gguf: &GgufFile,
        specs: &[(&str, usize)],
        expected_cols: usize,
        label: &str,
    ) -> Result<Option<Qwen4MatrixWeight>> {
        if specs.len() < 2 {
            return Ok(None);
        }
        let mut infos = Vec::with_capacity(specs.len());
        let mut total_rows = 0usize;
        for &(name, exp_rows) in specs {
            let info = gguf.require_tensor(name)?;
            if info.dims[0] as usize != expected_cols || info.dims[1] as usize != exp_rows {
                return Err(EngineError::InvalidArgument(format!(
                    "tensor '{name}' dims {:?} != [{expected_cols}, {exp_rows}]",
                    info.dims
                )));
            }
            infos.push(info);
            total_rows += exp_rows;
        }
        let gt = infos[0].ggml_type;
        if infos.iter().any(|inf| inf.ggml_type != gt) {
            return Ok(None);
        }
        // Skip F8_E4M3 / NVFP4 if separate `.scale` companions exist on some but not all tensors.
        if matches!(gt, GgmlType::F8_E4M3 | GgmlType::NVFP4) {
            return Ok(None);
        }
        let row_bytes = gt.row_byte_size(expected_cols as u64)?;
        let mut concat_raw = Vec::with_capacity(total_rows * row_bytes);
        for info in &infos {
            concat_raw.extend_from_slice(gguf.tensor_data(info));
        }
        let mat = self.upload_matrix_rows(gt, &concat_raw, total_rows, expected_cols, label)?;
        for info in &infos {
            self.evict_tensor_pages(gguf, gguf.tensor_data(info));
        }
        Ok(Some(mat))
    }

    fn upload_ple_conv1d_f16(
        &mut self,
        gguf: &GgufFile,
        name: &str,
        conv_kernel: usize,
        hc_dim: usize,
    ) -> Result<CudaBufferView> {
        let info = gguf.require_tensor(name)?;
        if info.dims[0] as usize != conv_kernel || info.n_elements() != conv_kernel * hc_dim {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{name}' dims {:?} != [{conv_kernel}, {hc_dim}]",
                info.dims
            )));
        }
        if info.ggml_type == GgmlType::F16 {
            self.upload_bytes(gguf.tensor_data(info), name)
        } else {
            let f32s = gguf.dequantize_tensor(name)?;
            let f16_bytes = pack_f32_to_f16_bytes(&f32s);
            self.upload_bytes(&f16_bytes, name)
        }
    }

    pub(crate) fn upload_matrix_2d(
        &mut self,
        gguf: &GgufFile,
        name: &str,
        expected_cols: usize,
        expected_rows: usize,
    ) -> Result<Qwen4MatrixWeight> {
        let info = gguf.require_tensor(name)?;
        if info.dims[0] as usize != expected_cols || info.dims[1] as usize != expected_rows {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{name}' dims {:?} != [{expected_cols}, {expected_rows}]",
                info.dims
            )));
        }
        let raw = gguf.tensor_data(info);
        if info.ggml_type == GgmlType::F8_E4M3 {
            if expected_cols % 16 != 0 {
                return Err(EngineError::InvalidArgument(format!(
                    "FP8 tensor '{name}' n_cols={expected_cols} must be a multiple of 16"
                )));
            }
            let qs_view = self.upload_bytes(raw, name)?;
            let scale_name = name
                .strip_suffix(".weight")
                .map(|stem| format!("{stem}.scale"));
            let scales = if let Some(ref sn) = scale_name {
                if gguf.tensor(sn).is_some() {
                    if expected_cols % 64 != 0 {
                        return Err(EngineError::InvalidArgument(format!(
                            "block-64 FP8 tensor '{name}' n_cols={expected_cols} must be a multiple of 64"
                        )));
                    }
                    let expected_sc = expected_rows * (expected_cols / 64);
                    let s_info = gguf.require_tensor(sn)?;
                    if s_info.n_elements() != expected_sc {
                        return Err(EngineError::InvalidArgument(format!(
                            "tensor '{sn}' element count {} != expected {expected_sc}",
                            s_info.n_elements()
                        )));
                    }
                    let f32s = gguf.dequantize_tensor(sn)?;
                    Some(self.upload_f32_slice(&f32s, sn)?)
                } else {
                    None
                }
            } else {
                None
            };
            let sc_bytes = scales.as_ref().map_or(0, |v| v.len);
            self.evict_tensor_pages(gguf, raw);
            return Ok(Qwen4MatrixWeight::FP8(CudaPackedFp8Parts {
                qs: qs_view,
                scales,
                n_rows: expected_rows,
                n_cols: expected_cols,
                byte_size: raw.len() + sc_bytes,
            }));
        }
        if info.ggml_type == GgmlType::NVFP4 {
            let scale_name = name
                .strip_suffix(".weight")
                .map(|stem| format!("{stem}.scale"));
            let tensor_scales = if let Some(ref sn) = scale_name {
                if gguf.tensor(sn).is_some() {
                    let f32s = gguf.dequantize_tensor(sn)?;
                    Some(self.upload_f32_slice(&f32s, sn)?)
                } else {
                    None
                }
            } else {
                None
            };
            let mat = self.upload_nvfp4_moe_rows(
                raw,
                expected_rows,
                expected_cols,
                expected_rows,
                tensor_scales,
                name,
            )?;
            self.evict_tensor_pages(gguf, raw);
            return Ok(mat);
        }
        let mat = self.upload_matrix_rows(info.ggml_type, raw, expected_rows, expected_cols, name)?;
        self.evict_tensor_pages(gguf, raw);
        Ok(mat)
    }

    fn upload_matrix_rows(
        &mut self,
        ggml_type: GgmlType,
        raw: &[u8],
        n_rows: usize,
        n_cols: usize,
        label: &str,
    ) -> Result<Qwen4MatrixWeight> {
        match ggml_type {
            GgmlType::Q8_0 if n_cols % 32 == 0 => {
                let n_blocks = n_cols / 32;
                let row_bytes = n_blocks * 34;
                let qs_bytes = n_rows * n_blocks * 32;
                let sc_bytes = n_rows * n_blocks * 2;
                let qs_buf = self.alloc_buf(qs_bytes, label)?;
                let sc_buf = self.alloc_buf(sc_bytes, label)?;
                self.repack_q8_0_rows(raw, &qs_buf, &sc_buf, n_rows, n_blocks, row_bytes, 0)?;
                Ok(Qwen4MatrixWeight::Q8_0(CudaPackedQ8_0Parts {
                    qs: qs_buf.full_view(),
                    scales: sc_buf.full_view(),
                    n_rows,
                    n_cols,
                    byte_size: qs_bytes + sc_bytes,
                }))
            }
            GgmlType::Q4_K if n_cols % 256 == 0 => {
                let n_blocks = n_cols / 256;
                let row_bytes = n_blocks * 144;
                let qs_bytes = n_rows * n_blocks * 128;
                let sc_dm_bytes = n_rows * n_blocks * 16;
                let qs_buf = self.alloc_buf(qs_bytes, label)?;
                let sc_dm_buf = self.alloc_buf(sc_dm_bytes, label)?;
                self.repack_q4_k_rows(
                    raw, &qs_buf, &sc_dm_buf, &sc_dm_buf, n_rows, n_blocks, row_bytes, 0,
                )?;
                Ok(Qwen4MatrixWeight::Q4_K(CudaPackedQ4KParts {
                    qs: qs_buf.full_view(),
                    scales: sc_dm_buf.full_view(),
                    dm: sc_dm_buf.full_view(),
                    n_rows,
                    n_cols,
                    byte_size: qs_bytes + sc_dm_bytes,
                }))
            }
            GgmlType::Q6_K if n_cols % CUDA_Q6K_BLOCK_SIZE == 0 => {
                let n_blocks = n_cols / CUDA_Q6K_BLOCK_SIZE;
                let row_bytes = n_blocks * 210;
                let ql_bytes = n_rows * n_blocks * CUDA_Q6K_QL_BYTES;
                let qh_bytes = n_rows * n_blocks * CUDA_Q6K_QH_BYTES;
                let sc_bytes = n_rows * n_blocks * CUDA_Q6K_SCALES_BYTES;
                let d_bytes = n_rows * n_blocks * CUDA_Q6K_D_BYTES;
                let ql_buf = self.alloc_buf(ql_bytes, label)?;
                let qh_buf = self.alloc_buf(qh_bytes, label)?;
                let sc_buf = self.alloc_buf(sc_bytes, label)?;
                let d_buf = self.alloc_buf(d_bytes, label)?;
                self.repack_q6_k_rows(
                    raw, &ql_buf, &qh_buf, &sc_buf, &d_buf, n_rows, n_blocks, row_bytes, 0,
                )?;
                Ok(Qwen4MatrixWeight::Q6_K(CudaPackedQ6KParts {
                    ql: ql_buf.full_view(),
                    qh: qh_buf.full_view(),
                    scales: sc_buf.full_view(),
                    d: d_buf.full_view(),
                    n_rows,
                    n_cols,
                    byte_size: ql_bytes + qh_bytes + sc_bytes + d_bytes,
                }))
            }
            GgmlType::Q4_0 if n_cols % 32 == 0 => {
                let n_blocks = n_cols / 32;
                let row_bytes = n_blocks * 18;
                let qs_bytes = n_rows * n_blocks * 16;
                let sc_bytes = n_rows * n_blocks * 2;
                let qs_buf = self.alloc_buf(qs_bytes, label)?;
                let sc_buf = self.alloc_buf(sc_bytes, label)?;
                self.repack_q4_0_rows(raw, &qs_buf, &sc_buf, n_rows, n_blocks, row_bytes, 0)?;
                Ok(Qwen4MatrixWeight::Q4_0(CudaPackedQ4Parts {
                    qs: qs_buf.full_view(),
                    scales: sc_buf.full_view(),
                    n_rows,
                    n_cols,
                    byte_size: qs_bytes + sc_bytes,
                }))
            }
            GgmlType::BF16 => {
                let view = self.upload_bytes(raw, label)?;
                Ok(Qwen4MatrixWeight::BF16 {
                    view,
                    n_rows,
                    n_cols,
                    byte_size: raw.len(),
                })
            }
            GgmlType::F32 => {
                let view = self.upload_bytes(raw, label)?;
                Ok(Qwen4MatrixWeight::F32 {
                    view,
                    n_rows,
                    n_cols,
                    byte_size: raw.len(),
                })
            }
            GgmlType::F16 => {
                let qtype = CudaQuantType::F16;
                let view = self.upload_bytes(raw, label)?;
                Ok(Qwen4MatrixWeight::Raw {
                    qtype,
                    view,
                    n_rows,
                    n_cols,
                    byte_size: raw.len(),
                })
            }
            other => {
                let qtype = CudaQuantType::from_ggml(other)?;
                let view = self.upload_bytes(raw, label)?;
                Ok(Qwen4MatrixWeight::Raw {
                    qtype,
                    view,
                    n_rows,
                    n_cols,
                    byte_size: raw.len(),
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn repack_q8_0_rows(
        &mut self,
        raw: &[u8],
        qs_buf: &CudaBuffer,
        sc_buf: &CudaBuffer,
        n_rows: usize,
        n_blocks: usize,
        row_bytes: usize,
        dst_row_base: usize,
    ) -> Result<()> {
        let rows_per_chunk = (REPACK_CHUNK_BYTES / row_bytes.max(1)).max(1).min(n_rows);
        let mut r = 0usize;
        while r < n_rows {
            let cnt = (n_rows - r).min(rows_per_chunk);
            let chunk_bytes = cnt * row_bytes;
            let scratch = self.ensure_scratch(chunk_bytes)?;
            scratch.upload_sync(&self.stream, &raw[r * row_bytes..(r + cnt) * row_bytes])?;
            self.kernels.repack_q8_0(
                &self.stream,
                scratch.dev_ptr(),
                qs_buf.dev_ptr(),
                sc_buf.dev_ptr(),
                cnt as u32,
                n_blocks as u32,
                (dst_row_base + r) as u32,
            )?;
            self.stream.synchronize()?;
            r += cnt;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn repack_q4_k_rows(
        &mut self,
        raw: &[u8],
        qs_buf: &CudaBuffer,
        sc_buf: &CudaBuffer,
        dm_buf: &CudaBuffer,
        n_rows: usize,
        n_blocks: usize,
        row_bytes: usize,
        dst_row_base: usize,
    ) -> Result<()> {
        let rows_per_chunk = (REPACK_CHUNK_BYTES / row_bytes.max(1)).max(1).min(n_rows);
        let mut r = 0usize;
        while r < n_rows {
            let cnt = (n_rows - r).min(rows_per_chunk);
            let chunk_bytes = cnt * row_bytes;
            let scratch = self.ensure_scratch(chunk_bytes)?;
            scratch.upload_sync(&self.stream, &raw[r * row_bytes..(r + cnt) * row_bytes])?;
            self.kernels.repack_q4_k(
                &self.stream,
                scratch.dev_ptr(),
                qs_buf.dev_ptr(),
                sc_buf.dev_ptr(),
                dm_buf.dev_ptr(),
                cnt as u32,
                n_blocks as u32,
                (dst_row_base + r) as u32,
            )?;
            self.stream.synchronize()?;
            r += cnt;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn repack_q6_k_rows(
        &mut self,
        raw: &[u8],
        ql_buf: &CudaBuffer,
        qh_buf: &CudaBuffer,
        sc_buf: &CudaBuffer,
        d_buf: &CudaBuffer,
        n_rows: usize,
        n_blocks: usize,
        row_bytes: usize,
        dst_row_base: usize,
    ) -> Result<()> {
        let rows_per_chunk = (REPACK_CHUNK_BYTES / row_bytes.max(1)).max(1).min(n_rows);
        let mut r = 0usize;
        while r < n_rows {
            let cnt = (n_rows - r).min(rows_per_chunk);
            let chunk_bytes = cnt * row_bytes;
            let scratch = self.ensure_scratch(chunk_bytes)?;
            scratch.upload_sync(&self.stream, &raw[r * row_bytes..(r + cnt) * row_bytes])?;
            let row_off = dst_row_base + r;
            let ql_ptr = ql_buf.dev_ptr() + (row_off * n_blocks * CUDA_Q6K_QL_BYTES) as u64;
            let qh_ptr = qh_buf.dev_ptr() + (row_off * n_blocks * CUDA_Q6K_QH_BYTES) as u64;
            let sc_ptr = sc_buf.dev_ptr() + (row_off * n_blocks * CUDA_Q6K_SCALES_BYTES) as u64;
            let d_ptr = d_buf.dev_ptr() + (row_off * n_blocks * CUDA_Q6K_D_BYTES) as u64;
            self.kernels.repack_q6_k(
                &self.stream,
                scratch.dev_ptr(),
                ql_ptr,
                qh_ptr,
                sc_ptr,
                d_ptr,
                cnt as u32,
                n_blocks as u32,
            )?;
            self.stream.synchronize()?;
            r += cnt;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn repack_q4_0_rows(
        &mut self,
        raw: &[u8],
        qs_buf: &CudaBuffer,
        sc_buf: &CudaBuffer,
        n_rows: usize,
        n_blocks: usize,
        row_bytes: usize,
        dst_row_base: usize,
    ) -> Result<()> {
        let rows_per_chunk = (REPACK_CHUNK_BYTES / row_bytes.max(1)).max(1).min(n_rows);
        let mut r = 0usize;
        while r < n_rows {
            let cnt = (n_rows - r).min(rows_per_chunk);
            let chunk_bytes = cnt * row_bytes;
            let scratch = self.ensure_scratch(chunk_bytes)?;
            scratch.upload_sync(&self.stream, &raw[r * row_bytes..(r + cnt) * row_bytes])?;
            self.kernels.repack_q4_0(
                &self.stream,
                scratch.dev_ptr(),
                qs_buf.dev_ptr(),
                sc_buf.dev_ptr(),
                cnt as u32,
                n_blocks as u32,
                (dst_row_base + r) as u32,
            )?;
            self.stream.synchronize()?;
            r += cnt;
        }
        Ok(())
    }

    fn upload_nvfp4_moe_rows(
        &mut self,
        raw: &[u8],
        n_rows: usize,
        n_cols: usize,
        rows_per_exp: usize,
        tensor_scales: Option<CudaBufferView>,
        label: &str,
    ) -> Result<Qwen4MatrixWeight> {
        if n_cols % 64 != 0 {
            return Err(EngineError::InvalidArgument(format!(
                "NVFP4 tensor '{label}' n_cols={n_cols} must be a multiple of 64"
            )));
        }
        let n_blocks = n_cols / 64;
        let row_in_bytes = n_blocks * 36;
        let qs_row_bytes = n_cols / 2;
        let sc_row_bytes = n_cols / 16;
        let qs_bytes = n_rows * qs_row_bytes;
        let sc_bytes = n_rows * sc_row_bytes;
        let qs_buf = self.alloc_buf(qs_bytes, label)?;
        let sc_buf = self.alloc_buf(sc_bytes, label)?;

        // Repack GGML NVFP4 (64-elem blocks: d[4] + 4x8 split-half nibbles) into contiguous
        // interleaved-pair SoA qs [n_rows, n_cols/2] + ue4m3 scales [n_rows, n_cols/16] in 32 MiB chunks.
        let rows_per_chunk = (REPACK_CHUNK_BYTES / row_in_bytes.max(1)).max(1).min(n_rows);
        let mut qs_host = vec![0u8; rows_per_chunk * qs_row_bytes];
        let mut sc_host = vec![0u8; rows_per_chunk * sc_row_bytes];
        let mut r = 0usize;
        while r < n_rows {
            let cnt = (n_rows - r).min(rows_per_chunk);
            for lr in 0..cnt {
                let src_row = &raw[(r + lr) * row_in_bytes..(r + lr + 1) * row_in_bytes];
                let dst_q = &mut qs_host[lr * qs_row_bytes..(lr + 1) * qs_row_bytes];
                let dst_s = &mut sc_host[lr * sc_row_bytes..(lr + 1) * sc_row_bytes];
                for b in 0..n_blocks {
                    let blk = &src_row[b * 36..(b + 1) * 36];
                    for s in 0..4 {
                        dst_s[b * 4 + s] = blk[s];
                        let sq = &blk[4 + s * 8..4 + (s + 1) * 8];
                        let dq = &mut dst_q[(b * 4 + s) * 8..(b * 4 + s + 1) * 8];
                        for k in 0..4 {
                            let lo = sq[2 * k] & 0x0F;
                            let hi = sq[2 * k + 1] & 0x0F;
                            dq[k] = lo | (hi << 4);
                        }
                        for k in 0..4 {
                            let lo = sq[2 * k] >> 4;
                            let hi = sq[2 * k + 1] >> 4;
                            dq[4 + k] = lo | (hi << 4);
                        }
                    }
                }
            }
            let q_off = r * qs_row_bytes;
            let s_off = r * sc_row_bytes;
            qs_buf.upload_range_async(&self.stream, q_off, &qs_host[..cnt * qs_row_bytes])?;
            sc_buf.upload_range_async(&self.stream, s_off, &sc_host[..cnt * sc_row_bytes])?;
            self.stream.synchronize()?;
            r += cnt;
        }
        let ts_bytes = tensor_scales.as_ref().map_or(0, |v| v.len);
        Ok(Qwen4MatrixWeight::NVFP4(CudaPackedNvfp4Parts {
            qs: qs_buf.full_view(),
            scales: sc_buf.full_view(),
            tensor_scales,
            rows_per_exp,
            n_rows,
            n_cols,
            byte_size: qs_bytes + sc_bytes + ts_bytes,
        }))
    }

    /// Uploads a 3D MoE expert tensor slice `[d_in, d_out, exp_start..exp_start+exp_count]`
    /// as a single packed matrix of `exp_count * d_out` rows of width `d_in`.
    #[allow(clippy::too_many_arguments)]
    fn upload_moe_3d_slice(
        &mut self,
        gguf: &GgufFile,
        name: &str,
        d_in: usize,
        d_out: usize,
        total_experts: usize,
        exp_start: usize,
        exp_count: usize,
        evict: bool,
    ) -> Result<Qwen4MatrixWeight> {
        let info = gguf.require_tensor(name)?;
        if info.dims[0] as usize != d_in
            || info.dims[1] as usize != d_out
            || info.dims[2] as usize != total_experts
        {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{name}' dims {:?} != [{d_in}, {d_out}, {total_experts}]",
                info.dims
            )));
        }
        if exp_start + exp_count > total_experts || exp_count == 0 {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{name}' expert slice [{exp_start}..{}) out of bounds ({total_experts})",
                exp_start + exp_count
            )));
        }
        let raw = gguf.tensor_data(info);
        let row_bytes = info.ggml_type.row_byte_size(d_in as u64)?;
        let exp_bytes = d_out * row_bytes;
        let slice_raw = &raw[exp_start * exp_bytes..(exp_start + exp_count) * exp_bytes];
        let mat = if info.ggml_type == GgmlType::NVFP4 {
            let scale_name = name
                .strip_suffix(".weight")
                .map(|stem| format!("{stem}.scale"));
            let tensor_scales = if let Some(ref sn) = scale_name {
                if gguf.tensor(sn).is_some() {
                    let s_info = gguf.require_tensor(sn)?;
                    if s_info.n_elements() != total_experts {
                        return Err(EngineError::InvalidArgument(format!(
                            "tensor '{sn}' element count {} != expected {total_experts}",
                            s_info.n_elements()
                        )));
                    }
                    let f32s = gguf.dequantize_tensor(sn)?;
                    Some(self.upload_f32_slice(&f32s[exp_start..exp_start + exp_count], sn)?)
                } else {
                    None
                }
            } else {
                None
            };
            self.upload_nvfp4_moe_rows(
                slice_raw,
                exp_count * d_out,
                d_in,
                d_out,
                tensor_scales,
                name,
            )?
        } else {
            self.upload_matrix_rows(info.ggml_type, slice_raw, exp_count * d_out, d_in, name)?
        };
        if evict {
            self.evict_tensor_pages(gguf, raw);
        }
        Ok(mat)
    }

    /// Splits a fused `[d, 2 * moe_ff, total_experts]` gate+up MoE tensor slice
    /// `[exp_start..exp_start+exp_count)` into separate packed `gate_exps` and `up_exps` matrices.
    #[allow(clippy::too_many_arguments)]
    fn upload_fused_moe_gate_up_slice(
        &mut self,
        gguf: &GgufFile,
        info: &TensorInfo,
        d: usize,
        moe_ff: usize,
        total_experts: usize,
        exp_start: usize,
        exp_count: usize,
        evict: bool,
    ) -> Result<(Qwen4MatrixWeight, Qwen4MatrixWeight)> {
        if info.dims[0] as usize != d
            || info.dims[1] as usize != 2 * moe_ff
            || info.dims[2] as usize != total_experts
        {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{}' dims {:?} != [{d}, {}, {total_experts}]",
                info.name,
                info.dims,
                2 * moe_ff
            )));
        }
        if exp_start + exp_count > total_experts || exp_count == 0 {
            return Err(EngineError::InvalidArgument(format!(
                "tensor '{}' expert slice [{exp_start}..{}) out of bounds ({total_experts})",
                info.name,
                exp_start + exp_count
            )));
        }
        let raw = gguf.tensor_data(info);
        let row_bytes = info.ggml_type.row_byte_size(d as u64)?;
        let half_bytes = moe_ff * row_bytes;
        let exp_bytes = 2 * half_bytes;
        let mut gate_raw = Vec::with_capacity(exp_count * half_bytes);
        let mut up_raw = Vec::with_capacity(exp_count * half_bytes);
        for e in exp_start..(exp_start + exp_count) {
            let base = e * exp_bytes;
            gate_raw.extend_from_slice(&raw[base..base + half_bytes]);
            up_raw.extend_from_slice(&raw[base + half_bytes..base + exp_bytes]);
        }
        let g = self.upload_matrix_rows(
            info.ggml_type,
            &gate_raw,
            exp_count * moe_ff,
            d,
            &format!("{}:gate", info.name),
        )?;
        let u = self.upload_matrix_rows(
            info.ggml_type,
            &up_raw,
            exp_count * moe_ff,
            d,
            &format!("{}:up", info.name),
        )?;
        if evict {
            self.evict_tensor_pages(gguf, raw);
        }
        Ok((g, u))
    }

    /// Uploads GDN or QSA attention weights for `rank in {0, 1}` (sharded 50/50 when `symmetric_tp2`).
    fn load_attn_sharded(
        &mut self,
        gguf: &GgufFile,
        full_cfg: &Qwen4Config,
        layer_idx: usize,
        rank: usize,
        symmetric_tp2: bool,
        evict: bool,
    ) -> Result<Qwen4AttentionWeights> {
        let lcfg = &full_cfg.layers[layer_idx];
        let d = full_cfg.hidden_size;

        if lcfg.is_recurrent {
            let full_hk = full_cfg.ssm_group_count;
            let full_hv = full_cfg.ssm_time_step_rank;
            let hd_s = full_cfg.ssm_state_size;
            let d_conv = full_cfg.ssm_conv_kernel;
            let full_key_dim = full_cfg.ssm_key_dim();
            let full_val_dim = full_cfg.ssm_value_dim();
            let full_conv_ch = full_cfg.ssm_conv_channels();

            let (q_ranges, k_ranges, v_head_ranges, v_dim_ranges, loc_hv, loc_conv_ch) =
                if symmetric_tp2 {
                    let half_hk = full_hk / 2;
                    let groups = full_hv / full_hk;
                    let half_kdim = half_hk * hd_s;
                    let q_r = vec![(rank * half_kdim, half_kdim)];
                    let k_r = vec![(rank * half_kdim, half_kdim)];
                    let mut vh_r = Vec::with_capacity(groups);
                    let mut vd_r = Vec::with_capacity(groups);
                    for g in 0..groups {
                        let h_off = g * full_hk + rank * half_hk;
                        vh_r.push((h_off, half_hk));
                        vd_r.push((h_off * hd_s, half_kdim));
                    }
                    (q_r, k_r, vh_r, vd_r, full_hv / 2, full_conv_ch / 2)
                } else {
                    (
                        vec![(0, full_key_dim)],
                        vec![(0, full_key_dim)],
                        vec![(0, full_hv)],
                        vec![(0, full_val_dim)],
                        full_hv,
                        full_conv_ch,
                    )
                };

            let mut conv_ranges = Vec::with_capacity(2 + v_dim_ranges.len());
            conv_ranges.extend_from_slice(&q_ranges);
            for &(off, len) in &k_ranges {
                conv_ranges.push((full_key_dim + off, len));
            }
            for &(off, len) in &v_dim_ranges {
                conv_ranges.push((2 * full_key_dim + off, len));
            }

            let merged_qkvg_name = format!("blk.{layer_idx}.attn_qkv_gate.weight");
            let qkv_gate = if gguf.tensor(&merged_qkvg_name).is_some() {
                let mut qkvg_ranges = conv_ranges.clone();
                for &(off, len) in &v_dim_ranges {
                    qkvg_ranges.push((full_conv_ch + off, len));
                }
                Qwen4GdnQkvGate::Merged(self.upload_matrix_2d_submatrix(
                    gguf,
                    &merged_qkvg_name,
                    d,
                    full_conv_ch + full_val_dim,
                    &qkvg_ranges,
                    &[(0, d)],
                    evict,
                )?)
            } else {
                let qkv = self.upload_matrix_2d_submatrix(
                    gguf,
                    &format!("blk.{layer_idx}.attn_qkv.weight"),
                    d,
                    full_conv_ch,
                    &conv_ranges,
                    &[(0, d)],
                    evict,
                )?;
                let gate = self.upload_matrix_2d_submatrix(
                    gguf,
                    &format!("blk.{layer_idx}.attn_gate.weight"),
                    d,
                    full_val_dim,
                    &v_dim_ranges,
                    &[(0, d)],
                    evict,
                )?;
                Qwen4GdnQkvGate::Split { qkv, gate }
            };

            let merged_ba_name = format!("blk.{layer_idx}.ssm_beta_alpha.weight");
            let beta_alpha = if let Some(ba_info) = gguf.tensor(&merged_ba_name) {
                if ba_info.dims[0] as usize != d || ba_info.dims[1] as usize != 2 * full_hv {
                    return Err(EngineError::InvalidArgument(format!(
                        "tensor '{merged_ba_name}' dims {:?} != [{d}, {}]",
                        ba_info.dims,
                        2 * full_hv
                    )));
                }
                let mut ba_ranges = Vec::with_capacity(2 * v_head_ranges.len());
                ba_ranges.extend_from_slice(&v_head_ranges);
                for &(h_off, h_len) in &v_head_ranges {
                    ba_ranges.push((full_hv + h_off, h_len));
                }
                let mat = if ba_info.ggml_type == GgmlType::F32 {
                    self.upload_matrix_2d_submatrix(
                        gguf,
                        &merged_ba_name,
                        d,
                        2 * full_hv,
                        &ba_ranges,
                        &[(0, d)],
                        evict,
                    )?
                } else {
                    let f32s = gguf.dequantize_tensor(&merged_ba_name)?;
                    let mut sliced = Vec::with_capacity(2 * loc_hv * d);
                    for &(r_off, r_len) in &ba_ranges {
                        sliced.extend_from_slice(&f32s[r_off * d..(r_off + r_len) * d]);
                    }
                    let view = self.upload_f32_slice(&sliced, &merged_ba_name)?;
                    let byte_size = std::mem::size_of_val(sliced.as_slice());
                    Qwen4MatrixWeight::F32 {
                        view,
                        n_rows: 2 * loc_hv,
                        n_cols: d,
                        byte_size,
                    }
                };
                Qwen4GdnBetaAlpha::Merged(mat)
            } else {
                let beta = self.upload_matrix_2d_submatrix(
                    gguf,
                    &format!("blk.{layer_idx}.ssm_beta.weight"),
                    d,
                    full_hv,
                    &v_head_ranges,
                    &[(0, d)],
                    evict,
                )?;
                let alpha = self.upload_matrix_2d_submatrix(
                    gguf,
                    &format!("blk.{layer_idx}.ssm_alpha.weight"),
                    d,
                    full_hv,
                    &v_head_ranges,
                    &[(0, d)],
                    evict,
                )?;
                Qwen4GdnBetaAlpha::Split { beta, alpha }
            };

            let conv_name = format!("blk.{layer_idx}.ssm_conv1d.weight");
            let conv_info = gguf.require_tensor(&conv_name)?;
            if conv_info.dims[0] as usize != d_conv
                || conv_info.n_elements() != d_conv * full_conv_ch
            {
                return Err(EngineError::InvalidArgument(format!(
                    "tensor '{conv_name}' dims {:?} != [{d_conv}, {full_conv_ch}]",
                    conv_info.dims
                )));
            }
            let conv_f32 = gguf.dequantize_tensor(&conv_name)?;
            let conv1d = if symmetric_tp2 {
                let mut sliced = Vec::with_capacity(loc_conv_ch * d_conv);
                for &(c_off, c_len) in &conv_ranges {
                    sliced.extend_from_slice(&conv_f32[c_off * d_conv..(c_off + c_len) * d_conv]);
                }
                self.upload_f32_slice(&sliced, &conv_name)?
            } else {
                self.upload_f32_slice(&conv_f32, &conv_name)?
            };

            let dt_bias = self.upload_1d_f32_ranges(
                gguf,
                &format!("blk.{layer_idx}.ssm_dt.bias"),
                full_hv,
                &v_head_ranges,
            )?;
            let ssm_a = self.upload_1d_f32_ranges(
                gguf,
                &format!("blk.{layer_idx}.ssm_a"),
                full_hv,
                &v_head_ranges,
            )?;
            let ssm_norm =
                self.upload_1d_f32(gguf, &format!("blk.{layer_idx}.ssm_norm.weight"), hd_s)?;
            let ssm_out = self.upload_matrix_2d_submatrix(
                gguf,
                &format!("blk.{layer_idx}.ssm_out.weight"),
                full_val_dim,
                d,
                &[(0, d)],
                &v_dim_ranges,
                evict,
            )?;

            Ok(Qwen4AttentionWeights::Gdn(Qwen4GdnWeights {
                qkv_gate,
                beta_alpha,
                conv1d,
                dt_bias,
                ssm_a,
                ssm_norm,
                ssm_out,
            }))
        } else {
            let full_nh = full_cfg.n_heads;
            let full_nkv = full_cfg.n_kv_heads;
            let hd = full_cfg.head_dim;
            let vd = full_cfg.value_dim;
            let loc_nh = if symmetric_tp2 { full_nh / 2 } else { full_nh };
            let loc_nkv = if symmetric_tp2 { full_nkv / 2 } else { full_nkv };

            let q_name = format!("blk.{layer_idx}.attn_q.weight");
            let k_name = format!("blk.{layer_idx}.attn_k.weight");
            let v_name = format!("blk.{layer_idx}.attn_v.weight");
            let full_q_rows = full_nh * 2 * hd;
            let full_k_rows = full_nkv * hd;
            let full_v_rows = full_nkv * vd;
            let q_rows = loc_nh * 2 * hd;
            let k_rows = loc_nkv * hd;
            let v_rows = loc_nkv * vd;
            let q_row_off = if symmetric_tp2 { rank * q_rows } else { 0 };
            let k_row_off = if symmetric_tp2 { rank * k_rows } else { 0 };
            let v_row_off = if symmetric_tp2 { rank * v_rows } else { 0 };

            let q_info = gguf.require_tensor(&q_name)?;
            let k_info = gguf.require_tensor(&k_name)?;
            let v_info = gguf.require_tensor(&v_name)?;
            for (name, info, rows) in [
                (&q_name, q_info, full_q_rows),
                (&k_name, k_info, full_k_rows),
                (&v_name, v_info, full_v_rows),
            ] {
                if info.dims[0] as usize != d || info.dims[1] as usize != rows {
                    return Err(EngineError::InvalidArgument(format!(
                        "tensor '{name}' dims {:?} != [{d}, {rows}]",
                        info.dims
                    )));
                }
            }

            let (attn_qkv, attn_q, attn_k, attn_v) = if hd == vd
                && d % 32 == 0
                && q_info.ggml_type == GgmlType::Q8_0
                && k_info.ggml_type == GgmlType::Q8_0
                && v_info.ggml_type == GgmlType::Q8_0
            {
                let total_rows = q_rows + k_rows + v_rows;
                let n_blocks = d / 32;
                let row_bytes = n_blocks * 34;
                let qkv_label = format!("blk.{layer_idx}.attn_qkv");
                let qs_buf = self.alloc_buf(total_rows * n_blocks * 32, &qkv_label)?;
                let sc_buf = self.alloc_buf(total_rows * n_blocks * 2, &qkv_label)?;
                let q_raw = gguf.tensor_data(q_info);
                let k_raw = gguf.tensor_data(k_info);
                let v_raw = gguf.tensor_data(v_info);
                self.repack_q8_0_rows(
                    &q_raw[q_row_off * row_bytes..(q_row_off + q_rows) * row_bytes],
                    &qs_buf,
                    &sc_buf,
                    q_rows,
                    n_blocks,
                    row_bytes,
                    0,
                )?;
                self.repack_q8_0_rows(
                    &k_raw[k_row_off * row_bytes..(k_row_off + k_rows) * row_bytes],
                    &qs_buf,
                    &sc_buf,
                    k_rows,
                    n_blocks,
                    row_bytes,
                    q_rows,
                )?;
                self.repack_q8_0_rows(
                    &v_raw[v_row_off * row_bytes..(v_row_off + v_rows) * row_bytes],
                    &qs_buf,
                    &sc_buf,
                    v_rows,
                    n_blocks,
                    row_bytes,
                    q_rows + k_rows,
                )?;
                if evict {
                    self.evict_tensor_pages(gguf, q_raw);
                    self.evict_tensor_pages(gguf, k_raw);
                    self.evict_tensor_pages(gguf, v_raw);
                }
                let qs_full = qs_buf.full_view();
                let sc_full = sc_buf.full_view();
                let mk = |row_off: usize, rows: usize| -> Result<Qwen4MatrixWeight> {
                    let qs_bytes = rows * n_blocks * 32;
                    let sc_bytes = rows * n_blocks * 2;
                    Ok(Qwen4MatrixWeight::Q8_0(CudaPackedQ8_0Parts {
                        qs: qs_full.slice(row_off * n_blocks * 32, qs_bytes)?,
                        scales: sc_full.slice(row_off * n_blocks * 2, sc_bytes)?,
                        n_rows: rows,
                        n_cols: d,
                        byte_size: qs_bytes + sc_bytes,
                    }))
                };
                (
                    Some(mk(0, total_rows)?),
                    mk(0, q_rows)?,
                    mk(q_rows, k_rows)?,
                    mk(q_rows + k_rows, v_rows)?,
                )
            } else if hd == vd
                && d % 32 == 0
                && q_info.ggml_type == GgmlType::Q4_0
                && k_info.ggml_type == GgmlType::Q4_0
                && v_info.ggml_type == GgmlType::Q4_0
            {
                let total_rows = q_rows + k_rows + v_rows;
                let n_blocks = d / 32;
                let row_bytes = n_blocks * 18;
                let qkv_label = format!("blk.{layer_idx}.attn_qkv");
                let qs_buf = self.alloc_buf(total_rows * n_blocks * 16, &qkv_label)?;
                let sc_buf = self.alloc_buf(total_rows * n_blocks * 2, &qkv_label)?;
                let q_raw = gguf.tensor_data(q_info);
                let k_raw = gguf.tensor_data(k_info);
                let v_raw = gguf.tensor_data(v_info);
                self.repack_q4_0_rows(
                    &q_raw[q_row_off * row_bytes..(q_row_off + q_rows) * row_bytes],
                    &qs_buf,
                    &sc_buf,
                    q_rows,
                    n_blocks,
                    row_bytes,
                    0,
                )?;
                self.repack_q4_0_rows(
                    &k_raw[k_row_off * row_bytes..(k_row_off + k_rows) * row_bytes],
                    &qs_buf,
                    &sc_buf,
                    k_rows,
                    n_blocks,
                    row_bytes,
                    q_rows,
                )?;
                self.repack_q4_0_rows(
                    &v_raw[v_row_off * row_bytes..(v_row_off + v_rows) * row_bytes],
                    &qs_buf,
                    &sc_buf,
                    v_rows,
                    n_blocks,
                    row_bytes,
                    q_rows + k_rows,
                )?;
                if evict {
                    self.evict_tensor_pages(gguf, q_raw);
                    self.evict_tensor_pages(gguf, k_raw);
                    self.evict_tensor_pages(gguf, v_raw);
                }
                let qs_full = qs_buf.full_view();
                let sc_full = sc_buf.full_view();
                let mk = |row_off: usize, rows: usize| -> Result<Qwen4MatrixWeight> {
                    let qs_bytes = rows * n_blocks * 16;
                    let sc_bytes = rows * n_blocks * 2;
                    Ok(Qwen4MatrixWeight::Q4_0(CudaPackedQ4Parts {
                        qs: qs_full.slice(row_off * n_blocks * 16, qs_bytes)?,
                        scales: sc_full.slice(row_off * n_blocks * 2, sc_bytes)?,
                        n_rows: rows,
                        n_cols: d,
                        byte_size: qs_bytes + sc_bytes,
                    }))
                };
                (
                    Some(mk(0, total_rows)?),
                    mk(0, q_rows)?,
                    mk(q_rows, k_rows)?,
                    mk(q_rows + k_rows, v_rows)?,
                )
            } else {
                let q = self.upload_matrix_2d_submatrix(
                    gguf,
                    &q_name,
                    d,
                    full_q_rows,
                    &[(q_row_off, q_rows)],
                    &[(0, d)],
                    evict,
                )?;
                let k = self.upload_matrix_2d_submatrix(
                    gguf,
                    &k_name,
                    d,
                    full_k_rows,
                    &[(k_row_off, k_rows)],
                    &[(0, d)],
                    evict,
                )?;
                let v = self.upload_matrix_2d_submatrix(
                    gguf,
                    &v_name,
                    d,
                    full_v_rows,
                    &[(v_row_off, v_rows)],
                    &[(0, d)],
                    evict,
                )?;
                (None, q, k, v)
            };

            let attn_q_norm =
                self.upload_1d_f32(gguf, &format!("blk.{layer_idx}.attn_q_norm.weight"), hd)?;
            let attn_k_norm =
                self.upload_1d_f32(gguf, &format!("blk.{layer_idx}.attn_k_norm.weight"), hd)?;
            let out_col_len = loc_nh * vd;
            let out_col_off = if symmetric_tp2 { rank * out_col_len } else { 0 };
            let attn_output = self.upload_matrix_2d_submatrix(
                gguf,
                &format!("blk.{layer_idx}.attn_output.weight"),
                full_nh * vd,
                d,
                &[(0, d)],
                &[(out_col_off, out_col_len)],
                evict,
            )?;

            let indexer = if lcfg.compress_ratio > 0 {
                let idx_nh = full_cfg.indexer_n_heads;
                let idx_hd = full_cfg.indexer_head_dim;
                let q_proj = self.upload_matrix_2d_submatrix(
                    gguf,
                    &format!("blk.{layer_idx}.indexer.q_proj.weight"),
                    d,
                    idx_nh * idx_hd,
                    &[(0, idx_nh * idx_hd)],
                    &[(0, d)],
                    evict,
                )?;
                let k_proj = self.upload_matrix_2d_submatrix(
                    gguf,
                    &format!("blk.{layer_idx}.indexer.k_proj.weight"),
                    d,
                    idx_hd,
                    &[(0, idx_hd)],
                    &[(0, d)],
                    evict,
                )?;
                let q_norm = self.upload_1d_f32(
                    gguf,
                    &format!("blk.{layer_idx}.indexer.q_norm.weight"),
                    idx_hd,
                )?;
                let k_norm = self.upload_1d_f32(
                    gguf,
                    &format!("blk.{layer_idx}.indexer.k_norm.weight"),
                    idx_hd,
                )?;
                Some(Qwen4IndexerWeights {
                    q_proj,
                    k_proj,
                    q_norm,
                    k_norm,
                })
            } else {
                None
            };

            Ok(Qwen4AttentionWeights::Qsa(Qwen4QsaWeights {
                attn_qkv,
                attn_q,
                attn_k,
                attn_v,
                attn_q_norm,
                attn_k_norm,
                attn_output,
                indexer,
            }))
        }
    }

    fn load_shexp_sharded(
        &mut self,
        gguf: &GgufFile,
        full_cfg: &Qwen4Config,
        layer_idx: usize,
        rank: usize,
        symmetric_tp2: bool,
        evict: bool,
    ) -> Result<(
        CudaBufferView,
        Qwen4MatrixWeight,
        Qwen4MatrixWeight,
        Qwen4MatrixWeight,
    )> {
        let d = full_cfg.hidden_size;
        let full_sh = full_cfg.shared_expert_ff;
        let loc_sh = if symmetric_tp2 { full_sh / 2 } else { full_sh };
        let sh_off = if symmetric_tp2 { rank * loc_sh } else { 0 };
        let gate_inp = self.upload_1d_f32(
            gguf,
            &format!("blk.{layer_idx}.ffn_gate_inp_shexp.weight"),
            d,
        )?;
        let gate = self.upload_matrix_2d_submatrix(
            gguf,
            &format!("blk.{layer_idx}.ffn_gate_shexp.weight"),
            d,
            full_sh,
            &[(sh_off, loc_sh)],
            &[(0, d)],
            evict,
        )?;
        let up = self.upload_matrix_2d_submatrix(
            gguf,
            &format!("blk.{layer_idx}.ffn_up_shexp.weight"),
            d,
            full_sh,
            &[(sh_off, loc_sh)],
            &[(0, d)],
            evict,
        )?;
        let down = self.upload_matrix_2d_submatrix(
            gguf,
            &format!("blk.{layer_idx}.ffn_down_shexp.weight"),
            full_sh,
            d,
            &[(0, d)],
            &[(sh_off, loc_sh)],
            evict,
        )?;
        Ok((gate_inp, gate, up, down))
    }

    /// Uploads the peer GPU's sharded `TP2 + EP2` (or `EP=2` fallback) weights for one layer.
    fn load_peer_moe_layer(
        &mut self,
        gguf: &GgufFile,
        full_cfg: &Qwen4Config,
        layer_idx: usize,
        exp_start: usize,
        exp_count: usize,
        symmetric_tp2: bool,
    ) -> Result<Qwen4TpPeerLayer> {
        let d = full_cfg.hidden_size;
        let n_exp = full_cfg.n_experts;
        let moe_ff = full_cfg.expert_ff;
        let attn = if symmetric_tp2 {
            Some(self.load_attn_sharded(gguf, full_cfg, layer_idx, 1, true, true)?)
        } else {
            None
        };
        let router = Some(self.upload_matrix_2d_submatrix(
            gguf,
            &format!("blk.{layer_idx}.ffn_gate_inp.weight"),
            d,
            n_exp,
            &[(0, n_exp)],
            &[(0, d)],
            true,
        )?);
        let shexp = if symmetric_tp2 {
            let (gate_inp, gate, up, down) =
                self.load_shexp_sharded(gguf, full_cfg, layer_idx, 1, true, true)?;
            Some(Qwen4TpPeerShexp {
                gate_inp,
                gate,
                up,
                down,
            })
        } else {
            None
        };
        let fused_gu_name = format!("blk.{layer_idx}.ffn_gate_up_exps.weight");
        let (gate_exps, up_exps) = if let Some(info) = gguf.tensor(&fused_gu_name) {
            self.upload_fused_moe_gate_up_slice(
                gguf, info, d, moe_ff, n_exp, exp_start, exp_count, true,
            )?
        } else {
            let g = self.upload_moe_3d_slice(
                gguf,
                &format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                d,
                moe_ff,
                n_exp,
                exp_start,
                exp_count,
                true,
            )?;
            let u = self.upload_moe_3d_slice(
                gguf,
                &format!("blk.{layer_idx}.ffn_up_exps.weight"),
                d,
                moe_ff,
                n_exp,
                exp_start,
                exp_count,
                true,
            )?;
            (g, u)
        };
        let down_exps = self.upload_moe_3d_slice(
            gguf,
            &format!("blk.{layer_idx}.ffn_down_exps.weight"),
            moe_ff,
            d,
            n_exp,
            exp_start,
            exp_count,
            true,
        )?;
        Ok(Qwen4TpPeerLayer {
            attn,
            router,
            shexp,
            gate_exps,
            up_exps,
            down_exps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_hc_weights(
        &mut self,
        gguf: &GgufFile,
        norm_name: &str,
        merged_down_inject_name: Option<&str>,
        split_down_name: &str,
        split_inject_name: Option<&str>,
        up_name: &str,
        hc_dim: usize,
        hc_lr: usize,
        hc: usize,
    ) -> Result<Qwen4HcWeights> {
        let norm = self.upload_1d_f32(gguf, norm_name, hc_dim)?;
        let down_proj = if let Some(merged_name) = merged_down_inject_name {
            if gguf.tensor(merged_name).is_some() {
                let w = self.upload_matrix_2d(gguf, merged_name, hc_dim, hc_lr + hc)?;
                Qwen4HcDownProj::Merged(w)
            } else {
                let down = self.upload_matrix_2d(gguf, split_down_name, hc_dim, hc_lr)?;
                let inject = match split_inject_name {
                    Some(inj_name) => Some(self.upload_matrix_2d(gguf, inj_name, hc_dim, hc)?),
                    None => None,
                };
                Qwen4HcDownProj::Split { down, inject }
            }
        } else {
            let down = self.upload_matrix_2d(gguf, split_down_name, hc_dim, hc_lr)?;
            let inject = match split_inject_name {
                Some(inj_name) => Some(self.upload_matrix_2d(gguf, inj_name, hc_dim, hc)?),
                None => None,
            };
            Qwen4HcDownProj::Split { down, inject }
        };
        let up = self.upload_matrix_2d(gguf, up_name, hc_lr, hc_dim)?;
        Ok(Qwen4HcWeights {
            norm,
            down_proj,
            up,
        })
    }

    fn load_layer(
        &mut self,
        gguf: &GgufFile,
        config: &Qwen4Config,
        layer_idx: usize,
        local_n_exp: usize,
        symmetric_tp2: bool,
        evict_moe: bool,
    ) -> Result<Qwen4LayerWeights> {
        let lcfg = &config.layers[layer_idx];
        let d = config.hidden_size;
        let hc = config.hc_count;
        let hc_dim = config.hc_dim();
        let hc_lr = config.hc_low_rank;

        let ple = if lcfg.has_ple {
            let ple_dim = config.ple_dim();
            let ple_k_name = format!("blk.{layer_idx}.ple_key.weight");
            let ple_v_name = format!("blk.{layer_idx}.ple_value.weight");
            let k_info = gguf.require_tensor(&ple_k_name)?;
            let v_info = gguf.require_tensor(&ple_v_name)?;
            if k_info.dims[0] as usize != ple_dim || k_info.dims[1] as usize != hc_dim {
                return Err(EngineError::InvalidArgument(format!(
                    "tensor '{ple_k_name}' dims {:?} != [{ple_dim}, {hc_dim}]",
                    k_info.dims
                )));
            }
            if v_info.dims[0] as usize != ple_dim || v_info.dims[1] as usize != d {
                return Err(EngineError::InvalidArgument(format!(
                    "tensor '{ple_v_name}' dims {:?} != [{ple_dim}, {d}]",
                    v_info.dims
                )));
            }
            let (ple_kv, ple_key, ple_value) = if ple_dim % 32 == 0
                && k_info.ggml_type == GgmlType::Q8_0
                && v_info.ggml_type == GgmlType::Q8_0
            {
                let total_rows = hc_dim + d;
                let n_blocks = ple_dim / 32;
                let row_bytes = n_blocks * 34;
                let label = format!("blk.{layer_idx}.ple_kv");
                let qs_buf = self.alloc_buf(total_rows * n_blocks * 32, &label)?;
                let sc_buf = self.alloc_buf(total_rows * n_blocks * 2, &label)?;
                let k_raw = gguf.tensor_data(k_info);
                let v_raw = gguf.tensor_data(v_info);
                self.repack_q8_0_rows(k_raw, &qs_buf, &sc_buf, hc_dim, n_blocks, row_bytes, 0)?;
                self.repack_q8_0_rows(
                    v_raw,
                    &qs_buf,
                    &sc_buf,
                    d,
                    n_blocks,
                    row_bytes,
                    hc_dim,
                )?;
                self.evict_tensor_pages(gguf, k_raw);
                self.evict_tensor_pages(gguf, v_raw);
                let qs_full = qs_buf.full_view();
                let sc_full = sc_buf.full_view();
                let mk = |row_off: usize, rows: usize| -> Result<Qwen4MatrixWeight> {
                    let qs_bytes = rows * n_blocks * 32;
                    let sc_bytes = rows * n_blocks * 2;
                    Ok(Qwen4MatrixWeight::Q8_0(CudaPackedQ8_0Parts {
                        qs: qs_full.slice(row_off * n_blocks * 32, qs_bytes)?,
                        scales: sc_full.slice(row_off * n_blocks * 2, sc_bytes)?,
                        n_rows: rows,
                        n_cols: ple_dim,
                        byte_size: qs_bytes + sc_bytes,
                    }))
                };
                (
                    Some(mk(0, total_rows)?),
                    mk(0, hc_dim)?,
                    mk(hc_dim, d)?,
                )
            } else if ple_dim % 32 == 0
                && k_info.ggml_type == GgmlType::Q4_0
                && v_info.ggml_type == GgmlType::Q4_0
            {
                let total_rows = hc_dim + d;
                let n_blocks = ple_dim / 32;
                let row_bytes = n_blocks * 18;
                let label = format!("blk.{layer_idx}.ple_kv");
                let qs_buf = self.alloc_buf(total_rows * n_blocks * 16, &label)?;
                let sc_buf = self.alloc_buf(total_rows * n_blocks * 2, &label)?;
                let k_raw = gguf.tensor_data(k_info);
                let v_raw = gguf.tensor_data(v_info);
                self.repack_q4_0_rows(k_raw, &qs_buf, &sc_buf, hc_dim, n_blocks, row_bytes, 0)?;
                self.repack_q4_0_rows(
                    v_raw,
                    &qs_buf,
                    &sc_buf,
                    d,
                    n_blocks,
                    row_bytes,
                    hc_dim,
                )?;
                self.evict_tensor_pages(gguf, k_raw);
                self.evict_tensor_pages(gguf, v_raw);
                let qs_full = qs_buf.full_view();
                let sc_full = sc_buf.full_view();
                let mk = |row_off: usize, rows: usize| -> Result<Qwen4MatrixWeight> {
                    let qs_bytes = rows * n_blocks * 16;
                    let sc_bytes = rows * n_blocks * 2;
                    Ok(Qwen4MatrixWeight::Q4_0(CudaPackedQ4Parts {
                        qs: qs_full.slice(row_off * n_blocks * 16, qs_bytes)?,
                        scales: sc_full.slice(row_off * n_blocks * 2, sc_bytes)?,
                        n_rows: rows,
                        n_cols: ple_dim,
                        byte_size: qs_bytes + sc_bytes,
                    }))
                };
                (
                    Some(mk(0, total_rows)?),
                    mk(0, hc_dim)?,
                    mk(hc_dim, d)?,
                )
            } else {
                let ple_key = self.upload_matrix_2d(gguf, &ple_k_name, ple_dim, hc_dim)?;
                let ple_value = self.upload_matrix_2d(gguf, &ple_v_name, ple_dim, d)?;
                (None, ple_key, ple_value)
            };
            let norm_key =
                self.upload_1d_f32(gguf, &format!("blk.{layer_idx}.ple_norm_key.weight"), hc_dim)?;
            let norm_query = self.upload_1d_f32(
                gguf,
                &format!("blk.{layer_idx}.ple_norm_query.weight"),
                hc_dim,
            )?;
            let norm_conv = self.upload_1d_f32(
                gguf,
                &format!("blk.{layer_idx}.ple_norm_conv.weight"),
                hc_dim,
            )?;
            let conv1d_f16 = self.upload_ple_conv1d_f16(
                gguf,
                &format!("blk.{layer_idx}.ple_conv1d.weight"),
                config.ple_conv_kernel,
                hc_dim,
            )?;
            Some(Qwen4PleWeights {
                ple_key,
                ple_value,
                ple_kv,
                norm_key,
                norm_query,
                norm_conv,
                conv1d_f16,
            })
        } else {
            None
        };

        let hc_attn = self.load_hc_weights(
            gguf,
            &format!("blk.{layer_idx}.hc_attn_norm.weight"),
            Some(&format!("blk.{layer_idx}.hc_attn_down_inject.weight")),
            &format!("blk.{layer_idx}.hc_attn_down.weight"),
            Some(&format!("blk.{layer_idx}.hc_attn_inject.weight")),
            &format!("blk.{layer_idx}.hc_attn_up.weight"),
            hc_dim,
            hc_lr,
            hc,
        )?;

        let attn = self.load_attn_sharded(gguf, config, layer_idx, 0, symmetric_tp2, evict_moe)?;

        let hc_ffn = self.load_hc_weights(
            gguf,
            &format!("blk.{layer_idx}.hc_ffn_norm.weight"),
            Some(&format!("blk.{layer_idx}.hc_ffn_down_inject.weight")),
            &format!("blk.{layer_idx}.hc_ffn_down.weight"),
            Some(&format!("blk.{layer_idx}.hc_ffn_inject.weight")),
            &format!("blk.{layer_idx}.hc_ffn_up.weight"),
            hc_dim,
            hc_lr,
            hc,
        )?;

        let n_exp = config.n_experts;
        let moe_ff = config.expert_ff;

        let router = self.upload_matrix_2d_submatrix(
            gguf,
            &format!("blk.{layer_idx}.ffn_gate_inp.weight"),
            d,
            n_exp,
            &[(0, n_exp)],
            &[(0, d)],
            evict_moe,
        )?;

        let fused_gu_name = format!("blk.{layer_idx}.ffn_gate_up_exps.weight");
        let (gate_exps, up_exps) = if let Some(info) = gguf.tensor(&fused_gu_name) {
            self.upload_fused_moe_gate_up_slice(
                gguf, info, d, moe_ff, n_exp, 0, local_n_exp, evict_moe,
            )?
        } else {
            let g = self.upload_moe_3d_slice(
                gguf,
                &format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                d,
                moe_ff,
                n_exp,
                0,
                local_n_exp,
                evict_moe,
            )?;
            let u = self.upload_moe_3d_slice(
                gguf,
                &format!("blk.{layer_idx}.ffn_up_exps.weight"),
                d,
                moe_ff,
                n_exp,
                0,
                local_n_exp,
                evict_moe,
            )?;
            (g, u)
        };
        let down_exps = self.upload_moe_3d_slice(
            gguf,
            &format!("blk.{layer_idx}.ffn_down_exps.weight"),
            moe_ff,
            d,
            n_exp,
            0,
            local_n_exp,
            evict_moe,
        )?;

        let (shexp_gate_inp, shexp_gate, shexp_up, shexp_down) =
            self.load_shexp_sharded(gguf, config, layer_idx, 0, symmetric_tp2, evict_moe)?;

        Ok(Qwen4LayerWeights {
            layer_idx,
            ple,
            hc_attn,
            attn,
            hc_ffn,
            moe: Qwen4MoeWeights {
                router,
                local_n_experts: local_n_exp,
                gate_exps,
                up_exps,
                down_exps,
                tp_peer_layer: None,
                shexp_gate_inp,
                shexp_gate,
                shexp_up,
                shexp_down,
            },
        })
    }
}

impl Qwen4Weights {
    pub fn load_from_gguf(device: CudaDevice, path: impl AsRef<Path>) -> Result<Self> {
        Self::load_from_gguf_with_options(device, path, None, true)
    }

    pub fn load_from_gguf_with_ple(
        device: CudaDevice,
        path: impl AsRef<Path>,
        ple_path: Option<&Path>,
    ) -> Result<Self> {
        Self::load_from_gguf_with_options(device, path, ple_path, true)
    }

    pub fn load_from_gguf_with_options(
        device: CudaDevice,
        path: impl AsRef<Path>,
        ple_path: Option<&Path>,
        load_mtp: bool,
    ) -> Result<Self> {
        Self::load_from_gguf_with_tp(device, path, ple_path, load_mtp, 1)
    }

    pub fn load_from_gguf_with_tp(
        device: CudaDevice,
        path: impl AsRef<Path>,
        ple_path: Option<&Path>,
        load_mtp: bool,
        tp_size: usize,
    ) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open_with_ple(path, ple_path)?);
        Self::load_from_gguf_file_with_tp(device, gguf, load_mtp, tp_size)
    }

    pub fn load_from_gguf_file(device: CudaDevice, gguf: Arc<GgufFile>) -> Result<Self> {
        Self::load_from_gguf_file_with_tp(device, gguf, true, 1)
    }

    pub fn load_from_gguf_file_with_options(
        device: CudaDevice,
        gguf: Arc<GgufFile>,
        load_mtp: bool,
    ) -> Result<Self> {
        Self::load_from_gguf_file_with_tp(device, gguf, load_mtp, 1)
    }

    pub fn load_from_gguf_file_with_tp(
        device: CudaDevice,
        gguf: Arc<GgufFile>,
        load_mtp: bool,
        tp_size: usize,
    ) -> Result<Self> {
        if tp_size != 1 && tp_size != 2 {
            return Err(EngineError::InvalidArgument(format!(
                "Qwen4 --tp supports 1 or 2, got {tp_size}"
            )));
        }
        let env_no_mtp = std::env::var("LOOPY_QWEN4_NO_MTP")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
        let load_mtp = load_mtp && !env_no_mtp;
        let config = Qwen4Config::from_gguf(&gguf)?;
        let param_stats = config.estimate_params(&gguf);
        let d = config.hidden_size;
        let hc = config.hc_count;
        let hc_dim = config.hc_dim();
        let hc_lr = config.hc_low_rank;

        let (local_n_exp, peer_n_exp, dev1_id_opt) = if tp_size == 2 {
            if config.n_experts < 2 {
                return Err(EngineError::InvalidArgument(format!(
                    "Qwen4 --tp 2 requires n_experts >= 2, got {}",
                    config.n_experts
                )));
            }
            let dev_count = CudaDevice::device_count()?;
            if dev_count < 2 {
                return Err(EngineError::InvalidArgument(format!(
                    "Qwen4 --tp 2 requires >= 2 CUDA GPUs, found {dev_count}"
                )));
            }
            let dev0_id = device.info().device_id;
            let dev1_id = (dev0_id + 1) % dev_count;
            let local = config.n_experts / 2;
            (local, config.n_experts - local, Some(dev1_id))
        } else {
            (config.n_experts, 0usize, None)
        };
        let evict_moe = tp_size == 1;
        let symmetric_tp2 = tp_size == 2 && can_tp2_symmetric(&config);
        let local_config = if symmetric_tp2 {
            make_tp2_local_config(&config)
        } else {
            config.clone()
        };
        device.set_current()?;

        let mut up = Qwen4Uploader::new(device.clone(), &gguf)?;

        let token_embd =
            up.upload_matrix_2d(&gguf, "token_embd.weight", d, config.vocab_size)?;
        let token_embd_raw = match &token_embd {
            Qwen4MatrixWeight::Q8_0(_) | Qwen4MatrixWeight::Q6_K(_) => None,
            Qwen4MatrixWeight::BF16 { view, .. } => Some((CudaQuantType::BF16, view.clone())),
            Qwen4MatrixWeight::F32 { view, .. } => Some((CudaQuantType::F32, view.clone())),
            _ => {
                let info = gguf.require_tensor("token_embd.weight")?;
                let qt = CudaQuantType::from_ggml(info.ggml_type)?;
                let view = up.upload_bytes(gguf.tensor_data(info), "token_embd.raw")?;
                Some((qt, view))
            }
        };

        let output_weight = if gguf.tensor("output.weight").is_some() {
            Some(up.upload_matrix_2d(&gguf, "output.weight", d, config.vocab_size)?)
        } else {
            None
        };
        let output_weight_raw = match output_weight.as_ref() {
            Some(Qwen4MatrixWeight::Q8_0(_)) | Some(Qwen4MatrixWeight::Q6_K(_)) => None,
            Some(Qwen4MatrixWeight::BF16 { view, .. }) => Some((CudaQuantType::BF16, view.clone())),
            Some(Qwen4MatrixWeight::F32 { view, .. }) => Some((CudaQuantType::F32, view.clone())),
            Some(_) => {
                let info = gguf.require_tensor("output.weight")?;
                let qt = CudaQuantType::from_ggml(info.ggml_type)?;
                let view = up.upload_bytes(gguf.tensor_data(info), "output.raw")?;
                Some((qt, view))
            }
            None => token_embd_raw.clone(),
        };
        let lm_head_bp4 = if lmh_exact_prune_enabled() {
            if let Qwen4MatrixWeight::Q8_0(p) = output_weight.as_ref().unwrap_or(&token_embd) {
                if p.n_cols == 2048 {
                    let w_hi_buf = up.alloc_buf(p.n_rows * (p.n_cols / 2), "lm_head.bp4.hi")?;
                    let r_norm_buf = up.alloc_buf(p.n_rows * 2, "lm_head.bp4.rnorm")?;
                    up.kernels.qwen4_split_q8_0_bitplane4(
                        &up.stream,
                        p.qs.dev_ptr(),
                        p.scales.dev_ptr(),
                        p.n_rows as u32,
                        p.n_cols as u32,
                        w_hi_buf.dev_ptr(),
                        r_norm_buf.dev_ptr(),
                    )?;
                    Some(Qwen4BitPlane4 {
                        w_hi: w_hi_buf.full_view(),
                        r_norm: r_norm_buf.full_view(),
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let output_hc = up.load_hc_weights(
            &gguf,
            "output_hc_norm.weight",
            None,
            "output_hc_down.weight",
            None,
            "output_hc_up.weight",
            hc_dim,
            hc_lr,
            hc,
        )?;

        let mut trunk_layers = Vec::with_capacity(config.n_trunk_layers);
        for i in 0..config.n_trunk_layers {
            trunk_layers.push(up.load_layer(
                &gguf,
                &config,
                i,
                local_n_exp,
                symmetric_tp2,
                evict_moe,
            )?);
        }

        let mut mtp = if load_mtp && config.has_mtp() {
            let m = config.n_trunk_layers;
            let enorm = up.upload_1d_f32(&gguf, &format!("blk.{m}.nextn.enorm.weight"), d)?;
            let hnorm =
                up.upload_1d_f32(&gguf, &format!("blk.{m}.nextn.hnorm.weight"), hc_dim)?;
            let eh_proj = up.upload_matrix_2d(
                &gguf,
                &format!("blk.{m}.nextn.eh_proj.weight"),
                2 * d,
                d,
            )?;
            let layer = up.load_layer(&gguf, &config, m, local_n_exp, symmetric_tp2, evict_moe)?;
            let hc_head = up.load_hc_weights(
                &gguf,
                &format!("blk.{m}.nextn.hc_head_norm.weight"),
                None,
                &format!("blk.{m}.nextn.hc_head_down.weight"),
                None,
                &format!("blk.{m}.nextn.hc_head_up.weight"),
                hc_dim,
                hc_lr,
                hc,
            )?;
            Some(Qwen4MtpWeights {
                enorm,
                hnorm,
                eh_proj,
                layer,
                hc_head,
            })
        } else {
            None
        };

        // Ensure all GPU 0 repack kernels complete before dropping raw_scratch or switching device.
        up.stream.synchronize()?;
        up.raw_scratch = None;

        // Zero-NCCL Native CUDA P2P Symmetric `TP2 + EP2` (`--tp 2`, with automatic `EP=2` fallback):
        let (tp_peer, peer_owned_bufs, peer_vram_bytes) = if let Some(dev1_id) = dev1_id_opt {
            let dev0_id = device.info().device_id;
            let dev1 = CudaDevice::new(dev1_id)?;
            let p2p_ok = device.enable_peer_access(&dev1).unwrap_or(false);
            let peer_res: Result<(Vec<Qwen4TpPeerLayer>, Option<Qwen4TpPeerLayer>, Vec<Arc<CudaBuffer>>, u64)> = (|| {
                dev1.set_current()?;
                let mut up1 = Qwen4Uploader::new(dev1.clone(), &gguf)?;
                let mut peer_layers = Vec::with_capacity(config.n_trunk_layers);
                for i in 0..config.n_trunk_layers {
                    peer_layers.push(up1.load_peer_moe_layer(
                        &gguf,
                        &config,
                        i,
                        local_n_exp,
                        peer_n_exp,
                        symmetric_tp2,
                    )?);
                }
                let peer_mtp = if mtp.is_some() {
                    Some(up1.load_peer_moe_layer(
                        &gguf,
                        &config,
                        config.n_trunk_layers,
                        local_n_exp,
                        peer_n_exp,
                        symmetric_tp2,
                    )?)
                } else {
                    None
                };
                up1.stream.synchronize()?;
                Ok((peer_layers, peer_mtp, up1.owned_bufs, up1.vram_bytes))
            })();
            // Always restore GPU 0 as active device before returning or propagating errors.
            let restore_rc = unsafe { loopy_cuda::ffi::loopy_cuda_set_device(dev0_id) };
            let (peer_layers, peer_mtp, p_bufs, p_vram) = peer_res?;
            loopy_cuda::ffi::check_cuda(restore_rc)?;
            for (lw, pl) in trunk_layers.iter_mut().zip(peer_layers.iter()) {
                lw.moe.tp_peer_layer = Some(pl.clone());
            }
            if let (Some(ref mut m), Some(pl)) = (mtp.as_mut(), peer_mtp.as_ref()) {
                m.layer.moe.tp_peer_layer = Some(pl.clone());
            }
            let mode_tag = if symmetric_tp2 { "TP2+EP2" } else { "EP=2" };
            eprintln!(
                "[qwen4-apex] tp=2 {mode_tag} ready: gpu{dev0_id}={:.2} GiB (exp 0..{}), gpu{dev1_id}={:.2} GiB (exp {}..{}), p2p_bar={}",
                up.vram_bytes as f64 / (1u64 << 30) as f64,
                local_n_exp,
                p_vram as f64 / (1u64 << 30) as f64,
                local_n_exp,
                config.n_experts,
                p2p_ok
            );
            (
                Some(Arc::new(Qwen4TpPeer {
                    device: dev1,
                    dev0_id,
                    dev1_id,
                    p2p_ok,
                    symmetric_tp2,
                    exp_offset: local_n_exp,
                    n_exp_local: peer_n_exp,
                    layers: peer_layers,
                    mtp_layer: peer_mtp,
                })),
                p_bufs,
                p_vram,
            )
        } else {
            (None, Vec::new(), 0u64)
        };

        // Evict dead GPU-weight mmap pages from Linux page cache across ALL shards and keep
        // the host-resident PLE table warm + MADV_RANDOM so host RAM suffers zero NVMe thrashing.
        let mut ple_gpu = None;
        let t_opt = std::time::Instant::now();
        let mut fadv_evicted = 0usize;
        let mut madv_evicted = 0usize;
        let mut warmed_bytes = 0usize;
        for sidx in 0..gguf.shard_count() {
            let shard_raw = gguf.shard_raw_bytes(sidx);
            let is_ple_shard = up.ple_loc.as_ref().is_some_and(|(ps, _)| *ps == sidx);
            if is_ple_shard {
                let ple_range = up.ple_loc.as_ref().unwrap().1.clone();
                if let Some(file) = gguf.shard_file(sidx) {
                    fadv_evicted += evict_file_cache_outside(file, shard_raw.len(), ple_range.clone());
                }
                let rep = optimize_mmap_for_host_table(shard_raw, ple_range);
                madv_evicted += rep.evicted_bytes;
                warmed_bytes += rep.warmed_bytes;
            } else {
                if let Some(file) = gguf.shard_file(sidx) {
                    fadv_evicted += evict_file_cache_outside(file, shard_raw.len(), 0..0);
                }
                if up.shard_file_backed[sidx] {
                    madv_evicted += evict_uploaded_tensor_pages(shard_raw, shard_raw, None, true);
                }
            }
        }
        if let Some((ple_shard_idx, ple_range)) = up.ple_loc.clone() {
            if std::env::var_os("LOOPY_VERBOSE").is_some() {
                eprintln!(
                    "[loopy] mmap optimize {:.2}s (shards={}, fadvise {:.1} GiB, madvise {:.1} GiB, warmed {:.1} GiB)",
                    t_opt.elapsed().as_secs_f64(),
                    gguf.shard_count(),
                    fadv_evicted as f64 / (1u64 << 30) as f64,
                    madv_evicted as f64 / (1u64 << 30) as f64,
                    warmed_bytes as f64 / (1u64 << 30) as f64
                );
            }
            ple_gpu = Self::try_pin_ple(&mut up, &gguf, &config, ple_shard_idx, ple_range);
        }

        Ok(Self {
            device,
            gguf,
            config: local_config,
            param_stats,
            ple_gpu,
            owned_bufs: up.owned_bufs,
            vram_bytes: up.vram_bytes,
            tp_peer,
            peer_owned_bufs,
            peer_vram_bytes,
            token_embd,
            token_embd_raw,
            output_weight,
            output_weight_raw,
            lm_head_bp4,
            output_hc,
            trunk_layers,
            mtp,
        })
    }

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }

    /// Pinned, device-mapped PLE table when the zero-copy GPU gather is available.
    pub fn ple_gpu(&self) -> Option<&Qwen4PleGpu> {
        self.ple_gpu.as_ref()
    }

    /// Registers `[lo, hi)` as 1 GiB chunks from up to 8 threads (driver pinning of ~3.4M
    /// pages is the slow part of load). Chunks only form one contiguous device range when
    /// the device alias equals the host address (UVA), so otherwise fall back to a single
    /// registration.
    fn register_parallel(lo: usize, hi: usize) -> loopy_cuda::Result<Vec<HostRegistration>> {
        const CHUNK: usize = 1 << 30;
        let ranges: Vec<(usize, usize)> = (lo..hi)
            .step_by(CHUNK)
            .map(|s| (s, (s + CHUNK).min(hi)))
            .collect();
        if ranges.len() > 1 {
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 8);
            let per = ranges.len().div_ceil(n_threads);
            let results: Vec<loopy_cuda::Result<HostRegistration>> = std::thread::scope(|sc| {
                let handles: Vec<_> = ranges
                    .chunks(per)
                    .map(|group| {
                        sc.spawn(move || {
                            group
                                .iter()
                                .map(|&(a, b)| unsafe {
                                    HostRegistration::register_readonly(a as *const u8, b - a)
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
            });
            let mut regs = Vec::with_capacity(results.len());
            let mut ok = true;
            for (r, &(a, _)) in results.into_iter().zip(&ranges) {
                match r {
                    Ok(reg) => {
                        ok &= reg.dev_ptr() == a as u64;
                        regs.push(reg);
                    }
                    Err(_) => ok = false,
                }
            }
            if ok && regs.len() == ranges.len() {
                return Ok(regs);
            }
            drop(regs);

            // Retry 1 GiB chunks sequentially so the driver doesn't spike 8-way pin_user_pages
            // under tight host RAM pressure before giving up on chunked UVA pinning.
            let mut seq_regs = Vec::with_capacity(ranges.len());
            let mut seq_ok = true;
            for &(a, b) in &ranges {
                match unsafe { HostRegistration::register_readonly(a as *const u8, b - a) } {
                    Ok(reg) => {
                        seq_ok &= reg.dev_ptr() == a as u64;
                        seq_regs.push(reg);
                    }
                    Err(_) => {
                        seq_ok = false;
                        break;
                    }
                }
            }
            if seq_ok && seq_regs.len() == ranges.len() {
                return Ok(seq_regs);
            }
            drop(seq_regs);
        }
        Ok(vec![unsafe { HostRegistration::register_readonly(lo as *const u8, hi - lo)? }])
    }

    /// Pins the host PLE table (`cudaHostRegister`, read-only, mapped) so it can never be
    /// paged out and decode can gather rows on the GPU. Returns `None` (CPU gather fallback)
    /// when disabled with `LOOPY_QWEN4_PLE_GPU=0`, the row type is unsupported, host RAM is
    /// too small to keep the table locked, or registration fails.
    fn try_pin_ple(
        up: &mut Qwen4Uploader,
        gguf: &GgufFile,
        config: &Qwen4Config,
        ple_shard_idx: usize,
        ple_range: Range<usize>,
    ) -> Option<Qwen4PleGpu> {
        if std::env::var("LOOPY_QWEN4_PLE_GPU").is_ok_and(|v| v == "0")
            || std::env::var("LOOPY_QWEN4_PLE_STREAM")
                .ok()
                .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
        {
            return None;
        }
        let table = gguf.tensor("per_layer_token_embd.weight")?;
        let ggml_type = match table.ggml_type {
            GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::F8_E4M3
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::IQ4_NL => table.ggml_type as i32,
            _ => return None,
        };
        if table.dims.len() < 2 || table.dims[0] as usize != config.ple_head_dim {
            return None;
        }
        let row_bytes = table.ggml_type.row_byte_size(table.dims[0]).ok()?;
        let n_rows = table.dims[1];
        let len = ple_range.end - ple_range.start;
        if total_host_ram_bytes().is_some_and(|total| len.saturating_add(4 << 30) > total) {
            return None;
        }
        let n_heads = config.ple_n_heads();
        if config.ple_layer_multipliers.len() < config.ple_ngram_size
            || config.ple_head_offsets.len() != n_heads
            || config.ple_head_vocab_sizes.len() != n_heads
        {
            return None;
        }
        let scale = match gguf.tensor("per_layer_token_embd.scale") {
            Some(info) => {
                let mut v = [0.0f32; 1];
                dequantize_row(info.ggml_type, gguf.tensor_data(info), &mut v).ok()?;
                v[0]
            }
            None => 1.0,
        };

        let raw = gguf.shard_raw_bytes(ple_shard_idx);
        let ps = 4096usize;
        let base = raw.as_ptr() as usize;
        let addr = base + ple_range.start;
        let lo = (addr & !(ps - 1)).max(base);
        let hi = (addr + len + ps - 1) & !(ps - 1);
        let t0 = std::time::Instant::now();
        let regs = match Self::register_parallel(lo, hi) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[loopy] PLE table pin failed ({e}); using CPU PLE gather");
                return None;
            }
        };
        let table_dev = regs[0].dev_ptr() + (addr - lo) as u64;

        let mut params: Vec<u64> = Vec::with_capacity(config.ple_ngram_size + 2 * n_heads);
        params.extend_from_slice(&config.ple_layer_multipliers[..config.ple_ngram_size]);
        params.extend_from_slice(&config.ple_head_offsets);
        params.extend_from_slice(&config.ple_head_vocab_sizes);
        let bytes = unsafe {
            std::slice::from_raw_parts(params.as_ptr() as *const u8, params.len() * 8)
        };
        let params = up.upload_bytes(bytes, "qwen4_ple_hash_params").ok()?;
        if std::env::var_os("LOOPY_VERBOSE").is_some() {
            eprintln!(
                "[loopy] pinned PLE table {:.2} GiB in {:.2}s for GPU gather",
                len as f64 / (1u64 << 30) as f64,
                t0.elapsed().as_secs_f64()
            );
        }
        Some(Qwen4PleGpu {
            _regs: regs,
            table_dev,
            ggml_type,
            row_bytes: row_bytes as u64,
            n_rows,
            scale,
            params,
        })
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    pub fn param_stats(&self) -> &ParamStats {
        &self.param_stats
    }

    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    pub fn peer_vram_bytes(&self) -> u64 {
        self.peer_vram_bytes
    }

    pub fn tp_peer(&self) -> Option<&Qwen4TpPeer> {
        self.tp_peer.as_deref()
    }

    pub fn tp_size(&self) -> usize {
        if self.tp_peer.is_some() { 2 } else { 1 }
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn lm_head(&self) -> &Qwen4MatrixWeight {
        self.output_weight.as_ref().unwrap_or(&self.token_embd)
    }

    /// Reads a single host-side embedding row (used for diagnostic tests if needed).
    pub fn embedding_row_f32(&self, token_id: u32) -> Result<Vec<f32>> {
        let info = self.gguf.require_tensor("token_embd.weight")?;
        let d = self.config.hidden_size;
        let idx = token_id as usize;
        if idx >= self.config.vocab_size {
            return Err(EngineError::InvalidArgument(format!(
                "token_id {token_id} out of range (vocab {})",
                self.config.vocab_size
            )));
        }
        let row_bytes = info.ggml_type.row_byte_size(d as u64)?;
        let raw = self.gguf.tensor_data(info);
        let mut out = vec![0.0f32; d];
        dequantize_row(
            info.ggml_type,
            &raw[idx * row_bytes..(idx + 1) * row_bytes],
            &mut out,
        )?;
        Ok(out)
    }

    /// Approximate active weight bytes read per single-token decode step (for bandwidth reporting).
    pub fn active_bytes_per_token(&self) -> usize {
        self.param_stats.active_bytes_per_token
    }

    /// Prevents unused field warning on `owned_bufs` while keeping device allocations alive.
    pub fn buffer_count(&self) -> usize {
        self.owned_bufs.len() + self.peer_owned_bufs.len()
    }
}
