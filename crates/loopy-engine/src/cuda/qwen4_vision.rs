//! CUDA Multimodal Vision runtime for Qwen4-35B-A3B (`mmproj-BF16.gguf` / `F16` / `F32`).

use std::sync::Arc;

use half::bf16;
use loopy_cuda::qwen4_vision::{
    Q4VisBatchItem, Q4VisDesc, Q4VisionContext, Q4V_F32_FFN_DN_B, Q4V_F32_FFN_UP_B,
    Q4V_F32_LN1_B, Q4V_F32_LN1_W, Q4V_F32_LN2_B, Q4V_F32_LN2_W, Q4V_F32_MM0_B, Q4V_F32_MM2_B,
    Q4V_F32_OUT_B, Q4V_F32_PATCH_B, Q4V_F32_POST_LN_B, Q4V_F32_POST_LN_W, Q4V_F32_POS_TABLE,
    Q4V_F32_QKV_B, Q4V_MAT_FFN_DN, Q4V_MAT_FFN_UP, Q4V_MAT_MM0, Q4V_MAT_MM2, Q4V_MAT_OUT,
    Q4V_MAT_PATCH_STATIC, Q4V_MAT_PATCH_T0, Q4V_MAT_PATCH_T1, Q4V_MAT_QKV,
};
use loopy_gguf::{dequantize_tensor_to_f32, GgmlType, GgufFile};

use crate::error::{EngineError, Result};
use crate::qwen4_mm::{
    decode_qwen4_rgb, default_qwen4_max_image_tokens, Qwen4DecodedRgb, Qwen4ImageSpan,
    Qwen4RawMedia, QWEN4_MERGE_SIZE, QWEN4_PATCH_SIZE, QWEN4_POS_GRID,
};

fn vis_tensor_err(name: &str, reason: impl Into<String>) -> EngineError {
    EngineError::TensorError {
        name: name.to_string(),
        reason: reason.into(),
    }
}

fn read_f32_vec(gguf: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>> {
    let info = gguf.require_tensor(name)?;
    if info.n_elements() != expected {
        return Err(vis_tensor_err(
            name,
            format!("expected {expected} elements, got {:?}", info.dims),
        ));
    }
    Ok(dequantize_tensor_to_f32(
        info.ggml_type,
        gguf.tensor_data(info),
        expected,
    )?)
}

fn read_bf16_mat(gguf: &GgufFile, name: &str, rows: usize, cols: usize) -> Result<Vec<u16>> {
    let info = gguf.require_tensor(name)?;
    let expected = rows * cols;
    if info.dims[0] as usize != cols || info.n_elements() != expected {
        return Err(vis_tensor_err(
            name,
            format!("expected GGML [{cols}, {rows}], got {:?}", info.dims),
        ));
    }
    let raw = gguf.tensor_data(info);
    if info.ggml_type == GgmlType::BF16 {
        return Ok(raw
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect());
    }
    let vals = dequantize_tensor_to_f32(info.ggml_type, raw, expected)?;
    Ok(vals
        .into_iter()
        .map(|v| bf16::from_f32(v).to_bits())
        .collect())
}

pub struct CudaQwen4Vision {
    ctx: Q4VisionContext,
    llm_dim: usize,
    max_image_tokens: u32,
    max_patches: u32,
}

impl CudaQwen4Vision {
    pub fn load(mmproj: &GgufFile, llm_dim: usize) -> Result<Self> {
        let n_layers = mmproj.get_u32("clip.vision.block_count").unwrap_or(27) as usize;
        let hidden = mmproj
            .get_u32("clip.vision.embedding_length")
            .unwrap_or(1152) as usize;
        let ff_raw = mmproj
            .get_u32("clip.vision.feed_forward_length")
            .unwrap_or(4304) as usize;
        let ff_pad = (ff_raw + 63) & !63; // 4304 -> 4352 (exact multiple of 64 for BF16 MMA)
        let n_heads = mmproj
            .get_u32("clip.vision.attention.head_count")
            .unwrap_or(16) as usize;
        if n_heads == 0 || hidden % n_heads != 0 {
            return Err(EngineError::InvalidConfig(format!(
                "invalid Qwen4 vision hidden={hidden} / n_heads={n_heads}"
            )));
        }
        let head_dim = hidden / n_heads;
        if head_dim != 72 {
            return Err(EngineError::Unsupported(format!(
                "unsupported Qwen4 vision head_dim={head_dim} (expected 72)"
            )));
        }
        let patch_size = mmproj
            .get_u32("clip.vision.patch_size")
            .unwrap_or(QWEN4_PATCH_SIZE);
        let merge_size = mmproj
            .get_u32("clip.vision.spatial_merge_size")
            .unwrap_or(QWEN4_MERGE_SIZE);
        if patch_size != QWEN4_PATCH_SIZE || merge_size != QWEN4_MERGE_SIZE {
            return Err(EngineError::Unsupported(format!(
                "unsupported Qwen4 vision patch_size={patch_size}, merge_size={merge_size}"
            )));
        }
        let ln_eps = mmproj
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-6);

        let pos_info = mmproj.require_tensor("v.position_embd.weight")?;
        let n_pos_entries = pos_info.dims[1] as usize;
        let pos_grid = (n_pos_entries as f64).sqrt().round() as u32;
        if (pos_grid * pos_grid) as usize != n_pos_entries {
            return Err(vis_tensor_err(
                "v.position_embd.weight",
                format!("non-square position table entries={n_pos_entries}"),
            ));
        }

        let proj_dim = hidden * (merge_size as usize) * (merge_size as usize); // 4608
        let max_image_tokens = default_qwen4_max_image_tokens();
        let batch_tokens = std::env::var("LOOPY_QWEN4_VIS_BATCH_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(max_image_tokens)
            .max(max_image_tokens);
        let max_patches = batch_tokens * merge_size * merge_size;

        let desc = Q4VisDesc {
            n_layers: n_layers as u32,
            hidden: hidden as u32,
            ff_raw: ff_raw as u32,
            ff_pad: ff_pad as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            patch_size,
            merge_size,
            pos_grid: if pos_grid > 0 { pos_grid } else { QWEN4_POS_GRID },
            proj_dim: proj_dim as u32,
            llm_dim: llm_dim as u32,
            max_patches,
            ln_eps,
            rope_theta: 10_000.0,
        };
        let mut ctx = Q4VisionContext::new(&desc)?;

        // Patch Conv3d weights: v.patch_embd.weight (+ optional .1 for temporal=2) -> [hidden, 768] BF16
        let patch_in = 3 * (patch_size as usize) * (patch_size as usize); // 768
        let w_p0 = read_f32_vec(mmproj, "v.patch_embd.weight", hidden * patch_in)?;
        let w_p1 = if mmproj.tensor("v.patch_embd.weight.1").is_some() {
            Some(read_f32_vec(mmproj, "v.patch_embd.weight.1", hidden * patch_in)?)
        } else {
            None
        };
        let mut patch_static = vec![0u16; hidden * patch_in];
        let mut patch_t0 = vec![0u16; hidden * patch_in];
        let mut patch_t1 = vec![0u16; hidden * patch_in];
        for i in 0..(hidden * patch_in) {
            let v0 = w_p0[i];
            let v1 = w_p1.as_ref().map_or(0.0, |p1| p1[i]);
            patch_static[i] = bf16::from_f32(v0 + v1).to_bits();
            patch_t0[i] = bf16::from_f32(v0).to_bits();
            patch_t1[i] = bf16::from_f32(v1).to_bits();
        }
        ctx.upload_bf16(Q4V_MAT_PATCH_STATIC, 0, &patch_static)?;
        ctx.upload_bf16(Q4V_MAT_PATCH_T0, 0, &patch_t0)?;
        ctx.upload_bf16(Q4V_MAT_PATCH_T1, 0, &patch_t1)?;
        ctx.upload_f32(
            Q4V_F32_PATCH_B,
            0,
            &read_f32_vec(mmproj, "v.patch_embd.bias", hidden)?,
        )?;
        ctx.upload_f32(
            Q4V_F32_POS_TABLE,
            0,
            &read_f32_vec(mmproj, "v.position_embd.weight", n_pos_entries * hidden)?,
        )?;

        // 27 ViT blocks (pad FFN intermediate 4304 -> 4352 with exact zeros)
        for il in 0..n_layers {
            let pfx = format!("v.blk.{il}");
            ctx.upload_f32(
                Q4V_F32_LN1_W,
                il as u32,
                &read_f32_vec(mmproj, &format!("{pfx}.ln1.weight"), hidden)?,
            )?;
            ctx.upload_f32(
                Q4V_F32_LN1_B,
                il as u32,
                &read_f32_vec(mmproj, &format!("{pfx}.ln1.bias"), hidden)?,
            )?;
            ctx.upload_bf16(
                Q4V_MAT_QKV,
                il as u32,
                &read_bf16_mat(mmproj, &format!("{pfx}.attn_qkv.weight"), 3 * hidden, hidden)?,
            )?;
            ctx.upload_f32(
                Q4V_F32_QKV_B,
                il as u32,
                &read_f32_vec(mmproj, &format!("{pfx}.attn_qkv.bias"), 3 * hidden)?,
            )?;
            ctx.upload_bf16(
                Q4V_MAT_OUT,
                il as u32,
                &read_bf16_mat(mmproj, &format!("{pfx}.attn_out.weight"), hidden, hidden)?,
            )?;
            ctx.upload_f32(
                Q4V_F32_OUT_B,
                il as u32,
                &read_f32_vec(mmproj, &format!("{pfx}.attn_out.bias"), hidden)?,
            )?;
            ctx.upload_f32(
                Q4V_F32_LN2_W,
                il as u32,
                &read_f32_vec(mmproj, &format!("{pfx}.ln2.weight"), hidden)?,
            )?;
            ctx.upload_f32(
                Q4V_F32_LN2_B,
                il as u32,
                &read_f32_vec(mmproj, &format!("{pfx}.ln2.bias"), hidden)?,
            )?;

            // Pad ffn_up [ff_raw, hidden] -> [ff_pad, hidden] and ffn_up.bias [ff_raw] -> [ff_pad]
            let up_raw = read_bf16_mat(mmproj, &format!("{pfx}.ffn_up.weight"), ff_raw, hidden)?;
            let mut up_pad = vec![0u16; ff_pad * hidden];
            up_pad[..ff_raw * hidden].copy_from_slice(&up_raw);
            ctx.upload_bf16(Q4V_MAT_FFN_UP, il as u32, &up_pad)?;

            let up_b_raw = read_f32_vec(mmproj, &format!("{pfx}.ffn_up.bias"), ff_raw)?;
            let mut up_b_pad = vec![0.0f32; ff_pad];
            up_b_pad[..ff_raw].copy_from_slice(&up_b_raw);
            ctx.upload_f32(Q4V_F32_FFN_UP_B, il as u32, &up_b_pad)?;

            // Pad ffn_down [hidden, ff_raw] -> [hidden, ff_pad]
            let dn_raw = read_bf16_mat(mmproj, &format!("{pfx}.ffn_down.weight"), hidden, ff_raw)?;
            let mut dn_pad = vec![0u16; hidden * ff_pad];
            for r in 0..hidden {
                dn_pad[r * ff_pad..r * ff_pad + ff_raw]
                    .copy_from_slice(&dn_raw[r * ff_raw..(r + 1) * ff_raw]);
            }
            ctx.upload_bf16(Q4V_MAT_FFN_DN, il as u32, &dn_pad)?;
            ctx.upload_f32(
                Q4V_F32_FFN_DN_B,
                il as u32,
                &read_f32_vec(mmproj, &format!("{pfx}.ffn_down.bias"), hidden)?,
            )?;
        }

        // Post-LN + 2-layer Merger MLP (mm.0: 4608->4608 + GELU, mm.2: 4608->2048)
        ctx.upload_f32(
            Q4V_F32_POST_LN_W,
            0,
            &read_f32_vec(mmproj, "v.post_ln.weight", hidden)?,
        )?;
        ctx.upload_f32(
            Q4V_F32_POST_LN_B,
            0,
            &read_f32_vec(mmproj, "v.post_ln.bias", hidden)?,
        )?;
        ctx.upload_bf16(
            Q4V_MAT_MM0,
            0,
            &read_bf16_mat(mmproj, "mm.0.weight", proj_dim, proj_dim)?,
        )?;
        ctx.upload_f32(
            Q4V_F32_MM0_B,
            0,
            &read_f32_vec(mmproj, "mm.0.bias", proj_dim)?,
        )?;
        ctx.upload_bf16(
            Q4V_MAT_MM2,
            0,
            &read_bf16_mat(mmproj, "mm.2.weight", llm_dim, proj_dim)?,
        )?;
        ctx.upload_f32(
            Q4V_F32_MM2_B,
            0,
            &read_f32_vec(mmproj, "mm.2.bias", llm_dim)?,
        )?;

        Ok(Self {
            ctx,
            llm_dim,
            max_image_tokens,
            max_patches,
        })
    }

    pub fn vram_bytes(&self) -> u64 {
        self.ctx.vram_bytes()
    }

    /// Encodes a slice of raw static images and/or 2-frame video temporal pairs into
    /// `[n_merged, llm_dim]` F32 visual embedding spans, automatically chunking to `max_patches`.
    pub fn encode_raw_media(&mut self, items: &[Qwen4RawMedia]) -> Result<Vec<Qwen4ImageSpan>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        // Decode static images to raw RGB8 (video pairs are already decoded RGB8).
        let mut decoded_imgs: Vec<Option<Qwen4DecodedRgb>> = Vec::with_capacity(items.len());
        for it in items {
            if it.temporal_pair.is_some() {
                decoded_imgs.push(None);
            } else {
                let d = decode_qwen4_rgb(&it.bytes, self.max_image_tokens)?;
                if d.n_merged != it.n_merged || d.grid_h != it.grid_h || d.grid_w != it.grid_w {
                    return Err(EngineError::InvalidArgument(format!(
                        "Qwen4 vision token mismatch: expected {} ({}x{}), decoded {} ({}x{})",
                        it.n_merged, it.grid_h, it.grid_w, d.n_merged, d.grid_h, d.grid_w
                    )));
                }
                decoded_imgs.push(Some(d));
            }
        }

        let mut spans = Vec::with_capacity(items.len());
        let mut start = 0usize;
        while start < items.len() {
            let mut end = start;
            let mut batch_patches = 0u32;
            let mut batch_merged = 0usize;
            while end < items.len() {
                let np = items[end].grid_h * items[end].grid_w;
                if np > self.max_patches {
                    return Err(EngineError::InvalidArgument(format!(
                        "image patches {np} exceed ViT workspace limit {}",
                        self.max_patches
                    )));
                }
                if end > start && batch_patches + np > self.max_patches {
                    break;
                }
                batch_patches += np;
                batch_merged += items[end].n_merged;
                end += 1;
            }

            let mut batch_items = Vec::with_capacity(end - start);
            for i in start..end {
                if let Some(pair) = items[i].temporal_pair.as_ref() {
                    batch_items.push(Q4VisBatchItem {
                        rgb_t0: pair.rgb_t0.as_ptr(),
                        rgb_t1: pair.rgb_t1.as_ptr(),
                        orig_h: pair.orig_h,
                        orig_w: pair.orig_w,
                        grid_h: items[i].grid_h,
                        grid_w: items[i].grid_w,
                    });
                } else {
                    let dec = decoded_imgs[i].as_ref().expect("decoded image");
                    batch_items.push(Q4VisBatchItem {
                        rgb_t0: dec.rgb.as_ptr(),
                        rgb_t1: std::ptr::null(),
                        orig_h: dec.orig_h,
                        orig_w: dec.orig_w,
                        grid_h: dec.grid_h,
                        grid_w: dec.grid_w,
                    });
                }
            }

            let mut flat_out = vec![0.0f32; batch_merged * self.llm_dim];
            self.ctx.encode_batch(&batch_items, &mut flat_out)?;

            let mut tok_cursor = 0usize;
            for i in start..end {
                let nt = items[i].n_merged;
                let lo = tok_cursor * self.llm_dim;
                let hi = (tok_cursor + nt) * self.llm_dim;
                spans.push(Qwen4ImageSpan {
                    token_offset: items[i].token_offset,
                    n_tokens: nt,
                    ph: items[i].ph,
                    pw: items[i].pw,
                    embeds: Arc::new(flat_out[lo..hi].to_vec()),
                });
                tok_cursor += nt;
            }
            start = end;
        }

        Ok(spans)
    }
}
