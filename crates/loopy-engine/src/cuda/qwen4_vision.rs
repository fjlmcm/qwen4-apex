//! CUDA Multimodal Vision runtime for Qwen4-35B-A3B (`mmproj-BF16.gguf` / `F16` / `F32`).

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use half::bf16;
use loopy_cuda::qwen4_vision::{
    Q4VisBatchItem, Q4VisDesc, Q4VisionContext, Q4V_F32_FFN_DN_B, Q4V_F32_FFN_UP_B,
    Q4V_F32_LN1_B, Q4V_F32_LN1_W, Q4V_F32_LN2_B, Q4V_F32_LN2_W, Q4V_F32_MM0_B, Q4V_F32_MM2_B,
    Q4V_F32_OUT_B, Q4V_F32_PATCH_B, Q4V_F32_POST_LN_B, Q4V_F32_POST_LN_W, Q4V_F32_POS_TABLE,
    Q4V_F32_QKV_B, Q4V_MAT_FFN_DN, Q4V_MAT_FFN_UP, Q4V_MAT_MM0, Q4V_MAT_MM2, Q4V_MAT_OUT,
    Q4V_MAT_PATCH_STATIC, Q4V_MAT_PATCH_T0, Q4V_MAT_PATCH_T1, Q4V_MAT_QKV,
};
use loopy_cuda::{CudaBuffer, CudaDevice, CudaStream};
use loopy_gguf::{dequantize_tensor_to_f32, GgmlType, GgufFile};

use crate::error::{EngineError, Result};
use crate::qwen4_mm::{
    decode_qwen4_rgb, default_qwen4_max_image_tokens, qwen4_media_content_hash, Qwen4DecodedRgb,
    Qwen4ImageSpan, Qwen4RawMedia, QWEN4_MERGE_SIZE, QWEN4_PATCH_SIZE, QWEN4_POS_GRID,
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

struct VitCacheEntry {
    embeds: Arc<Vec<f32>>,
    n_tokens: usize,
    ph: u32,
    pw: u32,
}

struct VitGpuCacheEntry {
    buf: Arc<CudaBuffer>,
    n_tokens: usize,
    ph: u32,
    pw: u32,
}

pub struct CudaQwen4Vision {
    ctx: Q4VisionContext,
    llm_dim: usize,
    max_image_tokens: u32,
    max_patches: u32,
    embed_cache: HashMap<u64, VitCacheEntry>,
    embed_cache_lru: VecDeque<u64>,
    gpu_embed_cache: HashMap<u64, VitGpuCacheEntry>,
    gpu_embed_cache_lru: VecDeque<u64>,
    embed_cache_cap: usize,
    pub vit_cache_hits: u64,
    pub vit_cache_misses: u64,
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
        if head_dim != 72 && head_dim != 64 {
            return Err(EngineError::Unsupported(format!(
                "unsupported Qwen vision head_dim={head_dim} (expected 64 or 72)"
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

        let embed_cache_cap = std::env::var("LOOPY_QWEN4_VIT_CACHE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(64);
        Ok(Self {
            ctx,
            llm_dim,
            max_image_tokens,
            max_patches,
            embed_cache: HashMap::with_capacity(embed_cache_cap),
            embed_cache_lru: VecDeque::with_capacity(embed_cache_cap),
            gpu_embed_cache: HashMap::with_capacity(embed_cache_cap),
            gpu_embed_cache_lru: VecDeque::with_capacity(embed_cache_cap),
            embed_cache_cap,
            vit_cache_hits: 0,
            vit_cache_misses: 0,
        })
    }

    pub fn vram_bytes(&self) -> u64 {
        let gpu_cache_b: u64 = self
            .gpu_embed_cache
            .values()
            .map(|e| e.buf.len() as u64)
            .sum();
        self.ctx.vram_bytes() + gpu_cache_b
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        (self.vit_cache_hits, self.vit_cache_misses)
    }

    fn lookup_embed_cache(&mut self, hash: u64, n_merged: usize, ph: u32, pw: u32) -> Option<Arc<Vec<f32>>> {
        if self.embed_cache_cap == 0 {
            return None;
        }
        let ent = self.embed_cache.get(&hash)?;
        if ent.n_tokens == n_merged && ent.ph == ph && ent.pw == pw {
            let emb = Arc::clone(&ent.embeds);
            if let Some(pos) = self.embed_cache_lru.iter().position(|&k| k == hash) {
                self.embed_cache_lru.remove(pos);
            }
            self.embed_cache_lru.push_back(hash);
            self.vit_cache_hits += 1;
            return Some(emb);
        }
        None
    }

    fn insert_embed_cache(&mut self, hash: u64, n_tokens: usize, ph: u32, pw: u32, embeds: Arc<Vec<f32>>) {
        if self.embed_cache_cap == 0 {
            return;
        }
        if self.embed_cache.contains_key(&hash) {
            if let Some(pos) = self.embed_cache_lru.iter().position(|&k| k == hash) {
                self.embed_cache_lru.remove(pos);
            }
        } else {
            while self.embed_cache.len() >= self.embed_cache_cap {
                if let Some(old) = self.embed_cache_lru.pop_front() {
                    self.embed_cache.remove(&old);
                } else {
                    break;
                }
            }
        }
        self.embed_cache.insert(
            hash,
            VitCacheEntry {
                embeds,
                n_tokens,
                ph,
                pw,
            },
        );
        self.embed_cache_lru.push_back(hash);
    }

    /// Encodes a slice of raw static images and/or 2-frame video temporal pairs into
    /// `[n_merged, llm_dim]` F32 visual embedding spans, hitting the LRU ViT embedding cache on
    /// identical media and batching all cache misses through the Tensor-Core ViT in one pass.
    pub fn encode_raw_media(&mut self, items: &[Qwen4RawMedia]) -> Result<Vec<Qwen4ImageSpan>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let hashes: Vec<u64> = items.iter().map(qwen4_media_content_hash).collect();
        let mut results: Vec<Option<Qwen4ImageSpan>> = vec![None; items.len()];
        let mut miss_indices: Vec<usize> = Vec::new();
        let mut seen_miss: HashMap<u64, usize> = HashMap::new();
        let mut dup_of: Vec<(usize, usize)> = Vec::new();

        for (i, it) in items.iter().enumerate() {
            let h = hashes[i];
            if let Some(cached) = self.lookup_embed_cache(h, it.n_merged, it.ph, it.pw) {
                results[i] = Some(Qwen4ImageSpan {
                    token_offset: it.token_offset,
                    n_tokens: it.n_merged,
                    ph: it.ph,
                    pw: it.pw,
                    content_hash: h,
                    embeds: cached,
                });
            } else if let Some(&first_miss_idx) = seen_miss.get(&h) {
                // Deduplicate identical images/frames within the SAME batch!
                if items[first_miss_idx].n_merged == it.n_merged
                    && items[first_miss_idx].ph == it.ph
                    && items[first_miss_idx].pw == it.pw
                {
                    dup_of.push((i, first_miss_idx));
                } else {
                    self.vit_cache_misses += 1;
                    miss_indices.push(i);
                }
            } else {
                self.vit_cache_misses += 1;
                seen_miss.insert(h, i);
                miss_indices.push(i);
            }
        }

        if !miss_indices.is_empty() {
            let mut decoded_imgs: Vec<Option<Qwen4DecodedRgb>> = Vec::with_capacity(miss_indices.len());
            for &idx in &miss_indices {
                let it = &items[idx];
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

            let mut start = 0usize;
            while start < miss_indices.len() {
                let mut end = start;
                let mut batch_patches = 0u32;
                let mut batch_merged = 0usize;
                while end < miss_indices.len() {
                    let it = &items[miss_indices[end]];
                    let np = it.grid_h * it.grid_w;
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
                    batch_merged += it.n_merged;
                    end += 1;
                }

                let mut batch_items = Vec::with_capacity(end - start);
                for k in start..end {
                    let it = &items[miss_indices[k]];
                    if let Some(pair) = it.temporal_pair.as_ref() {
                        batch_items.push(Q4VisBatchItem {
                            rgb_t0: pair.rgb_t0.as_ptr(),
                            rgb_t1: pair.rgb_t1.as_ptr(),
                            orig_h: pair.orig_h,
                            orig_w: pair.orig_w,
                            grid_h: it.grid_h,
                            grid_w: it.grid_w,
                        });
                    } else {
                        let dec = decoded_imgs[k].as_ref().expect("decoded image");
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
                for k in start..end {
                    let idx = miss_indices[k];
                    let it = &items[idx];
                    let nt = it.n_merged;
                    let lo = tok_cursor * self.llm_dim;
                    let hi = (tok_cursor + nt) * self.llm_dim;
                    let embeds = Arc::new(flat_out[lo..hi].to_vec());
                    let h = hashes[idx];
                    self.insert_embed_cache(h, nt, it.ph, it.pw, Arc::clone(&embeds));
                    results[idx] = Some(Qwen4ImageSpan {
                        token_offset: it.token_offset,
                        n_tokens: nt,
                        ph: it.ph,
                        pw: it.pw,
                        content_hash: h,
                        embeds,
                    });
                    tok_cursor += nt;
                }
                start = end;
            }
        }

        for (dup_idx, src_idx) in dup_of {
            let src = results[src_idx].as_ref().expect("encoded source span");
            let it = &items[dup_idx];
            self.vit_cache_hits += 1;
            results[dup_idx] = Some(Qwen4ImageSpan {
                token_offset: it.token_offset,
                n_tokens: it.n_merged,
                ph: it.ph,
                pw: it.pw,
                content_hash: hashes[dup_idx],
                embeds: Arc::clone(&src.embeds),
            });
        }

        Ok(results
            .into_iter()
            .map(|r| r.expect("all media spans resolved"))
            .collect())
    }

    fn lookup_gpu_embed_cache(
        &mut self,
        hash: u64,
        n_merged: usize,
        ph: u32,
        pw: u32,
    ) -> Option<Arc<CudaBuffer>> {
        if self.embed_cache_cap == 0 {
            return None;
        }
        let ent = self.gpu_embed_cache.get(&hash)?;
        if ent.n_tokens == n_merged && ent.ph == ph && ent.pw == pw {
            let buf = Arc::clone(&ent.buf);
            if let Some(pos) = self.gpu_embed_cache_lru.iter().position(|&k| k == hash) {
                self.gpu_embed_cache_lru.remove(pos);
            }
            self.gpu_embed_cache_lru.push_back(hash);
            self.vit_cache_hits += 1;
            return Some(buf);
        }
        None
    }

    fn insert_gpu_embed_cache(
        &mut self,
        hash: u64,
        n_tokens: usize,
        ph: u32,
        pw: u32,
        buf: Arc<CudaBuffer>,
    ) {
        if self.embed_cache_cap == 0 {
            return;
        }
        if self.gpu_embed_cache.contains_key(&hash) {
            if let Some(pos) = self.gpu_embed_cache_lru.iter().position(|&k| k == hash) {
                self.gpu_embed_cache_lru.remove(pos);
            }
        } else {
            while self.gpu_embed_cache.len() >= self.embed_cache_cap {
                if let Some(old) = self.gpu_embed_cache_lru.pop_front() {
                    self.gpu_embed_cache.remove(&old);
                } else {
                    break;
                }
            }
        }
        self.gpu_embed_cache.insert(
            hash,
            VitGpuCacheEntry {
                buf,
                n_tokens,
                ph,
                pw,
            },
        );
        self.gpu_embed_cache_lru.push_back(hash);
    }

    /// Zero-bounce device-direct ViT encoding: writes all `[total_vis_tokens, llm_dim]` F32
    /// embeddings directly into `dst_buf` on `dst_stream` (eliminating `D2H Vec<f32> +
    /// cudaStreamSynchronize + pageable H2D`), using a GPU-resident D2D LRU cache + intra-batch
    /// deduplication, and returns metadata-only `Qwen4ImageSpan`s (`embeds` empty) for M-RoPE!
    pub fn encode_raw_media_to_device(
        &mut self,
        device: &CudaDevice,
        dst_stream: &CudaStream,
        items: &[Qwen4RawMedia],
        dst_buf: &CudaBuffer,
    ) -> Result<Vec<Qwen4ImageSpan>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let empty_emb = Arc::new(Vec::new());
        let row_bytes = self.llm_dim * 4;
        let mut item_tok_offs = Vec::with_capacity(items.len());
        let mut acc_toks = 0usize;
        for it in items {
            item_tok_offs.push(acc_toks);
            acc_toks += it.n_merged;
        }
        if acc_toks * row_bytes > dst_buf.len() {
            return Err(EngineError::InvalidArgument(format!(
                "dst_buf len {} < required {} bytes for {} visual tokens",
                dst_buf.len(),
                acc_toks * row_bytes,
                acc_toks
            )));
        }

        let hashes: Vec<u64> = items.iter().map(qwen4_media_content_hash).collect();
        let mut miss_indices: Vec<usize> = Vec::new();
        let mut seen_miss: HashMap<u64, usize> = HashMap::new();
        let mut dup_of: Vec<(usize, usize)> = Vec::new();

        for (i, it) in items.iter().enumerate() {
            let h = hashes[i];
            let dst_byte_off = item_tok_offs[i] * row_bytes;
            let span_bytes = it.n_merged * row_bytes;
            if let Some(cached_gpu) = self.lookup_gpu_embed_cache(h, it.n_merged, it.ph, it.pw) {
                dst_buf.copy_d2d_async(dst_byte_off, cached_gpu.dev_ptr(), span_bytes, dst_stream)?;
            } else if let Some(cached_cpu) = self.lookup_embed_cache(h, it.n_merged, it.ph, it.pw) {
                let raw = unsafe {
                    std::slice::from_raw_parts(cached_cpu.as_ptr() as *const u8, span_bytes)
                };
                dst_buf.upload_range_async(dst_stream, dst_byte_off, raw)?;
                if it.n_merged <= 4096 {
                    if let Ok(gbuf) = device.alloc_uninit(span_bytes.max(16), Some("q4v_gpu_lru")) {
                        let _ = gbuf.copy_d2d_async(
                            0,
                            dst_buf.dev_ptr() + dst_byte_off as u64,
                            span_bytes,
                            dst_stream,
                        );
                        self.insert_gpu_embed_cache(h, it.n_merged, it.ph, it.pw, gbuf);
                    }
                }
            } else if let Some(&first_miss_idx) = seen_miss.get(&h) {
                if items[first_miss_idx].n_merged == it.n_merged
                    && items[first_miss_idx].ph == it.ph
                    && items[first_miss_idx].pw == it.pw
                {
                    dup_of.push((i, first_miss_idx));
                } else {
                    self.vit_cache_misses += 1;
                    miss_indices.push(i);
                }
            } else {
                self.vit_cache_misses += 1;
                seen_miss.insert(h, i);
                miss_indices.push(i);
            }
        }

        if !miss_indices.is_empty() {
            let mut decoded_imgs: Vec<Option<Qwen4DecodedRgb>> =
                Vec::with_capacity(miss_indices.len());
            for &idx in &miss_indices {
                let it = &items[idx];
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

            // Fast contiguous direct-write check when all misses occupy a single contiguous slice
            let mut start = 0usize;
            while start < miss_indices.len() {
                let mut end = start;
                let mut batch_patches = 0u32;
                let mut batch_merged = 0usize;
                let mut is_contiguous = true;
                while end < miss_indices.len() {
                    let idx = miss_indices[end];
                    let it = &items[idx];
                    let np = it.grid_h * it.grid_w;
                    if np > self.max_patches {
                        return Err(EngineError::InvalidArgument(format!(
                            "image patches {np} exceed ViT workspace limit {}",
                            self.max_patches
                        )));
                    }
                    if end > start && batch_patches + np > self.max_patches {
                        break;
                    }
                    if end > start {
                        let prev_idx = miss_indices[end - 1];
                        if item_tok_offs[idx] != item_tok_offs[prev_idx] + items[prev_idx].n_merged {
                            is_contiguous = false;
                        }
                    }
                    batch_patches += np;
                    batch_merged += it.n_merged;
                    end += 1;
                }

                let mut batch_items = Vec::with_capacity(end - start);
                for k in start..end {
                    let it = &items[miss_indices[k]];
                    if let Some(pair) = it.temporal_pair.as_ref() {
                        batch_items.push(Q4VisBatchItem {
                            rgb_t0: pair.rgb_t0.as_ptr(),
                            rgb_t1: pair.rgb_t1.as_ptr(),
                            orig_h: pair.orig_h,
                            orig_w: pair.orig_w,
                            grid_h: it.grid_h,
                            grid_w: it.grid_w,
                        });
                    } else {
                        let dec = decoded_imgs[k].as_ref().expect("decoded image");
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

                if is_contiguous {
                    let base_off = item_tok_offs[miss_indices[start]] * row_bytes;
                    let dst_ptr = dst_buf.dev_ptr() + base_off as u64;
                    self.ctx
                        .encode_batch_to_device(&batch_items, dst_ptr, dst_stream.raw())?;
                    let mut cur_off = base_off;
                    for k in start..end {
                        let idx = miss_indices[k];
                        let it = &items[idx];
                        let sb = it.n_merged * row_bytes;
                        if it.n_merged <= 4096 && self.embed_cache_cap > 0 {
                            if let Ok(gbuf) = device.alloc_uninit(sb.max(16), Some("q4v_gpu_lru")) {
                                let _ = gbuf.copy_d2d_async(
                                    0,
                                    dst_buf.dev_ptr() + cur_off as u64,
                                    sb,
                                    dst_stream,
                                );
                                self.insert_gpu_embed_cache(
                                    hashes[idx],
                                    it.n_merged,
                                    it.ph,
                                    it.pw,
                                    gbuf,
                                );
                            }
                        }
                        cur_off += sb;
                    }
                } else {
                    let tmp_dev =
                        device.alloc_uninit((batch_merged * row_bytes).max(16), Some("q4v_tmp"))?;
                    self.ctx.encode_batch_to_device(
                        &batch_items,
                        tmp_dev.dev_ptr(),
                        dst_stream.raw(),
                    )?;
                    let mut src_off = 0usize;
                    for k in start..end {
                        let idx = miss_indices[k];
                        let it = &items[idx];
                        let sb = it.n_merged * row_bytes;
                        let dst_off = item_tok_offs[idx] * row_bytes;
                        dst_buf.copy_d2d_async(
                            dst_off,
                            tmp_dev.dev_ptr() + src_off as u64,
                            sb,
                            dst_stream,
                        )?;
                        if it.n_merged <= 4096 && self.embed_cache_cap > 0 {
                            if let Ok(gbuf) = device.alloc_uninit(sb.max(16), Some("q4v_gpu_lru")) {
                                let _ = gbuf.copy_d2d_async(
                                    0,
                                    tmp_dev.dev_ptr() + src_off as u64,
                                    sb,
                                    dst_stream,
                                );
                                self.insert_gpu_embed_cache(
                                    hashes[idx],
                                    it.n_merged,
                                    it.ph,
                                    it.pw,
                                    gbuf,
                                );
                            }
                        }
                        src_off += sb;
                    }
                }
                start = end;
            }
        }

        for (dup_idx, src_idx) in dup_of {
            let it = &items[dup_idx];
            let sb = it.n_merged * row_bytes;
            let src_off = item_tok_offs[src_idx] * row_bytes;
            let dst_off = item_tok_offs[dup_idx] * row_bytes;
            self.vit_cache_hits += 1;
            dst_buf.copy_d2d_async(
                dst_off,
                dst_buf.dev_ptr() + src_off as u64,
                sb,
                dst_stream,
            )?;
        }

        Ok(items
            .iter()
            .enumerate()
            .map(|(i, it)| Qwen4ImageSpan {
                token_offset: it.token_offset,
                n_tokens: it.n_merged,
                ph: it.ph,
                pw: it.pw,
                content_hash: hashes[i],
                embeds: Arc::clone(&empty_emb),
            })
            .collect())
    }
}
