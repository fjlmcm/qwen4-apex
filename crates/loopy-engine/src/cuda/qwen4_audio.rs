//! CUDA Native Audio runtime for Qwen4-35B-A3B (`qwen4-audio-aut-bf16.gguf`).
//!
//! Runs Qwen3-Omni AuT (648M, 32-layer Transformer in FP8 E4M3 TC on `sm_89+` or BF16 TC on
//! `sm_80/86`) + Qwen4-Omni Zero-LoRA `AuTToQwen4Projector` (17.3M) natively on CUDA, producing
//! 12.5 Hz `[T_audio, 2048]` F32 embeddings wrapped in `Qwen4ImageSpan { ph: 0, pw: 0, ... }`.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use half::bf16;
use loopy_cuda::qwen4_audio::{
    Q4AudDesc, Q4AudioContext, Q4A_F32_CONV1_B, Q4A_F32_CONV1_W, Q4A_F32_CONV2_B,
    Q4A_F32_CONV2_W, Q4A_F32_CONV3_B, Q4A_F32_CONV3_W, Q4A_F32_FC1_B, Q4A_F32_FC2_B,
    Q4A_F32_LN1_B, Q4A_F32_LN1_W, Q4A_F32_LN2_B, Q4A_F32_LN2_W, Q4A_F32_LN_POST_B,
    Q4A_F32_LN_POST_W, Q4A_F32_OUT_B, Q4A_F32_PROJ1_B, Q4A_F32_PROJ2_B, Q4A_F32_P_FC1_B,
    Q4A_F32_P_FC2_B, Q4A_F32_P_IN_NORM, Q4A_F32_P_OUT_NORM, Q4A_F32_QKV_B, Q4A_MAT_CONV_OUT,
    Q4A_MAT_FC1, Q4A_MAT_FC2, Q4A_MAT_OUT, Q4A_MAT_PROJ1, Q4A_MAT_PROJ2, Q4A_MAT_P_FC1,
    Q4A_MAT_P_FC2, Q4A_MAT_QKV,
};
use loopy_gguf::{dequantize_tensor_to_f32, GgmlType, GgufFile};

use crate::error::{EngineError, Result};
use crate::qwen4_audio_fe::{compute_whisper_log_mel_128, decode_audio_to_16k_mono};
use crate::qwen4_mm::{qwen4_media_content_hash, Qwen4ImageSpan, Qwen4RawMedia};

fn aud_tensor_err(name: &str, reason: impl Into<String>) -> EngineError {
    EngineError::TensorError {
        name: name.to_string(),
        reason: reason.into(),
    }
}

fn read_f32_vec(gguf: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>> {
    let info = gguf.require_tensor(name)?;
    if info.n_elements() != expected {
        return Err(aud_tensor_err(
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
        return Err(aud_tensor_err(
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

struct AudCacheEntry {
    embeds: Arc<Vec<f32>>,
    n_tokens: usize,
}

pub struct CudaQwen4Audio {
    ctx: Q4AudioContext,
    llm_dim: usize,
    max_mel_frames: u32,
    embed_cache: HashMap<u64, AudCacheEntry>,
    embed_cache_lru: VecDeque<u64>,
    embed_cache_cap: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

impl CudaQwen4Audio {
    pub fn load(audioproj: &GgufFile, llm_dim: usize) -> Result<Self> {
        let n_layers = audioproj.get_u32("audio.n_layers").unwrap_or(32) as usize;
        let d_model = audioproj.get_u32("audio.d_model").unwrap_or(1280) as usize;
        let n_heads = audioproj.get_u32("audio.n_heads").unwrap_or(20) as usize;
        let head_dim = audioproj.get_u32("audio.head_dim").unwrap_or(64) as usize;
        let ffn_dim = audioproj.get_u32("audio.ffn_dim").unwrap_or(5120) as usize;
        let ds_hidden = audioproj.get_u32("audio.downsample_hidden").unwrap_or(480) as usize;
        let num_mel_bins = audioproj.get_u32("audio.num_mel_bins").unwrap_or(128) as usize;
        let n_window = audioproj.get_u32("audio.n_window").unwrap_or(50) as usize;
        let n_window_infer = audioproj.get_u32("audio.n_window_infer").unwrap_or(800) as usize;
        let output_dim = audioproj.get_u32("audio.output_dim").unwrap_or(2048) as usize;
        let proj_hidden = audioproj.get_u32("audio.proj_hidden").unwrap_or(4096) as usize;
        let aud_llm_dim = audioproj
            .get_u32("audio.llm_dim")
            .unwrap_or(llm_dim as u32) as usize;
        if aud_llm_dim != llm_dim {
            return Err(EngineError::InvalidConfig(format!(
                "Qwen4 audio projector llm_dim={aud_llm_dim} != model hidden_size={llm_dim}"
            )));
        }
        if head_dim != 64 || d_model != n_heads * head_dim {
            return Err(EngineError::Unsupported(format!(
                "unsupported Qwen4 audio config d_model={d_model} n_heads={n_heads} head_dim={head_dim}"
            )));
        }
        let proj_res_alpha = audioproj.get_f32("audio.proj_res_alpha").unwrap_or(0.25);
        let proj_rms_scale = audioproj.get_f32("audio.proj_rms_scale").unwrap_or(0.14);
        let max_mel_frames = std::env::var("LOOPY_QWEN4_MAX_AUDIO_MEL_FRAMES")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(6000)
            .clamp(100, 18_000);

        let desc = Q4AudDesc {
            n_layers: n_layers as u32,
            d_model: d_model as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            ffn_dim: ffn_dim as u32,
            ds_hidden: ds_hidden as u32,
            num_mel_bins: num_mel_bins as u32,
            n_window: n_window as u32,
            n_window_infer: n_window_infer as u32,
            output_dim: output_dim as u32,
            proj_hidden: proj_hidden as u32,
            llm_dim: llm_dim as u32,
            max_mel_frames,
            proj_res_alpha,
            proj_rms_scale,
        };
        let mut ctx = Q4AudioContext::new(&desc)?;

        // 1. Conv2D frontend + conv_out
        ctx.upload_f32(
            Q4A_F32_CONV1_W,
            0,
            &read_f32_vec(audioproj, "a.conv2d.1.weight", ds_hidden * 9)?,
        )?;
        ctx.upload_f32(
            Q4A_F32_CONV1_B,
            0,
            &read_f32_vec(audioproj, "a.conv2d.1.bias", ds_hidden)?,
        )?;
        ctx.upload_f32(
            Q4A_F32_CONV2_W,
            0,
            &read_f32_vec(audioproj, "a.conv2d.2.weight", ds_hidden * ds_hidden * 9)?,
        )?;
        ctx.upload_f32(
            Q4A_F32_CONV2_B,
            0,
            &read_f32_vec(audioproj, "a.conv2d.2.bias", ds_hidden)?,
        )?;
        ctx.upload_f32(
            Q4A_F32_CONV3_W,
            0,
            &read_f32_vec(audioproj, "a.conv2d.3.weight", ds_hidden * ds_hidden * 9)?,
        )?;
        ctx.upload_f32(
            Q4A_F32_CONV3_B,
            0,
            &read_f32_vec(audioproj, "a.conv2d.3.bias", ds_hidden)?,
        )?;
        ctx.upload_bf16(
            Q4A_MAT_CONV_OUT,
            0,
            &read_bf16_mat(audioproj, "a.conv_out.weight", d_model, ds_hidden * 16)?,
        )?;

        // 2. 32 AuT Transformer layers
        for il in 0..n_layers {
            let pfx = format!("a.blk.{il}");
            ctx.upload_f32(
                Q4A_F32_LN1_W,
                il as u32,
                &read_f32_vec(audioproj, &format!("{pfx}.ln1.weight"), d_model)?,
            )?;
            ctx.upload_f32(
                Q4A_F32_LN1_B,
                il as u32,
                &read_f32_vec(audioproj, &format!("{pfx}.ln1.bias"), d_model)?,
            )?;
            ctx.upload_bf16(
                Q4A_MAT_QKV,
                il as u32,
                &read_bf16_mat(audioproj, &format!("{pfx}.qkv.weight"), 3 * d_model, d_model)?,
            )?;
            ctx.upload_f32(
                Q4A_F32_QKV_B,
                il as u32,
                &read_f32_vec(audioproj, &format!("{pfx}.qkv.bias"), 3 * d_model)?,
            )?;
            ctx.upload_bf16(
                Q4A_MAT_OUT,
                il as u32,
                &read_bf16_mat(audioproj, &format!("{pfx}.out.weight"), d_model, d_model)?,
            )?;
            ctx.upload_f32(
                Q4A_F32_OUT_B,
                il as u32,
                &read_f32_vec(audioproj, &format!("{pfx}.out.bias"), d_model)?,
            )?;
            ctx.upload_f32(
                Q4A_F32_LN2_W,
                il as u32,
                &read_f32_vec(audioproj, &format!("{pfx}.ln2.weight"), d_model)?,
            )?;
            ctx.upload_f32(
                Q4A_F32_LN2_B,
                il as u32,
                &read_f32_vec(audioproj, &format!("{pfx}.ln2.bias"), d_model)?,
            )?;
            ctx.upload_bf16(
                Q4A_MAT_FC1,
                il as u32,
                &read_bf16_mat(audioproj, &format!("{pfx}.fc1.weight"), ffn_dim, d_model)?,
            )?;
            ctx.upload_f32(
                Q4A_F32_FC1_B,
                il as u32,
                &read_f32_vec(audioproj, &format!("{pfx}.fc1.bias"), ffn_dim)?,
            )?;
            ctx.upload_bf16(
                Q4A_MAT_FC2,
                il as u32,
                &read_bf16_mat(audioproj, &format!("{pfx}.fc2.weight"), d_model, ffn_dim)?,
            )?;
            ctx.upload_f32(
                Q4A_F32_FC2_B,
                il as u32,
                &read_f32_vec(audioproj, &format!("{pfx}.fc2.bias"), d_model)?,
            )?;
        }

        // 3. AuT Post-Head
        ctx.upload_f32(
            Q4A_F32_LN_POST_W,
            0,
            &read_f32_vec(audioproj, "a.ln_post.weight", d_model)?,
        )?;
        ctx.upload_f32(
            Q4A_F32_LN_POST_B,
            0,
            &read_f32_vec(audioproj, "a.ln_post.bias", d_model)?,
        )?;
        ctx.upload_bf16(
            Q4A_MAT_PROJ1,
            0,
            &read_bf16_mat(audioproj, "a.proj1.weight", d_model, d_model)?,
        )?;
        ctx.upload_f32(
            Q4A_F32_PROJ1_B,
            0,
            &read_f32_vec(audioproj, "a.proj1.bias", d_model)?,
        )?;
        ctx.upload_bf16(
            Q4A_MAT_PROJ2,
            0,
            &read_bf16_mat(audioproj, "a.proj2.weight", output_dim, d_model)?,
        )?;
        ctx.upload_f32(
            Q4A_F32_PROJ2_B,
            0,
            &read_f32_vec(audioproj, "a.proj2.bias", output_dim)?,
        )?;

        // 4. Zero-LoRA AuTToQwen4Projector
        ctx.upload_f32(
            Q4A_F32_P_IN_NORM,
            0,
            &read_f32_vec(audioproj, "p.in_norm.weight", output_dim)?,
        )?;
        ctx.upload_bf16(
            Q4A_MAT_P_FC1,
            0,
            &read_bf16_mat(audioproj, "p.fc1.weight", proj_hidden, output_dim)?,
        )?;
        ctx.upload_f32(
            Q4A_F32_P_FC1_B,
            0,
            &read_f32_vec(audioproj, "p.fc1.bias", proj_hidden)?,
        )?;
        ctx.upload_bf16(
            Q4A_MAT_P_FC2,
            0,
            &read_bf16_mat(audioproj, "p.fc2.weight", llm_dim, proj_hidden)?,
        )?;
        ctx.upload_f32(
            Q4A_F32_P_FC2_B,
            0,
            &read_f32_vec(audioproj, "p.fc2.bias", llm_dim)?,
        )?;
        ctx.upload_f32(
            Q4A_F32_P_OUT_NORM,
            0,
            &read_f32_vec(audioproj, "p.out_norm.weight", llm_dim)?,
        )?;

        let embed_cache_cap = std::env::var("LOOPY_QWEN4_AUDIO_CACHE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(64);
        Ok(Self {
            ctx,
            llm_dim,
            max_mel_frames,
            embed_cache: HashMap::with_capacity(embed_cache_cap),
            embed_cache_lru: VecDeque::with_capacity(embed_cache_cap),
            embed_cache_cap,
            cache_hits: 0,
            cache_misses: 0,
        })
    }

    pub fn vram_bytes(&self) -> u64 {
        self.ctx.vram_bytes()
    }

    fn lookup_cache(&mut self, hash: u64, n_tokens: usize) -> Option<Arc<Vec<f32>>> {
        if self.embed_cache_cap == 0 {
            return None;
        }
        let ent = self.embed_cache.get(&hash)?;
        if ent.n_tokens == n_tokens {
            let emb = Arc::clone(&ent.embeds);
            if let Some(pos) = self.embed_cache_lru.iter().position(|&k| k == hash) {
                self.embed_cache_lru.remove(pos);
            }
            self.embed_cache_lru.push_back(hash);
            self.cache_hits += 1;
            return Some(emb);
        }
        None
    }

    fn insert_cache(&mut self, hash: u64, n_tokens: usize, embeds: Arc<Vec<f32>>) {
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
        self.embed_cache
            .insert(hash, AudCacheEntry { embeds, n_tokens });
        self.embed_cache_lru.push_back(hash);
    }

    /// Encodes a slice of audio `Qwen4RawMedia` spans (`audio_mel` precomputed or decoded from
    /// `bytes`) into 1D `Qwen4ImageSpan { ph: 0, pw: 0, ... }` embeddings (`[n_tokens, llm_dim]`).
    pub fn encode_raw_audio(&mut self, items: &[Qwen4RawMedia]) -> Result<Vec<Qwen4ImageSpan>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            let h = qwen4_media_content_hash(it);
            if let Some(cached) = self.lookup_cache(h, it.n_merged) {
                out.push(Qwen4ImageSpan {
                    token_offset: it.token_offset,
                    n_tokens: it.n_merged,
                    ph: 0,
                    pw: 0,
                    content_hash: h,
                    embeds: cached,
                });
                continue;
            }
            self.cache_misses += 1;
            let (mel_owned, n_frames) = if it.audio_mel.is_some() {
                (None, it.audio_mel_frames)
            } else {
                let pcm = decode_audio_to_16k_mono(&it.bytes)?;
                let (m, nf) = compute_whisper_log_mel_128(&pcm);
                (Some(m), nf)
            };
            let mel_slice: &[f32] = match (&it.audio_mel, &mel_owned) {
                (Some(arc), _) => arc.as_slice(),
                (None, Some(v)) => v.as_slice(),
                _ => unreachable!(),
            };
            if n_frames == 0 || n_frames as u32 > self.max_mel_frames {
                return Err(EngineError::InvalidArgument(format!(
                    "audio mel length {n_frames} frames exceeds limit {} (set LOOPY_QWEN4_MAX_AUDIO_MEL_FRAMES to raise)",
                    self.max_mel_frames
                )));
            }
            let mut flat = vec![0.0f32; it.n_merged * self.llm_dim];
            let produced = self.ctx.encode(mel_slice, n_frames as u32, &mut flat)? as usize;
            if produced != it.n_merged {
                return Err(EngineError::InvalidArgument(format!(
                    "Qwen4 audio token mismatch: expected {} tokens, AuT produced {}",
                    it.n_merged, produced
                )));
            }
            let embeds = Arc::new(flat);
            self.insert_cache(h, produced, Arc::clone(&embeds));
            out.push(Qwen4ImageSpan {
                token_offset: it.token_offset,
                n_tokens: produced,
                ph: 0,
                pw: 0,
                content_hash: h,
                embeds,
            });
        }
        Ok(out)
    }
}
