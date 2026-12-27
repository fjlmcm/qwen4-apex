//! Platform-independent Qwen4-35B-A3B Multimodal Vision & Video preprocessing, layout math,
//! 3D Interleaved M-RoPE (`sections = [11, 11, 10]`) coordinate generation, and span types.

use std::io::Cursor;
use std::sync::Arc;

use image::ImageReader;

use crate::error::{EngineError, Result};
use crate::glimmer_mm::GlimmerTemporalPair;

pub const QWEN4_PATCH_SIZE: u32 = 16;
pub const QWEN4_MERGE_SIZE: u32 = 2;
pub const QWEN4_SPATIAL_FACTOR: u32 = QWEN4_PATCH_SIZE * QWEN4_MERGE_SIZE; // 32
pub const QWEN4_POS_GRID: u32 = 48; // 48 x 48 = 2304
pub const QWEN4_MAX_IMAGE_TOKENS: u32 = 4096;
pub const QWEN4_DEFAULT_VIDEO_FRAME_TOKENS: u32 = 256;

pub const QWEN4_VISION_START_ID: u32 = 248_053;
pub const QWEN4_VISION_END_ID: u32 = 248_054;
pub const QWEN4_IMAGE_PAD_ID: u32 = 248_056;
pub const QWEN4_VIDEO_PAD_ID: u32 = 248_057;

/// Effective max merged image tokens (`LOOPY_QWEN4_MAX_IMAGE_TOKENS`, default 2048 on >=28 GiB
/// GPUs and 1024 on smaller GPUs, clamped to `[64, 4096]`).
pub fn default_qwen4_max_image_tokens() -> u32 {
    if let Some(v) = std::env::var("LOOPY_QWEN4_MAX_IMAGE_TOKENS")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
    {
        return v.clamp(64, QWEN4_MAX_IMAGE_TOKENS);
    }
    2048
}

/// Effective max merged tokens per 2-frame video temporal group (`LOOPY_QWEN4_MAX_VIDEO_FRAME_TOKENS`).
pub fn default_qwen4_max_video_frame_tokens() -> u32 {
    if let Some(v) = std::env::var("LOOPY_QWEN4_MAX_VIDEO_FRAME_TOKENS")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
    {
        return v.clamp(16, default_qwen4_max_image_tokens());
    }
    QWEN4_DEFAULT_VIDEO_FRAME_TOKENS
}

/// Smart-resizes `(orig_h, orig_w)` to multiples of `factor` (`32` = `patch_size 16 * merge 2`)
/// such that `(target_h / factor) * (target_w / factor) <= max_tokens` while preserving aspect ratio.
pub fn qwen4_smart_resize(orig_h: u32, orig_w: u32, max_tokens: u32) -> (u32, u32) {
    let factor = QWEN4_SPATIAL_FACTOR as f64;
    let min_pixels = (QWEN4_SPATIAL_FACTOR as f64 * QWEN4_SPATIAL_FACTOR as f64) * 4.0;
    let max_pixels = (max_tokens.max(1) as f64) * factor * factor;

    let mut h = orig_h.max(1) as f64;
    let mut w = orig_w.max(1) as f64;
    let mut h_bar = ((h / factor).round().max(1.0)) * factor;
    let mut w_bar = ((w / factor).round().max(1.0)) * factor;

    if h_bar * w_bar > max_pixels {
        let beta = ((h * w) / max_pixels).sqrt();
        h_bar = ((h / beta / factor).floor().max(1.0)) * factor;
        w_bar = ((w / beta / factor).floor().max(1.0)) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels / (h * w)).sqrt();
        h_bar = ((h * beta / factor).ceil().max(1.0)) * factor;
        w_bar = ((w * beta / factor).ceil().max(1.0)) * factor;
    }
    while (h_bar / factor) * (w_bar / factor) > max_tokens.max(1) as f64 {
        if h_bar >= w_bar && h_bar > factor {
            h_bar -= factor;
        } else if w_bar > factor {
            w_bar -= factor;
        } else {
            break;
        }
    }
    h = h_bar.max(factor);
    w = w_bar.max(factor);
    (h as u32, w as u32)
}

/// Inspects compressed image header without full pixel decode, returning
/// `(orig_h, orig_w, grid_h, grid_w, ph, pw, n_merged)`.
pub fn inspect_qwen4_image_tokens(
    image_bytes: &[u8],
    max_image_tokens: u32,
) -> Result<(u32, u32, u32, u32, u32, u32, usize)> {
    let reader = ImageReader::new(Cursor::new(image_bytes))
        .with_guessed_format()
        .map_err(|e| EngineError::InvalidArgument(format!("failed to read image header: {e}")))?;
    let (orig_w, orig_h) = reader
        .into_dimensions()
        .map_err(|e| EngineError::InvalidArgument(format!("failed to parse image dimensions: {e}")))?;
    if orig_w == 0 || orig_h == 0 {
        return Err(EngineError::InvalidArgument(
            "image has zero width or height".into(),
        ));
    }
    let (target_h, target_w) = qwen4_smart_resize(orig_h, orig_w, max_image_tokens);
    let grid_h = target_h / QWEN4_PATCH_SIZE;
    let grid_w = target_w / QWEN4_PATCH_SIZE;
    let ph = grid_h / QWEN4_MERGE_SIZE;
    let pw = grid_w / QWEN4_MERGE_SIZE;
    Ok((orig_h, orig_w, grid_h, grid_w, ph, pw, (ph * pw) as usize))
}

/// Computes Qwen4 target patch grid `(grid_h, grid_w, ph, pw, n_merged)` for a video frame pair.
pub fn inspect_qwen4_video_frame_tokens(
    orig_h: u32,
    orig_w: u32,
    max_frame_tokens: u32,
) -> (u32, u32, u32, u32, usize) {
    let (target_h, target_w) = qwen4_smart_resize(orig_h, orig_w, max_frame_tokens);
    let grid_h = target_h / QWEN4_PATCH_SIZE;
    let grid_w = target_w / QWEN4_PATCH_SIZE;
    let ph = grid_h / QWEN4_MERGE_SIZE;
    let pw = grid_w / QWEN4_MERGE_SIZE;
    (grid_h, grid_w, ph, pw, (ph * pw) as usize)
}

/// Decoded raw RGB8 image + Qwen4 target patch grid for GPU bicubic resize & ViT encoding.
#[derive(Clone, Debug)]
pub struct Qwen4DecodedRgb {
    pub rgb: Vec<u8>,
    pub orig_h: u32,
    pub orig_w: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    pub ph: u32,
    pub pw: u32,
    pub n_merged: usize,
}

pub fn decode_qwen4_rgb(image_bytes: &[u8], max_image_tokens: u32) -> Result<Qwen4DecodedRgb> {
    let img = image::load_from_memory(image_bytes)
        .map_err(|e| EngineError::InvalidArgument(format!("failed to decode image: {e}")))?;
    let rgb_img = img.to_rgb8();
    let (orig_w, orig_h) = rgb_img.dimensions();
    let (target_h, target_w) = qwen4_smart_resize(orig_h, orig_w, max_image_tokens);
    let grid_h = target_h / QWEN4_PATCH_SIZE;
    let grid_w = target_w / QWEN4_PATCH_SIZE;
    let ph = grid_h / QWEN4_MERGE_SIZE;
    let pw = grid_w / QWEN4_MERGE_SIZE;
    Ok(Qwen4DecodedRgb {
        rgb: rgb_img.into_raw(),
        orig_h,
        orig_w,
        grid_h,
        grid_w,
        ph,
        pw,
        n_merged: (ph * pw) as usize,
    })
}

/// Raw (unencoded) image, 2-frame video temporal-group, or 1D audio span attached to a Qwen4 prompt.
#[derive(Clone, Debug)]
pub struct Qwen4RawMedia {
    /// Index in `prompt_tokens` where the `n_merged` `<|image_pad|>`, `<|video_pad|>`, or
    /// `<|audio_pad|>` tokens start.
    pub token_offset: usize,
    pub grid_h: u32,
    pub grid_w: u32,
    pub ph: u32,
    pub pw: u32,
    pub n_merged: usize,
    /// Original compressed image/audio bytes when `temporal_pair` is `None`.
    pub bytes: Arc<Vec<u8>>,
    /// Pre-decoded 2-frame RGB8 temporal pair for video groups (`rgb_t0`, `rgb_t1`, `orig_h`, `orig_w`).
    pub temporal_pair: Option<Arc<GlimmerTemporalPair>>,
    /// Pre-computed 128-bin Whisper log-mel spectrogram `[128 * audio_mel_frames]` for native audio spans.
    pub audio_mel: Option<Arc<Vec<f32>>>,
    /// Number of 100 Hz mel frames when `audio_mel` is `Some`.
    pub audio_mel_frames: usize,
}

impl Qwen4RawMedia {
    #[inline]
    pub fn is_audio(&self) -> bool {
        self.audio_mel.is_some() || (self.ph == 0 && self.pw == 0)
    }
}

/// GPU-encoded Qwen4 visual embedding span (`[n_tokens * llm_dim]` F32, already projected via `mm.2`).
#[derive(Clone, Debug)]
pub struct Qwen4ImageSpan {
    /// Index in `prompt_tokens` where the `n_tokens` visual pad tokens start.
    pub token_offset: usize,
    /// Number of merged visual tokens (`ph * pw == embeds.len() / llm_dim`).
    pub n_tokens: usize,
    /// Post-merge height (`grid_h / 2`) for 3D Interleaved M-RoPE.
    pub ph: u32,
    /// Post-merge width (`grid_w / 2`) for 3D Interleaved M-RoPE.
    pub pw: u32,
    /// Deterministic 64-bit content hash of the source image/video frame pair for multimodal
    /// Radix Prefix Cache keys and ViT embedding caching (`0` when synthetic/unspecified).
    pub content_hash: u64,
    /// Flattened `[n_tokens, llm_dim]` F32 embeddings.
    pub embeds: Arc<Vec<f32>>,
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_bytes_64(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = seed ^ (bytes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut chunks = bytes.chunks_exact(8);
    for c in chunks.by_ref() {
        let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h ^ v).rotate_left(27).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        h = (h ^ tail).rotate_left(27).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    mix64(h)
}

/// Computes a fast deterministic 64-bit content hash for a raw image, video pair, or audio clip.
pub fn qwen4_media_content_hash(item: &Qwen4RawMedia) -> u64 {
    let mut h = 0x517C_C1B7_2722_0A95u64;
    let meta = ((item.grid_h as u64) << 48)
        | ((item.grid_w as u64) << 32)
        | ((item.ph as u64) << 16)
        | (item.pw as u64);
    h = mix64(h ^ meta ^ (item.n_merged as u64));
    if item.is_audio() {
        h = mix64(h ^ 0xA0D1_0000_CAFE_BABEu64 ^ (item.audio_mel_frames as u64));
        if !item.bytes.is_empty() {
            h = hash_bytes_64(h, &item.bytes);
        } else if let Some(mel) = item.audio_mel.as_ref() {
            let raw = unsafe {
                std::slice::from_raw_parts(
                    mel.as_ptr() as *const u8,
                    mel.len() * std::mem::size_of::<f32>(),
                )
            };
            h = hash_bytes_64(h, raw);
        }
    } else if let Some(pair) = item.temporal_pair.as_ref() {
        h = mix64(h ^ 0xA5A5_5A5A_1234_5678u64 ^ ((pair.orig_h as u64) << 32) ^ (pair.orig_w as u64));
        h = hash_bytes_64(h, &pair.rgb_t0);
        h = hash_bytes_64(h, &pair.rgb_t1);
    } else {
        h = hash_bytes_64(h, &item.bytes);
    }
    if h == 0 { 1 } else { h }
}

/// Computes a content hash directly from encoded visual embeddings (fallback when `content_hash == 0`).
pub fn qwen4_span_content_hash(span: &Qwen4ImageSpan) -> u64 {
    if span.content_hash != 0 {
        return span.content_hash;
    }
    let meta = ((span.ph as u64) << 32) | (span.pw as u64) | ((span.n_tokens as u64) << 48);
    let raw = unsafe {
        std::slice::from_raw_parts(
            span.embeds.as_ptr() as *const u8,
            span.embeds.len() * std::mem::size_of::<f32>(),
        )
    };
    let h = hash_bytes_64(mix64(0x243F_6A88_85A3_08D3u64 ^ meta), raw);
    if h == 0 { 1 } else { h }
}

/// Maps `(content_hash, local_token_idx)` to a virtual multimodal Radix Prefix Cache key token
/// with MSB=1 (`>= 0x8000_0000`), guaranteed disjoint from Qwen4's 248,320-token vocabulary.
#[inline]
pub fn qwen4_virtual_vision_key(content_hash: u64, local_idx: usize) -> u32 {
    let m = mix64(content_hash ^ (local_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    0x8000_0000u32 | ((m as u32) & 0x7FFF_FFFFu32)
}

/// Builds a content-hashed Radix Prefix Cache key from raw media items (BEFORE ViT encoding!).
pub fn build_qwen4_prefix_cache_key_raw(prompt: &[u32], media: &[Qwen4RawMedia]) -> Vec<u32> {
    let mut key = prompt.to_vec();
    for m in media {
        let h = qwen4_media_content_hash(m);
        let end = (m.token_offset + m.n_merged).min(key.len());
        for (local, slot) in key[m.token_offset.min(end)..end].iter_mut().enumerate() {
            *slot = qwen4_virtual_vision_key(h, local);
        }
    }
    key
}

/// Builds the EXACT same content-hashed Radix Prefix Cache key from encoded `Qwen4ImageSpan`s.
pub fn build_qwen4_prefix_cache_key_spans(prompt: &[u32], spans: &[Qwen4ImageSpan]) -> Vec<u32> {
    let mut key = prompt.to_vec();
    for sp in spans {
        let h = qwen4_span_content_hash(sp);
        let end = (sp.token_offset + sp.n_tokens).min(key.len());
        for (local, slot) in key[sp.token_offset.min(end)..end].iter_mut().enumerate() {
            *slot = qwen4_virtual_vision_key(h, local);
        }
    }
    key
}

/// Builds official Qwen3-VL / Qwen4 3D Interleaved M-RoPE coordinates `[prompt_len * 3]`
/// (`[pt, ph, pw]` per token) and returns `(pos_3d, mrope_delta)` where
/// `mrope_delta = final_mrope_pos - prompt_len` (`<= 0`) so every subsequent generated token at
/// KV index `p >= prompt_len` has scalar 1D position `p + mrope_delta`.
pub fn build_qwen4_mrope_positions(
    prompt_len: usize,
    spans: &[Qwen4ImageSpan],
) -> (Vec<i32>, i32) {
    let mut pos_3d = vec![0i32; prompt_len * 3];
    let mut sorted: Vec<&Qwen4ImageSpan> = spans.iter().collect();
    sorted.sort_by_key(|s| s.token_offset);

    let mut cur_tok = 0usize;
    let mut mrope_pos = 0i32;

    for sp in sorted {
        let start = sp.token_offset.min(prompt_len);
        let end = (sp.token_offset + sp.n_tokens).min(prompt_len);
        while cur_tok < start {
            pos_3d[cur_tok * 3] = mrope_pos;
            pos_3d[cur_tok * 3 + 1] = mrope_pos;
            pos_3d[cur_tok * 3 + 2] = mrope_pos;
            cur_tok += 1;
            mrope_pos += 1;
        }
        if sp.ph == 0 || sp.pw == 0 {
            // 1D sequential M-RoPE for Audio spans (`delta = 0`, matching frozen Qwen4-Omni).
            for t_idx in start..end {
                pos_3d[t_idx * 3] = mrope_pos;
                pos_3d[t_idx * 3 + 1] = mrope_pos;
                pos_3d[t_idx * 3 + 2] = mrope_pos;
                mrope_pos += 1;
            }
            cur_tok = end;
            continue;
        }
        let base = mrope_pos;
        let pw = sp.pw.max(1) as usize;
        let ph = sp.ph.max(1) as i32;
        for local in 0..(end - start) {
            let t_idx = start + local;
            let y = (local / pw) as i32;
            let x = (local % pw) as i32;
            pos_3d[t_idx * 3] = base;
            pos_3d[t_idx * 3 + 1] = base + y;
            pos_3d[t_idx * 3 + 2] = base + x;
        }
        cur_tok = end;
        mrope_pos = base + ph.max(pw as i32);
    }

    while cur_tok < prompt_len {
        pos_3d[cur_tok * 3] = mrope_pos;
        pos_3d[cur_tok * 3 + 1] = mrope_pos;
        pos_3d[cur_tok * 3 + 2] = mrope_pos;
        cur_tok += 1;
        mrope_pos += 1;
    }

    let delta = mrope_pos - prompt_len as i32;
    (pos_3d, delta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smart_resize_multiples_of_32() {
        let (h, w) = qwen4_smart_resize(1080, 1920, 2048);
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!((h / 32) * (w / 32) <= 2048);

        let (h2, w2) = qwen4_smart_resize(4000, 3000, 256);
        assert_eq!(h2 % 32, 0);
        assert_eq!(w2 % 32, 0);
        assert!((h2 / 32) * (w2 / 32) <= 256);
    }

    #[test]
    fn test_build_mrope_positions_single_image() {
        // 3 text tokens, then 2x3=6 image tokens, then 2 text tokens (total 11 tokens).
        let span = Qwen4ImageSpan {
            token_offset: 3,
            n_tokens: 6,
            ph: 2,
            pw: 3,
            content_hash: 0x1234,
            embeds: Arc::new(Vec::new()),
        };
        let (pos, delta) = build_qwen4_mrope_positions(11, &[span]);
        // Text 0..3 -> (0,0,0), (1,1,1), (2,2,2)
        assert_eq!(&pos[0..9], &[0, 0, 0, 1, 1, 1, 2, 2, 2]);
        // Image 3..9 -> base=3, (3, 3+y, 3+x) for y in 0..2, x in 0..3
        assert_eq!(
            &pos[9..27],
            &[
                3, 3, 3, 3, 3, 4, 3, 3, 5,
                3, 4, 3, 3, 4, 4, 3, 4, 5,
            ]
        );
        // Next text starts at 3 + max(2, 3) = 6 -> (6,6,6), (7,7,7)
        assert_eq!(&pos[27..33], &[6, 6, 6, 7, 7, 7]);
        // final_mrope_pos = 8, prompt_len = 11 -> delta = -3
        assert_eq!(delta, -3);
    }

    #[test]
    fn test_build_mrope_positions_audio_1d_and_mixed() {
        // 2 text, 3 audio (1D: 2,3,4), 1 text (5), 2x2=4 image (6..), 1 text (8) -> total 11
        let aud = Qwen4ImageSpan {
            token_offset: 2,
            n_tokens: 3,
            ph: 0,
            pw: 0,
            content_hash: 0xAA,
            embeds: Arc::new(Vec::new()),
        };
        let img = Qwen4ImageSpan {
            token_offset: 6,
            n_tokens: 4,
            ph: 2,
            pw: 2,
            content_hash: 0xBB,
            embeds: Arc::new(Vec::new()),
        };
        let (pos, delta) = build_qwen4_mrope_positions(11, &[aud, img]);
        assert_eq!(&pos[0..18], &[
            0, 0, 0, 1, 1, 1,
            2, 2, 2, 3, 3, 3, 4, 4, 4,
            5, 5, 5,
        ]);
        assert_eq!(&pos[18..30], &[6, 6, 6, 6, 6, 7, 6, 7, 6, 6, 7, 7]);
        assert_eq!(&pos[30..33], &[8, 8, 8]);
        assert_eq!(delta, 9 - 11);
    }
}
