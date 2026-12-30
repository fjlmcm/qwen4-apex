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

// ---------------------------------------------------------------------------
// SenseNova-Decision-4B Official Video Temporal Grounding (`Video-187`)
// ---------------------------------------------------------------------------

pub const SENSENOVA_VIDEO_BASE_FRAMES: usize = 64;
pub const SENSENOVA_VIDEO_BASE_DURATION_SECS: f64 = 180.0;
pub const SENSENOVA_VIDEO_MAX_FRAMES: usize = 8_192;
pub const SENSENOVA_VIDEO_MIN_PIXELS: u32 = 4_096;
pub const SENSENOVA_VIDEO_MAX_PIXELS: u32 = 131_072;
pub const SENSENOVA_VIDEO_MAX_TOTAL_TOKENS: usize = 245_760;
pub const SENSENOVA_VIDEO_MAX_DURATION_SECS: f64 = 3_600.0;

/// Official SenseNova `duration_tiers` frame budget:
/// `64` frames for `duration_secs <= 180.0`, doubling per tier up to `8,192`.
pub fn sensenova_video_tier_frames(duration_secs: f64) -> usize {
    let dur = duration_secs.max(0.0);
    let mut frames = SENSENOVA_VIDEO_BASE_FRAMES;
    let mut tier_secs = SENSENOVA_VIDEO_BASE_DURATION_SECS;
    while dur > tier_secs && frames < SENSENOVA_VIDEO_MAX_FRAMES {
        frames *= 2;
        tier_secs *= 2.0;
    }
    frames.min(SENSENOVA_VIDEO_MAX_FRAMES)
}

/// Official SenseNova `stride = 32` (`patch_size 16 * merge_size 2`) video frame resize
/// within `4,096..=131,072` pixels per frame, dynamically capped so `n_pairs * n_merged <= 245,760`.
///
/// Returns `(target_h, target_w, grid_h, grid_w, ph, pw, n_merged)`.
pub fn sensenova_video_resize(
    orig_h: u32,
    orig_w: u32,
    n_pairs: usize,
) -> (u32, u32, u32, u32, u32, u32, usize) {
    let factor = QWEN4_SPATIAL_FACTOR; // 32
    let tile_px = factor * factor; // 1024 px per merged token
    let max_pair_tokens = (SENSENOVA_VIDEO_MAX_TOTAL_TOKENS / n_pairs.max(1)).clamp(4, 128) as u32;
    let budget_px = (max_pair_tokens * tile_px).clamp(SENSENOVA_VIDEO_MIN_PIXELS, SENSENOVA_VIDEO_MAX_PIXELS);
    let min_px = SENSENOVA_VIDEO_MIN_PIXELS.min(budget_px);

    let w = orig_w.max(1);
    let h = orig_h.max(1);
    let area = (w as f64) * (h as f64);

    let mut target_w: u32;
    let mut target_h: u32;
    if area < min_px as f64 {
        let up = (min_px as f64 / area).sqrt();
        target_w = (((w as f64 * up) / factor as f64).ceil().max(1.0) as u32) * factor;
        target_h = (((h as f64 * up) / factor as f64).ceil().max(1.0) as u32) * factor;
    } else {
        let ratio = (budget_px as f64 / area).sqrt().min(1.0);
        target_w = (((w as f64 * ratio) as u32) / factor * factor).max(factor);
        target_h = (((h as f64 * ratio) as u32) / factor * factor).max(factor);
    }

    while (target_w as u64) * (target_h as u64) < min_px as u64 {
        if target_w <= target_h {
            target_w += factor;
        } else {
            target_h += factor;
        }
    }
    if (target_w as u64) * (target_h as u64) > budget_px as u64 {
        if target_w >= target_h {
            target_w = ((budget_px / target_h) / factor * factor).max(factor);
        } else {
            target_h = ((budget_px / target_w) / factor * factor).max(factor);
        }
    }
    while (target_w as u64) * (target_h as u64) > budget_px as u64 {
        if target_w >= target_h && target_w > factor {
            target_w -= factor;
        } else if target_h > factor {
            target_h -= factor;
        } else {
            break;
        }
    }

    let grid_h = target_h / QWEN4_PATCH_SIZE;
    let grid_w = target_w / QWEN4_PATCH_SIZE;
    let ph = grid_h / QWEN4_MERGE_SIZE;
    let pw = grid_w / QWEN4_MERGE_SIZE;
    let n_merged = (ph * pw) as usize;
    (target_h, target_w, grid_h, grid_w, ph, pw, n_merged)
}

/// Prepared SenseNova `Video-187` 2-frame temporal pairs and rendered prompt header.
#[derive(Clone, Debug)]
pub struct SenseNovaPreparedVideo {
    pub duration_secs: f64,
    pub pair_midpoints_secs: Vec<f64>,
    pub tokens_per_pair: usize,
    pub total_video_tokens: usize,
    pub prompt_block: String,
    pub pairs: Vec<Qwen4RawMedia>,
}

/// Renders the official SenseNova video prompt block:
/// `Video:\n<{mid:.1} seconds><|vision_start|><|video_pad|><|vision_end|>...\nFull video duration: {dur:.6} seconds.\n`
/// (Each `<|video_pad|>` placeholder is expanded into `tokens_per_pair` `QWEN4_VIDEO_PAD_ID` tokens during tokenization.)
pub fn render_sensenova_video_prompt_block(midpoints_secs: &[f64], duration_secs: f64) -> String {
    let mut out = String::with_capacity(64 + midpoints_secs.len() * 64);
    out.push_str("Video:\n");
    for &mid in midpoints_secs {
        out.push_str(&format!(
            "<{mid:.1} seconds><|vision_start|><|video_pad|><|vision_end|>"
        ));
    }
    out.push_str(&format!(
        "\nFull video duration: {duration_secs:.6} seconds.\n"
    ));
    out
}

/// Uniformly selects up to `max_frames` indices across `times` (including both endpoints),
/// matching `OpenSenseNova`'s `_nearest_indices`.
fn select_nearest_frame_indices(times: &[f64], max_frames: usize) -> Vec<usize> {
    if times.len() <= max_frames || max_frames == 0 {
        return (0..times.len()).collect();
    }
    if max_frames == 1 {
        return vec![0];
    }
    let t0 = times[0];
    let t1 = *times.last().unwrap_or(&t0);
    let mut indices = Vec::with_capacity(max_frames);
    for step in 0..max_frames {
        let target = t0 + (t1 - t0) * (step as f64) / ((max_frames - 1) as f64);
        let right = times.partition_point(|&t| t < target);
        let idx = if right == 0 {
            0
        } else if right >= times.len() {
            times.len() - 1
        } else {
            let left = right - 1;
            if (target - times[left]).abs() <= (times[right] - target).abs() {
                left
            } else {
                right
            }
        };
        if indices.last().copied() != Some(idx) {
            indices.push(idx);
        }
    }
    indices
}

/// Builds `SenseNovaPreparedVideo` from decoded timed RGB24 frames `(timestamp_sec, width, height, rgb24)`.
///
/// Enforces `duration_tiers` sampling, even frame count (duplicating a single frame or trailing odd frame),
/// `stride = 32` `4,096..=131,072` px resize dynamically capped by `245,760` total video tokens,
/// and 2-frame `GlimmerTemporalPair` tubelet pairing.
pub fn build_sensenova_video_from_rgb_frames(
    timed_frames: Vec<(f64, u32, u32, Vec<u8>)>,
    duration_secs: f64,
) -> Result<SenseNovaPreparedVideo> {
    if !duration_secs.is_finite() || duration_secs <= 0.0 {
        return Err(EngineError::InvalidArgument(
            "missing or invalid full video duration in seconds".into(),
        ));
    }
    if timed_frames.is_empty() {
        return Err(EngineError::InvalidArgument(
            "video contained zero decodable frames".into(),
        ));
    }

    let (base_w, base_h) = (timed_frames[0].1, timed_frames[0].2);
    if base_w == 0 || base_h == 0 || base_w.max(base_h) > 200 * base_w.min(base_h) {
        return Err(EngineError::InvalidArgument(format!(
            "unsupported video frame dimensions {base_w}x{base_h}"
        )));
    }

    let times: Vec<f64> = timed_frames
        .iter()
        .map(|(t, _, _, _)| t.clamp(0.0, duration_secs))
        .collect();
    let tier_cap = sensenova_video_tier_frames(duration_secs);
    let chosen_idx = select_nearest_frame_indices(&times, tier_cap);
    let mut selected: Vec<(f64, u32, u32, Vec<u8>)> = chosen_idx
        .into_iter()
        .map(|i| timed_frames[i].clone())
        .collect();

    // Enforce even count (duplicates a single frame when len == 1, or repeats last frame when odd).
    if selected.len() % 2 != 0 {
        let last = selected.last().expect("non-empty").clone();
        selected.push(last);
    }

    // Normalize heterogeneous frame dimensions if needed.
    for f in &mut selected {
        let expected_len = (f.1 as usize)
            .checked_mul(f.2 as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| EngineError::InvalidArgument("video RGB buffer overflow".into()))?;
        if f.3.len() != expected_len {
            return Err(EngineError::InvalidArgument(format!(
                "corrupt video frame RGB24 buffer (expected {expected_len} B, got {} B)",
                f.3.len()
            )));
        }
        if f.1 != base_w || f.2 != base_h {
            let img = image::RgbImage::from_raw(f.1, f.2, std::mem::take(&mut f.3))
                .ok_or_else(|| EngineError::InvalidArgument("invalid RGB frame raster".into()))?;
            let resized = image::imageops::resize(
                &img,
                base_w,
                base_h,
                image::imageops::FilterType::CatmullRom,
            );
            f.1 = base_w;
            f.2 = base_h;
            f.3 = resized.into_raw();
        }
    }

    let n_pairs = selected.len() / 2;
    let (_target_h, _target_w, grid_h, grid_w, ph, pw, n_merged) =
        sensenova_video_resize(base_h, base_w, n_pairs);
    let total_video_tokens = n_pairs * n_merged;
    if total_video_tokens > SENSENOVA_VIDEO_MAX_TOTAL_TOKENS {
        return Err(EngineError::InvalidArgument(format!(
            "video tokens ({total_video_tokens}) exceed maximum {}",
            SENSENOVA_VIDEO_MAX_TOTAL_TOKENS
        )));
    }

    let n_patches = grid_h * grid_w;
    let mut pair_midpoints_secs = Vec::with_capacity(n_pairs);
    let mut pairs = Vec::with_capacity(n_pairs);
    let mut iter = selected.into_iter();
    while let (Some((t0, _, _, rgb0)), Some((t1, _, _, rgb1))) = (iter.next(), iter.next()) {
        let mid = 0.5 * (t0.clamp(0.0, duration_secs) + t1.clamp(0.0, duration_secs));
        pair_midpoints_secs.push(mid);
        pairs.push(Qwen4RawMedia {
            token_offset: 0,
            grid_h,
            grid_w,
            ph,
            pw,
            n_merged,
            bytes: Arc::new(Vec::new()),
            temporal_pair: Some(Arc::new(GlimmerTemporalPair {
                rgb_t0: rgb0,
                rgb_t1: rgb1,
                orig_h: base_h,
                orig_w: base_w,
                grid_h,
                grid_w,
                n_patches,
                pool_factor: 1,
            })),
            audio_mel: None,
            audio_mel_frames: 0,
        });
    }

    let prompt_block = render_sensenova_video_prompt_block(&pair_midpoints_secs, duration_secs);
    Ok(SenseNovaPreparedVideo {
        duration_secs,
        pair_midpoints_secs,
        tokens_per_pair: n_merged,
        total_video_tokens,
        prompt_block,
        pairs,
    })
}

fn decode_gif_sensenova_video(
    gif_bytes: &[u8],
    duration_hint_secs: Option<f64>,
) -> Result<SenseNovaPreparedVideo> {
    use image::AnimationDecoder as _;
    let decoder = image::codecs::gif::GifDecoder::new(Cursor::new(gif_bytes))
        .map_err(|e| EngineError::InvalidArgument(format!("failed to decode GIF video: {e}")))?;
    let raw_frames = decoder
        .into_frames()
        .collect_frames()
        .map_err(|e| EngineError::InvalidArgument(format!("failed to decode GIF frames: {e}")))?;
    if raw_frames.is_empty() {
        return Err(EngineError::InvalidArgument("GIF contains zero frames".into()));
    }

    let mut timed = Vec::with_capacity(raw_frames.len());
    let mut t_cur = 0.0f64;
    for rf in &raw_frames {
        let (num, den) = rf.delay().numer_denom_ms();
        let dur_sec = if den > 0 && num > 0 {
            (num as f64 / den as f64) / 1000.0
        } else {
            0.1
        }
        .max(0.02);
        let rgba = rf.buffer();
        let (w, h) = (rgba.width(), rgba.height());
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for px in rgba.pixels() {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        timed.push((t_cur, w, h, rgb));
        t_cur += dur_sec;
    }
    let eff_dur = duration_hint_secs
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or_else(|| t_cur.max(0.1));
    build_sensenova_video_from_rgb_frames(timed, eff_dur)
}

fn probe_video_duration_ffprobe(path: &std::path::Path) -> Option<f64> {
    let ffprobe_bin =
        std::env::var("LOOPY_FFPROBE_BIN").unwrap_or_else(|_| "ffprobe".to_string());
    // Probe stream duration first, falling back to container format duration.
    for entries in ["stream=duration", "format=duration"] {
        let mut cmd = std::process::Command::new(&ffprobe_bin);
        cmd.args(["-v", "error"]);
        if entries.starts_with("stream=") {
            cmd.args(["-select_streams", "v:0"]);
        }
        let out = cmd
            .args([
                "-show_entries",
                entries,
                "-of",
                "default=noprint_wrappers=1:nokey=1",
            ])
            .arg(path)
            .output()
            .ok()?;
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                if let Ok(d) = line.trim().parse::<f64>() {
                    if d.is_finite() && d > 0.0 {
                        return Some((d * 1e6).round() / 1e6);
                    }
                }
            }
        }
    }
    None
}

/// Decodes a video container (MP4/WebM/MOV/AVI/MKV via `ffprobe` + `ffmpeg`, or pure-Rust GIF)
/// using official SenseNova `Video-187` `duration_tiers` and dynamic `245,760`-token capping.
pub fn decode_sensenova_video(
    mime: &str,
    video_bytes: &[u8],
    duration_hint_secs: Option<f64>,
) -> Result<SenseNovaPreparedVideo> {
    if video_bytes.is_empty() {
        return Err(EngineError::InvalidArgument("empty video payload".into()));
    }
    if let Some(d) = duration_hint_secs {
        if !d.is_finite() || d <= 0.0 || d > SENSENOVA_VIDEO_MAX_DURATION_SECS {
            return Err(EngineError::InvalidArgument(format!(
                "invalid video duration {d}; expected (0, {SENSENOVA_VIDEO_MAX_DURATION_SECS}] seconds"
            )));
        }
    }
    if mime.contains("gif")
        || video_bytes.starts_with(b"GIF87a")
        || video_bytes.starts_with(b"GIF89a")
    {
        return decode_gif_sensenova_video(video_bytes, duration_hint_secs);
    }

    let ext = mime
        .rsplit('/')
        .next()
        .unwrap_or("mp4")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>();
    let ext = if ext.is_empty() { "mp4" } else { ext.as_str() };

    static SN_VID_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = SN_VID_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pid = std::process::id();
    let shm_dir = std::path::Path::new("/dev/shm");
    let base_dir = if shm_dir.is_dir() {
        shm_dir.to_path_buf()
    } else {
        std::env::temp_dir()
    };
    let tmp_path = base_dir.join(format!("loopy_sn_vid_{pid}_{seq}.{ext}"));

    struct TempFileGuard(std::path::PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _guard = TempFileGuard(tmp_path.clone());
    std::fs::write(&tmp_path, video_bytes).map_err(|e| {
        EngineError::InvalidArgument(format!("failed to stage temporary video buffer: {e}"))
    })?;

    let probed_dur = probe_video_duration_ffprobe(&tmp_path);
    if let (Some(hint), Some(probed)) = (duration_hint_secs, probed_dur) {
        if (hint - probed).abs() > 0.1 {
            return Err(EngineError::InvalidArgument(format!(
                "supplied duration ({hint:.6}s) disagrees with video file duration ({probed:.6}s)"
            )));
        }
    }
    let duration_secs = probed_dur
        .or(duration_hint_secs)
        .ok_or_else(|| {
            EngineError::InvalidArgument(
                "could not determine video duration via ffprobe (ensure ffprobe is installed or supply duration)".into(),
            )
        })?;
    if duration_secs <= 0.0 || duration_secs > SENSENOVA_VIDEO_MAX_DURATION_SECS {
        return Err(EngineError::InvalidArgument(format!(
            "video duration {duration_secs:.3}s outside supported (0, {SENSENOVA_VIDEO_MAX_DURATION_SECS}] range"
        )));
    }

    let tier_frames = sensenova_video_tier_frames(duration_secs);
    let extract_fps = (tier_frames as f64 / duration_secs.max(0.05)).clamp(0.05, 60.0);
    let ffmpeg_bin = std::env::var("LOOPY_FFMPEG_BIN").unwrap_or_else(|_| "ffmpeg".to_string());
    let output = std::process::Command::new(&ffmpeg_bin)
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-filter_threads",
            "1",
            "-filter_complex_threads",
            "1",
            "-i",
        ])
        .arg(&tmp_path)
        .args([
            "-an",
            "-sn",
            "-dn",
            "-threads",
            "2",
            "-vf",
            &format!("fps={extract_fps:.6}"),
            "-frames:v",
            &tier_frames.to_string(),
            "-f",
            "image2pipe",
            "-vcodec",
            "ppm",
            "-",
        ])
        .output()
        .map_err(|e| {
            EngineError::Unsupported(format!(
                "failed to invoke '{ffmpeg_bin}' to decode video ({mime}): {e}"
            ))
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(EngineError::InvalidArgument(format!(
            "ffmpeg failed to decode video ({mime}): {}",
            stderr.trim()
        )));
    }
    let ppm_frames = crate::glimmer_mm::parse_ppm_stream(&output.stdout)?;
    if ppm_frames.is_empty() {
        return Err(EngineError::InvalidArgument(
            "ffmpeg produced zero video frames".into(),
        ));
    }
    let n_decoded = ppm_frames.len();
    let timed: Vec<(f64, u32, u32, Vec<u8>)> = ppm_frames
        .into_iter()
        .enumerate()
        .map(|(idx, (w, h, rgb))| {
            let ts = if n_decoded <= 1 {
                0.0
            } else {
                ((idx as f64) * duration_secs / (n_decoded as f64)).min(duration_secs)
            };
            (ts, w, h, rgb)
        })
        .collect();
    build_sensenova_video_from_rgb_frames(timed, duration_secs)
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

    #[test]
    fn test_sensenova_video_duration_tiers_and_dynamic_token_cap() {
        assert_eq!(sensenova_video_tier_frames(10.0), 64);
        assert_eq!(sensenova_video_tier_frames(180.0), 64);
        assert_eq!(sensenova_video_tier_frames(180.1), 128);
        assert_eq!(sensenova_video_tier_frames(360.0), 128);
        assert_eq!(sensenova_video_tier_frames(720.0), 256);
        assert_eq!(sensenova_video_tier_frames(1440.0), 512);
        assert_eq!(sensenova_video_tier_frames(2880.0), 1024);
        assert_eq!(sensenova_video_tier_frames(3600.0), 2048);
        assert_eq!(sensenova_video_tier_frames(20000.0), 8192);

        // Normal 32-pair video (64 frames): 1920x1080 capped at <= 131072 px (128 tokens/pair), stride=32.
        let (th, tw, gh, gw, ph, pw, n_merged) = sensenova_video_resize(1080, 1920, 32);
        assert_eq!(th % 32, 0);
        assert_eq!(tw % 32, 0);
        assert!(th * tw >= SENSENOVA_VIDEO_MIN_PIXELS);
        assert!(th * tw <= SENSENOVA_VIDEO_MAX_PIXELS);
        assert_eq!(gh, th / 16);
        assert_eq!(gw, tw / 16);
        assert_eq!(ph, th / 32);
        assert_eq!(pw, tw / 32);
        assert_eq!(n_merged, (ph * pw) as usize);
        assert!(n_merged <= 128);

        // Max 4096-pair video (8192 frames): dynamically capped so 4096 * n_merged <= 245,760.
        let (th2, tw2, _, _, _, _, n_merged_max) = sensenova_video_resize(1080, 1920, 4096);
        assert_eq!(th2 % 32, 0);
        assert_eq!(tw2 % 32, 0);
        assert!(th2 * tw2 >= SENSENOVA_VIDEO_MIN_PIXELS);
        assert!(4096 * n_merged_max <= SENSENOVA_VIDEO_MAX_TOTAL_TOKENS);

        // Tiny frame (< 4096 px) upscales cleanly to >= 4096 px.
        let (th3, tw3, _, _, _, _, n_merged_min) = sensenova_video_resize(16, 16, 32);
        assert_eq!(th3 % 32, 0);
        assert_eq!(tw3 % 32, 0);
        assert!(th3 * tw3 >= SENSENOVA_VIDEO_MIN_PIXELS);
        assert!(n_merged_min >= 4);
    }

    #[test]
    fn test_sensenova_video_single_frame_duplication_and_prompt_block() {
        let rgb = vec![128u8; 64 * 64 * 3];
        // Single frame -> duplicated to 2 frames (1 temporal pair)
        let prep = build_sensenova_video_from_rgb_frames(vec![(1.2, 64, 64, rgb.clone())], 12.5)
            .expect("single-frame video");
        assert_eq!(prep.pairs.len(), 1);
        assert_eq!(prep.pair_midpoints_secs.len(), 1);
        assert!((prep.pair_midpoints_secs[0] - 1.2).abs() < 1e-9);
        assert_eq!(prep.tokens_per_pair, 4);
        assert!(prep.pairs[0].temporal_pair.is_some());
        assert_eq!(
            prep.prompt_block,
            "Video:\n<1.2 seconds><|vision_start|><|video_pad|><|vision_end|>\nFull video duration: 12.500000 seconds.\n"
        );

        // 3 frames (odd) -> padded to 4 frames (2 pairs: (0.0, 2.0)->1.0s, (4.0, 4.0)->4.0s)
        let prep3 = build_sensenova_video_from_rgb_frames(
            vec![
                (0.0, 64, 64, rgb.clone()),
                (2.0, 64, 64, rgb.clone()),
                (4.0, 64, 64, rgb),
            ],
            5.0,
        )
        .expect("3-frame video");
        assert_eq!(prep3.pairs.len(), 2);
        assert!((prep3.pair_midpoints_secs[0] - 1.0).abs() < 1e-9);
        assert!((prep3.pair_midpoints_secs[1] - 4.0).abs() < 1e-9);
        assert!(prep3.prompt_block.contains("<1.0 seconds><|vision_start|><|video_pad|><|vision_end|><4.0 seconds><|vision_start|><|video_pad|><|vision_end|>"));
        assert!(prep3.prompt_block.ends_with("\nFull video duration: 5.000000 seconds.\n"));
    }
}
