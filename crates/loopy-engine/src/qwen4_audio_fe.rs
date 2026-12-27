//! Pure-Rust 16 kHz Audio Frontend & Exact Whisper 128-bin Log-Mel Spectrogram for Qwen4-Omni AuT.
//!
//! Decodes PCM/Float WAV natively with zero external dependencies (falling back to `ffmpeg` for
//! MP3/M4A/FLAC/OGG/WEBM), resamples to 16 kHz mono, and computes the exact 128-bin Slaney log-mel
//! spectrogram matching HuggingFace `WhisperFeatureExtractor(feature_size=128, n_fft=400, hop_length=160)`.

use std::f64::consts::PI;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use base64::Engine as _;

use crate::error::{EngineError, Result};

/// Decodes either a `data:audio/...;base64,<payload>` URL or a raw base64 audio payload
/// (as used by OpenAI `{"type": "input_audio", "input_audio": {"data": "...", "format": "wav"}}`).
pub fn decode_data_url_or_base64_audio(raw: &str) -> Result<Vec<u8>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(EngineError::InvalidArgument("audio data is empty".into()));
    }
    let b64 = if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err(EngineError::InvalidArgument(
                "invalid audio data URL (missing comma)".into(),
            ));
        };
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err(EngineError::InvalidArgument(
                "audio data URL must be base64-encoded".into(),
            ));
        }
        payload.trim()
    } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(EngineError::InvalidArgument(
            "remote HTTP audio URLs are not fetched by the server; send base64 input_audio or data:audio/*;base64 URLs".into(),
        ));
    } else {
        trimmed
    };
    let clean: String = b64.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(clean.as_bytes())
        .map_err(|e| EngineError::InvalidArgument(format!("invalid base64 audio payload: {e}")))?;
    if bytes.is_empty() {
        return Err(EngineError::InvalidArgument("decoded audio payload is empty".into()));
    }
    Ok(bytes)
}

pub const QWEN4_AUDIO_START_ID: u32 = 248_070;
pub const QWEN4_AUDIO_END_ID: u32 = 248_071;
pub const QWEN4_AUDIO_PAD_ID: u32 = 248_076;

pub const QWEN4_AUDIO_SR: u32 = 16_000;
pub const QWEN4_AUDIO_N_FFT: usize = 400;
pub const QWEN4_AUDIO_HOP: usize = 160;
pub const QWEN4_AUDIO_N_MELS: usize = 128;
pub const QWEN4_AUDIO_N_WINDOW: usize = 50;

/// Exact Qwen3-Omni AuT 8x Conv2D output length formula (chunk = 2 * n_window = 100 mel frames).
pub fn qwen4_aut_output_tokens(n_mel_frames: usize) -> usize {
    if n_mel_frames == 0 {
        return 0;
    }
    let conv3 = |mut x: usize| -> usize {
        x = (x - 1) / 2 + 1;
        x = (x - 1) / 2 + 1;
        x = (x - 1) / 2 + 1;
        x
    };
    let chunk = 2 * QWEN4_AUDIO_N_WINDOW; // 100
    let per_chunk = conv3(chunk); // 13
    let n_full = n_mel_frames / chunk;
    let rem = n_mel_frames % chunk;
    n_full * per_chunk + if rem > 0 { conv3(rem) } else { 0 }
}

/// Decodes raw audio bytes (WAV natively; MP3/M4A/OGG/FLAC/WEBM via `ffmpeg`) to 16 kHz mono f32 PCM.
pub fn decode_audio_to_16k_mono(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        if let Ok((pcm, sr)) = decode_wav_mono(bytes) {
            return Ok(resample_linear_sinc(&pcm, sr, QWEN4_AUDIO_SR));
        }
    }
    decode_via_ffmpeg_16k(bytes)
}

fn decode_wav_mono(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let mut pos = 12usize;
    let mut audio_fmt = 0u16;
    let mut n_channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
        pos += 8;
        let end = (pos + sz).min(bytes.len());
        if id == b"fmt " && end - pos >= 16 {
            audio_fmt = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            n_channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[pos..end]);
        }
        pos = end + (sz & 1);
    }

    let data = data_slice.ok_or_else(|| EngineError::InvalidArgument("WAV missing data chunk".into()))?;
    if n_channels == 0 || sample_rate == 0 {
        return Err(EngineError::InvalidArgument("invalid WAV header".into()));
    }
    let ch = n_channels as usize;
    let bps = (bits_per_sample as usize) / 8;
    if bps == 0 || (audio_fmt != 1 && audio_fmt != 3) {
        return Err(EngineError::InvalidArgument(format!("unsupported WAV format={audio_fmt} bits={bits_per_sample}")));
    }
    let frame_bytes = ch * bps;
    let n_frames = data.len() / frame_bytes;
    let mut out = Vec::with_capacity(n_frames);

    for f in 0..n_frames {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let off = f * frame_bytes + c * bps;
            let v = match (audio_fmt, bits_per_sample) {
                (1, 8) => (data[off] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([data[off], data[off + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    let s = ((data[off] as i32) | ((data[off + 1] as i32) << 8) | ((data[off + 2] as i32) << 16)) << 8 >> 8;
                    s as f32 / 8_388_608.0
                }
                (1, 32) => i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as f32 / 2_147_483_648.0,
                (3, 32) => f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]),
                _ => return Err(EngineError::InvalidArgument(format!("unsupported WAV bits={bits_per_sample}"))),
            };
            acc += v;
        }
        out.push((acc / ch as f32).clamp(-1.0, 1.0));
    }
    Ok((out, sample_rate))
}

fn decode_via_ffmpeg_16k(bytes: &[u8]) -> Result<Vec<f32>> {
    let mut child = Command::new("ffmpeg")
        .args(["-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| EngineError::InvalidArgument(format!("audio decode requires WAV or ffmpeg: {e}")))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(bytes);
    }
    let output = child
        .wait_with_output()
        .map_err(|e| EngineError::InvalidArgument(format!("ffmpeg audio decode failed: {e}")))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(EngineError::InvalidArgument(format!("ffmpeg audio decode failed: {err}")));
    }
    let n = output.stdout.len() / 4;
    let mut pcm = Vec::with_capacity(n);
    for ch in output.stdout.chunks_exact(4) {
        pcm.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]).clamp(-1.0, 1.0));
    }
    Ok(pcm)
}

fn resample_linear_sinc(pcm: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || pcm.is_empty() {
        return pcm.to_vec();
    }
    let ratio = src_sr as f64 / dst_sr as f64;
    let out_len = ((pcm.len() as f64 / ratio).round() as usize).max(1);
    let mut out = Vec::with_capacity(out_len);
    // Windowed sinc (Lanczos-3) with anti-aliasing cutoff when downsampling.
    let a = 3.0f64;
    let cutoff = (dst_sr as f64 / src_sr as f64).min(1.0);
    let radius = ((a / cutoff).ceil() as isize).max(3);
    for i in 0..out_len {
        let center = (i as f64 + 0.5) * ratio - 0.5;
        let lo = (center.floor() as isize - radius).max(0);
        let hi = (center.ceil() as isize + radius).min(pcm.len() as isize - 1);
        let mut sum = 0.0f64;
        let mut wsum = 0.0f64;
        for j in lo..=hi {
            let d = (j as f64 - center) * cutoff;
            let w = if d.abs() < 1e-12 {
                1.0
            } else if d.abs() >= a {
                0.0
            } else {
                let pd = PI * d;
                let pda = pd / a;
                (pd.sin() / pd) * (pda.sin() / pda)
            };
            sum += pcm[j as usize] as f64 * w;
            wsum += w;
        }
        out.push(if wsum > 1e-12 { (sum / wsum) as f32 } else { 0.0 });
    }
    out
}

struct WhisperMelTables {
    hann: [f32; QWEN4_AUDIO_N_FFT],
    cos_tab: Vec<f32>, // [201 * 400]
    sin_tab: Vec<f32>, // [201 * 400]
    mel_fb: Vec<f32>,  // [128 * 201]
}

fn mel_tables() -> &'static WhisperMelTables {
    static TAB: OnceLock<WhisperMelTables> = OnceLock::new();
    TAB.get_or_init(|| {
        let n_fft = QWEN4_AUDIO_N_FFT;
        let n_bins = n_fft / 2 + 1; // 201
        let mut hann = [0.0f32; QWEN4_AUDIO_N_FFT];
        for n in 0..n_fft {
            hann[n] = (0.5 * (1.0 - (2.0 * PI * (n as f64) / (n_fft as f64)).cos())) as f32;
        }
        let mut cos_tab = vec![0.0f32; n_bins * n_fft];
        let mut sin_tab = vec![0.0f32; n_bins * n_fft];
        for k in 0..n_bins {
            let wk = -2.0 * PI * (k as f64) / (n_fft as f64);
            for n in 0..n_fft {
                let ang = wk * (n as f64);
                cos_tab[k * n_fft + n] = ang.cos() as f32;
                sin_tab[k * n_fft + n] = ang.sin() as f32;
            }
        }
        // Slaney mel filterbank (matches HuggingFace WhisperFeatureExtractor / librosa)
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        let hz_to_mel = |hz: f64| -> f64 {
            if hz < min_log_hz {
                hz / f_sp
            } else {
                min_log_mel + (hz / min_log_hz).ln() / logstep
            }
        };
        let mel_to_hz = |mel: f64| -> f64 {
            if mel < min_log_mel {
                mel * f_sp
            } else {
                min_log_hz * (logstep * (mel - min_log_mel)).exp()
            }
        };
        let m_min = hz_to_mel(0.0);
        let m_max = hz_to_mel(8000.0);
        let n_mels = QWEN4_AUDIO_N_MELS;
        let mut f_pts = vec![0.0f64; n_mels + 2];
        for i in 0..=(n_mels + 1) {
            let m = m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64);
            f_pts[i] = mel_to_hz(m);
        }
        let mut mel_fb = vec![0.0f32; n_mels * n_bins];
        for m in 0..n_mels {
            let f_lo = f_pts[m];
            let f_mid = f_pts[m + 1];
            let f_hi = f_pts[m + 2];
            let enorm = 2.0 / (f_hi - f_lo);
            for k in 0..n_bins {
                let fk = (k as f64) * (QWEN4_AUDIO_SR as f64) / (n_fft as f64);
                let up = (fk - f_lo) / (f_mid - f_lo);
                let dn = (f_hi - fk) / (f_hi - f_mid);
                let w = up.min(dn).max(0.0) * enorm;
                mel_fb[m * n_bins + k] = w as f32;
            }
        }
        WhisperMelTables {
            hann,
            cos_tab,
            sin_tab,
            mel_fb,
        }
    })
}

/// Computes exact 128-bin Whisper log-mel spectrogram `[128, n_mel_frames]` (mel-major) from 16 kHz mono PCM.
pub fn compute_whisper_log_mel_128(pcm_16k: &[f32]) -> (Vec<f32>, usize) {
    let tab = mel_tables();
    let n_fft = QWEN4_AUDIO_N_FFT;
    let hop = QWEN4_AUDIO_HOP;
    let pad = n_fft / 2; // 200
    let n_bins = n_fft / 2 + 1; // 201

    let mut wav = pcm_16k.to_vec();
    if wav.len() < n_fft {
        wav.resize(n_fft, 0.0);
    }
    let n_frames = wav.len() / hop; // matches HF WhisperFeatureExtractor (drops final frame)
    if n_frames == 0 {
        return (vec![0.0; QWEN4_AUDIO_N_MELS], 1);
    }

    // Center reflect padding (matching torch.stft(..., center=True, pad_mode="reflect"))
    let orig_len = wav.len();
    let mut padded = Vec::with_capacity(orig_len + 2 * pad);
    for i in (1..=pad).rev() {
        let idx = i.min(orig_len - 1);
        padded.push(wav[idx]);
    }
    padded.extend_from_slice(&wav);
    for i in 1..=pad {
        let idx = orig_len.saturating_sub(1 + i);
        padded.push(wav[idx]);
    }

    let mut mel = vec![0.0f32; QWEN4_AUDIO_N_MELS * n_frames];
    let mut frame_win = [0.0f32; QWEN4_AUDIO_N_FFT];
    let mut power = [0.0f32; 201];
    let mut max_log = f32::NEG_INFINITY;

    for t in 0..n_frames {
        let start = t * hop;
        for n in 0..n_fft {
            frame_win[n] = padded[start + n] * tab.hann[n];
        }
        for k in 0..n_bins {
            let cb = &tab.cos_tab[k * n_fft..(k + 1) * n_fft];
            let sb = &tab.sin_tab[k * n_fft..(k + 1) * n_fft];
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for n in 0..n_fft {
                let x = frame_win[n];
                re += x * cb[n];
                im += x * sb[n];
            }
            power[k] = re * re + im * im;
        }
        for m in 0..QWEN4_AUDIO_N_MELS {
            let fb = &tab.mel_fb[m * n_bins..(m + 1) * n_bins];
            let mut s = 0.0f32;
            for k in 0..n_bins {
                s += fb[k] * power[k];
            }
            let lg = s.max(1e-10).log10();
            if lg > max_log {
                max_log = lg;
            }
            mel[m * n_frames + t] = lg;
        }
    }

    let floor = max_log - 8.0;
    for v in &mut mel {
        *v = ((*v).max(floor) + 4.0) * 0.25;
    }
    (mel, n_frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aut_output_lengths_matches_hf() {
        assert_eq!(qwen4_aut_output_tokens(100), 13);
        assert_eq!(qwen4_aut_output_tokens(200), 26);
        assert_eq!(qwen4_aut_output_tokens(300), 39);
        assert_eq!(qwen4_aut_output_tokens(150), 13 + 7);
        assert_eq!(qwen4_aut_output_tokens(1), 1);
    }

    #[test]
    fn test_whisper_log_mel_shape_and_bounds() {
        let pcm: Vec<f32> = (0..16_000).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.5).collect();
        let (mel, n_frames) = compute_whisper_log_mel_128(&pcm);
        assert_eq!(n_frames, 100);
        assert_eq!(mel.len(), 128 * 100);
        assert!(mel.iter().all(|v| v.is_finite()));
        assert_eq!(qwen4_aut_output_tokens(n_frames), 13);
    }
}
