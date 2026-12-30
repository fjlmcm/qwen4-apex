use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use loopy_gguf::{
    dequantize_row, dequantize_row_f8_e4m3, fp32_to_ue4m3, ue4m3_to_fp32_half, GgmlType, GgufFile,
};

#[inline]
fn quantize_e2m1_fast(v_over_d: f32) -> u8 {
    let a = v_over_d.abs();
    let mag: u8 = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a < 5.0 {
        6
    } else {
        7
    };
    if v_over_d < 0.0 && mag != 0 {
        mag | 8
    } else {
        mag
    }
}

fn quantize_row_nvfp4_scaled(src: &[f32], inv_ts: f32, out: &mut [u8]) {
    let nb = src.len() / 64;
    for b in 0..nb {
        let blk = &src[b * 64..(b + 1) * 64];
        let dst = &mut out[b * 36..(b + 1) * 36];
        for s in 0..4 {
            let sub = &blk[s * 16..(s + 1) * 16];
            let mut amax = 0.0f32;
            for &v in sub {
                let av = (v * inv_ts).abs();
                if av > amax {
                    amax = av;
                }
            }
            let code = fp32_to_ue4m3(amax / 6.0);
            dst[s] = code;
            // ue4m3_to_fp32_half returns 0.5 * ue4m3; E2M1 levels are 0.5 * KVALUES_MXFP4,
            // so full E2M1 unit scale is 2.0 * ue4m3_to_fp32_half(code).
            let d_full = 2.0 * ue4m3_to_fp32_half(code);
            let inv_d = if d_full > 0.0 { inv_ts / d_full } else { 0.0 };
            for j in 0..8 {
                let q0 = quantize_e2m1_fast(sub[j] * inv_d);
                let q1 = quantize_e2m1_fast(sub[j + 8] * inv_d);
                dst[4 + s * 8 + j] = q0 | (q1 << 4);
            }
        }
    }
}

#[inline]
fn fp32_to_f8_e4m3_fast(v: f32) -> u8 {
    if v == 0.0 || v.is_nan() {
        return 0;
    }
    let a = v.abs().min(448.0);
    let mag = if a < (1.0 / 64.0) {
        let m = (a * 512.0).round() as u8;
        m.min(8)
    } else {
        fp32_to_ue4m3(a).min(0x7E)
    };
    if v.is_sign_negative() && mag != 0 {
        mag | 0x80
    } else {
        mag
    }
}

fn quantize_row_fp8_blk64(src: &[f32], out_q: &mut [u8], out_sc: &mut [f32]) {
    let nb = src.len() / 64;
    for b in 0..nb {
        let blk = &src[b * 64..(b + 1) * 64];
        let mut amax = 0.0f32;
        for &v in blk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let sc = if amax > 0.0 { amax / 448.0 } else { 0.0 };
        let inv_sc = if sc > 0.0 { 448.0 / amax } else { 0.0 };
        out_sc[b] = sc;
        let dst = &mut out_q[b * 64..(b + 1) * 64];
        for i in 0..64 {
            dst[i] = fp32_to_f8_e4m3_fast(blk[i] * inv_sc);
        }
    }
}

fn is_routed_moe(name: &str) -> bool {
    name.starts_with("blk.")
        && (name.ends_with(".ffn_gate_exps.weight")
            || name.ends_with(".ffn_up_exps.weight")
            || name.ends_with(".ffn_down_exps.weight"))
}

fn is_fp8_dense_candidate(name: &str) -> bool {
    if !name.starts_with("blk.") || !name.ends_with(".weight") || is_routed_moe(name) {
        return false;
    }
    name.contains(".attn_q.")
        || name.contains(".attn_k.")
        || name.contains(".attn_v.")
        || name.contains(".attn_qkv.")
        || name.contains(".attn_qkv_gate.")
        || name.contains(".attn_gate.")
        || name.contains(".attn_output.")
        || name.contains(".ssm_out.")
        || name.contains(".ffn_gate_shexp.")
        || name.contains(".ffn_up_shexp.")
        || name.contains(".ffn_down_shexp.")
    // Keep `.indexer.q_proj.` / `.indexer.k_proj.` (<40 MiB total across 10 QSA layers) in
    // source Q8_0/BF16 precision to preserve QSA block-selection outlier fidelity.
}

fn read_u32(b: &[u8], p: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
    *p += 4;
    v
}

fn read_u64(b: &[u8], p: &mut usize) -> u64 {
    let v = u64::from_le_bytes(b[*p..*p + 8].try_into().unwrap());
    *p += 8;
    v
}

fn skip_kv_val(b: &[u8], p: &mut usize, ty: u32) {
    match ty {
        0 | 1 | 7 => *p += 1,
        2 | 3 => *p += 2,
        4 | 5 | 6 => *p += 4,
        10 | 11 | 12 => *p += 8,
        8 => {
            let n = read_u64(b, p) as usize;
            *p += n;
        }
        9 => {
            let et = read_u32(b, p);
            let cnt = read_u64(b, p);
            for _ in 0..cnt {
                skip_kv_val(b, p, et);
            }
        }
        other => panic!("unknown kv type {other}"),
    }
}

/// Extracts raw KV entries from source GGUF, dropping `split.*` keys so output is a clean single shard.
fn filter_kv_bytes(raw: &[u8]) -> (u64, Vec<u8>) {
    assert_eq!(&raw[0..4], b"GGUF");
    let mut p = 4usize;
    let _ver = read_u32(raw, &mut p);
    let _nt = read_u64(raw, &mut p);
    let n_kv = read_u64(raw, &mut p);
    let mut kept = 0u64;
    let mut out = Vec::with_capacity(12 * 1024 * 1024);
    for _ in 0..n_kv {
        let start = p;
        let klen = read_u64(raw, &mut p) as usize;
        let key = std::str::from_utf8(&raw[p..p + klen]).unwrap_or("");
        p += klen;
        let ty = read_u32(raw, &mut p);
        skip_kv_val(raw, &mut p, ty);
        if !key.starts_with("split.") {
            out.extend_from_slice(&raw[start..p]);
            kept += 1;
        }
    }
    (kept, out)
}

#[inline]
fn align32(x: u64) -> u64 {
    (x + 31) & !31
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum RepackKind {
    CopyRaw,
    Nvfp4Moe,
    Nvfp4Scale,
    Fp8Dense,
    Fp8DenseScale,
}

struct OutTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    rel_off: u64,
    src_name: Option<String>,
    kind: RepackKind,
}

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut fp8_dense = false;
    let mut pos_args: Vec<String> = Vec::new();
    for a in raw_args {
        if a == "--fp8-dense" {
            fp8_dense = true;
        } else {
            pos_args.push(a);
        }
    }
    if pos_args.len() < 3 {
        eprintln!("Usage: repack_nvfp4 [--fp8-dense] <src.gguf> <ple.gguf> <dst.gguf>");
        std::process::exit(1);
    }
    let src_path = Path::new(&pos_args[0]);
    let ple_path = Path::new(&pos_args[1]);
    let dst_path = Path::new(&pos_args[2]);
    let t0 = Instant::now();

    let gguf = GgufFile::open_with_ple(src_path, Some(ple_path)).expect("open source gguf");
    let raw_shard = gguf.shard_raw_bytes(0);
    let (n_kv, kv_bytes) = filter_kv_bytes(raw_shard);

    // Build output tensor manifest (skip external per_layer_token_embd from shard 1 — passed via --ple!)
    let mut out_tensors: Vec<OutTensor> = Vec::new();
    let mut cur_off = 0u64;
    for info in gguf.tensors() {
        if info.name.starts_with("per_layer_token_embd.") {
            continue;
        }
        if is_routed_moe(&info.name) && info.ndims == 3 && (info.dims[0] % 64) == 0 {
            let d_in = info.dims[0] as usize;
            let d_out = info.dims[1] as usize;
            let n_exp = info.dims[2] as usize;
            let nv_bytes = n_exp * d_out * (d_in / 64) * 36;
            out_tensors.push(OutTensor {
                name: info.name.clone(),
                dims: info.dims[..info.ndims as usize].to_vec(),
                ggml_type: GgmlType::NVFP4 as u32,
                rel_off: cur_off,
                src_name: Some(info.name.clone()),
                kind: RepackKind::Nvfp4Moe,
            });
            cur_off = align32(cur_off + nv_bytes as u64);

            let scale_name = format!("{}.scale", info.name.strip_suffix(".weight").unwrap());
            let sc_bytes = n_exp * 4;
            out_tensors.push(OutTensor {
                name: scale_name,
                dims: vec![n_exp as u64],
                ggml_type: GgmlType::F32 as u32,
                rel_off: cur_off,
                src_name: Some(info.name.clone()),
                kind: RepackKind::Nvfp4Scale,
            });
            cur_off = align32(cur_off + sc_bytes as u64);
        } else if fp8_dense
            && is_fp8_dense_candidate(&info.name)
            && info.ndims == 2
            && (info.dims[0] % 64) == 0
            && info.dims[1] >= 64
        {
            let d_in = info.dims[0] as usize;
            let d_out = info.dims[1] as usize;
            let fp8_bytes = d_out * d_in;
            out_tensors.push(OutTensor {
                name: info.name.clone(),
                dims: vec![d_in as u64, d_out as u64],
                ggml_type: GgmlType::F8_E4M3 as u32,
                rel_off: cur_off,
                src_name: Some(info.name.clone()),
                kind: RepackKind::Fp8Dense,
            });
            cur_off = align32(cur_off + fp8_bytes as u64);

            let scale_name = format!("{}.scale", info.name.strip_suffix(".weight").unwrap());
            let n_sc = d_out * (d_in / 64);
            let sc_bytes = n_sc * 4;
            out_tensors.push(OutTensor {
                name: scale_name,
                dims: vec![(d_in / 64) as u64, d_out as u64],
                ggml_type: GgmlType::F32 as u32,
                rel_off: cur_off,
                src_name: Some(info.name.clone()),
                kind: RepackKind::Fp8DenseScale,
            });
            cur_off = align32(cur_off + sc_bytes as u64);
        } else {
            out_tensors.push(OutTensor {
                name: info.name.clone(),
                dims: info.dims[..info.ndims as usize].to_vec(),
                ggml_type: info.ggml_type as u32,
                rel_off: cur_off,
                src_name: Some(info.name.clone()),
                kind: RepackKind::CopyRaw,
            });
            cur_off = align32(cur_off + info.byte_size as u64);
        }
    }

    // Write GGUF v3 header + KV + tensor directory
    let mut hdr = Vec::with_capacity(kv_bytes.len() + 2 * 1024 * 1024);
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(out_tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv.to_le_bytes());
    hdr.extend_from_slice(&kv_bytes);
    for t in &out_tensors {
        hdr.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(t.name.as_bytes());
        hdr.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&t.ggml_type.to_le_bytes());
        hdr.extend_from_slice(&t.rel_off.to_le_bytes());
    }
    let data_base = align32(hdr.len() as u64);
    hdr.resize(data_base as usize, 0);
    let total_size = data_base + cur_off;

    {
        let f = File::create(dst_path).expect("create dst gguf");
        f.set_len(total_size).expect("ftruncate");
        let mut bw = BufWriter::new(&f);
        bw.write_all(&hdr).expect("write header");
        bw.flush().unwrap();
    }

    let out_file = OpenOptions::new().write(true).open(dst_path).expect("open rw");
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(32);

    // 1. Copy all raw passthrough tensors directly
    for t in &out_tensors {
        if t.kind == RepackKind::CopyRaw {
            let info = gguf.require_tensor(t.src_name.as_ref().unwrap()).unwrap();
            out_file.write_all_at(gguf.tensor_data(info), data_base + t.rel_off).unwrap();
        }
    }

    // 2. Quantize all FP8 dense tensors in parallel (when --fp8-dense is passed)
    let fp8_indices: Vec<usize> = out_tensors
        .iter()
        .enumerate()
        .filter(|(_, t)| t.kind == RepackKind::Fp8Dense)
        .map(|(i, _)| i)
        .collect();
    if !fp8_indices.is_empty() {
        let total_fp8 = fp8_indices.len();
        let next_fp8 = AtomicUsize::new(0);
        let checked_fp8 = AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..n_threads {
                sc.spawn(|| {
                    let mut f32_row: Vec<f32> = Vec::new();
                    loop {
                        let j = next_fp8.fetch_add(1, Ordering::Relaxed);
                        if j >= total_fp8 {
                            break;
                        }
                        let ti = fp8_indices[j];
                        let t_w = &out_tensors[ti];
                        let t_s = &out_tensors[ti + 1];
                        let info = gguf.require_tensor(t_w.src_name.as_ref().unwrap()).unwrap();
                        let d_in = info.dims[0] as usize;
                        let d_out = info.dims[1] as usize;
                        let nb = d_in / 64;
                        let src_row_b = info.ggml_type.row_byte_size(d_in as u64).unwrap();
                        let src_raw = gguf.tensor_data(info);

                        f32_row.resize(d_in, 0.0);
                        let mut q_mat = vec![0u8; d_out * d_in];
                        let mut sc_mat = vec![0.0f32; d_out * nb];
                        let do_check = checked_fp8.fetch_add(1, Ordering::Relaxed) == 0;
                        let mut dot = 0.0f64;
                        let mut na = 0.0f64;
                        let mut nb_acc = 0.0f64;
                        let mut dq_blk = [0.0f32; 64];

                        for r in 0..d_out {
                            let row_s = &src_raw[r * src_row_b..(r + 1) * src_row_b];
                            dequantize_row(info.ggml_type, row_s, &mut f32_row).unwrap();
                            let qr = &mut q_mat[r * d_in..(r + 1) * d_in];
                            let sr = &mut sc_mat[r * nb..(r + 1) * nb];
                            quantize_row_fp8_blk64(&f32_row, qr, sr);
                            if do_check && r < 64 {
                                for b in 0..nb {
                                    dequantize_row_f8_e4m3(&qr[b * 64..(b + 1) * 64], &mut dq_blk)
                                        .unwrap();
                                    let s = sr[b];
                                    for k in 0..64 {
                                        let a = f32_row[b * 64 + k] as f64;
                                        let bv = (dq_blk[k] * s) as f64;
                                        dot += a * bv;
                                        na += a * a;
                                        nb_acc += bv * bv;
                                    }
                                }
                            }
                        }
                        if do_check && na > 0.0 && nb_acc > 0.0 {
                            let cos = dot / (na.sqrt() * nb_acc.sqrt());
                            eprintln!("[repack-verify] {} FP8-blk64 cosine_sim={:.6}", t_w.name, cos);
                            assert!(cos > 0.999, "FP8 dense repack cosine similarity too low: {cos}");
                        }
                        out_file.write_all_at(&q_mat, data_base + t_w.rel_off).unwrap();
                        let sc_bytes = unsafe {
                            std::slice::from_raw_parts(sc_mat.as_ptr() as *const u8, sc_mat.len() * 4)
                        };
                        out_file.write_all_at(sc_bytes, data_base + t_s.rel_off).unwrap();
                    }
                });
            }
        });
        eprintln!(
            "[repack] {total_fp8} dense/shared-expert tensors quantized to FP8_E4M3+blk64 ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );
    }

    // 3. Quantize all routed MoE tensors in parallel across CPU cores!
    let moe_indices: Vec<usize> = out_tensors
        .iter()
        .enumerate()
        .filter(|(_, t)| t.kind == RepackKind::Nvfp4Moe)
        .map(|(i, _)| i)
        .collect();
    let total_moe = moe_indices.len();
    let done_moe = AtomicUsize::new(0);
    let next_job = AtomicUsize::new(0);
    let checked_cos = AtomicUsize::new(0);

    std::thread::scope(|sc| {
        for _ in 0..n_threads {
            sc.spawn(|| {
                let mut f32_exp: Vec<f32> = Vec::new();
                let mut nv_exp: Vec<u8> = Vec::new();
                loop {
                    let j = next_job.fetch_add(1, Ordering::Relaxed);
                    if j >= total_moe {
                        break;
                    }
                    let ti = moe_indices[j];
                    let t_w = &out_tensors[ti];
                    let t_s = &out_tensors[ti + 1];
                    let info = gguf.require_tensor(t_w.src_name.as_ref().unwrap()).unwrap();
                    let d_in = info.dims[0] as usize;
                    let d_out = info.dims[1] as usize;
                    let n_exp = info.dims[2] as usize;
                    let src_row_b = info.ggml_type.row_byte_size(d_in as u64).unwrap();
                    let nv_row_b = (d_in / 64) * 36;
                    let src_raw = gguf.tensor_data(info);

                    f32_exp.resize(d_out * d_in, 0.0);
                    nv_exp.resize(d_out * nv_row_b, 0);
                    let mut scales = vec![0.0f32; n_exp];

                    for e in 0..n_exp {
                        let exp_src_off = e * d_out * src_row_b;
                        let mut amax_exp = 0.0f32;
                        for r in 0..d_out {
                            let row_s = &src_raw[exp_src_off + r * src_row_b..exp_src_off + (r + 1) * src_row_b];
                            let row_f = &mut f32_exp[r * d_in..(r + 1) * d_in];
                            dequantize_row(info.ggml_type, row_s, row_f).unwrap();
                            for &v in row_f.iter() {
                                let av = v.abs();
                                if av > amax_exp {
                                    amax_exp = av;
                                }
                            }
                        }
                        let ts = (amax_exp / (6.0 * 448.0)).max(1e-12);
                        scales[e] = ts;
                        let inv_ts = 1.0 / ts;
                        for r in 0..d_out {
                            quantize_row_nvfp4_scaled(
                                &f32_exp[r * d_in..(r + 1) * d_in],
                                inv_ts,
                                &mut nv_exp[r * nv_row_b..(r + 1) * nv_row_b],
                            );
                        }
                        if e == 0 && checked_cos.fetch_add(1, Ordering::Relaxed) == 0 {
                            let mut dq = vec![0.0f32; d_in];
                            let mut dot = 0.0f64;
                            let mut na = 0.0f64;
                            let mut nb = 0.0f64;
                            for r in 0..d_out.min(64) {
                                dequantize_row(GgmlType::NVFP4, &nv_exp[r * nv_row_b..(r + 1) * nv_row_b], &mut dq).unwrap();
                                let rf = &f32_exp[r * d_in..(r + 1) * d_in];
                                for k in 0..d_in {
                                    let a = rf[k] as f64;
                                    let b = (dq[k] * ts) as f64;
                                    dot += a * b;
                                    na += a * a;
                                    nb += b * b;
                                }
                            }
                            let cos = dot / (na.sqrt() * nb.sqrt());
                            eprintln!("[repack-verify] {} exp0 cosine_sim={:.6} (ts={:.6e})", t_w.name, cos, ts);
                            assert!(cos > 0.990, "NVFP4 repack cosine similarity too low: {cos}");
                        }
                        out_file
                            .write_all_at(&nv_exp, data_base + t_w.rel_off + (e * d_out * nv_row_b) as u64)
                            .unwrap();
                    }
                    let sc_bytes = unsafe {
                        std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4)
                    };
                    out_file.write_all_at(sc_bytes, data_base + t_s.rel_off).unwrap();
                    let d = done_moe.fetch_add(1, Ordering::Relaxed) + 1;
                    if d % 20 == 0 || d == total_moe {
                        eprintln!("[repack] {d}/{total_moe} routed MoE tensors quantized to NVFP4 ({:.1}s)", t0.elapsed().as_secs_f64());
                    }
                }
            });
        }
    });

    eprintln!(
        "[repack] COMPLETE -> {} ({:.2} GiB, {} tensors) in {:.1}s!",
        dst_path.display(),
        total_size as f64 / (1u64 << 30) as f64,
        out_tensors.len(),
        t0.elapsed().as_secs_f64()
    );
}
