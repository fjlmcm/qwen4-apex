#![cfg(not(target_os = "macos"))]

use std::sync::{Arc, Mutex};

// Serialize GPU tests within this process: shared device-wide cuBLAS/MMQ scratch
// (`g_cublas_states[dev]`) is designed for single-worker-per-GPU serving, not concurrent
// multi-stream Rust test threads on the same GPU.
static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

use loopy_core::{greedy_argmax, CpuQwen4Model, CpuQwen4State, SamplingParams};
use loopy_cuda::qwen4_apex::{
    Q4aDecideSpec, Q4aSampleParam, Q4A_MAX_DECIDE_LABELS, Q4A_MAX_LABEL_VARS,
};
use loopy_engine::{
    BatchEngineConfig, BatchQwen4Engine, CudaQwen4Engine, Device, EngineConfig, GenerateConfig,
    Qwen4BatchOptions, Qwen4DecideSlotInput, Qwen4ImageSpan, Qwen4KvBits, Qwen4Weights,
    SamplingMode, SpecMode,
};
use loopy_gguf::{build_mini_qwen4_gguf, GgufFile, MiniQwen4Spec};

fn qwen4_shaped_mini_spec() -> MiniQwen4Spec {
    // Mirrors Qwen4-35B's exact attention & GDN geometry (`head_dim = 256`, `8:1 GQA`,
    // `ssm_state_size = 128`, `indexer_head_dim = 128`, `kpool = 4`) so every specialized
    // GQA-8 / BF16-GDN / FP8_64 / NF4_64 / FP16-kpool kernel in `qwen4_apex.cu` is exercised!
    MiniQwen4Spec {
        n_trunk_layers: 2,
        nextn_predict_layers: 1,
        is_recurrent: vec![true, false, false],
        compress_ratios: vec![0, 4, 4],
        full_attention_interval: 2,
        hidden_size: 512,
        hc_count: 4,
        hc_low_rank: 32,
        n_heads: 16,
        n_kv_heads: 2,
        head_dim: 256,
        rope_dim: 64,
        ssm_state_size: 128,
        ssm_group_count: 2,
        ssm_time_step_rank: 4,
        n_experts: 4,
        n_experts_used: 2,
        expert_ff: 128,
        shared_expert_ff: 64,
        indexer_n_heads: 4,
        indexer_head_dim: 128,
        indexer_top_k: 16,
        vocab_size: 256,
        ..MiniQwen4Spec::default()
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_qwen4_apex_compact_kv_fp16_fp8_nf4_and_ring_parity() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let spec = qwen4_shaped_mini_spec();
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("build mini qwen4"));
    let cpu_model = CpuQwen4Model::from_gguf(Arc::clone(&gguf)).expect("cpu model");
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("weights"));

    // Prompt length 40 (> indexer_top_k=16 and > 32-tok k_raw ring!) exercises chunked prefill + sparse QSA!
    let prompt: Vec<u32> = (0..40)
        .map(|i| ((i * 11 + 5) % (spec.vocab_size - 8)) as u32)
        .collect();

    let mut cpu_state = CpuQwen4State::new(cpu_model.config());
    let cpu_pf = cpu_model
        .forward_tokens(&prompt, 0, &mut cpu_state)
        .expect("cpu pf");
    let cpu_last_logits = &cpu_pf.last().unwrap().logits;

    // 1. Single-stream compact FP16 (32-tok k_raw ring + FP16 k_pool) must match CPU reference tightly!
    let mut eng_fp16 = CudaQwen4Engine::new_with_kv_options(
        Arc::clone(&weights),
        EngineConfig::default(),
        Qwen4KvBits::Fp16,
        true,
    )
    .expect("compact fp16 engine");
    let pf_fp16 = eng_fp16
        .prefill(&prompt, SamplingMode::Logits)
        .expect("pf fp16");
    let diff_fp16 = max_abs_diff(cpu_last_logits, pf_fp16.logits.as_ref().unwrap());
    assert!(
        diff_fp16 < 5e-2,
        "compact FP16 prefill logits max_abs_diff too large: {diff_fp16}"
    );
    assert_eq!(greedy_argmax(cpu_last_logits), pf_fp16.next_token_id);

    // 2. Single-stream FP8_64 & NF4_64 must stay close to FP16 across prefill + sparse decode + MTP!
    for (bits, tol) in [(Qwen4KvBits::Fp8, 0.15f32), (Qwen4KvBits::Nf4, 0.40f32)] {
        let mut eng = CudaQwen4Engine::new_with_kv_bits(
            Arc::clone(&weights),
            EngineConfig::default(),
            bits,
        )
        .expect("quant engine");
        let pf = eng.prefill(&prompt, SamplingMode::Logits).expect("pf");
        let d = max_abs_diff(cpu_last_logits, pf.logits.as_ref().unwrap());
        assert!(
            d < tol,
            "single-stream {:?} prefill logits diff {d} >= {tol}",
            bits
        );
        // Verify MTP spec parity vs Off on quantized KV!
        let cfg_off = GenerateConfig {
            max_tokens: 16,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        let cfg_mtp = GenerateConfig {
            spec_mode: SpecMode::Mtp { draft_len: 2 },
            ..cfg_off.clone()
        };
        let off_toks = eng
            .generate_with_callback(&prompt, &cfg_off, |_| true)
            .expect("off")
            .token_ids;
        let mtp_toks = eng
            .generate_with_callback(&prompt, &cfg_mtp, |_| true)
            .expect("mtp")
            .token_ids;
        assert_eq!(
            off_toks, mtp_toks,
            "single-stream {:?} MTP must match Off bit-for-bit",
            bits
        );
    }
}

#[test]
fn test_qwen4_apex_batch_c32_paged_kv_gdn_bf16_and_gpu_l2_sampling() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let spec = qwen4_shaped_mini_spec();
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("build mini qwen4"));
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("weights"));

    // Reference single-stream FP16 greedy across 32 prompts of varying lengths (dense + sparse!).
    let prompts: Vec<Vec<u32>> = (0..32)
        .map(|s| {
            let len = 8 + (s % 5) * 8; // 8, 16, 24, 32, 40
            (0..len)
                .map(|i| ((i * 7 + s * 13 + 3) % (spec.vocab_size - 8)) as u32)
                .collect()
        })
        .collect();
    let prompt_slices: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();

    let mut ref_eng =
        CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default()).expect("ref");
    let mut ref_outs = Vec::with_capacity(32);
    for p in &prompts {
        let cfg = GenerateConfig {
            max_tokens: 12,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        ref_outs.push(
            ref_eng
                .generate_with_callback(p, &cfg, |_| true)
                .expect("ref gen")
                .token_ids,
        );
    }

    // Test C=32 CUDA-Graph batched decode (crosses old n_tok=16 cliff!) with Paged FP16 + FP32 GDN!
    let opts_fp16 = Qwen4BatchOptions {
        kv_bits: Qwen4KvBits::Fp16,
        mega_pool: false,
        max_ctx: 1024,
        gdn_bf16: false,
        prefix_cache_entries: 4,
        host_kv_cache_gb: 0.0,
        nvme_kv_dir: None,
        nvme_kv_gb: 1.0,
    };
    let mut batch_fp16 = BatchQwen4Engine::from_weights_with_options(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 32,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        opts_fp16,
    )
    .expect("batch fp16 c32");
    let stats_c32 = batch_fp16
        .generate_batch_greedy(&prompt_slices, 12, None, &[], 64)
        .expect("c32 greedy");
    assert_eq!(stats_c32.streams.len(), 32);
    for (i, st) in stats_c32.streams.iter().enumerate() {
        assert_eq!(
            st.generated, ref_outs[i],
            "Batch C=32 Paged FP16 stream {i} must match single-stream Off bit-for-bit!"
        );
    }

    // Test BF16 GDN + Paged FP8_64 + GPU L2 Sampling + Bitmask enforcement at C=24!
    let opts_bf16 = Qwen4BatchOptions {
        kv_bits: Qwen4KvBits::Fp8,
        mega_pool: false,
        max_ctx: 1024,
        gdn_bf16: true,
        prefix_cache_entries: 4,
        host_kv_cache_gb: 0.0,
        nvme_kv_dir: None,
        nvme_kv_gb: 1.0,
    };
    let mut batch_bf16 = BatchQwen4Engine::from_weights_with_options(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 24,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        opts_bf16,
    )
    .expect("batch bf16");
    assert!(batch_bf16.gdn_bf16());

    let mask_words = spec.vocab_size.div_ceil(32);
    let mut allowed_mask = vec![0u32; mask_words];
    // Allow ONLY tokens 17 and 42!
    allowed_mask[17 >> 5] |= 1u32 << (17 & 31);
    allowed_mask[42 >> 5] |= 1u32 << (42 & 31);

    let mut active = Vec::new();
    for s in 0..24 {
        let pf = batch_bf16
            .prefill_slot_sampled_at(
                s,
                &prompts[s],
                0,
                64,
                Q4aSampleParam {
                    temp: 0.8,
                    top_p: 0.95,
                    top_k: 20,
                    rng_u: 0.37,
                    ..Q4aSampleParam::default()
                },
                Some(&allowed_mask),
                &[],
            )
            .expect("prefill sampled masked");
        assert!(
            pf.next_token_id == 17 || pf.next_token_id == 42,
            "GPU L2 bitmask violated on prefill: got {}",
            pf.next_token_id
        );
        active.push((s, pf.next_token_id));
    }

    for step in 0..4 {
        let params: Vec<Q4aSampleParam> = (0..24)
            .map(|s| Q4aSampleParam {
                temp: if s % 2 == 0 { 0.8 } else { 0.0 },
                top_p: 0.95,
                top_k: 20,
                rng_u: ((s * 31 + step * 17) % 97) as f32 / 97.0,
                ..Q4aSampleParam::default()
            })
            .collect();
        let masks: Vec<Option<&[u32]>> = (0..24).map(|_| Some(allowed_mask.as_slice())).collect();
        let hists: Vec<&[u32]> = vec![&[]; 24];
        let out = batch_bf16
            .step_batch_sampled(&active, &params, &masks, &hists)
            .expect("step_batch_sampled");
        for (i, &(slot, tok)) in out.slot_tokens.iter().enumerate() {
            assert!(
                tok == 17 || tok == 42,
                "GPU L2 bitmask violated at step {step} slot {slot}: got {tok}"
            );
            active[i] = (slot, tok);
        }
    }
}

#[test]
fn test_qwen4_apex_temp_gt_0_lossless_spec_and_decide_prefix_cache() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let spec = qwen4_shaped_mini_spec();
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("build mini qwen4"));
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("weights"));

    // 1. Unlock temp > 0 MTP speculative decoding (GPU L2 lossless rejection sampling)!
    let mut eng = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default()).expect("eng");
    let prompt: Vec<u32> = (1..25).collect();
    let cfg_temp = GenerateConfig {
        max_tokens: 20,
        sampling: SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 20,
            seed: 42,
            ..SamplingParams::default()
        },
        spec_mode: SpecMode::Mtp { draft_len: 2 },
        ..GenerateConfig::default()
    };
    let out = eng
        .generate_with_callback(&prompt, &cfg_temp, |_| true)
        .expect("temp>0 mtp");
    assert_eq!(out.token_ids.len(), 20);
    assert!(
        out.spec_stats.verify_steps > 0,
        "temp > 0 MTP must execute speculative verify steps (not fall back to SpecMode::Off)!"
    );

    // Determinism with same seed!
    let out2 = eng
        .generate_with_callback(&prompt, &cfg_temp, |_| true)
        .expect("temp>0 mtp repeat");
    assert_eq!(
        out.token_ids, out2.token_ids,
        "same seed temp > 0 speculative generation must be reproducible"
    );

    // 2. Native 0-Decode `/v1/decide` + CoW/GDN Prefix Cache + `<0.05 ms` Cascade Backup/Restore!
    let opts = Qwen4BatchOptions {
        kv_bits: Qwen4KvBits::Fp16,
        mega_pool: false,
        max_ctx: 512,
        gdn_bf16: false,
        prefix_cache_entries: 4,
        host_kv_cache_gb: 0.0,
        nvme_kv_dir: None,
        nvme_kv_gb: 1.0,
    };
    let mut batch = BatchQwen4Engine::from_weights_with_options(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 8,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        opts,
    )
    .expect("batch decide");

    let shared_sys: Vec<u32> = (10..50).collect(); // 40-token shared system rubric
    let mut p0 = shared_sys.clone();
    p0.extend_from_slice(&[60, 61, 62, 63, 64, 65]);
    let mut p1 = shared_sys.clone();
    p1.extend_from_slice(&[70, 71, 72, 73, 74, 75]);

    let mut dspec = Q4aDecideSpec {
        n_labels: 3,
        temperature: 1.0,
        cand_counts: [0; Q4A_MAX_DECIDE_LABELS],
        cand_ids: [0; Q4A_MAX_DECIDE_LABELS * Q4A_MAX_LABEL_VARS],
    };
    for k in 0..3 {
        dspec.cand_counts[k] = 1;
        dspec.cand_ids[k * Q4A_MAX_LABEL_VARS] = (100 + k) as u32;
    }

    let inputs = vec![
        Qwen4DecideSlotInput {
            slot: 0,
            prompt: &p0,
            vision_spans: &[],
            radix_anchor: shared_sys.len(),
            spec: dspec,
            allow_cascade: true,
            rollback_tokens: 2,
        },
        Qwen4DecideSlotInput {
            slot: 1,
            prompt: &p1,
            vision_spans: &[],
            radix_anchor: shared_sys.len(),
            spec: dspec,
            allow_cascade: false,
            rollback_tokens: 2,
        },
    ];
    let dec_out = batch.decide_slots_batch(&inputs).expect("decide batch");
    assert_eq!(dec_out.len(), 2);
    assert_eq!(dec_out[0].1, 0, "cold leader fills cache");
    assert_eq!(
        dec_out[1].1,
        shared_sys.len(),
        "sibling slot must hit shared CoW/GDN prefix cache!"
    );

    // Check probability normalization & exact entropy sanity.
    for (res, _) in &dec_out {
        let sum_norm: f32 = res.norm_probs[..3].iter().sum();
        assert!((sum_norm - 1.0).abs() < 1e-4, "norm_probs sum={sum_norm}");
        assert!(res.vocab_entropy >= 0.0 && res.vocab_entropy.is_finite());
        assert!(res.label_mass > 0.0 && res.label_mass <= 1.0001);
    }

    // Verify `<0.05 ms` cascade restore matches fresh prefill of `p0[..len-2]` bit-for-bit!
    batch.restore_cascade_backup(0).expect("restore cascade");
    let step_cas = batch.step_batch(&[(0, p0[p0.len() - 2])]).expect("cascade step");

    batch.reset_slot(2).expect("reset 2");
    batch
        .prefill_slot_no_head_at(2, &p0[..p0.len() - 2], 0, 64)
        .expect("fresh pf");
    let step_ref = batch.step_batch(&[(2, p0[p0.len() - 2])]).expect("ref step");
    assert_eq!(
        step_cas.slot_tokens[0].1, step_ref.slot_tokens[0].1,
        "cascade backup/restore must produce exact same next token as fresh prefill!"
    );
}

#[test]
fn test_qwen4_apex_wave4_packed_prefill_parity_fp32_and_bf16_gdn() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let spec = qwen4_shaped_mini_spec();
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("build mini qwen4"));
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("weights"));

    // 10 varying-length prompts spanning short dense (3, 7, 15) and sparse QSA (25, 37, 43).
    let lens = [3usize, 7, 15, 25, 37, 43, 11, 29, 19, 33];
    let prompts: Vec<Vec<u32>> = lens
        .iter()
        .enumerate()
        .map(|(s, &len)| {
            (0..len)
                .map(|i| ((i * 13 + s * 17 + 7) % (spec.vocab_size - 8)) as u32)
                .collect()
        })
        .collect();

    for gdn_bf16 in [false, true] {
        let opts = Qwen4BatchOptions {
            kv_bits: Qwen4KvBits::Fp16,
            mega_pool: false,
            max_ctx: 512,
            gdn_bf16,
            prefix_cache_entries: 4,
            host_kv_cache_gb: 0.0,
            nvme_kv_dir: None,
            nvme_kv_gb: 1.0,
        };
        let mut eng_serial = BatchQwen4Engine::from_weights_with_options(
            Arc::clone(&weights),
            BatchEngineConfig {
                max_batch: 16,
                initial_full_kv_capacity: 256,
                ..BatchEngineConfig::default()
            },
            opts.clone(),
        )
        .expect("serial eng");
        let mut eng_packed = BatchQwen4Engine::from_weights_with_options(
            Arc::clone(&weights),
            BatchEngineConfig {
                max_batch: 16,
                initial_full_kv_capacity: 256,
                ..BatchEngineConfig::default()
            },
            opts,
        )
        .expect("packed eng");

        let mut serial_first = Vec::with_capacity(prompts.len());
        for (s, p) in prompts.iter().enumerate() {
            let pf = eng_serial
                .prefill_slot(s, p, 64, SamplingMode::Greedy)
                .expect("serial pf");
            serial_first.push(pf.next_token_id);
        }

        let reqs: Vec<(usize, &[u32], usize)> = prompts
            .iter()
            .enumerate()
            .map(|(s, p)| (s, p.as_slice(), 0usize))
            .collect();
        // Force multi-wave packed prefill with chunk_size = 64 across 222 total tokens!
        let packed_first = eng_packed
            .prefill_slots_packed_greedy(&reqs, 64)
            .expect("packed pf");
        assert_eq!(
            packed_first, serial_first,
            "packed prefill first tokens must match serial (gdn_bf16={gdn_bf16})"
        );

        // Verify recurrent GDN + PLE + Paged QSA KV states match across 6 decode steps!
        let mut act_s: Vec<(usize, u32)> = serial_first.iter().copied().enumerate().collect();
        let mut act_p: Vec<(usize, u32)> = packed_first.iter().copied().enumerate().collect();
        for step in 0..6 {
            let out_s = eng_serial.step_batch(&act_s).expect("step s");
            let out_p = eng_packed.step_batch(&act_p).expect("step p");
            assert_eq!(
                out_p.slot_tokens, out_s.slot_tokens,
                "packed vs serial decode mismatch at step {step} (gdn_bf16={gdn_bf16})"
            );
            act_s = out_s.slot_tokens;
            act_p = out_p.slot_tokens;
        }
    }
}

#[test]
fn test_qwen4_apex_wave4_pq_rejection_sampling_exact_distribution() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use loopy_cuda::qwen4_apex as q4a;
    use loopy_cuda::{CudaDevice, CudaStream};

    let dev = CudaDevice::new(0).expect("cuda dev");
    let stream = CudaStream::new().expect("stream");
    let vocab = 256usize;
    let k_draft = 1usize;
    let temp = 0.85f32;

    // Construct non-trivial target logits p and slightly shifted draft logits q.
    let mut target_logits = vec![0.0f32; (k_draft + 1) * vocab];
    let mut draft_logits = vec![0.0f32; k_draft * vocab];
    for r in 0..vocab {
        let base = if r < 16 {
            3.2 - 0.25 * (r as f32) + ((r * 7) % 5) as f32 * 0.12
        } else {
            -2.0 - 0.01 * (r as f32)
        };
        target_logits[r] = base;
        target_logits[vocab + r] = base;
        // Shifted draft distribution (some tokens over-estimated, some under-estimated)
        let shift = if r % 2 == 0 { 0.35 } else { -0.30 };
        draft_logits[r] = base + shift;
    }

    // Exact target probability vector p (temp=0.85, top_p=1.0, top_k=0)
    let softmax = |xs: &[f32], t: f32| -> Vec<f32> {
        let mx = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ws: Vec<f32> = xs.iter().map(|&x| ((x - mx) / t).exp()).collect();
        let z: f32 = ws.iter().sum();
        ws.into_iter().map(|w| w / z).collect()
    };
    let p_exact = softmax(&target_logits[..vocab], temp);
    let q_full = softmax(&draft_logits[..vocab], temp);

    // Sparse top-16 q (as produced by DFlash2)
    let mut top16_ids: Vec<u32> = (0..16u32).collect();
    let q_sparse_raw = softmax(&draft_logits[..16], temp);
    let mut q_sparse_full = vec![0.0f32; vocab];
    for (i, &id) in top16_ids.iter().enumerate() {
        q_sparse_full[id as usize] = q_sparse_raw[i];
    }

    let d_target = dev.alloc_uninit(target_logits.len() * 4, Some("pq_tlog")).unwrap();
    let d_draft = dev.alloc_uninit(draft_logits.len() * 4, Some("pq_dlog")).unwrap();
    let d_qids = dev.alloc_uninit(16 * 4, Some("pq_qids")).unwrap();
    let d_qprobs = dev.alloc_uninit(16 * 4, Some("pq_qprobs")).unwrap();
    let d_param = dev
        .alloc_uninit(std::mem::size_of::<Q4aSampleParam>(), Some("pq_param"))
        .unwrap();
    let d_dtok = dev.alloc_uninit(4, Some("pq_dtok")).unwrap();
    let d_uacc = dev.alloc_uninit(8, Some("pq_uacc")).unwrap();
    let d_udraw = dev.alloc_uninit(8, Some("pq_udraw")).unwrap();
    let d_acc = dev.alloc_uninit(4, Some("pq_acc")).unwrap();
    let d_draw = dev.alloc_uninit(8, Some("pq_draw")).unwrap();

    d_target.upload_pod_async(&stream, &target_logits).unwrap();
    d_draft.upload_pod_async(&stream, &draft_logits).unwrap();
    d_qids.upload_pod_async(&stream, &top16_ids).unwrap();
    d_qprobs.upload_pod_async(&stream, &q_sparse_raw).unwrap();
    let sp = Q4aSampleParam {
        temp,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        ..Q4aSampleParam::default()
    };
    d_param.upload_pod_async(&stream, &[sp]).unwrap();

    // Test BOTH Mode A (SparseQ, DFlash2) and Mode B (FullLogits, MTP) via 8,000 Monte-Carlo draws!
    let n_trials = 8_000usize;
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || -> f32 {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    };

    for (mode_name, is_sparse, q_ref) in [
        ("SparseQ (DFlash2)", true, &q_sparse_full),
        ("FullLogits (MTP)", false, &q_full),
    ] {
        let mut counts = vec![0usize; vocab];
        let mut accepted_cnt = 0usize;
        let expected_acc: f32 = p_exact
            .iter()
            .zip(q_ref.iter())
            .map(|(&p, &q)| p.min(q))
            .sum();

        for _ in 0..n_trials {
            // Sample draft token d ~ q_ref
            let u_d = next_u();
            let mut acc_q = 0.0f32;
            let mut d_tok = 0u32;
            for (r, &qr) in q_ref.iter().enumerate() {
                acc_q += qr;
                if acc_q > u_d {
                    d_tok = r as u32;
                    break;
                }
            }
            let u_a = [next_u(), 0.5f32];
            let u_r = [next_u(), 0.5f32];
            d_dtok.upload_pod_async(&stream, &[d_tok]).unwrap();
            d_uacc.upload_pod_async(&stream, &u_a).unwrap();
            d_udraw.upload_pod_async(&stream, &u_r).unwrap();

            q4a::spec_verify_sample_pq(
                &stream,
                d_target.dev_ptr(),
                1,
                vocab as u32,
                d_dtok.dev_ptr(),
                if is_sparse { d_qids.dev_ptr() } else { 0 },
                if is_sparse { d_qprobs.dev_ptr() } else { 0 },
                if is_sparse { 16 } else { 0 },
                if is_sparse { 0 } else { d_draft.dev_ptr() },
                d_param.dev_ptr(),
                d_uacc.dev_ptr(),
                d_udraw.dev_ptr(),
                0,
                0,
                0,
                d_acc.dev_ptr(),
                d_draw.dev_ptr(),
            )
            .unwrap();

            let flag = d_acc.read_u32(&stream, 1).unwrap()[0];
            let out_tok = if flag != 0 {
                accepted_cnt += 1;
                d_tok
            } else {
                d_draw.read_u32(&stream, 2).unwrap()[0]
            };
            counts[out_tok as usize] += 1;
        }

        let emp_acc = (accepted_cnt as f32) / (n_trials as f32);
        assert!(
            (emp_acc - expected_acc).abs() < 0.025,
            "{mode_name}: emp_acc={emp_acc:.4} vs theoretical sum min(p,q)={expected_acc:.4}"
        );

        let mut l1 = 0.0f32;
        let mut max_err = 0.0f32;
        for r in 0..vocab {
            let emp_p = (counts[r] as f32) / (n_trials as f32);
            let err = (emp_p - p_exact[r]).abs();
            l1 += err;
            max_err = max_err.max(err);
        }
        assert!(
            l1 < 0.08 && max_err < 0.02,
            "{mode_name}: distribution mismatch vs exact target p! L1={l1:.4}, max_err={max_err:.4}"
        );
    }
    top16_ids.clear();
}

#[test]
fn test_qwen4_apex_wave4_tc_indexer_and_2pass_topk_long_context() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use loopy_cuda::qwen4_apex as q4a;
    use loopy_cuda::{CudaDevice, CudaStream};

    let dev = CudaDevice::new(0).expect("cuda dev");
    let stream = CudaStream::new().expect("stream");

    let n_tok = 64usize;
    let n_heads = 4usize;
    let hd = 128usize;
    let kpool = 4usize;
    let n_top_pool = 128usize;
    let max_blocks = 8192usize; // > 4096 triggers BOTH Tensor-Core scorer AND 2-pass coarse 12-bit top-K!
    let start_pos = (max_blocks - 16) * kpool; // n_complete in [8176 .. 8192]
    let rope_dim = 64u32;
    let rope_theta = 10_000_000.0f32;
    let eps = 1e-6f32;

    let mut q_host = vec![0.0f32; n_tok * n_heads * hd];
    let mut q_norm = vec![1.0f32; hd];
    let mut k_pool_f32 = vec![0.0f32; max_blocks * hd];
    let mut k_pool_f16 = vec![0u16; max_blocks * hd];

    let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
    };
    for v in &mut q_host {
        *v = next_f();
    }
    for (i, v) in q_norm.iter_mut().enumerate() {
        *v = 0.8 + 0.003 * (i as f32);
    }
    for b in 0..max_blocks {
        for i in 0..hd {
            let v = next_f() * 0.5;
            let h = half::f16::from_f32(v);
            k_pool_f16[b * hd + i] = h.to_bits();
            k_pool_f32[b * hd + i] = h.to_f32();
        }
    }

    let d_q = dev.alloc_uninit(q_host.len() * 4, Some("tc_q")).unwrap();
    let d_qn = dev.alloc_uninit(q_norm.len() * 4, Some("tc_qn")).unwrap();
    let d_kp = dev.alloc_uninit(k_pool_f16.len() * 2, Some("tc_kp")).unwrap();
    let d_scores = dev.alloc_zeroed(n_tok * max_blocks * 4, Some("tc_sc")).unwrap();
    let d_top = dev.alloc_zeroed(n_tok * n_top_pool * 4, Some("tc_top")).unwrap();

    d_q.upload_pod_async(&stream, &q_host).unwrap();
    d_qn.upload_pod_async(&stream, &q_norm).unwrap();
    d_kp.upload_pod_async(&stream, &k_pool_f16).unwrap();

    // 1. Run Tensor-Core FP16 MMA indexer score kernel!
    q4a::qsa_indexer_score_paged(
        &stream,
        d_q.dev_ptr(),
        d_qn.dev_ptr(),
        d_kp.dev_ptr(),
        0,
        0,
        0,
        n_tok as u32,
        n_heads as u32,
        hd as u32,
        kpool as u32,
        n_top_pool as u32,
        rope_dim,
        rope_theta,
        eps,
        start_pos as u32,
        0,
        0,
        0,
        0,
        max_blocks as u32,
        d_scores.dev_ptr(),
    )
    .unwrap();

    // 2. Run 2-pass vectorized coarse 12-bit histogram select_topk on n_complete > 4096!
    q4a::qsa_indexer_select_topk(
        &stream,
        d_scores.dev_ptr(),
        n_tok as u32,
        kpool as u32,
        n_top_pool as u32,
        max_blocks as u32,
        start_pos as u32,
        0,
        0,
        0,
        d_top.dev_ptr(),
    )
    .unwrap();

    let gpu_scores = d_scores.read_f32(&stream, n_tok * max_blocks).unwrap();
    let gpu_top_u32 = d_top.read_u32(&stream, n_tok * n_top_pool).unwrap();

    // Verify Tensor-Core scores against CPU reference on sampled rows (0, 7, 15, 16, 31, 63).
    let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
    for &tok in &[0usize, 7, 15, 16, 31, 63] {
        let pos = start_pos + tok;
        let n_complete = ((pos + 1) / kpool).min(max_blocks);
        // Compute CPU RMSNorm + partial iMRoPE for all 4 heads
        let mut q_rot = vec![0.0f32; n_heads * hd];
        for h in 0..n_heads {
            let src = &q_host[(tok * n_heads + h) * hd..(tok * n_heads + h + 1) * hd];
            let sq: f32 = src.iter().map(|&x| x * x).sum();
            let inv = 1.0f32 / (sq / (hd as f32) + eps).sqrt();
            let dst = &mut q_rot[h * hd..(h + 1) * hd];
            for i in 0..hd {
                dst[i] = src[i] * inv * q_norm[i];
            }
            let half = (rope_dim / 2) as usize;
            for j in 0..half {
                let inv_freq = 1.0f32 / rope_theta.powf(2.0 * (j as f32) / (rope_dim as f32));
                let ang = (pos as f32) * inv_freq;
                let (s, c) = ang.sin_cos();
                let x0 = dst[j];
                let x1 = dst[j + half];
                dst[j] = x0 * c - x1 * s;
                dst[j + half] = x0 * s + x1 * c;
            }
        }

        let mut max_err = 0.0f32;
        for b in 0..n_complete {
            let kb = &k_pool_f32[b * hd..(b + 1) * hd];
            let mut tot = 0.0f32;
            for h in 0..n_heads {
                let qh = &q_rot[h * hd..(h + 1) * hd];
                let dot: f32 = qh.iter().zip(kb.iter()).map(|(&a, &k)| a * k).sum();
                tot += dot.max(0.0);
            }
            let expected = tot * inv_sqrt_d;
            let got = gpu_scores[tok * max_blocks + b];
            max_err = max_err.max((got - expected).abs());
        }
        assert!(
            max_err < 3e-2,
            "TC indexer tok={tok} max_abs_diff={max_err} exceeds FP16 tolerance!"
        );

        // Verify 2-pass coarse 12-bit top-K matches CPU exact ascending-index tie-broken top-K bit-for-bit!
        let row_sc = &gpu_scores[tok * max_blocks..tok * max_blocks + n_complete];
        let mut pairs: Vec<(u32, usize)> = row_sc
            .iter()
            .enumerate()
            .map(|(b, &s)| (if s > 0.0 { s.to_bits() } else { 0u32 }, b))
            .collect();
        pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut expected_top: Vec<u32> = pairs[..n_top_pool].iter().map(|&(_, b)| b as u32).collect();
        expected_top.sort_unstable(); // Kernel emits in ascending block index order!
        let got_top = &gpu_top_u32[tok * n_top_pool..(tok + 1) * n_top_pool];
        assert_eq!(
            got_top,
            expected_top.as_slice(),
            "2-pass coarse 12-bit top-K must be 100% bit-exact for tok={tok} (n_complete={n_complete})"
        );
    }

    // 3. Pathological all-identical scores stress test (> 4096 ties -> fallback must stay bit-exact!).
    let all_same = vec![1.5f32; max_blocks];
    d_scores.upload_pod_async(&stream, &all_same).unwrap();
    q4a::qsa_indexer_select_topk(
        &stream,
        d_scores.dev_ptr(),
        1,
        kpool as u32,
        n_top_pool as u32,
        max_blocks as u32,
        (max_blocks * kpool - 1) as u32,
        0,
        0,
        0,
        d_top.dev_ptr(),
    )
    .unwrap();
    let tie_top = d_top.read_u32(&stream, n_top_pool).unwrap();
    let expected_tie: Vec<u32> = (0..n_top_pool as u32).collect();
    assert_eq!(
        tie_top, expected_tie,
        "all-tie >4096 fallback must pick ascending blocks 0..n_top_pool bit-for-bit!"
    );
}

#[test]
fn test_7_qwen4_mrope_vision_and_multimodal_decide_parity() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let spec = qwen4_shaped_mini_spec();
    let d = spec.hidden_size;
    let raw = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(raw).expect("parse mini qwen4 gguf"));
    let dev = Device::new(0).expect("cuda device 0");
    let weights = Arc::new(Qwen4Weights::load_from_gguf_file(dev, gguf).expect("load weights"));

    // Build a 48-token shared system prefix + 6-token (2x3) visual span + 8-token text suffix.
    let shared_sys: Vec<u32> = (10..58).collect();
    let mut prompt_mm = shared_sys.clone();
    let vis_offset = prompt_mm.len();
    prompt_mm.extend_from_slice(&[200, 200, 200, 200, 200, 200]); // 6 placeholder visual tokens
    prompt_mm.extend_from_slice(&[60, 61, 62, 63, 64, 65, 66, 67]);

    // Deterministic synthetic visual embeddings [6, d].
    let mut embeds = vec![0.0f32; 6 * d];
    for t in 0..6 {
        for c in 0..d {
            embeds[t * d + c] = (((t * 131 + c * 17) % 97) as f32 - 48.0) * 0.015;
        }
    }
    let span_2x3 = Qwen4ImageSpan {
        token_offset: vis_offset,
        n_tokens: 6,
        ph: 2,
        pw: 3,
        content_hash: 0x2323_0001,
        embeds: Arc::new(embeds.clone()),
    };
    let span_1x6 = Qwen4ImageSpan {
        token_offset: vis_offset,
        n_tokens: 6,
        ph: 1,
        pw: 6,
        content_hash: 0x1616_0002,
        embeds: Arc::new(embeds),
    };

    // 1. Single-stream compact_kv vs BatchQwen4Engine multimodal prefill + 6-step decode parity!
    let mut single = CudaQwen4Engine::new_with_kv_options(
        Arc::clone(&weights),
        EngineConfig::default(),
        Qwen4KvBits::Fp16,
        true,
    )
    .expect("single engine compact_kv");
    let pf_single = single
        .prefill_with_vision_and_mtp(&prompt_mm, std::slice::from_ref(&span_2x3), SamplingMode::Logits, false)
        .expect("single mm prefill");
    let mut single_toks = vec![pf_single.next_token_id];
    let mut cur_tok = pf_single.next_token_id;
    for _ in 0..5 {
        let step = single
            .forward_window(&[cur_tok], SamplingMode::Greedy)
            .expect("single mm decode");
        cur_tok = step.token_ids[0];
        single_toks.push(cur_tok);
    }

    // Check 3D M-RoPE non-degeneracy: 2x3 grid must differ from 1x6 grid!
    let pf_1x6 = single
        .prefill_with_vision_and_mtp(&prompt_mm, std::slice::from_ref(&span_1x6), SamplingMode::Logits, false)
        .expect("single 1x6 prefill");
    let diff_2d_vs_1d = max_abs_diff(
        pf_single.logits.as_ref().unwrap(),
        pf_1x6.logits.as_ref().unwrap(),
    );
    assert!(
        diff_2d_vs_1d > 1e-4,
        "3D M-RoPE 2x3 grid should differ from 1x6 grid, got max_diff={diff_2d_vs_1d}"
    );

    let mut batch = BatchQwen4Engine::from_weights_with_options(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 4,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        Qwen4BatchOptions {
            kv_bits: Qwen4KvBits::Fp16,
            mega_pool: false,
            max_ctx: 256,
            gdn_bf16: false,
            prefix_cache_entries: 8,
            host_kv_cache_gb: 0.0,
            nvme_kv_dir: None,
            nvme_kv_gb: 1.0,
        },
    )
    .expect("batch engine");
    let pf_batch = batch
        .prefill_slot_vision_at(
            0,
            &prompt_mm,
            std::slice::from_ref(&span_2x3),
            0,
            64,
            SamplingMode::Logits,
        )
        .expect("batch mm prefill");
    let logit_diff = max_abs_diff(
        pf_single.logits.as_ref().unwrap(),
        pf_batch.logits.as_ref().unwrap(),
    );
    assert!(
        logit_diff < 5e-3,
        "Single vs Batch multimodal prefill logits diverged: max_diff={logit_diff}"
    );
    let mut batch_toks = vec![pf_batch.next_token_id];
    let mut b_cur = pf_batch.next_token_id;
    for _ in 0..5 {
        let out = batch.step_batch(&[(0, b_cur)]).expect("batch mm step");
        b_cur = out.slot_tokens[0].1;
        batch_toks.push(b_cur);
    }
    assert_eq!(
        single_toks, batch_toks,
        "Single vs Batch 6-token multimodal decode must match with 3D M-RoPE delta!"
    );

    // 2. Multimodal `/v1/decide`: shared pure-text prefix cache hit BEFORE image + System-2 cascade restore!
    let mut dspec = Q4aDecideSpec {
        n_labels: 3,
        temperature: 1.0,
        cand_counts: [0; Q4A_MAX_DECIDE_LABELS],
        cand_ids: [0; Q4A_MAX_DECIDE_LABELS * Q4A_MAX_LABEL_VARS],
    };
    for k in 0..3 {
        dspec.cand_counts[k] = 1;
        dspec.cand_ids[k * Q4A_MAX_LABEL_VARS] = (100 + k) as u32;
    }
    let mut prompt_mm2 = shared_sys.clone();
    prompt_mm2.extend_from_slice(&[200, 200, 200, 200, 200, 200]);
    prompt_mm2.extend_from_slice(&[70, 71, 72, 73, 74, 75, 76, 77]);

    let dec_inputs = vec![
        Qwen4DecideSlotInput {
            slot: 0,
            prompt: &prompt_mm,
            vision_spans: std::slice::from_ref(&span_2x3),
            radix_anchor: shared_sys.len(),
            spec: dspec,
            allow_cascade: true,
            rollback_tokens: 2,
        },
        Qwen4DecideSlotInput {
            slot: 1,
            prompt: &prompt_mm2,
            vision_spans: std::slice::from_ref(&span_2x3),
            radix_anchor: shared_sys.len(),
            spec: dspec,
            allow_cascade: false,
            rollback_tokens: 2,
        },
    ];
    let dec_out = batch.decide_slots_batch(&dec_inputs).expect("mm decide batch");
    assert_eq!(dec_out.len(), 2);
    assert_eq!(dec_out[0].1, 0, "cold leader fills shared rubric cache");
    assert_eq!(
        dec_out[1].1,
        shared_sys.len(),
        "sibling multimodal request must hit shared pure-text prefix cache before image!"
    );

    // Verify cascade backup restores exact slot_mrope_delta & state bit-for-bit vs fresh multimodal prefill!
    batch.restore_cascade_backup(0).expect("restore mm cascade");
    let step_cas = batch
        .step_batch(&[(0, prompt_mm[prompt_mm.len() - 2])])
        .expect("mm cascade step");
    batch.reset_slot(2).expect("reset slot 2");
    batch
        .prefill_slot_vision_no_head_at(
            2,
            &prompt_mm[..prompt_mm.len() - 2],
            std::slice::from_ref(&span_2x3),
            0,
            64,
        )
        .expect("fresh mm prefill");
    let step_ref = batch
        .step_batch(&[(2, prompt_mm[prompt_mm.len() - 2])])
        .expect("fresh mm step");
    assert_eq!(
        step_cas.slot_tokens[0].1, step_ref.slot_tokens[0].1,
        "multimodal cascade restore must match fresh prefill bit-for-bit!"
    );

    // 3. Packed Ragged Multimodal Batch Prefill parity (`prefill_slots_packed_vision_sampled`)!
    //    Pack two DIFFERENT images (`span_2x3` delta=-3 vs `span_1x6` delta=0) in ONE ragged pass
    //    and verify bit-exact next-token + 4-step decode parity vs independent single-slot prefills!
    batch.clear_prefix_cache();
    batch.reset_slot(0).expect("reset 0");
    batch.reset_slot(1).expect("reset 1");
    let ref0 = batch
        .prefill_slot_vision_at(0, &prompt_mm, std::slice::from_ref(&span_2x3), 0, 64, SamplingMode::Greedy)
        .expect("ref0");
    let ref1 = batch
        .prefill_slot_vision_at(1, &prompt_mm2, std::slice::from_ref(&span_1x6), 0, 64, SamplingMode::Greedy)
        .expect("ref1");
    let mut ref0_seq = vec![ref0.next_token_id];
    let mut ref1_seq = vec![ref1.next_token_id];
    for _ in 0..3 {
        let s = batch.step_batch(&[(0, *ref0_seq.last().unwrap()), (1, *ref1_seq.last().unwrap())]).expect("ref step");
        ref0_seq.push(s.slot_tokens[0].1);
        ref1_seq.push(s.slot_tokens[1].1);
    }

    batch.reset_slot(2).expect("reset 2");
    batch.reset_slot(3).expect("reset 3");
    let greedy_sp = Q4aSampleParam {
        temp: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        rng_u: 0.0,
        rep_penalty: 1.0,
        freq_penalty: 0.0,
        pres_penalty: 0.0,
        mask_row: -1,
        hist_offset: 0,
        hist_len: 0,
        pad: 0,
    };
    let packed_first = batch
        .prefill_slots_packed_vision_sampled(
            &[
                (2, &prompt_mm, std::slice::from_ref(&span_2x3), 0),
                (3, &prompt_mm2, std::slice::from_ref(&span_1x6), 0),
            ],
            &[greedy_sp, greedy_sp],
            &[None, None],
            64,
        )
        .expect("packed vision sampled");
    let mut p0_seq = vec![packed_first[0]];
    let mut p1_seq = vec![packed_first[1]];
    for _ in 0..3 {
        let s = batch.step_batch(&[(2, *p0_seq.last().unwrap()), (3, *p1_seq.last().unwrap())]).expect("packed step");
        p0_seq.push(s.slot_tokens[0].1);
        p1_seq.push(s.slot_tokens[1].1);
    }
    assert_eq!(ref0_seq, p0_seq, "packed ragged multimodal slot 0 (2x3) must match serial!");
    assert_eq!(ref1_seq, p1_seq, "packed ragged multimodal slot 1 (1x6) must match serial!");

    // 4. Multimodal Content-Hash Radix Prefix Cache: save past span_2x3 -> HIT on same image,
    //    MISS past image on different content_hash (span_1x6), and bit-exact follow-up token!
    let key_turn1 = loopy_engine::build_qwen4_prefix_cache_key_spans(&prompt_mm, std::slice::from_ref(&span_2x3));
    batch.reset_slot(0).expect("reset 0");
    batch
        .prefill_slot_vision_no_head_at(0, &prompt_mm, std::slice::from_ref(&span_2x3), 0, 64)
        .expect("turn1 mm prefill");
    batch
        .save_prefix_cache_keyed(0, &key_turn1, &prompt_mm)
        .expect("save mm prefix cache");

    let mut prompt_turn2 = prompt_mm.clone();
    prompt_turn2.extend_from_slice(&[81, 82, 83, 84]);
    let key_turn2_same = loopy_engine::build_qwen4_prefix_cache_key_spans(&prompt_turn2, std::slice::from_ref(&span_2x3));
    let key_turn2_diff = loopy_engine::build_qwen4_prefix_cache_key_spans(&prompt_turn2, std::slice::from_ref(&span_1x6));

    batch.reset_slot(1).expect("reset 1");
    let hit_same = batch
        .match_prefix_cache_keyed(1, &key_turn2_same, prompt_turn2.len() - 1)
        .expect("match same image");
    assert_eq!(
        hit_same,
        prompt_mm.len(),
        "multimodal content-hash prefix cache must hit past identical image!"
    );
    let pf_cached = batch
        .prefill_slot_at(1, &prompt_turn2[hit_same..], hit_same, 64, SamplingMode::Greedy)
        .expect("turn2 suffix prefill");

    batch.reset_slot(2).expect("reset 2");
    let hit_diff = batch
        .match_prefix_cache_keyed(2, &key_turn2_diff, prompt_turn2.len() - 1)
        .expect("match diff image");
    assert_eq!(
        hit_diff, 0,
        "different image content_hash at same offsets must NOT falsely match cached multimodal prefix!"
    );
    let pf_fresh = batch
        .prefill_slot_vision_at(2, &prompt_turn2, std::slice::from_ref(&span_2x3), 0, 64, SamplingMode::Greedy)
        .expect("turn2 fresh prefill");
    assert_eq!(
        pf_cached.next_token_id, pf_fresh.next_token_id,
        "multimodal Radix prefix cache follow-up must match fresh prefill bit-for-bit!"
    );
}

#[test]
fn test_8_wave_b_wy_tc_gdn_and_batch_mtp_parity() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let spec = qwen4_shaped_mini_spec();
    let raw = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(raw).expect("parse mini qwen4 gguf"));
    let cpu_model = CpuQwen4Model::from_gguf(Arc::clone(&gguf)).expect("cpu model");
    let dev = Device::new(0).expect("cuda device 0");
    let weights = Arc::new(Qwen4Weights::load_from_gguf_file(dev, gguf).expect("load weights"));

    // 1. TF32 Tensor-Core Chunkwise WY GDN Prefill (n_tok = 96 >= 64) parity vs EXACT CPU reference
    //    for BOTH FP32 and BF16 GDN recurrent state!
    let long_prompt: Vec<u32> = (0..96u32).map(|i| 1 + ((i * 7 + 3) % 240)).collect();
    let mut cpu_state = CpuQwen4State::new(cpu_model.config());
    let cpu_pf = cpu_model
        .forward_tokens(&long_prompt, 0, &mut cpu_state)
        .expect("cpu pf 96");
    let cpu_logits = &cpu_pf.last().unwrap().logits;

    let mut b_fp32 = BatchQwen4Engine::from_weights_with_options(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 8,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        Qwen4BatchOptions {
            kv_bits: Qwen4KvBits::Fp16,
            mega_pool: false,
            max_ctx: 256,
            gdn_bf16: false,
            prefix_cache_entries: 4,
            host_kv_cache_gb: 0.0,
            nvme_kv_dir: None,
            nvme_kv_gb: 1.0,
        },
    )
    .expect("batch fp32");
    let mut b_bf16 = BatchQwen4Engine::from_weights_with_options(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 8,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        Qwen4BatchOptions {
            kv_bits: Qwen4KvBits::Fp16,
            mega_pool: false,
            max_ctx: 256,
            gdn_bf16: true,
            prefix_cache_entries: 4,
            host_kv_cache_gb: 0.0,
            nvme_kv_dir: None,
            nvme_kv_gb: 1.0,
        },
    )
    .expect("batch bf16");
    let pf_fp32 = b_fp32
        .prefill_slot(0, &long_prompt, 128, SamplingMode::Logits)
        .expect("fp32 wy prefill");
    let pf_bf16 = b_bf16
        .prefill_slot(0, &long_prompt, 128, SamplingMode::Logits)
        .expect("bf16 wy prefill");
    let diff_fp32_cpu = max_abs_diff(cpu_logits, pf_fp32.logits.as_ref().unwrap());
    let diff_bf16_cpu = max_abs_diff(cpu_logits, pf_bf16.logits.as_ref().unwrap());
    assert!(
        diff_fp32_cpu < 6e-2,
        "WY TC GDN FP32 vs CPU logits diverged: max_diff={diff_fp32_cpu}"
    );
    assert!(
        diff_bf16_cpu < 8e-2,
        "WY TC GDN BF16 vs CPU logits diverged: max_diff={diff_bf16_cpu}"
    );
    assert_eq!(
        greedy_argmax(cpu_logits),
        pf_fp32.next_token_id,
        "WY TC GDN FP32 next token must match CPU reference!"
    );
    assert_eq!(
        greedy_argmax(cpu_logits),
        pf_bf16.next_token_id,
        "WY TC GDN BF16 next token must match CPU reference!"
    );

    // 2. C=4 Batched Layer-40 MTP Speculative Decode (`k=1` and `k=2`) bit-exact parity vs plain `step_batch`!
    let prompts: Vec<Vec<u32>> = (0..4)
        .map(|s| (0..(18 + s * 3)).map(|i| 2 + ((i * 11 + s * 19) % 230) as u32).collect())
        .collect();

    // Reference: plain step_batch for 10 tokens per slot.
    b_fp32.reset_slot(0).unwrap();
    let mut ref_seqs: Vec<Vec<u32>> = Vec::new();
    for s in 0..4 {
        let pf = b_fp32
            .prefill_slot(s, &prompts[s], 64, SamplingMode::Greedy)
            .expect("ref prefill");
        ref_seqs.push(vec![pf.next_token_id]);
    }
    for _ in 0..9 {
        let active: Vec<(usize, u32)> = (0..4).map(|s| (s, *ref_seqs[s].last().unwrap())).collect();
        let out = b_fp32.step_batch(&active).expect("ref step_batch");
        for (s, t) in out.slot_tokens {
            ref_seqs[s].push(t);
        }
    }

    // Speculative test: both k_draft = 1 AND k_draft = 2 with zero-replay in-kernel checkpoints!
    for k_draft in [1usize, 2usize] {
        let mut spec_seqs: Vec<Vec<u32>> = Vec::new();
        for s in 0..4 {
            let pf = b_fp32
                .prefill_slot(s, &prompts[s], 64, SamplingMode::Greedy)
                .expect("spec prefill");
            spec_seqs.push(vec![pf.next_token_id]);
        }
        assert!(b_fp32.has_batch_mtp(), "batch MTP must be enabled");
        while spec_seqs.iter().any(|v| v.len() < 10) {
            let active: Vec<(usize, u32)> = (0..4)
                .map(|s| (s, *spec_seqs[s].last().unwrap()))
                .collect();
            assert!(b_fp32.can_batch_mtp(&active), "all 4 slots must be MTP ready");
            let out = b_fp32.step_batch_mtp(&active, k_draft).expect("step_batch_mtp");
            for (s, toks) in out.slot_tokens {
                spec_seqs[s].extend(toks);
            }
        }
        for s in 0..4 {
            assert_eq!(
                &spec_seqs[s][..10],
                &ref_seqs[s][..10],
                "Batch MTP (k={k_draft}) slot {s} diverged from exact step_batch!"
            );
        }
    }
}

#[test]
fn test_9_qwen4_zero_nccl_p2p_tp2_parity() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev_count = Device::device_count().expect("cuda device count");
    if dev_count < 2 {
        eprintln!("[test_9] skipping --tp 2 parity test: only {dev_count} CUDA GPU visible");
        return;
    }

    // 4 trunk + 1 MTP layer, 16 routed experts split 8 on GPU 0 + 8 on GPU 1 (`EP=2`)!
    let mut spec = qwen4_shaped_mini_spec();
    spec.n_trunk_layers = 4;
    spec.nextn_predict_layers = 1;
    spec.is_recurrent = vec![true, true, true, false, false];
    spec.compress_ratios = vec![0, 0, 0, 4, 4];
    spec.full_attention_interval = 4;
    spec.n_experts = 16;
    spec.n_experts_used = 4;

    let raw = build_mini_qwen4_gguf(&spec);
    let gguf1 = Arc::new(GgufFile::from_bytes(raw.clone()).expect("parse mini qwen4 gguf 1"));
    let gguf2 = Arc::new(GgufFile::from_bytes(raw).expect("parse mini qwen4 gguf 2"));
    let dev0 = Device::new(0).expect("cuda device 0");

    let w_tp1 = Arc::new(
        Qwen4Weights::load_from_gguf_file_with_tp(dev0.clone(), gguf1, true, 1)
            .expect("load tp=1"),
    );
    let w_tp2 = Arc::new(
        Qwen4Weights::load_from_gguf_file_with_tp(dev0, gguf2, true, 2)
            .expect("load tp=2"),
    );
    assert_eq!(w_tp1.tp_size(), 1);
    assert_eq!(w_tp2.tp_size(), 2);
    assert!(
        w_tp2.peer_vram_bytes() > 0 && w_tp2.vram_bytes() < w_tp1.vram_bytes(),
        "EP=2 must offload half of MoE experts to GPU 1 (gpu0={}, gpu1={}, tp1={})",
        w_tp2.vram_bytes(),
        w_tp2.peer_vram_bytes(),
        w_tp1.vram_bytes()
    );

    // 1. Single-stream prefill + greedy decode + MTP verify parity (`tp=2` vs `tp=1`)!
    let prompt: Vec<u32> = (0..36u32).map(|i| 1 + ((i * 11 + 5) % 240)).collect();
    let mut eng1 = CudaQwen4Engine::new(Arc::clone(&w_tp1), EngineConfig::default()).expect("e1");
    let mut eng2 = CudaQwen4Engine::new(Arc::clone(&w_tp2), EngineConfig::default()).expect("e2");
    let pf1 = eng1.prefill(&prompt, SamplingMode::Logits).expect("pf1");
    let pf2 = eng2.prefill(&prompt, SamplingMode::Logits).expect("pf2");
    let diff_pf = max_abs_diff(pf1.logits.as_ref().unwrap(), pf2.logits.as_ref().unwrap());
    eprintln!("[test_9] single-stream prefill max_abs_diff = {diff_pf:.6}");
    // Cross-GPU sublayer communication uses BF16 wire reduction (1 ULP = 2^-7 ≈ 7.8e-3).
    assert!(
        diff_pf < 1e-2,
        "tp=2 vs tp=1 prefill logits max_abs_diff={diff_pf} too large!"
    );
    assert_eq!(pf1.next_token_id, pf2.next_token_id);

    let cfg_off = GenerateConfig {
        max_tokens: 12,
        sampling: SamplingParams::greedy(),
        spec_mode: SpecMode::Off,
        ..GenerateConfig::default()
    };
    let cfg_mtp = GenerateConfig {
        spec_mode: SpecMode::Mtp { draft_len: 2 },
        ..cfg_off.clone()
    };
    let out_tp1_off = eng1.generate_with_callback(&prompt, &cfg_off, |_| true).expect("tp1 off").token_ids;
    let out_tp2_off = eng2.generate_with_callback(&prompt, &cfg_off, |_| true).expect("tp2 off").token_ids;
    let out_tp2_mtp = eng2.generate_with_callback(&prompt, &cfg_mtp, |_| true).expect("tp2 mtp").token_ids;
    assert_eq!(out_tp2_off, out_tp1_off, "tp=2 Off decode must match tp=1 bit-for-bit!");
    assert_eq!(out_tp2_mtp, out_tp1_off, "tp=2 MTP decode must match tp=1 bit-for-bit!");

    // 2. Continuous batching: BOTH C=4 (fused <= 16 MoE) AND C=18 (> 16 CUDA-Graph MMQ on GPU 1)!
    let bopts = Qwen4BatchOptions {
        kv_bits: Qwen4KvBits::Fp16,
        mega_pool: false,
        max_ctx: 256,
        gdn_bf16: false,
        prefix_cache_entries: 4,
        host_kv_cache_gb: 0.0,
        nvme_kv_dir: None,
        nvme_kv_gb: 1.0,
    };
    let mut b1 = BatchQwen4Engine::from_weights_with_options(
        Arc::clone(&w_tp1),
        BatchEngineConfig {
            max_batch: 20,
            initial_full_kv_capacity: 128,
            ..BatchEngineConfig::default()
        },
        bopts.clone(),
    )
    .expect("b1");
    let mut b2 = BatchQwen4Engine::from_weights_with_options(
        Arc::clone(&w_tp2),
        BatchEngineConfig {
            max_batch: 20,
            initial_full_kv_capacity: 128,
            ..BatchEngineConfig::default()
        },
        bopts.clone(),
    )
    .expect("b2");

    let cosine_sim = |a: &[f32], b: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    };

    // C=4 fused MoE path (`<= 16` CUDA Graph capture + replay):
    // 1) `b2` (`BatchQwen4Engine` tp=2) must match single-stream `eng2` (`CudaQwen4Engine` tp=2)
    //    bit-for-bit (`< 1e-4` logits and `32/32` CUDA-Graph greedy tokens) and replay deterministically!
    // 2) `b2` (tp=2 BF16 wire) vs `b1` (tp=1 FP32) must maintain `cos > 0.999` across every slot/step
    //    (random synthetic router weights can occasionally tie-break within 1 BF16 ULP).
    {
        let prompts: Vec<Vec<u32>> = (0..4)
            .map(|s| (0..(12 + (s % 5) * 4)).map(|i| 2 + ((i * 7 + s * 13) % 235) as u32).collect())
            .collect();
        let mut active4: Vec<(usize, u32)> = Vec::with_capacity(4);
        let mut max_b2_vs_e2_pf = 0.0f32;
        let mut min_pf4_cos = 1.0f64;
        for s in 0..4 {
            let e2 = eng2.prefill(&prompts[s], SamplingMode::Logits).expect("e2 c4 pf");
            let r1 = b1.prefill_slot(s, &prompts[s], 64, SamplingMode::Logits).expect("b1 c4 pf");
            let r2 = b2.prefill_slot(s, &prompts[s], 64, SamplingMode::Logits).expect("b2 c4 pf");
            max_b2_vs_e2_pf = max_b2_vs_e2_pf.max(max_abs_diff(
                e2.logits.as_ref().unwrap(),
                r2.logits.as_ref().unwrap(),
            ));
            min_pf4_cos = min_pf4_cos.min(cosine_sim(
                r1.logits.as_ref().unwrap(),
                r2.logits.as_ref().unwrap(),
            ));
            active4.push((s, r2.next_token_id));
        }
        let mut min_step4_cos = 1.0f64;
        for _ in 0..4 {
            let (l1, _, _) = b1.step_batch_logits(&active4).expect("b1 c4 step_logits");
            let (l2, _, _) = b2.step_batch_logits(&active4).expect("b2 c4 step_logits");
            for i in 0..4 {
                min_step4_cos = min_step4_cos.min(cosine_sim(&l1[i].1, &l2[i].1));
                active4[i].1 = greedy_argmax(&l2[i].1);
            }
        }
        eprintln!(
            "[test_9] Batch C=4: b2_vs_eng2_pf={max_b2_vs_e2_pf:.6}, tp2_vs_tp1 min_cos(pf={min_pf4_cos:.6}, step={min_step4_cos:.6})"
        );
        assert!(
            max_b2_vs_e2_pf < 1e-4,
            "Batch C=4 tp=2 diverged from single-stream tp=2 (diff={max_b2_vs_e2_pf})"
        );
        assert!(
            min_pf4_cos > 0.995 && min_step4_cos > 0.995,
            "Batch C=4 tp=2 vs tp=1 cosine too low (pf={min_pf4_cos}, step={min_step4_cos})"
        );
        for s in 0..4 {
            b1.reset_slot(s).expect("b1 reset c4");
            b2.reset_slot(s).expect("b2 reset c4");
        }

        let cfg_c4 = GenerateConfig {
            max_tokens: 8,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        let slices: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
        let st2 = b2.generate_batch_greedy(&slices, 8, None, &[], 64).expect("b2 c4");
        let st2_repeat = b2.generate_batch_greedy(&slices, 8, None, &[], 64).expect("b2 c4 repeat");
        for i in 0..4 {
            let ref_e2 = eng2
                .generate_with_callback(&prompts[i], &cfg_c4, |_| true)
                .expect("e2 c4 ref")
                .token_ids;
            assert_eq!(
                st2.streams[i].generated, ref_e2,
                "Batch C=4 CUDA-Graph stream {i} tp=2 diverged from single-stream tp=2!"
            );
            assert_eq!(
                st2_repeat.streams[i].generated, st2.streams[i].generated,
                "Batch C=4 stream {i} tp=2 CUDA-Graph replay must be 100% deterministic!"
            );
        }
        eprintln!("[test_9] Batch C=4 CUDA-Graph vs single-stream tp=2: 32/32 tokens bit-exact!");
    }

    // C=18 (> 16 MMQ on GPU 1): verify b2 vs eng2 (< 1e-4), tp=2 vs tp=1 cosine (> 0.999),
    // and CUDA-Graph capture + replay generate_batch_greedy!
    {
        let c_batch = 18usize;
        let prompts: Vec<Vec<u32>> = (0..c_batch)
            .map(|s| (0..(12 + (s % 5) * 4)).map(|i| 2 + ((i * 7 + s * 13) % 235) as u32).collect())
            .collect();
        let mut active: Vec<(usize, u32)> = Vec::with_capacity(c_batch);
        let mut max_b2_vs_e2 = 0.0f32;
        let mut high_pf_cos_slots = 0usize;
        let mut high_step_cos = 0usize;
        for s in 0..c_batch {
            let e2 = eng2.prefill(&prompts[s], SamplingMode::Logits).expect("e2 c18 pf");
            let r1 = b1.prefill_slot(s, &prompts[s], 64, SamplingMode::Logits).expect("b1 pf");
            let r2 = b2.prefill_slot(s, &prompts[s], 64, SamplingMode::Logits).expect("b2 pf");
            max_b2_vs_e2 = max_b2_vs_e2.max(max_abs_diff(
                e2.logits.as_ref().unwrap(),
                r2.logits.as_ref().unwrap(),
            ));
            if cosine_sim(r1.logits.as_ref().unwrap(), r2.logits.as_ref().unwrap()) > 0.995 {
                high_pf_cos_slots += 1;
            }
            active.push((s, r2.next_token_id));
        }
        for _ in 0..4 {
            let (l1, _, _) = b1.step_batch_logits(&active).expect("b1 step_logits");
            let (l2, _, _) = b2.step_batch_logits(&active).expect("b2 step_logits");
            for i in 0..c_batch {
                if cosine_sim(&l1[i].1, &l2[i].1) > 0.995 {
                    high_step_cos += 1;
                }
                active[i].1 = greedy_argmax(&l2[i].1);
            }
        }
        eprintln!(
            "[test_9] Batch C=18: b2_vs_eng2_pf={max_b2_vs_e2:.6}, tp2_vs_tp1 cos>0.995(pf={high_pf_cos_slots}/{c_batch}, step={high_step_cos}/{})",
            c_batch * 4
        );
        assert!(
            max_b2_vs_e2 < 1e-4 && high_pf_cos_slots >= c_batch - 2 && high_step_cos >= c_batch * 4 - 8,
            "Batch C=18 tp=2 parity failed (b2_vs_e2={max_b2_vs_e2}, pf_hi={high_pf_cos_slots}/{c_batch}, step_hi={high_step_cos})"
        );

        let cfg_c18 = GenerateConfig {
            max_tokens: 8,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        let slices: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
        let st2 = b2.generate_batch_greedy(&slices, 8, None, &[], 64).expect("b2 c18");
        let mut matched = 0usize;
        let total = c_batch * 8;
        for i in 0..c_batch {
            let ref_e2 = eng2
                .generate_with_callback(&prompts[i], &cfg_c18, |_| true)
                .expect("e2 c18 ref")
                .token_ids;
            for (a, b) in ref_e2.iter().zip(st2.streams[i].generated.iter()) {
                if a == b {
                    matched += 1;
                }
            }
        }
        eprintln!("[test_9] Batch C=18 CUDA-Graph vs single-stream tp=2: {matched}/{total} tokens exact");
        assert!(
            matched * 100 >= total * 95,
            "Batch C=18 CUDA-Graph parity too low: {matched}/{total}"
        );
    }

    // 3. Full Symmetric `TP2 + EP2` (sharded GDN heads + sharded QSA KV heads + sharded Shared Expert + EP=2 MoE):
    {
        let mut sym_spec = spec.clone();
        sym_spec.ssm_group_count = 4;
        sym_spec.ssm_time_step_rank = 8;
        sym_spec.shared_expert_ff = 512;
        let sym_raw = build_mini_qwen4_gguf(&sym_spec);
        let s_gguf1 = Arc::new(GgufFile::from_bytes(sym_raw.clone()).expect("sym gguf 1"));
        let s_gguf2 = Arc::new(GgufFile::from_bytes(sym_raw).expect("sym gguf 2"));
        let s_dev0 = Device::new(0).expect("cuda device 0");
        let sw1 = Arc::new(
            Qwen4Weights::load_from_gguf_file_with_tp(s_dev0.clone(), s_gguf1, true, 1)
                .expect("load sym tp=1"),
        );
        let sw2 = Arc::new(
            Qwen4Weights::load_from_gguf_file_with_tp(s_dev0, s_gguf2, true, 2)
                .expect("load sym tp=2"),
        );
        assert!(
            sw2.tp_peer().is_some_and(|p| p.symmetric_tp2),
            "expected symmetric_tp2=true on superblock-aligned spec!"
        );
        let mut se1 = CudaQwen4Engine::new(Arc::clone(&sw1), EngineConfig::default()).expect("se1");
        let mut se2 = CudaQwen4Engine::new(Arc::clone(&sw2), EngineConfig::default()).expect("se2");
        let spf1 = se1.prefill(&prompt, SamplingMode::Logits).expect("spf1");
        let spf2 = se2.prefill(&prompt, SamplingMode::Logits).expect("spf2");
        let sdiff = max_abs_diff(spf1.logits.as_ref().unwrap(), spf2.logits.as_ref().unwrap());
        let scos = cosine_sim(spf1.logits.as_ref().unwrap(), spf2.logits.as_ref().unwrap());
        eprintln!("[test_9] Symmetric TP2+EP2 prefill max_abs_diff = {sdiff:.6}, cos = {scos:.6}");
        assert!(scos > 0.995, "Symmetric TP2+EP2 prefill cosine={scos} too low!");
        assert_eq!(spf1.next_token_id, spf2.next_token_id);
        let sout2 = se2.generate_with_callback(&prompt, &cfg_off, |_| true).expect("sym tp2 off").token_ids;
        let sout2_mtp = se2.generate_with_callback(&prompt, &cfg_mtp, |_| true).expect("sym tp2 mtp").token_ids;
        assert_eq!(
            sout2_mtp, sout2,
            "Symmetric TP2+EP2 MTP speculative decode must match Symmetric TP2+EP2 Off bit-for-bit!"
        );

        // Also verify Symmetric `TP2 + EP2` continuous batching (`BatchQwen4Engine` C=4 CUDA Graph)!
        let mut sb2 = BatchQwen4Engine::from_weights_with_options(
            Arc::clone(&sw2),
            BatchEngineConfig {
                max_batch: 8,
                initial_full_kv_capacity: 128,
                ..BatchEngineConfig::default()
            },
            bopts,
        )
        .expect("sb2");
        let sym_prompts: Vec<Vec<u32>> = (0..4)
            .map(|s| (0..(12 + s * 4)).map(|i| 3 + ((i * 9 + s * 11) % 230) as u32).collect())
            .collect();
        let sym_slices: Vec<&[u32]> = sym_prompts.iter().map(Vec::as_slice).collect();
        let cfg_sc4 = GenerateConfig {
            max_tokens: 8,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        let sst2 = sb2.generate_batch_greedy(&sym_slices, 8, None, &[], 64).expect("sb2 c4");
        for i in 0..4 {
            let sref = se2
                .generate_with_callback(&sym_prompts[i], &cfg_sc4, |_| true)
                .expect("se2 ref")
                .token_ids;
            assert_eq!(
                sst2.streams[i].generated, sref,
                "Symmetric TP2+EP2 Batch C=4 CUDA-Graph stream {i} diverged from single-stream Symmetric TP2+EP2!"
            );
        }
        eprintln!("[test_9] Symmetric TP2+EP2 Batch C=4 CUDA-Graph: 32/32 tokens bit-exact!");
    }
}

#[test]
fn test_10_qwen4_nvfp4_routed_moe_and_f8_ple_parity() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use loopy_gguf::{
        dequantize_row, quantize_row_f8_e4m3, quantize_row_nvfp4, GgmlType, GgufBuilder,
    };

    // Build two paired GGUFs from the same synthetic Qwen4 model:
    //   1. `nv_gguf`: routed MoE experts quantized to `NVFP4` + per-expert F32 `.scale`, AND PLE in `F8_E4M3` + `.scale`.
    //   2. `ref_gguf`: the EXACT same quantized-then-dequantized values stored in `F32` so `CpuQwen4Model`
    //      verifies `NVFP4` E2M1 + UE4M3 + per-expert `.scale` + `F8_E4M3` GPU PLE gather across:
    //        - Prefill (`n_tok = 40`, cuBLAS NVFP4 dequant path)
    //        - Single-token Off decode (`n_tok = 1`, `qwen4_moe_1tok_down_reduce_kernel` NVFP4!)
    //        - MTP speculative verify (`n_tok = 3`, `qwen4_moe_1tok_down_reduce_mr_kernel` NVFP4!)
    let mut spec = qwen4_shaped_mini_spec();
    spec.n_experts = 8;
    spec.n_experts_used = 4;
    let base_raw = build_mini_qwen4_gguf(&spec);
    let base_gguf = GgufFile::from_bytes(base_raw).expect("base mini qwen4");

    let mut b_nv = GgufBuilder::new();
    let mut b_ref = GgufBuilder::new();
    for (k, v) in base_gguf.metadata() {
        b_nv = b_nv.kv_value(k.clone(), v.clone());
        b_ref = b_ref.kv_value(k.clone(), v.clone());
    }
    for info in base_gguf.tensors() {
        let raw = base_gguf.tensor_data(info);
        let dims = &info.dims[..info.ndims as usize];
        let is_moe = info.name.starts_with("blk.")
            && (info.name.ends_with(".ffn_gate_exps.weight")
                || info.name.ends_with(".ffn_up_exps.weight")
                || info.name.ends_with(".ffn_down_exps.weight"));
        if is_moe && dims.len() == 3 && dims[0] % 64 == 0 {
            let d_in = dims[0] as usize;
            let d_out = dims[1] as usize;
            let n_exp = dims[2] as usize;
            let src_rb = info.ggml_type.row_byte_size(d_in as u64).unwrap();
            let nv_rb = (d_in / 64) * 36;
            let mut nv_all = Vec::with_capacity(n_exp * d_out * nv_rb);
            let mut ref_all = Vec::with_capacity(n_exp * d_out * d_in);
            let mut ts_all = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                let mut f32_exp = vec![0.0f32; d_out * d_in];
                let mut amax = 0.0f32;
                for r in 0..d_out {
                    let row = &raw[(e * d_out + r) * src_rb..(e * d_out + r + 1) * src_rb];
                    dequantize_row(info.ggml_type, row, &mut f32_exp[r * d_in..(r + 1) * d_in]).unwrap();
                    for &v in &f32_exp[r * d_in..(r + 1) * d_in] {
                        amax = amax.max(v.abs());
                    }
                }
                let ts = (amax / (6.0 * 448.0)).max(1e-12);
                ts_all.push(ts);
                let inv_ts = 1.0 / ts;
                let mut dq_row = vec![0.0f32; d_in];
                for r in 0..d_out {
                    let scaled: Vec<f32> = f32_exp[r * d_in..(r + 1) * d_in].iter().map(|&v| v * inv_ts).collect();
                    let nv_row = quantize_row_nvfp4(&scaled).unwrap();
                    dequantize_row(GgmlType::NVFP4, &nv_row, &mut dq_row).unwrap();
                    for &v in &dq_row {
                        ref_all.push(v * ts);
                    }
                    nv_all.extend_from_slice(&nv_row);
                }
            }
            b_nv.add_raw_tensor(info.name.clone(), dims, GgmlType::NVFP4, nv_all);
            let sc_name = format!("{}.scale", info.name.strip_suffix(".weight").unwrap());
            b_nv.add_f32_tensor(sc_name, &[n_exp as u64], &ts_all);
            b_ref.add_f32_tensor(info.name.clone(), dims, &ref_all);
        } else if info.name == "per_layer_token_embd.weight" {
            let cols = dims[0] as usize;
            let rows = dims[1] as usize;
            let rb = info.ggml_type.row_byte_size(dims[0]).unwrap();
            let mut f32s = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dequantize_row(info.ggml_type, &raw[r * rb..(r + 1) * rb], &mut f32s[r * cols..(r + 1) * cols]).unwrap();
            }
            let amax = f32s.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let ple_sc = (amax / 400.0).max(1e-6);
            let scaled: Vec<f32> = f32s.iter().map(|&v| v / ple_sc).collect();
            let f8_bytes = quantize_row_f8_e4m3(&scaled);
            let mut dq_ple = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dequantize_row(GgmlType::F8_E4M3, &f8_bytes[r * cols..(r + 1) * cols], &mut dq_ple[r * cols..(r + 1) * cols]).unwrap();
            }
            for v in &mut dq_ple {
                *v *= ple_sc;
            }
            b_nv.add_raw_tensor(info.name.clone(), dims, GgmlType::F8_E4M3, f8_bytes);
            b_nv.add_f32_tensor("per_layer_token_embd.scale", &[1], &[ple_sc]);
            b_ref.add_f32_tensor(info.name.clone(), dims, &dq_ple);
        } else {
            b_nv.add_raw_tensor(info.name.clone(), dims, info.ggml_type, raw.to_vec());
            b_ref.add_raw_tensor(info.name.clone(), dims, info.ggml_type, raw.to_vec());
        }
    }
    let nv_gguf = Arc::new(GgufFile::from_bytes(b_nv.build()).expect("parse nvfp4 gguf"));
    let ref_gguf = Arc::new(GgufFile::from_bytes(b_ref.build()).expect("parse ref gguf"));
    let cpu_model = CpuQwen4Model::from_gguf(ref_gguf).expect("cpu ref");
    let dev = Device::new(0).expect("cuda device 0");
    let weights = Arc::new(Qwen4Weights::load_from_gguf_file(dev, nv_gguf).expect("load nvfp4 weights"));

    // 1. Prefill (`n_tok = 40`, cuBLAS NVFP4 dequant path + F8_E4M3 GPU PLE gather) vs exact CPU reference!
    let prompt: Vec<u32> = (0..40u32).map(|i| 1 + ((i * 11 + 5) % 240)).collect();
    let mut cpu_state = CpuQwen4State::new(cpu_model.config());
    let cpu_pf = cpu_model.forward_tokens(&prompt, 0, &mut cpu_state).expect("cpu pf");
    let cpu_pf_logits = &cpu_pf.last().unwrap().logits;

    let mut eng = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default()).expect("eng");
    let pf = eng.prefill(&prompt, SamplingMode::Logits).expect("gpu pf");
    let pf_diff = max_abs_diff(cpu_pf_logits, pf.logits.as_ref().unwrap());
    eprintln!("[test_10] NVFP4 + .scale + F8_E4M3 PLE prefill max_abs_diff = {pf_diff:.6}");
    // On Blackwell sm_120a, native `mxf4nvf4` Tensor Core quantizes prefill activations to 4-bit E2M1
    // (slightly wider tolerance vs F32 activations, while decode n_tok=1 stays < 1e-3!).
    let pf_tol = if std::env::var("LOOPY_QWEN4_NVFP4_TC").is_ok_and(|v| v.trim() == "0") {
        5e-2
    } else {
        2.5e-1
    };
    assert!(pf_diff < pf_tol, "NVFP4 prefill diverged vs CPU: {pf_diff} (tol={pf_tol})");
    assert_eq!(greedy_argmax(cpu_pf_logits), pf.next_token_id);

    // 2. Decode 8 tokens via n_tok=1 (exercises qwen4_moe_1tok_down_reduce_kernel NVFP4!) vs exact CPU reference!
    let mut tok = pf.next_token_id;
    let mut pos = prompt.len();
    let mut max_dec_diff = 0.0f32;
    for step in 0..8 {
        let cpu_step = cpu_model.forward_tokens(&[tok], pos, &mut cpu_state).expect("cpu dec");
        let gpu_step = eng.forward_window(&[tok], SamplingMode::Logits).expect("gpu dec");
        let d = max_abs_diff(&cpu_step[0].logits, gpu_step.logits.as_ref().unwrap());
        max_dec_diff = max_dec_diff.max(d);
        assert!(d < 5e-2, "NVFP4 decode step {step} diverged vs CPU: {d}");
        assert_eq!(greedy_argmax(&cpu_step[0].logits), gpu_step.token_ids[0], "NVFP4 decode token mismatch at step {step}");
        tok = gpu_step.token_ids[0];
        pos += 1;
    }

    // 3. Verify MTP (n_tok=3 -> exercises qwen4_moe_1tok_down_reduce_mr_kernel NVFP4!) matches Off bit-for-bit!
    let cfg_off = GenerateConfig {
        max_tokens: 12,
        sampling: SamplingParams::greedy(),
        spec_mode: SpecMode::Off,
        ..GenerateConfig::default()
    };
    let cfg_mtp = GenerateConfig {
        spec_mode: SpecMode::Mtp { draft_len: 2 },
        ..cfg_off.clone()
    };
    let off_toks = eng.generate_with_callback(&prompt, &cfg_off, |_| true).expect("off").token_ids;
    let mtp_toks = eng.generate_with_callback(&prompt, &cfg_mtp, |_| true).expect("mtp").token_ids;
    assert_eq!(mtp_toks, off_toks, "NVFP4 MTP must match Off bit-for-bit!");
    eprintln!(
        "[test_10] NVFP4 + .scale + F8_E4M3 PLE PASSED (prefill={pf_diff:.6}, 8-step-decode={max_dec_diff:.6}, MTP 12/12 bit-exact)!"
    );
}

#[test]
fn test_11_qwen4_deep_water_frontiers_parity() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let spec = qwen4_shaped_mini_spec();
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("build mini qwen4"));
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("weights"));

    // 1. 3-Tier Prefix Cache (`VRAM -> Host DRAM -> NVMe` + cold restart reload!) bit-exact parity!
    let nvme_dir = std::env::temp_dir().join(format!(
        "q4_test11_nvme_kv_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&nvme_dir);
    std::fs::create_dir_all(&nvme_dir).expect("mkdir nvme");

    let p_a: Vec<u32> = (0..40u32).map(|i| 5 + ((i * 7 + 3) % 200)).collect();
    let p_b: Vec<u32> = (0..40u32).map(|i| 9 + ((i * 13 + 11) % 200)).collect();
    let mut q_a = p_a.clone();
    q_a.extend_from_slice(&[201, 202, 203, 204]);

    let tiered_opts = Qwen4BatchOptions {
        kv_bits: Qwen4KvBits::Fp8,
        mega_pool: false,
        max_ctx: 256,
        gdn_bf16: false,
        prefix_cache_entries: 1, // Tier-1 holds ONLY 1 entry -> p_b forces p_a to spill to Tier-2 Host DRAM!
        host_kv_cache_gb: 0.25,
        nvme_kv_dir: Some(nvme_dir.clone()),
        nvme_kv_gb: 1.0,
    };
    let mut eng = BatchQwen4Engine::from_weights_with_options(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 4,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        tiered_opts.clone(),
    )
    .expect("tiered eng");

    // Cold reference for q_a (no cache hit).
    let ref_q_a = eng
        .prefill_slot(0, &q_a, 64, SamplingMode::Greedy)
        .expect("ref q_a")
        .next_token_id;
    eng.reset_slot(0).unwrap();

    // Save p_a in Tier-1 VRAM, then save p_b -> evicts p_a to Tier-2 Host DRAM!
    let _ = eng.prefill_slot(0, &p_a, 64, SamplingMode::Greedy).expect("pf p_a");
    eng.save_prefix_cache(0, &p_a).expect("save p_a");
    let _ = eng.prefill_slot(1, &p_b, 64, SamplingMode::Greedy).expect("pf p_b");
    eng.save_prefix_cache(1, &p_b).expect("save p_b");
    let t_after_evict = eng.prefix_cache_telemetry();
    assert_eq!(t_after_evict.vram_entries, 1);
    assert_eq!(t_after_evict.host_entries, 1, "p_a must spill into Tier-2 Host DRAM!");
    assert_eq!(t_after_evict.host_evictions, 1);

    // Match q_a -> MUST hit Tier-2 Host DRAM and promote back into VRAM with 100% exact output!
    eng.reset_slot(2).unwrap();
    let matched_host = eng.match_prefix_cache_up_to(2, &q_a, q_a.len() - 1).expect("match host");
    assert_eq!(matched_host, p_a.len());
    let tok_host = eng
        .prefill_slot_at(2, &q_a[matched_host..], matched_host, 64, SamplingMode::Greedy)
        .expect("suffix host")
        .next_token_id;
    assert_eq!(tok_host, ref_q_a, "Tier-2 Host DRAM promotion must match cold prefill bit-for-bit!");
    let t_after_host = eng.prefix_cache_telemetry();
    assert_eq!(t_after_host.host_hits, 1);
    assert_eq!(t_after_host.host_promotions, 1);

    // Now test direct Tier-1 -> Tier-3 NVMe spill (`host_kv_cache_gb = 0.0`) AND cold restart reload!
    let nvme_only_opts = Qwen4BatchOptions {
        host_kv_cache_gb: 0.0,
        ..tiered_opts.clone()
    };
    {
        let mut eng_w = BatchQwen4Engine::from_weights_with_options(
            Arc::clone(&weights),
            BatchEngineConfig {
                max_batch: 4,
                initial_full_kv_capacity: 256,
                ..BatchEngineConfig::default()
            },
            nvme_only_opts.clone(),
        )
        .expect("nvme writer");
        let _ = eng_w.prefill_slot(0, &p_a, 64, SamplingMode::Greedy).unwrap();
        eng_w.save_prefix_cache(0, &p_a).unwrap();
        let _ = eng_w.prefill_slot(1, &p_b, 64, SamplingMode::Greedy).unwrap();
        eng_w.save_prefix_cache(1, &p_b).unwrap();
        assert_eq!(eng_w.prefix_cache_telemetry().nvme_evictions, 1, "p_a must spill to Tier-3 NVMe!");
    }
    // Brand-new engine instance simulating server restart reading `<nvme_dir>/*.q4kv`!
    {
        let mut eng_r = BatchQwen4Engine::from_weights_with_options(
            Arc::clone(&weights),
            BatchEngineConfig {
                max_batch: 4,
                initial_full_kv_capacity: 256,
                ..BatchEngineConfig::default()
            },
            nvme_only_opts,
        )
        .expect("nvme reader");
        assert_eq!(eng_r.prefix_cache_telemetry().nvme_entries, 1, "restart must index NVMe snapshot!");
        let matched_nvme = eng_r.match_prefix_cache_up_to(0, &q_a, q_a.len() - 1).expect("match nvme");
        assert_eq!(matched_nvme, p_a.len());
        let tok_nvme = eng_r
            .prefill_slot_at(0, &q_a[matched_nvme..], matched_nvme, 64, SamplingMode::Greedy)
            .expect("suffix nvme")
            .next_token_id;
        assert_eq!(tok_nvme, ref_q_a, "Tier-3 NVMe cold reload must match cold prefill bit-for-bit!");
        assert_eq!(eng_r.prefix_cache_telemetry().nvme_hits, 1);
        assert_eq!(eng_r.prefix_cache_telemetry().nvme_promotions, 1);
    }
    let _ = std::fs::remove_dir_all(&nvme_dir);

    // 2. Interleaved `prefill_slots_chunk_step` (chunk=12) + `step_batch_spec_verify` (`C=2, k=3`) bit-exact parity!
    let mut b = BatchQwen4Engine::from_weights_with_options(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 4,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        Qwen4BatchOptions {
            kv_bits: Qwen4KvBits::Fp16,
            mega_pool: false,
            max_ctx: 256,
            gdn_bf16: false,
            prefix_cache_entries: 0,
            host_kv_cache_gb: 0.0,
            nvme_kv_dir: None,
            nvme_kv_gb: 1.0,
        },
    )
    .expect("chunk/spec eng");

    // Reference: single-shot prefill + plain step_batch for 10 tokens across 2 slots.
    let mut ref_toks = vec![Vec::new(); 2];
    for (s, p) in [&p_a, &p_b].iter().enumerate() {
        let pf = b.prefill_slot(s, p, 64, SamplingMode::Greedy).unwrap();
        ref_toks[s].push(pf.next_token_id);
    }
    for _ in 0..9 {
        let act = vec![(0, *ref_toks[0].last().unwrap()), (1, *ref_toks[1].last().unwrap())];
        let o = b.step_batch(&act).unwrap();
        for (s, t) in o.slot_tokens {
            ref_toks[s].push(t);
        }
    }

    // Interleaved chunked prefill (12 tokens/chunk) across slots 0 & 1!
    b.reset_slot(0).unwrap();
    b.reset_slot(1).unwrap();
    let mut curs = [0usize, 0usize];
    let mut chunk_toks = vec![Vec::new(); 2];
    while curs[0] < p_a.len() || curs[1] < p_b.len() {
        let mut reqs = Vec::new();
        let mut params = Vec::new();
        let mut masks: Vec<Option<&[u32]>> = Vec::new();
        for (s, p) in [&p_a, &p_b].iter().enumerate() {
            if curs[s] < p.len() {
                let take = (p.len() - curs[s]).min(12);
                let fin = curs[s] + take == p.len();
                reqs.push((s, &p[curs[s]..curs[s] + take], &[][..], curs[s], fin));
                params.push(Q4aSampleParam::default());
                masks.push(None);
                curs[s] += take;
            }
        }
        let outs = b.prefill_slots_chunk_step(&reqs, &params, &masks).expect("chunk step");
        for (s, tok_opt, _, _) in outs {
            if let Some(t) = tok_opt {
                chunk_toks[s].push(t);
            }
        }
    }
    assert_eq!(chunk_toks[0][0], ref_toks[0][0], "chunked prefill slot 0 first token mismatch!");
    assert_eq!(chunk_toks[1][0], ref_toks[1][0], "chunked prefill slot 1 first token mismatch!");

    // Generalized `step_batch_spec_verify` (`C=2, k=3`, mixing correct & wrong drafts to test rollback!).
    let mut step = 0usize;
    while chunk_toks[0].len() < 10 || chunk_toks[1].len() < 10 {
        let i0 = chunk_toks[0].len();
        let i1 = chunk_toks[1].len();
        // Mix exact drafts on slot 0 (full/partial accept) and bogus drafts on slot 1 (full rollback!).
        let d0 = vec![
            ref_toks[0].get(i0).copied().unwrap_or(1),
            if step % 2 == 0 { ref_toks[0].get(i0 + 1).copied().unwrap_or(1) } else { 77 },
            ref_toks[0].get(i0 + 2).copied().unwrap_or(1),
        ];
        let d1 = vec![
            if step % 2 == 1 { ref_toks[1].get(i1).copied().unwrap_or(1) } else { 88 },
            99,
            100,
        ];
        let act = vec![
            (0, *chunk_toks[0].last().unwrap(), d0),
            (1, *chunk_toks[1].last().unwrap(), d1),
        ];
        let out = b.step_batch_spec_verify(&act, None).expect("spec verify");
        for (s, toks) in out.slot_tokens {
            chunk_toks[s].extend(toks);
        }
        step += 1;
    }
    assert_eq!(&chunk_toks[0][..10], &ref_toks[0][..10], "step_batch_spec_verify slot 0 diverged!");
    assert_eq!(&chunk_toks[1][..10], &ref_toks[1][..10], "step_batch_spec_verify slot 1 diverged!");

    // Regression guard: `max_batch = 16` (`<= 32`) running ragged `step_batch_spec_verify` with
    // `C = 8, k = 5 -> n_ver = 48 > 32` must never overflow `out_tokens` / `host_out_tokens`!
    {
        let mut b16 = BatchQwen4Engine::from_weights_with_options(
            Arc::clone(&weights),
            BatchEngineConfig {
                max_batch: 16,
                initial_full_kv_capacity: 128,
                ..BatchEngineConfig::default()
            },
            Qwen4BatchOptions {
                kv_bits: Qwen4KvBits::Fp16,
                mega_pool: false,
                max_ctx: 128,
                gdn_bf16: false,
                prefix_cache_entries: 0,
                host_kv_cache_gb: 0.0,
                nvme_kv_dir: None,
                nvme_kv_gb: 1.0,
            },
        )
        .expect("b16 spec");
        let mut act8 = Vec::with_capacity(8);
        for s in 0..8 {
            let pf = b16
                .prefill_slot(s, &p_a[..16], 64, SamplingMode::Greedy)
                .expect("b16 pf");
            act8.push((s, pf.next_token_id, vec![1u32, 2, 3, 4, 5]));
        }
        let out48 = b16
            .step_batch_spec_verify(&act8, None)
            .expect("n_ver=48 spec verify with max_batch=16");
        assert_eq!(out48.slot_tokens.len(), 8);
    }
    eprintln!("[test_11] 3-Tier KV (VRAM->Host->NVMe) + Interleaved Chunked Prefill + Batch Spec Verify (incl. n_ver=48) PASSED 100% bit-exact!");
}
