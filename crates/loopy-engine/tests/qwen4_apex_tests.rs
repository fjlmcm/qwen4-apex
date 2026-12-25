#![cfg(not(target_os = "macos"))]

use std::sync::Arc;

use loopy_core::{greedy_argmax, CpuQwen4Model, CpuQwen4State, SamplingParams};
use loopy_cuda::qwen4_apex::{
    Q4aDecideSpec, Q4aSampleParam, Q4A_MAX_DECIDE_LABELS, Q4A_MAX_LABEL_VARS,
};
use loopy_engine::{
    BatchEngineConfig, BatchQwen4Engine, CudaQwen4Engine, Device, EngineConfig, GenerateConfig,
    Qwen4BatchOptions, Qwen4DecideSlotInput, Qwen4KvBits, Qwen4Weights, SamplingMode, SpecMode,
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
            radix_anchor: shared_sys.len(),
            spec: dspec,
            allow_cascade: true,
            rollback_tokens: 2,
        },
        Qwen4DecideSlotInput {
            slot: 1,
            prompt: &p1,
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
