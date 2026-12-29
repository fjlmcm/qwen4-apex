//! Configuration parser for Qwen3.5 dense hybrid & SenseNova-Decision-4B GGUF checkpoints.
//!
//! Architecture summary (`general.architecture = "qwen35"`):
//! - 32 layers in a 3:1 hybrid schedule: 24 Gated DeltaNet (`H_k=16, H_v=32, head_dim=128, d_conv=4`)
//!   + 8 Full GQA Attention (`H_q=16, H_kv=4, head_dim=256`, sigmoid output gate, partial IMRoPE `[11,11,10]`).
//! - Dense SwiGLU FFN (`hidden=2560, intermediate=9216`).
//! - SenseNova-Decision-4B specifics:
//!   - `qwen35.attention.causal = false` (bidirectional full-attention layers, causal GDN layers)
//!   - 255-class pruned classifier head (`cls.output.weight [2560, 255]`)
//!   - 4 FP32/BF16 localization `ScalarHead` MLPs (`decision.bbox`, `decision.bbox_quality`,
//!     `decision.time`, `decision.time_quality`) reading hidden states at marker tokens.

use loopy_gguf::{GgufArray, GgufFile, GgufValue};
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen35LayerConfig {
    pub layer_idx: usize,
    /// `true` = Gated DeltaNet (causal linear recurrence), `false` = Full GQA Attention.
    pub is_recurrent: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen35DecisionConfig {
    pub arch: String,
    pub model_name: Option<String>,
    pub decision_type: Option<String>,
    pub block_count: usize,
    pub context_length: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub value_dim: usize,
    pub rms_norm_eps: f32,
    pub full_attention_interval: usize,
    pub attention_causal: bool,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rope_dimension_sections: [i32; 4],
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    pub num_classes: usize,
    pub output_labels: Vec<String>,
    pub has_bbox_head: bool,
    pub has_temporal_head: bool,
    pub max_text_tokens: usize,
    pub max_images: usize,
    pub layers: Vec<Qwen35LayerConfig>,
}

fn arch_opt_usize(gguf: &GgufFile, prefix: &str, suffix: &str) -> Option<usize> {
    let key = format!("{prefix}.{suffix}");
    match gguf.get_metadata(&key) {
        Some(GgufValue::U32(v)) => Some(*v as usize),
        Some(GgufValue::U64(v)) => Some(*v as usize),
        Some(GgufValue::I32(v)) if *v >= 0 => Some(*v as usize),
        Some(GgufValue::I64(v)) if *v >= 0 => Some(*v as usize),
        _ => None,
    }
}

fn arch_usize(gguf: &GgufFile, prefix: &str, suffix: &str) -> Result<usize> {
    let key = format!("{prefix}.{suffix}");
    arch_opt_usize(gguf, prefix, suffix)
        .ok_or_else(|| CoreError::InvalidConfig(format!("missing '{key}' metadata")))
}

fn arch_opt_f32(gguf: &GgufFile, prefix: &str, suffix: &str) -> Option<f32> {
    let key = format!("{prefix}.{suffix}");
    gguf.get_f32(&key)
}

fn arch_opt_bool(gguf: &GgufFile, prefix: &str, suffix: &str) -> Option<bool> {
    let key = format!("{prefix}.{suffix}");
    match gguf.get_metadata(&key) {
        Some(GgufValue::Bool(b)) => Some(*b),
        Some(GgufValue::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" => Some(true),
            "false" | "0" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn arch_opt_str_vec(gguf: &GgufFile, prefix: &str, suffix: &str) -> Vec<String> {
    let key = format!("{prefix}.{suffix}");
    match gguf.get_metadata(&key) {
        Some(GgufValue::Array(GgufArray::String(v))) => v.clone(),
        _ => Vec::new(),
    }
}

fn arch_opt_bool_vec(gguf: &GgufFile, prefix: &str, suffix: &str) -> Option<Vec<bool>> {
    let key = format!("{prefix}.{suffix}");
    match gguf.get_metadata(&key) {
        Some(GgufValue::Array(GgufArray::Bool(v))) => Some(v.clone()),
        _ => None,
    }
}

fn arch_opt_i32_sections(gguf: &GgufFile, prefix: &str, suffix: &str) -> [i32; 4] {
    let key = format!("{prefix}.{suffix}");
    let mut out = [11i32, 11, 10, 0];
    match gguf.get_metadata(&key) {
        Some(GgufValue::Array(GgufArray::I32(v))) => {
            for (i, &val) in v.iter().take(4).enumerate() {
                out[i] = val;
            }
        }
        Some(GgufValue::Array(GgufArray::U32(v))) => {
            for (i, &val) in v.iter().take(4).enumerate() {
                out[i] = val as i32;
            }
        }
        _ => {}
    }
    out
}

impl Qwen35DecisionConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf
            .get_str("general.architecture")
            .ok_or_else(|| {
                CoreError::InvalidConfig("missing 'general.architecture' metadata".into())
            })?
            .to_string();
        if arch != "qwen35" {
            return Err(CoreError::UnsupportedArchitecture(arch));
        }
        let pfx = "qwen35";
        let model_name = gguf.get_str("general.name").map(str::to_string);
        let decision_type = gguf
            .get_str("qwen35.decision.type")
            .map(str::to_string);

        let block_count = arch_usize(gguf, pfx, "block_count")?;
        if block_count == 0 {
            return Err(CoreError::InvalidConfig("qwen35.block_count cannot be 0".into()));
        }
        let context_length = arch_opt_usize(gguf, pfx, "context_length").unwrap_or(262_144);
        let hidden_size = arch_usize(gguf, pfx, "embedding_length")?;
        let intermediate_size = arch_usize(gguf, pfx, "feed_forward_length")?;
        let n_heads = arch_usize(gguf, pfx, "attention.head_count")?;
        let n_kv_heads = arch_opt_usize(gguf, pfx, "attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = arch_opt_usize(gguf, pfx, "attention.key_length").unwrap_or(256);
        let value_dim = arch_opt_usize(gguf, pfx, "attention.value_length").unwrap_or(head_dim);
        let rms_norm_eps = arch_opt_f32(gguf, pfx, "attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let full_attention_interval =
            arch_opt_usize(gguf, pfx, "full_attention_interval").unwrap_or(4);
        let attention_causal = arch_opt_bool(gguf, pfx, "attention.causal").unwrap_or(true);
        let rope_dim = arch_opt_usize(gguf, pfx, "rope.dimension_count").unwrap_or(64);
        let rope_theta = arch_opt_f32(gguf, pfx, "rope.freq_base").unwrap_or(10_000_000.0);
        let rope_dimension_sections = arch_opt_i32_sections(gguf, pfx, "rope.dimension_sections");

        let ssm_conv_kernel = arch_opt_usize(gguf, pfx, "ssm.conv_kernel").unwrap_or(4);
        let ssm_state_size = arch_opt_usize(gguf, pfx, "ssm.state_size").unwrap_or(128);
        let ssm_group_count = arch_opt_usize(gguf, pfx, "ssm.group_count").unwrap_or(16);
        let ssm_time_step_rank = arch_opt_usize(gguf, pfx, "ssm.time_step_rank").unwrap_or(32);
        let ssm_inner_size =
            arch_opt_usize(gguf, pfx, "ssm.inner_size").unwrap_or(ssm_state_size * ssm_time_step_rank);

        let vocab_size = gguf
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|d| d as usize)
            .unwrap_or(248_320);

        let output_labels = arch_opt_str_vec(gguf, pfx, "classifier.output_labels");
        let num_classes = arch_opt_usize(gguf, pfx, "embedding_length_out")
            .or_else(|| {
                gguf.tensor("cls.output.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|d| d as usize)
            })
            .unwrap_or(output_labels.len());

        let has_bbox_head = arch_opt_bool(gguf, pfx, "decision.bbox")
            .unwrap_or_else(|| gguf.tensor("decision.bbox.in.weight").is_some());
        let has_temporal_head = arch_opt_bool(gguf, pfx, "decision.temporal")
            .unwrap_or_else(|| gguf.tensor("decision.time.in.weight").is_some());
        let max_text_tokens =
            arch_opt_usize(gguf, pfx, "decision.max_text_tokens").unwrap_or(context_length);
        let max_images = arch_opt_usize(gguf, pfx, "decision.max_images").unwrap_or(4);

        let recurrent_flags = arch_opt_bool_vec(gguf, pfx, "attention.recurrent_layers");
        let mut layers = Vec::with_capacity(block_count);
        for il in 0..block_count {
            let is_recurrent = if let Some(ref flags) = recurrent_flags {
                flags.get(il).copied().unwrap_or((il + 1) % full_attention_interval != 0)
            } else {
                full_attention_interval > 0 && ((il + 1) % full_attention_interval != 0)
            };
            layers.push(Qwen35LayerConfig {
                layer_idx: il,
                is_recurrent,
            });
        }

        if head_dim != value_dim {
            return Err(CoreError::InvalidConfig(format!(
                "qwen35 head_dim ({head_dim}) != value_dim ({value_dim})"
            )));
        }
        if n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(CoreError::InvalidConfig(format!(
                "invalid qwen35 GQA heads: n_heads={n_heads}, n_kv_heads={n_kv_heads}"
            )));
        }

        Ok(Self {
            arch,
            model_name,
            decision_type,
            block_count,
            context_length,
            vocab_size,
            hidden_size,
            intermediate_size,
            n_heads,
            n_kv_heads,
            head_dim,
            value_dim,
            rms_norm_eps,
            full_attention_interval,
            attention_causal,
            rope_dim,
            rope_theta,
            rope_dimension_sections,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
            num_classes,
            output_labels,
            has_bbox_head,
            has_temporal_head,
            max_text_tokens,
            max_images,
            layers,
        })
    }

    pub fn is_decision_model(&self) -> bool {
        self.num_classes > 0
            || self.decision_type.is_some()
            || self.has_bbox_head
            || self.has_temporal_head
    }

    pub fn n_recurrent_layers(&self) -> usize {
        self.layers.iter().filter(|l| l.is_recurrent).count()
    }

    pub fn n_full_attn_layers(&self) -> usize {
        self.layers.iter().filter(|l| !l.is_recurrent).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_schedule_and_decision_flags_work() {
        let mut layers = Vec::new();
        for il in 0..32 {
            layers.push(Qwen35LayerConfig {
                layer_idx: il,
                is_recurrent: (il + 1) % 4 != 0,
            });
        }
        let cfg = Qwen35DecisionConfig {
            arch: "qwen35".into(),
            model_name: Some("SenseNova-Decision-4B".into()),
            decision_type: Some("sensenova-decision".into()),
            block_count: 32,
            context_length: 262_144,
            vocab_size: 248_320,
            hidden_size: 2560,
            intermediate_size: 9216,
            n_heads: 16,
            n_kv_heads: 4,
            head_dim: 256,
            value_dim: 256,
            rms_norm_eps: 1e-6,
            full_attention_interval: 4,
            attention_causal: false,
            rope_dim: 64,
            rope_theta: 10_000_000.0,
            rope_dimension_sections: [11, 11, 10, 0],
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 32,
            ssm_inner_size: 4096,
            num_classes: 255,
            output_labels: vec!["A".into(), "B".into()],
            has_bbox_head: true,
            has_temporal_head: true,
            max_text_tokens: 262_144,
            max_images: 4,
            layers,
        };
        assert!(cfg.is_decision_model());
        assert_eq!(cfg.n_recurrent_layers(), 24);
        assert_eq!(cfg.n_full_attn_layers(), 8);
        assert!(!cfg.attention_causal);
    }
}
