use std::fmt;

use serde::de::{self, Unexpected};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::constants::DEFAULT_KEEP_ALIVE_MINUTES;
use crate::storage::VirtualModelEntry;
use crate::storage::virtual_models::VirtualModelMetadata;

#[derive(Debug, Clone)]
pub struct ModelParameters {
    pub size_string: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NativeModelData {
    pub key: String,
    #[serde(rename = "type")]
    pub model_type: String,
    pub publisher: String,
    pub architecture: Option<String>,
    pub format: Option<String>,
    pub quantization: Option<NativeQuantization>,
    pub max_context_length: Option<u64>,
    pub loaded_instances: Vec<NativeLoadedInstance>,
    /// Decision model type (e.g. `clef`). Only present for decision models
    /// when LM Studio reports one.
    #[serde(default)]
    pub decision_type: Option<String>,
    /// Whether a decision model has a vision adapter. Only present for decision
    /// models.
    #[serde(default)]
    pub has_vision_adapter: Option<bool>,
    #[serde(default)]
    pub capabilities: Option<NativeCapabilities>,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    #[serde(default)]
    pub params_string: Option<String>,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    /// Multi-quant variant keys (e.g. `publisher/model@q4_k_m`) when the model
    /// ships several quantizations.
    #[serde(default)]
    pub variants: Vec<String>,
    #[serde(default)]
    pub selected_variant: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NativeCapabilities {
    #[serde(default)]
    pub vision: Option<bool>,
    #[serde(default)]
    pub trained_for_tool_use: Option<bool>,
    #[serde(default)]
    pub reasoning: Option<NativeReasoningCapability>,
}

/// LM Studio 0.4.0+ surfaces public reasoning config on tool-capable models
/// (e.g. `openai/gpt-oss-20b`). When `allowed_options` contains anything other
/// than `"off"`, the model can think — promote it to the `thinking` capability.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NativeReasoningCapability {
    #[serde(default)]
    pub allowed_options: Vec<String>,
    #[serde(default)]
    pub default: Option<String>,
}

/// Whether a backend reasoning option means "thinking disabled". Covers both
/// vocabularies LM Studio has shipped: the tier-era `off` and the newer
/// enabled/disabled pair.
fn is_reasoning_off(option: &str) -> bool {
    option.eq_ignore_ascii_case("off") || option.eq_ignore_ascii_case("disabled")
}

impl NativeReasoningCapability {
    /// The tier the proxy sends when a client asks to disable thinking on a
    /// model whose backend vocabulary has no off/disabled option
    /// (api-docs/ollama/capabilities/thinking.md: "Models that cannot disable
    /// thinking use their lowest supported level instead").
    ///
    /// `Some(lowest)` only when `allowed_options` names a known tier
    /// (`low`/`medium`/`high`, tried lowest effort first, matched
    /// case-insensitively; the backend's own spelling is returned) and has no
    /// off entry. `None` leaves the client's value untouched: a model that can
    /// disable thinking keeps `"off"`, and an unknown vocabulary is the
    /// backend's to decide, never the proxy's to guess.
    pub fn reasoning_disable_fallback(&self) -> Option<&str> {
        if self.allowed_options.iter().any(|opt| is_reasoning_off(opt)) {
            return None;
        }
        ["low", "medium", "high"].into_iter().find_map(|tier| {
            self.allowed_options
                .iter()
                .find(|opt| opt.eq_ignore_ascii_case(tier))
                .map(String::as_str)
        })
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NativeQuantization {
    pub name: Option<String>,
    #[serde(default)]
    pub bits_per_weight: Option<f64>,
}

/// Flash-attention state of a loaded instance as `/api/v1/models` reports it.
///
/// llmster `0.1.6-1` is the first release sending `"auto"`; the vendored
/// `api-docs/lmstudio/1_developer/2_rest/list.md` still documents a boolean.
/// Any value other than `true`, `false` or `"auto"` fails the decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashAttention {
    Enabled,
    Disabled,
    Auto,
}

impl<'de> Deserialize<'de> for FlashAttention {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FlashAttentionVisitor;

        impl de::Visitor<'_> for FlashAttentionVisitor {
            type Value = FlashAttention;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("true, false or \"auto\"")
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(if v {
                    FlashAttention::Enabled
                } else {
                    FlashAttention::Disabled
                })
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v == "auto" {
                    Ok(FlashAttention::Auto)
                } else {
                    Err(E::invalid_value(Unexpected::Str(v), &self))
                }
            }
        }

        // The wire value is a bool or a string, so the deserializer must look
        // at the token: `deserialize_any` wants a self-describing format, which
        // every body decoded here (JSON) is.
        deserializer.deserialize_any(FlashAttentionVisitor)
    }
}

impl Serialize for FlashAttention {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Enabled => serializer.serialize_bool(true),
            Self::Disabled => serializer.serialize_bool(false),
            Self::Auto => serializer.serialize_str("auto"),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NativeLoadedInstanceConfig {
    pub context_length: Option<u64>,
    #[serde(default)]
    pub flash_attention: Option<FlashAttention>,
    #[serde(default)]
    pub eval_batch_size: Option<u64>,
    #[serde(default)]
    pub parallel: Option<u64>,
    /// Load-confirmation readback of the `--offload-kv-cache` flag the proxy
    /// sends on `/api/v1/models/load`.
    #[serde(default)]
    pub offload_kv_cache_to_gpu: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NativeLoadedInstance {
    pub id: String,
    #[serde(default)]
    pub config: Option<NativeLoadedInstanceConfig>,
}

#[derive(Debug, Deserialize)]
pub struct NativeModelsResponse {
    pub models: Vec<NativeModelData>,
}

#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each bool is one backend-reported capability flag the Ollama serializers read on its own"
)]
pub struct ModelInfo {
    pub id: String,
    pub ollama_name: String,
    pub model_type: String,
    pub publisher: String,
    pub arch: String,
    pub compatibility_type: String,
    pub quantization: String,
    pub state: String,
    pub max_context_length: u64,
    pub context_length: u64,
    pub is_loaded: bool,
    pub supports_vision: bool,
    pub supports_tools: bool,
    pub supports_reasoning: bool,
    /// Raw backend reasoning capability (`allowed_options` + `default`),
    /// carried through so `/api/show` can advertise Ollama's `thinking`
    /// controls. None when the backend reported no reasoning entry.
    pub reasoning_capability: Option<NativeReasoningCapability>,
    /// Whether LM Studio returned a `capabilities` object for this model. When
    /// true, the `thinking` capability is decided strictly by `supports_reasoning`
    /// (the backend is authoritative); the id-keyword heuristic only runs when
    /// the field is absent.
    pub has_backend_capabilities: bool,
    pub size_bytes: Option<u64>,
    pub params_string: Option<String>,
    pub display_name: Option<String>,
    pub description: Option<String>,
    pub decision_type: Option<String>,
    pub has_vision_adapter: Option<bool>,
    /// Tuning values read from the first loaded instance's `config` (only Some
    /// when the model is loaded and LM Studio reported the field).
    pub loaded_flash_attention: Option<FlashAttention>,
    pub loaded_eval_batch_size: Option<u64>,
    pub loaded_parallel: Option<u64>,
    pub loaded_offload_kv_cache: Option<bool>,
    pub variants: Vec<String>,
    pub selected_variant: Option<String>,
}

impl ModelInfo {
    pub fn merge_with_virtuals<F>(
        base_models: &[ModelInfo],
        virtual_entries: &[VirtualModelEntry],
        transform_fn: F,
    ) -> Vec<Value>
    where
        F: Fn(&ModelInfo) -> Value,
    {
        let mut result: Vec<_> = base_models.iter().map(&transform_fn).collect();

        for entry in virtual_entries {
            if let Some(base_model) = base_models.iter().find(|m| m.id == entry.target_model_id) {
                let aliased = base_model.with_alias_name(&entry.name);
                result.push(transform_fn(&aliased));
            }
        }

        result
    }

    pub fn from_native_data(native_data: &NativeModelData) -> Self {
        let is_loaded = !native_data.loaded_instances.is_empty();
        let state = if is_loaded { "loaded" } else { "not-loaded" };

        // Nullable for decision models (api-docs/lmstudio/1_developer/2_rest/
        // list.md): absent/unknown becomes 0, the proxy's "no window" value.
        let max_context_length = native_data.max_context_length.unwrap_or(0);

        let first_config = native_data
            .loaded_instances
            .first()
            .and_then(|inst| inst.config.as_ref());

        let context_length = first_config
            .and_then(|cfg| cfg.context_length)
            .unwrap_or(max_context_length);

        let loaded_flash_attention = first_config.and_then(|cfg| cfg.flash_attention);
        let loaded_eval_batch_size = first_config.and_then(|cfg| cfg.eval_batch_size);
        let loaded_parallel = first_config.and_then(|cfg| cfg.parallel);
        let loaded_offload_kv_cache = first_config.and_then(|cfg| cfg.offload_kv_cache_to_gpu);

        let ollama_name = if native_data.key.contains(':') {
            native_data.key.clone()
        } else {
            format!("{}:latest", native_data.key)
        };

        let quantization = native_data
            .quantization
            .as_ref()
            .and_then(|q| q.name.clone())
            .unwrap_or_else(|| "unknown".to_string());

        let supports_vision = native_data
            .capabilities
            .as_ref()
            .and_then(|c| c.vision)
            .unwrap_or(false);

        let supports_tools = native_data
            .capabilities
            .as_ref()
            .and_then(|c| c.trained_for_tool_use)
            .unwrap_or(false);

        let reasoning_capability = native_data
            .capabilities
            .as_ref()
            .and_then(|c| c.reasoning.clone());

        let supports_reasoning = reasoning_capability
            .as_ref()
            .is_some_and(|r| r.allowed_options.iter().any(|opt| !is_reasoning_off(opt)));

        Self {
            id: native_data.key.clone(),
            ollama_name,
            model_type: native_data.model_type.clone(),
            publisher: native_data.publisher.clone(),
            arch: native_data
                .architecture
                .clone()
                .unwrap_or_else(|| "unknown".to_string()),
            compatibility_type: native_data
                .format
                .clone()
                .unwrap_or_else(|| "unknown".to_string()),
            quantization,
            state: state.to_string(),
            max_context_length,
            context_length,
            is_loaded,
            supports_vision,
            supports_tools,
            supports_reasoning,
            reasoning_capability,
            has_backend_capabilities: native_data.capabilities.is_some(),
            size_bytes: native_data.size_bytes,
            params_string: native_data.params_string.clone(),
            display_name: native_data.display_name.clone(),
            description: native_data.description.clone(),
            decision_type: native_data.decision_type.clone(),
            has_vision_adapter: native_data.has_vision_adapter,
            loaded_flash_attention,
            loaded_eval_batch_size,
            loaded_parallel,
            loaded_offload_kv_cache,
            variants: native_data.variants.clone(),
            selected_variant: native_data.selected_variant.clone(),
        }
    }

    pub fn with_alias_name(&self, alias_name: &str) -> Self {
        let mut cloned = self.clone();
        cloned.ollama_name = alias_name.to_string();
        cloned
    }

    pub fn is_thinking_model(&self) -> bool {
        if self.supports_reasoning {
            return true;
        }
        // When LM Studio returned a `capabilities` object, it's authoritative:
        // `supports_reasoning` above already reflects the backend's verdict, so
        // a model without it does NOT think — skip the id-keyword heuristic.
        if self.has_backend_capabilities {
            return false;
        }
        let lower = self.id.to_lowercase();
        lower.contains("reasoning")
            || lower.contains("thinking")
            || lower.contains("-r1")
            || lower.starts_with("r1-")
            || lower.contains("qwq")
            || lower.contains("qvq")
            || lower.contains("-cot-")
            || lower.contains("deepseek-r")
            || lower.contains("reflect")
    }

    fn determine_capabilities(&self) -> Vec<&'static str> {
        let mut caps = Vec::with_capacity(5);

        match self.model_type.as_str() {
            "llm" => {
                caps.push("completion");
                caps.push("chat");
                if self.is_thinking_model() {
                    caps.push("thinking");
                }
                if self.supports_vision {
                    caps.push("vision");
                }
                if self.supports_tools {
                    caps.push("tools");
                }
            }
            "vlm" => {
                caps.push("completion");
                caps.push("chat");
                caps.push("vision");
                if self.is_thinking_model() {
                    caps.push("thinking");
                }
                if self.supports_tools {
                    caps.push("tools");
                }
            }
            "embeddings" | "embedding" => {
                caps.push("embedding");
            }
            "decision" => {
                caps.push("decision");
                if self.supports_vision || self.has_vision_adapter == Some(true) {
                    caps.push("vision");
                }
            }
            _ => {
                caps.push("completion");
                caps.push("chat");
                if self.is_thinking_model() {
                    caps.push("thinking");
                }
                if self.supports_vision {
                    caps.push("vision");
                }
                if self.supports_tools {
                    caps.push("tools");
                }
            }
        }

        if caps.is_empty() {
            caps.push("completion");
        }

        caps
    }

    pub(crate) fn calculate_estimated_size(&self) -> u64 {
        if let Some(bytes) = self.size_bytes {
            return bytes;
        }
        let lower_id = self.id.to_lowercase();
        let base_params: u64 = if lower_id.contains("0.5b") || lower_id.contains("500m") {
            500_000_000
        } else if lower_id.contains("1b") && !lower_id.contains("11b") {
            1_000_000_000
        } else if lower_id.contains("2b") && !lower_id.contains("22b") {
            2_000_000_000
        } else if lower_id.contains("3b") && !lower_id.contains("13b") {
            3_000_000_000
        } else if lower_id.contains("7b") {
            7_000_000_000
        } else if lower_id.contains("8b") {
            8_000_000_000
        } else if lower_id.contains("13b") {
            13_000_000_000
        } else if lower_id.contains("70b") {
            70_000_000_000
        } else {
            4_000_000_000
        };

        let multiplier = match self.quantization.to_lowercase().as_str() {
            q if q.contains("2bit") || q.contains("q2") => 0.35,
            q if q.contains("3bit") || q.contains("q3") => 0.45,
            q if q.contains("4bit") || q.contains("q4") => 0.55,
            q if q.contains("5bit") || q.contains("q5") => 0.65,
            q if q.contains("6bit") || q.contains("q6") => 0.75,
            q if q.contains("8bit") || q.contains("q8") => 1.0,
            q if q.contains("f16") || q.contains("fp16") => 2.0,
            q if q.contains("f32") || q.contains("fp32") => 4.0,
            _ => 0.55,
        };

        ((base_params as f64) * multiplier) as u64
    }

    pub(crate) fn parse_parameters(&self) -> ModelParameters {
        if let Some(ref s) = self.params_string {
            return ModelParameters {
                size_string: s.clone(),
            };
        }
        let lower_id = self.id.to_lowercase();

        let size_string = if lower_id.contains("0.5b") || lower_id.contains("500m") {
            "0.5B".to_string()
        } else if lower_id.contains("1b") && !lower_id.contains("11b") {
            "1B".to_string()
        } else if lower_id.contains("2b") && !lower_id.contains("22b") {
            "2B".to_string()
        } else if lower_id.contains("3b") && !lower_id.contains("13b") {
            "3B".to_string()
        } else if lower_id.contains("7b") {
            "7B".to_string()
        } else if lower_id.contains("8b") {
            "8B".to_string()
        } else if lower_id.contains("13b") {
            "13B".to_string()
        } else if lower_id.contains("70b") {
            "70B".to_string()
        } else {
            "unknown".to_string()
        };

        ModelParameters { size_string }
    }

    fn base_ollama_representation(&self) -> Value {
        let estimated_size = self.calculate_estimated_size();
        let params = self.parse_parameters();

        json!({
            "name": self.ollama_name,
            "model": self.ollama_name,
            "size": estimated_size,
            // LM Studio exposes no blob hash; derive a deterministic SHA-256
            // from the model key (stable unique identifier in LM Studio's API).
            "digest": hex::encode(Sha256::digest(self.id.as_bytes())),
            // `context_length`/`max_context_length` (top-level and mirrored in
            // details) are intentional non-Ollama extensions surfacing LM Studio's
            // context window — strict validators may flag them, but they're kept
            // so clients can size context without a separate /api/show call.
            "context_length": self.context_length,
            "max_context_length": self.max_context_length,
            "details": {
                "format": self.compatibility_type,
                "family": self.arch,
                "families": [self.arch],
                "parameter_size": params.size_string,
                "quantization_level": self.quantization,
                "context_length": self.context_length,
                "max_context_length": self.max_context_length
            }
        })
    }

    pub fn to_ollama_tags_model(&self) -> Value {
        // LM Studio's model list exposes no per-model mtime. Real Ollama
        // returns the model file's mtime in `modified_at`; the proxy omits
        // the field rather than fabricate one. Ollama's tags schema allows
        // absence — clients treat it as "unknown, refresh as needed".
        self.base_ollama_representation()
    }

    pub fn to_ollama_ps_model(&self, expires_at: Option<i64>) -> Value {
        let mut base = self.base_ollama_representation();

        // Real Ollama /api/ps emits an empty `details.parent_model`. Inject it
        // here (not in base_ollama_representation) so it never leaks into the
        // /api/tags response, whose schema omits the field.
        if let Some(details) = base.get_mut("details").and_then(|d| d.as_object_mut()) {
            details.insert("parent_model".to_string(), json!(""));
        }

        if let Some(obj) = base.as_object_mut() {
            // `expires_at` is best-effort: when the proxy tracked this model's
            // load/keep-alive, `expires_at` is the tracked deadline (unix
            // seconds → RFC3339). Tracked-but-forever (None ttl) and untracked
            // models fall back to the legacy placeholder (now + default
            // keep-alive), since LM Studio's loaded-instance list exposes no
            // authoritative TTL.
            let expires_at_value = match expires_at {
                Some(secs) => jiff::Timestamp::from_second(secs).ok().map_or_else(
                    || {
                        json!(
                            (jiff::Timestamp::now()
                                + jiff::SignedDuration::from_mins(DEFAULT_KEEP_ALIVE_MINUTES))
                            .to_string()
                        )
                    },
                    |t| Value::from(t.to_string()),
                ),
                None => json!(
                    (jiff::Timestamp::now()
                        + jiff::SignedDuration::from_mins(DEFAULT_KEEP_ALIVE_MINUTES))
                    .to_string()
                ),
            };
            obj.insert("expires_at".to_string(), expires_at_value);
            // LM Studio doesn't report the GPU/CPU memory split. A loaded model
            // is resident, so mirror its `size` into `size_vram` (assumes GPU
            // residency, the common LM Studio case) instead of reporting 0.
            let size = obj.get("size").cloned().unwrap_or_else(|| json!(0));
            obj.insert("size_vram".to_string(), size);
        }

        base
    }

    /// Maps a GGUF quantization name, as LM Studio reports it (`Q4_K_M`,
    /// `IQ2_M`, ...), to llama.cpp's `general.file_type` (`llama_ftype`) enum.
    /// Real Ollama derives this from the actual quant (e.g. `Q4_K_M` -> 15,
    /// api-docs/ollama/api-reference/show-model-details.md:64,100); an
    /// unrecognized or absent quant (`"unknown"`) returns `None` so the
    /// caller omits the key rather than fabricate a value.
    fn llama_file_type(quantization: &str) -> Option<u32> {
        Some(match quantization.to_ascii_uppercase().as_str() {
            "F32" => 0,
            "F16" => 1,
            "Q4_0" => 2,
            "Q4_1" => 3,
            "Q8_0" => 7,
            "Q5_0" => 8,
            "Q5_1" => 9,
            "Q2_K" => 10,
            "Q3_K_S" => 11,
            "Q3_K_M" => 12,
            "Q3_K_L" => 13,
            "Q4_K_S" => 14,
            "Q4_K_M" => 15,
            "Q5_K_S" => 16,
            "Q5_K_M" => 17,
            "Q6_K" => 18,
            "IQ2_XXS" => 19,
            "IQ2_XS" => 20,
            "Q2_K_S" => 21,
            "IQ3_XS" => 22,
            "IQ3_XXS" => 23,
            "IQ1_S" => 24,
            "IQ4_NL" => 25,
            "IQ3_S" => 26,
            "IQ3_M" => 27,
            "IQ2_S" => 28,
            "IQ2_M" => 29,
            "IQ4_XS" => 30,
            "IQ1_M" => 31,
            "BF16" => 32,
            _ => return None,
        })
    }

    /// Build the `model_info` block for `/api/show`.
    ///
    /// Concise (`verbose: false`) emits the GGUF-style keys real Ollama clients
    /// rely on: `general.*` and the architecture-scoped `<arch>.context_length`.
    /// LM Studio doesn't expose the rest of the GGUF metadata, so we stop there.
    ///
    /// Verbose (`verbose: true`) is the proxy's "tell me everything you know"
    /// mode. Real Ollama emits GGUF tokenizer arrays here; we can't (no GGUF
    /// access), so instead we add every `lmstudio.*` field we can derive from
    /// the native model record.
    fn build_model_info(&self, verbose: bool) -> Value {
        let mut map = serde_json::Map::new();
        map.insert("general.architecture".into(), json!(self.arch));
        if let Some(file_type) = Self::llama_file_type(&self.quantization) {
            map.insert("general.file_type".into(), json!(file_type));
        }
        // Ollama clients (api-docs/ollama/repo/api.md §"Show Model Information")
        // use general.parameter_count to size memory budgets. Derive from
        // params_string ("7B" → 7e9) or fall back to the heuristic on the model
        // id.
        let params = self.parse_parameters();
        if let Some(count) = crate::model::param_count::parse_parameter_count(&params.size_string) {
            map.insert("general.parameter_count".into(), json!(count));
        }
        // `general.quantization_version` is a GGUF metadata field the LM Studio
        // record does not expose; omit it rather than fabricate a constant `2`
        // (same emit-only-real-data rule as `modified_at`).
        map.insert(
            format!("{}.context_length", self.arch),
            json!(self.max_context_length),
        );

        if verbose {
            map.insert("lmstudio.publisher".into(), json!(self.publisher));
            map.insert("lmstudio.model_type".into(), json!(self.model_type));
            map.insert("lmstudio.state".into(), json!(self.state));
            map.insert("lmstudio.context_length".into(), json!(self.context_length));
            map.insert(
                "lmstudio.max_context_length".into(),
                json!(self.max_context_length),
            );
            map.insert(
                "lmstudio.compatibility_type".into(),
                json!(self.compatibility_type),
            );
            map.insert("lmstudio.quantization".into(), json!(self.quantization));
            map.insert(
                "lmstudio.supports_vision".into(),
                json!(self.supports_vision),
            );
            map.insert("lmstudio.supports_tools".into(), json!(self.supports_tools));
            map.insert(
                "lmstudio.supports_reasoning".into(),
                json!(self.supports_reasoning),
            );
            map.insert("lmstudio.is_loaded".into(), json!(self.is_loaded));
            if let Some(ref dt) = self.decision_type {
                map.insert("lmstudio.decision_type".into(), json!(dt));
            }
            if let Some(adapter) = self.has_vision_adapter {
                map.insert("lmstudio.has_vision_adapter".into(), json!(adapter));
            }
            // Real per-instance load tuning (from /api/v1/models loaded_instances
            // config) — surfaced only while loaded and only when LM Studio
            // actually reported the field, never fabricated for unloaded models.
            if self.is_loaded {
                if let Some(flash) = self.loaded_flash_attention {
                    map.insert("lmstudio.flash_attention".into(), json!(flash));
                }
                if let Some(batch) = self.loaded_eval_batch_size {
                    map.insert("lmstudio.eval_batch_size".into(), json!(batch));
                }
                if let Some(parallel) = self.loaded_parallel {
                    map.insert("lmstudio.parallel".into(), json!(parallel));
                }
                if let Some(offload) = self.loaded_offload_kv_cache {
                    map.insert("lmstudio.offload_kv_cache_to_gpu".into(), json!(offload));
                }
            }
            if !self.variants.is_empty() {
                map.insert("lmstudio.variants".into(), json!(self.variants));
            }
            if let Some(ref variant) = self.selected_variant {
                map.insert("lmstudio.selected_variant".into(), json!(variant));
            }
            if let Some(ref ps) = self.params_string {
                map.insert("lmstudio.params_string".into(), json!(ps));
            }
            if let Some(ref dn) = self.display_name {
                map.insert("lmstudio.display_name".into(), json!(dn));
            }
            if let Some(ref desc) = self.description {
                map.insert("lmstudio.description".into(), json!(desc));
            }
            if let Some(bytes) = self.size_bytes {
                map.insert("lmstudio.size_bytes".into(), json!(bytes));
            }
        }

        Value::Object(map)
    }

    /// Build the `/api/show` response, honouring virtual-alias metadata and
    /// the request's `verbose` flag.
    ///
    /// `parameters` and `template` are only surfaced when the caller passed a
    /// virtual alias that supplies them — LM Studio exposes no Modelfile, so
    /// the proxy refuses to fabricate values that would mislead clients into
    /// thinking these are the model's real generation defaults. Create-time
    /// `capabilities` are appended to the reported set after the inherited
    /// one, matching upstream's add-without-removing semantics.
    pub fn to_show_response(
        &self,
        alias_metadata: Option<&VirtualModelMetadata>,
        verbose: bool,
    ) -> Value {
        let mut capabilities: Vec<String> = self
            .determine_capabilities()
            .into_iter()
            .map(str::to_string)
            .collect();
        if let Some(added) = alias_metadata.and_then(|meta| meta.capabilities.as_ref()) {
            for cap in added {
                if !capabilities.contains(cap) {
                    capabilities.push(cap.clone());
                }
            }
        }
        let mut details = self.base_ollama_representation()["details"].clone();
        if let Some(obj) = details.as_object_mut() {
            obj.insert("parent_model".to_string(), json!(""));
            // /api/show is the stable model description; runtime-loaded context
            // belongs to /api/ps. Always report the model's max here so two
            // calls don't return different numbers depending on load state.
            obj.insert("context_length".to_string(), json!(self.max_context_length));
        }

        // `modified_at` is intentionally absent: LM Studio surfaces no per-model
        // mtime, so the proxy declines to fabricate one. Virtual aliases that
        // have a real `updated_at` are layered in by the /api/show handler.
        let mut response = json!({
            "details": details,
            "capabilities": capabilities,
            "model_info": self.build_model_info(verbose),
        });

        if let Some(obj) = response.as_object_mut() {
            if let Some(thinking) = self.build_thinking_controls() {
                obj.insert("thinking".to_string(), thinking);
            }
            if let Some(name) = &self.display_name {
                obj.insert("display_name".to_string(), json!(name));
            }
            if let Some(desc) = &self.description {
                obj.insert("description".to_string(), json!(desc));
            }

            if let Some(meta) = alias_metadata {
                if let Some(params) = meta.parameters.as_ref() {
                    let value = match params {
                        Value::String(s) => json!(s),
                        other => json!(other),
                    };
                    obj.insert("parameters".to_string(), value);
                }
                if let Some(template) = &meta.template {
                    obj.insert("template".to_string(), json!(template));
                }
                if let Some(renderer) = &meta.renderer {
                    obj.insert("renderer".to_string(), json!(renderer));
                }
                if let Some(parser) = &meta.parser {
                    obj.insert("parser".to_string(), json!(parser));
                }
                // `template_source` names where the chat prompt actually comes
                // from (gguf_chat_template / renderer_parser / ...). LM Studio
                // exposes no equivalent provenance, so the key is omitted
                // rather than fabricated.
            }
        }

        response
    }

    /// Build the `thinking` object for `/api/show` (Thinking schema,
    /// api-docs/ollama/api-reference/show-model-details.md), advertising the
    /// `think` values the proxy can honor for this model.
    ///
    /// Sourced from the backend's `capabilities.reasoning.allowed_options`:
    /// `on`/`off` (and the newer `enabled`/`disabled`) become Ollama's boolean
    /// controls, tier names become model-defined strings. `default` advertises
    /// what the proxy actually does when `think` is unset — reasoning defaults
    /// on for thinking models — never LM Studio's own `reasoning.default`,
    /// which the proxy deliberately overrides (docs/reasoning.md). Models
    /// without reasoning metadata omit the object, matching Ollama.
    fn build_thinking_controls(&self) -> Option<Value> {
        let caps = self.reasoning_capability.as_ref()?;
        if caps.allowed_options.is_empty() {
            return None;
        }

        let mut has_off = false;
        let mut tiers: Vec<String> = Vec::new();
        for option in &caps.allowed_options {
            if is_reasoning_off(option) {
                has_off = true;
            } else if option.eq_ignore_ascii_case("on") || option.eq_ignore_ascii_case("enabled") {
                // Collapses onto the boolean `true` control pushed below.
            } else if !tiers.contains(option) {
                tiers.push(option.clone());
            }
        }

        // Booleans first (upstream's bool-model example order, show-model-
        // details.md), tier strings after.
        let mut values: Vec<Value> = Vec::new();
        if has_off {
            values.push(json!(false));
        }
        if self.supports_reasoning {
            values.push(json!(true));
        }
        values.extend(tiers.into_iter().map(Value::String));

        Some(json!({
            "values": values,
            "default": self.supports_reasoning,
        }))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/model_types.rs"]
mod tests;
