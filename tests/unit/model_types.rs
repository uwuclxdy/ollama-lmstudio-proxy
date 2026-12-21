use super::*;
use crate::storage::VirtualModelEntry;
use jiff::Timestamp;
use serde_json::json;

// ─── helpers shared across test sections ────────────────────────────────────

/// Build a minimal NativeModelData with the given key (used by translation_model_types tests).
fn native(key: &str) -> NativeModelData {
    NativeModelData {
        key: key.to_string(),
        model_type: "llm".to_string(),
        publisher: "publisher".to_string(),
        architecture: Some("llama".to_string()),
        format: Some("gguf".to_string()),
        quantization: Some(NativeQuantization {
            name: Some("Q4_K_M".to_string()),
            bits_per_weight: Some(4.0),
        }),
        max_context_length: Some(4096),
        loaded_instances: vec![],
        capabilities: None,
        size_bytes: None,
        params_string: None,
        display_name: None,
        description: None,
        decision_type: None,
        has_vision_adapter: None,
        variants: Vec::new(),
        selected_variant: None,
    }
}

fn loaded_instance(ctx: Option<u64>) -> NativeLoadedInstance {
    NativeLoadedInstance {
        id: "inst-1".to_string(),
        config: Some(NativeLoadedInstanceConfig {
            context_length: ctx,
            flash_attention: None,
            eval_batch_size: None,
            parallel: None,
            offload_kv_cache_to_gpu: None,
        }),
    }
}

/// A loaded instance carrying the full tuning config from /api/v1/models.
fn loaded_instance_full(
    ctx: Option<u64>,
    flash_attention: Option<FlashAttention>,
    eval_batch_size: Option<u64>,
    parallel: Option<u64>,
) -> NativeLoadedInstance {
    NativeLoadedInstance {
        id: "inst-1".to_string(),
        config: Some(NativeLoadedInstanceConfig {
            context_length: ctx,
            flash_attention,
            eval_batch_size,
            parallel,
            offload_kv_cache_to_gpu: None,
        }),
    }
}

fn virt(name: &str, target_id: &str) -> VirtualModelEntry {
    let now = Timestamp::now();
    VirtualModelEntry {
        name: name.to_string(),
        source_model: "src".to_string(),
        target_model_id: target_id.to_string(),
        created_at: now,
        updated_at: now,
        metadata: Default::default(),
    }
}

fn make_native_with_caps(
    key: &str,
    model_type: &str,
    vision: bool,
    tools: bool,
) -> NativeModelData {
    NativeModelData {
        key: key.to_string(),
        model_type: model_type.to_string(),
        publisher: "test".to_string(),
        architecture: Some("llama".to_string()),
        format: Some("gguf".to_string()),
        quantization: Some(NativeQuantization {
            name: Some("Q4_K_M".to_string()),
            bits_per_weight: Some(4.0),
        }),
        max_context_length: Some(4096),
        loaded_instances: vec![],
        capabilities: Some(NativeCapabilities {
            vision: Some(vision),
            trained_for_tool_use: Some(tools),
            reasoning: None,
        }),
        size_bytes: None,
        params_string: None,
        display_name: None,
        description: None,
        decision_type: None,
        has_vision_adapter: None,
        variants: Vec::new(),
        selected_variant: None,
    }
}

/// Build a NativeModelData with NO `capabilities` object, so the proxy must
/// fall back to the id-keyword heuristic for the `thinking` capability.
fn make_native_no_caps(key: &str, model_type: &str) -> NativeModelData {
    let mut n = make_native_with_caps(key, model_type, false, false);
    n.capabilities = None;
    n
}

fn caps(info: &ModelInfo) -> Vec<&'static str> {
    info.determine_capabilities()
}

#[test]
fn llm_without_instruct_in_name_still_gets_chat() {
    let native = make_native_with_caps("qwen3.5-9b-reasoning-distilled", "llm", false, false);
    let info = ModelInfo::from_native_data(&native);
    assert!(
        caps(&info).contains(&"chat"),
        "expected 'chat' but got {:?}",
        caps(&info)
    );
}

#[test]
fn reasoning_model_gets_thinking_capability() {
    // No capabilities object → id-keyword fallback drives `thinking`.
    let native = make_native_no_caps("qwen3.5-9b-opus-reasoning-distilled", "llm");
    let info = ModelInfo::from_native_data(&native);
    assert!(
        caps(&info).contains(&"thinking"),
        "expected 'thinking' but got {:?}",
        caps(&info)
    );
}

#[test]
fn r1_model_gets_thinking_capability() {
    // No capabilities object → id-keyword fallback drives `thinking`.
    let native = make_native_no_caps("deepseek-r1-7b", "llm");
    let info = ModelInfo::from_native_data(&native);
    assert!(
        caps(&info).contains(&"thinking"),
        "expected 'thinking' but got {:?}",
        caps(&info)
    );
}

#[test]
fn vision_llm_gets_vision_capability() {
    let native = make_native_with_caps("qwen3.5-9b-instruct-heretic", "llm", true, false);
    let info = ModelInfo::from_native_data(&native);
    assert!(
        caps(&info).contains(&"vision"),
        "expected 'vision' but got {:?}",
        caps(&info)
    );
}

#[test]
fn reasoning_vision_model_gets_both() {
    // No capabilities object: the `vlm` type guarantees `vision`, while the
    // "qvq" id keyword drives `thinking` via the heuristic fallback.
    let native = make_native_no_caps("qvq-72b-preview", "vlm");
    let info = ModelInfo::from_native_data(&native);
    let c = caps(&info);
    assert!(
        c.contains(&"thinking"),
        "expected 'thinking' but got {:?}",
        c
    );
    assert!(c.contains(&"vision"), "expected 'vision' but got {:?}", c);
}

#[test]
fn non_reasoning_llm_does_not_get_thinking() {
    let native = make_native_with_caps("llama-3-8b-instruct", "llm", false, false);
    let info = ModelInfo::from_native_data(&native);
    assert!(
        !caps(&info).contains(&"thinking"),
        "unexpected 'thinking' in {:?}",
        caps(&info)
    );
}

#[test]
fn falls_back_to_heuristic_when_size_bytes_absent() {
    let info = ModelInfo::from_native_data(&native("llama-7b"));
    assert!(info.calculate_estimated_size() > 0);
    assert_ne!(info.calculate_estimated_size(), 4_200_000_000);
}

#[test]
fn falls_back_to_inferred_params_when_absent() {
    let info = ModelInfo::from_native_data(&native("llama-7b-instruct"));
    assert_eq!(info.parse_parameters().size_string, "7B");
}

#[test]
fn reasoning_capability_promotes_to_thinking_even_without_keyword() {
    let mut native = make_native_with_caps("openai/gpt-oss-20b", "llm", false, true);
    native.capabilities.as_mut().unwrap().reasoning = Some(NativeReasoningCapability {
        allowed_options: vec!["off".into(), "low".into(), "medium".into(), "high".into()],
        default: Some("medium".into()),
    });
    let info = ModelInfo::from_native_data(&native);
    assert!(info.supports_reasoning);
    assert!(
        caps(&info).contains(&"thinking"),
        "expected thinking via capabilities, got {:?}",
        caps(&info)
    );
}

#[test]
fn reasoning_only_off_does_not_promote_thinking() {
    let mut native = make_native_with_caps("plain-model", "llm", false, false);
    native.capabilities.as_mut().unwrap().reasoning = Some(NativeReasoningCapability {
        allowed_options: vec!["off".into()],
        default: Some("off".into()),
    });
    let info = ModelInfo::from_native_data(&native);
    assert!(!info.supports_reasoning);
    assert!(!caps(&info).contains(&"thinking"));
}

// ════════════════════════════════════════════════════════════════════════════
// /api/show `thinking` controls (Thinking schema)
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn show_thinking_maps_backend_reasoning_options() {
    let mut native = make_native_with_caps("openai/gpt-oss-20b", "llm", false, false);
    native.capabilities.as_mut().unwrap().reasoning = Some(NativeReasoningCapability {
        allowed_options: vec!["off".into(), "low".into(), "medium".into(), "high".into()],
        default: Some("medium".into()),
    });
    let info = ModelInfo::from_native_data(&native);
    let thinking = &info.to_show_response(None, false)["thinking"];
    assert_eq!(
        thinking["values"],
        json!([false, true, "low", "medium", "high"]),
        "on/off map to booleans, tier names stay model-defined strings"
    );
    // `default` advertises what the proxy actually does when `think` is unset
    // (reasoning defaults on for thinking models), never the backend's own
    // `reasoning.default` ("medium" here), which the proxy deliberately
    // overrides (docs/reasoning.md).
    assert_eq!(thinking["default"], json!(true));
}

#[test]
fn show_thinking_off_only_reports_false() {
    let mut native = make_native_with_caps("plain-model", "llm", false, false);
    native.capabilities.as_mut().unwrap().reasoning = Some(NativeReasoningCapability {
        allowed_options: vec!["off".into()],
        default: Some("off".into()),
    });
    let info = ModelInfo::from_native_data(&native);
    let thinking = &info.to_show_response(None, false)["thinking"];
    // values:[false] is upstream's "no thinking support" marker
    // (api-docs/ollama/capabilities/thinking.md).
    assert_eq!(thinking["values"], json!([false]));
    assert_eq!(thinking["default"], json!(false));
}

#[test]
fn show_thinking_disabled_only_reports_false() {
    let mut native = make_native_with_caps("plain-model", "llm", false, false);
    native.capabilities.as_mut().unwrap().reasoning = Some(NativeReasoningCapability {
        allowed_options: vec!["disabled".into()],
        default: None,
    });
    let info = ModelInfo::from_native_data(&native);
    assert!(!info.supports_reasoning);
    let thinking = &info.to_show_response(None, false)["thinking"];
    assert_eq!(thinking["values"], json!([false]));
    assert_eq!(thinking["default"], json!(false));
}

#[test]
fn show_thinking_absent_without_reasoning_caps() {
    // No capabilities at all → no thinking metadata (matches Ollama's "models
    // without thinking metadata omit this field").
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    assert!(info.to_show_response(None, false).get("thinking").is_none());

    // Capabilities without a reasoning entry → same omission.
    let native_caps = make_native_with_caps("publisher/model", "llm", false, false);
    let info_caps = ModelInfo::from_native_data(&native_caps);
    assert!(
        info_caps
            .to_show_response(None, false)
            .get("thinking")
            .is_none()
    );
}

#[test]
fn show_thinking_absent_when_reasoning_options_empty() {
    // An empty allowed_options list advertises nothing — emitting values:[]
    // would be a shape upstream defines neither as "no thinking support" nor
    // as metadata, so the object is omitted like any missing metadata.
    let mut native = make_native_with_caps("plain-model", "llm", false, false);
    native.capabilities.as_mut().unwrap().reasoning = Some(NativeReasoningCapability {
        allowed_options: vec![],
        default: None,
    });
    let info = ModelInfo::from_native_data(&native);
    assert!(info.to_show_response(None, false).get("thinking").is_none());
}

// ════════════════════════════════════════════════════════════════════════════
// cannot-disable fallback tier (think:false on a model with no off option)
// ════════════════════════════════════════════════════════════════════════════

fn reasoning_caps(options: &[&str]) -> NativeReasoningCapability {
    NativeReasoningCapability {
        allowed_options: options.iter().map(|s| (*s).to_string()).collect(),
        default: None,
    }
}

#[test]
fn reasoning_disable_fallback_picks_lowest_known_tier() {
    // The lowest KNOWN tier wins regardless of the backend's list order, so
    // "medium" listed first still resolves to "low".
    let caps = reasoning_caps(&["medium", "high", "low"]);
    assert_eq!(caps.reasoning_disable_fallback(), Some("low"));

    let caps = reasoning_caps(&["low", "medium", "high"]);
    assert_eq!(caps.reasoning_disable_fallback(), Some("low"));

    let caps = reasoning_caps(&["high"]);
    assert_eq!(caps.reasoning_disable_fallback(), Some("high"));
}

#[test]
fn reasoning_disable_fallback_keeps_backend_spelling() {
    // Tier match is case-insensitive but the returned value is the backend's
    // own spelling — LM Studio accepts exactly what it advertised.
    let caps = reasoning_caps(&["LOW"]);
    assert_eq!(caps.reasoning_disable_fallback(), Some("LOW"));

    let caps = reasoning_caps(&["Low", "HIGH"]);
    assert_eq!(caps.reasoning_disable_fallback(), Some("Low"));
}

#[test]
fn reasoning_disable_fallback_none_when_off_available() {
    // An off/disabled option means the model CAN disable thinking: "off"
    // stays authoritative, even when a known tier also exists.
    let caps = reasoning_caps(&["off", "low"]);
    assert_eq!(caps.reasoning_disable_fallback(), None);

    let caps = reasoning_caps(&["disabled", "high"]);
    assert_eq!(caps.reasoning_disable_fallback(), None);

    let caps = reasoning_caps(&["off", "on"]);
    assert_eq!(caps.reasoning_disable_fallback(), None);
}

#[test]
fn reasoning_disable_fallback_none_without_known_tier() {
    // Unknown vocabularies are the backend's to decide, never the proxy's to
    // guess — and an empty list names nothing at all.
    let caps = reasoning_caps(&["bogus"]);
    assert_eq!(caps.reasoning_disable_fallback(), None);

    let caps = reasoning_caps(&[]);
    assert_eq!(caps.reasoning_disable_fallback(), None);

    let caps = reasoning_caps(&["on"]);
    assert_eq!(caps.reasoning_disable_fallback(), None);

    let caps = reasoning_caps(&["enabled"]);
    assert_eq!(caps.reasoning_disable_fallback(), None);
}

#[test]
fn reasoning_disable_fallback_none_without_reasoning_metadata() {
    // A model whose backend reported no reasoning entry keeps the client's
    // value; with tiers advertised the same chain resolves to the lowest.
    // This is the exact chain resolve_model_with_context runs on the fetched
    // ModelInfo.
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    assert_eq!(
        info.reasoning_capability
            .as_ref()
            .and_then(NativeReasoningCapability::reasoning_disable_fallback),
        None
    );

    let mut native_caps = make_native_with_caps("publisher/model", "llm", false, false);
    native_caps.capabilities.as_mut().unwrap().reasoning =
        Some(reasoning_caps(&["low", "medium", "high"]));
    let info_caps = ModelInfo::from_native_data(&native_caps);
    assert_eq!(
        info_caps
            .reasoning_capability
            .as_ref()
            .and_then(NativeReasoningCapability::reasoning_disable_fallback),
        Some("low")
    );
}

#[test]
fn show_capabilities_adds_stored_alias_capabilities() {
    // Upstream /api/create `capabilities` adds to the inherited/inferred set
    // without removing from it (openapi 2026-10-01); /api/show reflects the
    // additions the same way.
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let meta = VirtualModelMetadata {
        capabilities: Some(vec!["chat".to_string(), "decision".to_string()]),
        ..VirtualModelMetadata::default()
    };
    let caps = info.to_show_response(Some(&meta), false)["capabilities"].clone();
    assert_eq!(
        caps,
        json!(["completion", "chat", "decision"]),
        "stored additions merge after the inherited set, deduped"
    );
}

#[test]
fn show_capabilities_default_alias_metadata_unchanged() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let meta = VirtualModelMetadata::default();
    assert_eq!(
        info.to_show_response(Some(&meta), false)["capabilities"],
        info.to_show_response(None, false)["capabilities"]
    );
}

#[test]
fn show_thinking_maps_enabled_vocab_and_dedupes() {
    // The newer enabled/disabled vocabulary collapses onto the same booleans.
    let mut native = make_native_with_caps("some-model", "llm", false, false);
    native.capabilities.as_mut().unwrap().reasoning = Some(NativeReasoningCapability {
        allowed_options: vec!["disabled".into(), "enabled".into(), "high".into()],
        default: None,
    });
    let info = ModelInfo::from_native_data(&native);
    let thinking = &info.to_show_response(None, false)["thinking"];
    assert_eq!(thinking["values"], json!([false, true, "high"]));
    assert_eq!(thinking["default"], json!(true));
}

#[test]
fn show_response_surfaces_display_name_and_description() {
    let mut native = make_native_with_caps("publisher/model", "llm", false, false);
    native.display_name = Some("Pretty Model".into());
    native.description = Some("a description".into());
    let info = ModelInfo::from_native_data(&native);
    let show = info.to_show_response(None, false);
    assert_eq!(
        show.get("display_name").and_then(|v| v.as_str()),
        Some("Pretty Model")
    );
    assert_eq!(
        show.get("description").and_then(|v| v.as_str()),
        Some("a description")
    );
}

#[test]
fn show_response_omits_display_fields_when_absent() {
    let native = make_native_with_caps("publisher/model", "llm", false, false);
    let info = ModelInfo::from_native_data(&native);
    let show = info.to_show_response(None, false);
    assert!(show.get("display_name").is_none());
    assert!(show.get("description").is_none());
}

// ════════════════════════════════════════════════════════════════════════════
// ModelInfo::from_native_data — state and field mapping
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn from_native_unloaded_state() {
    let info = ModelInfo::from_native_data(&native("foo"));
    assert!(!info.is_loaded);
    assert_eq!(info.state, "not-loaded");
}

#[test]
fn from_native_loaded_state() {
    let mut n = native("foo");
    n.loaded_instances.push(loaded_instance(None));
    let info = ModelInfo::from_native_data(&n);
    assert!(info.is_loaded);
    assert_eq!(info.state, "loaded");
}

#[test]
fn from_native_ollama_name_appends_latest_when_no_tag() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    assert_eq!(info.ollama_name, "publisher/model:latest");
}

#[test]
fn from_native_ollama_name_preserves_existing_tag() {
    let info = ModelInfo::from_native_data(&native("publisher/model:custom"));
    assert_eq!(info.ollama_name, "publisher/model:custom");
}

#[test]
fn from_native_quantization_falls_back_to_unknown() {
    let mut n = native("foo");
    n.quantization = None;
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(info.quantization, "unknown");
}

#[test]
fn from_native_quantization_uses_name_when_present() {
    let info = ModelInfo::from_native_data(&native("foo"));
    assert_eq!(info.quantization, "Q4_K_M");
}

#[test]
fn from_native_capabilities_vision_tools_reasoning() {
    let mut n = native("foo");
    n.capabilities = Some(NativeCapabilities {
        vision: Some(true),
        trained_for_tool_use: Some(true),
        reasoning: Some(NativeReasoningCapability {
            allowed_options: vec!["off".into(), "high".into()],
            default: Some("high".into()),
        }),
    });
    let info = ModelInfo::from_native_data(&n);
    assert!(info.supports_vision);
    assert!(info.supports_tools);
    assert!(info.supports_reasoning);
}

#[test]
fn from_native_capabilities_default_false_when_absent() {
    let info = ModelInfo::from_native_data(&native("foo"));
    assert!(!info.supports_vision);
    assert!(!info.supports_tools);
    assert!(!info.supports_reasoning);
}

#[test]
fn from_native_context_length_prefers_loaded_instance_config() {
    let mut n = native("foo");
    n.max_context_length = Some(4096);
    n.loaded_instances.push(loaded_instance(Some(8192)));
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(info.context_length, 8192);
    assert_eq!(info.max_context_length, 4096);
}

#[test]
fn from_native_context_length_falls_back_to_max_when_not_loaded() {
    let mut n = native("foo");
    n.max_context_length = Some(4096);
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(info.context_length, 4096);
    assert_eq!(info.max_context_length, 4096);
}

#[test]
fn from_native_context_length_falls_back_to_max_when_instance_has_no_config() {
    let mut n = native("foo");
    n.max_context_length = Some(4096);
    n.loaded_instances.push(NativeLoadedInstance {
        id: "x".into(),
        config: None,
    });
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(info.context_length, 4096);
    assert_eq!(info.max_context_length, 4096);
}

#[test]
fn native_models_accept_null_max_context_length_for_decision_model() {
    // LM Studio's list schema (2026-10-19 refresh) documents `"decision"` as a
    // model type and `max_context_length` as nullable for decision models. A
    // null must not fail the whole list decode.
    let parsed: NativeModelsResponse = serde_json::from_value(json!({
        "models": [{
            "key": "nimble",
            "type": "decision",
            "publisher": "ollama",
            "architecture": null,
            "format": "gguf",
            "quantization": null,
            "max_context_length": null,
            "loaded_instances": [],
            "decision_type": "systemone",
            "has_vision_adapter": true
        }]
    }))
    .expect("decision model with null max_context_length must decode");

    assert_eq!(parsed.models.len(), 1);
    let info = ModelInfo::from_native_data(&parsed.models[0]);
    assert_eq!(info.max_context_length, 0);
    assert_eq!(info.context_length, 0);
}

#[test]
fn decision_model_advertises_decision_not_chat() {
    // Decision models answer System One questions; they are not chat models,
    // so the generic fallback must not label them completion/chat.
    let n = make_native_no_caps("nimble", "decision");
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(caps(&info), vec!["decision"]);
}

#[test]
fn decision_model_without_vision_adapter_has_no_vision_capability() {
    // list.md marks has_vision_adapter optional: absent and `false` both mean
    // no adapter, so only an explicit `true` may add the vision capability.
    let mut n = make_native_no_caps("nimble", "decision");
    n.has_vision_adapter = Some(false);
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(caps(&info), vec!["decision"]);
}

#[test]
fn decision_model_null_max_uses_loaded_instance_context() {
    // load.md documents loading decision models; a loaded instance's config
    // supplies the runtime context while the model max stays unknown (0).
    let mut n = make_native_no_caps("nimble", "decision");
    n.max_context_length = None;
    n.loaded_instances.push(loaded_instance(Some(4096)));
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(info.max_context_length, 0);
    assert_eq!(info.context_length, 4096);
    let show = info.to_show_response(None, false);
    assert_eq!(show["details"]["context_length"], json!(0));
}

#[test]
fn decision_model_fields_appear_only_in_verbose_show() {
    let mut n = make_native_no_caps("nimble", "decision");
    n.decision_type = Some("systemone".to_string());
    n.has_vision_adapter = Some(true);
    let info = ModelInfo::from_native_data(&n);

    let concise = info.to_show_response(None, false);
    assert!(
        concise["model_info"]
            .get("lmstudio.decision_type")
            .is_none(),
        "concise show must not leak backend decision fields; got {concise}"
    );
    assert!(
        concise["model_info"]
            .get("lmstudio.has_vision_adapter")
            .is_none(),
        "concise show must not leak backend decision fields; got {concise}"
    );

    let verbose = info.to_show_response(None, true);
    assert_eq!(
        verbose["model_info"]["lmstudio.decision_type"],
        json!("systemone")
    );
    assert_eq!(
        verbose["model_info"]["lmstudio.has_vision_adapter"],
        json!(true)
    );
}

// ════════════════════════════════════════════════════════════════════════════
// ModelInfo::to_ollama_tags_model
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn tags_model_has_all_spec_keys() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_ollama_tags_model();
    for key in [
        "name",
        "model",
        "size",
        "digest",
        "context_length",
        "max_context_length",
        "details",
    ] {
        assert!(v.get(key).is_some(), "missing key {key} in {v}");
    }
    let details = &v["details"];
    for key in [
        "format",
        "family",
        "families",
        "parameter_size",
        "quantization_level",
        "context_length",
        "max_context_length",
    ] {
        assert!(details.get(key).is_some(), "missing details.{key}");
    }
    assert!(
        details.get("parent_model").is_none(),
        "tags details must not include parent_model"
    );
    assert_eq!(v["context_length"], json!(4096));
    assert_eq!(v["max_context_length"], json!(4096));
    assert_eq!(details["context_length"], json!(4096));
    assert_eq!(details["max_context_length"], json!(4096));
    assert!(
        v["size"].is_u64(),
        "size must serialize as integer, got {}",
        v["size"]
    );
}

#[test]
fn tags_model_digest_is_sha256_shaped() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_ollama_tags_model();
    let digest = v["digest"].as_str().expect("digest must be a string");
    assert_eq!(
        digest.len(),
        64,
        "digest must be 64-char SHA-256 hex, got {digest:?}"
    );
    assert!(
        digest
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_uppercase()),
        "digest must be lowercase hex, got {digest:?}"
    );
}

#[test]
fn ps_model_digest_is_sha256_shaped() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_ollama_ps_model(None);
    let digest = v["digest"].as_str().expect("digest must be a string");
    assert_eq!(
        digest.len(),
        64,
        "ps digest must be 64-char SHA-256 hex, got {digest:?}"
    );
    assert!(
        digest
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_uppercase()),
        "ps digest must be lowercase hex, got {digest:?}"
    );
}

#[test]
fn digest_is_deterministic_for_same_model() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v1 = info.to_ollama_tags_model();
    let v2 = info.to_ollama_tags_model();
    assert_eq!(
        v1["digest"], v2["digest"],
        "digest must be deterministic across calls"
    );
}

#[test]
fn digest_differs_for_distinct_models() {
    let a = ModelInfo::from_native_data(&native("publisher/model-a"));
    let b = ModelInfo::from_native_data(&native("publisher/model-b"));
    let da = a.to_ollama_tags_model()["digest"].clone();
    let db = b.to_ollama_tags_model()["digest"].clone();
    assert_ne!(da, db, "distinct models must produce distinct digests");
}

#[test]
fn tags_model_details_format_mirrors_compatibility_type() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_ollama_tags_model();
    assert_eq!(v["details"]["format"], json!(info.compatibility_type));
    assert_eq!(v["details"]["format"], json!("gguf"));
}

#[test]
fn tags_model_family_and_families_both_use_arch() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_ollama_tags_model();
    assert_eq!(v["details"]["family"], json!("llama"));
    assert_eq!(v["details"]["families"], json!(["llama"]));
}

#[test]
fn tags_entry_omits_modified_at_when_unknown() {
    // LM Studio's model list has no mtime. The proxy must omit `modified_at`
    // rather than fabricate one (real Ollama returns the model file mtime).
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_ollama_tags_model();
    assert!(
        v.get("modified_at").is_none(),
        "tags entry must omit modified_at when no real mtime is available; got {v}"
    );
}

// ════════════════════════════════════════════════════════════════════════════
// ModelInfo::to_ollama_ps_model
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn ps_model_includes_tags_fields_plus_expires_and_vram() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_ollama_ps_model(None);
    for key in [
        "name",
        "model",
        "size",
        "digest",
        "details",
        "expires_at",
        "size_vram",
        "context_length",
    ] {
        assert!(v.get(key).is_some(), "missing key {key}");
    }
    // size_vram mirrors the loaded size (LM Studio gives no GPU/CPU split).
    assert_eq!(v["size_vram"], v["size"]);
    assert_eq!(v["context_length"], json!(info.context_length));
}

#[test]
fn ps_model_expires_at_is_rfc3339_in_future() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_ollama_ps_model(None);
    let s = v["expires_at"].as_str().expect("expires_at must be string");
    let ts: Timestamp = s.parse().expect("must parse as RFC3339");
    assert!(
        ts > Timestamp::now(),
        "expires_at must be in the future, got {s}"
    );
}

// ════════════════════════════════════════════════════════════════════════════
// ModelInfo::to_show_response — additional coverage
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn show_response_has_all_top_level_keys() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_show_response(None, false);
    for key in ["details", "capabilities"] {
        assert!(v.get(key).is_some(), "missing key {key} in show response");
    }
    // not in ShowResponse schema — must be absent
    assert!(
        v.get("digest").is_none(),
        "digest must not appear in show response"
    );
    assert!(
        v.get("size").is_none(),
        "size must not appear in show response"
    );
    // modelfile is not in the schema — must be absent
    assert!(
        v.get("modelfile").is_none(),
        "modelfile must not appear in show response"
    );
    // model_info is always present so Ollama clients can read context_length
    assert!(
        v.get("model_info").is_some(),
        "model_info must always appear in show response"
    );
    // parameters and template are only sourced from virtual aliases; native
    // models have no Modelfile so the proxy must not invent these strings.
    assert!(
        v.get("parameters").is_none(),
        "native show response must omit parameters; got {v}"
    );
    assert!(
        v.get("template").is_none(),
        "native show response must omit template; got {v}"
    );
}

#[test]
fn show_response_modelfile_absent() {
    // modelfile is not listed in ShowResponse schema — must never appear
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_show_response(None, false);
    assert!(
        v.get("modelfile").is_none(),
        "modelfile must not appear in show response"
    );
}

#[test]
fn show_response_model_info_has_general_keys_and_arch_context_length() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_show_response(None, false);
    let mi = &v["model_info"];
    assert_eq!(mi["general.architecture"], json!("llama"));
    // native() quantizes as Q4_K_M; real Ollama maps that to file_type 15
    // (api-docs/ollama/api-reference/show-model-details.md:64,100).
    assert_eq!(mi["general.file_type"], json!(15));
    // quantization_version is a GGUF metadata field the LM Studio record does
    // not expose, so it is omitted rather than fabricated as a constant `2`.
    assert!(
        mi.get("general.quantization_version").is_none(),
        "quantization_version is not derivable and must be omitted; got {mi}"
    );
    assert_eq!(mi["llama.context_length"], json!(4096));
}

#[test]
fn show_response_file_type_maps_known_quant_iq2_m() {
    let mut n = native("foo");
    n.quantization = Some(NativeQuantization {
        name: Some("IQ2_M".to_string()),
        bits_per_weight: Some(2.7),
    });
    let info = ModelInfo::from_native_data(&n);
    let v = info.to_show_response(None, false);
    assert_eq!(v["model_info"]["general.file_type"], json!(29));
}

#[test]
fn show_response_file_type_maps_known_quant_q8_0() {
    let mut n = native("foo");
    n.quantization = Some(NativeQuantization {
        name: Some("Q8_0".to_string()),
        bits_per_weight: Some(8.0),
    });
    let info = ModelInfo::from_native_data(&n);
    let v = info.to_show_response(None, false);
    assert_eq!(v["model_info"]["general.file_type"], json!(7));
}

#[test]
fn show_response_file_type_omitted_for_unknown_quant() {
    let mut n = native("foo");
    n.quantization = Some(NativeQuantization {
        name: Some("Q9_MYSTERY".to_string()),
        bits_per_weight: None,
    });
    let info = ModelInfo::from_native_data(&n);
    let v = info.to_show_response(None, false);
    assert!(
        v["model_info"].get("general.file_type").is_none(),
        "unknown quant must omit general.file_type, got {v}"
    );
}

#[test]
fn show_response_file_type_omitted_when_quantization_absent() {
    let mut n = native("foo");
    n.quantization = None;
    let info = ModelInfo::from_native_data(&n);
    let v = info.to_show_response(None, false);
    assert!(
        v["model_info"].get("general.file_type").is_none(),
        "absent quantization must omit general.file_type, got {v}"
    );
}

#[test]
fn show_response_model_info_has_parameter_count_when_params_known() {
    let mut n = native("foo");
    n.params_string = Some("7B".to_string());
    let info = ModelInfo::from_native_data(&n);
    let v = info.to_show_response(None, false);
    let mi = &v["model_info"];
    assert_eq!(mi["general.parameter_count"], json!(7_000_000_000_u64));
}

#[test]
fn show_response_model_info_omits_parameter_count_when_unknown() {
    let info = ModelInfo::from_native_data(&native("publisher/wholly-unknown-shape"));
    let v = info.to_show_response(None, false);
    assert!(v["model_info"].get("general.parameter_count").is_none());
}

#[test]
fn show_response_capabilities_reflects_flags() {
    let mut n = native("vision-tools");
    n.model_type = "vlm".to_string();
    n.capabilities = Some(NativeCapabilities {
        vision: Some(true),
        trained_for_tool_use: Some(true),
        reasoning: Some(NativeReasoningCapability {
            allowed_options: vec!["high".into()],
            default: Some("high".into()),
        }),
    });
    let info = ModelInfo::from_native_data(&n);
    let v = info.to_show_response(None, false);
    let caps: Vec<&str> = v["capabilities"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap())
        .collect();
    assert!(caps.contains(&"vision"), "{caps:?}");
    assert!(caps.contains(&"tools"), "{caps:?}");
    assert!(caps.contains(&"thinking"), "{caps:?}");
    assert!(caps.contains(&"completion"));
    assert!(caps.contains(&"chat"));
}

#[test]
fn show_response_license_absent_for_base_model() {
    // LM Studio exposes no license data — license must be omitted, not null
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_show_response(None, false);
    assert!(
        v.get("license").is_none(),
        "license must be absent when no license data available"
    );
}

#[test]
fn show_response_license_from_virtual_alias() {
    // virtual alias metadata.license is plumbed through in the handler;
    // confirm VirtualModelMetadata stores the license value correctly.
    use crate::storage::virtual_models::VirtualModelMetadata;
    let meta = VirtualModelMetadata {
        license: Some(json!("Apache 2.0")),
        ..Default::default()
    };
    assert_eq!(meta.license, Some(json!("Apache 2.0")));
}

// ════════════════════════════════════════════════════════════════════════════
// parse_parameters
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn parse_parameters_uses_params_string_when_present() {
    let mut n = native("anything");
    n.params_string = Some("42B".to_string());
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(info.parse_parameters().size_string, "42B");
}

#[test]
fn parse_parameters_id_heuristic_500m_and_half_b() {
    let info = ModelInfo::from_native_data(&native("qwen-0.5b-chat"));
    assert_eq!(info.parse_parameters().size_string, "0.5B");

    let info = ModelInfo::from_native_data(&native("tinyllama-500m"));
    assert_eq!(info.parse_parameters().size_string, "0.5B");
}

#[test]
fn parse_parameters_id_heuristic_1b_excludes_11b() {
    let info = ModelInfo::from_native_data(&native("granite-1b"));
    assert_eq!(info.parse_parameters().size_string, "1B");

    let info = ModelInfo::from_native_data(&native("solar-11b-instruct"));
    assert_ne!(info.parse_parameters().size_string, "1B");
}

#[test]
fn parse_parameters_id_heuristic_common_sizes() {
    assert_eq!(
        ModelInfo::from_native_data(&native("llama-7b"))
            .parse_parameters()
            .size_string,
        "7B"
    );
    assert_eq!(
        ModelInfo::from_native_data(&native("llama-70b"))
            .parse_parameters()
            .size_string,
        "70B"
    );
}

#[test]
fn parse_parameters_unknown_yields_unknown_literal() {
    let info = ModelInfo::from_native_data(&native("mystery/shape"));
    assert_eq!(info.parse_parameters().size_string, "unknown");
}

// ════════════════════════════════════════════════════════════════════════════
// calculate_estimated_size
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn calculate_size_uses_size_bytes_when_present() {
    let mut n = native("anything");
    n.size_bytes = Some(123_456_789);
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(info.calculate_estimated_size(), 123_456_789);
}

#[test]
fn calculate_size_scales_with_quant_for_7b() {
    let n = native("llama-7b");
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(info.calculate_estimated_size(), 3_850_000_000);
}

#[test]
fn calculate_size_scales_with_quant_for_70b_q8() {
    let mut n = native("llama-70b");
    n.quantization = Some(NativeQuantization {
        name: Some("Q8_0".to_string()),
        bits_per_weight: Some(8.0),
    });
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(info.calculate_estimated_size(), 70_000_000_000);
}

#[test]
fn calculate_size_fp16_doubles_base() {
    let mut n = native("llama-7b");
    n.quantization = Some(NativeQuantization {
        name: Some("F16".to_string()),
        bits_per_weight: Some(16.0),
    });
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(info.calculate_estimated_size(), 14_000_000_000);
}

// ════════════════════════════════════════════════════════════════════════════
// determine_capabilities — branches beyond the inline tests already present
// ════════════════════════════════════════════════════════════════════════════

fn caps_of(info: &ModelInfo) -> Vec<String> {
    info.to_show_response(None, false)["capabilities"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

#[test]
fn capabilities_embeddings_type_yields_embedding_only() {
    let mut n = native("text-embed-3");
    n.model_type = "embeddings".to_string();
    let info = ModelInfo::from_native_data(&n);
    let c = caps_of(&info);
    assert_eq!(c, vec!["embedding".to_string()]);
}

#[test]
fn capabilities_embedding_singular_also_yields_embedding() {
    let mut n = native("text-embed-3");
    n.model_type = "embedding".to_string();
    let info = ModelInfo::from_native_data(&n);
    assert_eq!(caps_of(&info), vec!["embedding".to_string()]);
}

#[test]
fn capabilities_vlm_includes_vision_always() {
    let mut n = native("llava-7b");
    n.model_type = "vlm".to_string();
    let info = ModelInfo::from_native_data(&n);
    let c = caps_of(&info);
    assert!(c.contains(&"vision".to_string()), "{c:?}");
    assert!(c.contains(&"completion".to_string()));
    assert!(c.contains(&"chat".to_string()));
}

#[test]
fn capabilities_llm_with_tools_includes_tools() {
    let mut n = native("llama-3-8b");
    n.capabilities = Some(NativeCapabilities {
        vision: Some(false),
        trained_for_tool_use: Some(true),
        reasoning: None,
    });
    let info = ModelInfo::from_native_data(&n);
    let c = caps_of(&info);
    assert!(c.contains(&"tools".to_string()), "{c:?}");
}

#[test]
fn capabilities_unknown_model_type_falls_back_to_chat_completion() {
    let mut n = native("foo");
    n.model_type = "what-is-this".to_string();
    let info = ModelInfo::from_native_data(&n);
    let c = caps_of(&info);
    assert!(c.contains(&"completion".to_string()), "{c:?}");
    assert!(c.contains(&"chat".to_string()), "{c:?}");
}

// ════════════════════════════════════════════════════════════════════════════
// ModelInfo::with_alias_name
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn with_alias_name_replaces_ollama_name_only() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let aliased = info.with_alias_name("my-alias:latest");
    assert_eq!(aliased.ollama_name, "my-alias:latest");
    assert_eq!(aliased.id, info.id);
    assert_eq!(aliased.arch, info.arch);
    assert_eq!(aliased.quantization, info.quantization);
}

// ════════════════════════════════════════════════════════════════════════════
// ModelInfo::merge_with_virtuals
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn merge_with_virtuals_emits_base_models() {
    let base = vec![
        ModelInfo::from_native_data(&native("a/one")),
        ModelInfo::from_native_data(&native("a/two")),
    ];
    let out = ModelInfo::merge_with_virtuals(&base, &[], |m| json!({ "n": m.ollama_name }));
    assert_eq!(out.len(), 2);
    let names: Vec<&str> = out.iter().map(|v| v["n"].as_str().unwrap()).collect();
    assert!(names.contains(&"a/one:latest"));
    assert!(names.contains(&"a/two:latest"));
}

#[test]
fn merge_with_virtuals_appends_known_aliases() {
    let base = vec![
        ModelInfo::from_native_data(&native("a/one")),
        ModelInfo::from_native_data(&native("a/two")),
    ];
    let virtuals = vec![virt("my-alias:latest", "a/one")];
    let out = ModelInfo::merge_with_virtuals(&base, &virtuals, |m| json!({ "n": m.ollama_name }));
    let names: Vec<&str> = out.iter().map(|v| v["n"].as_str().unwrap()).collect();
    assert_eq!(out.len(), 3);
    assert!(names.contains(&"my-alias:latest"), "{names:?}");
    assert!(names.contains(&"a/one:latest"));
    assert!(names.contains(&"a/two:latest"));
}

#[test]
fn merge_with_virtuals_skips_unknown_targets() {
    let base = vec![ModelInfo::from_native_data(&native("a/one"))];
    let virtuals = vec![virt("dangling:latest", "ghost")];
    let out = ModelInfo::merge_with_virtuals(&base, &virtuals, |m| json!({ "n": m.ollama_name }));
    assert_eq!(out.len(), 1);
    assert_eq!(out[0]["n"], "a/one:latest");
}

// ════════════════════════════════════════════════════════════════════════════
// T5 — /api/show no longer fabricates parameters/template; verbose contract;
//       details.context_length is stable across load states.
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn show_response_omits_parameters_and_template_for_native_model() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_show_response(None, false);
    assert!(
        v.get("parameters").is_none(),
        "native model has no Modelfile PARAMETER lines — must be omitted; got {v}"
    );
    assert!(
        v.get("template").is_none(),
        "native model has no Modelfile TEMPLATE — must be omitted; got {v}"
    );
}

#[test]
fn show_response_emits_alias_parameters_and_template_when_provided() {
    use crate::storage::virtual_models::VirtualModelMetadata;
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let meta = VirtualModelMetadata {
        parameters: Some(json!("temperature 0.42")),
        template: Some("<TEMPLATE>".to_string()),
        ..Default::default()
    };
    let v = info.to_show_response(Some(&meta), false);
    assert_eq!(
        v.get("parameters").and_then(|p| p.as_str()),
        Some("temperature 0.42"),
        "alias parameters must surface verbatim; got {v}"
    );
    assert_eq!(
        v.get("template").and_then(|t| t.as_str()),
        Some("<TEMPLATE>"),
        "alias template must surface verbatim; got {v}"
    );
}

#[test]
fn show_response_emits_alias_renderer_and_parser_when_provided() {
    // ShowResponse gained renderer/parser/template_source in the 2026-10-19
    // refresh. The proxy stores renderer/parser on aliases, so it echoes the
    // configured values like `template`; `template_source` has no LM Studio
    // equivalent and is omitted rather than fabricated.
    use crate::storage::virtual_models::VirtualModelMetadata;
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let meta = VirtualModelMetadata {
        renderer: Some("qwen3".to_string()),
        parser: Some("qwen3".to_string()),
        ..Default::default()
    };
    let v = info.to_show_response(Some(&meta), false);
    assert_eq!(
        v.get("renderer").and_then(|r| r.as_str()),
        Some("qwen3"),
        "alias renderer must surface verbatim; got {v}"
    );
    assert_eq!(
        v.get("parser").and_then(|p| p.as_str()),
        Some("qwen3"),
        "alias parser must surface verbatim; got {v}"
    );
    assert!(
        v.get("template_source").is_none(),
        "LM Studio exposes no template source to report; got {v}"
    );
}

#[test]
fn show_response_omits_renderer_and_parser_for_native_model() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_show_response(None, false);
    assert!(v.get("renderer").is_none(), "got {v}");
    assert!(v.get("parser").is_none(), "got {v}");
    assert!(v.get("template_source").is_none(), "got {v}");
}

// ════════════════════════════════════════════════════════════════════════════
// T14 — modified_at must be omitted when LM Studio surfaces no real mtime.
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn show_response_omits_modified_at_when_unknown() {
    // LM Studio's API never exposes a per-model mtime. The proxy must omit
    // `modified_at` rather than insert Timestamp::now() (which falsely advertises
    // freshness) or the epoch (which falsely advertises staleness).
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_show_response(None, false);
    assert!(
        v.get("modified_at").is_none(),
        "show response must omit modified_at when no real mtime is available; got {v}"
    );
}

#[test]
fn show_response_details_context_length_is_stable_across_load_states() {
    // Same max_context_length, different loaded state — details.context_length
    // must equal max_context_length regardless.
    let mut unloaded = native("publisher/model");
    unloaded.max_context_length = Some(262_144);
    let info_unloaded = ModelInfo::from_native_data(&unloaded);
    let v_unloaded = info_unloaded.to_show_response(None, false);

    let mut loaded = native("publisher/model");
    loaded.max_context_length = Some(262_144);
    loaded.loaded_instances.push(loaded_instance(Some(50_000)));
    let info_loaded = ModelInfo::from_native_data(&loaded);
    let v_loaded = info_loaded.to_show_response(None, false);

    assert_eq!(
        v_unloaded["details"]["context_length"],
        json!(262_144_u64),
        "unloaded details.context_length must equal max_context_length"
    );
    assert_eq!(
        v_loaded["details"]["context_length"],
        json!(262_144_u64),
        "loaded details.context_length must still equal max_context_length"
    );
    assert_eq!(
        v_unloaded["details"]["context_length"], v_loaded["details"]["context_length"],
        "details.context_length must not flip with load state"
    );
}

// ════════════════════════════════════════════════════════════════════════════
// Item 11 — `thinking` capability is sourced from the backend capabilities
//           object when present; the id-keyword heuristic only fires when
//           LM Studio returned NO capabilities object.
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn backend_capabilities_drive_thinking_vision_tools() {
    // {vision:true, trained_for_tool_use:true, reasoning.allowed_options:["off","high"]}
    let mut n = native("publisher/model");
    n.capabilities = Some(NativeCapabilities {
        vision: Some(true),
        trained_for_tool_use: Some(true),
        reasoning: Some(NativeReasoningCapability {
            allowed_options: vec!["off".into(), "high".into()],
            default: Some("high".into()),
        }),
    });
    let info = ModelInfo::from_native_data(&n);
    let c = caps(&info);
    assert!(
        c.contains(&"vision"),
        "expected vision via field; got {c:?}"
    );
    assert!(c.contains(&"tools"), "expected tools via field; got {c:?}");
    assert!(
        c.contains(&"thinking"),
        "expected thinking via field; got {c:?}"
    );
}

#[test]
fn backend_capabilities_field_wins_over_id_keyword() {
    // id contains "reasoning" but the present capabilities object only allows
    // "off" → the field is authoritative, so NO thinking capability.
    let mut n = native("some-reasoning-model");
    n.capabilities = Some(NativeCapabilities {
        vision: Some(false),
        trained_for_tool_use: Some(false),
        reasoning: Some(NativeReasoningCapability {
            allowed_options: vec!["off".into()],
            default: Some("off".into()),
        }),
    });
    let info = ModelInfo::from_native_data(&n);
    assert!(info.has_backend_capabilities);
    assert!(!info.supports_reasoning);
    assert!(
        !caps(&info).contains(&"thinking"),
        "field-present model with reasoning=off must not get thinking via keyword; got {:?}",
        caps(&info)
    );
}

#[test]
fn is_thinking_model_skips_keyword_when_backend_capabilities_present() {
    // The pub helper must honour the same gate: capabilities present + no
    // reasoning means not-thinking, regardless of an "r1" id keyword.
    let mut n = native("deepseek-r1-7b");
    n.capabilities = Some(NativeCapabilities {
        vision: Some(false),
        trained_for_tool_use: Some(false),
        reasoning: None,
    });
    let info = ModelInfo::from_native_data(&n);
    assert!(info.has_backend_capabilities);
    assert!(!info.is_thinking_model());
}

#[test]
fn is_thinking_model_uses_keyword_when_no_backend_capabilities() {
    // capabilities absent → fall back to the id-keyword heuristic.
    let info = ModelInfo::from_native_data(&make_native_no_caps("deepseek-r1-7b", "llm"));
    assert!(!info.has_backend_capabilities);
    assert!(info.is_thinking_model());
}

// ════════════════════════════════════════════════════════════════════════════
// Item 12 — null description in native JSON deserializes to None and is omitted
//           (no fabrication).
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn show_response_omits_description_when_native_null() {
    // A native model record with `"description": null` parses to None and must
    // not surface a `description` field in /api/show.
    let raw = json!({
        "key": "publisher/model",
        "type": "llm",
        "publisher": "test",
        "architecture": "llama",
        "format": "gguf",
        "max_context_length": 4096,
        "loaded_instances": [],
        "display_name": "Pretty Model",
        "description": null
    });
    let n: NativeModelData = serde_json::from_value(raw).expect("native parse");
    assert!(
        n.description.is_none(),
        "null description must parse to None"
    );
    let info = ModelInfo::from_native_data(&n);
    let show = info.to_show_response(None, false);
    assert!(
        show.get("description").is_none(),
        "null description must be omitted, not fabricated; got {show}"
    );
    // display_name still surfaces (it was present).
    assert_eq!(
        show.get("display_name").and_then(|v| v.as_str()),
        Some("Pretty Model")
    );
}

// ════════════════════════════════════════════════════════════════════════════
// Item 13 — /api/show verbose model_info surfaces real loaded tuning from the
//           first loaded instance's config; omitted when unloaded/absent.
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn show_verbose_model_info_includes_loaded_tuning() {
    let mut n = native("publisher/model");
    n.loaded_instances.push(loaded_instance_full(
        Some(8192),
        Some(FlashAttention::Enabled),
        Some(512),
        Some(4),
    ));
    let info = ModelInfo::from_native_data(&n);
    let mi = &info.to_show_response(None, true)["model_info"];
    assert_eq!(mi["lmstudio.flash_attention"], json!(true));
    assert_eq!(mi["lmstudio.eval_batch_size"], json!(512));
    assert_eq!(mi["lmstudio.parallel"], json!(4));
    assert_eq!(mi["lmstudio.context_length"], json!(8192));
}

#[test]
fn show_verbose_model_info_omits_tuning_when_unloaded() {
    // No loaded instance → no tuning fields, even under verbose.
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let mi = &info.to_show_response(None, true)["model_info"];
    assert!(mi.get("lmstudio.flash_attention").is_none());
    assert!(mi.get("lmstudio.eval_batch_size").is_none());
    assert!(mi.get("lmstudio.parallel").is_none());
}

#[test]
fn show_verbose_model_info_omits_tuning_field_not_reported() {
    // Loaded, but LM Studio reported only context_length (others absent) →
    // only context_length surfaces, the rest stay omitted (never fabricated).
    let mut n = native("publisher/model");
    n.loaded_instances
        .push(loaded_instance_full(Some(8192), None, None, None));
    let info = ModelInfo::from_native_data(&n);
    let mi = &info.to_show_response(None, true)["model_info"];
    assert!(mi.get("lmstudio.flash_attention").is_none());
    assert!(mi.get("lmstudio.eval_batch_size").is_none());
    assert!(mi.get("lmstudio.parallel").is_none());
    assert_eq!(mi["lmstudio.context_length"], json!(8192));
}

#[test]
fn show_concise_model_info_never_includes_tuning() {
    // Tuning is a verbose-only `lmstudio.*` extension.
    let mut n = native("publisher/model");
    n.loaded_instances.push(loaded_instance_full(
        Some(8192),
        Some(FlashAttention::Enabled),
        Some(512),
        Some(4),
    ));
    let info = ModelInfo::from_native_data(&n);
    let mi = &info.to_show_response(None, false)["model_info"];
    assert!(mi.get("lmstudio.flash_attention").is_none());
    assert!(mi.get("lmstudio.eval_batch_size").is_none());
    assert!(mi.get("lmstudio.parallel").is_none());
}

// ════════════════════════════════════════════════════════════════════════════
// Item 14 — /api/ps details.parent_model = "" (kept out of /api/tags).
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn ps_model_details_include_empty_parent_model() {
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_ollama_ps_model(None);
    assert_eq!(
        v["details"]["parent_model"],
        json!(""),
        "ps details.parent_model must be an empty string; got {v}"
    );
}

#[test]
fn tags_model_still_omits_parent_model_after_ps_change() {
    // The ps-only parent_model injection must not leak into /api/tags.
    let info = ModelInfo::from_native_data(&native("publisher/model"));
    let v = info.to_ollama_tags_model();
    assert!(
        v["details"].get("parent_model").is_none(),
        "tags details must not include parent_model; got {v}"
    );
}

// ─── backend field parsing: variants / selected_variant / offload readback ──

#[test]
fn native_data_parses_variants_and_offload_readback() {
    let raw = serde_json::json!({
        "key": "qwen/qwen3.6-27b",
        "type": "llm",
        "publisher": "qwen",
        "architecture": "qwen3",
        "format": "gguf",
        "quantization": { "name": "Q4_K_M", "bits_per_weight": 4.5 },
        "max_context_length": 262144,
        "variants": ["qwen/qwen3.6-27b@q4_k_m", "qwen/qwen3.6-27b@q8_0"],
        "selected_variant": "qwen/qwen3.6-27b@q4_k_m",
        "loaded_instances": [{
            "id": "inst-1",
            "config": {
                "context_length": 8192,
                "flash_attention": true,
                "offload_kv_cache_to_gpu": true
            }
        }]
    });
    let data: NativeModelData = serde_json::from_value(raw).expect("deserializes");
    assert_eq!(data.variants.len(), 2);
    assert_eq!(
        data.selected_variant.as_deref(),
        Some("qwen/qwen3.6-27b@q4_k_m")
    );

    let info = ModelInfo::from_native_data(&data);
    assert_eq!(info.loaded_offload_kv_cache, Some(true));
    assert_eq!(info.variants, data.variants);
    assert_eq!(info.selected_variant, data.selected_variant);
}

#[test]
fn model_info_surfaces_variants_and_offload_in_verbose_map() {
    let mut data = native("qwen/qwen3.6-27b");
    data.variants = vec!["qwen/qwen3.6-27b@q4_k_m".to_string()];
    data.selected_variant = Some("qwen/qwen3.6-27b@q4_k_m".to_string());
    data.loaded_instances = vec![NativeLoadedInstance {
        id: "inst-1".to_string(),
        config: Some(NativeLoadedInstanceConfig {
            context_length: Some(8192),
            flash_attention: None,
            eval_batch_size: None,
            parallel: None,
            offload_kv_cache_to_gpu: Some(false),
        }),
    }];
    let info = ModelInfo::from_native_data(&data);

    let model_info = info.build_model_info(true);
    assert_eq!(
        model_info["lmstudio.offload_kv_cache_to_gpu"],
        serde_json::json!(false)
    );
    assert_eq!(
        model_info["lmstudio.variants"],
        serde_json::json!(["qwen/qwen3.6-27b@q4_k_m"])
    );
    assert_eq!(
        model_info["lmstudio.selected_variant"],
        serde_json::json!("qwen/qwen3.6-27b@q4_k_m")
    );
}

// ════════════════════════════════════════════════════════════════════════════
// /api/v1/models as llmster 0.1.6-1 serves it (captured 2026-12-20): a loaded
//           instance's config carries "flash_attention": "auto".
// ════════════════════════════════════════════════════════════════════════════

const V1MODELS_LOADED: &str = include_str!("../fixtures/v1models-loaded.json");
const V1MODELS_NOT_LOADED: &str = include_str!("../fixtures/v1models-notloaded.json");

const SMOLLM2: &str = "smollm2-360m-instruct";

/// The loaded capture with its `flash_attention` value swapped for `value`.
fn loaded_capture_with_flash(value: &str) -> String {
    V1MODELS_LOADED.replace(
        r#""flash_attention": "auto""#,
        &format!(r#""flash_attention": {value}"#),
    )
}

fn smollm2_entry(fixture: &str) -> ModelInfo {
    let response: NativeModelsResponse =
        serde_json::from_str(fixture).expect("the capture deserializes");
    let entry = response
        .models
        .iter()
        .find(|m| m.key == SMOLLM2)
        .expect("the capture lists the chat model");
    ModelInfo::from_native_data(entry)
}

#[test]
fn v1models_captures_match_their_captured_bytes() {
    assert_eq!(
        hex::encode(Sha256::digest(V1MODELS_LOADED)),
        "93e22e8d6d5d0fc988b6a688e41d64bb35acecd79f1b6f58496c88f7d8051b10"
    );
    assert_eq!(
        hex::encode(Sha256::digest(V1MODELS_NOT_LOADED)),
        "ccbc24e260f5acf2830f5c1c4d117bc849bc27dae203b8001b643d92f94af941"
    );
}

#[test]
fn v1models_captures_deserialize_loaded_or_not() {
    let loaded: NativeModelsResponse =
        serde_json::from_str(V1MODELS_LOADED).expect("the loaded capture deserializes");
    let not_loaded: NativeModelsResponse =
        serde_json::from_str(V1MODELS_NOT_LOADED).expect("the not-loaded capture deserializes");
    let keys = [
        "text-embedding-nomic-embed-text-v1.5@q4_0",
        SMOLLM2,
        "text-embedding-nomic-embed-text-v1.5@q4_k_m",
    ];
    let loaded_keys: Vec<&str> = loaded.models.iter().map(|m| m.key.as_str()).collect();
    let not_loaded_keys: Vec<&str> = not_loaded.models.iter().map(|m| m.key.as_str()).collect();
    assert_eq!(loaded_keys, keys);
    assert_eq!(not_loaded_keys, keys);
}

#[test]
fn from_native_data_reads_tuning_from_the_loaded_capture() {
    let info = smollm2_entry(V1MODELS_LOADED);
    assert!(info.is_loaded);
    assert_eq!(info.loaded_parallel, Some(4));
    assert_eq!(info.loaded_eval_batch_size, Some(2048));
    assert_eq!(info.loaded_offload_kv_cache, Some(true));
    assert_eq!(info.loaded_flash_attention, Some(FlashAttention::Auto));
}

#[test]
fn from_native_data_reports_no_tuning_for_the_not_loaded_capture() {
    let info = smollm2_entry(V1MODELS_NOT_LOADED);
    assert!(!info.is_loaded);
    assert_eq!(info.loaded_parallel, None);
    assert_eq!(info.loaded_eval_batch_size, None);
    assert_eq!(info.loaded_offload_kv_cache, None);
    assert_eq!(info.loaded_flash_attention, None);
}

#[test]
fn show_verbose_reports_auto_flash_attention_from_the_loaded_capture() {
    let mi = &smollm2_entry(V1MODELS_LOADED).to_show_response(None, true)["model_info"];
    assert_eq!(mi["lmstudio.flash_attention"], json!("auto"));
    assert_eq!(mi["lmstudio.eval_batch_size"], json!(2048));
    assert_eq!(mi["lmstudio.parallel"], json!(4));
}

#[test]
fn show_verbose_keeps_the_wire_value_for_false_and_auto_flash_attention() {
    let cases = [
        (FlashAttention::Disabled, json!(false)),
        (FlashAttention::Auto, json!("auto")),
    ];
    for (state, wire) in cases {
        let mut n = native("publisher/model");
        n.loaded_instances.push(loaded_instance_full(
            Some(8192),
            Some(state),
            Some(2048),
            Some(4),
        ));
        let mi = &ModelInfo::from_native_data(&n).to_show_response(None, true)["model_info"];
        assert_eq!(
            mi["lmstudio.flash_attention"], wire,
            "wire value for {state:?}"
        );
    }
}

#[test]
fn show_verbose_omits_flash_attention_reported_as_null() {
    let info = smollm2_entry(&loaded_capture_with_flash("null"));
    assert_eq!(info.loaded_flash_attention, None);
    let mi = &info.to_show_response(None, true)["model_info"];
    assert!(mi.get("lmstudio.flash_attention").is_none());
    // The rest of the loaded config still surfaces.
    assert_eq!(mi["lmstudio.eval_batch_size"], json!(2048));
}

#[test]
fn flash_attention_decode_maps_the_wire_booleans() {
    let cases = [
        ("true", FlashAttention::Enabled),
        ("false", FlashAttention::Disabled),
    ];
    for (value, state) in cases {
        let info = smollm2_entry(&loaded_capture_with_flash(value));
        assert_eq!(
            info.loaded_flash_attention,
            Some(state),
            "wire value {value}"
        );
    }
}

#[test]
fn flash_attention_decode_refuses_every_other_value_naming_it() {
    let cases = [
        (
            "1",
            "invalid type: integer `1`, expected true, false or \"auto\"",
        ),
        (
            "1.5",
            "invalid type: floating point `1.5`, expected true, false or \"auto\"",
        ),
        ("{}", "invalid type: map, expected true, false or \"auto\""),
        (
            "[true]",
            "invalid type: sequence, expected true, false or \"auto\"",
        ),
        (
            "\"yes\"",
            "invalid value: string \"yes\", expected true, false or \"auto\"",
        ),
        (
            "\"Auto\"",
            "invalid value: string \"Auto\", expected true, false or \"auto\"",
        ),
        (
            "\"true\"",
            "invalid value: string \"true\", expected true, false or \"auto\"",
        ),
    ];
    for (value, cause) in cases {
        let err = serde_json::from_str::<NativeModelsResponse>(&loaded_capture_with_flash(value))
            .expect_err("only true, false and \"auto\" decode");
        assert!(err.to_string().starts_with(cause), "{value}: {err}");
    }
}
