use std::collections::HashMap;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::constants::{
    DEFAULT_LOAD_DURATION_NS, TIMING_EVAL_RATIO, TIMING_PROMPT_RATIO, TOKEN_TO_CHAR_RATIO,
};
use crate::streaming::chunks::resolve_done_reason;

/// Timing information for Ollama responses.
///
/// `prompt_eval_cached_count` is deliberately not modeled: LM Studio reports
/// no cache metric. Upstream Ollama itself omits the key when its runner
/// reports none (`PromptEvalCachedCount *int` with `omitempty`), so every
/// response path omits it rather than fabricating a count.
#[derive(Debug, Clone)]
pub struct TimingInfo {
    pub total_duration: u64,
    pub load_duration: u64,
    pub prompt_eval_count: u64,
    pub prompt_eval_duration: u64,
    pub eval_count: u64,
    pub eval_duration: u64,
}

impl TimingInfo {
    pub fn from_native_stats(
        lm_response: &Value,
        start_time: Instant,
        estimated_input_tokens: u64,
        estimated_output_tokens: u64,
        fallback_load_seconds: Option<f64>,
    ) -> Self {
        let actual_prompt_tokens = lm_response
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|t| t.as_u64());
        let actual_completion_tokens = lm_response
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|t| t.as_u64());

        if let Some(stats) = lm_response.get("stats") {
            // LM Studio publishes two stats shapes:
            //   /api/v0/*       — { generation_time, time_to_first_token, tokens_per_second }
            //   /v1/responses   — { time_to_first_token_seconds, tokens_per_second,
            //                       model_load_time_seconds, input_tokens, total_output_tokens }
            //
            // generation_time (when present) is the post-TTFT eval phase, NOT total.
            // For v1 responses there is no generation_time; derive eval phase from
            // total_output_tokens / tokens_per_second.
            //
            // The endpoints actually called (`/api/v0/*`) emit `time_to_first_token`,
            // so that v0 key is primary; `time_to_first_token_seconds` (the `/v1`
            // shape) is the fallback.
            let time_to_first_token = stats
                .get("time_to_first_token")
                .or_else(|| stats.get("time_to_first_token_seconds"))
                .and_then(|t| t.as_f64())
                .unwrap_or(0.0);

            let tokens_per_second = stats
                .get("tokens_per_second")
                .and_then(|t| t.as_f64())
                .unwrap_or(0.0);

            let stats_prompt_tokens = actual_prompt_tokens
                .or_else(|| stats.get("input_tokens").and_then(|t| t.as_u64()))
                .unwrap_or(estimated_input_tokens);

            let stats_completion_tokens = actual_completion_tokens
                .or_else(|| stats.get("total_output_tokens").and_then(|t| t.as_u64()))
                .unwrap_or(estimated_output_tokens);

            let generation_time = match stats.get("generation_time").and_then(|t| t.as_f64()) {
                Some(g) => g,
                None if tokens_per_second > 0.0 && stats_completion_tokens > 0 => {
                    stats_completion_tokens as f64 / tokens_per_second
                }
                _ => 0.0,
            };

            // An empty `stats: {}` block (a `/v1` passthrough, or any upstream
            // that omits timings) leaves these zeroed. With nothing usable in the
            // block, returning all-1 floors would lie about the real elapsed time
            // — fall back to wall-clock and preserve the load duration signal if
            // `model_load_time_seconds` was reported (or observed on the stream's
            // `model_load.end` event, the caller-supplied fallback).
            let model_load_ns = stats
                .get("model_load_time_seconds")
                .and_then(|t| t.as_f64())
                .or(fallback_load_seconds)
                .map(|s| (s * 1_000_000_000.0) as u64);

            let ttft_ns = (time_to_first_token * 1_000_000_000.0) as u64;
            let generation_time_ns = (generation_time * 1_000_000_000.0) as u64;
            let inference_duration_ns = ttft_ns + generation_time_ns;

            if inference_duration_ns > 0 {
                return Self {
                    // LM Studio's ttft excludes load time, so a REAL load is
                    // added on top (Ollama's total_duration covers the whole
                    // request). The 1ms placeholder is deliberately not added:
                    // total may undershoot load_duration by that floor.
                    total_duration: inference_duration_ns + model_load_ns.unwrap_or(0),
                    load_duration: model_load_ns.unwrap_or(DEFAULT_LOAD_DURATION_NS),
                    prompt_eval_count: stats_prompt_tokens.max(1),
                    prompt_eval_duration: ttft_ns.max(1),
                    eval_count: stats_completion_tokens.max(1),
                    eval_duration: generation_time_ns.max(1),
                };
            }

            let mut fallback = Self::from_legacy_estimation(
                start_time,
                estimated_input_tokens,
                estimated_output_tokens,
                actual_prompt_tokens,
                actual_completion_tokens,
            );
            if let Some(load_ns) = model_load_ns {
                fallback.load_duration = load_ns;
            }
            return fallback;
        }

        Self::from_legacy_estimation(
            start_time,
            estimated_input_tokens,
            estimated_output_tokens,
            actual_prompt_tokens,
            actual_completion_tokens,
        )
    }

    pub fn from_legacy_estimation(
        start_time: Instant,
        input_tokens_estimate: u64,
        output_tokens_estimate: u64,
        actual_prompt_tokens: Option<u64>,
        actual_completion_tokens: Option<u64>,
    ) -> Self {
        let total_duration_ns = start_time.elapsed().as_nanos() as u64;
        Self::from_duration_and_tokens(
            total_duration_ns,
            input_tokens_estimate,
            output_tokens_estimate,
            actual_prompt_tokens,
            actual_completion_tokens,
        )
    }

    pub fn from_stream_chunks(
        duration: Duration,
        prompt_tokens_estimate: u64,
        output_tokens_estimate: u64,
    ) -> Self {
        let total_duration_ns = duration.as_nanos() as u64;
        Self::from_duration_and_tokens(
            total_duration_ns,
            prompt_tokens_estimate.max(1),
            output_tokens_estimate.max(1),
            None,
            None,
        )
    }

    fn from_duration_and_tokens(
        total_duration_ns: u64,
        input_tokens_estimate: u64,
        output_tokens_estimate: u64,
        actual_prompt_tokens: Option<u64>,
        actual_completion_tokens: Option<u64>,
    ) -> Self {
        let final_prompt_tokens = actual_prompt_tokens.unwrap_or(input_tokens_estimate).max(1);
        let final_eval_tokens = actual_completion_tokens
            .unwrap_or(output_tokens_estimate)
            .max(1);

        let prompt_eval_duration_ns =
            if final_prompt_tokens + final_eval_tokens > 0 && total_duration_ns > 1000 {
                (total_duration_ns as f64
                    * (final_prompt_tokens as f64
                        / (final_prompt_tokens + final_eval_tokens) as f64)) as u64
            } else {
                total_duration_ns / TIMING_PROMPT_RATIO
            };

        let eval_duration_ns =
            if final_prompt_tokens + final_eval_tokens > 0 && total_duration_ns > 1000 {
                total_duration_ns - prompt_eval_duration_ns
            } else {
                total_duration_ns / TIMING_EVAL_RATIO
            };

        Self {
            total_duration: total_duration_ns.max(1),
            load_duration: DEFAULT_LOAD_DURATION_NS,
            prompt_eval_count: final_prompt_tokens,
            prompt_eval_duration: prompt_eval_duration_ns.max(1),
            eval_count: final_eval_tokens,
            eval_duration: eval_duration_ns.max(1),
        }
    }
}

pub struct ResponseTransformer;

impl ResponseTransformer {
    pub fn convert_to_ollama_chat(
        lm_response: &Value,
        model_ollama_name: &str,
        message_count_for_estimation: usize,
        start_time: Instant,
    ) -> Value {
        let content = extract_chat_content(lm_response);
        let thinking = extract_reasoning_content(lm_response);

        let timing = TimingInfo::from_native_stats(
            lm_response,
            start_time,
            (message_count_for_estimation * 10).max(1) as u64,
            estimate_token_count(&content),
            None,
        );

        let done_reason = extract_finish_reason(lm_response)
            .filter(|reason| !reason.is_empty())
            .map(resolve_done_reason);
        let mut ollama_message = json!({
            "role": "assistant",
            "content": content
        });

        if let Some(ref thinking_str) = thinking
            && let Some(msg_obj) = ollama_message.as_object_mut()
        {
            msg_obj.insert("thinking".to_string(), json!(thinking_str));
        }

        if let Some(tool_calls) = lm_response
            .get("choices")
            .and_then(|c| c.as_array()?.first())
            .and_then(|choice| choice.get("message")?.get("tool_calls"))
            .and_then(|tc| tc.as_array())
            && !tool_calls.is_empty()
            && let Some(msg_obj) = ollama_message.as_object_mut()
        {
            msg_obj.insert(
                "tool_calls".to_string(),
                convert_tool_calls_to_ollama(tool_calls),
            );
        }

        // Vision is input-only in LM Studio; assistants never generate image tokens.
        // Forward any upstream image data if present, otherwise omit the field entirely
        // (schema says optional, not nullable).
        let upstream_images = lm_response
            .get("choices")
            .and_then(|c| c.as_array()?.first())
            .and_then(|choice| choice.get("message")?.get("images"))
            .and_then(|imgs| imgs.as_array())
            .filter(|imgs| !imgs.is_empty());

        if let Some(imgs) = upstream_images
            && let Some(msg_obj) = ollama_message.as_object_mut()
        {
            msg_obj.insert("images".to_string(), json!(imgs));
        }

        let mut response = json!({
            "model": model_ollama_name,
            "created_at": jiff::Timestamp::now().to_string(),
            "message": ollama_message,
            "done": true,
            "total_duration": timing.total_duration,
            "load_duration": timing.load_duration,
            "prompt_eval_count": timing.prompt_eval_count,
            "prompt_eval_duration": timing.prompt_eval_duration,
            "eval_count": timing.eval_count,
            "eval_duration": timing.eval_duration
        });

        if let Some(reason) = done_reason
            && let Some(obj) = response.as_object_mut()
        {
            obj.insert("done_reason".to_string(), json!(reason));
        }

        insert_logprobs(lm_response, &mut response);

        response
    }

    pub fn convert_to_ollama_generate(
        lm_response: &Value,
        model_ollama_name: &str,
        prompt_for_estimation: &str,
        start_time: Instant,
    ) -> Value {
        let content = Self::extract_completion_content(lm_response);
        // A field-carried trace wins: the text then stays verbatim. Only when
        // the backend reports no reasoning is an inline block split out.
        let (thinking, content) = match extract_completion_thinking(lm_response) {
            Some(thinking) => (Some(thinking), content),
            None => split_leading_think_block(&content),
        };

        let timing = TimingInfo::from_native_stats(
            lm_response,
            start_time,
            estimate_token_count(prompt_for_estimation),
            estimate_token_count(&content),
            None,
        );

        let done_reason = extract_finish_reason(lm_response)
            .filter(|reason| !reason.is_empty())
            .map(resolve_done_reason);
        // `context` is absent from the Ollama OpenAPI schema for GenerateResponse.
        // LM Studio does not expose token IDs anyway, so the field is omitted.
        let mut response_obj = json!({
            "model": model_ollama_name,
            "created_at": jiff::Timestamp::now().to_string(),
            "response": content,
            "done": true,
            "total_duration": timing.total_duration,
            "load_duration": timing.load_duration,
            "prompt_eval_count": timing.prompt_eval_count,
            "prompt_eval_duration": timing.prompt_eval_duration,
            "eval_count": timing.eval_count,
            "eval_duration": timing.eval_duration
        });

        if let Some(obj) = response_obj.as_object_mut() {
            if let Some(reason) = done_reason {
                obj.insert("done_reason".to_string(), json!(reason));
            }
            if let Some(ref t) = thinking {
                obj.insert("thinking".to_string(), json!(t));
            }
        }

        insert_logprobs(lm_response, &mut response_obj);

        response_obj
    }

    pub fn convert_to_ollama_embeddings(
        lm_response: &Value,
        model_ollama_name: &str,
        input: &Value,
        start_time: Instant,
    ) -> Value {
        let embeddings = Self::extract_embeddings(lm_response);

        // Embeddings carry no `usage` in the no-usage case, so when LM Studio omits
        // `usage.prompt_tokens` (which still wins inside `from_native_stats`) fall
        // back to a length-proportional estimate rather than a flat constant.
        let estimated_input_tokens = estimate_embedding_input_tokens(input);
        let estimated_output_tokens = embeddings.len().max(1) as u64;

        let timing = TimingInfo::from_native_stats(
            lm_response,
            start_time,
            estimated_input_tokens,
            estimated_output_tokens,
            None,
        );

        json!({
            "model": model_ollama_name,
            "embeddings": embeddings,
            "total_duration": timing.total_duration,
            "load_duration": timing.load_duration,
            "prompt_eval_count": timing.prompt_eval_count
        })
    }

    fn extract_completion_content(lm_response: &Value) -> String {
        lm_response
            .get("choices")
            .and_then(|c| c.as_array()?.first())
            .and_then(|choice| {
                if let Some(text) = choice.get("text").and_then(|t| t.as_str()) {
                    Some(text.to_string())
                } else {
                    choice
                        .get("message")
                        .and_then(|msg| msg.get("content"))
                        .and_then(|content| content.as_str())
                        .map(|content| content.to_string())
                }
            })
            .unwrap_or_default()
    }

    fn extract_embeddings(lm_response: &Value) -> Vec<Value> {
        lm_response
            .get("data")
            .and_then(|d| d.as_array())
            .map(|data_array| {
                data_array
                    .iter()
                    .filter_map(|item| item.get("embedding"))
                    .map(normalize_embedding)
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// L2-normalize one embedding vector to unit length.
///
/// Ollama documents L2-normalized (unit-length) embeddings
/// (`api-docs/ollama/api/embed.md:17`); LM Studio forwards whatever its embedder
/// emits, so both Ollama embedding endpoints enforce the contract here. Values
/// that are not an array of finite numbers and zero-norm vectors pass through
/// unchanged. Scaling by the largest magnitude keeps the norm of any finite
/// vector from overflowing or underflowing.
fn normalize_embedding(embedding: &Value) -> Value {
    let Some(mut components) = embedding
        .as_array()
        .and_then(|array| {
            array
                .iter()
                .map(Value::as_f64)
                .collect::<Option<Vec<f64>>>()
        })
        .filter(|components| components.iter().all(|value| value.is_finite()))
    else {
        return embedding.clone();
    };

    let max_abs = components
        .iter()
        .fold(0.0_f64, |max, &value| max.max(value.abs()));
    if max_abs <= 0.0 {
        return embedding.clone();
    }

    for component in &mut components {
        *component /= max_abs;
    }
    let norm = components
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    for component in &mut components {
        *component /= norm;
    }

    Value::Array(components.into_iter().map(Value::from).collect())
}

/// Insert `logprobs` into an Ollama response object when the upstream choice carries them.
///
/// Ollama expects `array<Logprob>`; OpenAI wraps the same items in `{content: [...]}`.
/// Extracts `.content` from `choices[0].logprobs` so the shapes align.
fn insert_logprobs(lm_response: &Value, response: &mut Value) {
    if let Some(logprobs) = lm_response
        .get("choices")
        .and_then(|c| c.as_array()?.first())
        .and_then(|choice| choice.get("logprobs"))
        .filter(|lp| !lp.is_null())
        .and_then(|lp| lp.get("content"))
        .filter(|content| !content.is_null())
        && let Some(obj) = response.as_object_mut()
    {
        obj.insert("logprobs".to_string(), logprobs.clone());
    }
}

fn extract_chat_content(lm_response: &Value) -> String {
    lm_response
        .get("choices")
        .and_then(|c| c.as_array()?.first())
        .and_then(|choice| choice.get("message")?.get("content")?.as_str())
        .unwrap_or("")
        .to_string()
}

fn extract_reasoning_content(lm_response: &Value) -> Option<String> {
    let message = lm_response
        .get("choices")
        .and_then(|c| c.as_array()?.first())
        .and_then(|choice| choice.get("message"))?;
    // LM Studio's `/api/v0` chat returns reasoning under `reasoning_content`;
    // `reasoning` is kept as a fallback for the OpenAI-compat `/v1` shape.
    let s = message
        .get("reasoning_content")
        .or_else(|| message.get("reasoning"))
        .and_then(|v| v.as_str())?;
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

fn extract_completion_thinking(lm_response: &Value) -> Option<String> {
    let choice = lm_response
        .get("choices")
        .and_then(|c| c.as_array()?.first())?;
    // `/api/v0/completions` carries reasoning at the choice level; a generate
    // with a system prompt routes through `/api/v0/chat/completions`, which
    // nests it under `message` — try both shapes (mirrors extract_completion_content).
    let s = choice
        .get("reasoning_content")
        .or_else(|| choice.get("reasoning"))
        .or_else(|| choice.get("thinking"))
        .or_else(|| {
            choice
                .get("message")
                .and_then(|m| m.get("reasoning_content"))
        })
        .or_else(|| choice.get("message").and_then(|m| m.get("reasoning")))
        .or_else(|| choice.get("message").and_then(|m| m.get("thinking")))
        .and_then(|v| v.as_str())?;
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

/// Split a `<think>...</think>` block that opens the completion text into its
/// trace and the remaining answer.
///
/// The split is start-anchored: leading whitespace before `<think>` is
/// tolerated, but a tag after other content is content. An opening tag with no
/// closing tag leaves the text untouched. The trace keeps its exact bytes; the
/// whitespace after the closing tag is separator, so it is trimmed.
fn split_leading_think_block(content: &str) -> (Option<String>, String) {
    let Some(rest) = content.trim_start().strip_prefix("<think>") else {
        return (None, content.to_string());
    };
    let Some(end) = rest.find("</think>") else {
        return (None, content.to_string());
    };
    let trace = &rest[..end];
    let thinking = (!trace.is_empty()).then(|| trace.to_string());
    (
        thinking,
        rest[end + "</think>".len()..].trim_start().to_string(),
    )
}

pub fn estimate_token_count(text: &str) -> u64 {
    if text.is_empty() {
        return 0;
    }
    estimate_tokens_from_bytes(text.len())
}

/// Length-proportional token estimate from an accumulated byte count, for
/// streaming paths that never hold the full text in one buffer. Multi-byte
/// text over-estimates (same convention as `estimate_token_count`).
pub fn estimate_tokens_from_bytes(byte_len: usize) -> u64 {
    ((byte_len as f64) * TOKEN_TO_CHAR_RATIO).ceil() as u64
}

/// Length-proportional token estimate for an embedding `input`.
///
/// A `String` is `chars / 4` (a rough char-per-token heuristic); an array sums
/// the estimate of each element so a longer batch yields a larger count. Always
/// at least 1 so the count stays monotonic in size and never reports zero tokens.
fn estimate_embedding_input_tokens(input: &Value) -> u64 {
    match input {
        Value::String(s) => (s.chars().count() as u64 / 4).max(1),
        Value::Array(items) => items
            .iter()
            .map(estimate_embedding_input_tokens)
            .sum::<u64>()
            .max(1),
        _ => 1,
    }
}

pub fn extract_finish_reason(lm_response: &Value) -> Option<&str> {
    lm_response
        .get("choices")
        .and_then(|c| c.as_array()?.first())
        .and_then(|choice| choice.get("finish_reason"))
        .and_then(|reason| reason.as_str())
}

/// Convert an OpenAI-format `tool_calls` array to the Ollama format.
///
/// OpenAI represents each tool call as:
/// ```json
/// {"index": 0, "id": "call_abc", "type": "function", "function": {"name": "fn", "arguments": "{\"k\":\"v\"}"}}
/// ```
/// where `arguments` is a **JSON string**.
///
/// Ollama expects:
/// ```json
/// {"function": {"name": "fn", "arguments": {"k": "v"}}}
/// ```
/// where `arguments` is a **JSON object** and the `id`/`type`/`index` wrapper
/// fields are absent (`api-docs/ollama/api/chat.md` ToolCall schema; parallel
/// same-name calls correlate by array order, not index).
pub fn convert_tool_calls_to_ollama(tool_calls: &[Value]) -> Value {
    let converted: Vec<Value> = tool_calls
        .iter()
        .map(|tc| {
            let name = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .unwrap_or("");

            let raw_args = tc
                .get("function")
                .and_then(|f| f.get("arguments"))
                .cloned()
                .unwrap_or(Value::Object(serde_json::Map::new()));

            // OpenAI serialises arguments as a JSON string; parse it back into an object.
            let arguments = match raw_args {
                Value::String(ref s) => {
                    serde_json::from_str(s).unwrap_or(Value::Object(serde_json::Map::new()))
                }
                other => other,
            };

            json!({
                "function": {
                    "name": name,
                    "arguments": arguments
                }
            })
        })
        .collect();

    json!(converted)
}

/// Resolve the OpenAI `tool_call_id` for an assistant tool_call at array `position`:
/// an explicit `id`, else a positional `call_<position>`. Shared by the assistant-side
/// synthesis and the tool-result correlation so both sides agree on the same id even for
/// a bare client echo (no `id`), which otherwise leaves the result's `tool_call_id` null.
fn tool_call_id_for(tc: &Value, position: usize) -> String {
    tc.get("id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("call_{position}"))
}

/// Convert a single Ollama-shaped message to OpenAI shape for forwarding to LM Studio.
///
/// Handles two multi-turn shapes that Ollama and OpenAI represent differently:
///
/// - `role:"tool"` — Ollama uses `tool_name`; OpenAI requires `name` and `tool_call_id`.
///   We walk prior assistant messages to the most recent turn carrying a matching call
///   and take its Nth same-named entry (`consumed` counts how many the current turn has
///   already claimed) so parallel calls to one function don't collapse onto the first id.
///   The id is that call's own `id` or a positional `call_<position>`; with no match at
///   all we log a debug message and omit `tool_call_id`.
///
/// - `role:"assistant"` with `tool_calls` — Ollama uses object `arguments`; OpenAI
///   requires a JSON string. We also add the `id` and `type` fields required by OpenAI
///   if they are absent, synthesizing a stable id from the call position.
fn normalize_message(msg: &Value, prior: &[Value], consumed: &mut HashMap<String, usize>) -> Value {
    let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");

    match role {
        "tool" => {
            let tool_name = msg.get("tool_name").and_then(|v| v.as_str()).unwrap_or("");
            let content = msg
                .get("content")
                .cloned()
                .unwrap_or(Value::String(String::new()));

            // Correlate this result with the Nth prior same-named call so parallel calls
            // to one function don't collapse onto the first id. `consumed` tracks how many
            // same-named results the current assistant turn has already claimed; we skip
            // that many name-matches. Walk prior messages in reverse to the most recent
            // assistant turn that carries a matching call.
            let skip = consumed.get(tool_name).copied().unwrap_or(0);
            let tool_call_id = prior.iter().rev().find_map(|m| {
                let r = m.get("role").and_then(|v| v.as_str())?;
                if !r.eq_ignore_ascii_case("assistant") {
                    return None;
                }
                let calls = m.get("tool_calls").and_then(|v| v.as_array())?;
                calls
                    .iter()
                    .enumerate()
                    .filter(|(_, tc)| {
                        tc.get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|n| n.as_str())
                            == Some(tool_name)
                    })
                    .nth(skip)
                    .map(|(position, tc)| tool_call_id_for(tc, position))
            });
            *consumed.entry(tool_name.to_string()).or_insert(0) += 1;

            if tool_call_id.is_none() {
                log::debug!(
                    "normalize_message: no tool_call_id found for tool_name={tool_name}; \
                     omitting tool_call_id (some LM Studio behaviour may be limited)"
                );
            }

            let mut out = serde_json::Map::with_capacity(4);
            out.insert("role".into(), Value::String("tool".into()));
            out.insert("name".into(), Value::String(tool_name.into()));
            out.insert("content".into(), content);
            if let Some(id) = tool_call_id {
                out.insert("tool_call_id".into(), Value::String(id));
            }
            Value::Object(out)
        }

        "assistant" => {
            let tool_calls = msg.get("tool_calls").and_then(|v| v.as_array());
            if let Some(calls) = tool_calls {
                // Convert Ollama-shaped tool_calls to OpenAI shape.
                let converted: Vec<Value> = calls
                    .iter()
                    .enumerate()
                    .map(|(idx, tc)| {
                        let id = tool_call_id_for(tc, idx);

                        let name = tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|n| n.as_str())
                            .unwrap_or("");

                        let raw_args = tc
                            .get("function")
                            .and_then(|f| f.get("arguments"))
                            .cloned()
                            .unwrap_or(Value::Object(serde_json::Map::new()));

                        // OpenAI requires arguments as a JSON string.
                        let arguments_str = match &raw_args {
                            Value::String(s) => s.clone(),
                            other => {
                                serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string())
                            }
                        };

                        json!({
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": arguments_str
                            }
                        })
                    })
                    .collect();

                let mut out = serde_json::Map::new();
                out.insert("role".into(), Value::String("assistant".into()));
                if let Some(c) = msg.get("content") {
                    out.insert("content".into(), c.clone());
                }
                out.insert("tool_calls".into(), Value::Array(converted));
                // Forward thinking if present (LM Studio accepts it).
                if let Some(t) = msg.get("thinking") {
                    out.insert("thinking".into(), t.clone());
                }
                Value::Object(out)
            } else {
                msg.clone()
            }
        }

        _ => msg.clone(),
    }
}

pub fn normalize_chat_messages(messages: &[Value], system_prompt: Option<&str>) -> Value {
    // Per-tool_name count of results already correlated within the current tool-call
    // group. Reset only when an assistant message actually starts a new group (carries
    // a non-empty tool_calls), because Ollama correlates parallel calls per turn: the
    // Nth same-named result maps to the Nth same-named call of THAT turn. A no-tool_calls
    // assistant message must not reset mid-group.
    let mut consumed: HashMap<String, usize> = HashMap::new();
    let mut normalized: Vec<Value> = Vec::with_capacity(messages.len());
    for (i, msg) in messages.iter().enumerate() {
        let starts_tool_call_group = msg
            .get("role")
            .and_then(|r| r.as_str())
            .is_some_and(|r| r.eq_ignore_ascii_case("assistant"))
            && msg
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .is_some_and(|calls| !calls.is_empty());
        if starts_tool_call_group {
            consumed.clear();
        }
        normalized.push(normalize_message(msg, &messages[..i], &mut consumed));
    }

    if let Some(system_text) = system_prompt {
        let already_has_system = normalized.iter().any(|message| {
            message
                .get("role")
                .and_then(|role| role.as_str())
                .map(|role| role.eq_ignore_ascii_case("system"))
                .unwrap_or(false)
        });

        if already_has_system {
            Value::Array(normalized)
        } else {
            let mut combined = Vec::with_capacity(normalized.len() + 1);
            combined.push(json!({
                "role": "system",
                "content": system_text,
            }));
            combined.extend(normalized);
            Value::Array(combined)
        }
    } else {
        Value::Array(normalized)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/lmstudio_response.rs"]
mod tests;
