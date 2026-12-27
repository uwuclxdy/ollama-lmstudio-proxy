// Integration tests for /v1/* OpenAI-compat passthrough.
//
// The proxy forwards every /v1/* request verbatim to the LM Studio backend and
// returns the response unchanged. These tests assert that the forwarding is
// truly transparent: method, path, body, and response headers all round-trip
// without modification.

use serde_json::json;
use wiremock::matchers::{body_partial_json, header, method, path};
use wiremock::{Mock, ResponseTemplate};

use crate::common::{spawn_proxy, spawn_proxy_against_backend};

/// Mount a GET /api/v1/models stub returning a single model whose key contains `model_key`.
async fn mount_native_models(p: &crate::common::TestProxy, model_key: &str) {
    mount_native_models_for(p, &[model_key]).await;
}

/// Mount a GET /api/v1/models stub listing one key per entry.
async fn mount_native_models_for(p: &crate::common::TestProxy, model_keys: &[&str]) {
    let models: Vec<serde_json::Value> = model_keys
        .iter()
        .map(|model_key| {
            json!({"key": model_key, "type": "llm", "publisher": "meta",
                   "architecture": "llama", "format": "gguf",
                   "quantization": {"name": "Q4_K_M", "bits_per_weight": 4.5},
                   "max_context_length": 8192, "loaded_instances": [],
                   "capabilities": {"vision": false, "trained_for_tool_use": false}})
        })
        .collect();
    Mock::given(method("GET"))
        .and(path("/api/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "models": models })))
        .mount(&p.mock)
        .await;
}

// ── GET /v1/models ────────────────────────────────────────────────────────────

#[tokio::test]
async fn openai_models_list_forwarded() {
    let p = spawn_proxy().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-lmstudio-backend", "yes")
                .set_body_json(json!({
                    "object": "list",
                    "data": [
                        { "id": "lmstudio-community/meta-llama-3.1-8b", "object": "model" }
                    ]
                })),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .get(p.url("/v1/models"))
        .send()
        .await
        .expect("GET /v1/models");

    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers().get("x-lmstudio-backend").unwrap(),
        "yes",
        "custom response header must pass through"
    );
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(body["object"], "list");
}

#[tokio::test]
async fn openai_models_list_backend_error_propagated() {
    let p = spawn_proxy().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(503).set_body_string("service unavailable"))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .get(p.url("/v1/models"))
        .send()
        .await
        .expect("GET /v1/models 503");

    assert_eq!(resp.status(), 503);
}

// ── POST /v1/chat/completions (non-streaming) ─────────────────────────────────

#[tokio::test]
async fn openai_chat_completions_non_streaming_forwarded() {
    let p = spawn_proxy().await;
    mount_native_models(&p, "lmstudio-community/meta-llama-3.1-8b").await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({
            "model": "lmstudio-community/meta-llama-3.1-8b",
            "messages": [{ "role": "user", "content": "Hello" }]
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-lmstudio-request-id", "req-abc")
                .set_body_json(json!({
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "choices": [{ "message": { "role": "assistant", "content": "Hi!" } }]
                })),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/chat/completions"))
        .json(&json!({
            "model": "lmstudio-community/meta-llama-3.1-8b",
            "messages": [{ "role": "user", "content": "Hello" }],
            "stream": false
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions");

    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers().get("x-lmstudio-request-id").unwrap(),
        "req-abc"
    );
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(body["object"], "chat.completion");
}

#[tokio::test]
async fn openai_chat_completions_backend_error_propagated() {
    let p = spawn_proxy().await;
    mount_native_models(&p, "missing").await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "error": { "message": "model not found", "type": "invalid_request_error" }
        })))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/chat/completions"))
        .json(&json!({ "model": "missing", "messages": [] }))
        .send()
        .await
        .expect("POST /v1/chat/completions 400");

    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(body["error"]["type"], "invalid_request_error");
}

// ── POST /v1/chat/completions (streaming SSE) ─────────────────────────────────

#[tokio::test]
async fn openai_chat_completions_streaming_bytes_roundtrip() {
    let p = spawn_proxy().await;
    mount_native_models(&p, "lmstudio-community/meta-llama-3.1-8b").await;

    let sse_payload = concat!(
        "data: {\"id\":\"chatcmpl-2\",\"object\":\"chat.completion.chunk\",",
        "\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n",
        "data: [DONE]\n\n"
    );

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({ "stream": true })))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse_payload.as_bytes(), "text/event-stream"),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/chat/completions"))
        .json(&json!({
            "model": "lmstudio-community/meta-llama-3.1-8b",
            "messages": [{ "role": "user", "content": "Hello" }],
            "stream": true
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions streaming");

    assert_eq!(resp.status(), 200);
    let bytes = resp.bytes().await.expect("bytes");
    assert_eq!(bytes.as_ref(), sse_payload.as_bytes());
}

// ── POST /v1/completions (non-streaming) ──────────────────────────────────────

#[tokio::test]
async fn openai_completions_non_streaming_forwarded() {
    let p = spawn_proxy().await;
    mount_native_models(&p, "lmstudio-community/meta-llama-3.1-8b").await;

    Mock::given(method("POST"))
        .and(path("/v1/completions"))
        .and(body_partial_json(json!({
            "model": "lmstudio-community/meta-llama-3.1-8b",
            "prompt": "Once upon a time"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-1",
            "object": "text_completion",
            "choices": [{ "text": " there was a fox." }]
        })))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/completions"))
        .json(&json!({
            "model": "lmstudio-community/meta-llama-3.1-8b",
            "prompt": "Once upon a time"
        }))
        .send()
        .await
        .expect("POST /v1/completions");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(body["object"], "text_completion");
}

// ── POST /v1/completions (streaming SSE) ──────────────────────────────────────

#[tokio::test]
async fn openai_completions_streaming_bytes_roundtrip() {
    let p = spawn_proxy().await;
    mount_native_models(&p, "lmstudio-community/meta-llama-3.1-8b").await;

    let sse_payload = concat!(
        "data: {\"id\":\"cmpl-2\",\"object\":\"text_completion.chunk\",",
        "\"choices\":[{\"text\":\"fox\"}]}\n\n",
        "data: [DONE]\n\n"
    );

    Mock::given(method("POST"))
        .and(path("/v1/completions"))
        .and(body_partial_json(json!({ "stream": true })))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse_payload.as_bytes(), "text/event-stream"),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/completions"))
        .json(&json!({
            "model": "lmstudio-community/meta-llama-3.1-8b",
            "prompt": "Once upon",
            "stream": true
        }))
        .send()
        .await
        .expect("POST /v1/completions streaming");

    assert_eq!(resp.status(), 200);
    let bytes = resp.bytes().await.expect("bytes");
    assert_eq!(bytes.as_ref(), sse_payload.as_bytes());
}

// ── POST /v1/embeddings ───────────────────────────────────────────────────────

#[tokio::test]
async fn openai_embeddings_forwarded() {
    let p = spawn_proxy().await;
    mount_native_models(&p, "text-embedding-nomic-embed-text-v1.5").await;

    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .and(body_partial_json(json!({
            "model": "text-embedding-nomic-embed-text-v1.5",
            "input": ["hello world"]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [{ "object": "embedding", "index": 0, "embedding": [3, 4] }],
            "model": "text-embedding-nomic-embed-text-v1.5"
        })))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/embeddings"))
        .json(&json!({
            "model": "text-embedding-nomic-embed-text-v1.5",
            "input": ["hello world"]
        }))
        .send()
        .await
        .expect("POST /v1/embeddings");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"][0]["object"], "embedding");
    assert_eq!(
        body["data"][0]["embedding"],
        json!([3, 4]),
        "/v1/embeddings passthrough must stay raw, not L2-normalized"
    );
}

#[tokio::test]
async fn openai_embeddings_backend_error_propagated() {
    let p = spawn_proxy().await;
    mount_native_models(&p, "nomic").await;

    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(ResponseTemplate::new(422).set_body_json(json!({
            "error": { "message": "invalid input", "type": "invalid_request_error" }
        })))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/embeddings"))
        .json(&json!({ "model": "nomic", "input": [] }))
        .send()
        .await
        .expect("POST /v1/embeddings 422");

    assert_eq!(resp.status(), 422);
}

// ── POST /v1/messages (Anthropic-compat passthrough) ─────────────────────────

#[tokio::test]
async fn anthropic_messages_model_remapped_and_forwarded() {
    let p = spawn_proxy().await;
    // LM Studio key is the full publisher/name form; client sends a short Ollama-style name.
    mount_native_models(&p, "ibm/granite-4-micro").await;

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_partial_json(json!({
            "model": "ibm/granite-4-micro",
            "messages": [{ "role": "user", "content": "Hello" }],
            "output_config": { "effort": "high" }
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-request-id", "msg-001")
                .set_body_json(json!({
                    "id": "msg_001",
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "text", "text": "Hi there!" }],
                    "model": "ibm/granite-4-micro",
                    "stop_reason": "end_turn",
                    "usage": { "input_tokens": 5, "output_tokens": 3 }
                })),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    // Client uses a short Ollama-style name; proxy must resolve and remap it.
    let resp = p
        .client
        .post(p.url("/v1/messages"))
        .json(&json!({
            "model": "granite-4-micro",
            "max_tokens": 256,
            "messages": [{ "role": "user", "content": "Hello" }],
            "output_config": { "effort": "high" }
        }))
        .send()
        .await
        .expect("POST /v1/messages");

    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers().get("x-request-id").unwrap(), "msg-001");
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(body["type"], "message");
    assert_eq!(body["role"], "assistant");
}

#[tokio::test]
async fn anthropic_messages_backend_error_propagated() {
    let p = spawn_proxy().await;
    mount_native_models(&p, "ibm/granite-4-micro").await;

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "type": "error",
            "error": { "type": "invalid_request_error", "message": "missing max_tokens" }
        })))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/messages"))
        .json(&json!({ "model": "granite-4-micro", "messages": [] }))
        .send()
        .await
        .expect("POST /v1/messages 400");

    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(body["error"]["type"], "invalid_request_error");
}

const ANTHROPIC_MODEL_KEY: &str = "ibm/granite-4-micro";

fn anthropic_message_response(
    model: &str,
    stop_reason: &str,
    usage: Option<serde_json::Value>,
) -> serde_json::Value {
    let mut body = json!({
        "id": "msg_anthropic",
        "type": "message",
        "role": "assistant",
        "content": [{ "type": "text", "text": "partial" }],
        "model": model,
        "stop_reason": stop_reason
    });
    if let Some(usage) = usage {
        body.as_object_mut()
            .expect("message response object")
            .insert("usage".to_string(), usage);
    }
    body
}

fn anthropic_stream_events(output_tokens: u64) -> Vec<(String, serde_json::Value)> {
    vec![
        (
            "message_start".to_string(),
            json!({
                "type": "message_start",
                "message": {
                    "id": "msg_stream",
                    "type": "message",
                    "role": "assistant",
                    "model": ANTHROPIC_MODEL_KEY,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": { "input_tokens": 4000, "output_tokens": 1 }
                }
            }),
        ),
        (
            "content_block_start".to_string(),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" }
            }),
        ),
        (
            "content_block_delta".to_string(),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "text_delta", "text": "partial" }
            }),
        ),
        (
            "content_block_stop".to_string(),
            json!({ "type": "content_block_stop", "index": 0 }),
        ),
        (
            "message_delta".to_string(),
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": "max_tokens", "stop_sequence": null },
                "usage": { "input_tokens": 4000, "output_tokens": output_tokens }
            }),
        ),
        (
            "message_stop".to_string(),
            json!({ "type": "message_stop" }),
        ),
    ]
}

fn render_anthropic_stream(events: &[(String, serde_json::Value)]) -> Vec<u8> {
    use std::fmt::Write as _;
    let mut out = String::new();
    for (event, data) in events {
        write!(out, "event: {event}\ndata: {data}\n\n").expect("writing to a String cannot fail");
    }
    out.into_bytes()
}

fn split_sse_frames(stream: &[u8]) -> Vec<Vec<u8>> {
    let mut frames = Vec::new();
    let mut start = 0;
    while let Some(rel) = stream[start..].windows(2).position(|pair| pair == b"\n\n") {
        let end = start + rel + 2;
        frames.push(stream[start..end].to_vec());
        start = end;
    }
    if start < stream.len() {
        frames.push(stream[start..].to_vec());
    }
    frames
}

fn sse_event_name(frame: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(frame).ok()?;
    text.lines()
        .find_map(|line| line.strip_prefix("event: ").map(str::to_string))
}

fn sse_data_json(frame: &[u8]) -> serde_json::Value {
    let text = std::str::from_utf8(frame).expect("utf8 frame");
    let data = text
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("frame carries a data line");
    serde_json::from_str(data).expect("frame data is JSON")
}

fn assert_anthropic_stream_rewrote_message_delta(stub_stream: &[u8], proxy_stream: &[u8]) {
    let stub_frames = split_sse_frames(stub_stream);
    let proxy_frames = split_sse_frames(proxy_stream);
    assert_eq!(
        proxy_frames.len(),
        stub_frames.len(),
        "no SSE frame may be added or dropped"
    );

    let mut seen_message_delta = false;
    let mut seen_message_stop = false;
    for (stub_frame, proxy_frame) in stub_frames.iter().zip(&proxy_frames) {
        match sse_event_name(stub_frame).as_deref() {
            Some("message_delta") => {
                seen_message_delta = true;
                assert_eq!(
                    sse_event_name(proxy_frame).as_deref(),
                    Some("message_delta")
                );
                assert_eq!(
                    sse_data_json(proxy_frame),
                    json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": "model_context_window_exceeded",
                            "stop_sequence": null
                        },
                        "usage": { "input_tokens": 4000, "output_tokens": 96 }
                    }),
                    "only delta.stop_reason changes"
                );
            }
            Some("message_stop") => {
                seen_message_stop = true;
                assert_eq!(proxy_frame, stub_frame, "message_stop passes byte-for-byte");
            }
            _ => assert_eq!(
                proxy_frame, stub_frame,
                "every other SSE event passes byte-for-byte"
            ),
        }
    }
    assert!(
        seen_message_delta,
        "the stream must carry its message_delta event"
    );
    assert!(seen_message_stop, "message_stop must be present");
}

#[tokio::test]
async fn route_anthropic_messages_non_stream_context_window_stop_maps_to_model_context_window_exceeded()
 {
    let p = spawn_proxy().await;
    mount_native_models(&p, ANTHROPIC_MODEL_KEY).await;

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-request-id", "msg-ctx")
                .set_body_json(anthropic_message_response(
                    ANTHROPIC_MODEL_KEY,
                    "max_tokens",
                    Some(json!({ "input_tokens": 4000, "output_tokens": 96 })),
                )),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/messages?beta=true"))
        .json(&json!({
            "model": ANTHROPIC_MODEL_KEY,
            "max_tokens": 256,
            "messages": [{ "role": "user", "content": "Hello" }]
        }))
        .send()
        .await
        .expect("POST /v1/messages");

    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers().get("x-request-id").unwrap(), "msg-ctx");
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(
        body,
        json!({
            "id": "msg_anthropic",
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "text", "text": "partial" }],
            "model": ANTHROPIC_MODEL_KEY,
            "stop_reason": "model_context_window_exceeded",
            "usage": { "input_tokens": 4000, "output_tokens": 96 }
        }),
        "the context-window stop maps and every other field survives"
    );
}

#[tokio::test]
async fn route_anthropic_messages_non_stream_requested_limit_keeps_max_tokens() {
    for output_tokens in [256u64, 300] {
        let p = spawn_proxy().await;
        mount_native_models(&p, ANTHROPIC_MODEL_KEY).await;

        let backend_bytes = serde_json::to_vec(&anthropic_message_response(
            ANTHROPIC_MODEL_KEY,
            "max_tokens",
            Some(json!({ "input_tokens": 4000, "output_tokens": output_tokens })),
        ))
        .expect("serialize stub body");

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(backend_bytes.clone(), "application/json"),
            )
            .expect(1)
            .mount(&p.mock)
            .await;

        let resp = p
            .client
            .post(p.url("/v1/messages"))
            .json(&json!({
                "model": ANTHROPIC_MODEL_KEY,
                "max_tokens": 256,
                "messages": [{ "role": "user", "content": "Hello" }]
            }))
            .send()
            .await
            .expect("POST /v1/messages");

        assert_eq!(resp.status(), 200);
        let body = resp.bytes().await.expect("response bytes");
        assert_eq!(
            body.as_ref(),
            backend_bytes.as_slice(),
            "output_tokens {output_tokens} at or above max_tokens 256 keeps the backend bytes"
        );
    }
}

#[tokio::test]
async fn route_anthropic_messages_non_stream_other_stop_reasons_unchanged() {
    let p = spawn_proxy().await;
    let cases = [
        ("ibm/stop-end-turn", "end_turn"),
        ("ibm/stop-sequence", "stop_sequence"),
        ("ibm/stop-tool-use", "tool_use"),
        ("ibm/stop-context-window", "model_context_window_exceeded"),
    ];
    let model_keys: Vec<&str> = cases.iter().map(|(model, _)| *model).collect();
    mount_native_models_for(&p, &model_keys).await;

    for (model, stop_reason) in cases {
        let backend_bytes = serde_json::to_vec(&anthropic_message_response(
            model,
            stop_reason,
            Some(json!({ "input_tokens": 4000, "output_tokens": 96 })),
        ))
        .expect("serialize stub body");

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({ "model": model })))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(backend_bytes.clone(), "application/json"),
            )
            .expect(1)
            .mount(&p.mock)
            .await;

        let resp = p
            .client
            .post(p.url("/v1/messages"))
            .json(&json!({
                "model": model,
                "max_tokens": 256,
                "messages": [{ "role": "user", "content": "Hello" }]
            }))
            .send()
            .await
            .expect("POST /v1/messages");

        assert_eq!(resp.status(), 200, "stub must answer case {model}");
        let body = resp.bytes().await.expect("response bytes");
        assert_eq!(
            body.as_ref(),
            backend_bytes.as_slice(),
            "stop_reason {stop_reason} stays as the backend sent it"
        );
    }
}

#[tokio::test]
async fn route_anthropic_messages_non_stream_unknown_counts_keep_max_tokens() {
    let p = spawn_proxy().await;
    let cases: Vec<(&str, Option<serde_json::Value>, Option<serde_json::Value>)> = vec![
        ("ibm/count-no-usage", None, Some(json!(256))),
        (
            "ibm/count-no-output",
            Some(json!({ "input_tokens": 4000 })),
            Some(json!(256)),
        ),
        (
            "ibm/count-string-output",
            Some(json!({ "input_tokens": 4000, "output_tokens": "96" })),
            Some(json!(256)),
        ),
        (
            "ibm/count-zero-output",
            Some(json!({ "input_tokens": 4000, "output_tokens": 0 })),
            Some(json!(256)),
        ),
        (
            "ibm/count-negative-output",
            Some(json!({ "input_tokens": 4000, "output_tokens": -3 })),
            Some(json!(256)),
        ),
        (
            "ibm/count-missing-limit",
            Some(json!({ "input_tokens": 4000, "output_tokens": 96 })),
            None,
        ),
        (
            "ibm/count-fractional-limit",
            Some(json!({ "input_tokens": 4000, "output_tokens": 96 })),
            Some(json!(256.5)),
        ),
        (
            "ibm/count-string-limit",
            Some(json!({ "input_tokens": 4000, "output_tokens": 96 })),
            Some(json!("256")),
        ),
        (
            "ibm/count-zero-limit",
            Some(json!({ "input_tokens": 4000, "output_tokens": 96 })),
            Some(json!(0)),
        ),
        (
            "ibm/count-negative-limit",
            Some(json!({ "input_tokens": 4000, "output_tokens": 96 })),
            Some(json!(-1)),
        ),
    ];
    let model_keys: Vec<&str> = cases.iter().map(|(model, _, _)| *model).collect();
    mount_native_models_for(&p, &model_keys).await;

    for (model, usage, max_tokens) in cases {
        let backend_bytes =
            serde_json::to_vec(&anthropic_message_response(model, "max_tokens", usage))
                .expect("serialize stub body");

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({ "model": model })))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(backend_bytes.clone(), "application/json"),
            )
            .expect(1)
            .mount(&p.mock)
            .await;

        let mut request = json!({
            "model": model,
            "messages": [{ "role": "user", "content": "Hello" }]
        });
        if let Some(max_tokens) = max_tokens {
            request
                .as_object_mut()
                .expect("request object")
                .insert("max_tokens".to_string(), max_tokens);
        }

        let resp = p
            .client
            .post(p.url("/v1/messages"))
            .json(&request)
            .send()
            .await
            .expect("POST /v1/messages");

        assert_eq!(resp.status(), 200, "stub must answer case {model}");
        let body = resp.bytes().await.expect("response bytes");
        assert_eq!(
            body.as_ref(),
            backend_bytes.as_slice(),
            "case {model} has no comparable shortfall, so the body stays as sent"
        );
    }
}

#[tokio::test]
async fn route_anthropic_messages_stream_context_window_stop_maps_in_message_delta() {
    let p = spawn_proxy().await;
    mount_native_models(&p, ANTHROPIC_MODEL_KEY).await;

    let stub_stream = render_anthropic_stream(&anthropic_stream_events(96));
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_partial_json(json!({ "stream": true })))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(stub_stream.clone(), "text/event-stream"),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/messages"))
        .json(&json!({
            "model": ANTHROPIC_MODEL_KEY,
            "max_tokens": 256,
            "stream": true,
            "messages": [{ "role": "user", "content": "Hello" }]
        }))
        .send()
        .await
        .expect("POST /v1/messages streaming");

    assert_eq!(resp.status(), 200);
    let bytes = resp.bytes().await.expect("stream bytes");
    assert_anthropic_stream_rewrote_message_delta(&stub_stream, &bytes);
}

#[tokio::test]
async fn route_anthropic_messages_stream_requested_limit_keeps_max_tokens() {
    let p = spawn_proxy().await;
    mount_native_models(&p, ANTHROPIC_MODEL_KEY).await;

    let stub_stream = render_anthropic_stream(&anthropic_stream_events(256));
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_partial_json(json!({ "stream": true })))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(stub_stream.clone(), "text/event-stream"),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/messages"))
        .json(&json!({
            "model": ANTHROPIC_MODEL_KEY,
            "max_tokens": 256,
            "stream": true,
            "messages": [{ "role": "user", "content": "Hello" }]
        }))
        .send()
        .await
        .expect("POST /v1/messages streaming");

    assert_eq!(resp.status(), 200);
    let bytes = resp.bytes().await.expect("stream bytes");
    assert_eq!(
        bytes.as_ref(),
        stub_stream.as_slice(),
        "output_tokens 256 at max_tokens 256 keeps the stream bytes"
    );
}

fn raw_anthropic_models_listing() -> String {
    json!({
        "models": [{
            "key": ANTHROPIC_MODEL_KEY,
            "type": "llm",
            "publisher": "ibm",
            "architecture": "llama",
            "format": "gguf",
            "quantization": { "name": "Q4_K_M", "bits_per_weight": 4.5 },
            "max_context_length": 8192,
            "loaded_instances": [{ "id": "inst-0", "config": { "context_length": 4096 } }],
            "capabilities": { "vision": false, "trained_for_tool_use": false }
        }]
    })
    .to_string()
}

async fn serve_split_stream_connection(socket: &mut tokio::net::TcpStream) -> std::io::Result<()> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut buf = vec![0u8; 16384];
    let read = socket.read(&mut buf).await?;
    if read == 0 {
        return Ok(());
    }
    let request = String::from_utf8_lossy(&buf[..read]);
    let request_line = request.lines().next().unwrap_or_default();

    if request_line.starts_with("GET /api/v1/models ") {
        let body = raw_anthropic_models_listing();
        let head = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        );
        socket.write_all(head.as_bytes()).await?;
        socket.write_all(body.as_bytes()).await?;
        return socket.shutdown().await;
    }
    if !request_line.starts_with("POST /v1/messages ") {
        socket
            .write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
            .await?;
        return socket.shutdown().await;
    }

    socket
        .write_all(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n",
        )
        .await?;

    let events = anthropic_stream_events(96);
    let mut frames: Vec<String> = events
        .iter()
        .map(|(event, data)| format!("event: {event}\ndata: {data}\n\n"))
        .collect();
    let message_stop = frames.pop().expect("message_stop frame");
    let message_delta = frames.pop().expect("message_delta frame");
    let prefix = frames.concat();
    let split_at = message_delta.len() / 2;
    let delta_bytes = message_delta.as_bytes();

    socket.write_all(prefix.as_bytes()).await?;
    socket.write_all(&delta_bytes[..split_at]).await?;
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    // Ship the first terminator newline beside the payload and the last alone.
    socket
        .write_all(&delta_bytes[split_at..delta_bytes.len() - 1])
        .await?;
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    socket
        .write_all(&delta_bytes[delta_bytes.len() - 1..])
        .await?;
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    socket.write_all(message_stop.as_bytes()).await?;
    socket.shutdown().await
}

async fn spawn_split_stream_backend() -> String {
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind raw backend");
    let addr = listener.local_addr().expect("raw backend addr");
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                if let Err(_error) = serve_split_stream_connection(&mut socket).await {
                    // the proxy may drop the stub connection at teardown
                }
            });
        }
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn anthropic_stream_message_delta_split_across_chunks_rewrites_once() {
    let backend_url = spawn_split_stream_backend().await;
    let p = spawn_proxy_against_backend(&backend_url, 5, 5).await;

    let resp = p
        .client
        .post(p.url("/v1/messages"))
        .json(&json!({
            "model": ANTHROPIC_MODEL_KEY,
            "max_tokens": 256,
            "stream": true,
            "messages": [{ "role": "user", "content": "Hello" }]
        }))
        .send()
        .await
        .expect("POST /v1/messages streaming");

    assert_eq!(resp.status(), 200);
    let bytes = resp.bytes().await.expect("stream bytes");
    let stub_stream = render_anthropic_stream(&anthropic_stream_events(96));
    assert_anthropic_stream_rewrote_message_delta(&stub_stream, &bytes);

    let text = std::str::from_utf8(&bytes).expect("utf8 stream");
    assert_eq!(
        text.matches("event: message_delta\n").count(),
        1,
        "the split message_delta must be relayed once"
    );
    assert_eq!(
        text.matches("model_context_window_exceeded").count(),
        1,
        "the split stop reason must be rewritten once"
    );
}

#[tokio::test]
async fn route_v1_other_routes_stop_reason_not_rewritten() {
    let p = spawn_proxy().await;
    mount_native_models(&p, ANTHROPIC_MODEL_KEY).await;

    let chat_body = serde_json::to_vec(&json!({
        "id": "chatcmpl-stop",
        "object": "chat.completion",
        "choices": [{
            "message": { "role": "assistant", "content": "partial" },
            "finish_reason": "max_tokens"
        }],
        "stop_reason": "max_tokens",
        "usage": { "input_tokens": 4000, "output_tokens": 96 }
    }))
    .expect("serialize chat body");
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(chat_body.clone(), "application/json"),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let count_body = serde_json::to_vec(&anthropic_message_response(
        ANTHROPIC_MODEL_KEY,
        "max_tokens",
        Some(json!({ "input_tokens": 4000, "output_tokens": 96 })),
    ))
    .expect("serialize count_tokens body");
    Mock::given(method("POST"))
        .and(path("/v1/messages/count_tokens"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(count_body.clone(), "application/json"),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let error_body = serde_json::to_vec(&json!({
        "type": "error",
        "error": { "type": "invalid_request_error", "message": "missing max_tokens" }
    }))
    .expect("serialize error body");
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(400).set_body_raw(error_body.clone(), "application/json"),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let request = json!({
        "model": ANTHROPIC_MODEL_KEY,
        "max_tokens": 256,
        "messages": [{ "role": "user", "content": "Hello" }]
    });

    let resp = p
        .client
        .post(p.url("/v1/chat/completions"))
        .json(&request)
        .send()
        .await
        .expect("POST /v1/chat/completions");
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.bytes().await.expect("chat bytes").as_ref(),
        chat_body.as_slice(),
        "/v1/chat/completions keeps the backend bytes"
    );

    let resp = p
        .client
        .post(p.url("/v1/messages/count_tokens"))
        .json(&request)
        .send()
        .await
        .expect("POST /v1/messages/count_tokens");
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.bytes().await.expect("count_tokens bytes").as_ref(),
        count_body.as_slice(),
        "/v1/messages/count_tokens keeps the backend bytes"
    );

    let resp = p
        .client
        .post(p.url("/v1/messages"))
        .json(&request)
        .send()
        .await
        .expect("POST /v1/messages 400");
    assert_eq!(resp.status(), 400);
    assert_eq!(
        resp.bytes().await.expect("error bytes").as_ref(),
        error_body.as_slice(),
        "a non-2xx /v1/messages response keeps the backend bytes"
    );
}

// ── POST /v1/responses (LM Studio extension) ──────────────────────────────────

#[tokio::test]
async fn openai_responses_non_streaming_forwarded() {
    let p = spawn_proxy().await;
    mount_native_models(&p, "openai/gpt-oss-20b").await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_partial_json(json!({
            "model": "openai/gpt-oss-20b",
            "input": "Provide a prime number less than 50"
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-response-id", "resp-001")
                .set_body_json(json!({
                    "id": "resp_001",
                    "object": "response",
                    "output": [{ "type": "message", "content": "47" }]
                })),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/responses"))
        .json(&json!({
            "model": "openai/gpt-oss-20b",
            "input": "Provide a prime number less than 50"
        }))
        .send()
        .await
        .expect("POST /v1/responses");

    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers().get("x-response-id").unwrap(), "resp-001");
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(body["object"], "response");
}

#[tokio::test]
async fn openai_responses_streaming_bytes_roundtrip() {
    let p = spawn_proxy().await;
    mount_native_models(&p, "openai/gpt-oss-20b").await;

    let sse_payload = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_002\"}}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"47\"}\n\n",
        "data: {\"type\":\"response.completed\"}\n\n"
    );

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_partial_json(json!({ "stream": true })))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse_payload.as_bytes(), "text/event-stream"),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/responses"))
        .json(&json!({
            "model": "openai/gpt-oss-20b",
            "input": "Hello",
            "stream": true
        }))
        .send()
        .await
        .expect("POST /v1/responses streaming");

    assert_eq!(resp.status(), 200);
    let bytes = resp.bytes().await.expect("bytes");
    assert_eq!(bytes.as_ref(), sse_payload.as_bytes());
}

// ── POST /v1/responses — model name remapping ────────────────────────────────

#[tokio::test]
async fn openai_responses_model_remapped_and_forwarded() {
    let p = spawn_proxy().await;
    // Full LM Studio key; client will send only the short tail.
    mount_native_models(&p, "openai/gpt-oss-20b").await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_partial_json(json!({
            "model": "openai/gpt-oss-20b",
            "input": "Say one word"
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-response-id", "resp-remap-001")
                .set_body_json(json!({
                    "id": "resp_remap_001",
                    "object": "response",
                    "output": [{ "type": "message", "content": "Sure" }]
                })),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    // Client uses a short Ollama-style name; proxy must resolve and remap it.
    let resp = p
        .client
        .post(p.url("/v1/responses"))
        .json(&json!({
            "model": "gpt-oss-20b",
            "input": "Say one word"
        }))
        .send()
        .await
        .expect("POST /v1/responses model remap");

    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers().get("x-response-id").unwrap(),
        "resp-remap-001"
    );
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(body["object"], "response");
}

// ── POST /v1/chat/completions — structured output (response_format) ───────────

#[tokio::test]
async fn openai_chat_completions_structured_output_forwarded() {
    let p = spawn_proxy().await;
    mount_native_models(&p, "lmstudio-community/meta-llama-3.1-8b").await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({
            "response_format": { "type": "json_schema" }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-3",
            "object": "chat.completion",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "{\"name\":\"Alice\",\"age\":30}"
                }
            }]
        })))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/chat/completions"))
        .json(&json!({
            "model": "lmstudio-community/meta-llama-3.1-8b",
            "messages": [{ "role": "user", "content": "Give me a person" }],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "person",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "name": { "type": "string" },
                            "age":  { "type": "integer" }
                        },
                        "required": ["name", "age"]
                    }
                }
            }
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions structured output");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(body["object"], "chat.completion");
}

// ── POST /v1/chat/completions — function calling (tools) ──────────────────────

#[tokio::test]
async fn openai_chat_completions_tools_forwarded() {
    let p = spawn_proxy().await;
    mount_native_models(&p, "lmstudio-community/meta-llama-3.1-8b").await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({ "tool_choice": "auto" })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-4",
            "object": "chat.completion",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"Paris\"}"
                        }
                    }]
                }
            }]
        })))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/chat/completions"))
        .json(&json!({
            "model": "lmstudio-community/meta-llama-3.1-8b",
            "messages": [{ "role": "user", "content": "What is the weather in Paris?" }],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather",
                    "parameters": {
                        "type": "object",
                        "properties": { "city": { "type": "string" } },
                        "required": ["city"]
                    }
                }
            }],
            "tool_choice": "auto"
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions tools");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
}

// ── POST /v1/chat/completions — max_completion_tokens ─────────────────────────
//
// Upstream documents `max_completion_tokens` for /v1/chat/completions alone: a
// positive value takes precedence over `max_tokens`. LM Studio ignores the
// field, so the passthrough carries a positive one into the `max_tokens` it
// honors and leaves every other value — and the client's key — as sent.

/// The one model the catalog stub lists for this section, by its LM Studio key.
const STUB_MODEL_KEY: &str = "meta/llama-3.2";

/// POST `body` to `/v1/chat/completions` and return the JSON body the LM
/// Studio stub received, after the proxy's rewrites.
async fn backend_chat_completions_body(
    p: &crate::common::TestProxy,
    body: serde_json::Value,
) -> serde_json::Value {
    mount_native_models(p, STUB_MODEL_KEY).await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-cap",
            "object": "chat.completion",
            "choices": [{ "message": { "role": "assistant", "content": "ok" } }]
        })))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/chat/completions"))
        .json(&body)
        .send()
        .await
        .expect("POST /v1/chat/completions");
    assert_eq!(
        resp.status(),
        200,
        "the stub must answer the forwarded request"
    );

    let requests = p.mock.received_requests().await.expect("recorded requests");
    let sent = requests
        .iter()
        .find(|r| r.url.path() == "/v1/chat/completions")
        .expect("a chat completions request reached the backend");
    serde_json::from_slice(&sent.body).expect("request body json")
}

#[tokio::test]
async fn openai_chat_completions_positive_max_completion_tokens_overrides_max_tokens() {
    let p = spawn_proxy().await;
    let sent = backend_chat_completions_body(
        &p,
        json!({
            "model": STUB_MODEL_KEY,
            "messages": [{ "role": "user", "content": "hi" }],
            "max_completion_tokens": 7,
            "max_tokens": 50
        }),
    )
    .await;

    assert_eq!(
        sent["max_tokens"],
        json!(7),
        "a positive max_completion_tokens takes precedence over max_tokens: {sent}"
    );
}

#[tokio::test]
async fn openai_chat_completions_max_completion_tokens_sets_max_tokens_when_absent() {
    let p = spawn_proxy().await;
    let sent = backend_chat_completions_body(
        &p,
        json!({
            "model": STUB_MODEL_KEY,
            "messages": [{ "role": "user", "content": "hi" }],
            "max_completion_tokens": 7
        }),
    )
    .await;

    assert_eq!(
        sent["max_tokens"],
        json!(7),
        "a positive max_completion_tokens caps the output with no max_tokens beside it: {sent}"
    );
}

#[tokio::test]
async fn openai_chat_completions_non_positive_integer_max_completion_tokens_leaves_max_tokens() {
    for value in [
        json!(0),
        json!(-3),
        json!("7"),
        json!(null),
        json!(7.0),
        json!(7.5),
        json!(true),
    ] {
        let p = spawn_proxy().await;
        let sent = backend_chat_completions_body(
            &p,
            json!({
                "model": STUB_MODEL_KEY,
                "messages": [{ "role": "user", "content": "hi" }],
                "max_completion_tokens": value,
                "max_tokens": 50
            }),
        )
        .await;

        assert_eq!(
            sent["max_tokens"],
            json!(50),
            "max_completion_tokens {value} is not a positive integer, so max_tokens stands: {sent}"
        );
        assert_eq!(
            sent["max_completion_tokens"], value,
            "the client's key stays as sent: {sent}"
        );
    }
}

#[tokio::test]
async fn openai_chat_completions_zero_max_completion_tokens_adds_no_max_tokens() {
    let p = spawn_proxy().await;
    let sent = backend_chat_completions_body(
        &p,
        json!({
            "model": STUB_MODEL_KEY,
            "messages": [{ "role": "user", "content": "hi" }],
            "max_completion_tokens": 0
        }),
    )
    .await;

    assert!(
        sent.get("max_tokens").is_none(),
        "an ignored value must not add a max_tokens key: {sent}"
    );
}

#[tokio::test]
async fn openai_chat_completions_without_max_completion_tokens_forwards_unchanged() {
    let p = spawn_proxy().await;
    let sent = backend_chat_completions_body(
        &p,
        json!({
            "model": STUB_MODEL_KEY,
            "messages": [{ "role": "user", "content": "hi" }]
        }),
    )
    .await;

    assert_eq!(
        sent,
        json!({
            "model": STUB_MODEL_KEY,
            "messages": [{ "role": "user", "content": "hi" }]
        }),
        "no max_completion_tokens means today's forwarded body"
    );
    assert!(
        sent.get("max_tokens").is_none(),
        "no max_tokens may appear: {sent}"
    );
}

#[tokio::test]
async fn openai_chat_completions_keeps_client_max_completion_tokens_beside_max_tokens() {
    let p = spawn_proxy().await;
    let sent = backend_chat_completions_body(
        &p,
        json!({
            "model": STUB_MODEL_KEY,
            "messages": [{ "role": "user", "content": "hi" }],
            "max_completion_tokens": 7,
            "max_tokens": 50
        }),
    )
    .await;

    assert_eq!(
        sent,
        json!({
            "model": STUB_MODEL_KEY,
            "messages": [{ "role": "user", "content": "hi" }],
            "max_completion_tokens": 7,
            "max_tokens": 7
        }),
        "only max_tokens changes; the client's max_completion_tokens stays as sent"
    );
}

#[tokio::test]
async fn openai_chat_completions_streaming_max_completion_tokens_overrides_max_tokens() {
    let p = spawn_proxy().await;
    mount_native_models(&p, STUB_MODEL_KEY).await;

    let sse_payload = concat!(
        "data: {\"id\":\"chatcmpl-cap\",\"object\":\"chat.completion.chunk\",",
        "\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n",
        "data: [DONE]\n\n"
    );

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse_payload.as_bytes(), "text/event-stream"),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/chat/completions"))
        .json(&json!({
            "model": STUB_MODEL_KEY,
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": true,
            "max_completion_tokens": 7,
            "max_tokens": 50
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions streaming");

    assert_eq!(resp.status(), 200);
    let bytes = resp.bytes().await.expect("bytes");
    assert_eq!(bytes.as_ref(), sse_payload.as_bytes());

    let requests = p.mock.received_requests().await.expect("recorded requests");
    let sent = requests
        .iter()
        .find(|r| r.url.path() == "/v1/chat/completions")
        .expect("a chat completions request reached the backend");
    let sent: serde_json::Value = serde_json::from_slice(&sent.body).expect("request body json");
    assert_eq!(
        sent["max_tokens"],
        json!(7),
        "a streamed request gets the same max_tokens as a non-streamed one: {sent}"
    );
}

#[tokio::test]
async fn other_v1_routes_forward_max_completion_tokens_byte_for_byte() {
    let p = spawn_proxy().await;
    mount_native_models(&p, STUB_MODEL_KEY).await;

    // The parsed body re-encoded with its keys sorted: what the passthrough
    // forwards today, and must keep forwarding, for the request below.
    let expected: &[u8] =
        br#"{"max_completion_tokens":7,"max_tokens":50,"model":"meta/llama-3.2"}"#;
    let routes = [
        "/v1/completions",
        "/v1/responses",
        "/v1/embeddings",
        "/v1/messages",
    ];
    for route in routes {
        Mock::given(method("POST"))
            .and(path(route))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "ok": true })))
            .expect(1)
            .mount(&p.mock)
            .await;

        let resp = p
            .client
            .post(p.url(route))
            .json(&json!({
                "model": STUB_MODEL_KEY,
                "max_completion_tokens": 7,
                "max_tokens": 50
            }))
            .send()
            .await
            .unwrap_or_else(|error| panic!("POST {route}: {error}"));
        assert_eq!(resp.status(), 200, "{route}");
    }

    let requests = p.mock.received_requests().await.expect("recorded requests");
    for route in routes {
        let sent = requests
            .iter()
            .find(|r| r.url.path() == route)
            .unwrap_or_else(|| panic!("a POST {route} reached the backend"));
        assert_eq!(
            sent.body.as_slice(),
            expected,
            "{route} must keep forwarding max_completion_tokens byte-for-byte"
        );
    }
}

#[tokio::test]
async fn openai_chat_completions_non_object_body_takes_unchanged_path() {
    let p = spawn_proxy().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "ok": true })))
        .expect(2)
        .mount(&p.mock)
        .await;

    // Each body beside the bytes the passthrough forwards today.
    let cases: [(serde_json::Value, &[u8]); 2] = [
        (
            json!([1, "two", { "max_completion_tokens": 7 }]),
            br#"[1,"two",{"max_completion_tokens":7}]"#,
        ),
        (json!(7), b"7"),
    ];
    for (body, _) in &cases {
        let resp = p
            .client
            .post(p.url("/v1/chat/completions"))
            .json(body)
            .send()
            .await
            .expect("POST /v1/chat/completions with a non-object body");
        assert_eq!(
            resp.status(),
            200,
            "a non-object body still forwards: {body}"
        );
    }

    let requests = p.mock.received_requests().await.expect("recorded requests");
    let forwarded: Vec<&[u8]> = requests
        .iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .map(|r| r.body.as_slice())
        .collect();
    let expected: Vec<&[u8]> = cases.iter().map(|(_, bytes)| *bytes).collect();
    assert_eq!(
        forwarded, expected,
        "an array or scalar body takes today's path unchanged"
    );
}

// ── Request header forwarding ─────────────────────────────────────────────────

#[tokio::test]
async fn openai_request_authorization_header_forwarded() {
    let p = spawn_proxy().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("authorization", "Bearer test-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": []
        })))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .get(p.url("/v1/models"))
        .header("authorization", "Bearer test-key")
        .send()
        .await
        .expect("GET /v1/models with auth header");

    assert_eq!(resp.status(), 200);
}

// ── Virtual alias resolution on the /v1 passthrough ──────────────────────────
//
// A `/api/copy` alias must resolve on /v1 just like an Ollama-style short name:
// the alias maps to its `target_model_id` before the request reaches the backend.
// The passthrough forwards the client body otherwise verbatim, so only the model
// identifier is rewritten — virtual metadata (system prompt, etc.) is a /api
// concern, not a raw /v1 translation.

/// Seed a `/api/copy` alias `alias` -> `target_key` against the mounted catalog.
async fn create_copy_alias(p: &crate::common::TestProxy, alias: &str, target_key: &str) {
    let resp = p
        .client
        .post(p.url("/api/copy"))
        .json(&json!({ "source": target_key, "destination": alias }))
        .send()
        .await
        .expect("POST /api/copy");
    assert_eq!(resp.status(), 200, "alias creation must succeed");
}

#[tokio::test]
async fn openai_chat_completions_resolves_virtual_alias_in_body() {
    let p = spawn_proxy().await;
    let target = "lmstudio-community/meta-llama-3.1-8b";
    mount_native_models(&p, target).await;
    create_copy_alias(&p, "my-alias", target).await;

    // Backend must receive the RESOLVED target id, not the alias.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({ "model": target })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-alias",
            "object": "chat.completion",
            "choices": [{ "message": { "role": "assistant", "content": "ok" } }]
        })))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/v1/chat/completions"))
        .json(&json!({
            "model": "my-alias",
            "messages": [{ "role": "user", "content": "Hello" }],
            "stream": false
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions alias");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(body["object"], "chat.completion");
}

#[tokio::test]
async fn openai_models_path_resolves_virtual_alias() {
    let p = spawn_proxy().await;
    let target = "lmstudio-community/meta-llama-3.1-8b";
    mount_native_models(&p, target).await;
    create_copy_alias(&p, "my-alias", target).await;

    // Backend must receive the RESOLVED path segment, not the alias.
    Mock::given(method("GET"))
        .and(path(format!("/v1/models/{}", target)))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": target,
            "object": "model"
        })))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .get(p.url("/v1/models/my-alias"))
        .send()
        .await
        .expect("GET /v1/models alias");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(body["id"], target);
}

// ── GET /v1/models lists proxy-created virtual aliases ────────────────────────
//
// A `/api/copy` alias lives only in the proxy's VirtualModelStore; LM Studio's
// listing cannot know it. `/api/tags` merges aliases in, and a `/v1` caller can
// already use one as a `model` or a `/v1/models/{alias}` path, so the listing a
// client browses must show it too.

#[tokio::test]
async fn openai_models_list_includes_virtual_alias() {
    let p = spawn_proxy().await;
    let target = "lmstudio-community/meta-llama-3.1-8b";
    let other = "publisher-two/second-model";
    mount_native_models(&p, target).await;
    create_copy_alias(&p, "my-alias", target).await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-lmstudio-backend", "yes")
                .set_body_json(json!({
                    "object": "list",
                    "data": [
                        { "id": other, "object": "model", "owned_by": "publisher-two", "created": 111 },
                        { "id": target, "object": "model", "owned_by": "organization_owner", "created": 222 }
                    ]
                })),
        )
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .get(p.url("/v1/models"))
        .send()
        .await
        .expect("GET /v1/models");

    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers().get("x-lmstudio-backend").unwrap(),
        "yes",
        "the backend's response headers must survive the rebuilt envelope"
    );
    let body: serde_json::Value = resp.json().await.expect("json body");
    let data = body["data"].as_array().expect("data array");
    let ids: Vec<&str> = data.iter().filter_map(|e| e["id"].as_str()).collect();
    assert!(
        ids.contains(&target),
        "the backend's own entries must survive the merge: {body}"
    );
    assert!(
        ids.contains(&"my-alias"),
        "the `/api/copy` alias must be listed: {body}"
    );
    let alias_entry = data
        .iter()
        .find(|e| e["id"] == "my-alias")
        .expect("alias entry");
    assert_eq!(
        alias_entry["object"], "model",
        "the alias entry must be an OpenAI model object: {body}"
    );
    // The alias stands for `target`, so the fields the backend reports for that
    // model — not for whichever entry happens to be first — shape its row.
    assert_eq!(
        alias_entry["owned_by"], "organization_owner",
        "the alias row mirrors its target's owned_by: {body}"
    );
    assert_eq!(
        alias_entry["created"], 222,
        "the alias row mirrors its target's created: {body}"
    );
}

#[tokio::test]
async fn openai_models_path_never_merges_aliases() {
    let p = spawn_proxy().await;
    let target = "lmstudio-community/meta-llama-3.1-8b";
    mount_native_models(&p, target).await;
    create_copy_alias(&p, "my-alias", target).await;

    // A per-model body that happens to carry a `data` array: only the exact
    // listing path may merge, so this must round-trip byte-for-byte.
    let backend_body = json!({
        "id": target,
        "object": "model",
        "data": []
    });
    Mock::given(method("GET"))
        .and(path(format!("/v1/models/{target}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(backend_body.clone()))
        .expect(1)
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .get(p.url("/v1/models/my-alias"))
        .send()
        .await
        .expect("GET /v1/models/{alias}");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("json body");
    assert_eq!(
        body, backend_body,
        "the per-segment route must not merge aliases into its body: {body}"
    );
}
