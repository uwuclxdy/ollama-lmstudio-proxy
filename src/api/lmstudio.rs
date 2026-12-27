use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::response::Response;
use bytes::Bytes;
use http::{HeaderName, HeaderValue};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::api::RequestContext;
use crate::api::ollama::resolution::resolve_model_target;
use crate::api::retry::with_retry_and_cancellation;
use crate::constants::{LOG_PREFIX_INFO, LOG_PREFIX_SUCCESS};
use crate::error::ProxyError;
use crate::http::body::{parse_json_body_template, prepare_request_body};
use crate::http::{build_forward_headers, client::CancellableRequest, json_as_i64};
use crate::logging::{LogConfig, format_duration, log_request, log_timed};
use crate::model::ModelResolver;
use crate::storage::{VirtualModelEntry, VirtualModelStore};
use crate::streaming::{
    PassthroughProtocol, handle_passthrough_streaming_response, is_streaming_request,
    rewrite_anthropic_stop_reason_body,
};

pub struct LmStudioPassthroughRequest {
    pub method: http::Method,
    pub endpoint: String,
    pub body: Bytes,
    pub headers: http::HeaderMap,
    pub query: Option<String>,
}

pub async fn handle_lmstudio_passthrough(
    context: RequestContext<'_>,
    model_resolver: Arc<ModelResolver>,
    request: LmStudioPassthroughRequest,
    cancellation_token: CancellationToken,
    load_timeout_seconds: u64,
    stream_timeout_seconds: u64,
) -> Result<axum::response::Response, ProxyError> {
    let start_time = Instant::now();
    let LmStudioPassthroughRequest {
        method,
        endpoint,
        body,
        headers,
        query,
    } = request;

    if LogConfig::get().debug_enabled {
        log::debug!("passthrough request: {} {}", method, endpoint);
        if let Ok(body_str) = std::str::from_utf8(&body) {
            log::debug!("passthrough body: {}", body_str);
        }
    }

    let json_body_template = parse_json_body_template(&headers, &body)?;
    let original_model_name = json_body_template
        .as_ref()
        .and_then(|value: &Value| value.get("model"))
        .and_then(|value: &Value| value.as_str())
        .map(|s| s.to_string());

    let operation = {
        let context = context.clone();
        let model_resolver = model_resolver.clone();
        let method_clone = method.clone();
        let endpoint_clone = endpoint.clone();
        let body_clone = body.clone();
        let headers_clone = headers.clone();
        let query_clone = query.clone();
        let json_template_clone = json_body_template.clone();
        let cancellation_clone = cancellation_token.clone();
        let original_model_name_clone = original_model_name.clone();

        move || {
            let context = context.clone();
            let model_resolver = model_resolver.clone();
            let method = method_clone.clone();
            let endpoint = endpoint_clone.clone();
            let body_bytes = body_clone.clone();
            let headers = headers_clone.clone();
            let query = query_clone.clone();
            let json_template = json_template_clone.clone();
            let cancellation_token = cancellation_clone.clone();
            let original_model_name = original_model_name_clone.clone();

            async move {
                let mut endpoint = endpoint;
                let mut current_body = json_template.clone();
                let mut resolved_model_name: Option<String> = None;

                if let Some(ref mut body_json) = current_body
                    && let Some(model_name) =
                        body_json.get("model").and_then(|m: &Value| m.as_str())
                {
                    // Shared virtual-aware resolution so a `/api/copy` alias maps
                    // to its target_model_id, matching the /api handlers. The
                    // passthrough forwards the body otherwise verbatim, so only
                    // the model identifier is rewritten — virtual metadata
                    // (system prompt, template, …) is a /api translation concern.
                    let (resolved_model, _) = resolve_model_target(
                        &context,
                        &model_resolver,
                        model_name,
                        cancellation_token.clone(),
                    )
                    .await?;
                    resolved_model_name = Some(resolved_model.clone());
                    if let Some(obj) = body_json.as_object_mut() {
                        obj.insert("model".to_string(), Value::String(resolved_model));
                    }
                }

                // /v1/models/{id} carries the model in the URL path, not the
                // body — resolve an Ollama name or a `/api/copy` alias there too.
                // Resolution failure forwards the original segment so the
                // backend's own error (not a proxy 404) reaches the client,
                // matching exact-id calls.
                if let Some(path_model) = endpoint
                    .strip_prefix("/v1/models/")
                    .filter(|rest| !rest.is_empty())
                    && let Ok((resolved_model, _)) = resolve_model_target(
                        &context,
                        &model_resolver,
                        path_model,
                        cancellation_token.clone(),
                    )
                    .await
                {
                    endpoint = format!("/v1/models/{}", resolved_model);
                }

                // GET `/v1/models` merges the proxy's `/api/copy` aliases into
                // LM Studio's listing: an alias exists only in the proxy's
                // store, so the listing must include it in the way `/api/tags`
                // already does for Ollama clients. No other path gets the
                // listing merge — the per-segment `/v1/models/{id}` included.
                let virtual_models = (method == http::Method::GET && endpoint == "/v1/models")
                    .then(|| Arc::clone(&context.virtual_models));

                // LM Studio's /v1 chat/completions rejects
                // response_format:{"type":"json_object"} (only json_schema/text),
                // so translate it to a permissive json_schema, matching the
                // ollama-path format:"json" shim.
                if let Some(ref mut body_json) = current_body
                    && (endpoint.contains("chat") || endpoint.contains("completion"))
                {
                    crate::lmstudio::request::rewrite_json_object_format(body_json);
                }

                // Ollama documents `max_completion_tokens` for
                // /v1/chat/completions alone: a positive value takes precedence
                // over `max_tokens` (api-docs/ollama/api/openai-compatibility.md).
                // LM Studio ignores the field and honors `max_tokens`, so carry
                // a positive one into it and leave every other value alone. The
                // client's key stays as sent: LM Studio ignores it.
                if endpoint == "/v1/chat/completions"
                    && let Some(ref mut body_json) = current_body
                    && let Some(limit) = body_json
                        .get("max_completion_tokens")
                        .and_then(Value::as_u64)
                        .filter(|limit| *limit > 0)
                    && let Some(obj) = body_json.as_object_mut()
                {
                    obj.insert("max_tokens".to_string(), Value::from(limit));
                }

                // encoding_format:"base64" on embeddings: LM Studio ignores the
                // field and returns floats regardless — strip it outbound and
                // transcode the response ourselves. Stripping also protects
                // against a future backend honoring it (double-encoding).
                let mut transcode_base64 = false;
                if endpoint.contains("/embeddings")
                    && let Some(ref mut body_json) = current_body
                    && body_json.get("encoding_format").and_then(|v| v.as_str()) == Some("base64")
                {
                    transcode_base64 = true;
                    if let Some(obj) = body_json.as_object_mut() {
                        obj.remove("encoding_format");
                    }
                }

                let final_endpoint_url = context.append_query_params(
                    determine_passthrough_endpoint_url(
                        context.lmstudio_url,
                        &endpoint,
                        &model_resolver,
                    ),
                    query.as_deref(),
                );

                let log_model = resolved_model_name
                    .as_deref()
                    .or(original_model_name.as_deref());
                log_request(method.as_str(), &final_endpoint_url, log_model);

                if let Some(body_json) = current_body {
                    forward_json_body_request(ForwardJsonRequest {
                        client: context.client,
                        method,
                        endpoint_url: &final_endpoint_url,
                        headers: &headers,
                        body_json,
                        body_bytes: &body_bytes,
                        endpoint: &endpoint,
                        original_model_name: original_model_name.as_deref(),
                        transcode_base64,
                        virtual_models,
                        cancellation_token,
                        stream_timeout_seconds,
                    })
                    .await
                } else {
                    forward_raw_body_request(
                        context.client,
                        method,
                        &final_endpoint_url,
                        &headers,
                        &body_bytes,
                        virtual_models,
                        cancellation_token,
                    )
                    .await
                }
            }
        }
    };

    let result = match original_model_name.as_deref() {
        Some(model) => {
            with_retry_and_cancellation(
                &context,
                model,
                load_timeout_seconds,
                operation,
                cancellation_token,
            )
            .await?
        }
        None => {
            crate::check_cancelled!(cancellation_token);
            operation().await?
        }
    };

    log_timed(LOG_PREFIX_SUCCESS, "LM Studio passthrough", start_time);
    Ok(result)
}

struct ForwardJsonRequest<'a> {
    client: &'a reqwest::Client,
    method: http::Method,
    endpoint_url: &'a str,
    headers: &'a http::HeaderMap,
    body_json: Value,
    body_bytes: &'a Bytes,
    endpoint: &'a str,
    original_model_name: Option<&'a str>,
    transcode_base64: bool,
    virtual_models: Option<Arc<VirtualModelStore>>,
    cancellation_token: CancellationToken,
    stream_timeout_seconds: u64,
}

async fn forward_json_body_request(
    req: ForwardJsonRequest<'_>,
) -> Result<axum::response::Response, ProxyError> {
    let ForwardJsonRequest {
        client,
        method,
        endpoint_url,
        headers,
        body_json,
        body_bytes,
        endpoint,
        original_model_name,
        transcode_base64,
        virtual_models,
        cancellation_token,
        stream_timeout_seconds,
    } = req;
    let is_streaming = is_streaming_request(&body_json);
    let anthropic_max_tokens = anthropic_messages_max_tokens(&method, endpoint, &body_json);
    let prepared_body = prepare_request_body(Some(body_json), body_bytes)?;

    let forward_headers = build_forward_headers(headers, prepared_body.is_json);

    let lm_studio_request_start = Instant::now();
    let cancellable_request = CancellableRequest::new(client, cancellation_token.clone());
    let response = cancellable_request
        .make_raw_request(method, endpoint_url, forward_headers, prepared_body.bytes)
        .await?;

    if let Some(virtual_models) = virtual_models {
        return forward_models_listing(response, &virtual_models).await;
    }

    if original_model_name.is_some()
        && (endpoint.contains("completion") || endpoint.contains("chat"))
    {
        log_timed(
            LOG_PREFIX_INFO,
            &format!(
                "LM Studio responded | {}",
                format_duration(lm_studio_request_start.elapsed())
            ),
            lm_studio_request_start,
        );
    }

    let protocol = PassthroughProtocol::from_endpoint(endpoint);
    route_response(
        response,
        is_streaming,
        transcode_base64,
        protocol,
        anthropic_max_tokens,
        cancellation_token,
        stream_timeout_seconds,
    )
    .await
}

async fn forward_raw_body_request(
    client: &reqwest::Client,
    method: http::Method,
    endpoint_url: &str,
    headers: &http::HeaderMap,
    body_bytes: &Bytes,
    virtual_models: Option<Arc<VirtualModelStore>>,
    cancellation_token: CancellationToken,
) -> Result<axum::response::Response, ProxyError> {
    let forward_headers = build_forward_headers(headers, false);
    let prepared_body = prepare_request_body(None, body_bytes)?;

    let cancellable_request = CancellableRequest::new(client, cancellation_token.clone());
    let response = cancellable_request
        .make_raw_request(method, endpoint_url, forward_headers, prepared_body.bytes)
        .await?;

    if let Some(virtual_models) = virtual_models {
        return forward_models_listing(response, &virtual_models).await;
    }

    forward_raw_response(response).await
}

async fn route_response(
    response: reqwest::Response,
    is_streaming: bool,
    transcode_base64: bool,
    protocol: PassthroughProtocol,
    anthropic_max_tokens: Option<i64>,
    cancellation_token: CancellationToken,
    stream_timeout_seconds: u64,
) -> Result<axum::response::Response, ProxyError> {
    if is_streaming {
        // A non-2xx status on a stream:true request means the backend sent a
        // plain JSON error, not an SSE stream. Wrapping it in a fabricated 200
        // text/event-stream strips the real status and breaks every SSE client
        // (raw JSON, no data:/event: framing). Forward the status + body
        // verbatim, mirroring the v0 path's reject_pre_stream_error guard.
        if !response.status().is_success() {
            return forward_raw_response(response).await;
        }
        if LogConfig::get().debug_enabled {
            log::debug!("passthrough response: (streaming)");
        }
        handle_passthrough_streaming_response(
            response,
            protocol,
            cancellation_token,
            stream_timeout_seconds,
            anthropic_max_tokens,
        )
        .await
    } else {
        route_non_streaming_response(
            response,
            transcode_base64,
            anthropic_max_tokens,
            cancellation_token,
        )
        .await
    }
}

async fn route_non_streaming_response(
    response: reqwest::Response,
    transcode_base64: bool,
    anthropic_max_tokens: Option<i64>,
    _cancellation_token: CancellationToken,
) -> Result<axum::response::Response, ProxyError> {
    if transcode_base64 && response.status().is_success() {
        return transcode_embeddings_base64(response).await;
    }
    if let Some(requested_max_tokens) = anthropic_max_tokens
        && response.status().is_success()
    {
        return rewrite_anthropic_stop_reason_response(response, requested_max_tokens).await;
    }
    if LogConfig::get().debug_enabled {
        log::debug!("passthrough response: (verbatim)");
    }
    forward_raw_response(response).await
}

/// Re-encode float embeddings as base64 for a client that asked
/// `encoding_format:"base64"` — LM Studio always returns float arrays.
/// Bytes are the f32 little-endian concatenation, matching OpenAI's encoding.
async fn transcode_embeddings_base64(response: reqwest::Response) -> Result<Response, ProxyError> {
    use base64::Engine as _;

    let mut body: Value = response.json().await.map_err(|e| {
        ProxyError::bad_gateway(&format!("embeddings response is not valid JSON: {}", e))
    })?;

    if let Some(data) = body.get_mut("data").and_then(|d| d.as_array_mut()) {
        for entry in data {
            let Some(floats) = entry.get("embedding").and_then(|e| e.as_array()) else {
                continue;
            };
            let mut bytes = Vec::with_capacity(floats.len() * 4);
            for value in floats {
                bytes.extend_from_slice(&(value.as_f64().unwrap_or(0.0) as f32).to_le_bytes());
            }
            let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
            if let Some(obj) = entry.as_object_mut() {
                obj.insert("embedding".to_string(), Value::String(encoded));
            }
        }
    }

    Ok(crate::http::json_response(&body))
}

/// The client's positive `max_tokens` on the exact `/v1/messages` POST route;
/// every other route, or a missing, non-integer or non-positive limit, leaves
/// the stop reason unrewritten.
fn anthropic_messages_max_tokens(
    method: &http::Method,
    endpoint: &str,
    body_json: &Value,
) -> Option<i64> {
    if *method != http::Method::POST || endpoint != "/v1/messages" {
        return None;
    }
    body_json
        .get("max_tokens")
        .and_then(json_as_i64)
        .filter(|limit| *limit > 0)
}

/// Rewrite a `/v1/messages` response body's stop reason when LM Studio
/// reported `max_tokens` for a response that stopped short of the client's
/// requested output limit; a body the rewrite does not apply to keeps the
/// backend's exact bytes.
async fn rewrite_anthropic_stop_reason_response(
    response: reqwest::Response,
    requested_max_tokens: i64,
) -> Result<Response, ProxyError> {
    let status = response.status();
    let headers = response.headers().clone();
    let body = response
        .bytes()
        .await
        .map_err(|e| ProxyError::bad_gateway(&format!("messages response body unreadable: {e}")))?;
    let payload = rewrite_anthropic_stop_reason_body(&body, requested_max_tokens)
        .map(Bytes::from)
        .unwrap_or(body);
    Ok(rebuild_passthrough_response(status, headers, payload))
}

fn determine_passthrough_endpoint_url(
    lmstudio_base_url: &str,
    requested_endpoint: &str,
    _model_resolver: &Arc<ModelResolver>,
) -> String {
    format!("{}{}", lmstudio_base_url, requested_endpoint)
}

async fn forward_raw_response(response: reqwest::Response) -> Result<Response, ProxyError> {
    let status = http::StatusCode::from_u16(response.status().as_u16())
        .map_err(|_| ProxyError::internal_server_error("invalid status code from LM Studio"))?;
    let headers = response.headers().clone();
    let body = Body::from_stream(response.bytes_stream());

    let mut builder = Response::builder().status(status);
    for (name, value) in headers.iter() {
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(value.as_bytes()),
        ) {
            builder = builder.header(hn, hv);
        }
    }

    builder
        .body(body)
        .map_err(|_| ProxyError::internal_server_error("failed to build passthrough response"))
}

/// Render the OpenAI model listing with the proxy's `/api/copy` aliases
/// appended. The backend cannot know an alias (it exists only in the proxy's
/// store), yet a `/v1` client already uses one as a `model` or a
/// `/v1/models/{id}` path, so the listing it browses must show it too.
async fn forward_models_listing(
    response: reqwest::Response,
    virtual_models: &VirtualModelStore,
) -> Result<Response, ProxyError> {
    if !response.status().is_success() {
        return forward_raw_response(response).await;
    }

    let status = response.status();
    let headers = response.headers().clone();
    let body = response
        .bytes()
        .await
        .map_err(|e| ProxyError::bad_gateway(&format!("models listing body unreadable: {e}")))?;
    let aliases = virtual_models.list().await;

    // A body the proxy cannot merge into, or one with no alias to add, keeps
    // the backend's exact bytes; only the response envelope is rebuilt.
    let payload = merge_virtual_models_into_listing(&body, &aliases)
        .map(Bytes::from)
        .unwrap_or(body);
    Ok(rebuild_passthrough_response(status, headers, payload))
}

/// Build the listing body a `/v1` client receives: the backend's own bytes
/// with each `/api/copy` alias appended as an OpenAI model object. The row
/// copies `owned_by` and `created` from the listed entry the alias targets, so
/// it describes that model; an orphan alias (target no longer listed) falls
/// back to the first entry's `owned_by`. Rows are appended in id order because
/// the store's `HashMap` iteration order is process-random. `None` means the
/// body is not a model listing, so the caller forwards the backend's bytes
/// untouched.
fn merge_virtual_models_into_listing(
    body: &[u8],
    aliases: &[VirtualModelEntry],
) -> Option<Vec<u8>> {
    let mut listing: Value = serde_json::from_slice(body).ok()?;
    let data = listing.get_mut("data").and_then(Value::as_array_mut)?;
    let first_owned_by = data
        .first()
        .and_then(|entry| entry.get("owned_by"))
        .cloned();
    let mut sorted_aliases: Vec<&VirtualModelEntry> = aliases.iter().collect();
    sorted_aliases.sort_by(|a, b| a.name.cmp(&b.name));
    let mut merged = false;
    for alias in sorted_aliases {
        let already_listed = data
            .iter()
            .any(|entry| entry.get("id").and_then(Value::as_str) == Some(alias.name.as_str()));
        if already_listed {
            continue;
        }
        let source = data.iter().find(|entry| {
            entry.get("id").and_then(Value::as_str) == Some(alias.target_model_id.as_str())
        });
        // A listed target without `owned_by` leaves the row without one too:
        // the first entry's value describes a different model.
        let owned_by = match source {
            Some(entry) => entry.get("owned_by"),
            None => first_owned_by.as_ref(),
        }
        .cloned();
        let created = source.and_then(|entry| entry.get("created")).cloned();
        let mut row = json!({ "id": alias.name.clone(), "object": "model" });
        if let Some(object) = row.as_object_mut() {
            if let Some(owned_by) = owned_by {
                object.insert("owned_by".to_string(), owned_by);
            }
            if let Some(created) = created {
                object.insert("created".to_string(), created);
            }
        }
        data.push(row);
        merged = true;
    }
    if !merged {
        return None;
    }
    serde_json::to_vec(&listing).ok()
}

/// Response headers that describe the bytes the proxy replaced rather than the
/// payload: hyper frames the replacement body itself, so a copied
/// `transfer-encoding` would abort the connection, and a copied validator
/// (`etag`, `last-modified`) would vouch for bytes no client can fetch.
const REPLACED_BODY_HEADERS: [&str; 12] = [
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "te",
    "trailer",
    "upgrade",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "etag",
    "last-modified",
];

/// Reuse the backend response's status and headers around a replacement body,
/// dropping only the headers [`REPLACED_BODY_HEADERS`] names.
fn rebuild_passthrough_response(
    status: http::StatusCode,
    mut headers: http::HeaderMap,
    body: Bytes,
) -> Response {
    for name in REPLACED_BODY_HEADERS {
        headers.remove(name);
    }
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response
}

#[cfg(test)]
#[path = "../../tests/unit/handlers_lmstudio.rs"]
mod tests;
