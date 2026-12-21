use super::*;
use std::error::Error;
use tokio_util::sync::CancellationToken;

// ── CancellableRequest construction ─────────────────────────────────────────

#[tokio::test]
async fn token_accessor_returns_same_token() {
    let client = reqwest::Client::new();
    let token = CancellationToken::new();
    let req = CancellableRequest::new(&client, token.clone());
    // The returned token must be the same logical token (cancel one, other sees it).
    req.token().cancel();
    assert!(token.is_cancelled(), "token() must expose the shared token");
}

#[tokio::test]
async fn new_with_fresh_token_is_not_cancelled() {
    let client = reqwest::Client::new();
    let token = CancellationToken::new();
    let req = CancellableRequest::new(&client, token);
    assert!(!req.token().is_cancelled());
}

// ── handle_json_response error-path coverage (no live network) ───────────────
//
// These tests exercise the response-parsing logic by constructing synthetic
// reqwest::Response objects.  The live request-execution paths
// (make_request, make_raw_request) require a running HTTP server and are
// therefore covered by integration tests only.

fn synthetic_response(status: u16, body: &str) -> reqwest::Response {
    reqwest::Response::from(
        http::Response::builder()
            .status(status)
            .body(body.to_string())
            .expect("build synthetic response"),
    )
}

#[tokio::test]
async fn non_json_error_body_preserves_upstream_status() {
    // A 429 with a non-JSON body must keep its status, not collapse to 500
    // (matches the streaming path's reject_pre_stream_error).
    let resp = synthetic_response(429, "Too Many Requests — plain text, not JSON");
    let err = handle_json_response(resp, CancellationToken::new())
        .await
        .expect_err("a 429 must surface as an error");
    assert_eq!(
        err.status_code, 429,
        "a non-JSON error body must preserve the upstream status"
    );
}

#[tokio::test]
async fn non_json_success_body_stays_500() {
    // Garbage on a 2xx is a genuine backend fault → still 500.
    let resp = synthetic_response(200, "definitely not json");
    let err = handle_json_response(resp, CancellationToken::new())
        .await
        .expect_err("garbage on a 200 is a real 500");
    assert_eq!(err.status_code, 500);
}

#[tokio::test]
async fn json_error_body_keeps_status_and_message() {
    let resp = synthetic_response(400, r#"{"error":{"message":"bad request from backend"}}"#);
    let err = handle_json_response(resp, CancellationToken::new())
        .await
        .expect_err("400 error");
    assert_eq!(err.status_code, 400);
    assert!(
        err.message.contains("bad request from backend"),
        "message must carry the backend detail; got {}",
        err.message
    );
}

// ── decode failures name serde's cause: reqwest's Display omits it ──────────

// The synthetic response's url, as reqwest's Display embeds it in the message.
const NO_URL: &str = "http://no.url.provided.local/";

#[tokio::test]
async fn non_json_success_body_names_serdes_cause() {
    let resp = synthetic_response(200, "<html>not json</html>");
    let err = handle_json_response(resp, CancellationToken::new())
        .await
        .expect_err("HTML on a 200 fails decoding");
    assert_eq!(
        err.message,
        format!(
            "invalid JSON from LM Studio: error decoding response body for url ({NO_URL}): \
             expected value at line 1 column 1"
        )
    );
}

#[tokio::test]
async fn empty_success_body_names_serdes_eof_cause() {
    let resp = synthetic_response(200, "");
    let err = handle_json_response(resp, CancellationToken::new())
        .await
        .expect_err("an empty body on a 200 fails decoding");
    assert_eq!(
        err.message,
        format!(
            "invalid JSON from LM Studio: error decoding response body for url ({NO_URL}): \
             EOF while parsing a value at line 1 column 0"
        )
    );
}

#[tokio::test]
async fn truncated_body_keeps_todays_message_and_appends_the_body_cause() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // The backend answers 200 with a Content-Length it never delivers: the
    // connection closes mid-body.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the stub backend");
    let addr = listener.local_addr().expect("bound address");
    let backend = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept");
        // Drain the request first: a close with unread input resets the
        // connection instead of finishing it.
        let mut request = Vec::new();
        let mut byte = [0u8; 1];
        while !request.ends_with(b"\r\n\r\n") {
            let read = socket.read(&mut byte).await.expect("read the request");
            assert!(read == 1, "the client closed before sending its request");
            request.push(byte[0]);
        }
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 64\r\nContent-Type: application/json\r\n\r\n\
                  {\"models\": [",
            )
            .await
            .expect("write a partial body");
        socket.shutdown().await.expect("close mid-body");
    });

    let resp = reqwest::Client::new()
        .get(format!("http://{addr}/api/v1/models"))
        .send()
        .await
        .expect("the headers arrive");
    let err = handle_json_response(resp, CancellationToken::new())
        .await
        .expect_err("a body cut short fails decoding");
    backend.await.expect("the stub backend ran");

    // reqwest's Display, then hyper's (`Kind::Body`), then the h1 decoder's
    // `IncompleteBody`, each reached through `source()`.
    assert_eq!(
        err.message,
        format!(
            "invalid JSON from LM Studio: error decoding response body for url \
             (http://{addr}/api/v1/models): error reading a body from connection: \
             end of file before message length reached"
        )
    );
}

#[tokio::test]
async fn reqwest_error_without_a_source_keeps_its_display() {
    // `error_for_status` builds a status error with no cause: nothing to append.
    let err = synthetic_response(404, "")
        .error_for_status()
        .expect_err("a 404 is an error");
    assert!(
        err.source().is_none(),
        "fixture: a status error carries no cause"
    );
    assert_eq!(
        error_chain(&err),
        format!("HTTP status client error (404 Not Found) for url ({NO_URL})")
    );
}
