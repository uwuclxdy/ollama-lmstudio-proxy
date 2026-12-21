// Integration tests for POST /api/web_fetch.
//
// web_fetch uses its OWN HTTP client against an arbitrary URL (not LM Studio),
// so these tests point it at the same wiremock server (`p.mock`) to stay
// hermetic — no real network egress.

use serde_json::{Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, ResponseTemplate};

use crate::common::{spawn_proxy, spawn_proxy_strict_ssrf};

const PAGE_HTML: &str = r##"<html><head><title>Test &amp; Page</title></head>
<body><h1>Heading</h1><p>Some text.</p>
<a href="/relative">Rel</a>
<a href="https://external.example/x">Ext</a>
<a href="#frag">Frag</a>
<a href="mailto:a@b.com">Mail</a>
</body></html>"##;

#[tokio::test]
async fn web_fetch_returns_title_content_and_links() {
    let p = spawn_proxy().await;
    Mock::given(method("GET"))
        .and(path("/page"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(PAGE_HTML.as_bytes(), "text/html"))
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/api/web_fetch"))
        .json(&json!({ "url": format!("{}/page", p.mock.uri()) }))
        .send()
        .await
        .expect("POST /api/web_fetch");

    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.expect("json body");

    assert_eq!(body["title"], json!("Test & Page"));

    let content = body["content"].as_str().expect("content string");
    assert!(
        content.contains("Heading"),
        "markdown content should include the heading: {content}"
    );
    assert_eq!(
        content,
        "Test & Page\n\n# Heading\n\nSome text.\n\n[Rel](/relative) [Ext](https://external.example/x) [Frag](#frag) [Mail](mailto:a@b.com)",
        "HTML content must stay byte-identical; got {body}"
    );

    let links: Vec<String> = body["links"]
        .as_array()
        .expect("links array")
        .iter()
        .map(|v| v.as_str().unwrap_or_default().to_string())
        .collect();
    // Relative link resolves against the fetched URL; the external one is kept;
    // fragment and mailto are dropped.
    assert!(
        links.contains(&format!("{}/relative", p.mock.uri())),
        "relative link must resolve absolute: {links:?}"
    );
    assert!(
        links.contains(&"https://external.example/x".to_string()),
        "external link must be present: {links:?}"
    );
    assert!(
        !links
            .iter()
            .any(|l| l.contains("mailto") || l.contains('#')),
        "mailto/fragment links must be dropped: {links:?}"
    );
    assert_eq!(
        links,
        vec![
            format!("{}/relative", p.mock.uri()),
            "https://external.example/x".to_string(),
        ],
        "links must be the same ordered array of absolute http(s) URLs; got {links:?}"
    );
}

#[tokio::test]
async fn web_fetch_missing_url_returns_400() {
    let p = spawn_proxy().await;
    let resp = p
        .client
        .post(p.url("/api/web_fetch"))
        .json(&json!({ "not_url": "x" }))
        .send()
        .await
        .expect("POST /api/web_fetch");
    assert_eq!(resp.status().as_u16(), 400);
}

#[tokio::test]
async fn web_fetch_rejects_non_http_scheme_with_400() {
    let p = spawn_proxy().await;
    let resp = p
        .client
        .post(p.url("/api/web_fetch"))
        .json(&json!({ "url": "ftp://example.com/file" }))
        .send()
        .await
        .expect("POST /api/web_fetch");
    assert_eq!(resp.status().as_u16(), 400);
}

#[tokio::test]
async fn web_fetch_upstream_error_returns_502() {
    let p = spawn_proxy().await;
    Mock::given(method("GET"))
        .and(path("/missing"))
        .respond_with(ResponseTemplate::new(404))
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/api/web_fetch"))
        .json(&json!({ "url": format!("{}/missing", p.mock.uri()) }))
        .send()
        .await
        .expect("POST /api/web_fetch");
    assert_eq!(resp.status().as_u16(), 502);
}

// With the SSRF guard ON (default; `--allow-private-fetch` off), a loopback
// target is rejected with 400 before any connection is attempted.
#[tokio::test]
async fn web_fetch_ssrf_guard_blocks_loopback() {
    let p = spawn_proxy_strict_ssrf().await;
    let resp = p
        .client
        .post(p.url("/api/web_fetch"))
        .json(&json!({ "url": "http://127.0.0.1:9/" }))
        .send()
        .await
        .expect("POST /api/web_fetch");
    assert_eq!(
        resp.status().as_u16(),
        400,
        "loopback must be refused by the SSRF guard"
    );
}

#[tokio::test]
async fn web_fetch_upstream_500_returns_502() {
    let p = spawn_proxy().await;
    Mock::given(method("GET"))
        .and(path("/boom"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/api/web_fetch"))
        .json(&json!({ "url": format!("{}/boom", p.mock.uri()) }))
        .send()
        .await
        .expect("POST /api/web_fetch");
    assert_eq!(resp.status().as_u16(), 502);
}

// Relative links must resolve against the POST-redirect URL, not the original.
#[tokio::test]
async fn web_fetch_resolves_links_against_post_redirect_url() {
    let p = spawn_proxy().await;
    let end = format!("{}/dir2/end", p.mock.uri());

    Mock::given(method("GET"))
        .and(path("/dir1/start"))
        .respond_with(ResponseTemplate::new(302).insert_header("location", end.as_str()))
        .mount(&p.mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/dir2/end"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(
                r#"<html><head><title>End</title></head><body><a href="child">c</a></body></html>"#
                    .as_bytes(),
                "text/html",
            ),
        )
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/api/web_fetch"))
        .json(&json!({ "url": format!("{}/dir1/start", p.mock.uri()) }))
        .send()
        .await
        .expect("POST /api/web_fetch redirect");

    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.expect("json body");
    let links: Vec<String> = body["links"]
        .as_array()
        .expect("links array")
        .iter()
        .map(|v| v.as_str().unwrap_or_default().to_string())
        .collect();
    assert!(
        links.contains(&format!("{}/dir2/child", p.mock.uri())),
        "relative link must resolve against the post-redirect URL (/dir2/), got: {links:?}"
    );
}

#[tokio::test]
async fn web_fetch_json_body_returned_verbatim_not_markdownified() {
    let p = spawn_proxy().await;
    let json_payload = r#"{"a":1,"b":["x","y"],"c":"a\\path"}"#;
    Mock::given(method("GET"))
        .and(path("/data.json"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(json_payload.as_bytes(), "application/json"),
        )
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/api/web_fetch"))
        .json(&json!({ "url": format!("{}/data.json", p.mock.uri()) }))
        .send()
        .await
        .expect("POST /api/web_fetch json");

    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.expect("json body");
    assert_eq!(
        body["content"].as_str().expect("content string"),
        json_payload,
        "a non-HTML body must pass through verbatim, not html→markdown escaped; got {body}"
    );
    assert_eq!(body["title"], json!(""));
    assert_eq!(
        body,
        json!({
            "title": "",
            "content": json_payload,
            "links": null,
        }),
        "a non-HTML body must pass through verbatim with links: null; got {body}"
    );
}

// Regression: `is_html` matches on `contains("text/html")`, not equality, so a
// charset parameter must not fall through to the verbatim non-HTML path.
#[tokio::test]
async fn web_fetch_html_with_charset_param_is_markdownified() {
    let p = spawn_proxy().await;
    Mock::given(method("GET"))
        .and(path("/charset"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(PAGE_HTML.as_bytes(), "text/html; charset=utf-8"),
        )
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/api/web_fetch"))
        .json(&json!({ "url": format!("{}/charset", p.mock.uri()) }))
        .send()
        .await
        .expect("POST /api/web_fetch charset");

    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.expect("json body");
    assert_eq!(body["title"], json!("Test & Page"));
    let content = body["content"].as_str().expect("content string");
    assert!(
        !content.contains("<h1>"),
        "'text/html; charset=utf-8' must still be html->markdown converted, not passed through raw: {content}"
    );
    assert!(
        content.contains("Heading"),
        "markdown content missing: {content}"
    );
}

// Regression: a missing Content-Type header takes the `content_type.is_empty()`
// branch of `is_html`, which is currently reached by no test.
#[tokio::test]
async fn web_fetch_missing_content_type_is_markdownified() {
    let p = spawn_proxy().await;
    Mock::given(method("GET"))
        .and(path("/no-content-type"))
        // Empty mime means wiremock sets NO Content-Type header at all (see
        // `ResponseTemplate::generate_response`, which skips the insert when
        // the mime string is empty) — not "wrong mime", genuinely absent.
        .respond_with(ResponseTemplate::new(200).set_body_raw(PAGE_HTML.as_bytes(), ""))
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/api/web_fetch"))
        .json(&json!({ "url": format!("{}/no-content-type", p.mock.uri()) }))
        .send()
        .await
        .expect("POST /api/web_fetch no content-type");

    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.expect("json body");
    assert_eq!(body["title"], json!("Test & Page"));
    let content = body["content"].as_str().expect("content string");
    assert!(
        !content.contains("<h1>"),
        "an absent content-type header must still be html->markdown converted: {content}"
    );
    assert!(
        content.contains("Heading"),
        "markdown content missing: {content}"
    );
}

// An HTML page without anchors has no links available: `links` is null, and
// `title`/`content` are unchanged.
#[tokio::test]
async fn web_fetch_html_without_anchors_returns_null_links() {
    let p = spawn_proxy().await;
    let page = r#"<html><head><title>Quiet Page</title></head><body><h1>Quiet</h1><p>No anchors here.</p></body></html>"#;
    Mock::given(method("GET"))
        .and(path("/quiet"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(page.as_bytes(), "text/html"))
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/api/web_fetch"))
        .json(&json!({ "url": format!("{}/quiet", p.mock.uri()) }))
        .send()
        .await
        .expect("POST /api/web_fetch no anchors");

    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.expect("json body");
    assert_eq!(
        body,
        json!({
            "title": "Quiet Page",
            "content": "Quiet Page\n\n# Quiet\n\nNo anchors here.",
            "links": null,
        }),
        "an HTML page without anchors must keep title/content and report links: null; got {body}"
    );
}

// Anchors that all filter out (fragment, mailto:, non-http schemes, empty)
// leave no links available, so `links` is null.
#[tokio::test]
async fn web_fetch_html_with_only_filtered_anchors_returns_null_links() {
    let p = spawn_proxy().await;
    let page = r##"<html><head><title>Filtered Links</title></head><body><a href="#section">fragment</a><a href="mailto:someone@example.com">mail</a><a href="tel:+15555">tel</a><a href="javascript:void(0)">js</a><a href="ftp://example.com/file">ftp</a><a href="">empty</a></body></html>"##;
    Mock::given(method("GET"))
        .and(path("/filtered"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(page.as_bytes(), "text/html"))
        .mount(&p.mock)
        .await;

    let resp = p
        .client
        .post(p.url("/api/web_fetch"))
        .json(&json!({ "url": format!("{}/filtered", p.mock.uri()) }))
        .send()
        .await
        .expect("POST /api/web_fetch filtered anchors");

    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.expect("json body");
    assert_eq!(
        body,
        json!({
            "title": "Filtered Links",
            "content": "Filtered Links\n\n[fragment](#section)[mail](mailto:someone@example.com)[tel](tel:+15555)[js](javascript:void\\(0\\))[ftp](ftp://example.com/file)[empty]()",
            "links": null,
        }),
        "an HTML page whose anchors all filter out must keep title/content and report links: null; got {body}"
    );
}
