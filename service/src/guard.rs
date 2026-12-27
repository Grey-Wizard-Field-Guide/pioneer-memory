//! HTTP request guards for the Datalake Service.
//!
//! Protects local and reachable instances against DNS rebinding, cross-site browser requests,
//! and non-JSON `no-cors` mutations:
//!
//! - Every request must carry a single valid `Host` header naming loopback (`localhost`,
//!   `127.0.0.1`, `[::1]`), the configured bind/allowed host, or (only when bound reachable)
//!   this machine's hostname, `.local`, `.ts.net`, or literal IP on the listening port.
//! - Mutating requests (`POST`, `PUT`, `DELETE`, `PATCH`) reject cross-origin `Origin` headers
//!   and `Sec-Fetch-Site: cross-site`.
//! - Mutating `POST`/`PUT`/`PATCH` routes require `Content-Type: application/json` (or an
//!   explicit media type on `/intake/asset`), blocking browser `no-cors` `text/plain` and form
//!   submissions while keeping empty-body local CLI/service calls working.

use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;

/// Constant-time equality over two byte slices (no early exit on matching lengths).
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Whether the request carries `Authorization: Bearer <expected>` (constant-time comparison).
/// An empty `expected` secret never matches.
pub fn bearer_matches(headers: &HeaderMap, expected: &str) -> bool {
    if expected.is_empty() {
        return false;
    }
    let Some(raw) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let Some(token) = raw.strip_prefix("Bearer ").or_else(|| raw.strip_prefix("bearer ")) else {
        return false;
    };
    ct_eq(token.trim().as_bytes(), expected.as_bytes())
}

/// Host, Origin, and Content-Type validation policy built once per router.
#[derive(Clone, Debug)]
pub struct HostGuard {
    pub port: u16,
    pub bind_host: Option<String>,
    pub reachable: bool,
    pub hostname: String,
    pub allowed_hosts: Vec<String>,
}

impl HostGuard {
    /// Build the guard from the listening port and current process environment (`BIND_ADDR`,
    /// `DT_ALLOWED_HOSTS`, and `/proc/sys/kernel/hostname`).
    pub fn from_env(port: u16) -> Self {
        let bind_addr = std::env::var("BIND_ADDR")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "127.0.0.1".to_string());
        let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let allowed_hosts: Vec<String> = std::env::var("DT_ALLOWED_HOSTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        Self::new(port, &bind_addr, hostname, allowed_hosts)
    }

    /// Pure constructor for deterministic unit tests and runtime startup.
    pub fn new(port: u16, bind_addr: &str, hostname: String, allowed_hosts: Vec<String>) -> Self {
        let bind_norm = bind_addr.trim().to_ascii_lowercase();
        let reachable = matches!(bind_norm.as_str(), "0.0.0.0" | "::" | "[::]");
        let bind_host = if reachable || bind_norm.is_empty() {
            None
        } else if bind_norm.contains(':') && !bind_norm.starts_with('[') {
            Some(format!("[{bind_norm}]"))
        } else {
            Some(bind_norm)
        };
        let hostname = hostname.trim().trim_end_matches('.').to_ascii_lowercase();
        let allowed_hosts = allowed_hosts
            .into_iter()
            .map(|h| h.trim().trim_end_matches('.').to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect();
        Self { port, bind_host, reachable, hostname, allowed_hosts }
    }

    /// Check whether a parsed `(host_lower, opt_port)` authority names this service.
    pub fn authority_allowed(&self, host: &str, port: Option<u16>) -> bool {
        if !self.port_allowed(port) {
            return false;
        }
        if matches!(host, "localhost" | "127.0.0.1" | "[::1]") {
            return true;
        }
        if let Some(bind) = &self.bind_host {
            if host == bind.as_str() {
                return true;
            }
        }
        if self.allowed_hosts.iter().any(|allowed| match port {
            Some(p) => allowed == host || allowed == &format!("{host}:{p}"),
            None => allowed == host,
        }) {
            return true;
        }
        if !self.reachable {
            return false;
        }
        if host.parse::<Ipv4Addr>().is_ok() {
            return true;
        }
        if host.starts_with('[')
            && host.ends_with(']')
            && host[1..host.len() - 1].parse::<Ipv6Addr>().is_ok()
        {
            return true;
        }
        if !self.hostname.is_empty() {
            if host == self.hostname || host == format!("{}.local", self.hostname) {
                return true;
            }
            if host
                .strip_prefix(self.hostname.as_str())
                .and_then(|rest| rest.strip_prefix('.'))
                .and_then(|rest| rest.strip_suffix(".ts.net"))
                .is_some_and(|label| !label.is_empty() && !label.contains('.'))
            {
                return true;
            }
        }
        false
    }

    fn port_allowed(&self, port: Option<u16>) -> bool {
        if self.port == 0 {
            return true;
        }
        match port {
            Some(p) => p == self.port,
            None => self.port == 80 || self.port == 443,
        }
    }

    /// Validate a request's headers, method, and path before reaching any handler.
    pub fn check_request(
        &self,
        method: &Method,
        path: &str,
        uri_authority: Option<&str>,
        headers: &HeaderMap,
    ) -> Result<(), (StatusCode, &'static str, String)> {
        // 1. Validate Host header (and any URI authority) on every request.
        let mut host_values = headers.get_all(header::HOST).iter();
        let first_host = host_values.next();
        if host_values.next().is_some() {
            return Err((
                StatusCode::BAD_REQUEST,
                "multiple_host_headers",
                "request carries more than one Host header".into(),
            ));
        }
        let host_raw = match first_host {
            Some(v) => v.to_str().map_err(|_| {
                (StatusCode::BAD_REQUEST, "bad_host", "Host header is not valid ASCII".to_string())
            })?,
            None => uri_authority.ok_or_else(|| {
                (StatusCode::BAD_REQUEST, "missing_host", "request is missing a Host header".to_string())
            })?,
        };
        let (host_name, host_port) = parse_authority(host_raw).ok_or_else(|| {
            (StatusCode::BAD_REQUEST, "bad_host", "Host header is malformed".to_string())
        })?;
        if let Some(ua) = uri_authority {
            let (u_name, u_port) = parse_authority(ua).ok_or_else(|| {
                (StatusCode::BAD_REQUEST, "bad_host", "request URI authority is malformed".to_string())
            })?;
            if u_name != host_name || u_port != host_port {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "host_mismatch",
                    "request URI authority does not match Host header".into(),
                ));
            }
        }
        if !self.authority_allowed(&host_name, host_port) {
            return Err((
                StatusCode::FORBIDDEN,
                "forbidden_host",
                "Host header is not allowed for this service".into(),
            ));
        }

        // `/work` replaces the active Memory Builder stream and returns in-hand jobs to pending.
        // Native Memory Builder never sends browser headers, so refuse browser requests here.
        if path == "/work" {
            if headers.contains_key(header::ORIGIN) || headers.contains_key("sec-fetch-site") {
                return Err((
                    StatusCode::FORBIDDEN,
                    "forbidden_browser_request",
                    "browser requests to /work are refused".into(),
                ));
            }
            return Ok(());
        }

        // `/pass/run` and `/cleanup/run` are invoked server-to-server by Gateway or local CLI,
        // never directly from a browser tab, so refuse any request carrying browser headers.
        if matches!(path, "/pass/run" | "/cleanup/run")
            && (headers.contains_key(header::ORIGIN) || headers.contains_key("sec-fetch-site"))
        {
            return Err((
                StatusCode::FORBIDDEN,
                "forbidden_browser_request",
                "browser requests to /pass/run and /cleanup/run are refused".into(),
            ));
        }

        // `GET /backup/status` carries local filesystem metadata; block cross-site/cross-origin browser reads.
        if path == "/backup/status" {
            if headers
                .get_all("sec-fetch-site")
                .iter()
                .filter_map(|v| v.to_str().ok())
                .any(|v| v.trim().eq_ignore_ascii_case("cross-site"))
            {
                return Err((
                    StatusCode::FORBIDDEN,
                    "cross_site_request",
                    "cross-site browser requests to /backup/status are refused".into(),
                ));
            }
            if let Some(origin_hdr) = headers.get(header::ORIGIN) {
                let origin_str = origin_hdr.to_str().map_err(|_| {
                    (StatusCode::FORBIDDEN, "forbidden_origin", "Origin header is not valid ASCII".to_string())
                })?;
                let (orig_host, orig_port) = parse_origin(origin_str).ok_or_else(|| {
                    (StatusCode::FORBIDDEN, "forbidden_origin", "Origin header is refused".to_string())
                })?;
                if !self.authority_allowed(&orig_host, orig_port)
                    || orig_host != host_name
                    || orig_port != host_port
                {
                    return Err((
                        StatusCode::FORBIDDEN,
                        "forbidden_origin",
                        "cross-origin requests to /backup/status are refused".into(),
                    ));
                }
            }
            return Ok(());
        }

        if !is_mutating(method) {
            return Ok(());
        }

        // 2. Reject cross-site browser requests on mutating methods.
        if headers
            .get_all("sec-fetch-site")
            .iter()
            .filter_map(|v| v.to_str().ok())
            .any(|v| v.trim().eq_ignore_ascii_case("cross-site"))
        {
            return Err((
                StatusCode::FORBIDDEN,
                "cross_site_request",
                "cross-site browser requests are refused".into(),
            ));
        }

        let mut origin_values = headers.get_all(header::ORIGIN).iter();
        if let Some(origin_hdr) = origin_values.next() {
            if origin_values.next().is_some() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "multiple_origin_headers",
                    "request carries more than one Origin header".into(),
                ));
            }
            let origin_str = origin_hdr.to_str().map_err(|_| {
                (StatusCode::FORBIDDEN, "forbidden_origin", "Origin header is not valid ASCII".to_string())
            })?;
            let (orig_host, orig_port) = parse_origin(origin_str).ok_or_else(|| {
                (StatusCode::FORBIDDEN, "forbidden_origin", "Origin header is refused".to_string())
            })?;
            if !self.authority_allowed(&orig_host, orig_port)
                || orig_host != host_name
                || orig_port != host_port
            {
                return Err((
                    StatusCode::FORBIDDEN,
                    "forbidden_origin",
                    "cross-origin mutating requests are refused".into(),
                ));
            }
        }

        // 3. Require explicit Content-Type on POST/PUT/PATCH routes.
        if matches!(*method, Method::POST | Method::PUT | Method::PATCH) {
            let has_browser_headers =
                headers.contains_key(header::ORIGIN) || headers.contains_key("sec-fetch-site");
            let has_body = headers.contains_key(header::TRANSFER_ENCODING)
                || headers
                    .get(header::CONTENT_LENGTH)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .is_some_and(|n| n > 0);
            let content_type = headers
                .get(header::CONTENT_TYPE)
                .map(|v| {
                    v.to_str()
                        .map(media_type)
                        .map_err(|_| {
                            (
                                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                                "unsupported_content_type",
                                "Content-Type header is not valid ASCII".to_string(),
                            )
                        })
                })
                .transpose()?;

            if path == "/intake/asset" {
                match content_type {
                    None => {
                        return Err((
                            StatusCode::UNSUPPORTED_MEDIA_TYPE,
                            "missing_content_type",
                            "POST /intake/asset requires a Content-Type header".into(),
                        ));
                    }
                    Some(ct) if ct.is_empty() => {
                        return Err((
                            StatusCode::UNSUPPORTED_MEDIA_TYPE,
                            "missing_content_type",
                            "POST /intake/asset requires a non-empty Content-Type header".into(),
                        ));
                    }
                    Some(ct)
                        if has_browser_headers
                            && matches!(
                                ct.as_str(),
                                "text/plain" | "application/x-www-form-urlencoded" | "multipart/form-data"
                            ) =>
                    {
                        return Err((
                            StatusCode::UNSUPPORTED_MEDIA_TYPE,
                            "unsupported_content_type",
                            "browser uploads must use a non-safelisted binary Content-Type".into(),
                        ));
                    }
                    Some(_) => {}
                }
            } else if path == "/backup/run" {
                match content_type {
                    Some(ct) if ct == "application/json" || ct.ends_with("+json") => {}
                    Some(_) => {
                        return Err((
                            StatusCode::UNSUPPORTED_MEDIA_TYPE,
                            "unsupported_content_type",
                            "POST /backup/run requires Content-Type: application/json".into(),
                        ));
                    }
                    None => {
                        return Err((
                            StatusCode::UNSUPPORTED_MEDIA_TYPE,
                            "missing_content_type",
                            "POST /backup/run requires Content-Type: application/json".into(),
                        ));
                    }
                }
            } else {
                match content_type {
                    Some(ct) if ct == "application/json" || ct.ends_with("+json") => {}
                    Some(_) => {
                        return Err((
                            StatusCode::UNSUPPORTED_MEDIA_TYPE,
                            "unsupported_content_type",
                            "mutating routes require Content-Type: application/json".into(),
                        ));
                    }
                    None if has_body || has_browser_headers => {
                        return Err((
                            StatusCode::UNSUPPORTED_MEDIA_TYPE,
                            "missing_content_type",
                            "mutating routes require Content-Type: application/json".into(),
                        ));
                    }
                    None => {}
                }
            }
        }

        Ok(())
    }
}

fn is_mutating(method: &Method) -> bool {
    matches!(*method, Method::POST | Method::PUT | Method::DELETE | Method::PATCH)
}

fn media_type(raw: &str) -> String {
    raw.split(';').next().unwrap_or("").trim().to_ascii_lowercase()
}

/// Parse an HTTP `Host` / authority string into `(normalized_host, optional_port)`.
pub fn parse_authority(raw: &str) -> Option<(String, Option<u16>)> {
    let s = raw.trim();
    if s.is_empty()
        || s.bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace() || matches!(b, b'/' | b'\\' | b'@' | b'?' | b'#'))
    {
        return None;
    }
    if s.starts_with('[') {
        let end = s.find(']')?;
        let bracketed = &s[..=end];
        let inner = &s[1..end];
        inner.parse::<Ipv6Addr>().ok()?;
        let rest = &s[end + 1..];
        let port = if rest.is_empty() {
            None
        } else {
            let p = rest.strip_prefix(':')?;
            if p.is_empty() {
                return None;
            }
            Some(p.parse::<u16>().ok()?)
        };
        return Some((bracketed.to_ascii_lowercase(), port));
    }
    let (name, port) = match s.rsplit_once(':') {
        Some((h, p)) => {
            if h.contains(':') || p.is_empty() {
                return None;
            }
            (h, Some(p.parse::<u16>().ok()?))
        }
        None => (s, None),
    };
    let name = name.strip_suffix('.').unwrap_or(name).to_ascii_lowercase();
    if name.is_empty() || name.ends_with('.') {
        return None;
    }
    Some((name, port))
}

fn parse_origin(raw: &str) -> Option<(String, Option<u16>)> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("null") {
        return None;
    }
    let rest = s.strip_prefix("http://").or_else(|| s.strip_prefix("https://"))?;
    parse_authority(rest)
}

/// Axum middleware applying [`HostGuard`] to every route.
pub async fn enforce(State(guard): State<Arc<HostGuard>>, req: Request, next: Next) -> Response {
    let uri_authority = req.uri().authority().map(|a| a.as_str());
    if let Err((status, code, message)) =
        guard.check_request(req.method(), req.uri().path(), uri_authority, req.headers())
    {
        return (status, Json(json!({ "error": code, "message": message }))).into_response();
    }
    next.run(req).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn hdrs(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut m = HeaderMap::new();
        for (k, v) in pairs {
            m.append(
                header::HeaderName::from_bytes(k.as_bytes()).unwrap(),
                HeaderValue::from_str(v).unwrap(),
            );
        }
        m
    }

    #[test]
    fn loopback_host_allows_local_and_rejects_dns_rebind() {
        let g = HostGuard::new(8701, "127.0.0.1", "myhost".into(), vec![]);
        for ok in ["127.0.0.1:8701", "localhost:8701", "LOCALHOST.:8701", "[::1]:8701"] {
            assert!(
                g.check_request(&Method::GET, "/health", None, &hdrs(&[("host", ok)])).is_ok(),
                "{ok} should pass"
            );
        }
        for bad in [
            "evil.example:8701",
            "127.0.0.1.evil.example:8701",
            "localhost.evil.example:8701",
            "127.0.0.1:9999",
            "10.0.0.2:8701",
        ] {
            let err = g.check_request(&Method::GET, "/health", None, &hdrs(&[("host", bad)])).unwrap_err();
            assert_eq!(err.0, StatusCode::FORBIDDEN, "{bad} should be 403");
        }
    }

    #[test]
    fn reachable_host_allows_hostname_ip_and_tailnet_but_blocks_rebind() {
        let g = HostGuard::new(8701, "0.0.0.0", "workstation".into(), vec![]);
        for ok in [
            "127.0.0.1:8701",
            "workstation:8701",
            "workstation.local:8701",
            "workstation.tail1234.ts.net:8701",
            "10.0.0.2:8701",
            "[::1]:8701",
        ] {
            assert!(
                g.check_request(&Method::GET, "/health", None, &hdrs(&[("host", ok)])).is_ok(),
                "{ok} should pass when reachable"
            );
        }
        for bad in [
            "evil.example:8701",
            "workstation.a.b.ts.net:8701",
            "workstation:9999",
            "10.0.0.2:9999",
        ] {
            let err = g.check_request(&Method::GET, "/health", None, &hdrs(&[("host", bad)])).unwrap_err();
            assert_eq!(err.0, StatusCode::FORBIDDEN, "{bad} should be 403");
        }
    }

    #[test]
    fn mutating_routes_block_cross_origin_and_non_json_post() {
        let g = HostGuard::new(8701, "127.0.0.1", "myhost".into(), vec![]);
        // Cross-origin no-cors fetch with text/plain
        let err = g
            .check_request(
                &Method::POST,
                "/intake/session",
                None,
                &hdrs(&[
                    ("host", "127.0.0.1:8701"),
                    ("origin", "https://evil.example"),
                    ("content-type", "text/plain"),
                ]),
            )
            .unwrap_err();
        assert_eq!(err.0, StatusCode::FORBIDDEN);

        // text/plain POST even without Origin is rejected with 415
        let err = g
            .check_request(
                &Method::POST,
                "/intake/session",
                None,
                &hdrs(&[("host", "127.0.0.1:8701"), ("content-type", "text/plain")]),
            )
            .unwrap_err();
        assert_eq!(err.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);

        // Non-empty body with no Content-Type is rejected with 415
        let err = g
            .check_request(
                &Method::POST,
                "/intake/session",
                None,
                &hdrs(&[("host", "127.0.0.1:8701"), ("content-length", "20")]),
            )
            .unwrap_err();
        assert_eq!(err.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);

        // Same-origin browser POST with application/json passes
        assert!(g
            .check_request(
                &Method::POST,
                "/intake/session",
                None,
                &hdrs(&[
                    ("host", "127.0.0.1:8701"),
                    ("origin", "http://127.0.0.1:8701"),
                    ("content-type", "application/json; charset=utf-8"),
                ]),
            )
            .is_ok());

        // Empty-body local CLI POST without Origin/Content-Type (e.g., /queue/:stage/pause) passes
        assert!(g
            .check_request(
                &Method::POST,
                "/queue/narrate/pause",
                None,
                &hdrs(&[("host", "127.0.0.1:8701")]),
            )
            .is_ok());

        // Browser empty-body POST without Content-Type is rejected
        let err = g
            .check_request(
                &Method::POST,
                "/queue/narrate/pause",
                None,
                &hdrs(&[("host", "127.0.0.1:8701"), ("origin", "http://127.0.0.1:8701")]),
            )
            .unwrap_err();
        assert_eq!(err.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);

        // /intake/asset requires Content-Type and accepts explicit binary upload types
        assert!(g
            .check_request(
                &Method::POST,
                "/intake/asset",
                None,
                &hdrs(&[("host", "127.0.0.1:8701"), ("content-type", "image/png")]),
            )
            .is_ok());
        let err = g
            .check_request(
                &Method::POST,
                "/intake/asset",
                None,
                &hdrs(&[("host", "127.0.0.1:8701")]),
            )
            .unwrap_err();
        assert_eq!(err.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);

        // GET /work rejects browser requests (Sec-Fetch-Site or Origin) while allowing native clients.
        assert!(g
            .check_request(
                &Method::GET,
                "/work",
                None,
                &hdrs(&[("host", "127.0.0.1:8701"), ("accept", "text/event-stream")]),
            )
            .is_ok());
        for browser_hdrs in [
            vec![("host", "127.0.0.1:8701"), ("sec-fetch-site", "cross-site")],
            vec![("host", "127.0.0.1:8701"), ("origin", "https://evil.example")],
            vec![("host", "127.0.0.1:8701"), ("origin", "http://127.0.0.1:8701")],
        ] {
            let err = g
                .check_request(&Method::GET, "/work", None, &hdrs(&browser_hdrs))
                .unwrap_err();
            assert_eq!(err.0, StatusCode::FORBIDDEN, "browser GET /work must be 403: {browser_hdrs:?}");
        }

        // POST /pass/run and POST /cleanup/run allow clean server-to-server requests (empty or JSON)
        // and reject browser headers (Origin or Sec-Fetch-Site) and non-JSON bodies.
        for path in ["/pass/run", "/cleanup/run"] {
            assert!(g
                .check_request(&Method::POST, path, None, &hdrs(&[("host", "127.0.0.1:8701")]))
                .is_ok());
            assert!(g
                .check_request(
                    &Method::POST,
                    path,
                    None,
                    &hdrs(&[
                        ("host", "127.0.0.1:8701"),
                        ("content-type", "application/json"),
                        ("content-length", "2"),
                    ]),
                )
                .is_ok());
            let err = g
                .check_request(
                    &Method::POST,
                    path,
                    None,
                    &hdrs(&[
                        ("host", "127.0.0.1:8701"),
                        ("content-type", "text/plain"),
                        ("content-length", "2"),
                    ]),
                )
                .unwrap_err();
            assert_eq!(err.0, StatusCode::UNSUPPORTED_MEDIA_TYPE, "non-JSON {path} must be 415");
            for browser_hdrs in [
                vec![("host", "127.0.0.1:8701"), ("sec-fetch-site", "same-origin")],
                vec![("host", "127.0.0.1:8701"), ("sec-fetch-site", "cross-site")],
                vec![("host", "127.0.0.1:8701"), ("origin", "https://evil.example")],
                vec![("host", "127.0.0.1:8701"), ("origin", "http://127.0.0.1:8701")],
            ] {
                let err = g
                    .check_request(&Method::POST, path, None, &hdrs(&browser_hdrs))
                    .unwrap_err();
                assert_eq!(err.0, StatusCode::FORBIDDEN, "browser POST {path} must be 403: {browser_hdrs:?}");
            }
        }
    }
}
