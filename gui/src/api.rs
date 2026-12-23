//! The GUI's only door: the service's HTTP api at relative URLs (section 4.7).
//!
//! Every answer arrives as `serde_json::Value` and is read with the helpers below, so the shapes
//! of section 5.1 are not written out twice.

use gloo_net::http::Request;
use serde_json::Value;

/// A GET that returns the parsed body, or the service's error as plain words.
pub async fn get(url: &str) -> Result<Value, String> {
    let resp = Request::get(url).send().await.map_err(|e| e.to_string())?;
    let status = resp.status();
    let text = resp.text().await.map_err(|e| e.to_string())?;
    let value: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    if (200..300).contains(&status) {
        Ok(value)
    } else {
        Err(message_of(status, &value, &text))
    }
}

/// A GET of a plain-text body: a job's log.
pub async fn get_text(url: &str) -> Result<String, String> {
    let resp = Request::get(url).send().await.map_err(|e| e.to_string())?;
    resp.text().await.map_err(|e| e.to_string())
}

/// A POST with a JSON body.
pub async fn post(url: &str, body: Value) -> Result<Value, String> {
    let resp = Request::post(url)
        .header("content-type", "application/json")
        .body(body.to_string())
        .map_err(|e| e.to_string())?
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status();
    let text = resp.text().await.map_err(|e| e.to_string())?;
    let value: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    if (200..300).contains(&status) {
        Ok(value)
    } else {
        Err(message_of(status, &value, &text))
    }
}

/// A PUT with a JSON body.
pub async fn put(url: &str, body: Value) -> Result<Value, String> {
    let resp = Request::put(url)
        .header("content-type", "application/json")
        .body(body.to_string())
        .map_err(|e| e.to_string())?
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let text = resp.text().await.map_err(|e| e.to_string())?;
    Ok(serde_json::from_str(&text).unwrap_or(Value::Null))
}

/// A DELETE.
pub async fn delete(url: &str) -> Result<Value, String> {
    let resp = Request::delete(url).send().await.map_err(|e| e.to_string())?;
    let text = resp.text().await.map_err(|e| e.to_string())?;
    Ok(serde_json::from_str(&text).unwrap_or(Value::Null))
}

/// The service's error, spelled the way the page shows it: the code, then the plain words.
fn message_of(status: u16, value: &Value, raw: &str) -> String {
    let code = value.get("error").and_then(|v| v.as_str()).unwrap_or("");
    let message = value.get("message").and_then(|v| v.as_str()).unwrap_or(raw);
    if code.is_empty() {
        format!("HTTP {status}: {message}")
    } else {
        format!("{status} {code} — {message}")
    }
}

/// Wait, in the browser's own clock: the Manager polls on it.
pub async fn sleep_ms(ms: u32) {
    gloo_timers::future::TimeoutFuture::new(ms).await;
}
