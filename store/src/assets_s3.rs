//! S3-native `assets` object storage.
//!
//! Raw attachment bytes live directly as standard, content-addressed S3 objects under
//! `assets/<sha256>` in the instance's standard S3 assets bucket (`S3_ASSETS_BUCKET`, defaulting
//! to `<S3_BUCKET>-assets`), with real `Content-Type` and `x-amz-meta-*` headers so any
//! S3-capable tool or ecosystem can read files directly without going through Lance.
//!
//! Uses `object_store = "=0.13.2"` (already linked into `store` via `lancedb`/`lance-io`) with
//! explicit path-style HTTP requests (`.with_virtual_hosted_style_request(false)`) for SeaweedFS.

use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use futures::stream::BoxStream;
use futures::TryStreamExt;
use object_store::aws::AmazonS3Builder;
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use object_store::{
    Attribute, Attributes, ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload,
};
use sha2::{Digest, Sha256};
use tokio::io::AsyncReadExt;

use crate::{Error, StoreConfig};

/// SHA-256 of an empty HTTP request body (used by SigV4 `GET` / `CreateBucket` `PUT`).
const EMPTY_BODY_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

/// Outcome of [`AssetS3::ensure_accessible_on_startup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BucketEnsureOutcome {
    /// The bucket already existed and responded `200 OK` to `ListObjectsV2`.
    Existing,
    /// The bucket returned `404 NoSuchBucket`, was created once via `CreateBucket`, and verified accessible.
    Created,
}

#[derive(Clone)]
struct S3Endpoint {
    endpoint: String,
    access_key: String,
    secret_key: String,
    region: String,
    http: reqwest::Client,
}

/// Uploads larger than 16 MiB stream through S3 multipart upload in 8 MiB parts so RAM stays bounded.
pub const MULTIPART_THRESHOLD: usize = 16 * 1024 * 1024;
/// Part size for streaming multipart uploads (8 MiB, above S3's 5 MiB minimum part size).
pub const MULTIPART_CHUNK: usize = 8 * 1024 * 1024;

/// Bucket-relative object key for a content-addressed asset: `assets/<sha256>`.
///
/// Never embeds a bucket name or endpoint so restores, Test instances, and machine moves remain
/// strictly isolated to the running instance's configured `S3_ASSETS_BUCKET`.
pub fn asset_key(sha256: &str) -> String {
    format!("assets/{sha256}")
}

/// Streamed response from S3 `GetObject`.
pub struct AssetObjectStream {
    pub content_type: Option<String>,
    pub size: u64,
    pub stream: BoxStream<'static, Result<Bytes, Error>>,
}

/// Thin S3 object client bound to one standard SeaweedFS S3 assets bucket.
#[derive(Clone)]
pub struct AssetS3 {
    bucket: String,
    store: Arc<dyn ObjectStore>,
    remote: Option<S3Endpoint>,
}

impl std::fmt::Debug for AssetS3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AssetS3").field("bucket", &self.bucket).finish()
    }
}

impl AssetS3 {
    /// Build a SeaweedFS S3 client for `assets_bucket` using the store's endpoint and credentials.
    pub fn from_store_config(cfg: &StoreConfig, assets_bucket: impl Into<String>) -> Result<Self, Error> {
        let bucket = assets_bucket.into();
        if bucket.trim().is_empty() {
            return Err(Error::Config("S3_ASSETS_BUCKET is empty".into()));
        }
        let s3 = AmazonS3Builder::new()
            .with_endpoint(&cfg.endpoint)
            .with_bucket_name(&bucket)
            .with_access_key_id(&cfg.access_key)
            .with_secret_access_key(&cfg.secret_key)
            .with_region(&cfg.region)
            .with_allow_http(cfg.allow_http)
            .with_virtual_hosted_style_request(false)
            .build()
            .map_err(|e| Error::Config(format!("assets S3 client ({bucket}): {e}")))?;
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .map_err(|e| Error::Config(format!("assets S3 HTTP client ({bucket}): {e}")))?;
        let remote = S3Endpoint {
            endpoint: cfg.endpoint.trim_end_matches('/').to_string(),
            access_key: cfg.access_key.clone(),
            secret_key: cfg.secret_key.clone(),
            region: cfg.region.clone(),
            http,
        };
        Ok(Self { bucket, store: Arc::new(s3), remote: Some(remote) })
    }

    /// Hermetic in-memory object store for unit & integration tests (zero network/SeaweedFS).
    pub fn in_memory(bucket: impl Into<String>) -> Self {
        Self { bucket: bucket.into(), store: Arc::new(InMemory::new()), remote: None }
    }

    /// Configured standard S3 bucket name for this instance.
    pub fn bucket(&self) -> &str {
        &self.bucket
    }

    /// Dynamically compute `s3://<bucket>/<key>` for HTTP response headers (never stored in Lance).
    pub fn uri_for(&self, key: &str) -> String {
        format!("s3://{}/{key}", self.bucket)
    }

    /// Verify that the assets bucket exists and our credentials can access it (`ListObjectsV2` on a
    /// narrow prefix returns 200 on an empty existing bucket, 404 on a missing bucket, and 403 on IAM denial).
    pub async fn check_accessible(&self) -> Result<(), Error> {
        let prefix = ObjectPath::from("__pioneer_health_probe__");
        self.store
            .list_with_delimiter(Some(&prefix))
            .await
            .map(|_| ())
            .map_err(|e| Error::Store(format!("assets bucket '{}' unreachable: {e}", self.bucket)))
    }

    /// Startup accessibility guard:
    ///
    /// - Probes `<endpoint>/<bucket>?list-type=2&max-keys=1` using the service's own S3 credentials.
    /// - On `200 OK`: verifies via [`Self::check_accessible`] and returns [`BucketEnsureOutcome::Existing`].
    /// - Strictly on `404` (`NoSuchBucket`, or empty 404 on the bucket path): issues ONE signed
    ///   path-style `CreateBucket` (`PUT <endpoint>/<bucket>`), accepts `2xx` or `409 BucketAlreadyOwnedByYou`,
    ///   then re-runs [`Self::check_accessible`] and returns [`BucketEnsureOutcome::Created`].
    /// - On `403`, `5xx`, connection failure, or if `CreateBucket` / re-probe fails: never retries and
    ///   fails loud immediately with [`Error::Store`].
    pub async fn ensure_accessible_on_startup(&self) -> Result<BucketEnsureOutcome, Error> {
        let Some(ep) = &self.remote else {
            self.check_accessible().await?;
            return Ok(BucketEnsureOutcome::Existing);
        };

        let probe = signed_s3_request(
            ep,
            reqwest::Method::GET,
            &self.bucket,
            "list-type=2&max-keys=1",
        )
        .await
        .map_err(|e| Error::Store(format!("assets bucket '{}' probe failed: {e}", self.bucket)))?;

        let status = probe.status();
        let body = probe.text().await.unwrap_or_default();

        if status.is_success() {
            self.check_accessible().await?;
            return Ok(BucketEnsureOutcome::Existing);
        }

        let is_no_such_bucket = status == reqwest::StatusCode::NOT_FOUND
            && (body.trim().is_empty() || body.contains("NoSuchBucket"));

        if !is_no_such_bucket {
            return Err(Error::Store(format!(
                "assets bucket '{}' unreachable (HTTP {}): {}",
                self.bucket,
                status.as_u16(),
                compact_body(&body)
            )));
        }

        // Strictly on 404 NoSuchBucket: attempt CreateBucket once using Datalake's own scoped key.
        let create = signed_s3_request(ep, reqwest::Method::PUT, &self.bucket, "")
            .await
            .map_err(|e| {
                Error::Store(format!(
                    "assets bucket '{}' missing (404 NoSuchBucket) and CreateBucket request failed: {e}",
                    self.bucket
                ))
            })?;
        let c_status = create.status();
        let c_body = create.text().await.unwrap_or_default();

        let created_or_owned = c_status.is_success()
            || (c_status == reqwest::StatusCode::CONFLICT
                && c_body.contains("BucketAlreadyOwnedByYou"));

        if !created_or_owned {
            return Err(Error::Store(format!(
                "assets bucket '{}' missing (404 NoSuchBucket) and CreateBucket failed (HTTP {}): {}",
                self.bucket,
                c_status.as_u16(),
                compact_body(&c_body)
            )));
        }

        // Re-verify through object_store before reporting healthy.
        self.check_accessible().await?;
        Ok(BucketEnsureOutcome::Created)
    }

    /// `HeadObject`: returns `Some(byte_len)` if the object already exists in S3, `None` on 404.
    pub async fn head(&self, key: &str) -> Result<Option<u64>, Error> {
        let loc = ObjectPath::from(key);
        match self.store.head(&loc).await {
            Ok(meta) => Ok(Some(meta.size)),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(e) => Err(Error::Store(format!("s3 head {}/{key}: {e}", self.bucket))),
        }
    }

    /// Upload a local spill file to `key` in S3 with bounded RAM and real S3 headers.
    ///
    /// - `<= 16 MiB`: single `put_opts`.
    /// - `> 16 MiB`: streaming `put_multipart_opts` in 8 MiB chunks (aborted cleanly on failure).
    pub async fn put_file(
        &self,
        key: &str,
        path: &Path,
        byte_len: usize,
        mime: &str,
        kind: &str,
        sha256: &str,
    ) -> Result<(), Error> {
        let loc = ObjectPath::from(key);
        let attributes = asset_attributes(mime, kind, sha256);

        if byte_len <= MULTIPART_THRESHOLD {
            let mut file = tokio::fs::File::open(path)
                .await
                .map_err(|e| Error::Store(format!("open spill {}: {e}", path.display())))?;
            let mut buf = Vec::with_capacity(byte_len);
            file.read_to_end(&mut buf)
                .await
                .map_err(|e| Error::Store(format!("read spill {}: {e}", path.display())))?;
            let opts = PutOptions { attributes, ..Default::default() };
            self.store
                .put_opts(&loc, PutPayload::from_bytes(Bytes::from(buf)), opts)
                .await
                .map_err(|e| Error::Store(format!("s3 put {}/{key}: {e}", self.bucket)))?;
            return Ok(());
        }

        let mut file = tokio::fs::File::open(path)
            .await
            .map_err(|e| Error::Store(format!("open spill {}: {e}", path.display())))?;
        let opts = PutMultipartOptions { attributes, ..Default::default() };
        let mut upload = self
            .store
            .put_multipart_opts(&loc, opts)
            .await
            .map_err(|e| Error::Store(format!("s3 multipart init {}/{key}: {e}", self.bucket)))?;

        let mut chunk = vec![0u8; MULTIPART_CHUNK];
        loop {
            let mut filled = 0usize;
            while filled < chunk.len() {
                match file.read(&mut chunk[filled..]).await {
                    Ok(0) => break,
                    Ok(n) => filled += n,
                    Err(e) => {
                        let _ = upload.abort().await;
                        return Err(Error::Store(format!("read spill {}: {e}", path.display())));
                    }
                }
            }
            if filled == 0 {
                break;
            }
            let part = Bytes::copy_from_slice(&chunk[..filled]);
            if let Err(e) = upload.put_part(PutPayload::from_bytes(part)).await {
                let _ = upload.abort().await;
                return Err(Error::Store(format!("s3 multipart part {}/{key}: {e}", self.bucket)));
            }
        }

        if let Err(e) = upload.complete().await {
            let _ = upload.abort().await;
            return Err(Error::Store(format!("s3 multipart complete {}/{key}: {e}", self.bucket)));
        }
        Ok(())
    }

    /// Stream an object back from S3 (`GetObject`), returning `None` on 404.
    pub async fn get_stream(&self, key: &str) -> Result<Option<AssetObjectStream>, Error> {
        let loc = ObjectPath::from(key);
        match self.store.get(&loc).await {
            Ok(res) => {
                let size = res.meta.size;
                let content_type = res
                    .attributes
                    .get(&Attribute::ContentType)
                    .map(|v| v.as_ref().to_string());
                let bucket = self.bucket.clone();
                let k = key.to_string();
                let stream = res
                    .into_stream()
                    .map_err(move |e| Error::Store(format!("s3 stream {bucket}/{k}: {e}")));
                Ok(Some(AssetObjectStream { content_type, size, stream: Box::pin(stream) }))
            }
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(e) => Err(Error::Store(format!("s3 get {}/{key}: {e}", self.bucket))),
        }
    }
}

fn asset_attributes(mime: &str, kind: &str, sha256: &str) -> Attributes {
    let mut attrs = Attributes::new();
    let ct = if mime.trim().is_empty() { "application/octet-stream" } else { mime.trim() };
    attrs.insert(Attribute::ContentType, ct.to_string().into());
    if !kind.trim().is_empty() {
        attrs.insert(Attribute::Metadata(Cow::Borrowed("kind")), kind.trim().to_string().into());
    }
    if !sha256.trim().is_empty() {
        attrs.insert(Attribute::Metadata(Cow::Borrowed("sha256")), sha256.trim().to_string().into());
    }
    attrs
}

fn compact_body(body: &str) -> String {
    let trimmed = body.split_whitespace().collect::<Vec<_>>().join(" ");
    if trimmed.len() > 240 {
        format!("{}...", &trimmed[..240])
    } else {
        trimmed
    }
}

async fn signed_s3_request(
    ep: &S3Endpoint,
    method: reqwest::Method,
    bucket: &str,
    canonical_query: &str,
) -> Result<reqwest::Response, String> {
    let mut base = reqwest::Url::parse(&ep.endpoint).map_err(|e| format!("invalid endpoint '{}': {e}", ep.endpoint))?;
    let host = base
        .host_str()
        .ok_or_else(|| format!("endpoint '{}' has no host", ep.endpoint))?
        .to_string();
    let host_header = match base.port() {
        Some(p) => format!("{host}:{p}"),
        None => host,
    };

    let base_path = base.path().trim_end_matches('/');
    let canonical_uri = if base_path.is_empty() {
        format!("/{bucket}")
    } else {
        format!("{base_path}/{bucket}")
    };
    base.set_path(&canonical_uri);
    base.set_query(if canonical_query.is_empty() { None } else { Some(canonical_query) });

    let (amz_date, date_stamp) = utc_amz_timestamps(SystemTime::now());
    let auth = sigv4_authorization(
        method.as_str(),
        &canonical_uri,
        canonical_query,
        &host_header,
        &amz_date,
        &date_stamp,
        &ep.region,
        &ep.access_key,
        &ep.secret_key,
    );

    ep.http
        .request(method, base)
        .header("host", &host_header)
        .header("x-amz-date", &amz_date)
        .header("x-amz-content-sha256", EMPTY_BODY_SHA256)
        .header("authorization", auth)
        .send()
        .await
        .map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn sigv4_authorization(
    method: &str,
    canonical_uri: &str,
    canonical_query: &str,
    host_header: &str,
    amz_date: &str,
    date_stamp: &str,
    region: &str,
    access_key: &str,
    secret_key: &str,
) -> String {
    let signed_headers = "host;x-amz-content-sha256;x-amz-date";
    let canonical_headers = format!(
        "host:{host_header}\nx-amz-content-sha256:{EMPTY_BODY_SHA256}\nx-amz-date:{amz_date}\n"
    );
    let canonical_request = format!(
        "{method}\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n{signed_headers}\n{EMPTY_BODY_SHA256}"
    );
    let scope = format!("{date_stamp}/{region}/s3/aws4_request");
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
        sha256_hex(canonical_request.as_bytes())
    );

    let k_secret = format!("AWS4{secret_key}");
    let k_date = hmac_sha256(k_secret.as_bytes(), date_stamp.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, b"s3");
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let signature = hex_lower(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));

    format!(
        "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"
    )
}

fn sha256_hex(data: &[u8]) -> String {
    hex_lower(&Sha256::digest(data))
}

/// RFC 2104 HMAC-SHA256 implemented directly over `sha2::Sha256` (zero new crates in `Cargo.lock`).
fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    const BLOCK: usize = 64;
    let mut k = [0u8; BLOCK];
    if key.len() > BLOCK {
        let h = Sha256::digest(key);
        k[..32].copy_from_slice(&h);
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK];
    let mut opad = [0x5cu8; BLOCK];
    for i in 0..BLOCK {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let out = outer.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    arr
}

fn hex_lower(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(LUT[(b >> 4) as usize] as char);
        s.push(LUT[(b & 0x0f) as usize] as char);
    }
    s
}

/// Format `SystemTime` as `(YYYYMMDDTHHMMSSZ, YYYYMMDD)` in UTC using Howard Hinnant's civil-from-days.
fn utc_amz_timestamps(now: SystemTime) -> (String, String) {
    let secs = now.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    let date_stamp = format!("{year:04}{month:02}{day:02}");
    let amz_date = format!("{date_stamp}T{hour:02}{min:02}{sec:02}Z");
    (amz_date, date_stamp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    #[test]
    fn bucket_relative_key_and_dynamic_uri() {
        let sha = "a".repeat(64);
        let key = asset_key(&sha);
        assert_eq!(key, format!("assets/{sha}"));
        assert!(!key.starts_with("s3://"), "key stored in Lance must be bucket-relative");

        let prod = AssetS3::in_memory("graph-tables-assets");
        let test = AssetS3::in_memory("graph-test-assets");
        assert_eq!(prod.uri_for(&key), format!("s3://graph-tables-assets/assets/{sha}"));
        assert_eq!(test.uri_for(&key), format!("s3://graph-test-assets/assets/{sha}"));
    }

    #[tokio::test]
    async fn small_put_head_and_stream_roundtrip_preserves_content_type() {
        let s3 = AssetS3::in_memory("pioneer-test-assets");
        s3.check_accessible().await.unwrap();

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("sample.png");
        let body = b"\x89PNG\r\n\x1a\nsynthetic-png-payload";
        std::fs::write(&file, body).unwrap();

        let sha = "0".repeat(64);
        let key = asset_key(&sha);
        assert_eq!(s3.head(&key).await.unwrap(), None);

        s3.put_file(&key, &file, body.len(), "image/png", "image", &sha).await.unwrap();
        assert_eq!(s3.head(&key).await.unwrap(), Some(body.len() as u64));

        let mut got = s3.get_stream(&key).await.unwrap().expect("object present");
        assert_eq!(got.content_type.as_deref(), Some("image/png"));
        assert_eq!(got.size, body.len() as u64);
        let mut out = Vec::new();
        while let Some(chunk) = got.stream.next().await {
            out.extend_from_slice(&chunk.unwrap());
        }
        assert_eq!(out, body);
    }

    #[tokio::test]
    async fn multipart_upload_streams_above_16mib_threshold() {
        let s3 = AssetS3::in_memory("pioneer-test-assets");
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("large.bin");
        // 17 MiB > 16 MiB MULTIPART_THRESHOLD (exercises 3 chunks: 8 + 8 + 1 MiB)
        let size = MULTIPART_THRESHOLD + 1024 * 1024;
        let payload: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        std::fs::write(&file, &payload).unwrap();

        let sha = "f".repeat(64);
        let key = asset_key(&sha);
        s3.put_file(&key, &file, size, "application/octet-stream", "file", &sha)
            .await
            .unwrap();
        assert_eq!(s3.head(&key).await.unwrap(), Some(size as u64));

        let mut got = s3.get_stream(&key).await.unwrap().expect("multipart object present");
        assert_eq!(got.content_type.as_deref(), Some("application/octet-stream"));
        let mut out = Vec::with_capacity(size);
        while let Some(chunk) = got.stream.next().await {
            out.extend_from_slice(&chunk.unwrap());
        }
        assert_eq!(out.len(), size);
        assert_eq!(out, payload);
    }

    #[test]
    fn hmac_sha256_matches_rfc4231_test_case_2() {
        // RFC 4231 §4.3 Test Case 2: key = "Jefe", data = "what do ya want for nothing?"
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            hex_lower(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }

    #[test]
    fn utc_amz_timestamps_formats_known_epoch() {
        // 2026-12-17T19:45:03Z == 1797536703
        let ts = UNIX_EPOCH + Duration::from_secs(1_797_536_703);
        let (amz, day) = utc_amz_timestamps(ts);
        assert_eq!(amz, "20261217T194503Z");
        assert_eq!(day, "20261217");
    }

    #[derive(Clone, Copy)]
    enum MockMode {
        CreateOn404Ok,
        CreateOn404AlreadyOwned,
        Probe403,
        Probe500,
        Create403,
    }

    struct MockStats {
        puts: std::sync::atomic::AtomicUsize,
        gets: std::sync::atomic::AtomicUsize,
        saw_sigv4_on_put: std::sync::atomic::AtomicBool,
    }

    async fn spawn_mock_s3(mode: MockMode) -> (String, Arc<MockStats>) {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use tokio::io::AsyncWriteExt;
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let stats = Arc::new(MockStats {
            puts: AtomicUsize::new(0),
            gets: AtomicUsize::new(0),
            saw_sigv4_on_put: AtomicBool::new(false),
        });
        let created = Arc::new(AtomicBool::new(false));
        let st = stats.clone();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { break };
                let st = st.clone();
                let created = created.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req.lines().next().unwrap_or("");
                    let mut parts = first_line.split_whitespace();
                    let method = parts.next().unwrap_or("");
                    let lower = req.to_ascii_lowercase();

                    let (status, content_type, body) = match method {
                        "GET" => {
                            st.gets.fetch_add(1, Ordering::SeqCst);
                            match mode {
                                MockMode::Probe403 => (
                                    "403 Forbidden",
                                    "application/xml",
                                    "<Error><Code>AccessDenied</Code></Error>",
                                ),
                                MockMode::Probe500 => (
                                    "500 Internal Server Error",
                                    "application/xml",
                                    "<Error><Code>InternalError</Code></Error>",
                                ),
                                MockMode::CreateOn404Ok
                                | MockMode::CreateOn404AlreadyOwned
                                | MockMode::Create403 => {
                                    if created.load(Ordering::SeqCst) {
                                        (
                                            "200 OK",
                                            "application/xml",
                                            "<?xml version=\"1.0\" encoding=\"UTF-8\"?><ListBucketResult xmlns=\"http://s3.amazonaws.com/doc/2006-03-01/\"><Name>pioneer-alice-assets</Name><IsTruncated>false</IsTruncated></ListBucketResult>",
                                        )
                                    } else {
                                        (
                                            "404 Not Found",
                                            "application/xml",
                                            "<Error><Code>NoSuchBucket</Code><Message>The specified bucket does not exist</Message></Error>",
                                        )
                                    }
                                }
                            }
                        }
                        "PUT" => {
                            st.puts.fetch_add(1, Ordering::SeqCst);
                            let has_auth = lower.contains("authorization: aws4-hmac-sha256 ")
                                && lower.contains("x-amz-date:")
                                && lower.contains(&format!("x-amz-content-sha256: {EMPTY_BODY_SHA256}"));
                            if has_auth {
                                st.saw_sigv4_on_put.store(true, Ordering::SeqCst);
                            }
                            match mode {
                                MockMode::CreateOn404Ok => {
                                    created.store(true, Ordering::SeqCst);
                                    ("200 OK", "text/plain", "")
                                }
                                MockMode::CreateOn404AlreadyOwned => {
                                    created.store(true, Ordering::SeqCst);
                                    (
                                        "409 Conflict",
                                        "application/xml",
                                        "<Error><Code>BucketAlreadyOwnedByYou</Code></Error>",
                                    )
                                }
                                MockMode::Create403 => (
                                    "403 Forbidden",
                                    "application/xml",
                                    "<Error><Code>AccessDenied</Code></Error>",
                                ),
                                _ => ("500 Internal Server Error", "text/plain", "unexpected PUT"),
                            }
                        }
                        _ => ("405 Method Not Allowed", "text/plain", ""),
                    };

                    let resp = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });

        (format!("http://{addr}"), stats)
    }

    fn mock_store_cfg(endpoint: String) -> StoreConfig {
        StoreConfig {
            endpoint,
            bucket: "pioneer-alice".into(),
            access_key: "ak-test".into(),
            secret_key: "sk-test".into(),
            region: "us-east-1".into(),
            allow_http: true,
            catalog: String::new(),
            namespace: "lance".into(),
            assets_bucket: None,
        }
    }

    #[tokio::test]
    async fn startup_guard_creates_bucket_on_404_and_verifies() {
        use std::sync::atomic::Ordering;
        let (ep, stats) = spawn_mock_s3(MockMode::CreateOn404Ok).await;
        let s3 = AssetS3::from_store_config(&mock_store_cfg(ep), "pioneer-alice-assets").unwrap();
        let outcome = s3.ensure_accessible_on_startup().await.unwrap();
        assert_eq!(outcome, BucketEnsureOutcome::Created);
        assert_eq!(stats.puts.load(Ordering::SeqCst), 1);
        assert!(stats.saw_sigv4_on_put.load(Ordering::SeqCst));
        assert!(stats.gets.load(Ordering::SeqCst) >= 2);
    }

    #[tokio::test]
    async fn startup_guard_accepts_409_bucket_already_owned_by_you() {
        use std::sync::atomic::Ordering;
        let (ep, stats) = spawn_mock_s3(MockMode::CreateOn404AlreadyOwned).await;
        let s3 = AssetS3::from_store_config(&mock_store_cfg(ep), "pioneer-alice-assets").unwrap();
        let outcome = s3.ensure_accessible_on_startup().await.unwrap();
        assert_eq!(outcome, BucketEnsureOutcome::Created);
        assert_eq!(stats.puts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn startup_guard_fails_loud_on_403_without_calling_create_bucket() {
        use std::sync::atomic::Ordering;
        let (ep, stats) = spawn_mock_s3(MockMode::Probe403).await;
        let s3 = AssetS3::from_store_config(&mock_store_cfg(ep), "pioneer-alice-assets").unwrap();
        let err = s3.ensure_accessible_on_startup().await.unwrap_err().to_string();
        assert!(err.contains("403"), "expected 403 in error: {err}");
        assert_eq!(stats.puts.load(Ordering::SeqCst), 0, "must never call CreateBucket on 403");
    }

    #[tokio::test]
    async fn startup_guard_fails_loud_on_500_without_calling_create_bucket() {
        use std::sync::atomic::Ordering;
        let (ep, stats) = spawn_mock_s3(MockMode::Probe500).await;
        let s3 = AssetS3::from_store_config(&mock_store_cfg(ep), "pioneer-alice-assets").unwrap();
        let err = s3.ensure_accessible_on_startup().await.unwrap_err().to_string();
        assert!(err.contains("500"), "expected 500 in error: {err}");
        assert_eq!(stats.puts.load(Ordering::SeqCst), 0, "must never call CreateBucket on 5xx");
    }

    #[tokio::test]
    async fn startup_guard_fails_loud_when_create_bucket_returns_403() {
        use std::sync::atomic::Ordering;
        let (ep, stats) = spawn_mock_s3(MockMode::Create403).await;
        let s3 = AssetS3::from_store_config(&mock_store_cfg(ep), "pioneer-alice-assets").unwrap();
        let err = s3.ensure_accessible_on_startup().await.unwrap_err().to_string();
        assert!(err.contains("CreateBucket failed (HTTP 403)"), "got: {err}");
        assert_eq!(stats.puts.load(Ordering::SeqCst), 1);
    }
}
