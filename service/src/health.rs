//! Computed overall health status and sanitized plain-English issue list for `GET /health`.
//!
//! All evaluation is strictly in-memory (`< 1 ms`, zero extra storage scans). Every issue summary
//! is generated from a fixed plain-English template and passed through [`sanitize_health_summary`]
//! so raw filesystem paths, internal identifiers, URLs, credentials, or control characters never
//! leak onto `/health`.

use chrono::{DateTime, NaiveDate, Utc};
use serde::Serialize;

use crate::backup::BackupHealthSummary;
use crate::pass::{BufferStallState, LastRun};

/// Maximum number of health issues emitted on `GET /health`.
pub const MAX_HEALTH_ISSUES: usize = 8;

/// Maximum length of a sanitized single-line issue summary (in Unicode scalar values).
pub const MAX_SUMMARY_CHARS: usize = 160;

/// Hot Buffer warning age threshold after at least one completed flush (minutes).
pub const STALL_WARN_AGE_MINS: i64 = 75;

/// Hot Buffer error age threshold after at least one completed flush (minutes).
pub const STALL_ERROR_AGE_MINS: i64 = 150;

/// Hot Buffer unflushed row count threshold that immediately elevates to an error.
pub const STALL_ERROR_ROWS: u64 = 500;

/// Consecutive flushes with waiting rows and zero landed progress before elevating to an error.
pub const STALL_ERROR_PASSES: u32 = 2;

/// Number of unrecovered failed queue jobs that elevates from warning to error.
pub const QUEUE_FAILED_ERROR_THRESHOLD: usize = 5;

/// Daily backup overdue grace period (hours).
pub const BACKUP_OVERDUE_HOURS: i64 = 36;

/// Minimum runtime before a currently running pass is flagged as stalled (seconds).
pub const PASS_STALLED_MIN_SECS: u64 = 7200;

/// Extra grace period added on top of `2 * pass_every_secs` before flagging a missed pass (seconds).
pub const PASS_OVERDUE_GRACE_SECS: u64 = 300;

/// Overall service health level surfaced in `GET /health`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum HealthStatus {
    Ok,
    Warning,
    Error,
}

/// Severity of an individual health issue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum HealthSeverity {
    Error,
    Warning,
}

/// Single sanitized health issue reported in `GET /health`'s `issues[]` array.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HealthIssue {
    pub code: &'static str,
    pub severity: HealthSeverity,
    pub summary: String,
    pub since: Option<String>,
}

/// Computed health verdict returned by [`evaluate_health`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HealthEvaluation {
    pub status: HealthStatus,
    pub ok: bool,
    pub issues: Vec<HealthIssue>,
}

/// All in-memory signals read by [`evaluate_health`].
#[derive(Clone, Debug)]
pub struct HealthInputs {
    pub now: DateTime<Utc>,
    pub uptime_s: u64,
    pub pass_running: bool,
    pub pass_running_started: Option<String>,
    pub pass_every_secs: Option<u64>,
    pub last_pass: Option<LastRun>,
    pub last_cleanup: Option<LastRun>,
    pub buffer_stall: BufferStallState,
    pub hot_buffer_rows: u64,
    pub session_count: usize,
    pub embedder_configured: bool,
    pub embedder_ok: bool,
    pub assets_bucket_enabled: bool,
    pub assets_bucket_has_error: bool,
    pub storage_status: String,
    pub storage_has_error: bool,
    pub storage_warning_codes: Vec<String>,
    pub queue_failed_unrecovered: usize,
    pub backup: BackupHealthSummary,
}

/// Strip control and bidirectional/tag formatting characters, collapse whitespace to single spaces,
/// and bound length to [`MAX_SUMMARY_CHARS`].
pub fn sanitize_health_summary(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(MAX_SUMMARY_CHARS));
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch.is_control() || is_bidi_or_format(ch) {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(ch);
            prev_space = false;
        }
    }
    let trimmed = cleaned.trim();
    if trimmed.chars().count() <= MAX_SUMMARY_CHARS {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(MAX_SUMMARY_CHARS.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

fn is_bidi_or_format(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
            | '\u{E0000}'..='\u{E007F}'
    )
}

/// Validate an optional timestamp as RFC3339, dropping malformed values.
pub fn valid_rfc3339(ts: Option<&str>) -> Option<String> {
    let s = ts?.trim();
    if s.is_empty() {
        return None;
    }
    DateTime::parse_from_rfc3339(s).ok().map(|dt| dt.to_rfc3339())
}

/// Parse an RFC3339 timestamp or a `YYYY-MM-DD` snapshot date (treated as end-of-day UTC so a
/// snapshot taken on the current calendar day is never falsely flagged overdue).
fn parse_backup_timestamp(s: &str) -> Option<DateTime<Utc>> {
    let trimmed = s.trim();
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc));
    }
    let prefix = trimmed.get(..10)?;
    let d = NaiveDate::parse_from_str(prefix, "%Y-%m-%d").ok()?;
    d.and_hms_opt(23, 59, 59).map(|ndt| ndt.and_utc())
}

fn push_issue(
    issues: &mut Vec<HealthIssue>,
    code: &'static str,
    severity: HealthSeverity,
    summary: String,
    since: Option<&str>,
) {
    debug_assert!(
        !code.is_empty()
            && code.len() <= 48
            && code.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
        "health issue code must match [a-z0-9_]{{1,48}}: {code}"
    );
    issues.push(HealthIssue {
        code,
        severity,
        summary: sanitize_health_summary(&summary),
        since: valid_rfc3339(since),
    });
}

fn fmt_count(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

/// Pick an accurate plain-English summary for a `storage_degraded` issue based on the specific
/// warning codes emitted by `store::storage_health`, so metadata or catalog issues are never
/// misdescribed as low disk space or fragmentation.
fn storage_summary_for_codes(codes: &[String], is_error: bool) -> &'static str {
    let has = |want: &str| codes.iter().any(|c| c == want);
    if has("low_disk_space") {
        "Free space on the Memory disk is critically low"
    } else if has("storage_hard_ceiling") {
        "Memory storage exceeded its safety size limit"
    } else if has("catalog_parity_mismatch") {
        "Memory storage catalog is out of sync with disk tables"
    } else if has("storage_bloat_ratio") {
        "Memory storage is using excess space and needs cleanup"
    } else if has("stale_restore_tag") {
        "Old pre-upgrade safety tags are holding extra storage space"
    } else if has("seaweedfs_garbage_backlog") {
        "Storage cleanup backlog has persisted for over 24 hours"
    } else if is_error {
        "Memory storage needs attention"
    } else {
        "Memory storage reported a warning"
    }
}

/// Deterministically evaluate overall health status, honest `ok`, and bounded plain-English
/// `issues[]` from in-memory service state.
pub fn evaluate_health(inp: &HealthInputs) -> HealthEvaluation {
    let mut issues: Vec<HealthIssue> = Vec::new();

    // 1. Most recent hourly pass and cleanup failures (tracked per kind so a passing cleanup
    //    never hides a failing hourly pass).
    if let Some(last) = &inp.last_pass {
        if !last.ok || last.error.is_some() {
            let since = if !last.finished.is_empty() {
                Some(last.finished.as_str())
            } else {
                Some(last.started.as_str())
            };
            push_issue(
                &mut issues,
                "pass_failed",
                HealthSeverity::Error,
                "Last hourly memory pass failed while saving new memories".to_string(),
                since,
            );
        }
    }
    if let Some(last_c) = &inp.last_cleanup {
        if !last_c.ok || last_c.error.is_some() {
            let since = if !last_c.finished.is_empty() {
                Some(last_c.finished.as_str())
            } else {
                Some(last_c.started.as_str())
            };
            push_issue(
                &mut issues,
                "cleanup_failed",
                HealthSeverity::Error,
                "Last memory cleanup failed".to_string(),
                since,
            );
        }
    }

    // 1b. Stuck running pass or missed scheduled pass watch.
    if inp.pass_running {
        if let Some(started_dt) = inp
            .pass_running_started
            .as_deref()
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| dt.with_timezone(&Utc))
        {
            let max_run_secs = inp
                .pass_every_secs
                .map(|e| e.saturating_mul(2))
                .unwrap_or(PASS_STALLED_MIN_SECS)
                .max(PASS_STALLED_MIN_SECS) as i64;
            if inp.now.signed_duration_since(started_dt).num_seconds() > max_run_secs {
                push_issue(
                    &mut issues,
                    "pass_stalled",
                    HealthSeverity::Warning,
                    "A memory pass has been running much longer than expected".to_string(),
                    inp.pass_running_started.as_deref(),
                );
            }
        }
    } else if let Some(every) = inp.pass_every_secs {
        let limit_secs = every.saturating_mul(2).saturating_add(PASS_OVERDUE_GRACE_SECS);
        let overdue = match inp
            .last_pass
            .as_ref()
            .and_then(|l| DateTime::parse_from_rfc3339(&l.finished).ok())
            .map(|dt| dt.with_timezone(&Utc))
        {
            Some(fin) => inp.now.signed_duration_since(fin).num_seconds() > limit_secs as i64,
            None => inp.uptime_s > limit_secs,
        };
        if overdue {
            let since = inp.last_pass.as_ref().map(|l| l.finished.as_str());
            push_issue(
                &mut issues,
                "pass_overdue",
                HealthSeverity::Warning,
                "Scheduled memory pass has not completed on time".to_string(),
                since,
            );
        }
    }

    // 2. Hot Buffer stall detection (both active flush tracking and post-restart backlog awareness).
    let stall = &inp.buffer_stall;
    let stall_age_mins = stall
        .first_stalled_at
        .as_deref()
        .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
        .map(|dt| inp.now.signed_duration_since(dt.with_timezone(&Utc)).num_minutes())
        .unwrap_or(0);
    let waiting_rows = stall.unflushed_left.max(inp.hot_buffer_rows);
    let stall_error = if stall.observed_flush {
        stall.consecutive_stalled_passes >= STALL_ERROR_PASSES
            || stall_age_mins > STALL_ERROR_AGE_MINS
            || stall.unflushed_left >= STALL_ERROR_ROWS
            || inp.hot_buffer_rows >= STALL_ERROR_ROWS
    } else {
        inp.hot_buffer_rows >= STALL_ERROR_ROWS
    };
    let stall_warning = !stall_error
        && stall.observed_flush
        && stall.unflushed_left > 0
        && stall_age_mins > STALL_WARN_AGE_MINS;

    if stall_error {
        let count_str = fmt_count(waiting_rows);
        let summary = if stall.consecutive_stalled_passes >= STALL_ERROR_PASSES {
            format!(
                "{count_str} memories are waiting to flush after {} passes",
                stall.consecutive_stalled_passes
            )
        } else {
            format!("{count_str} memories are waiting in the buffer to flush")
        };
        push_issue(
            &mut issues,
            "hot_buffer_stalled",
            HealthSeverity::Error,
            summary,
            stall.first_stalled_at.as_deref(),
        );
    } else if stall_warning {
        let count_str = fmt_count(stall.unflushed_left);
        push_issue(
            &mut issues,
            "hot_buffer_stalled",
            HealthSeverity::Warning,
            format!("{count_str} memories have been waiting to flush for over an hour"),
            stall.first_stalled_at.as_deref(),
        );
    }

    // 3. Embedder reachability: an unconfigured model is a user choice (stays ok);
    //    only a configured embedder that cannot be reached is an error.
    if inp.embedder_configured && !inp.embedder_ok {
        push_issue(
            &mut issues,
            "embedder_down",
            HealthSeverity::Error,
            "Embedding model is unreachable".to_string(),
            None,
        );
    }

    // 4. Attachment object bucket health.
    if inp.assets_bucket_enabled && inp.assets_bucket_has_error {
        push_issue(
            &mut issues,
            "assets_bucket_down",
            HealthSeverity::Error,
            "Attachment storage bucket is unreachable".to_string(),
            None,
        );
    }

    // 5. Storage health (mapping specific warning codes accurately, ignoring startup "pending").
    match inp.storage_status.as_str() {
        "ok" | "pending" => {}
        "critical" | "error" => {
            push_issue(
                &mut issues,
                "storage_degraded",
                HealthSeverity::Error,
                storage_summary_for_codes(&inp.storage_warning_codes, true).to_string(),
                None,
            );
        }
        "warning" => {
            push_issue(
                &mut issues,
                "storage_degraded",
                HealthSeverity::Warning,
                storage_summary_for_codes(&inp.storage_warning_codes, false).to_string(),
                None,
            );
        }
        "unknown" => {
            if inp.storage_has_error {
                push_issue(
                    &mut issues,
                    "storage_degraded",
                    HealthSeverity::Warning,
                    "Memory storage health check is temporarily unavailable".to_string(),
                    None,
                );
            }
        }
        _ => {
            push_issue(
                &mut issues,
                "storage_degraded",
                HealthSeverity::Warning,
                "Memory storage reported an unrecognized health status".to_string(),
                None,
            );
        }
    }

    // 6. Unrecovered failed queue jobs.
    if inp.queue_failed_unrecovered >= QUEUE_FAILED_ERROR_THRESHOLD {
        push_issue(
            &mut issues,
            "queue_failed",
            HealthSeverity::Error,
            format!(
                "{} memory jobs failed and need attention",
                fmt_count(inp.queue_failed_unrecovered as u64)
            ),
            None,
        );
    } else if inp.queue_failed_unrecovered > 0 {
        let n = inp.queue_failed_unrecovered;
        let noun = if n == 1 { "job" } else { "jobs" };
        push_issue(
            &mut issues,
            "queue_failed",
            HealthSeverity::Warning,
            format!("{n} memory {noun} failed"),
            None,
        );
    }

    // 7. Backup health (only when backup destination is configured; guards startup probe race & Day-1 schedule).
    if inp.backup.configured {
        if inp.backup.last_ok == Some(false) {
            push_issue(
                &mut issues,
                "backup_failed",
                HealthSeverity::Error,
                "Last memory backup failed".to_string(),
                inp.backup.last_finished.as_deref(),
            );
        }
        if inp.backup.destination_reachable == Some(false) {
            push_issue(
                &mut issues,
                "backup_destination_unreachable",
                HealthSeverity::Warning,
                "Backup folder is currently unreachable".to_string(),
                None,
            );
        }
        if inp.backup.schedule == "daily" {
            let overdue = match inp.backup.newest_backup_ts.as_deref().and_then(parse_backup_timestamp) {
                Some(ts) => inp.now.signed_duration_since(ts).num_hours() > BACKUP_OVERDUE_HOURS,
                None => inp.uptime_s > (BACKUP_OVERDUE_HOURS as u64) * 3600,
            };
            if overdue {
                push_issue(
                    &mut issues,
                    "backup_overdue",
                    HealthSeverity::Warning,
                    "Daily memory backup is overdue".to_string(),
                    inp.backup.newest_backup_ts.as_deref(),
                );
            }
        }
    }

    issues.sort_by(|a, b| a.severity.cmp(&b.severity).then_with(|| a.code.cmp(b.code)));
    issues.truncate(MAX_HEALTH_ISSUES);

    let status = if issues.iter().any(|i| i.severity == HealthSeverity::Error) {
        HealthStatus::Error
    } else if issues.iter().any(|i| i.severity == HealthSeverity::Warning) {
        HealthStatus::Warning
    } else {
        HealthStatus::Ok
    };

    HealthEvaluation {
        status,
        ok: status == HealthStatus::Ok,
        issues,
    }
}

/// Returns true when a single job failure reason indicates only that a model setting
/// was intentionally left unset (`models.<task> is not set ...`), rather than a
/// configured model whose key is missing, invalid, or unreachable.
fn is_unset_model_segment(seg: &str) -> bool {
    let mut s = seg.trim();
    if let Some(rest) = s.strip_prefix("llm:").or_else(|| s.strip_prefix("reader:")) {
        s = rest.trim_start();
    }
    if let Some(rest) = s.strip_prefix('[') {
        if let Some((_, after)) = rest.split_once(']') {
            s = after.trim_start();
        }
    }
    let Some(rest) = s.strip_prefix("models.") else {
        return false;
    };
    let Some((task, after_task)) = rest.split_once(' ') else {
        return false;
    };
    !task.is_empty()
        && task.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && after_task.starts_with("is not set")
}

/// Returns true when a failed job's detail string shows it stopped solely because one or
/// more required model settings are unset (not configured). Real job failures, unreachable
/// endpoints, and configured models missing their `MODEL_KEY_*` secret return false.
pub fn is_unset_model_failure(detail: &str) -> bool {
    let d = detail.trim();
    if let Some(rest) = d.strip_prefix("not_connected:") {
        let parts: Vec<&str> = rest.split(';').map(str::trim).filter(|p| !p.is_empty()).collect();
        return !parts.is_empty() && parts.iter().all(|p| is_unset_model_segment(p));
    }
    if let Some(rest) = d.strip_prefix("narrate.NotConnected:") {
        return is_unset_model_segment(rest);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    fn clean_inputs(now: DateTime<Utc>) -> HealthInputs {
        HealthInputs {
            now,
            uptime_s: 120,
            pass_running: false,
            pass_running_started: None,
            pass_every_secs: Some(3600),
            last_pass: None,
            last_cleanup: None,
            buffer_stall: BufferStallState::default(),
            hot_buffer_rows: 0,
            session_count: 0,
            embedder_configured: false,
            embedder_ok: false,
            assets_bucket_enabled: false,
            assets_bucket_has_error: false,
            storage_status: "pending".into(),
            storage_has_error: false,
            storage_warning_codes: Vec::new(),
            queue_failed_unrecovered: 0,
            backup: BackupHealthSummary {
                configured: false,
                schedule: "off".into(),
                destination_reachable: None,
                last_ok: None,
                last_finished: None,
                newest_backup_ts: None,
            },
        }
    }

    #[test]
    fn clean_day1_unconfigured_store_reports_ok_and_no_issues() {
        let now = Utc::now();
        let ev = evaluate_health(&clean_inputs(now));
        assert_eq!(ev.status, HealthStatus::Ok);
        assert!(ev.ok);
        assert!(ev.issues.is_empty());
    }

    #[test]
    fn failed_pass_flips_error_and_is_not_masked_by_passing_cleanup() {
        let now = Utc::now();
        let mut inp = clean_inputs(now);
        inp.last_pass = Some(LastRun {
            kind: "pass".into(),
            started: (now - Duration::seconds(20)).to_rfc3339(),
            finished: (now - Duration::seconds(10)).to_rfc3339(),
            seconds: 10,
            ok: false,
            error: Some("vectorize_pre: /secret/path node \"object:narration:uuid/001\" failed".into()),
        });
        inp.last_cleanup = Some(LastRun {
            kind: "cleanup".into(),
            started: (now - Duration::seconds(5)).to_rfc3339(),
            finished: now.to_rfc3339(),
            seconds: 5,
            ok: true,
            error: None,
        });
        let ev = evaluate_health(&inp);
        assert_eq!(ev.status, HealthStatus::Error);
        assert!(!ev.ok);
        assert_eq!(ev.issues.len(), 1);
        assert_eq!(ev.issues[0].code, "pass_failed");
        assert!(!ev.issues[0].summary.contains("/secret/path"));
        assert!(!ev.issues[0].summary.contains("uuid"));
    }

    #[test]
    fn missed_and_stalled_pass_watches_fire_after_grace_window() {
        let now = Utc::now();
        // Missed pass: scheduled every 3600s, uptime > 7500s with no completed pass.
        let mut overdue = clean_inputs(now);
        overdue.uptime_s = 7600;
        let ev_o = evaluate_health(&overdue);
        assert_eq!(ev_o.status, HealthStatus::Warning);
        assert_eq!(ev_o.issues[0].code, "pass_overdue");

        // Stalled running pass: running for > 2 hours.
        let mut stalled = clean_inputs(now);
        stalled.pass_running = true;
        stalled.pass_running_started = Some((now - Duration::seconds(7500)).to_rfc3339());
        let ev_s = evaluate_health(&stalled);
        assert_eq!(ev_s.status, HealthStatus::Warning);
        assert_eq!(ev_s.issues[0].code, "pass_stalled");

        // Disabled scheduler (pass_every_secs == None) does not flag pass_overdue.
        let mut off = clean_inputs(now);
        off.pass_every_secs = None;
        off.uptime_s = 100_000;
        assert_eq!(evaluate_health(&off).status, HealthStatus::Ok);
    }

    #[test]
    fn hot_buffer_stall_escalates_warning_to_error_and_catches_restart_backlog() {
        let now = Utc::now();
        let mut warn_inp = clean_inputs(now);
        warn_inp.buffer_stall = BufferStallState {
            unflushed_left: 42,
            consecutive_stalled_passes: 1,
            first_stalled_at: Some((now - Duration::minutes(90)).to_rfc3339()),
            observed_flush: true,
        };
        let ev_w = evaluate_health(&warn_inp);
        assert_eq!(ev_w.status, HealthStatus::Warning);
        assert!(!ev_w.ok);
        assert_eq!(ev_w.issues[0].code, "hot_buffer_stalled");

        let mut err_inp = clean_inputs(now);
        err_inp.buffer_stall = BufferStallState {
            unflushed_left: 1256,
            consecutive_stalled_passes: 2,
            first_stalled_at: Some((now - Duration::minutes(65)).to_rfc3339()),
            observed_flush: true,
        };
        let ev_e = evaluate_health(&err_inp);
        assert_eq!(ev_e.status, HealthStatus::Error);
        assert!(ev_e.issues[0].summary.contains("1,256"));

        let mut restart_inp = clean_inputs(now);
        restart_inp.hot_buffer_rows = 600;
        let ev_r = evaluate_health(&restart_inp);
        assert_eq!(ev_r.status, HealthStatus::Error);
        assert_eq!(ev_r.issues[0].code, "hot_buffer_stalled");
    }

    #[test]
    fn storage_health_uses_accurate_wording_per_warning_code_and_ignores_pending() {
        let now = Utc::now();
        let mut inp = clean_inputs(now);
        inp.storage_status = "pending".into();
        assert_eq!(evaluate_health(&inp).status, HealthStatus::Ok);

        inp.storage_status = "warning".into();
        inp.storage_warning_codes = vec!["catalog_parity_mismatch".into()];
        let ev_cat = evaluate_health(&inp);
        assert_eq!(ev_cat.status, HealthStatus::Warning);
        assert_eq!(ev_cat.issues[0].code, "storage_degraded");
        assert!(ev_cat.issues[0].summary.contains("catalog"), "got: {}", ev_cat.issues[0].summary);
        assert!(!ev_cat.issues[0].summary.contains("fragmented"));

        inp.storage_status = "critical".into();
        inp.storage_warning_codes = vec!["low_disk_space".into()];
        let ev_disk = evaluate_health(&inp);
        assert_eq!(ev_disk.status, HealthStatus::Error);
        assert!(ev_disk.issues[0].summary.contains("disk"));

        inp.storage_status = "unknown".into();
        inp.storage_warning_codes.clear();
        inp.storage_has_error = true;
        assert_eq!(evaluate_health(&inp).status, HealthStatus::Warning);
    }

    #[test]
    fn backup_guards_avoid_startup_probe_race_and_day1_false_overdue() {
        let now = Utc::now();
        let mut day1 = clean_inputs(now);
        day1.uptime_s = 600;
        day1.backup = BackupHealthSummary {
            configured: true,
            schedule: "daily".into(),
            destination_reachable: None,
            last_ok: None,
            last_finished: None,
            newest_backup_ts: None,
        };
        assert_eq!(evaluate_health(&day1).status, HealthStatus::Ok);

        let mut unreach = day1.clone();
        unreach.backup.destination_reachable = Some(false);
        let ev_u = evaluate_health(&unreach);
        assert_eq!(ev_u.status, HealthStatus::Warning);
        assert_eq!(ev_u.issues[0].code, "backup_destination_unreachable");

        let mut failed_old = day1.clone();
        failed_old.backup.destination_reachable = Some(true);
        failed_old.backup.last_ok = Some(false);
        failed_old.backup.last_finished = Some((now - Duration::hours(2)).to_rfc3339());
        failed_old.backup.newest_backup_ts = Some((now - Duration::hours(48)).to_rfc3339());
        let ev_fo = evaluate_health(&failed_old);
        assert_eq!(ev_fo.status, HealthStatus::Error);
        assert_eq!(ev_fo.issues[0].code, "backup_failed");
        assert_eq!(ev_fo.issues[1].code, "backup_overdue");
    }

    #[test]
    fn embedder_assets_and_queue_thresholds_behave_as_specified() {
        let now = Utc::now();
        let mut inp = clean_inputs(now);
        inp.embedder_configured = true;
        inp.embedder_ok = false;
        inp.assets_bucket_enabled = true;
        inp.assets_bucket_has_error = true;
        inp.queue_failed_unrecovered = 2;
        let ev = evaluate_health(&inp);
        assert_eq!(ev.status, HealthStatus::Error);
        let codes: Vec<&str> = ev.issues.iter().map(|i| i.code).collect();
        assert_eq!(codes, vec!["assets_bucket_down", "embedder_down", "queue_failed"]);
        assert_eq!(ev.issues[2].severity, HealthSeverity::Warning);

        inp.queue_failed_unrecovered = 5;
        let ev2 = evaluate_health(&inp);
        let q = ev2.issues.iter().find(|i| i.code == "queue_failed").unwrap();
        assert_eq!(q.severity, HealthSeverity::Error);
    }

    #[test]
    fn unconfigured_models_with_saved_chats_stay_ok_while_unreachable_or_real_failures_alert() {
        let now = Utc::now();

        // Saved chats with no models configured -> green ok, zero issues.
        let mut no_models = clean_inputs(now);
        no_models.session_count = 5;
        no_models.embedder_configured = false;
        no_models.embedder_ok = false;
        no_models.queue_failed_unrecovered = 0;
        let ev_ok = evaluate_health(&no_models);
        assert_eq!(ev_ok.status, HealthStatus::Ok);
        assert!(ev_ok.ok);
        assert!(ev_ok.issues.is_empty());

        // Configured embedder that cannot be reached -> red error (embedder_down).
        let mut broken_emb = no_models.clone();
        broken_emb.embedder_configured = true;
        broken_emb.embedder_ok = false;
        let ev_err = evaluate_health(&broken_emb);
        assert_eq!(ev_err.status, HealthStatus::Error);
        assert!(!ev_err.ok);
        assert_eq!(ev_err.issues.len(), 1);
        assert_eq!(ev_err.issues[0].code, "embedder_down");

        // No models configured + one real job failure -> still surfaces queue_failed.
        let mut real_fail = no_models.clone();
        real_fail.queue_failed_unrecovered = 1;
        let ev_warn = evaluate_health(&real_fail);
        assert_eq!(ev_warn.status, HealthStatus::Warning);
        assert!(!ev_warn.ok);
        assert_eq!(ev_warn.issues.len(), 1);
        assert_eq!(ev_warn.issues[0].code, "queue_failed");
    }

    #[test]
    fn is_unset_model_failure_matches_only_unset_model_settings() {
        // Pure unset-model stops are excluded from health failure counts.
        assert!(is_unset_model_failure(
            "not_connected: models.narrator is not set in the store's settings; models.summarizer is not set in the store's settings"
        ));
        assert!(is_unset_model_failure(
            "not_connected: models.narrator is not set in the store's settings (not connected)"
        ));
        assert!(is_unset_model_failure(
            "not_connected: models.node_miner is not set and the local-models add-on is not installed (torch is not importable) (not connected)"
        ));
        assert!(is_unset_model_failure(
            "narrate.NotConnected: llm: [narrator] models.narrator is not set in the store's settings (not connected)"
        ));
        assert!(is_unset_model_failure(
            "narrate.NotConnected: reader: models.node_miner is not set and torch is not importable (not connected)"
        ));

        // Real failures, missing API keys for configured models, invalid key names, and mixed errors still count.
        assert!(!is_unset_model_failure(
            "not_connected: models.narrator names the key MODEL_KEY_OPENAI, which is not set on this machine"
        ));
        assert!(!is_unset_model_failure(
            "not_connected: models.narrator: not connected: a key name must start with MODEL_KEY_"
        ));
        assert!(!is_unset_model_failure(
            "not_connected: models.narrator is not set in the store's settings; models.embedder names the key MODEL_KEY_X, which is not set on this machine"
        ));
        assert!(!is_unset_model_failure(
            "narrate.NotConnected: llm: the key MODEL_KEY_X is not set on this machine (not connected)"
        ));
        assert!(!is_unset_model_failure("not_connected: "));
        assert!(!is_unset_model_failure("HTTP 502 Bad Gateway"));
        assert!(!is_unset_model_failure(""));
    }

    #[test]
    fn sanitizer_strips_controls_bidi_tags_and_handles_non_ascii_backup_ts() {
        let dirty = "hello\u{061C}\u{202E}\u{2060}\u{E0041}world\n\t\x07  test";
        assert_eq!(sanitize_health_summary(dirty), "hello world test");
        let long = "a".repeat(250);
        let clean = sanitize_health_summary(&long);
        assert_eq!(clean.chars().count(), MAX_SUMMARY_CHARS);
        assert!(clean.ends_with("..."));
        // Non-ASCII timestamp must not panic when slicing.
        assert!(parse_backup_timestamp("éééééééééééé").is_none());
    }
}
