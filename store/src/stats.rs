//! `session_stats`: one row per session.
//!
//! The session list needs, for every session, its message count, first and last times, title, source,
//! whether it is a sub-agent, and when it was created. Keeping those facts here lets startup read a
//! small summary table instead of scanning every row of `raw`. The service's intake worker is the
//! table's only writer; the reads and writes below are the door it goes through.
//!
//! The table's name is the handle's own ([`Store::session_stats_table`]): `session_stats` for the
//! service, another name for a test, which must never create, rewrite or drop the real one.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use crate::reads::{Ints, Strs};
use crate::{sql_str, store_err, Error, RawSessionStat, Store, SESSION_STATS};

/// The table's columns, in order: `session, source, title, is_subagent, created, first_ts, last_ts,
/// messages`.
pub fn session_stats_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("session", DataType::Utf8, false),
        Field::new("source", DataType::Utf8, true),
        Field::new("title", DataType::Utf8, true),
        Field::new("is_subagent", DataType::Boolean, true),
        Field::new("created", DataType::Utf8, true),
        Field::new("first_ts", DataType::Utf8, true),
        Field::new("last_ts", DataType::Utf8, true),
        Field::new("messages", DataType::Int64, true),
        Field::new("kind", DataType::Utf8, true),
        Field::new("parent", DataType::Utf8, true),
        Field::new("turns", DataType::Int64, true),
        Field::new("replies", DataType::Int64, true),
        Field::new("narratable", DataType::Int64, true),
        Field::new("narratable_last", DataType::Int64, true),
        Field::new("given_title", DataType::Utf8, true),
        Field::new("given_by", DataType::Utf8, true),
        Field::new("given_at", DataType::Utf8, true),
        Field::new("origin", DataType::Utf8, true),
        Field::new("branch_point", DataType::Int64, true),
    ]))
}

const COLUMNS: [&str; 19] = [
    "session", "source", "title", "is_subagent", "created", "first_ts", "last_ts", "messages", "kind", "parent",
    "turns", "replies", "narratable", "narratable_last", "given_title", "given_by", "given_at", "origin", "branch_point",
];

/// Columns added after the initial `session_stats` schema (classification, turn/narratable counts,
/// user-assigned titles, and conversation branch tracking). Older tables lack these until
/// [`Store::ensure_session_stats_columns`] appends them as nullable columns in one commit.
pub const ADDED_COLUMNS: [&str; 11] = [
    "kind", "parent", "turns", "replies", "narratable", "narratable_last", "given_title", "given_by", "given_at",
    "origin", "branch_point",
];

/// Data type for each lazily added column: counts and `branch_point` are 64-bit integers, the rest text.
fn added_type(column: &str) -> DataType {
    if matches!(column, "turns" | "replies" | "narratable" | "narratable_last" | "branch_point") {
        DataType::Int64
    } else {
        DataType::Utf8
    }
}

impl Store {
    /// Whether the session-stats table exists yet. A list of names; no table is opened.
    pub async fn session_stats_exists(&self) -> Result<bool, Error> {
        if self.is_table_bucket() {
            // a table bucket lists nothing without its catalog: the table is there when its path opens
            return match crate::open_table(self, self.session_stats_table()).await {
                Ok(_) => Ok(true),
                Err(Error::Store(m)) if m.starts_with("no table ") => Ok(false),
                Err(e) => Err(e),
            };
        }
        Ok(self.table_names().await?.iter().any(|n| n == self.session_stats_table()))
    }

    /// Add any missing [`ADDED_COLUMNS`] to an older `session_stats` table as nullable columns in one
    /// commit; tables that already have them are left untouched. Returns the columns added. Until this
    /// runs, upserts omit missing columns and reads return defaults.
    pub async fn ensure_session_stats_columns(&self) -> Result<Vec<String>, Error> {
        if !self.session_stats_exists().await? {
            return Ok(Vec::new());
        }
        let tbl = self.open_write(self.session_stats_table()).await?;
        let schema = tbl.schema().await.map_err(store_err)?;
        let missing: Vec<String> =
            ADDED_COLUMNS.iter().filter(|c| schema.field_with_name(c).is_err()).map(|c| c.to_string()).collect();
        if missing.is_empty() {
            return Ok(missing);
        }
        let fields: Vec<Field> = missing.iter().map(|c| Field::new(c, added_type(c), true)).collect();
        tbl.add_columns()
            .transform(lancedb::table::NewColumnTransform::AllNulls(Arc::new(Schema::new(fields))))
            .execute()
            .await
            .map_err(|e| Error::Store(format!("{}: adding {missing:?}: {e}", self.session_stats_table())))?;
        Ok(missing)
    }

    /// Every row of the session-stats table, read as Arrow columns.
    pub async fn all_session_stats(&self) -> Result<Vec<RawSessionStat>, Error> {
        self.session_stats_where(None).await
    }

    /// One session's row, if it has one.
    pub async fn session_stat(&self, session: &str) -> Result<Option<RawSessionStat>, Error> {
        let filter = format!("session = {}", sql_str(session)?);
        Ok(self.session_stats_where(Some(&filter)).await?.into_iter().next())
    }

    /// Fetches rows for many sessions in batched scans (250 sessions per scan) rather than one read
    /// per session. Sessions with no row are absent from the returned map.
    pub async fn session_stats_for(
        &self,
        sessions: &[String],
    ) -> Result<std::collections::HashMap<String, RawSessionStat>, Error> {
        let mut out = std::collections::HashMap::new();
        for chunk in sessions.chunks(250) {
            let list = chunk.iter().map(|s| sql_str(s)).collect::<Result<Vec<_>, _>>()?.join(", ");
            let filter = format!("session IN ({list})");
            for st in self.session_stats_where(Some(&filter)).await? {
                out.insert(st.session.clone(), st);
            }
        }
        Ok(out)
    }

    /// Turns (`user`, `mail` and `assistant` messages) and replies (`assistant`) of many sessions, from `raw` in a
    /// few scans of two columns — what the narration decision needs, read once for a whole save instead
    /// of twice per session (B4 group G). A session with none is absent from the map.
    pub async fn raw_turns_and_replies_for(
        &self,
        sessions: &[String],
    ) -> Result<std::collections::HashMap<String, (usize, usize)>, Error> {
        let mut out: std::collections::HashMap<String, (usize, usize)> = std::collections::HashMap::new();
        for chunk in sessions.chunks(250) {
            let list = chunk.iter().map(|s| sql_str(s)).collect::<Result<Vec<_>, _>>()?.join(", ");
            let filter = format!("session IN ({list}) AND role IN ('user', 'mail', 'assistant')");
            self.scan("raw", Some(&filter), &["session", "role"], |b| {
                let (session, role) = (Strs::of(b, "session"), Strs::of(b, "role"));
                for i in 0..b.num_rows() {
                    let e = out.entry(session.get(i).to_string()).or_insert((0, 0));
                    e.0 += 1;
                    if role.get(i) == "assistant" {
                        e.1 += 1;
                    }
                }
            })
            .await?;
        }
        Ok(out)
    }

    async fn session_stats_where(&self, filter: Option<&str>) -> Result<Vec<RawSessionStat>, Error> {
        let table = self.session_stats_table().to_string();
        let mut out = Vec::new();
        self.scan(&table, filter, &COLUMNS, |b| {
            let s = |n| Strs::of(b, n);
            let (session, source, title, created, first, last) =
                (s("session"), s("source"), s("title"), s("created"), s("first_ts"), s("last_ts"));
            let sub = crate::reads::bools(b, "is_subagent");
            let messages = Ints::of(b, "messages");
            let (kind, parent) = (s("kind"), s("parent"));
            let (turns, replies) = (Ints::of(b, "turns"), Ints::of(b, "replies"));
            let (narr, narr_last) = (Ints::of(b, "narratable"), Ints::of(b, "narratable_last"));
            let (given, given_by, given_at) = (s("given_title"), s("given_by"), s("given_at"));
            let (origin, branch_point) = (s("origin"), Ints::of(b, "branch_point"));
            for i in 0..b.num_rows() {
                out.push(RawSessionStat {
                    session: session.get(i).to_string(),
                    source: source.get(i).to_string(),
                    title: title.get(i).to_string(),
                    created: created.get(i).to_string(),
                    first_ts: first.get(i).to_string(),
                    last_ts: last.get(i).to_string(),
                    messages: messages.get(i).max(0) as usize,
                    is_subagent: sub(i),
                    kind: kind.get(i).to_string(),
                    parent: parent.get(i).to_string(),
                    turns: turns.opt(i),
                    replies: replies.opt(i),
                    narratable: narr.opt(i),
                    narratable_last: narr_last.opt(i),
                    given_title: given.get(i).to_string(),
                    given_by: given_by.get(i).to_string(),
                    given_at: given_at.get(i).to_string(),
                    origin: origin.get(i).to_string(),
                    branch_point: branch_point.opt(i),
                });
            }
        })
        .await?;
        Ok(out)
    }

    /// Create the table with these rows: the one-time build from `raw`.
    ///
    /// Returns the new table's version, or `None` when the table already existed — someone else built
    /// it first — in which case nothing was written.
    pub async fn create_session_stats(&self, rows: &[RawSessionStat]) -> Result<Option<u64>, Error> {
        if self.pinned_versions().is_some() {
            return Err(Error::Store("refused: a write to session_stats through a read-only pinned handle".into()));
        }
        let schema = session_stats_schema();
        let batch = if rows.is_empty() {
            RecordBatch::new_empty(schema.clone())
        } else {
            let values: Vec<serde_json::Value> = rows
                .iter()
                .map(|r| serde_json::to_value(r).map_err(store_err))
                .collect::<Result<_, Error>>()?;
            let mut decoder = arrow_json::ReaderBuilder::new(schema.clone())
                .build_decoder()
                .map_err(store_err)?;
            decoder.serialize(&values).map_err(store_err)?;
            decoder
                .flush()
                .map_err(store_err)?
                .ok_or_else(|| Error::Store("session_stats: nothing to write".into()))?
        };
        if self.is_table_bucket() {
            // Declared through the catalog, then written by path: a table bucket never creates tables by name
            if self.session_stats_exists().await? {
                return Ok(None);
            }
            crate::declare_table(self, self.session_stats_table(), schema.clone()).await?;
            let tbl = self.open_write(self.session_stats_table()).await?;
            if batch.num_rows() > 0 {
                let reader: Box<dyn arrow_array::RecordBatchReader + Send> =
                    Box::new(arrow_array::RecordBatchIterator::new(vec![Ok(batch)], schema));
                tbl.add(reader).execute().await.map_err(store_err)?;
            }
            return Ok(Some(tbl.version().await.map_err(store_err)?));
        }
        match self.conn().create_table(self.session_stats_table(), batch).execute().await {
            Ok(tbl) => Ok(Some(tbl.version().await.map_err(store_err)?)),
            Err(lancedb::Error::TableAlreadyExists { .. }) => Ok(None),
            Err(e) => Err(store_err(e)),
        }
    }

    /// Backfills `turns` and `replies` from `raw` in one write for every record missing them.
    /// Returns the number of records updated.
    pub async fn fill_turns(&self) -> Result<usize, Error> {
        let lacking = self.session_stats_where(Some("turns IS NULL OR replies IS NULL")).await?;
        if lacking.is_empty() {
            return Ok(0);
        }
        let names: Vec<String> = lacking.iter().map(|s| s.session.clone()).collect();
        let counts = self.raw_turns_and_replies_for(&names).await?;
        let rows: Vec<RawSessionStat> = lacking
            .into_iter()
            .map(|mut st| {
                let (t, r) = counts.get(&st.session).copied().unwrap_or((0, 0));
                st.turns = Some(t as i64);
                st.replies = Some(r as i64);
                st
            })
            .collect();
        let (n, _) = self.upsert_session_stats(&rows).await?;
        Ok(n)
    }

    /// Counts narratable rows and finds the last narratable `seq` for many sessions from `raw` in
    /// batches of 250 sessions, filtering to narratable kinds. Sessions with none are absent from the map.
    pub async fn raw_narratable_for(
        &self,
        sessions: &[String],
    ) -> Result<std::collections::HashMap<String, (i64, i64)>, Error> {
        let mut out: std::collections::HashMap<String, (i64, i64)> = std::collections::HashMap::new();
        for chunk in sessions.chunks(250) {
            let list = chunk.iter().map(|s| sql_str(s)).collect::<Result<Vec<_>, _>>()?.join(", ");
            let filter = format!(
                "session IN ({list}) AND kind IN ('message', 'mail', 'response', 'thinking', 'tool_call')"
            );
            self.scan("raw", Some(&filter), &["session", "seq", "role", "kind", "text"], |b| {
                let (session, role, kind, text) =
                    (Strs::of(b, "session"), Strs::of(b, "role"), Strs::of(b, "kind"), Strs::of(b, "text"));
                let seq = Ints::of(b, "seq");
                for i in 0..b.num_rows() {
                    if crate::narratable(role.get(i), kind.get(i), text.get(i)) {
                        let e = out.entry(session.get(i).to_string()).or_insert((0, -1));
                        e.0 += 1;
                        e.1 = e.1.max(seq.get(i));
                    }
                }
            })
            .await?;
        }
        Ok(out)
    }

    /// Backfills narratable counts from `raw` in one write for any of these sessions missing them
    /// (called incrementally by the loose-ends check). Returns the filled records. Caller holds the
    /// session-stats lock.
    pub async fn fill_narratable(&self, sessions: &[String]) -> Result<Vec<RawSessionStat>, Error> {
        let have = self.session_stats_for(sessions).await?;
        let lacking: Vec<RawSessionStat> =
            have.into_values().filter(|st| st.narratable.is_none() || st.narratable_last.is_none()).collect();
        if lacking.is_empty() {
            return Ok(Vec::new());
        }
        let names: Vec<String> = lacking.iter().map(|s| s.session.clone()).collect();
        let counts = self.raw_narratable_for(&names).await?;
        let rows: Vec<RawSessionStat> = lacking
            .into_iter()
            .map(|mut st| {
                let (n, last) = counts.get(&st.session).copied().unwrap_or((0, -1));
                st.narratable = Some(n);
                st.narratable_last = Some(last);
                st
            })
            .collect();
        self.upsert_session_stats(&rows).await?;
        Ok(rows)
    }

    /// Upsert rows on `session`: the intake worker's write. Returns `(rows, version after)`.
    pub async fn upsert_session_stats(&self, rows: &[RawSessionStat]) -> Result<(usize, u64), Error> {
        let table = self.session_stats_table().to_string();
        self.upsert_on(&table, "session", rows).await
    }

    /// Remove one session's row. Not a door of the service: a test that deletes a session's `raw`
    /// rows by hand, to start from an unseen session, deletes its row here as well, or the intake
    /// worker would add to a count the store no longer holds.
    pub async fn delete_session_stat(&self, session: &str) -> Result<u64, Error> {
        let tbl = self.open_write(self.session_stats_table()).await?;
        tbl.delete(format!("session = {}", sql_str(session)?).as_str()).await.map_err(store_err)?;
        tbl.version().await.map_err(store_err)
    }

    /// Drop a test's session-stats table. Refuses the real one: the running service owns it.
    pub async fn drop_session_stats(&self) -> Result<(), Error> {
        if self.pinned_versions().is_some() {
            return Err(Error::Store("refused: a write to session_stats through a read-only pinned handle".into()));
        }
        if self.session_stats_table() == SESSION_STATS {
            return Err(Error::Store(format!("{SESSION_STATS} is the service's own table; not dropped")));
        }
        if self.is_table_bucket() {
            // Drop a test's table in a table bucket through the catalog; already-absent is a no-op
            let cfg = self.config();
            let url = format!(
                "{}/v1/table/{}${}${}/drop",
                cfg.catalog.trim_end_matches('/'),
                cfg.bucket,
                cfg.namespace,
                self.session_stats_table()
            );
            let http = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(30))
                .build()
                .map_err(|e| Error::Config(format!("catalog client: {e}")))?;
            let r = http
                .post(&url)
                .header("x-api-key", format!("{}:{}", cfg.access_key, cfg.secret_key))
                .json(&serde_json::json!({}))
                .send()
                .await
                .map_err(|e| Error::Store(format!("drop {}: {e}", self.session_stats_table())))?;
            if r.status().is_success() || r.status() == reqwest::StatusCode::NOT_FOUND {
                return Ok(());
            }
            return Err(Error::Store(format!("drop {}: {}", self.session_stats_table(), r.status())));
        }
        match self.conn().drop_table(self.session_stats_table(), &[]).await {
            Ok(()) | Err(lancedb::Error::TableNotFound { .. }) => Ok(()),
            Err(e) => Err(store_err(e)),
        }
    }
}
