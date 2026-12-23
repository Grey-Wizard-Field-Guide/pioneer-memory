//! The typed reads: everything the service asks the store for that is not express.
//!
//! Two private primitives do the work — `json_rows` (filter, columns, limit, offset, batches to
//! JSON) and `nearest_rows` (the same with a vector) — and every public method below is a filter
//! and a shape over them. The `WHERE` strings are all built here; no caller writes one, except the
//! inspector's own filter line, which arrives as text and is handed to LanceDB as it is.

use std::collections::HashMap;

use arrow_array::RecordBatch;
use arrow_schema::DataType;
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::{sql_in, sql_str, store_err, ColumnMeta, Error, Neighbour, Store, TablePage, TableStat};
use crate::rows::*;


/// A string longer than this is cut, with `…`, in the inspector's rows.
const CELL_MAX: usize = 400;
/// The most rows the service will pull into memory to sort a filtered table.
pub const SORTABLE_MAX: usize = 50_000;

/// LanceDB takes the limit as a signed count, so "everything" is the largest one it accepts.
const SCAN_ALL: usize = i32::MAX as usize;

/// The columns of `raw` the light index scan needs.
const RAW_LIGHT: [&str; 7] = ["session", "ts", "source", "title", "created", "is_subagent", "role"];

fn to_rows<T: DeserializeOwned>(values: Vec<Value>) -> Result<Vec<T>, Error> {
    values
        .into_iter()
        .map(|v| serde_json::from_value(v).map_err(|e| Error::Store(format!("row shape: {e}"))))
        .collect()
}

/// Arrow batches to JSON rows. The one place Arrow turns into something a caller can hold.
pub(crate) fn batches_to_json(batches: &[RecordBatch]) -> Result<Vec<Value>, Error> {
    let mut out = Vec::new();
    for batch in batches {
        if batch.num_rows() == 0 {
            continue;
        }
        let mut buf = Vec::new();
        let mut w = arrow_json::ArrayWriter::new(&mut buf);
        w.write_batches(&[batch]).map_err(store_err)?;
        w.finish().map_err(store_err)?;
        let rows: Vec<Value> = serde_json::from_slice(&buf).map_err(store_err)?;
        out.extend(rows);
    }
    Ok(out)
}

/// Which columns a table hides: vectors and blobs, never sent.
fn is_hidden(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::FixedSizeList(_, _)
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
    )
}

/// How the inspector spells an Arrow type.
fn type_name(dt: &DataType) -> String {
    match dt {
        DataType::Utf8 | DataType::LargeUtf8 => "str".into(),
        DataType::Int64 | DataType::Int32 => "int".into(),
        DataType::Float64 | DataType::Float32 => "float".into(),
        DataType::Boolean => "bool".into(),
        DataType::FixedSizeList(f, n) => format!("vec[{}; {}]", type_name(f.data_type()), n),
        DataType::List(f) => format!("list[{}]", type_name(f.data_type())),
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => "bytes".into(),
        other => format!("{other}"),
    }
}

// ---- columns read in place (bounded-memory streaming scans) --------------------------------
//
// A whole-table scan reads the columns it counts as Arrow arrays and folds them as each batch
// arrives; it never turns a row into a JSON value. A column the table does not have reads as
// empty, the way `#[serde(default)]` did.

/// A string column, whatever width Arrow gave it. A null or a missing column reads `""`.
#[derive(Clone, Copy)]
pub(crate) enum Strs<'a> {
    Utf8(&'a arrow_array::StringArray),
    Large(&'a arrow_array::LargeStringArray),
    View(&'a arrow_array::StringViewArray),
    Missing,
}

impl<'a> Strs<'a> {
    pub(crate) fn of(batch: &'a RecordBatch, name: &str) -> Strs<'a> {
        let Some(c) = batch.column_by_name(name) else { return Strs::Missing };
        let a = c.as_any();
        if let Some(s) = a.downcast_ref::<arrow_array::StringArray>() {
            Strs::Utf8(s)
        } else if let Some(s) = a.downcast_ref::<arrow_array::LargeStringArray>() {
            Strs::Large(s)
        } else if let Some(s) = a.downcast_ref::<arrow_array::StringViewArray>() {
            Strs::View(s)
        } else {
            Strs::Missing
        }
    }

    pub(crate) fn get(self, i: usize) -> &'a str {
        use arrow_array::Array;
        match self {
            Strs::Utf8(s) => if s.is_null(i) { "" } else { s.value(i) },
            Strs::Large(s) => if s.is_null(i) { "" } else { s.value(i) },
            Strs::View(s) => if s.is_null(i) { "" } else { s.value(i) },
            Strs::Missing => "",
        }
    }
}

/// An integer column, 64 or 32 bits. A null or a missing column reads `0`.
#[derive(Clone, Copy)]
pub(crate) enum Ints<'a> {
    I64(&'a arrow_array::Int64Array),
    I32(&'a arrow_array::Int32Array),
    Missing,
}

impl<'a> Ints<'a> {
    pub(crate) fn of(batch: &'a RecordBatch, name: &str) -> Ints<'a> {
        let Some(c) = batch.column_by_name(name) else { return Ints::Missing };
        let a = c.as_any();
        if let Some(s) = a.downcast_ref::<arrow_array::Int64Array>() {
            Ints::I64(s)
        } else if let Some(s) = a.downcast_ref::<arrow_array::Int32Array>() {
            Ints::I32(s)
        } else {
            Ints::Missing
        }
    }

    /// The value, or `None` for a null or a missing column.
    pub(crate) fn opt(self, i: usize) -> Option<i64> {
        use arrow_array::Array;
        match self {
            Ints::I64(s) => (!s.is_null(i)).then(|| s.value(i)),
            Ints::I32(s) => (!s.is_null(i)).then(|| s.value(i) as i64),
            Ints::Missing => None,
        }
    }

    pub(crate) fn get(self, i: usize) -> i64 {
        use arrow_array::Array;
        match self {
            Ints::I64(s) => if s.is_null(i) { 0 } else { s.value(i) },
            Ints::I32(s) => if s.is_null(i) { 0 } else { s.value(i) as i64 },
            Ints::Missing => 0,
        }
    }
}

/// A boolean column. A null or a missing column reads `false`.
pub(crate) fn bools<'a>(batch: &'a RecordBatch, name: &str) -> impl Fn(usize) -> bool + 'a {
    use arrow_array::Array;
    let col = batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<arrow_array::BooleanArray>());
    move |i| col.is_some_and(|c| !c.is_null(i) && c.value(i))
}

fn cut(v: Value) -> Value {
    match v {
        Value::String(s) if s.chars().count() > CELL_MAX => {
            Value::String(s.chars().take(CELL_MAX).collect::<String>() + "…")
        }
        Value::Array(a) => Value::Array(a.into_iter().map(cut).collect()),
        other => other,
    }
}

impl Store {
    // ---- the two primitives -------------------------------------------------------------

    /// Filter, select, page, collect: JSON rows out of one table.
    pub(crate) async fn json_rows(
        &self,
        table: &str,
        filter: Option<&str>,
        columns: Option<&[&str]>,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<Value>, Error> {
        let tbl = self.open_read(table).await?;
        let mut q = tbl.query().limit(limit);
        if offset > 0 {
            q = q.offset(offset);
        }
        if let Some(f) = filter {
            q = q.only_if(f);
        }
        if let Some(cols) = columns {
            q = q.select(Select::Columns(cols.iter().map(|c| c.to_string()).collect()));
        }
        let t0 = std::time::Instant::now();
        let batches: Vec<RecordBatch> = q
            .execute()
            .await
            .map_err(store_err)?
            .try_collect()
            .await
            .map_err(store_err)?;
        crate::readlog::batches(table, "query", t0, &batches, filter);
        batches_to_json(&batches)
    }

    /// The same, nearest first, with `_distance` on every row.
    pub(crate) async fn nearest_rows(
        &self,
        table: &str,
        vector: Vec<f32>,
        filter: Option<&str>,
        columns: &[&str],
        limit: usize,
    ) -> Result<Vec<Value>, Error> {
        let tbl = self.open_read(table).await?;
        let mut q = tbl
            .query()
            .nearest_to(vector)
            .map_err(store_err)?
            .limit(limit)
            .select(Select::Columns(columns.iter().map(|c| c.to_string()).collect()));
        if let Some(f) = filter {
            q = q.only_if(f);
        }
        let t0 = std::time::Instant::now();
        let batches: Vec<RecordBatch> = q
            .execute()
            .await
            .map_err(store_err)?
            .try_collect()
            .await
            .map_err(store_err)?;
        crate::readlog::batches(table, "nearest", t0, &batches, filter);
        batches_to_json(&batches)
    }

    /// The scan primitive: every row of a table (or of a filter), only the named columns the table
    /// has, handed to `each` one Arrow batch at a time as the stream yields it. Nothing is collected.
    pub(crate) async fn scan<F>(
        &self,
        table: &str,
        filter: Option<&str>,
        wanted: &[&str],
        mut each: F,
    ) -> Result<(), Error>
    where
        F: FnMut(&RecordBatch),
    {
        let tbl = self.open_read(table).await?;
        let schema = tbl.schema().await.map_err(store_err)?;
        let cols: Vec<String> = wanted
            .iter()
            .filter(|c| schema.field_with_name(c).is_ok())
            .map(|c| c.to_string())
            .collect();
        if cols.is_empty() {
            return Err(Error::Store(format!("{table} has none of the columns {wanted:?}")));
        }
        let mut q = tbl.query().select(Select::Columns(cols)).limit(SCAN_ALL);
        if let Some(f) = filter {
            q = q.only_if(f);
        }
        let t0 = std::time::Instant::now();
        let (mut rows, mut bytes) = (0usize, 0usize);
        let mut stream = q.execute().await.map_err(store_err)?;
        while let Some(batch) = stream.try_next().await.map_err(store_err)? {
            rows += batch.num_rows();
            bytes += batch.get_array_memory_size();
            each(&batch);
        }
        crate::readlog::read(table, "scan", t0, Some(rows), Some(bytes), filter);
        Ok(())
    }

    /// Rows matching a filter, without pulling any.
    pub(crate) async fn count_where(&self, table: &str, filter: Option<String>) -> Result<usize, Error> {
        let tbl = self.open_read(table).await?;
        let t0 = std::time::Instant::now();
        let n = tbl.count_rows(filter.clone()).await.map_err(store_err)?;
        crate::readlog::read(table, "count_rows", t0, Some(n), None, filter.as_deref());
        Ok(n)
    }

    // ---- tables -------------------------------------------------------------------------

    /// Every table the store holds, as LanceDB lists them.
    pub async fn table_names(&self) -> Result<Vec<String>, Error> {
        if self.is_table_bucket() {
            // A table bucket's tables are listed via its catalog (`list_tables`), never the connection
            return Ok(Box::pin(crate::list_tables(self, crate::StoreKind::TableBucket)).await?.into_iter().map(|t| t.table).collect());
        }
        self.conn().table_names().execute().await.map_err(store_err)
    }

    /// Rows and version for every table the store holds, alphabetically.
    pub async fn table_stats(&self) -> Result<Vec<TableStat>, Error> {
        if self.is_table_bucket() {
            // boxed: `list_tables` answers a plain store with this very method
            return Box::pin(crate::list_tables(self, crate::StoreKind::TableBucket)).await;
        }
        let mut out = Vec::new();
        for name in self.listed_tables().await? {
            let name = name.as_str();
            let tbl = self.open_read(name).await?;
            let rows = tbl.count_rows(None).await.map_err(store_err)?;
            let version = tbl.version().await.map_err(store_err)?;
            out.push(TableStat { table: name.to_string(), rows, version });
        }
        Ok(out)
    }

    /// Every table the store holds, alphabetically. This is the list the Manager shows and the set
    /// the inspector will open.
    ///
    /// Alphabetical on purpose, and with no curated order beside it. This was a hardcoded array of
    /// thirteen names, and a table missing from it could not be listed or opened: `session_stats`
    /// was settled after the array was written, so the one table holding each session's state was
    /// the one table the inspector refused to show, silently. Replacing the array with a preferred
    /// ORDER and an alphabetical tail kept the same hand-maintained list and the same failure, just
    /// degraded from invisible to misplaced. There is no such list now. The inspector is a thing you
    /// scan for a name, alphabetical is what that wants, and a new table needs nobody to remember
    /// it.
    pub async fn listed_tables(&self) -> Result<Vec<String>, Error> {
        let mut out = self.table_names().await?;
        out.sort();
        Ok(out)
    }

    /// A table's columns, and which of them are withheld.
    pub async fn table_columns(&self, table: &str) -> Result<(Vec<ColumnMeta>, Vec<String>), Error> {
        let schema = self
            .open_read(table)
            .await?
            .schema()
            .await
            .map_err(store_err)?;
        let mut cols = Vec::new();
        let mut hidden = Vec::new();
        for f in schema.fields() {
            if is_hidden(f.data_type()) {
                hidden.push(f.name().clone());
            } else {
                cols.push(ColumnMeta { name: f.name().clone(), type_name: type_name(f.data_type()) });
            }
        }
        Ok((cols, hidden))
    }

    /// One page of any table: filtered, optionally sorted in memory, long strings cut.
    ///
    /// LanceDB has no ORDER BY, so a sort means pulling the filtered rows and ordering them here.
    /// Above [`SORTABLE_MAX`] matching rows the page is answered unsorted, and says so.
    pub async fn table_page(
        &self,
        table: &str,
        filter: &str,
        order_by: &str,
        desc: bool,
        limit: usize,
        offset: usize,
    ) -> Result<TablePage, Error> {
        let (columns, hidden) = self.table_columns(table).await?;
        let names: Vec<&str> = columns.iter().map(|c| c.name.as_str()).collect();
        let f = if filter.trim().is_empty() { None } else { Some(filter.trim()) };
        let total = self.count_where(table, f.map(|s| s.to_string())).await?;

        let want_sort = !order_by.trim().is_empty() && columns.iter().any(|c| c.name == order_by);
        let sorted = want_sort && total <= SORTABLE_MAX;

        let rows = if sorted {
            let mut all = self.json_rows(table, f, Some(&names), total.max(1), 0).await?;
            let key = order_by.to_string();
            all.sort_by(|a, b| {
                let o = cmp_values(a.get(&key), b.get(&key));
                if desc { o.reverse() } else { o }
            });
            all.into_iter().skip(offset).take(limit).map(cut).collect()
        } else {
            self.json_rows(table, f, Some(&names), limit, offset)
                .await?
                .into_iter()
                .map(cut)
                .collect()
        };

        Ok(TablePage {
            table: table.to_string(),
            total,
            offset,
            limit,
            columns,
            hidden,
            rows,
            r#where: filter.to_string(),
            sorted,
        })
    }

}

/// One page of a table already open (a table-bucket table, opened by path with `open_table`): the
/// same page [`Store::table_page`] answers for a table opened by name, from the same helpers. Reads only.
pub(crate) async fn page_of_table(
    tbl: &lancedb::Table,
    table: &str,
    filter: &str,
    order_by: &str,
    desc: bool,
    limit: usize,
    offset: usize,
) -> Result<TablePage, Error> {
    let schema = tbl.schema().await.map_err(store_err)?;
    let mut columns = Vec::new();
    let mut hidden = Vec::new();
    for f in schema.fields() {
        if is_hidden(f.data_type()) {
            hidden.push(f.name().clone());
        } else {
            columns.push(ColumnMeta { name: f.name().clone(), type_name: type_name(f.data_type()) });
        }
    }
    let names: Vec<String> = columns.iter().map(|c| c.name.clone()).collect();
    let f = if filter.trim().is_empty() { None } else { Some(filter.trim().to_string()) };
    let total = tbl.count_rows(f.clone()).await.map_err(store_err)?;
    let want_sort = !order_by.trim().is_empty() && columns.iter().any(|c| c.name == order_by);
    let sorted = want_sort && total <= SORTABLE_MAX;
    let fetch = |limit: usize, offset: usize| {
        let mut q = tbl.query().limit(limit).select(Select::Columns(names.clone()));
        if offset > 0 {
            q = q.offset(offset);
        }
        if let Some(f) = &f {
            q = q.only_if(f.clone());
        }
        q
    };
    let read = |q: lancedb::query::Query| async move {
        let batches: Vec<RecordBatch> =
            q.execute().await.map_err(store_err)?.try_collect().await.map_err(store_err)?;
        batches_to_json(&batches)
    };
    let rows = if sorted {
        let mut all = read(fetch(total.max(1), 0)).await?;
        all.sort_by(|a, b| {
            let o = cmp_values(a.get(order_by), b.get(order_by));
            if desc { o.reverse() } else { o }
        });
        all.into_iter().skip(offset).take(limit).map(cut).collect()
    } else {
        read(fetch(limit, offset)).await?.into_iter().map(cut).collect()
    };
    Ok(TablePage {
        table: table.to_string(),
        total,
        offset,
        limit,
        columns,
        hidden,
        rows,
        r#where: filter.to_string(),
        sorted,
    })
}

impl Store {
    // ---- raw ----------------------------------------------------------------------------

    /// How many messages of a session the store holds.
    pub async fn raw_count(&self, session: &str) -> Result<usize, Error> {
        self.count_where("raw", Some(format!("session = {}", sql_str(session)?))).await
    }

    /// Every column of a session's rows from `seq >= from`, in `seq` order: what a cut keeps aside
    /// before it removes them (B4 D4).
    pub async fn raw_rows_from(&self, session: &str, from: usize) -> Result<Vec<RawRow>, Error> {
        let filter = format!("session = {} AND seq >= {from}", sql_str(session)?);
        let n = self.count_where("raw", Some(filter.clone())).await?;
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut rows: Vec<RawRow> = to_rows(self.json_rows("raw", Some(&filter), None, n, 0).await?)?;
        rows.sort_by_key(|r| r.seq);
        Ok(rows)
    }

    /// How many of a session's messages are someone speaking (`user`, `mail` or `assistant`), and how many of
    /// those are the assistant's: the `turns` and `replies` the classifier's `no-conversation` class
    /// is decided on (decisions.toml; capture rules P3). Two counts, no rows read.
    pub async fn raw_turns_and_replies(&self, session: &str) -> Result<(usize, usize), Error> {
        let s = sql_str(session)?;
        let turns = self.count_where("raw", Some(format!("session = {s} AND role IN ('user', 'mail', 'assistant')"))).await?;
        let replies = self.count_where("raw", Some(format!("session = {s} AND role = 'assistant'"))).await?;
        Ok((turns, replies))
    }

    /// One page of a session's messages, in `seq` order. `seq` is contiguous, so the page is a
    /// range on it rather than an offset into an unordered scan.
    pub async fn raw_page(&self, session: &str, offset: usize, limit: usize) -> Result<Vec<RawRow>, Error> {
        let filter = format!(
            "session = {} AND seq >= {} AND seq < {}",
            sql_str(session)?,
            offset,
            offset + limit
        );
        let mut rows: Vec<RawRow> = to_rows(self.json_rows("raw", Some(&filter), None, limit, 0).await?)?;
        rows.sort_by_key(|r| r.seq);
        Ok(rows)
    }

    /// A session's `(seq, role, kind, text, ts)` in order: what the cursor's running hash folds over,
    /// with the clock an intake job's truncating post takes its session's first and last times from.
    pub async fn raw_chain_rows(&self, session: &str) -> Result<Vec<RawRow>, Error> {
        let filter = format!("session = {}", sql_str(session)?);
        self.chain_rows_where(&filter).await
    }

    /// The same columns for `from <= seq < to` only: what an intake verify reads from its session's
    /// last verified point (5.2, "Maintenance costs what changed, never the whole history").
    pub async fn raw_chain_rows_from(&self, session: &str, from: usize, to: usize) -> Result<Vec<RawRow>, Error> {
        let filter = format!("session = {} AND seq >= {from} AND seq < {to}", sql_str(session)?);
        self.chain_rows_where(&filter).await
    }

    async fn chain_rows_where(&self, filter: &str) -> Result<Vec<RawRow>, Error> {
        let mut rows: Vec<RawRow> = Vec::new();
        self.scan("raw", Some(filter), &["seq", "role", "kind", "text", "ts"], |b| {
            let (seq, role, kind, text, ts) = (
                Ints::of(b, "seq"),
                Strs::of(b, "role"),
                Strs::of(b, "kind"),
                Strs::of(b, "text"),
                Strs::of(b, "ts"),
            );
            for i in 0..b.num_rows() {
                rows.push(RawRow {
                    seq: seq.get(i),
                    role: role.get(i).to_string(),
                    kind: kind.get(i).to_string(),
                    text: text.get(i).to_string(),
                    ts: ts.get(i).to_string(),
                    ..Default::default()
                });
            }
        })
        .await?;
        self.count_rows_read("raw", rows.len());
        rows.sort_by_key(|r| r.seq);
        Ok(rows)
    }

    /// The light scan behind the session list: every `raw` row's session, clock and writer, read as
    /// Arrow columns and folded to one record per session as the batches arrive.
    ///
    /// Since `session_stats` (5.2, "One row per session") the service calls this once in the life of
    /// the store, to build that table when it is missing, and never at an ordinary start.
    pub async fn raw_session_index(&self) -> Result<Vec<RawSessionStat>, Error> {
        self.raw_session_stats(None).await
    }

    /// The same fold over one session's `raw` rows: what the one-time build recounts a session from
    /// when a post landed while the build was scanning.
    pub async fn raw_session_stat(&self, session: &str) -> Result<Option<RawSessionStat>, Error> {
        let filter = format!("session = {}", sql_str(session)?);
        Ok(self.raw_session_stats(Some(&filter)).await?.into_iter().next())
    }

    async fn raw_session_stats(&self, filter: Option<&str>) -> Result<Vec<RawSessionStat>, Error> {
        let mut by_session: HashMap<String, RawSessionStat> = HashMap::new();
        self.scan("raw", filter, &RAW_LIGHT, |b| {
            let (session, ts, source, title, created) = (
                Strs::of(b, "session"),
                Strs::of(b, "ts"),
                Strs::of(b, "source"),
                Strs::of(b, "title"),
                Strs::of(b, "created"),
            );
            let sub = bools(b, "is_subagent");
            let role = Strs::of(b, "role");
            for i in 0..b.num_rows() {
                let s = session.get(i);
                if s.is_empty() {
                    continue;
                }
                if !by_session.contains_key(s) {
                    by_session.insert(
                        s.to_string(),
                        RawSessionStat { session: s.to_string(), turns: Some(0), replies: Some(0), ..Default::default() },
                    );
                }
                let e = by_session.get_mut(s).expect("inserted above");
                e.messages += 1;
                match role.get(i) {
                    "user" | "mail" => *e.turns.get_or_insert(0) += 1,
                    "assistant" => {
                        *e.turns.get_or_insert(0) += 1;
                        *e.replies.get_or_insert(0) += 1;
                    }
                    _ => {}
                }
                if e.source.is_empty() {
                    e.source.push_str(source.get(i));
                }
                if e.title.is_empty() {
                    e.title.push_str(title.get(i));
                }
                if e.created.is_empty() {
                    e.created.push_str(created.get(i));
                }
                if sub(i) {
                    e.is_subagent = true;
                }
                let t = ts.get(i);
                if !t.is_empty() {
                    if e.first_ts.is_empty() || t < e.first_ts.as_str() {
                        e.first_ts = t.to_string();
                    }
                    if t > e.last_ts.as_str() {
                        e.last_ts = t.to_string();
                    }
                }
            }
        })
        .await?;
        Ok(by_session.into_values().collect())
    }

    // ---- runs, beats, tiles ---------------------------------------------------------------

    /// Every `digest_run` row: the four columns the list shows, read as Arrow columns.
    pub async fn all_runs(&self) -> Result<Vec<DigestRunRow>, Error> {
        let mut out = Vec::new();
        self.scan("digest_run", None, &["run_id", "session", "narration_fp", "created"], |b| {
            let (run, session, nfp, created) = (
                Strs::of(b, "run_id"),
                Strs::of(b, "session"),
                Strs::of(b, "narration_fp"),
                Strs::of(b, "created"),
            );
            for i in 0..b.num_rows() {
                out.push(DigestRunRow {
                    run_id: run.get(i).to_string(),
                    session: session.get(i).to_string(),
                    narration_fp: nfp.get(i).to_string(),
                    created: created.get(i).to_string(),
                });
            }
        })
        .await?;
        Ok(out)
    }

    /// The runs of one session, newest `created` first.
    pub async fn runs_for_session(&self, session: &str) -> Result<Vec<DigestRunRow>, Error> {
        let filter = format!("session = {}", sql_str(session)?);
        let mut rows: Vec<DigestRunRow> =
            to_rows(self.json_rows("digest_run", Some(&filter), None, 1000, 0).await?)?;
        rows.sort_by(|a, b| b.created.cmp(&a.created));
        Ok(rows)
    }

    /// The newest run of a session, or `None`.
    pub async fn newest_run(&self, session: &str) -> Result<Option<DigestRunRow>, Error> {
        Ok(self.runs_for_session(session).await?.into_iter().next())
    }

    /// Every `session_summary` row, read as Arrow columns.
    pub async fn all_session_summaries(&self) -> Result<Vec<SessionSummaryRow>, Error> {
        let cols = ["session", "run_id", "title", "sentence", "top_tile_id", "top_rank", "model", "created"];
        let mut out = Vec::new();
        self.scan("session_summary", None, &cols, |b| {
            let s = |n| Strs::of(b, n);
            let (session, run, title, sentence, top, model, created) =
                (s("session"), s("run_id"), s("title"), s("sentence"), s("top_tile_id"), s("model"), s("created"));
            let rank = Ints::of(b, "top_rank");
            for i in 0..b.num_rows() {
                out.push(SessionSummaryRow {
                    session: session.get(i).to_string(),
                    run_id: run.get(i).to_string(),
                    title: title.get(i).to_string(),
                    sentence: sentence.get(i).to_string(),
                    top_tile_id: top.get(i).to_string(),
                    top_rank: rank.get(i),
                    model: model.get(i).to_string(),
                    created: created.get(i).to_string(),
                });
            }
        })
        .await?;
        Ok(out)
    }

    /// One session's summary row, if it has one.
    pub async fn session_summary(&self, session: &str) -> Result<Option<SessionSummaryRow>, Error> {
        let filter = format!("session = {}", sql_str(session)?);
        let rows: Vec<SessionSummaryRow> =
            to_rows(self.json_rows("session_summary", Some(&filter), None, 4, 0).await?)?;
        Ok(rows.into_iter().next())
    }

    /// `(run_id, rank) -> tile count` over the whole of `narrative_summary`.
    pub async fn tile_counts(&self) -> Result<HashMap<(String, i64), usize>, Error> {
        self.tile_counts_with_visibility(crate::Visibility::ReadyOnly).await
    }

    /// Like [`Store::tile_counts`], with explicit hot-buffer [`crate::Visibility`].
    pub async fn tile_counts_with_visibility(
        &self,
        vis: crate::Visibility,
    ) -> Result<HashMap<(String, i64), usize>, Error> {
        if self.is_table_bucket() {
            return self.live_tile_counts_with_visibility(vis).await;
        }
        let mut nested: HashMap<String, HashMap<i64, usize>> = HashMap::new();
        self.scan("narrative_summary", None, &["run_id", "rank"], |b| {
            let (run, rank) = (Strs::of(b, "run_id"), Ints::of(b, "rank"));
            for i in 0..b.num_rows() {
                let r = run.get(i);
                if !nested.contains_key(r) {
                    nested.insert(r.to_string(), HashMap::new());
                }
                *nested.get_mut(r).expect("inserted above").entry(rank.get(i)).or_insert(0) += 1;
            }
        })
        .await?;
        Ok(nested
            .into_iter()
            .flat_map(|(r, ranks)| ranks.into_iter().map(move |(k, n)| ((r.clone(), k), n)))
            .collect())
    }

    /// One run's tiles at one rank, in `seq` order.
    pub async fn tiles_of_run(&self, run_id: &str, rank: i64) -> Result<Vec<TileRow>, Error> {
        self.tiles_of_run_with_visibility(run_id, rank, crate::Visibility::ReadyOnly).await
    }

    /// Like [`Store::tiles_of_run`], with explicit hot-buffer [`crate::Visibility`].
    pub async fn tiles_of_run_with_visibility(
        &self,
        run_id: &str,
        rank: i64,
        vis: crate::Visibility,
    ) -> Result<Vec<TileRow>, Error> {
        if self.is_table_bucket() {
            return self.live_tiles_of_run_with_visibility(run_id, rank, vis).await;
        }
        let filter = format!("run_id = {} AND rank = {}", sql_str(run_id)?, rank);
        let cols = ["id", "session", "run_id", "narration_fp", "rollup_fp", "rank", "seq", "lo", "hi", "text", "ts"];
        let mut rows: Vec<TileRow> = to_rows(
            self.json_rows("narrative_summary", Some(&filter), Some(&cols), 4096, 0).await?,
        )?;
        rows.sort_by_key(|r| r.seq);
        Ok(rows)
    }

    /// The ranks one run holds, with their counts, coarsest last.
    pub async fn ranks_of_run(&self, run_id: &str) -> Result<Vec<(i64, usize)>, Error> {
        self.ranks_of_run_with_visibility(run_id, crate::Visibility::ReadyOnly).await
    }

    /// Like [`Store::ranks_of_run`], with explicit hot-buffer [`crate::Visibility`].
    pub async fn ranks_of_run_with_visibility(
        &self,
        run_id: &str,
        vis: crate::Visibility,
    ) -> Result<Vec<(i64, usize)>, Error> {
        if self.is_table_bucket() {
            return self.live_ranks_of_run_with_visibility(run_id, vis).await;
        }
        let filter = format!("run_id = {}", sql_str(run_id)?);
        let rows = self
            .json_rows("narrative_summary", Some(&filter), Some(&["rank"]), 100_000, 0)
            .await?;
        let mut counts: HashMap<i64, usize> = HashMap::new();
        for r in rows {
            *counts.entry(r.get("rank").and_then(|v| v.as_i64()).unwrap_or(0)).or_insert(0) += 1;
        }
        let mut out: Vec<(i64, usize)> = counts.into_iter().collect();
        out.sort_by_key(|(r, _)| *r);
        Ok(out)
    }

    /// One beat by id.
    pub async fn beat_by_id(&self, id: &str) -> Result<Option<BeatRow>, Error> {
        self.beat_by_id_with_visibility(id, crate::Visibility::ReadyOnly).await
    }

    /// Like [`Store::beat_by_id`], with explicit hot-buffer [`crate::Visibility`].
    pub async fn beat_by_id_with_visibility(&self, id: &str, vis: crate::Visibility) -> Result<Option<BeatRow>, Error> {
        if self.is_table_bucket() {
            return Ok(self.live_beats_by_ids_with_visibility(&[id.to_string()], vis).await?.into_iter().next());
        }
        let filter = format!("id = {}", sql_str(id)?);
        Ok(to_rows::<BeatRow>(self.json_rows("session_cache", Some(&filter), None, 1, 0).await?)?
            .into_iter()
            .next())
    }

    /// One tile by id.
    pub async fn tile_by_id(&self, id: &str) -> Result<Option<TileRow>, Error> {
        self.tile_by_id_with_visibility(id, crate::Visibility::ReadyOnly).await
    }

    /// Like [`Store::tile_by_id`], with explicit hot-buffer [`crate::Visibility`].
    pub async fn tile_by_id_with_visibility(&self, id: &str, vis: crate::Visibility) -> Result<Option<TileRow>, Error> {
        if self.is_table_bucket() {
            return Ok(self.live_tiles_by_ids_with_visibility(&[id.to_string()], vis).await?.into_iter().next());
        }
        let filter = format!("id = {}", sql_str(id)?);
        let cols = ["id", "session", "run_id", "narration_fp", "rollup_fp", "rank", "seq", "lo", "hi", "text", "ts"];
        Ok(to_rows::<TileRow>(
            self.json_rows("narrative_summary", Some(&filter), Some(&cols), 1, 0).await?,
        )?
        .into_iter()
        .next())
    }

    // ---- nodes and edges -------------------------------------------------------------------

    /// One node by id, without its vector.
    pub async fn node_by_id(&self, id: &str) -> Result<Option<NodeRow>, Error> {
        Ok(self.nodes_by_ids(&[id.to_string()]).await?.into_iter().next())
    }

    /// Nodes by id, without their vectors: one `WHERE id IN (...)`.
    pub async fn nodes_by_ids(&self, ids: &[String]) -> Result<Vec<NodeRow>, Error> {
        if self.is_table_bucket() {
            return self.live_nodes_by_ids(ids).await;
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let filter = format!("id IN {}", sql_in(ids)?);
        let cols = ["id", "category", "modality", "text", "title", "asset_ref", "project", "ts_first", "ts_last", "meta"];
        to_rows(self.json_rows("nodes", Some(&filter), Some(&cols), ids.len(), 0).await?)
    }

    /// The edges out of one node.
    pub async fn edges_from(&self, src: &str) -> Result<Vec<EdgeRow>, Error> {
        if self.is_table_bucket() {
            return self.live_edges_from_many(&[src.to_string()]).await;
        }
        let filter = format!("src = {}", sql_str(src)?);
        to_rows(self.json_rows("edges", Some(&filter), None, 4096, 0).await?)
    }

    /// The edges into one node.
    pub async fn edges_to(&self, dst: &str) -> Result<Vec<EdgeRow>, Error> {
        if self.is_table_bucket() {
            return self.live_edges_to(dst).await;
        }
        let filter = format!("dst = {}", sql_str(dst)?);
        to_rows(self.json_rows("edges", Some(&filter), None, 4096, 0).await?)
    }

    /// The edges written at one clock: the point-to-point links a reading wrote at the moment it
    /// read a block (section 5.1's rule, and section 12 note 6 on how fragile it is).
    pub async fn edges_at(&self, ts: &str) -> Result<Vec<EdgeRow>, Error> {
        self.edges_at_many(&[ts.to_string()]).await
    }

    /// The edges out of many nodes at once: one `WHERE src IN (...)`. A page of blocks wants every
    /// block's readings, and a query per block is a query per block.
    pub async fn edges_from_many(&self, srcs: &[String]) -> Result<Vec<EdgeRow>, Error> {
        if self.is_table_bucket() {
            return self.live_edges_from_many(srcs).await;
        }
        if srcs.is_empty() {
            return Ok(Vec::new());
        }
        let filter = format!("src IN {}", sql_in(srcs)?);
        to_rows(self.json_rows("edges", Some(&filter), None, 200_000, 0).await?)
    }

    /// The edges written at any of these clocks: one `WHERE ts IN (...)`.
    pub async fn edges_at_many(&self, times: &[String]) -> Result<Vec<EdgeRow>, Error> {
        if self.is_table_bucket() {
            return self.live_edges_at_many(times).await;
        }
        let times: Vec<String> = times.iter().filter(|t| !t.is_empty()).cloned().collect();
        if times.is_empty() {
            return Ok(Vec::new());
        }
        let filter = format!("ts IN {}", sql_in(&times)?);
        to_rows(self.json_rows("edges", Some(&filter), None, 200_000, 0).await?)
    }

    /// How many edges leave a node.
    pub async fn edge_count_from(&self, src: &str) -> Result<usize, Error> {
        if self.is_table_bucket() {
            return Ok(self.live_edges_from_many(&[src.to_string()]).await?.len());
        }
        self.count_where("edges", Some(format!("src = {}", sql_str(src)?))).await
    }

    /// `src -> how many edges leave it`, over the whole of `edges` in one scan of one column.
    ///
    /// The Documents tab wants a count for every document at once; a query per document is a
    /// query per document, and there are thousands.
    pub async fn edge_counts_by_src(&self) -> Result<HashMap<String, usize>, Error> {
        if self.is_table_bucket() {
            return self.live_edge_counts_by_src().await;
        }
        let mut out: HashMap<String, usize> = HashMap::new();
        self.scan("edges", None, &["src"], |b| {
            let src = Strs::of(b, "src");
            for i in 0..b.num_rows() {
                let s = src.get(i);
                match out.get_mut(s) {
                    Some(n) => *n += 1,
                    None => {
                        out.insert(s.to_string(), 1);
                    }
                }
            }
        })
        .await?;
        Ok(out)
    }

    /// The document objects: `category = 'object'`, `modality = 'text'`, and not a narration
    /// object (whose ids begin `object:narr:` or `object:tile:`).
    pub async fn documents(&self) -> Result<Vec<NodeRow>, Error> {
        if self.is_table_bucket() {
            return self.live_documents().await;
        }
        let filter = "category = 'object' AND modality = 'text'";
        let cols = ["id", "category", "modality", "text", "title", "asset_ref", "project", "ts_first", "ts_last", "meta"];
        let rows: Vec<NodeRow> =
            to_rows(self.json_rows("nodes", Some(filter), Some(&cols), 100_000, 0).await?)?;
        Ok(rows
            .into_iter()
            .filter(|n| !n.id.starts_with("object:narr:") && !n.id.starts_with("object:tile:"))
            .collect())
    }

    // ---- search ---------------------------------------------------------------------------

    /// The embedding recipe the store's vectors were written with.
    pub async fn embed_fingerprint(&self) -> Result<String, Error> {
        if self.is_table_bucket() {
            return Err(Error::Config("embed_run is retired on a table-bucket store (F6 rule 5): a vector's setup is on its map row".into()));
        }
        let rows = self.json_rows("embed_run", None, Some(&["embed_fp", "created"]), 16, 0).await?;
        Ok(rows
            .last()
            .and_then(|r| r.get("embed_fp"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string())
    }

    /// The nearest narration blocks to a vector: `node_embedding` under one embedding recipe.
    pub async fn nearest_blocks(
        &self,
        vector: Vec<f32>,
        embed_fp: &str,
        limit: usize,
    ) -> Result<Vec<Neighbour>, Error> {
        if self.is_table_bucket() {
            return Err(Error::Config("nearest_blocks is today's search; a table-bucket store is searched with live_nearest_blocks".into()));
        }
        let filter = format!("embed_fp = {}", sql_str(embed_fp)?);
        let rows = self
            .nearest_rows("node_embedding", vector, Some(&filter), &["node_id"], limit)
            .await?;
        Ok(rows
            .into_iter()
            .map(|r| Neighbour {
                node_id: r.get("node_id").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                distance: r.get("_distance").and_then(|v| v.as_f64()).unwrap_or(f64::NAN),
            })
            .collect())
    }

    /// The nearest points to a vector: `nodes` that are not narration objects.
    pub async fn nearest_points(
        &self,
        vector: Vec<f32>,
        limit: usize,
    ) -> Result<Vec<(NodeRow, f64)>, Error> {
        if self.is_table_bucket() {
            return Err(Error::Config("nearest_points is today's search; a table-bucket store is searched with live_nearest_points".into()));
        }
        let cols = ["id", "category", "modality", "text", "title", "project", "ts_first", "ts_last", "meta"];
        let rows = self
            .nearest_rows("nodes", vector, Some("category != 'object'"), &cols, limit)
            .await?;
        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            let d = r.get("_distance").and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
            let node: NodeRow = serde_json::from_value(r).map_err(|e| Error::Store(format!("row shape: {e}")))?;
            out.push((node, d));
        }
        Ok(out)
    }

    /// The beats among a set of ids, by id.
    pub async fn beats_by_ids(&self, ids: &[String]) -> Result<Vec<BeatRow>, Error> {
        self.beats_by_ids_with_visibility(ids, crate::Visibility::ReadyOnly).await
    }

    /// Like [`Store::beats_by_ids`], with explicit hot-buffer [`crate::Visibility`].
    pub async fn beats_by_ids_with_visibility(
        &self,
        ids: &[String],
        vis: crate::Visibility,
    ) -> Result<Vec<BeatRow>, Error> {
        if self.is_table_bucket() {
            return self.live_beats_by_ids_with_visibility(ids, vis).await;
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let filter = format!("id IN {}", sql_in(ids)?);
        to_rows(self.json_rows("session_cache", Some(&filter), None, ids.len(), 0).await?)
    }

    /// The tiles among a set of ids, by id.
    pub async fn tiles_by_ids(&self, ids: &[String]) -> Result<Vec<TileRow>, Error> {
        self.tiles_by_ids_with_visibility(ids, crate::Visibility::ReadyOnly).await
    }

    /// Like [`Store::tiles_by_ids`], with explicit hot-buffer [`crate::Visibility`].
    pub async fn tiles_by_ids_with_visibility(
        &self,
        ids: &[String],
        vis: crate::Visibility,
    ) -> Result<Vec<TileRow>, Error> {
        if self.is_table_bucket() {
            return self.live_tiles_by_ids_with_visibility(ids, vis).await;
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let filter = format!("id IN {}", sql_in(ids)?);
        let cols = ["id", "session", "run_id", "narration_fp", "rollup_fp", "rank", "seq", "lo", "hi", "text", "ts"];
        to_rows(self.json_rows("narrative_summary", Some(&filter), Some(&cols), ids.len(), 0).await?)
    }

    // ---- assets -----------------------------------------------------------------------------

    /// One asset's row without its bytes, by content address (section 5.1, the asset door).
    ///
    /// Includes bucket-relative `s3_key` whenever the live `assets` table carries that column,
    /// while remaining safe on pre-migration tables without `s3_key`.
    pub async fn asset_meta(&self, sha256: &str) -> Result<Option<AssetMeta>, Error> {
        let tbl = self.open_read("assets").await?;
        let schema = tbl.schema().await.map_err(store_err)?;
        let filter = format!("sha256 = {}", sql_str(sha256)?);
        let rows: Vec<AssetMeta> = if schema.field_with_name("s3_key").is_ok() {
            let cols = ["sha256", "kind", "mime", "byte_len", "s3_key"];
            to_rows(self.json_rows("assets", Some(&filter), Some(&cols), 1, 0).await?)?
        } else {
            let cols = ["sha256", "kind", "mime", "byte_len"];
            to_rows(self.json_rows("assets", Some(&filter), Some(&cols), 1, 0).await?)?
        };
        Ok(rows.into_iter().next())
    }

    /// One asset's mime and inline bytes, by content address.
    ///
    /// Returns `Ok(None)` cleanly on 5-column metadata-only S3-native `assets` tables where the
    /// legacy `data` column is absent.
    pub async fn asset_bytes(&self, sha256: &str) -> Result<Option<(String, Vec<u8>)>, Error> {
        use arrow_array::{
            Array, BinaryArray, BinaryViewArray, LargeBinaryArray, LargeStringArray, StringArray,
        };
        let tbl = self.open_read("assets").await?;
        let schema = tbl.schema().await.map_err(store_err)?;
        if schema.field_with_name("data").is_err() {
            return Ok(None);
        }
        let batches: Vec<RecordBatch> = tbl
            .query()
            .only_if(format!("sha256 = {}", sql_str(sha256)?))
            .select(Select::Columns(vec!["mime".to_string(), "data".to_string()]))
            .limit(1)
            .execute()
            .await
            .map_err(store_err)?
            .try_collect()
            .await
            .map_err(store_err)?;
        for batch in batches {
            if batch.num_rows() == 0 {
                continue;
            }
            let mime = match batch.column_by_name("mime") {
                Some(c) if c.as_any().is::<StringArray>() => {
                    c.as_any().downcast_ref::<StringArray>().unwrap().value(0).to_string()
                }
                Some(c) if c.as_any().is::<LargeStringArray>() => {
                    c.as_any().downcast_ref::<LargeStringArray>().unwrap().value(0).to_string()
                }
                _ => String::new(),
            };
            let col = batch
                .column_by_name("data")
                .ok_or_else(|| Error::Store("assets has no data column".to_string()))?;
            let bytes = if let Some(a) = col.as_any().downcast_ref::<BinaryArray>() {
                a.value(0).to_vec()
            } else if let Some(a) = col.as_any().downcast_ref::<LargeBinaryArray>() {
                a.value(0).to_vec()
            } else if let Some(a) = col.as_any().downcast_ref::<BinaryViewArray>() {
                a.value(0).to_vec()
            } else {
                return Err(Error::Store(format!("assets.data is {}, not bytes", col.data_type())));
            };
            return Ok(Some((mime, bytes)));
        }
        Ok(None)
    }

    // ---- jobs -------------------------------------------------------------------------------

    /// Every row of `jobs`, read as Arrow columns: the queue's own state at start.
    pub async fn all_jobs(&self) -> Result<Vec<JobRow>, Error> {
        let cols = ["id", "kind", "session", "fingerprint", "status", "detail", "started", "finished", "host", "pid", "token"];
        let mut out = Vec::new();
        self.scan("jobs", None, &cols, |b| {
            let s = |n| Strs::of(b, n);
            let (id, kind, session, fp, status, detail) =
                (s("id"), s("kind"), s("session"), s("fingerprint"), s("status"), s("detail"));
            let (started, finished, host, token) = (s("started"), s("finished"), s("host"), s("token"));
            let pid = Ints::of(b, "pid");
            for i in 0..b.num_rows() {
                out.push(JobRow {
                    id: id.get(i).to_string(),
                    kind: kind.get(i).to_string(),
                    session: session.get(i).to_string(),
                    fingerprint: fp.get(i).to_string(),
                    status: status.get(i).to_string(),
                    detail: detail.get(i).to_string(),
                    started: started.get(i).to_string(),
                    finished: finished.get(i).to_string(),
                    host: host.get(i).to_string(),
                    pid: pid.get(i),
                    token: token.get(i).to_string(),
                });
            }
        })
        .await?;
        Ok(out)
    }
}

/// Order two JSON cells the way a column sort should: numbers as numbers, everything else as text.
fn cmp_values(a: Option<&Value>, b: Option<&Value>) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (a, b) {
        (Some(Value::Number(x)), Some(Value::Number(y))) => x
            .as_f64()
            .unwrap_or(f64::NAN)
            .partial_cmp(&y.as_f64().unwrap_or(f64::NAN))
            .unwrap_or(Ordering::Equal),
        (Some(Value::String(x)), Some(Value::String(y))) => x.cmp(y),
        (Some(Value::Bool(x)), Some(Value::Bool(y))) => x.cmp(y),
        (None, None) => Ordering::Equal,
        (None, _) => Ordering::Less,
        (_, None) => Ordering::Greater,
        (x, y) => x.map(|v| v.to_string()).cmp(&y.map(|v| v.to_string())),
    }
}
