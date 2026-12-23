//! Conversation tree tracking: stores each `raw` row's fork fingerprint (`tree_fp`), looks up
//! conversations sharing a set of fingerprints, and backfills existing rows when upgrading a store.
//!
//! The fingerprint itself (what goes in, from which message it starts) is worked out by the service
//! (`service/src/intake.rs`, `tree_fps`); this crate only keeps it, finds it and adds the column. A row's
//! `tree_fp` is null where it was never worked out (a row written before the fill), `""` before the
//! conversation's first message of the person, and the running fingerprint from there on.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arrow_array::{Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};

use crate::reads::{Ints, Strs};
use crate::{sql_str, store_err, Error, Store};

/// The column on `raw` that holds each row's fork fingerprint.
pub const TREE_FP: &str = "tree_fp";

/// One `raw` row as the tree reads it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TreeRow {
    /// The conversation.
    pub session: String,
    /// The row's position.
    pub seq: i64,
    /// Its role: a bookkeeping line is `meta`.
    pub role: String,
    /// Its fork fingerprint; `None` where it was never worked out.
    pub tree_fp: Option<String>,
}

/// One `raw` row as the fill reads it: what the fingerprint is worked out from.
#[derive(Clone, Debug, Default)]
pub struct FillRow {
    pub id: String,
    pub session: String,
    pub seq: i64,
    pub role: String,
    pub kind: String,
    pub text: String,
}

/// The key the fill's values are kept under: a 64-bit hash of the row id (one process, one hasher), so 1.7
/// million rows cost a few tens of megabytes, not their ids' text.
pub fn id_key(id: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    id.hash(&mut h);
    h.finish()
}

/// 64 lowercase hex characters, as the service writes a fingerprint.
pub fn to_hex(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 15) as usize] as char);
    }
    s
}

fn fp_at(b: &RecordBatch, i: usize) -> Option<String> {
    let c = b.column_by_name(TREE_FP)?;
    if c.is_null(i) {
        return None;
    }
    Some(Strs::of(b, TREE_FP).get(i).to_string())
}

impl Store {
    /// Whether `raw` has the `tree_fp` fork-fingerprint column yet. Older stores lack it until the
    /// one-off backfill adds and populates it; until then, intake skips tree recording.
    pub async fn raw_has_tree_fp(&self) -> Result<bool, Error> {
        let tbl = self.open_read("raw").await?;
        let schema = tbl.schema().await.map_err(store_err)?;
        Ok(schema.field_with_name(TREE_FP).is_ok())
    }

    /// The fork fingerprint of one row of each of these conversations (the row before what a save writes), read
    /// in a few scans of 200 conversations each. A row that is not there is absent from the map; a row whose
    /// fingerprint was never worked out maps to `None`.
    pub async fn raw_tree_fp_at(&self, at: &[(String, i64)]) -> Result<HashMap<(String, i64), Option<String>>, Error> {
        let mut out = HashMap::new();
        for chunk in at.chunks(200) {
            let mut ors = Vec::with_capacity(chunk.len());
            for (s, seq) in chunk {
                ors.push(format!("(session = {} AND seq = {seq})", sql_str(s)?));
            }
            let filter = ors.join(" OR ");
            self.scan("raw", Some(&filter), &["session", "seq", TREE_FP], |b| {
                let (session, seq) = (Strs::of(b, "session"), Ints::of(b, "seq"));
                for i in 0..b.num_rows() {
                    out.insert((session.get(i).to_string(), seq.get(i)), fp_at(b, i));
                }
            })
            .await?;
        }
        Ok(out)
    }

    /// One conversation's rows as the tree reads them, in `seq` order: what a lookup that does not start at the
    /// conversation's first message (a branch growing at its branch point, a cut below it) reads its own
    /// fingerprints from.
    pub async fn raw_tree_rows(&self, session: &str) -> Result<Vec<TreeRow>, Error> {
        let filter = format!("session = {}", sql_str(session)?);
        let mut rows = Vec::new();
        self.scan("raw", Some(&filter), &["session", "seq", "role", TREE_FP], |b| {
            let (s, seq, role) = (Strs::of(b, "session"), Ints::of(b, "seq"), Strs::of(b, "role"));
            for i in 0..b.num_rows() {
                rows.push(TreeRow {
                    session: s.get(i).to_string(),
                    seq: seq.get(i),
                    role: role.get(i).to_string(),
                    tree_fp: fp_at(b, i),
                });
            }
        })
        .await?;
        rows.sort_by_key(|r| r.seq);
        Ok(rows)
    }

    /// The lookup: every row that is not a bookkeeping line and holds one of these fingerprints, optionally only
    /// in these conversations. Read through the column's index, 500 fingerprints at a time; no scan of the
    /// store. Pieces a cut kept aside hold no fingerprint, so they are never found.
    pub async fn raw_holding(&self, fps: &[String], within: Option<&[String]>) -> Result<Vec<TreeRow>, Error> {
        let mut out = Vec::new();
        if fps.is_empty() {
            return Ok(out);
        }
        let within = match within {
            Some(w) if w.is_empty() => return Ok(out),
            Some(w) => Some(w.iter().map(|s| sql_str(s)).collect::<Result<Vec<_>, _>>()?.join(", ")),
            None => None,
        };
        for chunk in fps.chunks(500) {
            let list = chunk.iter().map(|s| sql_str(s)).collect::<Result<Vec<_>, _>>()?.join(", ");
            let mut filter = format!("{TREE_FP} IN ({list}) AND role <> 'meta'");
            if let Some(w) = &within {
                filter.push_str(&format!(" AND session IN ({w})"));
            }
            self.scan("raw", Some(&filter), &["session", "seq", "role", TREE_FP], |b| {
                let (s, seq, role) = (Strs::of(b, "session"), Ints::of(b, "seq"), Strs::of(b, "role"));
                for i in 0..b.num_rows() {
                    out.push(TreeRow {
                        session: s.get(i).to_string(),
                        seq: seq.get(i),
                        role: role.get(i).to_string(),
                        tree_fp: fp_at(b, i),
                    });
                }
            })
            .await?;
        }
        Ok(out)
    }

    /// Every conversation `raw` holds, from one scan of its `session` column: the fill's list, so a
    /// conversation with no record is filled too.
    pub async fn raw_sessions(&self) -> Result<Vec<(String, usize)>, Error> {
        let mut n: HashMap<String, usize> = HashMap::new();
        self.scan("raw", None, &["session"], |b| {
            let s = Strs::of(b, "session");
            for i in 0..b.num_rows() {
                *n.entry(s.get(i).to_string()).or_insert(0) += 1;
            }
        })
        .await?;
        let mut out: Vec<(String, usize)> = n.into_iter().collect();
        out.sort();
        Ok(out)
    }

    /// The rows of these conversations the fingerprint is worked out from, in `(session, seq)` order.
    pub async fn raw_fill_rows(&self, sessions: &[String]) -> Result<Vec<FillRow>, Error> {
        let list = sessions.iter().map(|s| sql_str(s)).collect::<Result<Vec<_>, _>>()?.join(", ");
        let filter = format!("session IN ({list})");
        let mut rows = Vec::new();
        self.scan("raw", Some(&filter), &["id", "session", "seq", "role", "kind", "text"], |b| {
            let (id, s, seq) = (Strs::of(b, "id"), Strs::of(b, "session"), Ints::of(b, "seq"));
            let (role, kind, text) = (Strs::of(b, "role"), Strs::of(b, "kind"), Strs::of(b, "text"));
            for i in 0..b.num_rows() {
                rows.push(FillRow {
                    id: id.get(i).to_string(),
                    session: s.get(i).to_string(),
                    seq: seq.get(i),
                    role: role.get(i).to_string(),
                    kind: kind.get(i).to_string(),
                    text: text.get(i).to_string(),
                });
            }
        })
        .await?;
        rows.sort_by(|a, b| a.session.cmp(&b.session).then(a.seq.cmp(&b.seq)));
        Ok(rows)
    }

    /// The fill's one write: `raw` gains the `tree_fp` column with every row's value, looked up by its id's key
    /// ([`id_key`]): `Some(bytes)` is the fingerprint (written as 64 hex characters), `None` a row before the
    /// conversation's first message (written `""`); a row with no value (none of the fill's conversations) is null. The column is written beside
    /// the others, fragment by fragment; no row is rewritten. Refused when the column is already there. Returns
    /// the table's version after.
    pub async fn add_tree_fp_column(&self, values: HashMap<u64, Option<[u8; 32]>>) -> Result<u64, Error> {
        if self.raw_has_tree_fp().await? {
            return Err(Error::Store(format!("raw already has {TREE_FP}; the fill runs once")));
        }
        let tbl = self.open_write("raw").await?;
        let values = Arc::new(values);
        let out_schema = Arc::new(Schema::new(vec![Field::new(TREE_FP, DataType::Utf8, true)]));
        let schema = out_schema.clone();
        let mapper = move |b: &RecordBatch| -> lance::Result<RecordBatch> {
            let ids = Strs::of(b, "id");
            let col: StringArray = (0..b.num_rows())
                .map(|i| values.get(&id_key(ids.get(i))).map(|v| v.map(|h| to_hex(&h)).unwrap_or_default()))
                .collect();
            RecordBatch::try_new(schema.clone(), vec![Arc::new(col)]).map_err(|e| lance::Error::invalid_input(e.to_string()))
        };
        let udf = lance::dataset::BatchUDF { mapper: Box::new(mapper), output_schema: out_schema, result_checkpoint: None };
        tbl.add_columns()
            .transform(lancedb::table::NewColumnTransform::BatchUDF(udf))
            .read_columns(["id"])
            .execute()
            .await
            .map_err(|e| Error::Store(format!("raw: adding {TREE_FP}: {e}")))?;
        tbl.version().await.map_err(store_err)
    }

    /// The column's index (a B-tree), made once after the fill so the save's lookup reads the index and not the
    /// table; the storage worker keeps it covering new rows from then on. Left alone when it is there.
    pub async fn index_tree_fp(&self) -> Result<String, Error> {
        use lancedb::index::scalar::BTreeIndexBuilder;
        use lancedb::index::Index;
        let tbl = self.open_write("raw").await?;
        let have = tbl.list_indices().await.map_err(store_err)?;
        if have.iter().any(|ix| ix.columns == [TREE_FP.to_string()]) {
            return Ok(format!("raw.{TREE_FP} btree: already there"));
        }
        let t0 = std::time::Instant::now();
        tbl.create_index(&[TREE_FP], Index::BTree(BTreeIndexBuilder::default()))
            .execute()
            .await
            .map_err(|e| Error::Store(format!("index raw.{TREE_FP}: {e}")))?;
        Ok(format!(
            "raw.{TREE_FP} btree: created in {:.1} s (version {})",
            t0.elapsed().as_secs_f64(),
            tbl.version().await.map_err(store_err)?
        ))
    }
}
