// =====================================================================================================
// STANDING PROCEDURE — the Hot Buffer, the flush and data handling: raise any inconsistency or block
// explicitly, with evidence; investigate read-only; make no change to them without discussion and approval
// first. Missing data is not necessarily broken: find why before filling it. Judge by the state of the data,
// not by error types.
// =====================================================================================================

//! The rules the writes hold, with no store in sight: what a write refuses, what makes an instance
//! complete, which tiles a block signals, and the next instance id.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use crate::{Error, ObjectKind, Status};

use super::{AncestorSignal, Block, Instance, InstanceId};

/// The ranks a tile is built at, lowest first.
pub(crate) const RANKS: [i64; 5] = [4, 16, 64, 256, 1024];

/// The part a complete instance lacks, or `None` when it is complete: a passing one needs a vector in
/// its node's `default_embedding` column; a beat or tile node, its block; a missed one, its reason.
pub(crate) fn missing_part(i: &Instance) -> Option<String> {
    match i.status {
        Status::Passing => {
            let label = &i.node.default_embedding;
            if !i.vectors.contains_key(label) {
                return Some(format!("no vector in {label}"));
            }
        }
        Status::Missed => {
            if i.reason.as_deref().map(str::trim).unwrap_or("").is_empty() {
                return Some("no reason for the missed block".into());
            }
        }
    }
    match i.object_kind {
        Some(ObjectKind::Beat) if !matches!(i.block, Some(Block::Beat(_))) => Some("no block: its beat".into()),
        Some(ObjectKind::Tile) if !matches!(i.block, Some(Block::Tile(_))) => Some("no block: its tile".into()),
        _ => None,
    }
}

/// Whether a placed `ready == false` instance is structurally complete apart from its primary vector:
/// passing, non-empty node id/category/text, valid matching block for beat/tile nodes, no missed reason,
/// and every edge touching the node. Shared by `Visibility::IncludePlaced` and Stage 2 Vector Sweeper so
/// malformed rows are never promoted or exposed as placed content.
pub fn is_placed_complete(i: &Instance) -> bool {
    if i.status != Status::Passing || i.reason.is_some() {
        return false;
    }
    let node = &i.node;
    if node.id.trim().is_empty() || node.category.trim().is_empty() || node.text.trim().is_empty() {
        return false;
    }
    if i.object_kind.is_some() && node.category != "object" {
        return false;
    }
    match (&i.object_kind, &i.block) {
        (Some(ObjectKind::Beat), Some(Block::Beat(b))) => {
            if node.block_id.as_deref() != Some(b.id.as_str()) {
                return false;
            }
        }
        (Some(ObjectKind::Tile), Some(Block::Tile(t))) => {
            if node.block_id.as_deref() != Some(t.id.as_str()) {
                return false;
            }
        }
        (Some(ObjectKind::Beat), _) | (Some(ObjectKind::Tile), _) => return false,
        (_, Some(Block::Beat(_))) | (_, Some(Block::Tile(_))) => return false,
        _ => {}
    }
    for e in &i.edges {
        if e.src != node.id && e.dst != node.id {
            return false;
        }
    }
    true
}

/// Every refusal `write_instances` makes, before anything is written. `columns` is the buffer's vector
/// columns, label -> width. The first instance that breaks a rule is named, by its place in the call
/// and its node id, with the rule.
pub(crate) fn check_instances(instances: &[Instance], columns: &BTreeMap<String, i32>) -> Result<(), Error> {
    for (n, i) in instances.iter().enumerate() {
        check_one(i, columns).map_err(|rule| {
            Error::Store(format!("write_instances: instance {n} (node {:?}): {rule}", i.node.id))
        })?;
    }
    Ok(())
}

fn check_one(i: &Instance, columns: &BTreeMap<String, i32>) -> Result<(), String> {
    let node = &i.node;
    if node.id.trim().is_empty() {
        return Err("the node id is empty".into());
    }
    if node.category.trim().is_empty() {
        return Err("the node's category is empty".into());
    }
    if let Some(k) = i.object_kind {
        if node.category != "object" {
            return Err(format!(
                "object_kind {} on a node of category {:?}; only an `object` has a kind",
                k.as_str(),
                node.category
            ));
        }
    }
    match &i.block {
        Some(Block::Beat(b)) => {
            if i.object_kind != Some(ObjectKind::Beat) {
                return Err(format!("a beat block on a node whose object_kind is {}, not beat", kind_name(i.object_kind)));
            }
            if node.block_id.as_deref() != Some(b.id.as_str()) {
                return Err(format!("the beat's id {:?} is not the node's block_id {:?}", b.id, node.block_id));
            }
        }
        Some(Block::Tile(t)) => {
            if i.object_kind != Some(ObjectKind::Tile) {
                return Err(format!("a tile block on a node whose object_kind is {}, not tile", kind_name(i.object_kind)));
            }
            if node.block_id.as_deref() != Some(t.id.as_str()) {
                return Err(format!("the tile's id {:?} is not the node's block_id {:?}", t.id, node.block_id));
            }
        }
        None => {}
    }
    for (label, e) in &i.vectors {
        let Some(width) = columns.get(label) else {
            let has = columns.iter().map(|(l, w)| format!("{l} ({w} wide)")).collect::<Vec<_>>().join(", ");
            return Err(format!("the buffer has no vector column {label:?}; its vector columns are: {has}"));
        };
        if e.vector.len() != *width as usize {
            return Err(format!("a vector of {} values for {label}; the column is {width} wide", e.vector.len()));
        }
    }
    match i.status {
        Status::Missed => {
            if !i.vectors.is_empty() {
                return Err(format!(
                    "a missed instance carries a vector ({}); a missed block has none",
                    i.vectors.keys().cloned().collect::<Vec<_>>().join(", ")
                ));
            }
            if i.reason.as_deref().map(str::trim).unwrap_or("").is_empty() {
                return Err("a missed instance without a reason".into());
            }
        }
        Status::Passing => {
            if i.reason.is_some() {
                return Err("a reason on a passing instance; only a missed one has a reason".into());
            }
        }
    }
    for e in &i.edges {
        if e.src != node.id && e.dst != node.id {
            return Err(format!("the edge {:?} has neither end at the node ({} -> {})", e.id, e.src, e.dst));
        }
    }
    if i.ready {
        if let Some(part) = missing_part(i) {
            return Err(format!("written ready but not complete: {part}"));
        }
    }
    Ok(())
}

fn kind_name(k: Option<ObjectKind>) -> &'static str {
    k.map(ObjectKind::as_str).unwrap_or("none")
}

/// The tiles above a beat at `seq`: for each rank r, the tile at index `seq div r` of its session.
pub(crate) fn beat_signals(session: &str, seq: i64) -> Vec<AncestorSignal> {
    RANKS.iter().map(|r| AncestorSignal { session: session.to_string(), rank: *r, index: seq.div_euclid(*r) }).collect()
}

/// The tiles above a tile at `rank` and `index`: for each rank r above it, index `(index × rank) div r`.
pub(crate) fn tile_signals(session: &str, rank: i64, index: i64) -> Vec<AncestorSignal> {
    RANKS
        .iter()
        .filter(|r| **r > rank)
        .map(|r| AncestorSignal { session: session.to_string(), rank: *r, index: (index * rank).div_euclid(*r) })
        .collect()
}

/// The signals of a block.
pub(crate) fn block_signals(b: &Block) -> Vec<AncestorSignal> {
    match b {
        Block::Beat(b) => beat_signals(&b.session, b.seq),
        Block::Tile(t) => tile_signals(&t.session, t.rank, t.seq),
    }
}

/// Signals made one each and ordered.
pub(crate) fn ordered(signals: impl IntoIterator<Item = AncestorSignal>) -> Vec<AncestorSignal> {
    signals.into_iter().collect::<BTreeSet<_>>().into_iter().collect()
}

/// The last id this process gave, so the next is always greater.
static LAST: Mutex<u128> = Mutex::new(0);

/// A new instance id: a UUIDv7, greater than every id this process gave before.
pub(crate) fn next_id() -> InstanceId {
    let mut last = LAST.lock().unwrap();
    let mut id = uuid::Uuid::now_v7().as_u128();
    if id <= *last {
        // same millisecond and a smaller random tail, or a clock step back: one past the last
        id = *last + 1;
    }
    *last = id;
    InstanceId(uuid::Uuid::from_u128(id).hyphenated().to_string())
}

/// Now, in UTC, as `2026-09-28T12:34:56.789012+00:00`: the shape the tools write.
pub(crate) fn now_iso() -> String {
    let d = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs() as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // the civil date of a day count (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:06}+00:00",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60,
        d.subsec_micros()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hot_buffer::{BeatRecord, EdgeRecord, Provenance, TileRecord};
    use crate::{Embedding, Modality, NodeRecord, VectorStatus};

    fn cols() -> BTreeMap<String, i32> {
        BTreeMap::from([("embedder".to_string(), 3)])
    }

    fn node(id: &str, category: &str, block_id: Option<&str>) -> NodeRecord {
        NodeRecord {
            id: id.into(),
            category: category.into(),
            modality: Modality::Text,
            text: "t".into(),
            title: "t".into(),
            asset_ref: String::new(),
            project: String::new(),
            ts_first: String::new(),
            ts_last: String::new(),
            meta: "{}".into(),
            run_id: None,
            read_by: None,
            block_id: block_id.map(Into::into),
            default_embedding: "embedder".into(),
            x: 0.0,
            y: 0.0,
            x3: 0.0,
            y3: 0.0,
            z3: 0.0,
        }
    }

    fn vec3() -> BTreeMap<String, Embedding> {
        BTreeMap::from([(
            "embedder".to_string(),
            Embedding { vector: vec![1.0, 0.0, 0.0], setup: None, status: VectorStatus::Current },
        )])
    }

    fn beat(seq: i64) -> BeatRecord {
        BeatRecord {
            id: format!("narration:s1/{seq:06}"),
            session: "s1".into(),
            fingerprint: "f".into(),
            seq,
            text: "b".into(),
            ts: String::new(),
            first_seq: seq,
            last_seq: seq,
            run_id: None,
        }
    }

    fn prov() -> Provenance {
        Provenance { task_type: "narrator".into(), setup: None, writer: "test".into() }
    }

    fn a_beat(seq: i64) -> Instance {
        let b = beat(seq);
        Instance {
            node: node(&format!("object:{}", b.id), "object", Some(&b.id)),
            object_kind: Some(ObjectKind::Beat),
            vectors: vec3(),
            block: Some(Block::Beat(b)),
            edges: vec![],
            status: Status::Passing,
            reason: None,
            ready: true,
            provenance: prov(),
        }
    }

    fn a_tile(rank: i64, seq: i64) -> TileRecord {
        TileRecord {
            id: "tile:abc".into(),
            session: "s1".into(),
            narration_fp: String::new(),
            rollup_fp: "r".into(),
            rank,
            seq,
            lo: seq * rank,
            hi: seq * rank + rank - 1,
            text: "t".into(),
            children: vec![],
            ts: String::new(),
            run_id: "run".into(),
        }
    }

    fn refused(i: Instance) -> String {
        check_instances(&[a_beat(0), i], &cols()).unwrap_err().to_string()
    }

    #[test]
    fn a_complete_beat_passes_every_rule() {
        check_instances(&[a_beat(0), a_beat(1)], &cols()).unwrap();
        assert_eq!(missing_part(&a_beat(0)), None);
    }

    #[test]
    fn every_refusal_of_write_instances_names_the_instance_and_the_rule() {
        let mut i = a_beat(2);
        i.node.id = " ".into();
        let e = refused(i);
        assert!(e.contains("instance 1") && e.contains("node id is empty"), "{e}");

        let mut i = a_beat(2);
        i.node.category = String::new();
        assert!(refused(i).contains("category is empty"));

        let mut i = a_beat(2);
        i.node.category = "concept".into();
        let e = refused(i);
        assert!(e.contains("object_kind beat on a node of category \"concept\""), "{e}");

        let mut i = a_beat(2);
        i.object_kind = Some(ObjectKind::Document);
        let e = refused(i);
        assert!(e.contains("a beat block on a node whose object_kind is document"), "{e}");

        let mut i = a_beat(2);
        i.node.block_id = Some("narration:s1/000099".into());
        let e = refused(i);
        assert!(e.contains("is not the node's block_id"), "{e}");

        let mut i = a_beat(2);
        i.block = Some(Block::Tile(a_tile(4, 0)));
        let e = refused(i);
        assert!(e.contains("a tile block on a node whose object_kind is beat"), "{e}");

        let mut i = a_beat(2);
        i.object_kind = Some(ObjectKind::Tile);
        i.block = Some(Block::Tile(a_tile(4, 0)));
        let e = refused(i);
        assert!(e.contains("the tile's id \"tile:abc\" is not the node's block_id"), "{e}");

        let mut i = a_beat(2);
        i.vectors.insert("image_embedder".into(), Embedding { vector: vec![0.0; 3], setup: None, status: VectorStatus::Current });
        let e = refused(i);
        assert!(e.contains("no vector column \"image_embedder\"") && e.contains("embedder (3 wide)"), "{e}");

        let mut i = a_beat(2);
        i.vectors.get_mut("embedder").unwrap().vector = vec![0.0; 5];
        let e = refused(i);
        assert!(e.contains("a vector of 5 values for embedder; the column is 3 wide"), "{e}");

        let mut i = a_beat(2);
        i.status = Status::Missed;
        i.reason = Some("empty model answer".into());
        let e = refused(i);
        assert!(e.contains("a missed instance carries a vector"), "{e}");

        let mut i = a_beat(2);
        i.status = Status::Missed;
        i.vectors.clear();
        i.ready = false;
        let e = refused(i);
        assert!(e.contains("a missed instance without a reason"), "{e}");

        let mut i = a_beat(2);
        i.reason = Some("why".into());
        let e = refused(i);
        assert!(e.contains("a reason on a passing instance"), "{e}");

        let mut i = a_beat(2);
        i.edges.push(EdgeRecord {
            id: "a|next|b".into(),
            src: "a".into(),
            dst: "b".into(),
            relation: "next".into(),
            valence: 0.0,
            hot: 0.0,
            central: 0.0,
            ts: String::new(),
            source_session: "s1".into(),
            meta: None,
        });
        let e = refused(i);
        assert!(e.contains("the edge \"a|next|b\" has neither end at the node"), "{e}");

        let mut i = a_beat(2);
        i.vectors.clear();
        let e = refused(i);
        assert!(e.contains("written ready but not complete: no vector in embedder"), "{e}");

        let mut i = a_beat(2);
        i.block = None;
        let e = refused(i);
        assert!(e.contains("written ready but not complete: no block: its beat"), "{e}");
    }

    #[test]
    fn a_building_instance_may_lack_its_parts() {
        let mut i = a_beat(2);
        i.ready = false;
        i.vectors.clear();
        i.block = None;
        check_instances(&[i.clone()], &cols()).unwrap();
        assert_eq!(missing_part(&i).as_deref(), Some("no vector in embedder"));
        i.vectors = vec3();
        assert_eq!(missing_part(&i).as_deref(), Some("no block: its beat"));
    }

    #[test]
    fn a_missed_block_is_complete_with_its_block_and_reason_and_no_vector() {
        let mut i = a_beat(2);
        i.status = Status::Missed;
        i.vectors.clear();
        i.reason = Some("interrupted".into());
        assert_eq!(missing_part(&i), None);
        check_instances(&[i], &cols()).unwrap();
    }

    #[test]
    fn a_beat_signals_one_tile_per_rank() {
        let s = beat_signals("s1", 16);
        let got: Vec<(i64, i64)> = s.iter().map(|a| (a.rank, a.index)).collect();
        assert_eq!(got, vec![(4, 4), (16, 1), (64, 0), (256, 0), (1024, 0)]);
        let s = beat_signals("s1", 154);
        let got: Vec<(i64, i64)> = s.iter().map(|a| (a.rank, a.index)).collect();
        assert_eq!(got, vec![(4, 38), (16, 9), (64, 2), (256, 0), (1024, 0)]);
    }

    #[test]
    fn a_tile_signals_every_rank_above_it() {
        let got: Vec<(i64, i64)> = tile_signals("s1", 4, 4).iter().map(|a| (a.rank, a.index)).collect();
        assert_eq!(got, vec![(16, 1), (64, 0), (256, 0), (1024, 0)]);
        let got: Vec<(i64, i64)> = tile_signals("s1", 16, 9).iter().map(|a| (a.rank, a.index)).collect();
        assert_eq!(got, vec![(64, 2), (256, 0), (1024, 0)]);
        assert!(tile_signals("s1", 1024, 0).is_empty());
    }

    #[test]
    fn signals_come_once_each_in_order() {
        let mut all = beat_signals("s1", 0);
        all.extend(beat_signals("s1", 1));
        all.extend(tile_signals("s1", 4, 0));
        let o = ordered(all);
        assert_eq!(o.len(), 5);
        assert!(o.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn ids_are_uuid_v7_and_always_grow() {
        let ids: Vec<InstanceId> = (0..2000).map(|_| next_id()).collect();
        assert!(ids.windows(2).all(|w| w[0] < w[1]));
        let u = uuid::Uuid::parse_str(&ids[0].0).unwrap();
        assert_eq!(u.get_version_num(), 7);
        assert_eq!(ids[0].0, ids[0].0.to_lowercase());
    }
}
