//! Layer 1: cover arithmetic against `tests/reference/covers.json` and worked shape checks.
//! No store, no network, no environment.

use std::collections::BTreeMap;

use dofm::{beat_id, compose_cover, render, slots_for, tile_id, Block, Cover, Error, Mode};

/// The run the reference files were made from.
const N: usize = 1733;

fn reference_covers() -> BTreeMap<String, Vec<(usize, usize)>> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference/covers.json");
    let raw = std::fs::read_to_string(path).expect("tests/reference/covers.json is readable");
    serde_json::from_str(&raw).expect("tests/reference/covers.json parses")
}

/// The keys of `covers.json` as the Python writes them, `<budget>-<mode>-<start>-<end>`.
///
/// Both the crate's mode names (`recent`/`uniform`) and the reference generator's names
/// (`nonlinear`/`linear`) are accepted so the assertion checks the cover rather than the spelling.
fn lookup<'a>(
    covers: &'a BTreeMap<String, Vec<(usize, usize)>>,
    budget: usize,
    mode: Mode,
    start: usize,
    end: usize,
) -> (&'a Vec<(usize, usize)>, String) {
    let names = match mode {
        Mode::Recent => ["recent", "nonlinear"],
        Mode::Uniform => ["uniform", "linear"],
    };
    for name in names {
        let key = format!("{budget}-{name}-{start}-{end}");
        if let Some(v) = covers.get(&key) {
            return (v, key);
        }
    }
    panic!(
        "no key for {budget}/{mode:?}/[{start}, {end}) in covers.json; keys are {:?}",
        covers.keys().collect::<Vec<_>>()
    );
}

fn blocks(pairs: &[(usize, usize)]) -> Vec<Block> {
    pairs
        .iter()
        .map(|&(rank, index)| Block { rank, index })
        .collect()
}

#[test]
fn every_reference_cover_matches_exactly() {
    let covers = reference_covers();
    let cases = [
        (3000usize, Mode::Recent, 0usize, N),
        (8000, Mode::Recent, 0, N),
        (3000, Mode::Uniform, 0, N),
        (3000, Mode::Recent, 1600, 1728),
    ];
    let mut seen = 0;
    for (budget, mode, start, end) in cases {
        let (expect, key) = lookup(&covers, budget, mode, start, end);
        let window = if (start, end) == (0, N) {
            None
        } else {
            Some((start, end))
        };
        let got = compose_cover(N, budget, mode, window).expect("window is in range");
        assert_eq!(got.blocks, blocks(expect), "cover mismatch for {key}");
        assert_eq!(got.slots, slots_for(budget), "slots for {key}");
        assert_eq!(got.window, (start, end), "window for {key}");
        seen += 1;
    }
    assert_eq!(seen, covers.len(), "every key of covers.json is asserted");
}

#[test]
fn the_default_window_is_the_whole_run() {
    let a = compose_cover(N, 3000, Mode::Recent, None).unwrap();
    let b = compose_cover(N, 3000, Mode::Recent, Some((0, N))).unwrap();
    assert_eq!(a, b);
}

#[test]
fn the_eight_thousand_case_equals_the_three_thousand_case() {
    // Section 4.4: at 4 slots and at 10 slots the shape walk overflows and both fall to the budget
    // tiling, so the two covers — and so the two texts — are the same. The specification, not a bug.
    let a = compose_cover(N, 3000, Mode::Recent, None).unwrap();
    let b = compose_cover(N, 8000, Mode::Recent, None).unwrap();
    assert_eq!(a.blocks, b.blocks);
    assert_ne!(a.slots, b.slots);
}

#[test]
fn slots_and_budget() {
    assert_eq!(slots_for(3000), 4);
    assert_eq!(slots_for(100), 1);
    assert_eq!(slots_for(8000), 10);
}

#[test]
fn the_window_guard() {
    for (start, end) in [(0usize, 0usize), (5, 5), (0, N + 1)] {
        match compose_cover(N, 3000, Mode::Recent, Some((start, end))) {
            Err(Error::BadWindow { start: s, end: e, n }) => assert_eq!((s, e, n), (start, end, N)),
            other => panic!("expected BadWindow for [{start}, {end}), got {other:?}"),
        }
    }
}

#[test]
fn the_ids_of_the_reference_run() {
    assert_eq!(
        tile_id("run_deefcee4b526", 16, 0),
        "tile:0d9b693519d80340ed013d68"
    );
    assert_eq!(
        tile_id("run_deefcee4b526", 1024, 0),
        "tile:77dd825d796ae4a9abfc1bf6"
    );
    assert_eq!(
        tile_id("run_deefcee4b526", 4, 432),
        "tile:a51ec927e394f53bb9730a7c"
    );
    let session = "-home-user-project__88c20d20-2425-44b1-9106-3e53d45bc804";
    assert_eq!(
        beat_id(session, "eaec5623e8c89337", 1732),
        format!("narr:{session}/eaec5623e8c89337/001732")
    );
}

#[test]
fn block_lo_and_hi_of_the_reference_cover() {
    // Section 4.3's provenance table for the 3000-recent cover of the 1733-beat run.
    let expect = [
        ((1024usize, 0usize), (0usize, 1023usize)),
        ((256, 4), (1024, 1279)),
        ((256, 5), (1280, 1535)),
        ((64, 24), (1536, 1599)),
        ((64, 25), (1600, 1663)),
        ((64, 26), (1664, 1727)),
        ((4, 432), (1728, 1731)),
        ((0, 1732), (1732, 1732)),
    ];
    let cover = compose_cover(N, 3000, Mode::Recent, None).unwrap();
    assert_eq!(cover.blocks.len(), expect.len());
    for (b, ((rank, index), (lo, hi))) in cover.blocks.iter().zip(expect) {
        assert_eq!((b.rank, b.index), (rank, index));
        assert_eq!(b.lo(), lo, "lo of R{rank}#{index}");
        assert_eq!(b.hi(N), hi, "hi of R{rank}#{index}");
    }
}

#[test]
fn render_joins_with_one_blank_line() {
    let cover = Cover {
        blocks: blocks(&[(4, 0), (0, 4)]),
        slots: 2,
        window: (0, 5),
    };
    let texts = vec!["older".to_string(), "newest".to_string()];
    assert_eq!(render(&cover, &texts), "older\n\nnewest");
}

/// The seam of §6, asserted at compile time: the service holds a `Store` in its shared state and
/// serves an `Expressed` as JSON, so every type must be `Send + Sync` and `Store` must be `Clone`.
#[test]
fn the_seam_is_send_and_sync_and_the_store_clones() {
    fn send_sync<T: Send + Sync>() {}
    fn cloneable<T: Clone>() {}

    send_sync::<dofm::Block>();
    send_sync::<dofm::Cover>();
    send_sync::<dofm::Mode>();
    send_sync::<dofm::Run>();
    send_sync::<dofm::Reader>();
    send_sync::<dofm::Store>();
    send_sync::<dofm::StoreConfig>();
    send_sync::<dofm::Expressed>();
    send_sync::<dofm::ExpressedBlock>();
    send_sync::<dofm::Missing>();
    send_sync::<dofm::Error>();

    cloneable::<dofm::Store>();
    cloneable::<dofm::StoreConfig>();
    cloneable::<dofm::Cover>();
    cloneable::<dofm::Expressed>();
}

/// The cover types round-trip through JSON, which is how the service will serve them.
#[test]
fn the_cover_types_round_trip_through_json() {
    let cover = compose_cover(N, 3000, Mode::Recent, None).unwrap();
    let json = serde_json::to_string(&cover).unwrap();
    assert_eq!(cover, serde_json::from_str::<Cover>(&json).unwrap());
    // The shapes the service's JSON will show.
    assert!(json.contains(r#""slots":4"#), "{json}");
    assert!(json.contains(r#""window":[0,1733]"#), "{json}");
    assert!(json.contains(r#""rank":1024"#), "{json}");

    let expressed = dofm::Expressed {
        text: "a\n\nb".into(),
        cover: cover.clone(),
        blocks: vec![dofm::ExpressedBlock {
            block: cover.blocks[0],
            id: "tile:77dd825d796ae4a9abfc1bf6".into(),
            lo: 0,
            hi: 1023,
            text: "a".into(),
        }],
    };
    let json = serde_json::to_string(&expressed).unwrap();
    assert_eq!(
        expressed,
        serde_json::from_str::<dofm::Expressed>(&json).unwrap()
    );

    let missing = dofm::Missing {
        block: dofm::Block {
            rank: 64,
            index: 25,
        },
        id: "tile:deadbeef".into(),
    };
    let json = serde_json::to_string(&missing).unwrap();
    assert_eq!(missing, serde_json::from_str::<dofm::Missing>(&json).unwrap());

    // Mode serialises as its Rust name, which the service maps to its own wire words.
    assert_eq!(serde_json::to_string(&Mode::Recent).unwrap(), r#""Recent""#);
    assert_eq!(
        serde_json::to_string(&Mode::Uniform).unwrap(),
        r#""Uniform""#
    );
}

/// Every error variant says what §6 says it says.
#[test]
fn the_errors_display_as_section_6_writes_them() {
    assert_eq!(
        Error::NoRun("run_x".into()).to_string(),
        r#"no run "run_x" in digest_run"#
    );
    assert_eq!(
        Error::BadWindow {
            start: 0,
            end: 1734,
            n: 1733
        }
        .to_string(),
        "window [0, 1734) out of range for 1733 beats"
    );
    assert_eq!(
        Error::NotBuilt(vec![dofm::Missing {
            block: Block {
                rank: 4,
                index: 432
            },
            id: "tile:a51ec927e394f53bb9730a7c".into(),
        }])
        .to_string(),
        "1 block(s) not built; the block stack can't serve this resolution yet"
    );
    assert_eq!(
        Error::Store("table gone".into()).to_string(),
        "store: table gone"
    );
    assert_eq!(
        Error::Config("S3_BUCKET is not set".into()).to_string(),
        "config: S3_BUCKET is not set"
    );
}
