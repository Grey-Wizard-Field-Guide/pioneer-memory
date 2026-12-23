//! Completeness rule ("a tile is built only when it is complete"): the read half.
//!
//! The distiller writes a tile only where every child of its span exists, so the tiles that exist
//! in a run of `n` beats are exactly the aligned positions with `(index + 1)·rank <= n`. These
//! tests hold the cover builder to the same set: over a sweep of beat counts, windows, budgets and
//! modes, no cover ever names a tile whose span is not full, and the window is still tiled exactly
//! — the shortfall is taken by finer tiles and, at the floor, by the beats themselves.
//!
//! No store, no network, no model: pure arithmetic, so these run under `cargo test --offline` with
//! no environment at all.

use dofm::{compose_cover, Block, Cover, Mode};

const BEAT_COUNTS: [usize; 10] = [1, 3, 9, 17, 63, 128, 500, 1039, 1733, 5000];
const BUDGETS: [usize; 5] = [750, 3000, 8000, 32000, 64000];
const MODES: [Mode; 2] = [Mode::Recent, Mode::Uniform];

/// The test's own copy of the completeness rule, so the assertion is not the code agreeing with
/// itself: a beat is always there; a tile is there when its last beat is.
fn span_is_full(b: &Block, n: usize) -> bool {
    b.rank == 0 || (b.index + 1) * b.rank <= n
}

/// The blocks run end to end from `a` to `b`, in order, with no gap and no overlap.
fn tiles_the_window_exactly(cover: &Cover, a: usize, b: usize) -> bool {
    let mut blocks = cover.blocks.clone();
    blocks.sort_by_key(|blk| blk.start());
    let mut pos = a;
    for blk in &blocks {
        if blk.start() != pos {
            return false;
        }
        pos += if blk.rank == 0 { 1 } else { blk.rank };
    }
    pos == b
}

fn windows(n: usize) -> Vec<(usize, usize)> {
    let mut out = vec![(0, n)];
    for (a, b) in [
        (0, 1),
        (0, n - n % 4),
        (n - 1, n),
        (1, n),
        (3, n),
        (0, n / 2 + 1),
        (n / 2, n),
        (n / 4 + 1, n - 1),
    ] {
        if a < b && b <= n {
            out.push((a, b));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

#[test]
fn no_cover_ever_names_a_tile_whose_span_is_not_full() {
    let mut checked = 0usize;
    for n in BEAT_COUNTS {
        for (a, b) in windows(n) {
            for budget in BUDGETS {
                for mode in MODES {
                    let cover = compose_cover(n, budget, mode, Some((a, b)))
                        .unwrap_or_else(|e| panic!("n {n}, [{a}, {b}), {budget}, {mode:?}: {e}"));
                    for blk in &cover.blocks {
                        assert!(
                            span_is_full(blk, n),
                            "n {n}, window [{a}, {b}), budget {budget}, {mode:?}: the cover names \
                             R{}#{}, which covers beats {}..{}",
                            blk.rank,
                            blk.index,
                            blk.start(),
                            (blk.index + 1) * blk.rank - 1
                        );
                        assert_eq!(
                            blk.is_complete(n),
                            span_is_full(blk, n),
                            "is_complete disagrees with the rule for R{}#{} at n {n}",
                            blk.rank,
                            blk.index
                        );
                    }
                    // The point of the rule: leaving the half-full span unbuilt costs no coverage.
                    assert!(
                        tiles_the_window_exactly(&cover, a, b),
                        "n {n}, window [{a}, {b}), budget {budget}, {mode:?}: {:?} does not tile \
                         the window exactly",
                        cover.blocks
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 300, "the sweep checked only {checked} covers");
    println!("checked {checked} covers; none named a tile whose span is not full");
}

#[test]
fn a_half_full_last_span_has_no_tile_and_the_beats_carry_the_tail() {
    // 1733 beats, the reference run: rank 4 fills 433 times (beats 0..1731) and the last span,
    // 1732..1735, holds one beat. There is no tile at (4, 433); beat 1732 is the tail.
    let n = 1733;
    assert!(!Block { rank: 4, index: 433 }.is_complete(n));
    assert!(Block { rank: 4, index: 432 }.is_complete(n));
    let cover = compose_cover(n, 3000, Mode::Recent, None).unwrap();
    assert!(
        !cover.blocks.contains(&Block { rank: 4, index: 433 }),
        "the cover named the half-full span: {:?}",
        cover.blocks
    );
    assert_eq!(
        cover.blocks.last(),
        Some(&Block { rank: 0, index: 1732 }),
        "the tail of the cover is the beat itself"
    );
    assert!(tiles_the_window_exactly(&cover, 0, n));

    // 1039 beats, this conversation's run: every rank's last span is short, and none is named.
    let n = 1039;
    for (rank, index) in [(4usize, 259usize), (16, 64), (64, 16), (256, 4), (1024, 1)] {
        assert!(!Block { rank, index }.is_complete(n), "R{rank}#{index} is not full at {n}");
        for budget in BUDGETS {
            for mode in MODES {
                let cover = compose_cover(n, budget, mode, None).unwrap();
                assert!(
                    !cover.blocks.contains(&Block { rank, index }),
                    "budget {budget} {mode:?} named R{rank}#{index}"
                );
            }
        }
    }
}

#[test]
fn a_run_that_grew_by_one_beat_keeps_every_block_the_old_cover_named() {
    // Nothing a cover named at n is invalidated at n + 1: a complete span stays complete and its
    // lo and hi do not move. This is the read-side half of "no tile delete and no rebuild".
    for n in BEAT_COUNTS {
        for budget in BUDGETS {
            let before = compose_cover(n, budget, Mode::Recent, None).unwrap();
            for blk in &before.blocks {
                if blk.rank > 0 {
                    assert!(blk.is_complete(n + 1), "R{}#{} lapsed at n + 1", blk.rank, blk.index);
                    assert_eq!(blk.hi(n), blk.hi(n + 1), "R{}#{} moved its hi", blk.rank, blk.index);
                }
            }
        }
    }
}
