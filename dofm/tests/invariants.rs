//! Layer 3: the four invariants of §7, over a sweep of beat counts, budgets, modes and windows.
//!
//! No store, no network, no model. These are the invariants the Python verifies for itself in its
//! own cover check and its two sweeps, restated so they can be asserted on every cover this crate
//! composes:
//!
//! 1. **Exact tiling of the window** — sorted by start, the blocks run contiguously from `start` to
//!    `end`: no gap, no overlap.
//! 2. **No overhang on either side** — every block sits fully inside `[start, end)`.
//! 3. **Aligned to its rank** — a rank-R tile starts at a multiple of R on the absolute beat grid.
//! 4. **Slots not exceeded** — the block count never exceeds `max(slots, the minimal leak-free
//!    tiling of the window)`.

use dofm::{compose_cover, slots_for, Block, Cover, Mode};

const BEAT_COUNTS: [usize; 6] = [50, 128, 500, 1554, 1733, 5000];
const BUDGETS: [usize; 6] = [2000, 4000, 8000, 16000, 32000, 64000];
const MODES: [Mode; 2] = [Mode::Recent, Mode::Uniform];

/// `[0, 4, 16, 64, …]` up to the coarsest rank strictly less than `n` — the test's own copy, so the
/// bound in invariant 4 is not computed by the code under test.
fn ranks_for(n: usize) -> Vec<usize> {
    let mut out = vec![0usize];
    let mut r = 4usize;
    while r < n {
        out.push(r);
        r *= 4;
    }
    out
}

/// The minimal leak-free tiling of `[start, end)`: the coarsest aligned block that fits at each
/// step, raw as the floor. The test's own copy of the Python's `_fill_maximal`.
fn minimal_tiling(start: usize, end: usize) -> usize {
    let mut ranks_desc: Vec<usize> = ranks_for(end).into_iter().filter(|&r| r > 0).collect();
    ranks_desc.sort_unstable_by(|a, b| b.cmp(a));
    let mut pos = start;
    let mut count = 0;
    while pos < end {
        let step = ranks_desc
            .iter()
            .copied()
            .find(|&r| pos % r == 0 && pos + r <= end)
            .unwrap_or(1);
        pos += step;
        count += 1;
    }
    count
}

/// The case, printed on any failure.
fn case(n: usize, a: usize, b: usize, budget: usize, mode: Mode) -> String {
    format!("(n = {n}, window = [{a}, {b}), budget = {budget}, mode = {mode:?})")
}

fn check(cover: &Cover, n: usize, a: usize, b: usize, budget: usize, mode: Mode) {
    let case = case(n, a, b, budget, mode);
    let slots = slots_for(budget);
    assert_eq!(cover.window, (a, b), "{case}: window");
    assert_eq!(cover.slots, slots, "{case}: slots");
    assert!(!cover.blocks.is_empty(), "{case}: empty cover");

    let width = |blk: &Block| if blk.rank == 0 { 1 } else { blk.rank };

    // 2, no overhang, and 3, aligned to rank. Both per block.
    for blk in &cover.blocks {
        if blk.rank == 0 {
            assert!(
                blk.index >= a && blk.index < b,
                "{case}: beat #{} is outside the window",
                blk.index
            );
        } else {
            let lo = blk.index * blk.rank;
            let hi = (blk.index + 1) * blk.rank;
            assert!(
                lo >= a,
                "{case}: R{}#{} starts at {lo}, before the window",
                blk.rank,
                blk.index
            );
            assert!(
                hi <= b,
                "{case}: R{}#{} ends at {hi}, past the window",
                blk.rank,
                blk.index
            );
            assert_eq!(
                lo % blk.rank,
                0,
                "{case}: R{}#{} is not aligned to its rank",
                blk.rank,
                blk.index
            );
            assert_eq!(
                blk.start(),
                lo,
                "{case}: R{}#{} start() disagrees with index·rank",
                blk.rank,
                blk.index
            );
            // A rank is a power of four, and never coarser than the whole run's grid.
            assert!(
                blk.rank.is_power_of_two() && blk.rank.trailing_zeros() % 2 == 0,
                "{case}: R{} is not a power of four",
                blk.rank
            );
        }
        // lo/hi agree with §4.3 for every block in the sweep, not just the reference cases.
        assert_eq!(blk.lo(), blk.start(), "{case}: lo is start");
        let expect_hi = if blk.rank == 0 {
            blk.index
        } else {
            ((blk.index + 1) * blk.rank).min(n) - 1
        };
        assert_eq!(blk.hi(n), expect_hi, "{case}: hi");
    }

    // 1, exact tiling: sorted by start, contiguous from a to b.
    let mut sorted: Vec<&Block> = cover.blocks.iter().collect();
    sorted.sort_by_key(|blk| blk.start());
    let mut pos = a;
    for blk in &sorted {
        assert_eq!(
            blk.start(),
            pos,
            "{case}: R{}#{} starts at {} but the tiling reached {pos} — a {} of {} beats",
            blk.rank,
            blk.index,
            blk.start(),
            if blk.start() > pos { "gap" } else { "overlap" },
            blk.start().abs_diff(pos)
        );
        pos += width(blk);
    }
    assert_eq!(pos, b, "{case}: the tiling ends at {pos}, not at {b}");

    // The cover is in text order, coarse-old to fine-recent: the Python sorts the fallback by start
    // and walks the shape from `start`, so cover order is start order in both paths.
    assert_eq!(
        cover.blocks,
        sorted.into_iter().copied().collect::<Vec<_>>(),
        "{case}: cover order is not text order"
    );

    // 4, slots not exceeded.
    let floor = minimal_tiling(a, b);
    let bound = slots.max(floor);
    assert!(
        cover.blocks.len() <= bound,
        "{case}: {} blocks, over the bound max(slots {slots}, minimal tiling {floor}) = {bound}",
        cover.blocks.len()
    );
}

/// A fixed-seed pseudo-random generator, so the sweep is the same on every run and a failure can be
/// reproduced from the printed case alone.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        // Numerical Recipes' constants; any full-period LCG does, the point is determinism.
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// The windows swept for one beat count: the whole run, the named edge cases, some deliberately
/// off-boundary, and a fixed-seed pseudo-random set.
fn windows(n: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = vec![
        (0, n),
        (0, 1),
        (n - 1, n),
        (0, n - 1),
        (1, n),
        (1, n - 1),
        // Off a rank boundary at both ends.
        (3, n - 3),
        (5, 7),
        (n / 2, n / 2 + 1),
        // Aligned to rank 4 and to rank 64, for contrast.
        (0, n - n % 4),
        (n % 64, n - n % 64),
    ];
    if n > 100 {
        out.push((17, 1000.min(n)));
        out.push((64, 128));
        out.push((63, 129));
    }
    let mut rng = Lcg(0x0d0f_a11e_5eed_0000_u64.wrapping_add(n as u64));
    for _ in 0..40 {
        let a = rng.below(n);
        let b = a + 1 + rng.below(n - a);
        out.push((a, b));
    }
    out.retain(|&(a, b)| a < b && b <= n);
    out.sort_unstable();
    out.dedup();
    out
}

#[test]
fn the_four_invariants_hold_over_the_sweep() {
    let mut covers = 0usize;
    for n in BEAT_COUNTS {
        for (a, b) in windows(n) {
            for budget in BUDGETS {
                for mode in MODES {
                    let cover = compose_cover(n, budget, mode, Some((a, b)))
                        .unwrap_or_else(|e| panic!("{}: {e}", case(n, a, b, budget, mode)));
                    check(&cover, n, a, b, budget, mode);
                    covers += 1;
                }
            }
        }
    }
    // The whole window through the default (None) path as well, which is how a caller reaches it.
    for n in BEAT_COUNTS {
        for budget in BUDGETS {
            for mode in MODES {
                let cover = compose_cover(n, budget, mode, None).unwrap();
                check(&cover, n, 0, n, budget, mode);
                covers += 1;
            }
        }
    }
    assert!(covers > 3000, "the sweep composed only {covers} covers");
    println!("the sweep composed and checked {covers} covers");
}

#[test]
fn the_block_count_does_not_grow_with_the_span() {
    // Invariant 4's "in particular": at a fixed budget, a wider window does not buy more blocks the
    // way a raw fill would. The bound is the same max(slots, minimal tiling) for every span.
    for mode in MODES {
        for budget in BUDGETS {
            let slots = slots_for(budget);
            for n in [64usize, 256, 1024, 4096, 16384, 65536] {
                let cover = compose_cover(n, budget, mode, None).unwrap();
                assert!(
                    cover.blocks.len() <= slots.max(minimal_tiling(0, n)),
                    "(n = {n}, budget = {budget}, mode = {mode:?}): {} blocks",
                    cover.blocks.len()
                );
            }
        }
    }
}

#[test]
fn a_one_beat_window_is_one_raw_block() {
    for n in BEAT_COUNTS {
        for a in [0usize, 1, n / 2, n - 1] {
            let cover = compose_cover(n, 64000, Mode::Recent, Some((a, a + 1))).unwrap();
            assert_eq!(cover.blocks, vec![Block { rank: 0, index: a }]);
        }
    }
}

#[test]
fn the_minimal_tiling_helper_is_sane() {
    // The test's own bound is only worth having if it is right: a few by hand.
    assert_eq!(minimal_tiling(0, 1), 1);
    assert_eq!(minimal_tiling(0, 4), 4); // ranks_for(4) is [0]: no rank-4 grid inside a 4-beat run
    assert_eq!(minimal_tiling(0, 16), 4); // 4 rank-4 tiles
    assert_eq!(minimal_tiling(0, 1733), 8); // the reference run's backbone
    assert_eq!(minimal_tiling(1600, 1728), 2); // two rank-64 tiles
}

/// The sweep is only worth its green if the checker can go red. Four hand-broken covers of the same
/// window, one per invariant, each of which `check` must reject.
#[test]
fn the_checker_catches_a_broken_cover() {
    let n = 1733;
    let (a, b) = (1600usize, 1728usize);
    let good = compose_cover(n, 3000, Mode::Recent, Some((a, b))).unwrap();
    assert_eq!(good.blocks, vec![blk(64, 25), blk(64, 26)]);

    let broken: [(&str, Vec<Block>); 5] = [
        // 1: a gap — the second tile starts a rank late.
        ("gap", vec![blk(64, 25)]),
        // 1: an overlap — the same tile twice.
        ("overlap", vec![blk(64, 25), blk(64, 25), blk(64, 26)]),
        // 2: overhang past the end.
        ("overhang", vec![blk(64, 25), blk(64, 26), blk(64, 27)]),
        // 2: overhang before the start.
        ("before", vec![blk(64, 24), blk(64, 25), blk(64, 26)]),
        // 3: a tile shifted off its rank's grid, tiling the window exactly all the same.
        ("misaligned", vec![blk(16, 100), blk(64, 26), blk(16, 101), blk(16, 102), blk(16, 103)]),
    ];

    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {})); // the failures below are expected; do not print them
    let results: Vec<(&str, bool)> = broken
        .iter()
        .map(|(name, blocks)| {
            let cover = Cover { blocks: blocks.clone(), slots: 4, window: (a, b) };
            let caught =
                std::panic::catch_unwind(|| check(&cover, n, a, b, 3000, Mode::Recent)).is_err();
            (*name, caught)
        })
        .collect();
    // And one that must still pass, so the checker is not simply rejecting everything.
    let still_good =
        std::panic::catch_unwind(|| check(&good, n, a, b, 3000, Mode::Recent)).is_ok();
    std::panic::set_hook(hook);

    for (name, caught) in results {
        assert!(caught, "the checker accepted a cover with a {name}");
    }
    assert!(still_good, "the checker rejected a correct cover");
}

fn blk(rank: usize, index: usize) -> Block {
    Block { rank, index }
}
