//! The cover arithmetic: pure functions of integers, no I/O, no clock.
//!
//! This is a port of the DOFM read path's shape functions (`ranks_for`, `ntiles`, `child_rank`,
//! `banded_cover`, `nonlinear_history`, `linear_history`, the materializer, the maximal fill, the
//! budget tiling) and of `compose_cover`. Behaviour must equal the Python's for every input in
//! range; where the Python does float arithmetic (`int(f * slots)`, `_jsround(a / b)`, the `g`
//! blend) the port does the same `f64` arithmetic, and where integer arithmetic provably agrees
//! (`ceil(a / r)` on non-negative integers) the port uses integers.

use serde::{Deserialize, Serialize};

use crate::Error;

/// The branching factor of the block pyramid: ranks are the powers of four `0, 4, 16, 64, …`.
pub const FANIN: usize = 4;
/// A block's nominal flat cost in tokens. One block-unit is one slot.
pub const BLOCK_EST: usize = 750;
/// The express read's aperture: this fraction of the slots is spent on raw, newest beats.
pub const F_READ: f64 = 0.25;
/// The express read's depth-of-field blend: how far the finest band grows towards its budget max.
pub const G_READ: f64 = 1.0;

/// Which shape an express asks for.
///
/// `Recent` is the Python's `"nonlinear"` (coarse for the old, fine for the recent, the newest
/// beats raw); `Uniform` is the Python's `"linear"` (one rank over the whole window, refined from
/// the recent end).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    /// The Python's `"nonlinear"`: a depth-of-field ramp with a raw floor.
    Recent,
    /// The Python's `"linear"`: the finest single rank that fits, refined recent-first.
    Uniform,
}

/// One block of a cover, addressed on the absolute beat grid as `(rank, index)`.
///
/// A rank-0 block is a beat at `index`; a rank-R block is the tile covering beats
/// `[index·R, (index+1)·R)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Block {
    /// `0` for a beat, else one of `4, 16, 64, 256, 1024, …`.
    pub rank: usize,
    /// The block's index at its rank.
    pub index: usize,
}

impl Block {
    /// The block's start position on the beat grid: `index` for a beat, `index·rank` for a tile.
    pub fn start(&self) -> usize {
        if self.rank == 0 {
            self.index
        } else {
            self.index * self.rank
        }
    }

    /// The first beat the block covers. The same as [`Block::start`].
    pub fn lo(&self) -> usize {
        self.start()
    }

    /// The last beat the block covers in an `n`-beat run: `index` for a beat,
    /// `min((index + 1)·rank, n) - 1` for a tile.
    pub fn hi(&self, n: usize) -> usize {
        if self.rank == 0 {
            self.index
        } else {
            ((self.index + 1) * self.rank).min(n) - 1
        }
    }

    /// Whether an `n`-beat run holds every beat of this block's span: always true of a beat,
    /// `(index + 1)·rank <= n` for a tile.
    ///
    /// This is the **same rule the distiller builds by** (a tile is built only when it is
    /// complete): a tile exists when, and only when, all four of its children do. So for a run
    /// the distiller has finished, `is_complete` is exactly "this block has a row in the store",
    /// and a cover of complete blocks is a cover of blocks that exist.
    pub fn is_complete(&self, n: usize) -> bool {
        self.rank == 0 || (self.index + 1) * self.rank <= n
    }
}

/// The blocks an express picks to tile a window, with the budget and window they were picked for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cover {
    /// The blocks in text order: coarse for the old, fine for the recent.
    pub blocks: Vec<Block>,
    /// `max(1, budget / BLOCK_EST)`: how many blocks the budget buys.
    pub slots: usize,
    /// The beat window `[start, end)` the cover tiles.
    pub window: (usize, usize),
}

/// How many blocks a token budget buys: `max(1, budget / BLOCK_EST)`.
pub fn slots_for(budget: usize) -> usize {
    (budget / BLOCK_EST).max(1)
}

/// The Python's `compose_cover(n, X, mode, start, end)`.
///
/// The cover over `[start, end)` (default `[0, n)`) of an `n`-beat run at token budget `budget`.
/// Pure: no store, no clock. `Err(Error::BadWindow)` unless `0 <= start < end <= n`.
///
/// **Only blocks that exist.** Every tile the cover names covers its whole span, and where a span
/// is not full the cover steps down a rank and, at the floor, names the beats themselves. That is
/// not a filter applied afterwards: a tile is placed only where it is aligned and fits *inside* the
/// window ([`materialize_cover`] and [`fill_maximal`]), and the window ends at or before `n`, so
/// `(index + 1)·rank <= end <= n` for every tile placed — [`Block::is_complete`]. Since the
/// distiller builds by the same rule (a tile is built only when it is complete), an
/// express of any window is exact without ever asking for a partial tile.
pub fn compose_cover(
    n: usize,
    budget: usize,
    mode: Mode,
    window: Option<(usize, usize)>,
) -> Result<Cover, Error> {
    let (start, end) = window.unwrap_or((0, n));
    if !(start < end && end <= n) {
        return Err(Error::BadWindow { start, end, n });
    }
    let slots = slots_for(budget);
    let span = (end - start) as i64;
    let shape = match mode {
        Mode::Uniform => linear_history(span, slots as i64),
        Mode::Recent => nonlinear_history(span, slots as i64),
    };
    let blocks = materialize_cover(&shape, start as i64, end as i64, slots as i64);
    debug_assert!(
        blocks.iter().all(|b| b.is_complete(n)),
        "compose_cover named a tile whose span is not full: n = {n}, window = [{start}, {end}), \
         blocks = {blocks:?}"
    );
    Ok(Cover {
        blocks,
        slots,
        window: (start, end),
    })
}

// ------------------------------------------------------------------------------------------
// The integer helpers. Internally everything is i64: the Python happily forms negative spans and
// negative slot counts inside `_dof_history` and leans on the early returns of `banded_cover`.
// ------------------------------------------------------------------------------------------

/// The Python's `_jsround`: `floor(x + 0.5)`.
fn jsround(x: f64) -> i64 {
    (x + 0.5).floor() as i64
}

/// Python's `//` on integers: floor division, which rounds towards minus infinity.
fn floor_div(a: i64, b: i64) -> i64 {
    let q = a / b;
    if a % b != 0 && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}

/// `[0, 4, 16, 64, …]` up to the coarsest rank strictly less than `n`.
fn ranks_for(n: i64) -> Vec<i64> {
    let mut out = vec![0i64];
    let mut r = FANIN as i64;
    while r < n {
        out.push(r);
        r *= FANIN as i64;
    }
    out
}

/// How many rank-`rank` blocks a span of `span` beats needs: `span` at rank 0, else `ceil(span/rank)`.
fn ntiles(span: i64, rank: i64) -> i64 {
    if rank == 0 {
        span
    } else {
        let q = floor_div(span, rank);
        if q * rank == span {
            q
        } else {
            q + 1
        }
    }
}

/// The rank one step finer: `r4 -> raw(0)`, `r16 -> r4`, `r64 -> r16`, …
fn child_rank(build_rank: i64) -> i64 {
    if build_rank <= FANIN as i64 {
        0
    } else {
        build_rank / FANIN as i64
    }
}

// ------------------------------------------------------------------------------------------
// The shape functions.
// ------------------------------------------------------------------------------------------

/// The Python's `banded_cover`: a banded staircase covering `span` with `slots`, from `min_rank`
/// up to the coarsest rank that fits. Coarse (old) first, fine (recent) last.
fn banded_cover(span: i64, slots: i64, min_rank: i64) -> Vec<i64> {
    if span <= 0 || slots <= 0 {
        return Vec::new();
    }
    let real: Vec<i64> = ranks_for(span).into_iter().filter(|&r| r > 0).collect();
    if real.is_empty() {
        return Vec::new();
    }
    let capped = !real.iter().any(|&r| r >= min_rank);
    let avail: Vec<i64> = if capped {
        vec![*real.last().unwrap()]
    } else {
        real.iter().copied().filter(|&r| r >= min_rank).collect()
    };
    let mut coarsest = *avail.last().unwrap();
    for &x in &avail {
        if ntiles(span, x) <= slots {
            coarsest = x;
            break;
        }
    }
    let mut r_bands: Vec<i64> = Vec::new();
    let mut r = avail[0];
    while r <= coarsest {
        r_bands.push(r);
        r *= FANIN as i64;
    }
    let m = r_bands.len();
    let sum_r: i64 = r_bands.iter().sum();
    let t = jsround(span as f64 / sum_r as f64).max(1);
    let mut tiles = vec![t; m];
    let covered: i64 = (0..m).map(|i| tiles[i] * r_bands[i]).sum();
    if covered < span {
        tiles[m - 1] += ntiles(span - covered, coarsest);
    }
    let mut tot: i64 = tiles.iter().sum();
    for tile in tiles.iter_mut().take(m - 1) {
        if tot <= slots {
            break;
        }
        while *tile > 1 && tot > slots {
            *tile -= 1;
            tot -= 1;
        }
    }
    if !capped {
        tiles[0] += (slots - tot).max(0);
    }
    let mut out: Vec<i64> = Vec::new();
    for k in (0..m).rev() {
        for _ in 0..tiles[k] {
            out.push(r_bands[k]);
        }
    }
    out
}

/// The Python's `_dof_history`: the depth-of-field ramp. `f` protects the newest at `floor_rank`,
/// `g` grows the finest band from its even-staircase baseline towards the budget maximum.
fn dof_history(session: i64, num_slots: i64, f: f64, g: f64, floor_rank: i64) -> Vec<i64> {
    let fu = if floor_rank == 0 { 1 } else { floor_rank };
    let prot_blocks = ((f * num_slots as f64) as i64).min(ntiles(session, fu));
    let prot_beats = session.min(prot_blocks * fu);
    let head: Vec<i64> = vec![floor_rank; prot_blocks.max(0) as usize];
    let s = session - prot_beats;
    let m = num_slots - prot_blocks;
    if s <= 0 || m <= 0 {
        return head;
    }
    let band = if floor_rank == 0 {
        FANIN as i64
    } else {
        floor_rank * FANIN as i64
    };
    let ranks: Vec<i64> = ranks_for(s).into_iter().filter(|&r| r >= band).collect();
    let cmax = *ranks.last().unwrap_or(&band);
    if cmax <= band {
        let mut out = vec![band; m.min(ntiles(s, band)).max(0) as usize];
        out.extend(head);
        return out;
    }
    let mut c0 = cmax;
    for &x in &ranks {
        if ntiles(s, x) <= m {
            c0 = x;
            break;
        }
    }
    let mut r0: Vec<i64> = Vec::new();
    let mut r = band;
    while r <= c0 {
        r0.push(r);
        r *= FANIN as i64;
    }
    let sum_r0: i64 = r0.iter().sum();
    let base_n = jsround(s as f64 / sum_r0 as f64).max(1);
    let mut max_n = floor_div(m * cmax - s, cmax - band);
    max_n = base_n.max(max_n.min(s / band));
    let mut band_n = jsround(base_n as f64 + g * (max_n - base_n) as f64).max(0);
    let mut older = banded_cover(s - s.min(band * band_n), m - band_n, band * FANIN as i64);
    while older.len() as i64 + band_n > m && band_n > 0 {
        band_n -= 1;
        older = banded_cover(s - band * band_n, m - band_n, band * FANIN as i64);
    }
    let mut out = older;
    for _ in 0..band_n {
        out.push(band);
    }
    out.extend(head);
    out
}

/// The Python's `nonlinear_history`: the express read's shape, a DOF ramp with a raw floor.
fn nonlinear_history(session: i64, num_slots: i64) -> Vec<i64> {
    dof_history(session, num_slots, F_READ, G_READ, 0)
}

/// The Python's `linear_history`: the finest single rank that fully tiles within budget, then one
/// rank of refinement expanded recent-first.
fn linear_history(session: i64, num_slots: i64) -> Vec<i64> {
    let ranks = ranks_for(session);
    let mut base = *ranks.last().unwrap();
    for &rk in &ranks {
        base = rk;
        if ntiles(session, rk) <= num_slots {
            break;
        }
    }
    let mut cover: Vec<(i64, i64)> = (0..ntiles(session, base)).map(|i| (base, i)).collect();
    let child: Option<i64> = if base == FANIN as i64 {
        Some(0)
    } else if base == 0 {
        None
    } else {
        Some(base / FANIN as i64)
    };
    if let Some(child) = child {
        loop {
            let mut k: i64 = -1;
            for i in (0..cover.len()).rev() {
                if cover[i].0 == base {
                    k = i as i64;
                    break;
                }
            }
            if k < 0 {
                break;
            }
            let k = k as usize;
            let idx = cover[k].1;
            let step = if child == 0 { 1 } else { child };
            let kids: Vec<(i64, i64)> = (0..FANIN as i64)
                .map(|j| (child, 4 * idx + j))
                .filter(|&(_, i)| i * step < session)
                .collect();
            if cover.len() as i64 - 1 + kids.len() as i64 <= num_slots {
                cover.splice(k..k + 1, kids);
            } else {
                break;
            }
        }
    }
    cover.into_iter().map(|c| c.0).collect()
}

// ------------------------------------------------------------------------------------------
// Grid mapping: a rank shape becomes aligned (rank, index) blocks tiling [start, end).
// ------------------------------------------------------------------------------------------

fn block_start(b: &Block) -> usize {
    b.start()
}

/// The Python's `_fill_maximal`: tile `[pos, upto)` with the coarsest aligned block that fits at
/// each step, appending to `cover`. Returns the new `pos` (`== upto`).
fn fill_maximal(cover: &mut Vec<Block>, mut pos: i64, upto: i64) -> i64 {
    let mut ranks_desc: Vec<i64> = ranks_for(upto).into_iter().filter(|&r| r > 0).collect();
    ranks_desc.sort_unstable_by(|a, b| b.cmp(a));
    while pos < upto {
        let mut placed = false;
        for &r in &ranks_desc {
            if pos % r == 0 && pos + r <= upto {
                cover.push(Block {
                    rank: r as usize,
                    index: (pos / r) as usize,
                });
                pos += r;
                placed = true;
                break;
            }
        }
        if !placed {
            cover.push(Block {
                rank: 0,
                index: pos as usize,
            });
            pos += 1;
        }
    }
    pos
}

/// The Python's `_budget_tiling`: the coverage-safe fallback. An exact, leak-free tiling of
/// `[start, end)` in at most `slots` blocks, refined recent-first.
fn budget_tiling(start: i64, end: i64, slots: i64) -> Vec<Block> {
    let mut cover: Vec<Block> = Vec::new();
    fill_maximal(&mut cover, start, end);
    while cover.len() as i64 + (FANIN as i64 - 1) <= slots {
        let mut best: i64 = -1;
        let mut best_start: i64 = -1;
        for (k, b) in cover.iter().enumerate() {
            if b.rank > 0 && b.start() as i64 > best_start {
                best = k as i64;
                best_start = b.start() as i64;
            }
        }
        if best < 0 {
            break;
        }
        let k = best as usize;
        let (r, i) = (cover[k].rank as i64, cover[k].index as i64);
        let cr = child_rank(r);
        let kids: Vec<Block> = if cr == 0 {
            (0..FANIN as i64)
                .map(|j| Block {
                    rank: 0,
                    index: (i * r + j) as usize,
                })
                .collect()
        } else {
            (0..FANIN as i64)
                .map(|j| Block {
                    rank: cr as usize,
                    index: (FANIN as i64 * i + j) as usize,
                })
                .collect()
        };
        cover.splice(k..k + 1, kids);
    }
    cover.sort_by_key(block_start);
    cover
}

/// The Python's `_materialize_cover`: lay a rank shape (coarse-old to fine-recent) onto the
/// absolute aligned grid as blocks tiling `[start, end)` with no overhang on either side, within
/// `slots`; on overflow fall back to [`budget_tiling`].
fn materialize_cover(shape: &[i64], start: i64, end: i64, slots: i64) -> Vec<Block> {
    let mut sorted: Vec<i64> = shape.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let mut out: Vec<Block> = Vec::new();
    let mut pos = start;
    for rk in sorted {
        if pos >= end {
            break;
        }
        let mut r = rk;
        while r > 0 && !(pos % r == 0 && pos + r <= end) {
            r = child_rank(r);
        }
        if r == 0 {
            out.push(Block {
                rank: 0,
                index: pos as usize,
            });
            pos += 1;
        } else {
            out.push(Block {
                rank: r as usize,
                index: (pos / r) as usize,
            });
            pos += r;
        }
    }
    fill_maximal(&mut out, pos, end);
    if out.len() as i64 > slots {
        return budget_tiling(start, end, slots);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blocks(pairs: &[(usize, usize)]) -> Vec<Block> {
        pairs
            .iter()
            .map(|&(rank, index)| Block { rank, index })
            .collect()
    }

    #[test]
    fn ranks_for_edges() {
        assert_eq!(ranks_for(1733), vec![0, 4, 16, 64, 256, 1024]);
        assert_eq!(ranks_for(0), vec![0]);
        assert_eq!(ranks_for(1), vec![0]);
        assert_eq!(ranks_for(4), vec![0]); // strictly less than n
        assert_eq!(ranks_for(5), vec![0, 4]);
        assert_eq!(ranks_for(16), vec![0, 4]);
        assert_eq!(ranks_for(17), vec![0, 4, 16]);
        assert_eq!(ranks_for(128), vec![0, 4, 16, 64]);
    }

    #[test]
    fn ntiles_edges() {
        assert_eq!(ntiles(1733, 0), 1733);
        assert_eq!(ntiles(0, 0), 0);
        assert_eq!(ntiles(1733, 1024), 2);
        assert_eq!(ntiles(1024, 1024), 1);
        assert_eq!(ntiles(1025, 1024), 2);
        assert_eq!(ntiles(1733, 4), 434);
        assert_eq!(ntiles(1732, 4), 433);
        assert_eq!(ntiles(127, 64), 2);
    }

    #[test]
    fn child_rank_edges() {
        assert_eq!(child_rank(0), 0);
        assert_eq!(child_rank(4), 0);
        assert_eq!(child_rank(16), 4);
        assert_eq!(child_rank(64), 16);
        assert_eq!(child_rank(1024), 256);
    }

    #[test]
    fn jsround_is_floor_of_x_plus_half() {
        assert_eq!(jsround(0.4), 0);
        assert_eq!(jsround(0.5), 1);
        assert_eq!(jsround(1.5), 2);
        assert_eq!(jsround(2.5), 3); // not banker's rounding
        assert_eq!(jsround(-0.5), 0);
    }

    // The worked check of section 5.1.
    #[test]
    fn worked_check_shapes() {
        assert_eq!(banded_cover(1728, 2, 16), vec![1024, 1024, 256, 64, 16]);
        assert_eq!(banded_cover(1732, 3, 16), vec![1024, 1024, 256, 64, 16]);
        assert_eq!(nonlinear_history(1733, 4), vec![1024, 1024, 256, 64, 16, 0]);
        assert_eq!(nonlinear_history(128, 4), vec![64, 64, 16, 0]);
        assert_eq!(
            nonlinear_history(1733, 10),
            vec![1024, 1024, 256, 64, 16, 4, 4, 4, 0, 0]
        );
    }

    #[test]
    fn worked_check_uniform_shape() {
        // The uniform key's span: the whole run, 1733 beats, at 4 slots.
        let shape = linear_history(1733, 4);
        // ntiles(1733, 1024) = 2 <= 4, so base is 1024 and the cover starts [1024#0, 1024#1]. The
        // newest rank-1024 entry refines into its rank-256 children 4, 5, 6 (7 would start at 1792,
        // past the span), which is 4 entries and exactly the budget; refining 1024#0 as well would
        // be 7, so it stops.
        assert_eq!(shape, vec![1024, 256, 256, 256]);
        // At one slot nothing fits, so base falls to the coarsest rank and no refinement is bought.
        assert_eq!(linear_history(1733, 1), vec![1024, 1024]);
        assert_eq!(linear_history(16, 4), vec![4, 4, 4, 4]);
        // base 4 refines to raw children.
        assert_eq!(linear_history(16, 8), vec![4, 4, 4, 0, 0, 0, 0]);
    }

    #[test]
    fn slots_for_budgets() {
        assert_eq!(slots_for(3000), 4);
        assert_eq!(slots_for(100), 1);
        assert_eq!(slots_for(0), 1);
        assert_eq!(slots_for(750), 1);
        assert_eq!(slots_for(8000), 10);
    }

    #[test]
    fn block_geometry() {
        let beat = Block {
            rank: 0,
            index: 1732,
        };
        assert_eq!(beat.start(), 1732);
        assert_eq!(beat.lo(), 1732);
        assert_eq!(beat.hi(1733), 1732);
        let tile = Block {
            rank: 1024,
            index: 0,
        };
        assert_eq!(tile.start(), 0);
        assert_eq!(tile.lo(), 0);
        assert_eq!(tile.hi(1733), 1023);
        let last = Block {
            rank: 1024,
            index: 1,
        };
        assert_eq!(last.lo(), 1024);
        assert_eq!(last.hi(1733), 1732); // clipped to n
    }

    #[test]
    fn worked_check_window_cover() {
        // Window [1600, 1728) at budget 3000: shape [64, 64, 16, 0], materialized to two blocks.
        assert_eq!(nonlinear_history(128, 4), vec![64, 64, 16, 0]);
        let cover = compose_cover(1733, 3000, Mode::Recent, Some((1600, 1728))).unwrap();
        assert_eq!(cover.blocks, blocks(&[(64, 25), (64, 26)]));
        assert_eq!(cover.slots, 4);
        assert_eq!(cover.window, (1600, 1728));
    }

    #[test]
    fn worked_check_whole_run_falls_to_budget_tiling() {
        let expect = blocks(&[
            (1024, 0),
            (256, 4),
            (256, 5),
            (64, 24),
            (64, 25),
            (64, 26),
            (4, 432),
            (0, 1732),
        ]);
        for (budget, mode) in [
            (3000, Mode::Recent),
            (8000, Mode::Recent),
            (3000, Mode::Uniform),
        ] {
            let cover = compose_cover(1733, budget, mode, None).unwrap();
            assert_eq!(cover.blocks, expect, "budget {budget} mode {mode:?}");
        }
    }

    #[test]
    fn bad_windows() {
        for (start, end) in [(0usize, 0usize), (5, 5), (0, 1734)] {
            let e = compose_cover(1733, 3000, Mode::Recent, Some((start, end)));
            match e {
                Err(Error::BadWindow { start: s, end: t, n }) => {
                    assert_eq!((s, t, n), (start, end, 1733));
                }
                other => panic!("expected BadWindow for [{start}, {end}), got {other:?}"),
            }
        }
        // start > end is out of range too.
        assert!(compose_cover(1733, 3000, Mode::Recent, Some((10, 5))).is_err());
    }
}
