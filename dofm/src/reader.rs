//! The reader: the order of operations, and nothing else. Compose, fetch, render.
//!
//! It holds no cache, no clock and no config; a service adds those if it wants them.

use serde::{Deserialize, Serialize};

use crate::cover::{compose_cover, Block, Cover, Mode};
use crate::ids::tile_id;
use crate::render::render;
use store::Store;
use crate::{Error, Missing};

/// One run: which session it analyses, and how many positions its beats fill.
///
/// A run's beats are the narration beats at its session's positions, whatever made them
/// (`store::narration`); nothing here names a model or a fingerprint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Run {
    /// The `digest_run.run_id`.
    pub run_id: String,
    /// The session the run analyses.
    pub session: String,
    /// The run's beat count: the positions holding any beat, the rank-0 blocks available.
    pub n: usize,
}

/// One rendered express: the text, the cover it came from, and where every part of it came from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Expressed {
    /// The block texts, in cover order, joined by one blank line.
    pub text: String,
    /// The cover the text was rendered from.
    pub cover: Cover,
    /// Provenance: one entry per cover block, in cover order.
    pub blocks: Vec<ExpressedBlock>,
}

/// Where one part of an express came from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpressedBlock {
    /// The block, as the cover named it.
    pub block: Block,
    /// Its store id: for a beat, the id of the row that filled the position (`narr:…`); for a tile,
    /// `tile:…`.
    pub id: String,
    /// The first beat it covers.
    pub lo: usize,
    /// The last beat it covers.
    pub hi: usize,
    /// Its text, exactly as the store holds it.
    pub text: String,
}

/// A read of one run: open it, compose a cover, express it.
pub struct Reader {
    store: Store,
    run: Run,
}

impl Reader {
    /// Open a run: the `digest_run` row, then how far its session's narration reaches
    /// (`narration_extent(..).positions`: every position holding any beat, whatever made it).
    ///
    /// `Err(Error::NoRun)` when the run id has no row.
    pub async fn open(store: &Store, run_id: &str) -> Result<Reader, Error> {
        let session = store
            .run_row(run_id)
            .await?
            .ok_or_else(|| Error::NoRun(run_id.to_string()))?;
        let n = store.narration_extent(&session).await?.positions;
        Ok(Reader {
            store: store.clone(),
            run: Run {
                run_id: run_id.to_string(),
                session,
                n,
            },
        })
    }

    /// The run this reader reads.
    pub fn run(&self) -> &Run {
        &self.run
    }

    /// The run's beat count.
    pub fn n(&self) -> usize {
        self.run.n
    }

    /// The cover this run would be expressed from, without fetching anything.
    pub fn cover(
        &self,
        budget: usize,
        mode: Mode,
        window: Option<(usize, usize)>,
    ) -> Result<Cover, Error> {
        compose_cover(self.run.n, budget, mode, window)
    }

    /// Express the run: compose the cover, fetch what it names — the beats at its rank-0 positions
    /// (`narration_beats`, one query, whatever made them) and its tiles by id (one `WHERE id IN (...)`)
    /// — and render the text.
    ///
    /// `text` is byte for byte what the Python's `Reader.express` returns.
    /// `Err(Error::NotBuilt)` names every block the cover asked for that the store has no row for.
    pub async fn express(
        &self,
        budget: usize,
        mode: Mode,
        window: Option<(usize, usize)>,
    ) -> Result<Expressed, Error> {
        let cover = self.cover(budget, mode, window)?;

        let seqs: Vec<i64> = cover.blocks.iter().filter(|b| b.rank == 0).map(|b| b.index as i64).collect();
        let tile_ids: Vec<String> = cover
            .blocks
            .iter()
            .filter(|b| b.rank > 0)
            .map(|b| tile_id(&self.run.run_id, b.rank, b.index))
            .collect();

        let beats = self.store.narration_beats(&self.run.session, &seqs).await?;
        let tiles = self.store.tile_texts(&tile_ids).await?;

        let mut missing: Vec<Missing> = Vec::new();
        let mut blocks: Vec<ExpressedBlock> = Vec::with_capacity(cover.blocks.len());
        for block in &cover.blocks {
            let found: Option<(String, String)> = if block.rank == 0 {
                beats.get(&(block.index as i64)).map(|b| (b.row.id.clone(), b.row.text.clone()))
            } else {
                let id = tile_id(&self.run.run_id, block.rank, block.index);
                tiles.get(&id).map(|t| (id, t.clone()))
            };
            match found {
                Some((id, text)) => blocks.push(ExpressedBlock {
                    block: *block,
                    id,
                    lo: block.lo(),
                    hi: block.hi(self.run.n),
                    text,
                }),
                None => missing.push(Missing {
                    block: *block,
                    id: if block.rank == 0 {
                        String::new()
                    } else {
                        tile_id(&self.run.run_id, block.rank, block.index)
                    },
                }),
            }
        }
        if !missing.is_empty() {
            return Err(Error::NotBuilt(missing));
        }

        let texts: Vec<String> = blocks.iter().map(|b| b.text.clone()).collect();
        let text = render(&cover, &texts);
        Ok(Expressed {
            text,
            cover,
            blocks,
        })
    }
}
