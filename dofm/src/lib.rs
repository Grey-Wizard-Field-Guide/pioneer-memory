//! The DOFM read path: compose a cover, fetch its blocks, render the text.
//!
//! A *run* is one chain of analysis of one session. Over the session's *beats* — short past-tense
//! narrations, one per exchange — it holds a pyramid of *tiles*: rank 4 summarises four beats, rank
//! 16 summarises four rank-4 tiles, and so on through 64, 256 and 1024. To *express* a run is to
//! pick a set of blocks that tiles a window of beats at a token budget — coarse for the old, fine
//! for the recent — fetch their texts from the store, and join them.
//!
//! The crate is a library and nothing but a library: no binary, no command line. **It only reads:**
//! it opens tables, counts rows and fetches rows by id, and there is no write in its API or in its
//! code.
//!
//! [`compose_cover`] and [`render`] are pure — no store, no clock — so a caller can see which blocks
//! a budget buys without touching S3. The store calls are `async` because the `lancedb` crate is.
//!
//! ```no_run
//! use dofm::{Mode, Reader, Store, StoreConfig};
//!
//! # async fn example() -> Result<(), dofm::Error> {
//! let store = Store::open(&StoreConfig::from_env()?).await?;      // one connection, cheap to clone
//! let reader = Reader::open(&store, "run_deefcee4b526").await?;   // the run row, then its extent
//! let out = reader.express(3000, Mode::Recent, None).await?;      // compose, fetch, render
//!
//! println!("{} beats, {} blocks", reader.n(), out.blocks.len());
//! print!("{}", out.text);
//! # Ok(())
//! # }
//! ```

#![warn(missing_docs)]

mod cover;
mod ids;
mod reader;
mod render;

pub use cover::{compose_cover, slots_for, Block, Cover, Mode, BLOCK_EST, FANIN, F_READ, G_READ};
pub use ids::{beat_id, tile_id};
pub use reader::{Expressed, ExpressedBlock, Reader, Run};
pub use render::render;
pub use store::{Store, StoreConfig};

impl From<store::Error> for Error {
    fn from(e: store::Error) -> Error {
        match e {
            store::Error::Config(m) => Error::Config(m),
            store::Error::Store(m) => Error::Store(m),
        }
    }
}

use serde::{Deserialize, Serialize};

/// Everything the read path can report.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The run id has no `digest_run` row.
    #[error("no run {0:?} in digest_run")]
    NoRun(
        /// The run id that was asked for.
        String,
    ),
    /// A window that does not satisfy `0 <= start < end <= n`.
    #[error("window [{start}, {end}) out of range for {n} beats")]
    BadWindow {
        /// The requested window start.
        start: usize,
        /// The requested window end, exclusive.
        end: usize,
        /// The run's beat count.
        n: usize,
    },
    /// The cover names blocks the pyramid does not hold: this resolution is not served yet.
    #[error("{} block(s) not built; the block stack can't serve this resolution yet", .0.len())]
    NotBuilt(
        /// Every block the cover named that the store has no row for, in cover order.
        Vec<Missing>,
    ),
    /// Anything LanceDB reported, flattened to its `Display`. The LanceDB error type stops here.
    #[error("store: {0}")]
    Store(
        /// What LanceDB said.
        String,
    ),
    /// A missing or bad `S3_*` value.
    #[error("config: {0}")]
    Config(
        /// Which value, and what was wrong with it.
        String,
    ),
}

/// One block a cover named that the store has no row for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Missing {
    /// The block, as the cover named it.
    pub block: Block,
    /// The store id the block would have had: a tile's id; empty for a beat, since a position that
    /// holds no beat has no row to name.
    pub id: String,
}
