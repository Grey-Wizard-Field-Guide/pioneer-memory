//! The two block ids, as pure functions. Nothing else in the crate formats a block id or hashes.

use sha2::{Digest, Sha256};

/// A beat's store id: `narr:<session>/<narration_fp>/<index:06>`, the index zero-padded to six
/// digits.
pub fn beat_id(session: &str, narration_fp: &str, index: usize) -> String {
    format!("narr:{session}/{narration_fp}/{index:06}")
}

/// A tile's store id: `tile:` followed by the first 24 hex characters of
/// `sha256("<run_id>/R<rank>/<index>")`.
pub fn tile_id(run_id: &str, rank: usize, index: usize) -> String {
    let digest = Sha256::digest(format!("{run_id}/R{rank}/{index}").as_bytes());
    let hex = hex::encode(digest);
    format!("tile:{}", &hex[..24])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_ids_from_the_brief() {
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
    }

    #[test]
    fn beat_ids_zero_pad_to_six() {
        let session = "-home-user-project__88c20d20-2425-44b1-9106-3e53d45bc804";
        assert_eq!(
            beat_id(session, "eaec5623e8c89337", 1732),
            format!("narr:{session}/eaec5623e8c89337/001732")
        );
        assert_eq!(beat_id("s", "f", 0), "narr:s/f/000000");
        assert_eq!(beat_id("s", "f", 7), "narr:s/f/000007");
        assert_eq!(beat_id("s", "f", 999999), "narr:s/f/999999");
        // Beyond six digits the number is not truncated, as Python's f"{i:06d}" does not truncate.
        assert_eq!(beat_id("s", "f", 1234567), "narr:s/f/1234567");
    }
}
