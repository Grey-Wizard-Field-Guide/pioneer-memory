//! The rendering: a pure function of a cover and the texts of its blocks. Nothing about the store.

use crate::cover::Cover;

/// The block texts, in cover order, joined by one blank line (`"\n\n"`).
///
/// Nothing is added before or after. This is exactly what the Python's `Reader.express` returns.
///
/// # Panics
///
/// If `texts.len() != cover.blocks.len()`.
pub fn render(cover: &Cover, texts: &[String]) -> String {
    assert_eq!(
        texts.len(),
        cover.blocks.len(),
        "render: {} texts for {} blocks",
        texts.len(),
        cover.blocks.len()
    );
    texts.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cover::Block;

    fn cover_of(n: usize) -> Cover {
        Cover {
            blocks: (0..n).map(|i| Block { rank: 0, index: i }).collect(),
            slots: n.max(1),
            window: (0, n.max(1)),
        }
    }

    #[test]
    fn joins_with_one_blank_line_and_nothing_else() {
        let texts = vec!["one".to_string(), "two".to_string(), "three".to_string()];
        assert_eq!(render(&cover_of(3), &texts), "one\n\ntwo\n\nthree");
    }

    #[test]
    fn single_block_is_its_own_text() {
        let texts = vec!["only".to_string()];
        assert_eq!(render(&cover_of(1), &texts), "only");
    }

    #[test]
    fn empty_texts_are_kept_as_empty_parts() {
        let texts = vec!["a".to_string(), String::new(), "b".to_string()];
        assert_eq!(render(&cover_of(3), &texts), "a\n\n\n\nb");
    }

    #[test]
    #[should_panic(expected = "render: 2 texts for 3 blocks")]
    fn mismatched_lengths_panic() {
        let texts = vec!["a".to_string(), "b".to_string()];
        render(&cover_of(3), &texts);
    }
}
