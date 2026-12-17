//! The image token grid and the shared vision types (design note §2, §4).
//!
//! Constants follow the pack's `config.json` `vision_config` and `inference/image_processor.py`.

/// `<｜deepseek_image｜>`: every position of an image span carries this id (`image_token_id`).
pub const IMAGE_TOKEN_ID: u32 = 129264;
/// The placeholder's spelling in the prompt (a control token of the full tokenizer).
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
/// ViT patch edge in pixels (`vision_patch_size`).
pub const PATCH: usize = 14;
/// Aligner 3×3 downsample (`vision_downsample_ratio`).
pub const DOWNSAMPLE: usize = 3;
/// Most LLM positions one image may take, delimiters included (`vision_max_n_token`).
pub const MAX_TOKENS: usize = 1024;
/// Images with fewer pixels are scaled up to this area first (`vision_min_pixels`, 544²).
pub const MIN_PIXELS: u64 = 295_936;
/// One flattened patch: 3 channels × 14 × 14, channel-major (`c, dy, dx`), as the reference reshape.
pub const PATCH_FEATURES: usize = 3 * PATCH * PATCH;
/// ViT width, depth, heads and MLP inner width (`vision_config`).
pub const VIT_DIM: usize = 1024;
pub const VIT_LAYERS: usize = 32;
pub const VIT_HEADS: usize = 16;
pub const VIT_INTER: usize = 2816;
/// Rotary base and the rotary dimension per head (`vision.py`: `vision_dim / n_heads / 2`).
pub const VIT_ROPE_THETA: f32 = 10_000.0;
pub const VIT_ROPE_DIM: usize = VIT_DIM / VIT_HEADS / 2;
/// The language model's hidden width: the aligner's output rows.
pub const LLM_DIM: usize = 5120;

/// What one position of an image span holds (`image_processor.py` `image_token_types`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotType {
    /// The learned `image_start` vector.
    Start,
    /// One aligner row, in reading order.
    Image,
    /// The learned `image_newline` vector, after every row of the grid.
    NewLine,
    /// The learned `image_end` vector.
    End,
}

/// The resize plan of one image: pixel size after padding, the ViT patch grid and the LLM token grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePlan {
    /// Padded pixel size the ViT sees (multiples of `PATCH`).
    pub best_w: usize,
    pub best_h: usize,
    /// ViT patch grid (`best_h / PATCH`, `best_w / PATCH`).
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    /// LLM token grid after the 3×3 aligner (`ceil(n_vit / 3)`).
    pub n_llm_h: usize,
    pub n_llm_w: usize,
}

impl ImagePlan {
    /// Positions the span takes: `n_llm_h × (n_llm_w + 1) + 2` (`num_image_tokens`).
    pub fn tokens(&self) -> usize {
        self.n_llm_h * (self.n_llm_w + 1) + 2
    }
    /// Aligner rows the encoder produces (`n_llm_h × n_llm_w`).
    pub fn image_rows(&self) -> usize {
        self.n_llm_h * self.n_llm_w
    }
    /// ViT patches (`n_vit_h × n_vit_w`).
    pub fn patches(&self) -> usize {
        self.n_vit_h * self.n_vit_w
    }
    /// The slot type of position `i` of the span (`0 <= i < tokens()`).
    pub fn slot(&self, i: usize) -> SlotType {
        debug_assert!(i < self.tokens());
        if i == 0 {
            SlotType::Start
        } else if i + 1 == self.tokens() {
            SlotType::End
        } else if (i - 1) % (self.n_llm_w + 1) == self.n_llm_w {
            SlotType::NewLine
        } else {
            SlotType::Image
        }
    }
}

/// One decoded image, ready for the encoder.
pub struct Preprocessed {
    pub plan: ImagePlan,
    /// BF16 bit patterns, `plan.patches()` rows × `PATCH_FEATURES`, normalised `(x / 255 − 0.5) / 0.5`,
    /// patch rows in reading order, each `[c][dy][dx]` (the reference `load_image` reshape).
    pub patches: Vec<u16>,
    /// SHA-256 of the raw image bytes as received (the prefix key mixes it with the grid).
    pub digest: [u8; 32],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_follow_the_reference_layout() {
        let plan = ImagePlan { best_w: 42, best_h: 28, n_vit_h: 2, n_vit_w: 3, n_llm_h: 1, n_llm_w: 1 };
        assert_eq!(plan.tokens(), 4);
        let slots: Vec<_> = (0..plan.tokens()).map(|i| plan.slot(i)).collect();
        assert_eq!(slots, [SlotType::Start, SlotType::Image, SlotType::NewLine, SlotType::End]);
        let plan = ImagePlan { best_w: 0, best_h: 0, n_vit_h: 0, n_vit_w: 0, n_llm_h: 2, n_llm_w: 3 };
        assert_eq!(plan.tokens(), 10);
        let slots: Vec<_> = (0..plan.tokens()).map(|i| plan.slot(i)).collect();
        use SlotType::*;
        assert_eq!(slots, [Start, Image, Image, Image, NewLine, Image, Image, Image, NewLine, End]);
        assert_eq!(slots.iter().filter(|s| **s == Image).count(), plan.image_rows());
    }
}
