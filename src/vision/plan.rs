//! The image token grid and the shared vision types (design note §2, §4).
//!
//! Constants follow the pack's `config.json` `vision_config` and `inference/image_processor.py`.

use anyhow::{bail, Result};

/// `<｜deepseek_image｜>`: every position of an image span carries this id (`image_token_id`).
pub const IMAGE_TOKEN_ID: u32 = 129264;
/// The placeholder's spelling in the prompt (a control token of the full tokenizer).
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
/// ViT patch edge in pixels (`vision_patch_size`).
pub const PATCH: usize = 14;
/// Aligner 3×3 downsample (`vision_downsample_ratio`).
pub const DOWNSAMPLE: usize = 3;
/// Most LLM positions one image may take, delimiters included (`vision_max_n_token`): the default
/// of `WW_IMAGE_MAX_TOKENS` (`PlanConfig`), the budget the model was trained with.
pub const MAX_TOKENS: usize = 1024;
/// Images with fewer pixels are scaled up to this area first (`vision_min_pixels`, 544²): the
/// default of `WW_IMAGE_MIN_PIXELS` (`PlanConfig`).
pub const MIN_PIXELS: u64 = 295_936;
/// `WW_IMAGE_MAX_TOKENS` bounds (a span needs its two delimiters and at least a small grid).
#[allow(dead_code)] // the same bounds as the env::INTS entry (a test keeps them equal)
pub const MAX_TOKENS_RANGE: std::ops::RangeInclusive<usize> = 16..=4096;

/// The two settings of the grid plan (`WW_IMAGE_MAX_TOKENS`, `WW_IMAGE_MIN_PIXELS`); the default is
/// the pack's `config.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanConfig {
    pub max_tokens: usize,
    pub min_pixels: u64,
}

impl Default for PlanConfig {
    fn default() -> Self {
        Self { max_tokens: MAX_TOKENS, min_pixels: MIN_PIXELS }
    }
}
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

/// The resize plan of an image of `width` × `height` pixels: the reference's `plan_image_grid`
/// (`image_processor.py`) with `safe_resize`, `solve_resize_ratio` and `llm_grid`, step for step in
/// the same floating-point order, so every size plans as the reference plans it (goldens:
/// tests/fixtures/vision/grid.json). `vision_max_wh_ratio` is null in the 1214 `config.json`, so the
/// reference's ratio clamp is dead code and left out.
#[allow(dead_code)] // the pack's defaults: goldens and GPU tests; the server plans with `plan_with`
pub fn plan(width: u32, height: u32) -> Result<ImagePlan> {
    plan_with(width, height, &PlanConfig::default())
}

/// `plan` under the server's `PlanConfig`.
pub fn plan_with(width: u32, height: u32, config: &PlanConfig) -> Result<ImagePlan> {
    let (max_tokens, min_pixels) = (config.max_tokens, config.min_pixels);
    if width == 0 || height == 0 {
        bail!("the image is empty ({width}x{height})");
    }
    let (mut width, mut height) = (u64::from(width), u64::from(height));
    if width * height < min_pixels {
        // `(min_pixels / (w * h)) ** 0.5`: Python's float power is C `pow`, as `powf`.
        let ratio = (min_pixels as f64 / (width * height) as f64).powf(0.5);
        width = (width as f64 * ratio) as u64;
        height = (height as f64 * ratio) as u64;
    }
    let p = PATCH as f64;
    let best_w = (width as f64 / p).ceil() as usize * PATCH;
    let best_h = (height as f64 / p).ceil() as usize * PATCH;
    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_h, best_w);
    let (mut best_w, mut best_h) = (best_w, best_h);
    if tokens(n_llm_h, n_llm_w) > max_tokens {
        (best_h, best_w) = solve_resize_ratio(height, width, max_tokens);
        (n_llm_h, n_llm_w) = llm_grid(best_h, best_w);
        if tokens(n_llm_h, n_llm_w) > max_tokens {
            bail!("no token grid fits {width}x{height} in {max_tokens} positions");
        }
    }
    if best_w == 0 || best_h == 0 {
        bail!("the image plans to an empty grid ({width}x{height})");
    }
    Ok(ImagePlan { best_w, best_h, n_vit_h: best_h / PATCH, n_vit_w: best_w / PATCH, n_llm_h, n_llm_w })
}

/// `num_image_tokens`.
fn tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

/// `llm_grid`: `ceil((best // patch) / downsample)` per side, the division in floating point.
fn llm_grid(best_h: usize, best_w: usize) -> (usize, usize) {
    let side = |best: usize| ((best / PATCH) as f64 / DOWNSAMPLE as f64).ceil() as usize;
    (side(best_h), side(best_w))
}

/// `solve_resize_ratio`: the largest aspect-preserving pixel size (height, width) whose token grid
/// fits in `max_tokens`.
fn solve_resize_ratio(height: u64, width: u64, max_tokens: usize) -> (usize, usize) {
    let r = height as f64 / width as f64;
    let max_w = (((max_tokens - 2) as f64) / r + 0.25).sqrt() - 0.5;
    let max_h = max_w * r;
    let cell = PATCH * DOWNSAMPLE;
    if max_w < 1.0 {
        // Very tall: one column.
        return ((max_tokens - 2) / 2 * cell, cell);
    }
    if max_h < 1.0 {
        // Very wide: one row.
        return (cell, (max_tokens - 3) * cell);
    }
    let beta = f64::min(
        (max_w.floor() as u64 * cell as u64) as f64 / width as f64,
        (max_h.floor() as u64 * cell as u64) as f64 / height as f64,
    );
    let p = PATCH as f64;
    (
        (height as f64 * beta / p).floor() as usize * PATCH,
        (width as f64 * beta / p).floor() as usize * PATCH,
    )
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

    /// Every (width, height) of the reference grid table (tools/gen_vision_goldens.py: the pack's
    /// `plan_image_grid`) plans to the same pixel size, patch grid, token grid and span length.
    #[test]
    fn plan_matches_the_reference_grid_table() {
        let golden: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/vision/grid.json")).unwrap();
        let vision = &golden["vision"];
        assert_eq!(vision["vision_patch_size"], PATCH);
        assert_eq!(vision["vision_downsample_ratio"], DOWNSAMPLE);
        assert_eq!(vision["vision_max_n_token"], MAX_TOKENS);
        assert_eq!(vision["vision_min_pixels"], MIN_PIXELS);
        assert!(vision["vision_max_wh_ratio"].is_null());
        let cases = golden["cases"].as_array().unwrap();
        assert!(cases.len() >= 40);
        for c in cases {
            let n = |k: &str| c[k].as_u64().unwrap() as usize;
            let got = plan(n("width") as u32, n("height") as u32).unwrap();
            let want = ImagePlan {
                best_w: n("best_w"),
                best_h: n("best_h"),
                n_vit_h: n("n_vit_h"),
                n_vit_w: n("n_vit_w"),
                n_llm_h: n("n_llm_h"),
                n_llm_w: n("n_llm_w"),
            };
            assert_eq!(got, want, "{}x{}", n("width"), n("height"));
            assert_eq!(got.tokens(), n("tokens"), "{}x{}", n("width"), n("height"));
        }
        assert!(plan(0, 5).is_err() && plan(5, 0).is_err());
    }

    /// Other budgets (`WW_IMAGE_MAX_TOKENS` 256 and 4096, `WW_IMAGE_MIN_PIXELS` 100000) plan as the
    /// reference's pure functions do with the same settings; the largest 4096 grids are among them.
    #[test]
    fn plan_matches_the_reference_under_other_budgets() {
        let golden: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/vision/grid.json")).unwrap();
        let cases = golden["budget_cases"].as_array().unwrap();
        assert!(cases.len() >= 9);
        for c in cases {
            let n = |k: &str| c[k].as_u64().unwrap() as usize;
            let config = PlanConfig { max_tokens: n("max_tokens"), min_pixels: n("min_pixels") as u64 };
            let got = plan_with(n("width") as u32, n("height") as u32, &config).unwrap();
            let want = ImagePlan {
                best_w: n("best_w"),
                best_h: n("best_h"),
                n_vit_h: n("n_vit_h"),
                n_vit_w: n("n_vit_w"),
                n_llm_h: n("n_llm_h"),
                n_llm_w: n("n_llm_w"),
            };
            assert_eq!(got, want, "{c}");
            assert!(got.tokens() <= config.max_tokens && got.tokens() == n("tokens"), "{c}");
        }
        // The most patches 4096 tokens allow: one row of 4093 aligner cells, 3 x 12279 patches.
        let widest = plan_with(171_906, 42, &PlanConfig { max_tokens: 4096, ..PlanConfig::default() }).unwrap();
        assert_eq!((widest.n_vit_h, widest.n_vit_w, widest.patches()), (3, 12_279, 36_837));
    }
}
