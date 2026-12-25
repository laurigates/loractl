//! Dynamic loss scaling for the diffusion trainer: the scale's sawtooth and the
//! rule that ends a run which cannot recover.
//!
//! The scale lifts f16 gradients out of underflow across the 28-block backward.
//! On non-finite gradients the step is skipped and the scale halves; after
//! [`GROWTH_INTERVAL`] consecutive clean steps it doubles again. Both directions
//! were observed on the real model: at S=1 gradients underflow to exactly zero
//! (adapters never train), and a static S=16384 overflowed around step 13 as the
//! growing LoRA path amplified early-layer gradients past f16's max.

const INITIAL: f32 = 16384.0;
const MAX: f32 = 65536.0;
/// The floor of the scale.
pub(crate) const MIN: f32 = 1.0;
/// Consecutive skipped updates at [`MIN`] that end the run. Above the floor a
/// skip lowers the scale and may cure the next step; at the floor there is
/// nothing left to lower.
const MAX_SKIPS_AT_MIN: u32 = 10;
/// Clean steps before the scale doubles.
const GROWTH_INTERVAL: u32 = 50;

/// The scale and the counters that move it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LossScale {
    scale: f32,
    clean_streak: u32,
    skips_at_min: u32,
}

impl LossScale {
    /// The state a fresh run starts from.
    pub(crate) fn new() -> Self {
        Self::resumed(INITIAL, 0)
    }

    /// The state recorded in an optimizer sidecar.
    pub(crate) fn resumed(scale: f32, clean_streak: u32) -> Self {
        Self {
            scale,
            clean_streak,
            skips_at_min: 0,
        }
    }

    /// The factor the next loss is multiplied by.
    pub(crate) fn scale(&self) -> f32 {
        self.scale
    }

    /// Clean steps since the scale last moved or an update was skipped.
    pub(crate) fn clean_streak(&self) -> u32 {
        self.clean_streak
    }

    /// Record an applied update.
    pub(crate) fn applied(&mut self) {
        self.skips_at_min = 0;
        self.clean_streak += 1;
        if self.clean_streak >= GROWTH_INTERVAL && self.scale < MAX {
            self.scale = (self.scale * 2.0).min(MAX);
            self.clean_streak = 0;
        }
    }

    /// Record an update skipped for non-finite gradients.
    pub(crate) fn skipped(&mut self) {
        self.clean_streak = 0;
        if self.scale <= MIN {
            self.skips_at_min += 1;
        }
        self.scale = (self.scale / 2.0).max(MIN);
    }

    /// How many consecutive updates were skipped at the floor, once that is
    /// enough to give up on the run.
    pub(crate) fn exhausted(&self) -> Option<u32> {
        (self.skips_at_min >= MAX_SKIPS_AT_MIN).then_some(self.skips_at_min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_skip_halves_the_scale_down_to_the_floor() {
        let mut s = LossScale::resumed(4.0, 7);
        s.skipped();
        assert_eq!((s.scale(), s.clean_streak()), (2.0, 0));
        s.skipped();
        s.skipped();
        assert_eq!(s.scale(), MIN);
    }

    #[test]
    fn a_full_clean_streak_doubles_the_scale_up_to_the_ceiling() {
        let mut s = LossScale::resumed(MAX / 2.0, GROWTH_INTERVAL - 2);
        s.applied();
        assert_eq!(s.scale(), MAX / 2.0);
        s.applied();
        assert_eq!((s.scale(), s.clean_streak()), (MAX, 0));
        (0..2 * GROWTH_INTERVAL).for_each(|_| s.applied());
        assert_eq!(s.scale(), MAX);
    }

    #[test]
    fn only_skips_at_the_floor_count_towards_giving_up() {
        let mut s = LossScale::resumed(2.0, 0);
        s.skipped(); // 2 -> 1: this one had room to lower the scale.
        (1..MAX_SKIPS_AT_MIN).for_each(|_| s.skipped());
        assert_eq!(s.exhausted(), None);
        s.skipped();
        assert_eq!(s.exhausted(), Some(MAX_SKIPS_AT_MIN));
    }

    /// Without the reset, a long run with scattered skips would be ended.
    #[test]
    fn an_applied_update_resets_the_count_of_consecutive_skips() {
        let mut s = LossScale::resumed(MIN, 0);
        for _ in 0..3 {
            (1..MAX_SKIPS_AT_MIN).for_each(|_| s.skipped());
            assert_eq!(s.exhausted(), None);
            s.applied();
        }
        assert_eq!(s.exhausted(), None);
    }
}
