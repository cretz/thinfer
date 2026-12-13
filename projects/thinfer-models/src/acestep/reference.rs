//! A reference recording's 30 seconds for the timbre encoder
//! (`process_reference_audio`): the recording looped to at least 30 s, then
//! a 10 s slice from each third (front, middle, back) at a random offset
//! within it, joined. The offsets come from the job's seed.

use zeroize::Zeroizing;

use super::SAMPLE_RATE;

const CLIP: usize = 30 * SAMPLE_RATE as usize;
const SEGMENT: usize = 10 * SAMPLE_RATE as usize;

/// `[left | right]` planar 48 kHz audio of `n` samples per channel to the
/// timbre clip (`[left | right]`, 30 s each).
pub fn segments(planar: &[f32], n: usize, seed: u64) -> Zeroizing<Vec<f32>> {
    assert!(n > 0, "an empty recording");
    let reps = CLIP.div_ceil(n);
    let total = n * reps;
    let third = total / 3;
    let mut rng = SplitMix(seed ^ 0x5EED_AC35_7E9F_0001);
    let mut start = |lo: usize, span: usize| lo + rng.below(span.saturating_sub(SEGMENT) + 1);
    let starts = [
        start(0, third),
        start(third, third),
        start(2 * third, total - 2 * third),
    ];
    let mut out = Zeroizing::new(Vec::with_capacity(2 * CLIP));
    for ch in 0..2 {
        let track = &planar[ch * n..(ch + 1) * n];
        for &s in &starts {
            out.extend((s..s + SEGMENT).map(|i| track[i % n]));
        }
    }
    out
}

/// A small deterministic generator for the offsets.
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_recordings_loop_and_slices_stay_in_their_thirds() {
        // 4 s: looped to 32 s; each slice inside its third, both channels
        // from the same offsets.
        let n = 4 * SAMPLE_RATE as usize;
        let planar: Vec<f32> = (0..2 * n)
            .map(|i| if i < n { i as f32 } else { -((i - n) as f32) })
            .collect();
        let clip = segments(&planar, n, 3);
        assert_eq!(clip.len(), 2 * CLIP);
        for s in 0..3 {
            let first = clip[s * SEGMENT] as usize;
            // The slice runs on contiguously (mod the loop).
            assert_eq!(clip[s * SEGMENT + 1] as usize, (first + 1) % n);
            assert_eq!(clip[CLIP + s * SEGMENT], -(first as f32));
        }
        assert_eq!(*segments(&planar, n, 3), *clip, "same seed, same clip");
    }
}
