//! MiniMax-H3 / FastH3 clip size in packed DiT rows: what decides whether a
//! clip fits a server's limit (`wire::VideoInfo::max_rows`). The engine packs
//! text, reference pictures and audio, the target audio and the target video
//! into one sequence; a parity test in the engine keeps this count in step
//! with what it runs.

/// Clip lengths lie on the `17n + 5` frame grid (a request snaps up to it).
pub const FRAMES_PER_CHUNK: usize = 17;
pub const FRAME_OFFSET: usize = 5;
/// Latent frames per chunk of [`FRAMES_PER_CHUNK`] frames (plus 2 for the
/// offset).
const LATENTS_PER_CHUNK: usize = 5;
/// Fixed frame rate.
pub const FPS: usize = 24;
/// One video or picture row per this many pixels on each axis (16x VAE, 2x2
/// patches). Sizes are multiples of it.
pub const PIXELS_PER_ROW: usize = 32;
/// Audio: latents per second, each two (stereo) rows.
pub const AUDIO_LATENTS_PER_SECOND: usize = 40;
const AUDIO_CHANNELS: usize = 2;
/// Prompt tokens of a picture's `<Picture N>: ` label (N below 10) and its
/// vision start and end tokens.
pub const PICTURE_TEXT_TOKENS: usize = 6 + 2;
/// Prompt tokens of an audio clip's `<Audio N>: ` label.
pub const AUDIO_TEXT_TOKENS: usize = 5;

/// One clip's request, as the size of its parts.
#[derive(Clone, Copy, Debug)]
pub struct Clip<'a> {
    /// Output size in pixels (multiples of [`PIXELS_PER_ROW`]).
    pub width: usize,
    pub height: usize,
    /// Requested frames (snapped up to the `17n + 5` grid, as the engine does).
    pub frames: usize,
    /// Each picture's size as prepared, `(width, height)`: a pinned first
    /// frame (the output size) first, then the reference images.
    pub pictures: &'a [(usize, usize)],
    /// Each reference audio clip's length in seconds (cut to the clip's).
    pub audio_seconds: &'a [f64],
    /// Tokens of the prompt text alone (labels and pictures are counted here).
    pub prompt_tokens: usize,
}

/// `frames` snapped up to the `17n + 5` grid.
pub fn snap_frames(frames: usize) -> usize {
    let frames = frames.max(1);
    frames + (FRAMES_PER_CHUNK + FRAME_OFFSET - frames % FRAMES_PER_CHUNK) % FRAMES_PER_CHUNK
}

/// Rows of a `width` x `height` picture or video frame.
pub fn frame_rows(width: usize, height: usize) -> usize {
    (width / PIXELS_PER_ROW) * (height / PIXELS_PER_ROW)
}

/// The packed rows of `clip`. It fits a server when this is at most the
/// model's `VideoInfo::max_rows`.
pub fn packed_rows(clip: &Clip<'_>) -> usize {
    let frames = snap_frames(clip.frames);
    let latent_frames = (frames - FRAME_OFFSET) / FRAMES_PER_CHUNK * LATENTS_PER_CHUNK + 2;
    let seconds = frames as f64 / FPS as f64;
    let audio_latents = round_half_even(seconds * AUDIO_LATENTS_PER_SECOND as f64);
    // Each picture: its label and tokens in the prompt, and as many
    // conditioning rows.
    let pictures: usize = clip
        .pictures
        .iter()
        .map(|&(w, h)| PICTURE_TEXT_TOKENS + 2 * frame_rows(w, h))
        .sum();
    let audio_refs: usize = clip
        .audio_seconds
        .iter()
        .map(|&s| {
            let latents = (s.min(seconds).max(0.0) * AUDIO_LATENTS_PER_SECOND as f64).ceil();
            AUDIO_TEXT_TOKENS + latents as usize * AUDIO_CHANNELS
        })
        .sum();
    clip.prompt_tokens
        + pictures
        + audio_refs
        + latent_frames * frame_rows(clip.width, clip.height)
        + audio_latents * AUDIO_CHANNELS
}

/// Python's `round` (half to even), as the engine sizes the audio with it.
fn round_half_even(x: f64) -> usize {
    let r = x.round();
    let r = if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    };
    r as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_snap_up_to_the_grid() {
        assert_eq!(snap_frames(1), 5);
        assert_eq!(snap_frames(5), 5);
        assert_eq!(snap_frames(6), 22);
        assert_eq!(snap_frames(121), 124);
        assert_eq!(snap_frames(243), 243);
    }

    #[test]
    fn audio_rounds_half_to_even() {
        assert_eq!(round_half_even(2.5), 2);
        assert_eq!(round_half_even(3.5), 4);
        assert_eq!(round_half_even(2.4), 2);
    }

    #[test]
    fn rows_add_up_by_part() {
        let base = Clip {
            width: 832,
            height: 480,
            frames: 121,
            pictures: &[],
            audio_seconds: &[],
            prompt_tokens: 100,
        };
        // 124 frames: 37 latent frames of 26 x 15 rows, 207 audio latents.
        assert_eq!(packed_rows(&base), 100 + 37 * 390 + 207 * 2);
        let with = Clip {
            pictures: &[(832, 480), (512, 512)],
            audio_seconds: &[2.0, 60.0],
            ..base
        };
        let pics = (8 + 2 * 390) + (8 + 2 * 256);
        let audio = (5 + 80 * 2) + (5 + 207 * 2);
        assert_eq!(packed_rows(&with), packed_rows(&base) + pics + audio);
    }
}
