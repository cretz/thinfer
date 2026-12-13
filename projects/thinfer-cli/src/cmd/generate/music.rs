//! `thinfer generate music`: a song from a description and lyrics, to a
//! stereo WAV or M4A. Thin clap adapter over `thinfer_app::music::MusicRequest`.

use std::path::PathBuf;

use clap::Args;
use thinfer_app::config::ResidencyBudget;
use thinfer_app::model::{
    MUSIC_DEFAULT_RAM, MUSIC_DEFAULT_VRAM, MusicModelId, SongFormat, TextModelId,
};
use thinfer_app::music::{MusicRequest, Span};
use thinfer_app::request::VideoInput;
use thinfer_app::wire::{JobSpec, MusicSpec};
use thinfer_app::{JobRequest, parse_budget};

#[derive(Args)]
#[command(group(clap::ArgGroup::new("lyrics_source").required(true)))]
pub struct GenerateMusic {
    #[arg(long, default_value_t = MusicModelId::DEFAULT, value_enum)]
    pub model: MusicModelId,
    /// The music: genre, mood, tempo, key, vocals, instruments, arrangement.
    #[arg(long)]
    pub description: String,
    /// What is sung, section tags on their own lines (`[verse]`,
    /// `[chorus]`); `[instrumental]` alone makes an instrumental.
    #[arg(long, group = "lyrics_source")]
    pub lyrics: Option<String>,
    /// Read the lyrics from a text file.
    #[arg(long, group = "lyrics_source")]
    pub lyrics_file: Option<PathBuf>,
    /// Instead of lyrics: what the song should say ("comical, my daughter is
    /// bad at 4th-grade math"). A text model writes tagged lyrics, printed
    /// before the song is made.
    #[arg(long, group = "lyrics_source")]
    pub lyrics_prompt: Option<String>,
    /// The text model that writes them.
    #[arg(long, default_value_t = TextModelId::DEFAULT, value_enum)]
    pub lyrics_model: TextModelId,
    /// The longest the song may run (default 60; it may end sooner).
    #[arg(long)]
    pub seconds: Option<f32>,
    #[arg(long)]
    pub seed: Option<u64>,
    /// Flow-matching steps (default per model: minimax-music3 30 per
    /// window, the ACE-Step models 8).
    #[arg(long)]
    pub steps: Option<u32>,
    /// Flow-matching guidance (minimax-music3 only; default 1.7).
    #[arg(long)]
    pub guidance: Option<f32>,
    /// A recording (wav, flac, mp3, m4a, ogg) whose sound the song takes
    /// after: timbre, mix and performance, not its notes
    /// (the ACE-Step models only).
    #[arg(long)]
    pub reference_audio: Option<PathBuf>,
    /// A song to cover (its melody and structure, restyled by the
    /// description and lyrics) or, with --repaint-start / --repaint-end, to
    /// partly regenerate (the ACE-Step models only).
    #[arg(long)]
    pub source_audio: Option<PathBuf>,
    /// Repaint the source from this second (default 0; negative adds
    /// silence before the song to fill).
    #[arg(long, allow_hyphen_values = true)]
    pub repaint_start: Option<f32>,
    /// Repaint the source up to this second (default its end; past the end
    /// extends the song).
    #[arg(long)]
    pub repaint_end: Option<f32>,
    /// ACE-Step: skip the planning LM (its metadata, fuller
    /// caption and 5 Hz codes); faster, the song less structured.
    #[arg(long, default_value_t = false)]
    pub no_plan: bool,
    /// ACE-Step with a plan: keep the description as written for
    /// the song instead of the planner's rewrite (its bpm, key, structure and
    /// codes still apply).
    #[arg(long, default_value_t = false)]
    pub keep_caption: bool,
    /// The song's file: wav (lossless) or m4a (AAC 256 kbps). Default: from
    /// the output's extension (`.m4a`), else wav.
    #[arg(long, value_enum)]
    pub format: Option<SongFormat>,
    /// Output path (.wav or .m4a).
    #[arg(long)]
    pub output: PathBuf,
    #[arg(long)]
    pub ram_budget: Option<String>,
    #[arg(long)]
    pub vram_budget: Option<String>,
    #[arg(long, default_value_t = false)]
    pub download_as_needed: bool,
    #[command(flatten)]
    pub remote: super::RemoteArgs,
}

pub async fn run_music(args: GenerateMusic) -> Result<(), String> {
    let format =
        args.format
            .unwrap_or_else(|| match args.output.extension().and_then(|e| e.to_str()) {
                Some(e) if e.eq_ignore_ascii_case("m4a") => SongFormat::M4a,
                _ => SongFormat::Wav,
            });
    let lyrics = match (&args.lyrics, &args.lyrics_file) {
        (Some(l), _) => l.clone(),
        (None, Some(p)) => {
            std::fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display()))?
        }
        // Written from --lyrics-prompt.
        (None, None) => String::new(),
    };
    let plan = args.no_plan.then_some(false);
    let keep_caption = args.keep_caption.then_some(true);
    if args.remote.remote.is_some() {
        let spec = JobSpec::Music(MusicSpec {
            model: Some(args.model),
            description: args.description,
            lyrics,
            lyrics_prompt: args.lyrics_prompt,
            lyrics_model: Some(args.lyrics_model),
            seconds: args.seconds,
            seed: args.seed,
            steps: args.steps,
            guidance: args.guidance,
            reference_audio: args
                .reference_audio
                .as_deref()
                .map(super::video::base64_file)
                .transpose()?,
            // The remote executor moves a large recording to an upload.
            reference_audio_upload: None,
            plan,
            keep_caption,
            source_audio: args
                .source_audio
                .as_deref()
                .map(super::video::base64_file)
                .transpose()?,
            source_audio_upload: None,
            repaint_start: args.repaint_start,
            repaint_end: args.repaint_end,
            format: Some(format),
        });
        return super::run_remote(&args.remote, spec, args.output)
            .await
            .map(drop);
    }
    let ram = parse_budget(
        "--ram-budget",
        Some(args.ram_budget.as_deref().unwrap_or(MUSIC_DEFAULT_RAM)),
    )?;
    let vram = parse_budget(
        "--vram-budget",
        Some(args.vram_budget.as_deref().unwrap_or(MUSIC_DEFAULT_VRAM)),
    )?;
    let read = |p: &std::path::Path| {
        std::fs::read(p)
            .map(VideoInput::Ram)
            .map_err(|e| format!("read {}: {e}", p.display()))
    };
    let repaint = (args.repaint_start.is_some() || args.repaint_end.is_some()).then_some(Span {
        start: args.repaint_start.unwrap_or(0.0),
        end: args.repaint_end,
    });
    let req = MusicRequest::new(
        Some(args.model),
        args.description,
        lyrics,
        args.lyrics_prompt,
        Some(args.lyrics_model),
        args.seconds,
        args.seed,
        args.steps,
        args.guidance,
        args.reference_audio.as_deref().map(read).transpose()?,
        args.source_audio.as_deref().map(read).transpose()?,
        repaint,
        plan,
        keep_caption,
        Some(format),
        ResidencyBudget {
            ram_bytes: ram,
            vram_bytes: vram,
        },
        args.output,
    );
    req.validate()?;
    let files = req.required_files();
    super::run_job(
        JobRequest::Music(req),
        &files,
        args.download_as_needed,
        ram,
        vram,
    )
    .await
    .map(drop)
}
