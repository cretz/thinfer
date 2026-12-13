//! Lyrics a text model writes for a song (the music kind's `lyrics_prompt`).
//! A grammar holds the reply to the music model's lyric format: a section tag
//! on its own line, the sung lines under it. The request and the lyrics are
//! job data: never logged, wiped after use.

use std::sync::{Arc, Mutex};

use thinfer_core::backend::WgpuBackend;
use thinfer_core::policy::ResidencyBudget;
use thinfer_models::llm::chat::ChatMessage;
use zeroize::Zeroizing;

use crate::model::TextModelId;
use crate::progress::{ProgressSink, Stage};
use crate::request::TextRequest;
use crate::text_format::TextFormat;

/// The section tags the music model was trained on.
pub const SECTIONS: [&str; 5] = ["intro", "verse", "chorus", "bridge", "outro"];

/// The longest sung line, in characters.
const LINE_CHARS: usize = 80;

/// Roughly how long a sung line lasts: sizes the request to the song.
const SECONDS_PER_LINE: f32 = 3.5;

/// The fewest sung lines asked for.
const MIN_LINES: u32 = 4;

/// Upper bound on the reply (a long song's lyrics run ~800 tokens).
const MAX_TOKENS: u32 = 1500;

const SYSTEM: &str = "You are a hit songwriter. Reply with the lyrics only. \
Each section starts with a tag on its own line, one of [intro], [verse], \
[chorus], [bridge], [outro], and the sung lines follow it, one per line. No \
title, no notes, no stage directions.\n\
Craft: use the names, places and details the user gives, and invent vivid \
specific ones (a moment, an object, a line someone says) instead of general \
statements. Each verse moves the story forward and lands on a payoff line \
(a punchline when the song is funny). The chorus is a short, memorable hook \
built on one phrase, and it comes back with the same words each time. Lines \
are short and singable, rhyme cleanly (no forced rhymes) and scan to the \
genre and tempo described; match the style's vocal conventions (call and \
response, \"ooh\" and \"doo-wop\" backing lines, ad-libs) when the genre \
has them. Fit the length asked for: structure the song as verse, chorus, \
verse, chorus, then a bridge and a final chorus when there is room. Keep it \
original: no lines from existing songs.";

/// The reply grammar (llguidance Lark): one or more sections, each a tag line
/// and at least one sung line. The last line needs no newline (the reply may
/// end on it), and a line holds no format characters (zero-width spaces,
/// BOMs): a model barred from ending pads with them.
pub fn grammar() -> String {
    let tags = SECTIONS
        .iter()
        .map(|s| format!("\"[{s}]\""))
        .collect::<Vec<_>>()
        .join(" | ");
    let rest = LINE_CHARS - 1;
    format!(
        "start: section (\"\\n\"+ section)* \"\\n\"?\n\
         section: TAG (\"\\n\" LINE)+\n\
         TAG: {tags}\n\
         LINE: /[^\\[\\]\\n\\r\\p{{Cf}} ][^\\[\\]\\n\\r\\p{{Cf}}]{{0,{rest}}}/\n"
    )
}

/// Unicode format characters (category Cf) that turn up in model output.
fn is_format_char(c: char) -> bool {
    matches!(
        c,
        '\u{00AD}' | '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2064}' | '\u{FEFF}'
    )
}

/// The reply as lyrics: lines trimmed, blank lines and a line cut off by the
/// token limit dropped, a trailing tag with no lines under it dropped.
///
/// `complete`: the reply ended on its own (else its last line may be cut).
pub fn tidy(reply: &str, complete: bool) -> Result<Zeroizing<String>, String> {
    // Format characters (zero-width spaces, BOMs) are never sung.
    let clean: Zeroizing<String> =
        Zeroizing::new(reply.chars().filter(|c| !is_format_char(*c)).collect());
    let whole = match clean.rfind('\n') {
        Some(end) if !complete => &clean[..end],
        _ => clean.as_str(),
    };
    let mut lines: Vec<&str> = whole
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    while lines.last().is_some_and(|l| l.starts_with('[')) {
        lines.pop();
    }
    if !lines.iter().any(|l| !l.starts_with('[')) {
        return Err("the text model wrote no lyrics".into());
    }
    Ok(Zeroizing::new(lines.join("\n")))
}

/// Gathers the reply while passing progress (and the reply) through.
struct Capture<'a> {
    sink: &'a dyn ProgressSink,
    reply: Mutex<Zeroizing<String>>,
}

impl ProgressSink for Capture<'_> {
    fn stage(&self, stage: Stage) {
        self.sink.stage(stage);
    }
    fn note(&self, msg: &str) {
        self.sink.note(msg);
    }
    fn text(&self, delta: &str) {
        self.reply.lock().unwrap().push_str(delta);
        self.sink.text(delta);
    }
    fn cancelled(&self) -> bool {
        self.sink.cancelled()
    }
}

/// What to write, for one song.
pub struct Ask<'a> {
    pub model: TextModelId,
    /// The music's style.
    pub description: &'a str,
    /// What the song should say.
    pub prompt: &'a str,
    /// The longest the song may run (sizes the lyrics).
    pub seconds: f32,
    pub seed: u64,
    pub budget: ResidencyBudget,
}

/// Write lyrics with the text model, which is gone again (its memory
/// released) when this returns.
pub async fn write(
    backend: &Arc<WgpuBackend>,
    ask: &Ask<'_>,
    sink: &dyn ProgressSink,
) -> Result<Zeroizing<String>, String> {
    sink.note("Writing lyrics");
    let lines = ((ask.seconds / SECONDS_PER_LINE).round() as u32).max(MIN_LINES);
    let user = Zeroizing::new(format!(
        "The music: {}\nThe song: {}\nLength: about {lines} sung lines in all.",
        ask.description, ask.prompt
    ));
    let req = TextRequest {
        model: ask.model,
        messages: vec![
            ChatMessage::new("system", SYSTEM),
            ChatMessage::new("user", user.as_str()),
        ],
        max_tokens: MAX_TOKENS,
        think: false,
        temperature: None,
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        repetition_penalty: None,
        seed: Some(ask.seed),
        budget: ask.budget,
        output: None,
        format: Some(TextFormat::Lark { grammar: grammar() }),
        session: None,
        tools: Vec::new(),
        tool_choice: crate::tools::ToolChoice::Auto,
        decision: Vec::new(),
    };
    let capture = Capture {
        sink,
        reply: Mutex::new(Zeroizing::new(String::new())),
    };
    // A model of this job only: it goes (end of block) before the music
    // model loads.
    let summary = {
        let mut warm = None;
        crate::llm::run(backend, &req, &capture, &mut warm).await?
    };
    // Ends the streamed lyrics (the song's progress follows).
    sink.text("\n");
    let reply = capture.reply.into_inner().unwrap();
    let complete = summary
        .text
        .as_ref()
        .is_none_or(|t| t.generated_tokens < MAX_TOKENS);
    tidy(&reply, complete)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tidy_drops_blank_lines_cut_lines_and_bare_tags() {
        let reply = "[verse]\n  Sally counts on her toes \n\n[chorus]\nNine times seven\n[bridge]\nhalf a li";
        assert_eq!(
            tidy(reply, false).unwrap().as_str(),
            "[verse]\nSally counts on her toes\n[chorus]\nNine times seven"
        );
    }

    #[test]
    fn tidy_rejects_tags_alone() {
        assert!(tidy("[verse]\n[chorus]\n", true).is_err());
    }

    #[test]
    fn tidy_keeps_a_finished_last_line_and_drops_format_chars() {
        let reply = "[verse]\nOne\u{200B} two\n[outro]\nWe love you still.\u{FEFF}\u{200B}";
        assert_eq!(
            tidy(reply, true).unwrap().as_str(),
            "[verse]\nOne two\n[outro]\nWe love you still."
        );
    }

    #[test]
    fn grammar_names_every_section() {
        let g = grammar();
        for s in SECTIONS {
            assert!(g.contains(&format!("\"[{s}]\"")), "{g}");
        }
        assert!(g.contains("{0,79}"), "{g}");
        assert!(g.contains("\\p{Cf}"), "{g}");
    }
}
