//! The conditioning prompts (`constants.py` `SFT_GEN_PROMPT`,
//! `prompt_utils._format_lyrics`): the caption with the DiT instruction and
//! the song's metadata, and the lyrics with their language. The tokenizer
//! appends its own `<|endoftext|>` to each.

/// `DEFAULT_DIT_INSTRUCTION` (`TASK_INSTRUCTIONS["text2music"]`).
pub const DIT_INSTRUCTION: &str = "Fill the audio semantic mask based on the given conditions:";
/// `TASK_INSTRUCTIONS["cover"]`: the DiT's task when the planner's codes
/// shape the song; also the planner's own instruction
/// (`DEFAULT_LM_INSTRUCTION`).
pub const COVER_INSTRUCTION: &str = "Generate audio semantic tokens based on the given conditions:";
/// `TASK_INSTRUCTIONS["repaint"]`: regenerate a span of a source song.
pub const REPAINT_INSTRUCTION: &str = "Repaint the mask area based on the given conditions:";
/// Caption tokens kept (`max_length`).
pub const CAPTION_TOKENS: usize = 256;
/// Lyric tokens kept.
pub const LYRIC_TOKENS: usize = 2048;
/// The language when none is given.
pub const UNKNOWN_LANGUAGE: &str = "unknown";

/// The song's metadata; `None` reads "N/A" (the model decides).
#[derive(Clone, Debug, Default)]
pub struct Metas {
    pub bpm: Option<u32>,
    pub timesignature: Option<String>,
    pub keyscale: Option<String>,
    /// Whole seconds.
    pub seconds: u32,
}

impl Metas {
    pub fn text(&self) -> String {
        let na = |v: Option<String>| v.unwrap_or_else(|| "N/A".into());
        format!(
            "- bpm: {}\n- timesignature: {}\n- keyscale: {}\n- duration: {} seconds\n",
            na(self.bpm.map(|b| b.to_string())),
            na(self.timesignature.clone()),
            na(self.keyscale.clone()),
            self.seconds,
        )
    }
}

/// The caption encoder's input (`instruction`: [`DIT_INSTRUCTION`], or
/// [`COVER_INSTRUCTION`] over the planner's codes).
pub fn caption_prompt(instruction: &str, caption: &str, metas: &Metas) -> String {
    format!(
        "# Instruction\n{instruction}\n\n# Caption\n{caption}\n\n# Metas\n{}<|endoftext|>\n",
        metas.text()
    )
}

/// The planner's system turn (Qwen chat template).
fn plan_system() -> String {
    format!("<|im_start|>system\n# Instruction\n{COVER_INSTRUCTION}\n\n<|im_end|>\n")
}

/// The planner's first pass: the user's caption and lyrics, the assistant's
/// turn open for its `<think>` metadata.
pub fn plan_prompt(caption: &str, lyrics: &str) -> String {
    format!(
        "{}<|im_start|>user\n# Caption\n{caption}\n\n# Lyric\n{lyrics}\n<|im_end|>\n<|im_start|>assistant\n",
        plan_system()
    )
}

/// The second pass: the first with its `think` block (`<think>` through
/// `</think>`) written, the codes next.
pub fn codes_prompt(caption: &str, lyrics: &str, think: &str) -> String {
    format!("{}{think}\n\n", plan_prompt(caption, lyrics))
}

/// The codes pass's unconditional prompt (`NO USER INPUT`, empty thinking).
pub fn codes_uncond() -> String {
    format!(
        "{}<|im_start|>user\nNO USER INPUT<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        plan_system()
    )
}

/// What the planner's `think` block says.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub bpm: Option<u32>,
    /// Unfolded to one line (`postprocess_caption`).
    pub caption: Option<String>,
    pub keyscale: Option<String>,
    pub language: Option<String>,
    pub timesignature: Option<String>,
}

impl Plan {
    /// Parse `field: value` lines; a value continues on lines indented by
    /// two spaces.
    pub fn parse(think: &str) -> Self {
        let body = think
            .trim()
            .trim_start_matches("<think>")
            .trim_end_matches("</think>");
        let mut fields: Vec<(String, String)> = Vec::new();
        for line in body.lines() {
            match line.split_once(": ") {
                Some((k, v)) if !line.starts_with(' ') && !k.contains(' ') => {
                    fields.push((k.to_string(), v.trim().to_string()));
                }
                _ => {
                    if let Some((_, v)) = fields.last_mut()
                        && !line.trim().is_empty()
                    {
                        v.push(' ');
                        v.push_str(line.trim());
                    }
                }
            }
        }
        let get = |k: &str| {
            fields
                .iter()
                .find(|(f, _)| f == k)
                .map(|(_, v)| v.clone())
                .filter(|v| !v.is_empty())
        };
        Self {
            bpm: get("bpm").and_then(|v| v.parse().ok()),
            caption: get("caption"),
            keyscale: get("keyscale"),
            language: get("language"),
            timesignature: get("timesignature"),
        }
    }

    /// The DiT's metadata from this plan.
    pub fn metas(&self, seconds: u32) -> Metas {
        Metas {
            bpm: self.bpm,
            timesignature: self.timesignature.clone(),
            keyscale: self.keyscale.clone(),
            seconds,
        }
    }
}

/// The lyrics' token source.
pub fn lyrics_prompt(lyrics: &str, language: &str) -> String {
    format!("# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_match_the_reference_text() {
        let m = Metas {
            seconds: 30,
            ..Metas::default()
        };
        assert_eq!(
            caption_prompt(DIT_INSTRUCTION, "indie pop", &m),
            "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n\
             # Caption\nindie pop\n\n# Metas\n- bpm: N/A\n- timesignature: N/A\n\
             - keyscale: N/A\n- duration: 30 seconds\n<|endoftext|>\n"
        );
        assert_eq!(
            lyrics_prompt("[verse]\nla", UNKNOWN_LANGUAGE),
            "# Languages\nunknown\n\n# Lyric\n[verse]\nla<|endoftext|>"
        );
    }

    /// The reference's planner turns (`lm_calls.json` of a recorded run).
    #[test]
    fn planner_prompts_match_the_reference_text() {
        let sys = "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n<|im_end|>\n";
        assert_eq!(
            plan_prompt("pop", "[verse]\nla"),
            format!(
                "{sys}<|im_start|>user\n# Caption\npop\n\n# Lyric\n[verse]\nla\n<|im_end|>\n<|im_start|>assistant\n"
            )
        );
        assert_eq!(
            codes_uncond(),
            format!(
                "{sys}<|im_start|>user\nNO USER INPUT<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        );
        assert!(codes_prompt("pop", "la", "<think>\nbpm: 90\n</think>").ends_with("</think>\n\n"));
    }

    #[test]
    fn plans_parse_folded_captions() {
        let think = "<think>\nbpm: 176\ncaption: An upbeat track driven by a bright,\n  strummed guitar.\n  Feel-good.\nduration: 30\nkeyscale: G major\nlanguage: en\ntimesignature: 4\n</think>";
        let p = Plan::parse(think);
        assert_eq!(p.bpm, Some(176));
        assert_eq!(
            p.caption.as_deref(),
            Some("An upbeat track driven by a bright, strummed guitar. Feel-good.")
        );
        assert_eq!(p.keyscale.as_deref(), Some("G major"));
        assert_eq!(p.timesignature.as_deref(), Some("4"));
        let m = p.metas(30);
        assert_eq!(
            m.text(),
            "- bpm: 176\n- timesignature: 4\n- keyscale: G major\n- duration: 30 seconds\n"
        );
    }
}
