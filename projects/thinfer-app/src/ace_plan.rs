//! ACE-Step's planning pass, constrained the way the reference's
//! `MetadataConstrainedLogitsProcessor` does it, as an llguidance grammar:
//! `<think>`, then `bpm` (30..=300), a caption (lines folded by two-space
//! indents), the song's duration (fixed to the request), a key, a language
//! and a time signature, then `</think>`.

use std::path::Path;
use std::sync::Arc;

use llguidance::api::TopLevelGrammar;
use thinfer_models::acestep::lm::{TokenRule, VOCAB, token};

use crate::text_format::{Constraint, tok_env_bytes};

/// `VALID_LANGUAGES`.
const LANGUAGES: &[&str] = &[
    "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "he", "hi",
    "hr", "ht", "hu", "id", "is", "it", "ja", "ko", "la", "lt", "ms", "ne", "nl", "no", "pa", "pl",
    "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi",
    "yue", "zh", "unknown",
];

/// The `<think>` block's grammar for a song of `seconds`. The caption's
/// terminal ends with its own line break: the lexer is greedy, and a break
/// could still continue the caption (folded lines start with two spaces), so
/// a caption ending before the break would never end.
pub fn grammar(seconds: u32) -> String {
    let langs = LANGUAGES
        .iter()
        .map(|l| format!("\"{l}\""))
        .collect::<Vec<_>>()
        .join(" | ");
    format!(
        "start: <[{think}]> \"\\nbpm: \" BPM \"\\ncaption: \" CAPTION \"duration: {seconds}\" \
         \"\\nkeyscale: \" KEY \"\\nlanguage: \" LANG \"\\ntimesignature: \" TS \"\\n\" <[{end}]>\n\
         BPM: /(3[0-9]|[4-9][0-9]|[12][0-9][0-9]|300)/\n\
         CAPTION: /[^\\n]+\\n(  [^\\n]+\\n)*/\n\
         KEY: /[A-G](#|b|♯|♭)? (major|minor)/\n\
         LANG: {langs}\n\
         TS: \"2\" | \"3\" | \"4\" | \"6\"\n",
        think = token::THINK,
        end = token::THINK_END,
    )
}

/// The planner's `tokenizer.json` without its 65k `<|audio_code_N|>`
/// entries. Text never spells a code (the codes pass works in token ids),
/// and the tokenizer library adds tokens in quadratic time: the whole file
/// takes ~15 s to load, this ~0.3 s. Codes decode to nothing.
pub fn lean_tokenizer(path: &Path) -> Result<Vec<u8>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("planner tokenizer: {e}"))?;
    let mut json: serde_json::Value =
        serde_json::from_slice(&raw).map_err(|e| format!("planner tokenizer: {e}"))?;
    if let Some(added) = json.get_mut("added_tokens").and_then(|a| a.as_array_mut()) {
        added.retain(|t| {
            !t["content"]
                .as_str()
                .is_some_and(|c| c.starts_with("<|audio_code_"))
        });
    }
    serde_json::to_vec(&json).map_err(|e| format!("planner tokenizer: {e}"))
}

/// The grammar as the planner's [`TokenRule`].
pub struct PlanRule(Constraint);

impl PlanRule {
    /// Over the planner's tokenizer ([`lean_tokenizer`]'s bytes).
    pub fn new(tokenizer_json: &[u8], seconds: u32) -> Result<Self, String> {
        let env = Arc::new(tok_env_bytes(
            tokenizer_json,
            Some(VOCAB as usize),
            &[token::IM_END],
        )?);
        Ok(Self(Constraint::new(
            TopLevelGrammar::from_lark(grammar(seconds)),
            &env,
            None,
            "the song plan's grammar did not compile",
        )?))
    }
}

impl TokenRule for PlanRule {
    fn mask(&mut self, base: u32, logits: &mut [f32]) -> Result<(), String> {
        assert_eq!(base, 0, "the plan pass scores the whole vocabulary");
        self.0.mask(logits)
    }

    fn accept(&mut self, tok: u32) -> Result<Vec<u32>, String> {
        self.0.accept(tok)
    }

    fn finished(&self) -> bool {
        self.0.finished()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use thinfer_core::tokenizer::Tokenizer;
    use thinfer_models::acestep::manifest::{MANIFEST, role};

    /// Drive `rule` to spell `text`: each step takes the longest allowed
    /// token that continues it (forced tokens consume their own text).
    /// Returns whether the whole text was spelled.
    fn spell(rule: &mut PlanRule, pieces: &[String], text: &str) -> bool {
        let mut rest = text;
        while !rest.is_empty() {
            let mut l = vec![0f32; VOCAB as usize];
            rule.mask(0, &mut l).unwrap();
            let pick = (0..pieces.len())
                .filter(|&i| {
                    l[i].is_finite() && !pieces[i].is_empty() && rest.starts_with(&pieces[i])
                })
                .max_by_key(|&i| pieces[i].len());
            let Some(t) = pick else {
                let allowed = l.iter().filter(|v| v.is_finite()).count();
                eprintln!(
                    "stuck at {:?} ({allowed} tokens allowed)",
                    &rest[..rest.len().min(40)]
                );
                return false;
            };
            rest = &rest[pieces[t].len()..];
            for f in rule.accept(t as u32).unwrap() {
                match rest.strip_prefix(pieces[f as usize].as_str()) {
                    Some(r) => rest = r,
                    None => return false,
                }
            }
        }
        true
    }

    /// A recorded reference plan spells out under the grammar, which ends
    /// with it; a plan with another duration does not. Local only: needs the
    /// planner's tokenizer cached.
    #[tokio::test(flavor = "current_thread")]
    async fn the_reference_plan_fits_the_grammar() {
        let Some(path) = MANIFEST
            .get(role::LM_TOKENIZER)
            .and_then(thinfer_native::cache::resolve)
        else {
            eprintln!("planner tokenizer not cached: skipped");
            return;
        };
        let t0 = std::time::Instant::now();
        let lean = lean_tokenizer(&path).unwrap();
        let tok = thinfer_native::tokenizer::HfTokenizer::from_bytes(&lean).unwrap();
        let mut rule = PlanRule::new(&lean, 30).unwrap();
        let load = t0.elapsed().as_secs_f64();
        assert!(load < 5.0, "lean tokenizer + grammar took {load:.1} s");
        // The lean tokenizer still spells text the same as the whole one.
        let ids = tok
            .encode("<|im_start|>user\n# Caption\npop<|im_end|>", false)
            .unwrap();
        assert_eq!(ids[0], 151_644);
        assert_eq!(*ids.last().unwrap(), token::IM_END);
        let pieces: Vec<String> = (0..VOCAB)
            .map(|i| tok.decode(&[i], false).unwrap_or_default())
            .collect();
        let plan = "<think>\nbpm: 176\ncaption: An upbeat and cheerful indie pop-rock track driven by a bright, strummed\n  acoustic guitar and a straightforward, energetic drum beat.\nduration: 30\nkeyscale: G major\nlanguage: en\ntimesignature: 4\n</think>";
        assert!(
            spell(&mut rule, &pieces, plan),
            "the reference plan refused"
        );
        assert!(rule.finished(), "the grammar ends at </think>");
        let mut rule = PlanRule::new(&lean, 45).unwrap();
        assert!(
            !spell(&mut rule, &pieces, plan),
            "duration 30 in a 45 s plan"
        );
    }
}
