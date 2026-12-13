//! The prompt text: the music description and the lyrics in the checkpoint's
//! special-token template (`encoders.py`: `_clean_caption`, `_normalize_lyrics`
//! and the assembled `text`). The template is part of the checkpoint contract:
//! even whitespace changes the generated audio, so each step below mirrors one
//! of the reference's regular expressions exactly (Python's `\s` is
//! `str.isspace`).

/// The whole prompt for a description and lyrics.
pub fn prompt_text(description: &str, lyrics: &str) -> String {
    format!(
        "<|im_start|><|caption_start|>{}<|caption_end|><|lyrics_start|>{}<|lyrics_end|><|im_end|><|audio_start|>",
        clean_caption(description),
        normalize_lyrics(lyrics)
    )
}

/// Python's `str.isspace` (what `\s` matches in a `str` pattern): Unicode
/// White_Space plus the four separator controls Rust leaves out.
fn py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// `_clean_caption`: special tags spelled out, markdown dropped, blank lines
/// collapsed.
pub fn clean_caption(caption: &str) -> String {
    let text = rewrite_special_tags(caption);
    let lines: Vec<String> = py_splitlines(&text).into_iter().map(clean_line).collect();
    let text = remove_rules(&lines.join("\n"));
    let text = text.replace("• ", "").replace("    ", "");
    collapse_newlines(&text)
}

/// `<\|([^|]*)\|>` -> `"first is rest"` (split once on whitespace), or the
/// stripped inner text.
fn rewrite_special_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find("<|") {
        let after = &rest[start + 2..];
        // `[^|]*` then `|>`: the first `|` after the opening must close it.
        match after.find('|') {
            Some(bar) if after[bar..].starts_with("|>") => {
                out.push_str(&rest[..start]);
                let inner = after[..bar].trim_matches(py_space);
                match inner.find(py_space) {
                    Some(i) => {
                        let tail = inner[i..].trim_start_matches(py_space);
                        out.push_str(&inner[..i]);
                        out.push_str(" is ");
                        out.push_str(tail);
                    }
                    None => out.push_str(inner),
                }
                rest = &after[bar + 2..];
            }
            _ => {
                // No match here: keep the `<` and scan on from the next char.
                out.push_str(&rest[..start + 1]);
                rest = &rest[start + 1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Python's `str.splitlines()`: every line boundary it knows (`\r\n` as one),
/// no empty line after a trailing boundary.
fn py_splitlines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let boundary = matches!(
            c,
            '\n' | '\r'
                | '\u{b}'
                | '\u{c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if boundary {
            out.push(&s[start..i]);
            let mut next = i + c.len_utf8();
            if c == '\r' && matches!(it.peek(), Some((_, '\n'))) {
                it.next();
                next += 1;
            }
            start = next;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// One caption line's markdown: heading marks, list bullets, bold and italic
/// markers, trailing whitespace.
fn clean_line(line: &str) -> String {
    let mut line = strip_heading(line);
    line = strip_bullet(&line, &['*', '+', '-']);
    line = strip_bullet(&line, &['*']);
    while line.contains("**") {
        let updated = unbold(&line);
        if updated == line {
            break;
        }
        line = updated;
    }
    let line = unitalic(&line);
    line.trim_end_matches(py_space).to_string()
}

/// `^\s{0,3}#{1,6}\s+` removed.
fn strip_heading(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    // Leading spaces may give back characters to let the hashes match, but
    // the hashes need whitespace after them; try every split the regex would.
    for lead in (0..=3.min(chars.len())).rev() {
        if !chars[..lead].iter().all(|&c| py_space(c)) {
            continue;
        }
        let hashes = chars[lead..].iter().take_while(|&&c| c == '#').count();
        for h in (1..=hashes.min(6)).rev() {
            let ws = chars[lead + h..]
                .iter()
                .take_while(|&&c| py_space(c))
                .count();
            if ws > 0 {
                return chars[lead + h + ws..].iter().collect();
            }
        }
    }
    line.to_string()
}

/// `^\s*[bullets]\s+` removed.
fn strip_bullet(line: &str, bullets: &[char]) -> String {
    let chars: Vec<char> = line.chars().collect();
    let lead = chars.iter().take_while(|&&c| py_space(c)).count();
    // `\s*` backtracks, but a bullet is never whitespace, so the bullet sits
    // right after the leading whitespace or nowhere.
    if lead < chars.len() && bullets.contains(&chars[lead]) {
        let ws = chars[lead + 1..]
            .iter()
            .take_while(|&&c| py_space(c))
            .count();
        if ws > 0 {
            return chars[lead + 1 + ws..].iter().collect();
        }
    }
    line.to_string()
}

/// `\*\*([^*]+)\*\*` -> `\1`, leftmost and non-overlapping.
fn unbold(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '*' && chars.get(i + 1) == Some(&'*') {
            let body = chars[i + 2..].iter().take_while(|&&c| c != '*').count();
            let end = i + 2 + body;
            if body > 0 && chars.get(end) == Some(&'*') && chars.get(end + 1) == Some(&'*') {
                out.extend(&chars[i + 2..end]);
                i = end + 2;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// `(?<!\*)\*([^*\n]+)\*(?!\*)` -> `\1`, leftmost and non-overlapping (the
/// lookbehind sees the original text, replaced spans included).
fn unitalic(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '*' && (i == 0 || chars[i - 1] != '*') {
            let body = chars[i + 1..]
                .iter()
                .take_while(|&&c| c != '*' && c != '\n')
                .count();
            let end = i + 1 + body;
            if body > 0 && chars.get(end) == Some(&'*') && chars.get(end + 1) != Some(&'*') {
                out.extend(&chars[i + 1..end]);
                i = end + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// `re.sub(r"^\s*[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)`: `^` at any
/// line start, both `\s*` greedy with backtracking (they may cross newlines),
/// `$` at the end or before a newline.
fn remove_rules(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let n = c.len();
    let rule = |ch: char| matches!(ch, '-' | '*' | '_');
    let at_end = |p: usize| p == n || c[p] == '\n';
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i <= n {
        let line_start = i == 0 || c[i - 1] == '\n';
        let mut matched = None;
        if line_start {
            let lead_max = c[i..].iter().take_while(|&&ch| py_space(ch)).count();
            'lead: for lead in (0..=lead_max).rev() {
                let r0 = i + lead;
                let runs = c[r0..].iter().take_while(|&&ch| rule(ch)).count();
                for run in (3..=runs).rev() {
                    let t0 = r0 + run;
                    let tail_max = c[t0..].iter().take_while(|&&ch| py_space(ch)).count();
                    for tail in (0..=tail_max).rev() {
                        if at_end(t0 + tail) {
                            matched = Some(t0 + tail);
                            break 'lead;
                        }
                    }
                }
            }
        }
        match matched {
            // An empty match cannot happen (3+ rule chars), so always progress.
            Some(end) => i = end,
            None => {
                if i < n {
                    out.push(c[i]);
                }
                i += 1;
            }
        }
    }
    out
}

/// `\n{2,}` -> `\n`.
fn collapse_newlines(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_nl = false;
    for ch in s.chars() {
        if ch == '\n' && prev_nl {
            continue;
        }
        prev_nl = ch == '\n';
        out.push(ch);
    }
    out
}

/// `_normalize_lyrics`: a line starting with structure tags keeps only the
/// tags, inline tags get their own lines, tags lower-cased, `[start]` first.
pub fn normalize_lyrics(lyrics: &str) -> String {
    let lines: Vec<String> = lyrics.split('\n').map(leading_tags).collect();
    let text = lines
        .join("\n")
        .replace("] ", "]\n")
        .replace(" [", "\n[")
        .replace(" ^ ", "\n");
    format!("[start]\n{}", lower_tags(&text))
}

/// `^[ \t]*((?:\[[^\]]+\][ \t]*)+)` -> the tag run stripped, or the line.
fn leading_tags(line: &str) -> String {
    let c: Vec<char> = line.chars().collect();
    let blank = |ch: char| ch == ' ' || ch == '\t';
    let start = c.iter().take_while(|&&ch| blank(ch)).count();
    let mut end = start;
    loop {
        if c.get(end) != Some(&'[') {
            break;
        }
        let body = c[end + 1..].iter().take_while(|&&ch| ch != ']').count();
        let close = end + 1 + body;
        if body == 0 || c.get(close) != Some(&']') {
            break;
        }
        end = close + 1;
        end += c[end..].iter().take_while(|&&ch| blank(ch)).count();
    }
    if end == start {
        return line.to_string();
    }
    let run: String = c[start..end].iter().collect();
    run.trim_matches(py_space).to_string()
}

/// `\[([^\]]+)\]` -> `[` + lower + `]`.
fn lower_tags(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < c.len() {
        if c[i] == '[' {
            let body = c[i + 1..].iter().take_while(|&&ch| ch != ']').count();
            let close = i + 1 + body;
            if body > 0 && c.get(close) == Some(&']') {
                out.push('[');
                let inner: String = c[i + 1..close].iter().collect();
                out.push_str(&inner.to_lowercase());
                out.push(']');
                i = close + 1;
                continue;
            }
        }
        out.push(c[i]);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Outputs of the reference functions (`encoders.py`) on edge-case inputs:
    /// headings, bullets, bold/italic, rules across blank lines, special tags,
    /// every `splitlines` boundary, Unicode whitespace, inline lyric tags.
    #[test]
    fn matches_the_reference_on_edge_cases() {
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("testdata/prompt_golden.json")).unwrap();
        assert!(cases.len() >= 20);
        for c in &cases {
            let input = c["input"].as_str().unwrap();
            let want = c["output"].as_str().unwrap();
            let got = match c["kind"].as_str().unwrap() {
                "caption" => clean_caption(input),
                "lyrics" => normalize_lyrics(input),
                _ => prompt_text(input, c["lyrics"].as_str().unwrap()),
            };
            assert_eq!(got, want, "{} input {input:?}", c["kind"]);
        }
    }
}
