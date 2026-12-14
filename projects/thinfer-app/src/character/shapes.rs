//! The body's local shapes for people: every local change the model has,
//! under its region, with a plain title and words for its two ends, built
//! from MPFB's target names (`l-lowerarm-scale-depth-decr|incr` reads "Left
//! forearm depth", less .. more). Pickers browse them by region; the name a
//! request sets is the model's own label.

use serde::Serialize;

/// One local change.
#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Shape {
    /// The label a request sets (a body control, `-1..1`).
    pub name: String,
    /// Where on the body, for browsing ("Neck", "Nose", "Arms", ...).
    pub region: String,
    /// What it changes, in words ("Neck circumference").
    pub title: String,
    /// The negative and positive ends ("less" / "more", "lower" / "higher").
    pub less: String,
    pub more: String,
}

/// Every local change, from the body model's own list.
pub fn catalog() -> Result<Vec<Shape>, String> {
    use thinfer_models::anny::manifest as anny_manifest;
    let wheel =
        crate::download::resolve_role(&anny_manifest::MANIFEST, anny_manifest::role::WHEEL)?;
    let bytes = std::fs::read(&wheel).map_err(|e| format!("{}: {e}", wheel.display()))?;
    let changes = thinfer_models::anny::build::local_changes(&bytes).map_err(|e| e.to_string())?;
    Ok(changes
        .iter()
        .map(|c| describe(&c.region, &c.negative, &c.positive))
        .collect())
}

fn describe(region: &str, negative: &str, positive: &str) -> Shape {
    let (neg, pos): (Vec<&str>, Vec<&str>) =
        (negative.split('-').collect(), positive.split('-').collect());
    // The shared stem; the ends are where the names part.
    let stem = neg.iter().zip(&pos).take_while(|(a, b)| a == b).count();
    let (neg_end, pos_end) = (neg[stem..].join(" "), pos[stem..].join(" "));
    let mut words: Vec<String> = Vec::new();
    let mut side = "";
    let mut it = pos[..stem].iter().peekable();
    while let Some(&t) = it.next() {
        match t {
            "l" if words.is_empty() && side.is_empty() => side = "Left",
            "r" if words.is_empty() && side.is_empty() => side = "Right",
            "measure" => {}
            // "scale" names its axis next: depth, horiz(ontal), vert(ical).
            "scale" => match it.peek().map(|t| **t) {
                Some("depth") | Some("horiz") | Some("vert") => {}
                _ => words.push("size".into()),
            },
            t => words.push(word(t)),
        }
    }
    let mut title = words.join(" ");
    if !side.is_empty() {
        title = format!("{side} {title}");
    }
    let mut chars = title.chars();
    let title = chars
        .next()
        .map(|c| c.to_uppercase().collect::<String>() + chars.as_str())
        .unwrap_or_default();
    Shape {
        name: positive.to_string(),
        region: region_title(region),
        title,
        less: end(&neg_end),
        more: end(&pos_end),
    }
}

/// A name token in words.
fn word(t: &str) -> String {
    let base = t.trim_end_matches(|c: char| c.is_ascii_digit());
    let num = &t[base.len()..];
    let w = match base {
        "upperarm" => "upper arm",
        "lowerarm" => "forearm",
        "upperleg" | "upperlegs" => "thigh",
        "lowerleg" | "lowerlegs" => "calf",
        "circ" => "circumference",
        "dist" => "width",
        "horiz" => "width",
        "vert" => "height",
        "trans" => "position",
        "rot" => "turn",
        "frontchest" => "front chest",
        "napetowaist" => "nape to waist",
        "waisttohip" => "waist to hip",
        "underbust" => "under bust",
        "eyefold" => "eye fold",
        "cupidsbow" => "Cupid's bow",
        "lowerlip" => "lower lip",
        "upperlip" => "upper lip",
        "septumangle" => "septum angle",
        "ext" => "outer",
        "dorsi" => "lats",
        "vshape" => "V shape",
        b => b,
    };
    if num.is_empty() {
        w.to_string()
    } else {
        format!("{w} {num}")
    }
}

/// An end's words.
fn end(e: &str) -> String {
    match e {
        "decr" => "less",
        "incr" => "more",
        "down" => "lower",
        "up" => "higher",
        "backward" => "back",
        "in" => "in",
        "out" => "out",
        e => e,
    }
    .to_string()
}

fn region_title(r: &str) -> String {
    match r {
        "measure" => "Body measurements".into(),
        r => {
            let mut c = r.chars();
            c.next()
                .map(|f| f.to_uppercase().collect::<String>() + c.as_str())
                .unwrap_or_default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_read_as_words() {
        let s = describe(
            "arms",
            "l-lowerarm-scale-depth-decr",
            "l-lowerarm-scale-depth-incr",
        );
        assert_eq!(
            (s.title.as_str(), s.less.as_str(), s.more.as_str()),
            ("Left forearm depth", "less", "more")
        );
        let s = describe("neck", "measure-neck-circ-decr", "measure-neck-circ-incr");
        assert_eq!(s.title, "Neck circumference");
        let s = describe("eyes", "l-eye-corner1-down", "l-eye-corner1-up");
        assert_eq!(
            (s.title.as_str(), s.less.as_str(), s.more.as_str()),
            ("Left eye corner 1", "lower", "higher")
        );
        let s = describe("feet", "l-foot-scale-decr", "l-foot-scale-incr");
        assert_eq!(s.title, "Left foot size");
        let s = describe(
            "measure",
            "measure-bust-circ-decr",
            "measure-bust-circ-incr",
        );
        assert_eq!(
            (s.region.as_str(), s.title.as_str()),
            ("Body measurements", "Bust circumference")
        );
    }
}
