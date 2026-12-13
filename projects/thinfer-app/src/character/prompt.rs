//! Words to body controls and colors: a deterministic reading of a character
//! description ("a tall muscular man in his forties with short gray hair and
//! blue eyes"). Anything it does not recognize is left at Anny's defaults;
//! explicit controls always win over it.

/// What a description sets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    /// `(phenotype, value)` in Anny's `[0, 1]` scale.
    pub phenotypes: Vec<(&'static str, f64)>,
    pub skin: Option<Tone>,
    pub iris: Option<[u8; 3]>,
    pub hair: Option<Tone>,
    /// `bald`, `short`, `medium`, `long`, `ponytail`, `bun`, `buzz`, `curly`.
    pub hair_style: Option<&'static str>,
    /// How curly the description says the hair is (0 straight .. 1 tight
    /// coils), whatever its cut: "wavy shoulder-length hair".
    pub hair_curl: Option<f64>,
    /// Facial hair: `Some(false)` when the description says clean-shaven,
    /// `Some(true)` when it names a beard; `None` leaves it to photos.
    pub facial_hair: Option<bool>,
    /// Standing height asked for, meters.
    pub height_m: Option<f64>,
    /// Height relative to average: -2 very short .. 2 very tall.
    pub stature: Option<f64>,
}

/// A color the description gives: `said` when it names the color ("grey
/// hair"), else a guess from other words (ancestry) that photos override.
#[derive(Clone, Debug, PartialEq)]
pub struct Tone {
    pub rgb: [u8; 3],
    pub said: bool,
}

impl Tone {
    fn said(rgb: [u8; 3]) -> Self {
        Self { rgb, said: true }
    }

    fn guessed(rgb: [u8; 3]) -> Self {
        Self { rgb, said: false }
    }
}

/// Words that name the hair itself ("grey hair", "a bob haircut").
const HAIR_NOUNS: &[&str] = &["hair", "haired", "haircut", "hairstyle", "hairdo"];

/// "172 cm", "1.8 m", "5'9\"", "5 ft 9", "6 feet".
fn explicit_height(t: &str) -> Option<f64> {
    let num = |s: &str| s.trim().parse::<f64>().ok();
    let toks: Vec<&str> = t.split_whitespace().collect();
    for (i, w) in toks.iter().enumerate() {
        let next = toks.get(i + 1).copied().unwrap_or("");
        if let Some(cm) = w
            .strip_suffix("cm")
            .and_then(num)
            .or_else(|| (next.starts_with("cm")).then(|| num(w)).flatten())
        {
            return (100.0..=250.0).contains(&cm).then_some(cm / 100.0);
        }
        if let Some(m) = w.strip_suffix('m').and_then(num).or_else(|| {
            (next == "m" || next.starts_with("meter") || next.starts_with("metre"))
                .then(|| num(w))
                .flatten()
        }) && (1.0..=2.5).contains(&m)
        {
            return Some(m);
        }
        if let Some((ft, rest)) = w.split_once('\'') {
            let inches = num(rest.trim_end_matches(['"', '\'', ','])).unwrap_or(0.0);
            if let Some(ft) = num(ft) {
                return Some((ft * 12.0 + inches) * 0.0254);
            }
        }
        if ["ft", "feet", "foot"].contains(&next)
            && let Some(ft) = num(w)
        {
            let inches = toks.get(i + 2).and_then(|x| num(x)).unwrap_or(0.0);
            return Some((ft * 12.0 + inches) * 0.0254);
        }
    }
    None
}

/// Typical adult standing height (m) for a sex control (0 male .. 1 female)
/// and a stature offset (-2 .. 2): averages 1.77 / 1.64 m, about 6.5 cm a step.
pub fn adult_height(gender: f64, stature: f64) -> f64 {
    let avg = 1.77 + (1.64 - 1.77) * gender.clamp(0.0, 1.0);
    avg + 0.065 * stature
}

/// Anny's age calibration (`shape_calibration/*.pth`): years -> Anny age.
const AGE_YEARS: [f64; 8] = [0.0, 1.0, 4.0, 11.0, 16.0, 18.0, 64.0, 110.0];
const AGE_ANNY: [f64; 8] = [0.0, 0.05, 0.215, 0.415, 0.67, 0.77, 0.83, 1.0];

/// Years to Anny's age control (piecewise linear, clamped).
pub fn age_from_years(y: f64) -> f64 {
    let y = y.clamp(0.0, 110.0);
    let i = AGE_YEARS
        .iter()
        .position(|&a| a >= y)
        .unwrap_or(7)
        .clamp(1, 7);
    let t = (y - AGE_YEARS[i - 1]) / (AGE_YEARS[i] - AGE_YEARS[i - 1]);
    AGE_ANNY[i - 1] + t * (AGE_ANNY[i] - AGE_ANNY[i - 1])
}

const SKIN: &[(&str, [u8; 3])] = &[
    ("porcelain", [240, 210, 192]),
    ("pale", [236, 202, 182]),
    ("fair", [232, 195, 172]),
    ("light", [224, 182, 156]),
    ("olive", [184, 142, 104]),
    ("tan", [178, 128, 92]),
    ("tanned", [178, 128, 92]),
    ("medium", [198, 152, 120]),
    ("brown", [140, 95, 66]),
    ("dark", [98, 64, 44]),
    ("deep", [72, 46, 33]),
    ("ebony", [66, 42, 30]),
];

const EYES: &[(&str, [u8; 3])] = &[
    ("blue", [70, 112, 160]),
    ("green", [78, 118, 70]),
    ("hazel", [120, 96, 52]),
    ("brown", [84, 54, 34]),
    ("dark", [44, 30, 22]),
    ("black", [30, 22, 18]),
    ("gray", [118, 128, 134]),
    ("grey", [118, 128, 134]),
    ("amber", [160, 108, 40]),
];

const HAIR: &[(&str, [u8; 3])] = &[
    ("platinum", [226, 214, 186]),
    ("blonde", [206, 168, 104]),
    ("blond", [206, 168, 104]),
    ("golden", [190, 146, 70]),
    ("strawberry", [196, 122, 80]),
    ("ginger", [170, 84, 40]),
    ("red", [140, 50, 30]),
    ("auburn", [112, 46, 28]),
    ("chestnut", [96, 56, 32]),
    ("brown", [72, 48, 30]),
    ("brunette", [72, 48, 30]),
    ("black", [22, 18, 16]),
    ("gray", [150, 148, 144]),
    ("grey", [150, 148, 144]),
    ("silver", [190, 190, 192]),
    ("white", [232, 230, 224]),
    ("pink", [222, 120, 160]),
    ("blue", [60, 90, 190]),
    ("purple", [110, 60, 150]),
    ("green", [60, 140, 80]),
];

/// Hair texture words and their curl (0 straight .. 1 tight coils).
const HAIR_CURLS: &[(&str, f64)] = &[
    ("straight", 0.0),
    ("sleek", 0.0),
    ("wavy", 0.35),
    ("curly", 0.7),
    ("coily", 1.0),
    ("kinky", 1.0),
    ("afro", 1.0),
];

const HAIR_STYLES: &[(&str, &str)] = &[
    ("bald", "bald"),
    ("shaved", "buzz"),
    ("buzz", "buzz"),
    ("crew", "short"),
    ("pixie", "short"),
    // Named cuts before the bare lengths ("a short bob" is a bob).
    ("bob", "medium"),
    ("shoulder", "medium"),
    ("short", "short"),
    ("medium", "medium"),
    ("long", "long"),
    ("ponytail", "ponytail"),
    ("bun", "bun"),
    ("curly", "curly"),
    ("afro", "curly"),
];

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '-')
        .filter(|w| !w.is_empty())
        .map(|w| w.trim_matches('-').to_string())
        .collect()
}

/// The color word right before `noun` ("blue eyes", "long black hair").
fn color_before(ws: &[String], nouns: &[&str], table: &[(&str, [u8; 3])]) -> Option<[u8; 3]> {
    for (i, w) in ws.iter().enumerate() {
        if nouns.contains(&w.as_str()) {
            for back in 1..=3 {
                let Some(prev) = i.checked_sub(back).map(|j| ws[j].as_str()) else {
                    break;
                };
                if let Some((_, c)) = table.iter().find(|(n, _)| *n == prev) {
                    return Some(*c);
                }
            }
        }
    }
    None
}

pub fn read(text: &str) -> Reading {
    let ws = words(text);
    let has = |w: &str| ws.iter().any(|x| x == w);
    let any = |list: &[&str]| list.iter().any(|w| has(w));
    let names_hair = any(HAIR_NOUNS);
    let mut r = Reading::default();
    let mut set = |k: &'static str, v: f64| {
        r.phenotypes.retain(|(n, _)| *n != k);
        r.phenotypes.push((k, v));
    };

    // Sex.
    if any(&[
        "woman", "women", "female", "girl", "lady", "she", "her", "feminine",
    ]) {
        set("gender", 1.0);
    } else if any(&["man", "men", "male", "boy", "guy", "he", "his", "masculine"]) {
        set("gender", 0.0);
    }
    if any(&["androgynous"]) {
        set("gender", 0.5);
    }

    // Age: explicit years first ("35-year-old", "aged 40", "in his forties").
    let mut years: Option<f64> = None;
    for (i, w) in ws.iter().enumerate() {
        let num = w.split('-').next().and_then(|n| n.parse::<f64>().ok());
        let next = ws.get(i + 1).map(String::as_str).unwrap_or("");
        if let Some(n) = num
            && (w.contains("-year")
                || w.ends_with("yo")
                || matches!(next, "year" | "years" | "yo" | "yr"))
        {
            years = Some(n);
        }
        if w == "aged"
            && let Some(n) = ws.get(i + 1).and_then(|n| n.parse::<f64>().ok())
        {
            years = Some(n);
        }
    }
    let decades = [
        ("teens", "", 16.0),
        ("twenties", "20s", 25.0),
        ("thirties", "30s", 35.0),
        ("forties", "40s", 45.0),
        ("fifties", "50s", 55.0),
        ("sixties", "60s", 65.0),
        ("seventies", "70s", 75.0),
        ("eighties", "80s", 85.0),
    ];
    if years.is_none() {
        // "40s", or "40's" (the apostrophe splits it into "40", "s").
        let digits = |d: &str| {
            !d.is_empty()
                && (has(d)
                    || ws
                        .windows(2)
                        .any(|p| p[0] == d[..d.len() - 1] && p[1] == "s"))
        };
        years = decades
            .iter()
            .find(|(w, d, _)| has(w) || digits(d))
            .map(|(_, _, y)| *y);
    }
    if years.is_none() {
        let little = any(&["little", "small"]);
        years = if any(&["baby", "infant", "newborn"]) {
            Some(1.0)
        } else if any(&["toddler"]) {
            Some(3.0)
        } else if any(&["child", "kid", "children", "kids"]) || (little && any(&["girl", "boy"])) {
            Some(8.0)
        } else if any(&["teen", "teenage", "teenager", "adolescent"]) {
            Some(15.0)
        } else if any(&[
            "elderly",
            "old",
            "senior",
            "aged",
            "grandmother",
            "grandfather",
            "grandma",
            "grandpa",
        ]) {
            Some(72.0)
        } else if any(&["middle-aged"]) {
            Some(48.0)
        } else if any(&["young"]) {
            Some(22.0)
        } else if any(&["girl", "boy"]) {
            Some(18.0)
        } else {
            None
        };
    }
    if let Some(y) = years {
        set("age", age_from_years(y));
    }

    // Build.
    if any(&["bodybuilder", "muscled", "brawny", "ripped", "buff"]) {
        set("muscle", 1.0);
    } else if any(&["muscular", "athletic", "strong", "fit", "toned", "sporty"]) {
        set("muscle", 0.8);
    } else if any(&["frail", "weak"]) {
        set("muscle", 0.15);
    }
    if any(&["obese"]) {
        set("weight", 1.0);
    } else if any(&[
        "fat",
        "heavy",
        "heavyset",
        "overweight",
        "chubby",
        "plump",
        "stocky",
        "large",
        "big",
    ]) {
        set("weight", 0.82);
    } else if any(&["curvy", "voluptuous", "thick"]) {
        set("weight", 0.68);
    } else if any(&["skinny", "thin", "scrawny", "gaunt"]) {
        set("weight", 0.12);
    } else if any(&["slim", "slender", "lean", "petite", "lithe", "willowy"]) {
        set("weight", 0.3);
    }

    // Height: explicit ("172 cm", "1.8 m", "5'9\"") or relative to the sex's
    // average (`stature`: -2 very short .. 0 average .. 2 very tall). Solved
    // to Anny's control against the shaped body by the caller.
    let lower = text.to_lowercase();
    r.height_m = explicit_height(&lower);
    let very = has("very") || has("extremely");
    if any(&["tall", "towering", "lanky"]) {
        r.stature = Some(if very { 2.0 } else { 1.0 });
    } else if any(&["short", "petite", "small"]) && !names_hair || any(&["tiny"]) {
        r.stature = Some(if very { -2.0 } else { -1.0 });
    }

    // Morphology only when named explicitly.
    let named = [
        (
            "african",
            &["african", "nigerian", "kenyan", "ethiopian", "ghanaian"][..],
        ),
        (
            "asian",
            &[
                "asian",
                "japanese",
                "chinese",
                "korean",
                "vietnamese",
                "thai",
            ][..],
        ),
        (
            "caucasian",
            &["caucasian", "european", "scandinavian", "nordic", "irish"][..],
        ),
    ];
    // "black" / "white" name ancestry only before a person ("black woman"),
    // never a color ("black hair").
    let person = [
        "woman", "man", "person", "girl", "boy", "guy", "lady", "women", "men", "people",
    ];
    let before_person = |w: &str| {
        ws.windows(2)
            .any(|p| p[0] == w && person.contains(&p[1].as_str()))
    };
    let hits: Vec<&str> = named
        .iter()
        .filter(|(k, list)| {
            any(list)
                || (*k == "african" && before_person("black"))
                || (*k == "caucasian" && before_person("white"))
        })
        .map(|(k, _)| *k)
        .collect();
    if !hits.is_empty() {
        for k in ["african", "asian", "caucasian"] {
            set(k, if hits.contains(&k) { 1.0 } else { 0.0 });
        }
    }

    // Colors.
    r.skin = color_before(&ws, &["skin", "skinned", "complexion"], SKIN)
        .map(Tone::said)
        .or_else(|| {
            match hits.as_slice() {
                ["african"] => Some([110, 72, 50]),
                ["asian"] => Some([216, 176, 142]),
                ["caucasian"] => Some([228, 186, 162]),
                _ => None,
            }
            .map(Tone::guessed)
        });
    r.iris = color_before(&ws, &["eyes", "eyed", "eye"], EYES);
    let hair_nouns: Vec<&str> = HAIR_NOUNS.iter().copied().chain(["beard"]).collect();
    r.hair = color_before(&ws, &hair_nouns, HAIR)
        .or_else(|| {
            HAIR.iter()
                .find(|(n, _)| ["blonde", "blond", "brunette"].contains(n) && has(n))
                .map(|(_, c)| *c)
        })
        .map(Tone::said)
        // Near-black is by far the commonest hair of these ancestries.
        .or_else(|| {
            (hits == ["african"] || hits == ["asian"]).then(|| Tone::guessed([26, 20, 17]))
        });
    r.facial_hair = if lower.contains("clean shaven")
        || lower.contains("clean-shaven")
        || any(&["beardless"])
        || lower.contains("no beard")
    {
        Some(false)
    } else if any(&[
        "beard",
        "bearded",
        "goatee",
        "stubble",
        "moustache",
        "mustache",
    ]) {
        Some(true)
    } else {
        None
    };
    if has("redhead") {
        r.hair = Some(Tone::said([150, 60, 30]));
    }
    r.hair_style = HAIR_STYLES
        .iter()
        .find(|(w, _)| {
            has(w)
                && (names_hair
                    || [
                        "bald", "ponytail", "bun", "afro", "buzz", "shaved", "bob", "pixie",
                    ]
                    .contains(w))
        })
        .map(|(_, s)| *s);
    r.hair_curl = HAIR_CURLS
        .iter()
        .find(|(w, _)| has(w) && (names_hair || *w == "afro"))
        .map(|&(_, c)| c);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ph(r: &Reading, k: &str) -> Option<f64> {
        r.phenotypes.iter().find(|(n, _)| *n == k).map(|(_, v)| *v)
    }

    #[test]
    fn reads_a_typical_description() {
        let r = read("A tall muscular man in his forties with short gray hair and blue eyes");
        assert_eq!(ph(&r, "gender"), Some(0.0));
        assert_eq!(r.stature, Some(1.0));
        assert_eq!(ph(&r, "muscle"), Some(0.8));
        let a = ph(&r, "age").unwrap();
        assert!((a - age_from_years(45.0)).abs() < 1e-9);
        assert_eq!(r.hair_style, Some("short"));
        let b = read("a black woman with black hair");
        assert_eq!(ph(&b, "african"), Some(1.0));
        assert!(ph(&read("a man with black hair"), "african").is_none());
        assert_eq!(r.hair, Some(Tone::said([150, 148, 144])));
        assert_eq!(r.iris, Some([70, 112, 160]));
        // "short hair" is not a short person.
        assert!(read("a woman with short hair").stature.is_none());
        // A haircut names the hair: its color and cut are said, the
        // ancestry's usual colors only guessed.
        let c = read("an East Asian woman in her fifties with a short grey bob haircut");
        assert_eq!(c.hair, Some(Tone::said([150, 148, 144])));
        assert_eq!(c.hair_style, Some("medium"));
        // Texture is apart from the cut.
        let w = read("a young woman with dark wavy shoulder-length hair");
        assert_eq!((w.hair_style, w.hair_curl), (Some("medium"), Some(0.35)));
        assert_eq!(read("a man with straight black hair").hair_curl, Some(0.0));
        assert_eq!(read("a straight-backed man").hair_curl, None);
        assert!(c.stature.is_none());
        assert_eq!(c.skin.map(|t| t.said), Some(false));
        let d = read("an asian man");
        assert_eq!(d.hair.map(|t| t.said), Some(false));
        // Facial hair: said either way, else left to photos.
        let s = read("a Black man in his twenties with short cropped hair, clean shaven");
        assert_eq!(s.facial_hair, Some(false));
        assert_eq!(read("a man with a grey moustache").facial_hair, Some(true));
        assert_eq!(read("a man").facial_hair, None);
        assert!((read("a man, 180 cm").height_m.unwrap() - 1.8).abs() < 1e-9);
        assert!((read("she is 5'6\" tall").height_m.unwrap() - 1.6764).abs() < 1e-6);
    }

    #[test]
    fn explicit_years_and_ages() {
        assert!(
            (ph(&read("a 30-year-old woman"), "age").unwrap() - age_from_years(30.0)).abs() < 1e-9
        );
        assert!(
            (ph(&read("a man in his 40s"), "age").unwrap() - age_from_years(45.0)).abs() < 1e-9
        );
        assert!(
            (ph(&read("a woman in her 20's"), "age").unwrap() - age_from_years(25.0)).abs() < 1e-9
        );
        assert!((age_from_years(18.0) - 0.77).abs() < 1e-12);
        assert_eq!(ph(&read("a woman"), "age"), None);
    }
}
