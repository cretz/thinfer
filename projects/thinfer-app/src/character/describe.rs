//! Descriptions read by a text model, never by matching words: the user's
//! own words go to the model with the body's (or the clothing's) actual
//! controls as a JSON Schema, and constrained decoding holds the reply to
//! it. The result ([`BodyReading`], [`GarmentReading`]) is shown to the user
//! and editable before a character is built from it. The description and
//! the reading are job data: never logged, wiped after use.

use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use thinfer_client::wire::{BodyReading, GarmentReading};
use thinfer_core::backend::WgpuBackend;
use thinfer_core::policy::ResidencyBudget;
use thinfer_models::character::garment::{Cut, Garment};
use thinfer_models::llm::chat::ChatMessage;
use zeroize::Zeroizing;

use super::outfit::{Fabric, Pattern, Worn};
use crate::model::TextModelId;
use crate::progress::{ProgressSink, Stage};
use crate::request::TextRequest;
use crate::text_format::TextFormat;

/// Hair styles the body takes (`HairStyle::named`, and bald).
pub const HAIR_STYLES: [&str; 8] = [
    "bald", "buzz", "short", "medium", "long", "curly", "ponytail", "bun",
];
/// Garment kinds (`Cut` variants a description can ask for).
pub const GARMENT_KINDS: [&str; 6] = ["top", "bottom", "skirt", "bodysuit", "socks", "shoes"];
/// Fabric patterns.
pub const PATTERNS: [&str; 7] = [
    "plain", "denim", "knit", "leather", "satin", "stripes", "plaid",
];

/// The text model that reads descriptions unless the job names one:
/// Qwen3.6 read a test description's degrees and negations right ("not very
/// tall" -> 160 cm, "a little weight around the middle but not a big belly"
/// -> belly +0.2) where Gemma 4 missed them.
pub const MODEL: TextModelId = TextModelId::Qwen36_35bA3b;

/// Reply bounds: a reading is a few hundred tokens.
const BODY_TOKENS: u32 = 900;
const OUTFIT_TOKENS: u32 = 1200;
/// The most local shape changes one description sets.
const MAX_SHAPES: usize = 24;

const BODY_SYSTEM: &str = "You turn a description of a person into the settings of a 3D body \
model. Reply with JSON only. Understand any wording (\"carries her weight around the middle\", \
\"not a big belly\", \"slightly broad shoulders\").\n\
NULL RULE: a field the description does not talk about is null, never a middle or default \
value: no age said -> ageYears null; nothing about build -> muscle and weight null; no \
ancestry -> african, asian, caucasian all null; no skin color -> skinColor null. Photos and \
defaults fill whatever is null.\n\
Scales: gender 0 male .. 1 female. ageYears in years. heightCm only for a stated or clearly \
implied height (tall, petite) in centimeters. muscle 0 frail .. 0.5 average .. 1 bodybuilder. \
weight 0 very thin .. 0.5 average .. 1 obese. proportions 0.5 average .. 1 idealized. cupsize \
bust size 0 small .. 0.5 average .. 1 large. firmness 0 soft .. 1 firm. african, asian, \
caucasian: ancestry mix 0..1 each, only when ancestry is described. Colors are natural, \
realistic [r, g, b] 0..255, never pure primaries; for example eyes: green [95, 125, 80], blue \
[85, 120, 165], brown [90, 60, 40], hazel [125, 100, 60]; hair: auburn [125, 55, 35], blonde \
[210, 175, 120], black [25, 22, 20], grey [150, 148, 144]; skin: fair [235, 200, 180], olive \
[195, 155, 115], dark brown [110, 70, 50]. hairStyle one of bald, buzz, short, medium, long, \
curly, ponytail, bun. hairCurl 0 straight .. 1 tight coils. facialHair true for a beard or \
moustache, false for clean-shaven.\n\
bodyShape: changes to specific body parts the description talks about (belly, waist, hips, \
bottom, shoulders, neck, arms, legs), each a target name from the list below. Prefer the \
measure-* targets for sizes (shoulder width: measure-shoulder-dist-incr; waist: \
measure-waist-circ-incr; hips: measure-hips-circ-incr; bust: measure-bust-circ-incr), \
stomach-pregnant-incr for how far the belly sticks out, *-fat-* / *-muscle-* for limbs. Each \
amount is -1..1: positive moves the way the name says (incr = larger, up, out, forward), \
negative the opposite; 0.3 slight, 0.6 clear, 1 extreme. Left/right targets (l-..., r-...) \
come in pairs: set both for both sides. Only parts the description mentions.\n\
Targets: ";

const OUTFIT_SYSTEM: &str = "You turn a description of clothing into garments for a 3D \
character. Reply with JSON only: every garment the description names, in its own words (\"a \
cropped denim jacket\", \"ripped high-waisted jeans\"), as one of the kinds: top (shirts, \
sweaters, jackets, coats, dresses' upper part counts as top+skirt), bottom (trousers, jeans, \
shorts, underwear), skirt, bodysuit, socks, shoes. Set every number; the ones a kind does not \
use, set to 0.\n\
top: sleeve 0 sleeveless .. 0.3 short .. 0.55 elbow .. 1 wrist; length 0 cropped .. 0.5 waist .. \
1 hips .. 1.4 upper thigh; neck 0 crew .. 1 deep scoop. bottom: leg 0.12 briefs .. 0.35 shorts .. \
0.6 knee .. 1 ankle; ease 0 skin-tight .. 0.6 regular jeans .. 1 straight trousers .. 1.5 baggy. \
skirt: length 0.25 mini .. 0.5 knee .. 0.75 midi .. 1 ankle; flare 0 straight .. 1 full. socks / \
shoes: height 0 ankle .. 0.5 ankle boots .. 1 knee. thickness 0 thin (a tee) .. 1 heavy (a \
winter coat). color and accent (the second color of stripes or plaid, else the same) are [r, \
g, b] 0..255; when the description gives no color, the garment's usual one. pattern: plain, \
denim, knit, leather, satin, stripes, plaid. name: a few words naming the garment.";

fn number(lo: f64, hi: f64) -> Value {
    json!({"type": "number", "minimum": lo, "maximum": hi})
}

fn maybe(v: Value) -> Value {
    json!({"anyOf": [v, {"type": "null"}]})
}

fn rgb() -> Value {
    json!({"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 255}, "minItems": 3, "maxItems": 3})
}

/// The body reading's schema: every field required (null = not said),
/// shape names limited to the body data's targets (`labels`).
pub fn body_schema(labels: &[String]) -> Value {
    let mut props = serde_json::Map::new();
    props.insert("gender".into(), maybe(number(0.0, 1.0)));
    props.insert("ageYears".into(), maybe(number(1.0, 100.0)));
    props.insert("heightCm".into(), maybe(number(50.0, 230.0)));
    for k in [
        "muscle",
        "weight",
        "proportions",
        "cupsize",
        "firmness",
        "african",
        "asian",
        "caucasian",
    ] {
        props.insert(k.into(), maybe(number(0.0, 1.0)));
    }
    for k in ["skinColor", "eyeColor", "hairColor"] {
        props.insert(k.into(), maybe(rgb()));
    }
    props.insert("hairStyle".into(), maybe(json!({"enum": HAIR_STYLES})));
    props.insert("hairCurl".into(), maybe(number(0.0, 1.0)));
    props.insert("facialHair".into(), maybe(json!({"type": "boolean"})));
    props.insert(
        "bodyShape".into(),
        json!({
            "type": "array",
            "maxItems": MAX_SHAPES,
            "items": {
                "type": "object",
                "properties": {"name": {"enum": labels}, "amount": number(-1.0, 1.0)},
                "required": ["name", "amount"],
                "additionalProperties": false,
            },
        }),
    );
    let required: Vec<&String> = props.keys().collect();
    json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
}

/// Face targets: the photos shape the face, and a description's face
/// features are not worth their tokens in every reading.
const FACE_PREFIXES: [&str; 13] = [
    "head-",
    "forehead-",
    "eyebrows-",
    "eye-",
    "l-eye",
    "r-eye",
    "nose-",
    "mouth-",
    "ear",
    "l-ear",
    "r-ear",
    "chin-",
    "cheek",
];

/// The body's shape targets a description can set: no face, asymmetry or
/// expression targets.
pub fn body_targets(labels: &[String]) -> Vec<String> {
    labels
        .iter()
        .filter(|l| {
            !FACE_PREFIXES.iter().any(|p| l.starts_with(p))
                && !l.starts_with("l-cheek")
                && !l.starts_with("r-cheek")
                && !l.starts_with("asym")
                && !l.starts_with("expression")
        })
        .cloned()
        .collect()
}

/// The body system prompt: the instructions and the target names.
pub fn body_system(targets: &[String]) -> String {
    format!("{BODY_SYSTEM}{}.", targets.join(", "))
}

/// The outfit reading's schema.
pub fn outfit_schema() -> Value {
    let garment = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "maxLength": 40},
            "kind": {"enum": GARMENT_KINDS},
            "sleeve": number(0.0, 1.0),
            "length": number(0.0, 1.4),
            "neck": number(0.0, 1.0),
            "leg": number(0.0, 1.0),
            "ease": number(0.0, 1.5),
            "flare": number(0.0, 1.0),
            "height": number(0.0, 1.0),
            "thickness": number(0.0, 1.0),
            "color": rgb(),
            "accent": rgb(),
            "pattern": {"enum": PATTERNS},
        },
        "required": ["name", "kind", "sleeve", "length", "neck", "leg", "ease", "flare", "height", "thickness", "color", "accent", "pattern"],
        "additionalProperties": false,
    });
    json!({
        "type": "object",
        "properties": {"garments": {"type": "array", "minItems": 1, "maxItems": 8, "items": garment}},
        "required": ["garments"],
        "additionalProperties": false,
    })
}

/// Gathers the reply (job data: wiped on drop) while passing progress on;
/// the reply itself is not streamed to the client as text.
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
        self.reply
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push_str(delta);
    }
    fn cancelled(&self) -> bool {
        self.sink.cancelled()
    }
}

/// One constrained reply from the text model, which is gone again (its
/// memory released) when this returns.
#[allow(clippy::too_many_arguments)]
async fn ask(
    backend: &Arc<WgpuBackend>,
    model: TextModelId,
    system: &str,
    schema: Value,
    description: &str,
    max_tokens: u32,
    seed: u64,
    budget: ResidencyBudget,
    sink: &dyn ProgressSink,
) -> Result<Zeroizing<String>, String> {
    let req = TextRequest {
        model,
        messages: vec![
            ChatMessage::new("system", system),
            ChatMessage::new("user", description),
        ],
        max_tokens,
        think: false,
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        repetition_penalty: None,
        seed: Some(seed),
        budget,
        output: None,
        format: Some(TextFormat::JsonSchema { schema }),
        session: None,
        tools: Vec::new(),
        tool_choice: crate::tools::ToolChoice::Auto,
        decision: Vec::new(),
    };
    let capture = Capture {
        sink,
        reply: Mutex::new(Zeroizing::new(String::new())),
    };
    {
        let mut warm = None;
        crate::llm::run(backend, &req, &capture, &mut warm).await?;
    }
    Ok(capture
        .reply
        .into_inner()
        .unwrap_or_else(|p| p.into_inner()))
}

/// Read a body description (`labels`: the body data's shape targets).
#[allow(clippy::too_many_arguments)]
pub async fn body(
    backend: &Arc<WgpuBackend>,
    model: TextModelId,
    description: &str,
    labels: &[String],
    seed: u64,
    budget: ResidencyBudget,
    sink: &dyn ProgressSink,
) -> Result<BodyReading, String> {
    sink.note("Reading the description");
    let targets = body_targets(labels);
    let reply = ask(
        backend,
        model,
        &body_system(&targets),
        body_schema(&targets),
        description,
        BODY_TOKENS,
        seed,
        budget,
        sink,
    )
    .await?;
    let r: BodyReading = serde_json::from_str(&reply)
        .map_err(|e| format!("the text model's reading did not parse: {e}"))?;
    Ok(tidy_body(r, labels))
}

/// Read a clothing description.
pub async fn outfit(
    backend: &Arc<WgpuBackend>,
    model: TextModelId,
    description: &str,
    seed: u64,
    budget: ResidencyBudget,
    sink: &dyn ProgressSink,
) -> Result<Vec<GarmentReading>, String> {
    sink.note("Reading the clothing description");
    let reply = ask(
        backend,
        model,
        OUTFIT_SYSTEM,
        outfit_schema(),
        description,
        OUTFIT_TOKENS,
        seed,
        budget,
        sink,
    )
    .await?;
    #[derive(serde::Deserialize)]
    struct Reply {
        garments: Vec<GarmentReading>,
    }
    let r: Reply = serde_json::from_str(&reply)
        .map_err(|e| format!("the text model's reading did not parse: {e}"))?;
    Ok(r.garments)
}

/// A reading made safe to apply (a user-edited one too): values in range,
/// shape names the body has (unknown ones dropped), a known hair style.
pub fn tidy_body(mut r: BodyReading, labels: &[String]) -> BodyReading {
    let unit = |v: &mut Option<f32>| {
        if let Some(x) = v {
            *x = x.clamp(0.0, 1.0);
        }
    };
    for v in [
        &mut r.gender,
        &mut r.muscle,
        &mut r.weight,
        &mut r.proportions,
        &mut r.cupsize,
        &mut r.firmness,
        &mut r.african,
        &mut r.asian,
        &mut r.caucasian,
        &mut r.hair_curl,
    ] {
        unit(v);
    }
    r.age_years = r.age_years.map(|a| a.clamp(1.0, 100.0));
    r.height_cm = r.height_cm.map(|h| h.clamp(50.0, 230.0));
    r.hair_style = r.hair_style.filter(|s| HAIR_STYLES.contains(&s.as_str()));
    r.body_shape.retain(|c| labels.contains(&c.name));
    for c in &mut r.body_shape {
        c.amount = c.amount.clamp(-1.0, 1.0);
    }
    r.body_shape.truncate(MAX_SHAPES);
    r
}

/// A garment reading as worn: its cut from the kind's parameters, its
/// stand-off from the thickness, its fabric.
pub fn worn(g: &GarmentReading) -> Result<Worn, String> {
    let f = |v: f32, lo: f64, hi: f64| (v as f64).clamp(lo, hi);
    let cut = match g.kind.as_str() {
        "top" => Cut::Top {
            sleeve: f(g.sleeve, 0.0, 1.0),
            length: f(g.length, 0.0, 1.4),
            neck: f(g.neck, 0.0, 1.0),
        },
        "bottom" => Cut::Bottom {
            leg: f(g.leg, 0.12, 1.0),
            ease: f(g.ease, 0.0, 1.5),
        },
        "skirt" => Cut::Skirt {
            length: f(g.length, 0.25, 1.0),
            flare: f(g.flare, 0.0, 1.0),
        },
        "bodysuit" => Cut::Bodysuit,
        "socks" => Cut::Socks {
            height: f(g.height, 0.0, 1.0),
        },
        "shoes" => Cut::Shoes {
            height: f(g.height, 0.0, 1.0),
        },
        k => return Err(format!("unknown garment kind {k}")),
    };
    let pattern = match g.pattern.as_str() {
        "denim" => Pattern::Denim,
        "knit" => Pattern::Knit,
        "leather" => Pattern::Leather,
        "satin" => Pattern::Satin,
        "stripes" => Pattern::Stripes,
        "plaid" => Pattern::Plaid,
        _ => Pattern::Plain,
    };
    Ok(Worn {
        garment: Garment {
            name: g.name.chars().take(40).collect(),
            cut,
            // A tee stands ~2 mm off the skin, a winter coat ~2.5 cm.
            offset: 0.002 + 0.023 * f(g.thickness, 0.0, 1.0),
        },
        fabric: Fabric {
            color: g.color,
            accent: g.accent,
            pattern,
        },
    })
}

/// A typical adult's standing height (m) for a gender (0 male .. 1 female),
/// shifted by `stature` standard deviations.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_schema_limits_names_and_requires_every_field() {
        let labels = vec![
            "stomach-pregnant-incr".to_string(),
            "hip-scale-horiz-incr".to_string(),
        ];
        let s = body_schema(&labels);
        let req = s["required"].as_array().unwrap();
        assert!(req.iter().any(|v| v == "bodyShape") && req.iter().any(|v| v == "hairColor"));
        assert_eq!(
            s["properties"]["bodyShape"]["items"]["properties"]["name"]["enum"],
            json!(labels)
        );
        assert!(body_system(&labels).ends_with("stomach-pregnant-incr, hip-scale-horiz-incr."));
    }

    #[test]
    fn tidy_clamps_and_drops_unknown() {
        let r = BodyReading {
            weight: Some(1.7),
            hair_style: Some("mohawk".into()),
            body_shape: vec![
                thinfer_client::wire::ShapeChange {
                    name: "nope".into(),
                    amount: 0.5,
                },
                thinfer_client::wire::ShapeChange {
                    name: "stomach-pregnant-incr".into(),
                    amount: 3.0,
                },
            ],
            ..Default::default()
        };
        let t = tidy_body(r, &["stomach-pregnant-incr".to_string()]);
        assert_eq!(t.weight, Some(1.0));
        assert_eq!(t.hair_style, None);
        assert_eq!(t.body_shape.len(), 1);
        assert_eq!(t.body_shape[0].amount, 1.0);
    }

    #[test]
    fn worn_maps_kinds_and_thickness() {
        let g = GarmentReading {
            name: "blue jeans".into(),
            kind: "bottom".into(),
            sleeve: 0.0,
            length: 0.0,
            neck: 0.0,
            leg: 1.0,
            ease: 0.5,
            flare: 0.0,
            height: 0.0,
            thickness: 0.2,
            color: [40, 60, 110],
            accent: [40, 60, 110],
            pattern: "denim".into(),
        };
        let w = worn(&g).unwrap();
        assert_eq!(
            w.garment.cut,
            Cut::Bottom {
                leg: 1.0,
                ease: 0.5
            }
        );
        assert!((w.garment.offset - 0.0066).abs() < 1e-6);
        assert_eq!(w.fabric.pattern, Pattern::Denim);
        assert!(
            worn(&GarmentReading {
                kind: "cape".into(),
                ..g
            })
            .is_err()
        );
        assert!((age_from_years(18.0) - 0.77).abs() < 1e-9);
    }
}
