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
pub const HAIR_STYLES: [&str; 11] = [
    "bald",
    "buzz",
    "short",
    "medium",
    "long",
    "curly",
    "ponytail",
    "high ponytail",
    "bun",
    "high bun",
    "two buns",
];
/// Garment kinds (`Cut` variants a description can ask for).
pub const GARMENT_KINDS: [&str; 10] = [
    "top", "bottom", "skirt", "dress", "bodysuit", "leotard", "overalls", "bra", "socks", "shoes",
];
/// Fabric patterns.
pub const PATTERNS: [&str; 12] = [
    "plain", "denim", "knit", "leather", "satin", "spandex", "stripes", "plaid", "floral", "fur",
    "fishnet", "lace",
];

/// The text model that reads descriptions unless the job names one:
/// Qwen3.6 read a test description's degrees and negations right ("not very
/// tall" -> 160 cm, "a little weight around the middle but not a big belly"
/// -> belly +0.2) where Gemma 4 missed them.
pub const MODEL: TextModelId = TextModelId::Qwen36_35bA3b;

/// Reply bounds: a reading is a few hundred tokens.
const BODY_TOKENS: u32 = 900;
const TOUCH_TOKENS: u32 = 900;
/// The most touches a pair's reading holds.
const MAX_TOUCHES: usize = 8;
const OUTFIT_TOKENS: u32 = 1200;
/// The most a body-shape amount reaches. Past 1 (MakeHuman's own extreme)
/// a target is extrapolated: an exaggerated, caricatured part, only when
/// the description asks for one (or the user edits it so).
pub const EXAGGERATED: f64 = 2.0;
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
curly, ponytail, high ponytail, bun, high bun, two buns (space buns, two puffs, pigtail buns). hairCurl 0 straight .. 0.25 wavy .. 0.5 curly .. 1 tight coils. facialHair true for a beard or \
moustache, false for clean-shaven. hairBehindEars true when the hair is tucked behind the ears \
or the ears are a feature the description names (pointed elf ears), else null.\n\
bodyShape: changes to specific body parts the description talks about (belly, waist, hips, \
bottom, shoulders, neck, arms, legs, ears), each a target name from the list below. Ears \
(pointed elf ears, large ears) use the ears-* targets, which shape both ears: pointed or \
elf ears are ears-shape-pointed (the top drawn up to a tip; ears-shape-triangle is a broad \
outline, not a tip), long ones add ears-scale-vert-incr; ears the description names this way show, so set hairBehindEars true for them. Prefer the \
measure-* targets for sizes (shoulder width: measure-shoulder-dist-incr; waist: \
measure-waist-circ-incr; hips: measure-hips-circ-incr; bust: measure-bust-circ-incr), \
stomach-pregnant-incr for how far the belly sticks out, *-fat-* / *-muscle-* for limbs. Each \
amount is -1..1: positive moves the way the name says (incr = larger, up, out, forward), \
negative the opposite; 0.3 slight, 0.6 clear, 1 extreme. EXAGGERATION: only a part the \
description explicitly asks to be exaggerated, cartoonish or caricatured (\"a comically huge \
nose\", \"exaggerated shoulders\") may go past 1, up to 2 (2 = twice the extreme); a part merely \
called big, huge or very wide stays within -1..1. Left/right targets (l-..., r-...) \
come in pairs: set both for both sides. Only parts the description mentions.\n\
Targets: ";

const OUTFIT_SYSTEM: &str = "You turn a description of clothing into garments for a 3D \
character. Reply with JSON only: every garment the description names, in its own words (\"a \
cropped denim jacket\", \"ripped high-waisted jeans\"), as one of the kinds: top (shirts, \
sweaters, jackets, coats; a sports bra is a top, length 0 cropped, sleeve 0), dress (any dress or gown, one piece: sleeve and neck as a top's, \
sleeve 0 hangs from shoulder straps; length and flare as a skirt's), bottom (trousers, jeans, \
shorts, underwear), skirt, bodysuit (neck to wrists and ankles), leotard (leotards, swimsuits: \
torso only, legs bare; sleeve and neck as a top's), overalls (dungarees: trousers with a bib and \
shoulder straps; leg and ease as a bottom's; with no shirt named, none is worn), bra (bras, bralettes, bikini tops), socks (socks, stockings, \
the feet of tights), shoes. \
Set every number; the ones a kind does not \
use, set to 0. A length the description does not give is the garment's usual one (trousers, \
jeans and overalls reach the ankle: leg 1; shorts 0.35; overalls hang straight: ease 1).\n\
top: sleeve 0 sleeveless .. 0.3 short .. 0.55 elbow .. 1 wrist; length 0 cropped .. 0.5 waist .. \
1 hips .. 1.4 upper thigh; neck 0 crew (tees, high-neck tops) .. 0.4 at the collarbones .. \
0.75 scoop (most tank tops, sundresses and leotards) .. 1 deep scoop (to the top of the bust); \
strap (sleeveless tops, dresses and leotards: the shoulder straps' width) 0 spaghetti (thin \
straps, camisoles) .. 0.5 a tank top's .. 1 wide (athletic tanks, most leotards); ease 0 \
skin-tight (stretch tops, compression wear) .. 0.5 fitted .. 1 regular (tees, shirts: they hang \
straight down from the bust) .. 2 oversized. bottom: leg 0 high-cut briefs (bikini bottoms, \
panties, briefs) .. 0.12 boy shorts .. 0.35 shorts .. 0.6 knee .. 1 ankle .. 1.1 to the floor \
(long trousers breaking over the shoe) .. 1.2 stacked; ease 0 skin-tight .. \
0.6 regular jeans .. 1 straight trousers .. 1.5 baggy; low (how far below the waist the top edge \
sits) 0 at the waist (most trousers and shorts) .. 0.25 low-rise .. 0.5 low on the hips \
(bikini bottoms, hipster briefs); briefs only (leg 0): side (the sides' height between the leg \
openings and the top edge) 0 strings (string bikinis, string briefs: a tie around the hips) .. 1 \
full sides (most briefs); back (how much of the seat the back covers) 0 a thong (thongs, \
G-strings) .. 0.5 cheeky .. 1 full (most briefs); other bottoms: side 1, back 1. \
skirt: length 0.25 mini .. 0.5 knee .. 0.75 midi .. 1 ankle; flare 0 straight (pencil, sheath) \
.. 0.5 A-line (most sundresses and skater skirts) .. 1 full (circle skirts, ball gowns). \
bra: cup 0 demi (level with the nipple line: balconette, push-up) .. 0.5 most bras .. 1 full \
(full coverage, minimizer; triangle bikini tops 0.6); shape 0 round (most bras) .. 1 triangles \
(triangle bikini tops, triangle bralettes); strap 0 a string (string bikinis) .. 0.3 most bras \
.. 1 wide; band 0 a string (string bikinis) .. 1 a bra's band (most bras, sports bras); halter \
true when the straps tie around the neck. socks / \
shoes: height 0 ankle .. 0.5 ankle boots .. 1 knee (knee socks, knee boots); socks only: .. 1.75 \
thigh-high (stockings, over-the-knee socks). thickness 0 thin (a tee, lingerie, \
chiffon) .. 1 heavy (a winter coat). sheer (how much light the cloth lets through, seen square \
on) 0 opaque (most cloth) .. 0.3 thin (voile, a thin white tee) .. 0.6 sheer (chiffon, organza, \
sheer stockings, see-through lingerie) .. 0.85 open (tulle, mesh). color and accent (the second color of stripes or plaid, a floral print's \
flowers: always one that stands out from color, the print's usual one when the description \
names none, such as white or pink flowers on yellow; for plain cloth the same) are [r, \
g, b] 0..255, as the dyed cloth looks (for example denim blue [60, 80, 115], navy [30, 40, \
75], khaki [190, 170, 125], light yellow [245, 230, 160]); when the description gives no \
color, the garment's usual one. pattern: plain, \
denim, knit, leather, satin, spandex (glossy stretch fabric: leotards, swimsuits, leggings, \
cycling and dance wear, unless another fabric is named), stripes, plaid, floral (any flower print), fur (faux fur, plush, \
fuzzy or fleece, as animal costumes are), fishnet (fishnet stockings and tights, open diamond \
net), lace (lace lingerie, lace tops and dresses: solid motifs on an open net); fishnet and lace \
are open by their pattern, their sheer only the yarn's own (0 for most). panel: true for a front panel in the accent color \
down the chest and belly (an animal costume's belly patch), else false. name: a few words \
naming the garment. List the garments in the order they are put on, innermost first (a \
shirt before the waistcoat over it, both before a jacket or coat); give every layer named, each \
its own garment.";

const TOUCH_SYSTEM: &str = "You read where two people touch while they move, from the \
descriptions of their two motions: the first person's (\"this\") and the partner's. Reply with \
JSON only: one contact for each place their bodies touch, for as long as they touch; none when \
they do not touch. A contact joins a place on this person to a place on the partner. A place is \
a body part, a side of it and how far along the part it is. Parts (-l is the person's own left, \
-r their right): head, neck, chest, belly, waist, hips, shoulder, upper-arm, forearm, hand, \
thigh, shin, foot. Sides: front (the way the body faces), back, left and right (the body's own), \
top, bottom, inner (a limb's side toward the body's middle), outer, palm (hands only; a hand's \
back is the back of the hand). along, 0..1: a limb from its end nearer the body (0) to its far \
end (1: a forearm's wrist end, a hand's fingertips, a thigh's knee end, a foot's toes); the head, \
neck and torso parts from their lowest (0) to their highest (1); the head from the chin (0) to \
the crown (1): its front has the lips at 0.25, the nose at 0.35, the eyes at 0.5, the forehead at \
0.75. start and end: when the touch begins and ends, as shares of the motion (0 its \
start, 1 its end): a touch held throughout runs 0 to 1, one in the second of two sentences \
starts near 0.5. Give the places the words mean, each touch once.";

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
    props.insert("hairBehindEars".into(), maybe(json!({"type": "boolean"})));
    props.insert(
        "bodyShape".into(),
        json!({
            "type": "array",
            "maxItems": MAX_SHAPES,
            "items": {
                "type": "object",
                "properties": {"name": {"enum": labels}, "amount": number(-EXAGGERATED, EXAGGERATED)},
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
/// expression targets; the ears both at once ([`EARS`]): a photo shapes
/// the face, not ears a description makes pointed or large.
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
        .chain(both_ears(labels))
        .collect()
}

/// A shape target for both ears: `ears-` and what follows `l-ear-` in a
/// target the right ear has too.
pub const EARS: &str = "ears-";

fn both_ears(labels: &[String]) -> impl Iterator<Item = String> + '_ {
    labels.iter().filter_map(move |l| {
        let rest = l.strip_prefix("l-ear-")?;
        labels
            .contains(&format!("r-ear-{rest}"))
            .then(|| format!("{EARS}{rest}"))
    })
}

/// The model's targets a shape target name sets (both ears for an
/// [`EARS`] one).
pub fn shape_targets(name: &str) -> Vec<String> {
    match name.strip_prefix(EARS) {
        Some(rest) => vec![format!("l-ear-{rest}"), format!("r-ear-{rest}")],
        None => vec![name.to_string()],
    }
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
            "strap": number(0.0, 1.0),
            "leg": number(0.0, 1.2),
            "ease": number(0.0, 2.0),
            "low": number(0.0, 1.0),
            "flare": number(0.0, 1.0),
            "height": number(0.0, SOCKS_HIGHEST),
            "cup": number(0.0, 1.0),
            "shape": number(0.0, 1.0),
            "band": number(0.0, 1.0),
            "halter": {"type": "boolean"},
            "side": number(0.0, 1.0),
            "back": number(0.0, 1.0),
            "thickness": number(0.0, 1.0),
            "sheer": number(0.0, SHEEREST),
            "color": rgb(),
            "accent": rgb(),
            "pattern": {"enum": PATTERNS},
            "panel": {"type": "boolean"},
        },
        "required": ["name", "kind", "sleeve", "length", "neck", "strap", "leg", "ease", "low", "flare", "height", "cup", "shape", "band", "halter", "side", "back", "thickness", "sheer", "color", "accent", "pattern", "panel"],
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
    sink.note("Interpreting the description");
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

/// The touch reading's schema: places limited to the solver's parts and
/// sides.
fn touch_schema() -> Value {
    use thinfer_models::character::duet::{Face, PARTS};
    let parts: Vec<&str> = PARTS.iter().map(|p| p.0).collect();
    let faces: Vec<&str> = Face::ALL.iter().map(|f| f.name()).collect();
    let place = json!({
        "type": "object",
        "properties": {
            "part": {"enum": parts},
            "face": {"enum": faces},
            "along": number(0.0, 1.0),
        },
        "required": ["part", "face", "along"],
        "additionalProperties": false,
    });
    json!({
        "type": "object",
        "properties": {
            "contacts": {
                "type": "array",
                "maxItems": MAX_TOUCHES,
                "items": {
                    "type": "object",
                    "properties": {
                        "this": place,
                        "partner": place,
                        "start": number(0.0, 1.0),
                        "end": number(0.0, 1.0),
                    },
                    "required": ["this", "partner", "start", "end"],
                    "additionalProperties": false,
                },
            },
        },
        "required": ["contacts"],
        "additionalProperties": false,
    })
}

/// Read where a pair touch from their two motions' descriptions: contacts
/// as [`thinfer_models::character::duet::Contact`] names (one the solver
/// cannot place, a palm on a chest, is dropped with a note).
#[allow(clippy::too_many_arguments)]
pub async fn touches(
    backend: &Arc<WgpuBackend>,
    model: TextModelId,
    lead: &str,
    partner: &str,
    seed: u64,
    budget: ResidencyBudget,
    sink: &dyn ProgressSink,
) -> Result<Vec<String>, String> {
    use thinfer_models::character::duet::Contact;
    sink.note("Reading where the two touch");
    let description = Zeroizing::new(format!(
        "This person's motion: {lead}\nThe partner's motion: {partner}"
    ));
    let reply = ask(
        backend,
        model,
        TOUCH_SYSTEM,
        touch_schema(),
        &description,
        TOUCH_TOKENS,
        seed,
        budget,
        sink,
    )
    .await?;
    #[derive(serde::Deserialize)]
    struct Place {
        part: String,
        face: String,
        along: f64,
    }
    #[derive(serde::Deserialize)]
    struct Touch {
        this: Place,
        partner: Place,
        start: f64,
        end: f64,
    }
    #[derive(serde::Deserialize)]
    struct Reply {
        contacts: Vec<Touch>,
    }
    let r: Reply = serde_json::from_str(&reply)
        .map_err(|e| format!("the text model's reading did not parse: {e}"))?;
    let place = |p: &Place| format!("{}/{}/{:.2}", p.part, p.face, p.along.clamp(0.0, 1.0));
    let mut out = Vec::new();
    for t in &r.contacts {
        let (a, b) = (t.start.clamp(0.0, 1.0), t.end.clamp(0.0, 1.0));
        let name = format!(
            "{}:{}@{:.2}-{:.2}",
            place(&t.this),
            place(&t.partner),
            a.min(b),
            a.max(b)
        );
        match Contact::parse(&name) {
            Ok(c) => out.push(c.name()),
            Err(e) => sink.note(&format!("a touch read was dropped: {e}")),
        }
    }
    Ok(out)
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
    r.body_shape
        .retain(|c| shape_targets(&c.name).iter().all(|t| labels.contains(t)));
    for c in &mut r.body_shape {
        c.amount = c.amount.clamp(-EXAGGERATED as f32, EXAGGERATED as f32);
    }
    r.body_shape.truncate(MAX_SHAPES);
    r
}

/// A bra's strap when not said: most bras' (a centimeter or so).
const BRA_STRAP: f64 = 0.3;

/// Socks' highest: thigh-high stockings (their top a hand below the
/// crotch).
const SOCKS_HIGHEST: f64 = 1.75;

/// The most light cloth lets through (tulle, fishnet): some yarn always
/// covers.
const SHEEREST: f64 = 0.95;

/// A garment reading as worn: its cut from the kind's parameters, its
/// stand-off from the thickness, its fabric.
pub fn worn(g: &GarmentReading) -> Result<Worn, String> {
    let f = |v: f32, lo: f64, hi: f64| (v as f64).clamp(lo, hi);
    let strap = g.strap.map(|s| f(s, 0.0, 1.0));
    let cut = match g.kind.as_str() {
        "top" => Cut::Top {
            sleeve: f(g.sleeve, 0.0, 1.0),
            length: f(g.length, 0.0, 1.4),
            neck: f(g.neck, 0.0, 1.0),
            strap,
            ease: f(g.ease, 0.0, 2.0),
        },
        "bottom" => Cut::Bottom {
            leg: f(g.leg, 0.0, 1.2),
            ease: f(g.ease, 0.0, 1.5),
            low: f(g.low, 0.0, 1.0),
            side: g.side.map_or(1.0, |v| f(v, 0.0, 1.0)),
            back: g.back.map_or(1.0, |v| f(v, 0.0, 1.0)),
        },
        "dress" => Cut::Dress {
            sleeve: f(g.sleeve, 0.0, 1.0),
            neck: f(g.neck, 0.0, 1.0),
            length: f(g.length, 0.25, 1.0),
            flare: f(g.flare, 0.0, 1.0),
            strap,
        },
        "skirt" => Cut::Skirt {
            length: f(g.length, 0.25, 1.0),
            flare: f(g.flare, 0.0, 1.0),
        },
        "bodysuit" => Cut::Bodysuit,
        "leotard" => Cut::Leotard {
            sleeve: f(g.sleeve, 0.0, 1.0),
            neck: f(g.neck, 0.0, 1.0),
            strap,
        },
        "overalls" => Cut::Overalls {
            leg: f(g.leg, 0.12, 1.0),
            ease: f(g.ease, 0.0, 1.5),
        },
        "bra" => Cut::Bra {
            cup: f(g.cup, 0.0, 1.0),
            strap: strap.unwrap_or(BRA_STRAP),
            shape: f(g.shape, 0.0, 1.0),
            band: g.band.map_or(1.0, |v| f(v, 0.0, 1.0)),
            halter: g.halter,
        },
        "socks" => Cut::Socks {
            height: f(g.height, 0.0, SOCKS_HIGHEST),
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
        "spandex" => Pattern::Spandex,
        "fishnet" => Pattern::Fishnet,
        "lace" => Pattern::Lace,
        "stripes" => Pattern::Stripes,
        "plaid" => Pattern::Plaid,
        "floral" => Pattern::Floral,
        "fur" => Pattern::Fur,
        _ => Pattern::Plain,
    };
    Ok(Worn {
        garment: Garment {
            name: g.name.chars().take(40).collect(),
            cut,
            // A tee stands ~2 mm off the skin, a winter coat ~2.5 cm.
            offset: 0.002 + 0.023 * f(g.thickness, 0.0, 1.0),
            // Lawn weighs ~0.08 kg/m^2, a winter coat's melton ~0.6; sheer
            // cloth is that much yarn over only the part it covers
            // (chiffon, 0.6 sheer, ~0.03).
            areal: (0.08 + 0.52 * f(g.thickness, 0.0, 1.0)) * (1.0 - f(g.sheer, 0.0, SHEEREST)),
            // Bending rigidity spans decades (KES-FB2): lawn 0.03 gf cm^2/cm,
            // a coat's melton ~2; between them by thickness on a log scale,
            // sheer cloth's by its share of yarn (chiffon ~0.01).
            bend: thinfer_models::character::cloth::LAWN_BEND
                * (2.0f64 / 0.03).powf(f(g.thickness, 0.0, 1.0))
                * (1.0 - f(g.sheer, 0.0, SHEEREST)),
        },
        fabric: Fabric {
            color: g.color,
            accent: g.accent,
            pattern,
            panel: g.panel,
            sheer: f(g.sheer, 0.0, SHEEREST) as f32,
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
        // Past MakeHuman's extreme up to an exaggerated part, no further.
        assert_eq!(t.body_shape[0].amount, EXAGGERATED as f32);
    }

    #[test]
    fn worn_maps_kinds_and_thickness() {
        let g = GarmentReading {
            name: "blue jeans".into(),
            kind: "bottom".into(),
            sleeve: 0.0,
            length: 0.0,
            neck: 0.0,
            strap: None,
            leg: 1.0,
            ease: 0.5,
            low: 0.0,
            flare: 0.0,
            height: 0.0,
            cup: 0.0,
            shape: 0.0,
            band: None,
            halter: false,
            side: None,
            back: None,
            thickness: 0.2,
            sheer: 0.0,
            color: [40, 60, 110],
            accent: [40, 60, 110],
            pattern: "denim".into(),
            panel: false,
        };
        let w = worn(&g).unwrap();
        assert_eq!(
            w.garment.cut,
            Cut::Bottom {
                leg: 1.0,
                ease: 0.5,
                low: 0.0,
                side: 1.0,
                back: 1.0,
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
