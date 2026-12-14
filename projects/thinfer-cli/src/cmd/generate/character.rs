//! `thinfer generate character`: a 3D character part (body, outfit, motion,
//! vault assets)
//! to a GLB. Builds the same wire spec the server takes, so local and remote
//! runs share one conversion (`thinfer_app::character::request_from_spec`).

use std::path::PathBuf;

use clap::Args;
use thinfer_app::config::ResidencyBudget;
use thinfer_app::model::{
    CHARACTER_DEFAULT_RAM, CHARACTER_DEFAULT_VRAM, CharacterModelId, CharacterPart,
};
use thinfer_app::wire::{AssetSpec, CharacterExport, CharacterSpec, JobSpec, Seconds, Waypoint};
use thinfer_app::{JobRequest, parse_budget};

#[derive(Args)]
pub struct GenerateCharacter {
    /// `body` (default), `outfit`, `motion` or `asset`; picks that part's
    /// default model.
    #[arg(long, value_enum)]
    pub part: Option<CharacterPart>,
    /// `anny` (body), `anny-outfit` (outfit), `kimodo-q4` (motion, default) /
    /// `kimodo-q8`, `mh-asset` (asset).
    #[arg(long, value_enum)]
    pub model: Option<CharacterModelId>,
    /// The body, the clothing or the motion, in words.
    #[arg(long, default_value = "")]
    pub prompt: String,
    /// A previous character GLB to build on.
    #[arg(long)]
    pub character: Option<PathBuf>,
    /// Reference photo of the person (repeatable; body part).
    #[arg(long = "ref-image")]
    pub ref_images: Vec<PathBuf>,
    /// Body part with photos: face views the image-edit model makes from
    /// the first photo for the likeness: 0 = the photos only, 2 = both
    /// three-quarter views, 3 = also an evenly lit front (default; about 2
    /// minutes a view on an 8 GB card).
    #[arg(long)]
    pub face_views: Option<u32>,
    /// Body part with photos: a face view made beforehand (repeatable, up to
    /// 3; e.g. `generate image` with an image-edit model and the prompts
    /// `models` lists), used instead of generating face views.
    #[arg(long = "face-view-image")]
    pub view_images: Vec<PathBuf>,
    /// Body / outfit part: only read the description with the text model
    /// and write the reading (JSON) to --output: edit it, then build from it
    /// with --reading (body) or --garments (outfit).
    #[arg(long)]
    pub describe_only: bool,
    /// Body part: a reading (JSON, as --describe-only writes it) to build
    /// from instead of reading the description again.
    #[arg(long)]
    pub reading: Option<PathBuf>,
    /// Outfit part: garments (JSON `{"garments": [...]}`, as --describe-only
    /// writes it) to dress in instead of reading the description again.
    #[arg(long)]
    pub garments: Option<PathBuf>,
    /// The text model that reads descriptions (default: the default text
    /// model).
    #[arg(long)]
    pub describe_model: Option<thinfer_client::model::TextModelId>,
    /// Body part with photos: shape the face from its landmarks only,
    /// without the face reconstruction network (MICA) that is the default.
    #[arg(long)]
    pub no_face_shape: bool,
    /// Body part with photos: skip the head views (sides and profiles) the
    /// multi-view head model draws from the first photo for the hair's
    /// volume and outline and the profile (on by default).
    #[arg(long)]
    pub no_head_views: bool,
    /// Body part with photos: refine the face per vertex against the
    /// photos' dense correspondences, past what the shape model reaches
    /// (opt-in while it is measured)
    #[arg(long)]
    pub face_refine: bool,
    /// Body part: a groom file (`.safetensors`: a strand model's strands and
    /// the head they were grown on) cut into the hair in place of the
    /// procedural hair.
    #[arg(long)]
    pub hair_strands: Option<PathBuf>,
    /// Body part with photos: the model the hair's strands come from:
    /// `safe-hair` (default) or `difflocks` (strands a network grows from
    /// the first photo; DiffLocks' weights come from the user's sources), or
    /// `procedural` (cards grown from what the photos measure).
    #[arg(long)]
    pub hair_model: Option<String>,
    /// Body part without photos: keep the base mesh's face instead of
    /// painting a portrait from the description and building the face from
    /// it (the default for a character with no face yet).
    #[arg(long)]
    pub no_portrait: bool,
    /// Body control `name=value` (repeatable): gender, age, muscle, weight,
    /// height, proportions, cupsize, firmness, african, asian, caucasian in
    /// 0..1, or any Anny local change in -1..1.
    #[arg(long = "control")]
    pub controls: Vec<String>,
    /// Outfit: replace the current clothing instead of adding to it.
    #[arg(long)]
    pub replace: bool,
    /// Motion: seconds per sentence (each sentence is a segment): one value
    /// for every sentence, or one each, e.g. `3,2,4` (default 5, each up to
    /// 10, 60 in all).
    #[arg(long)]
    pub seconds: Option<String>,
    /// Motion: a ground point the hips pass over, `SECONDS:X,Z` (meters; the
    /// clip starts at the origin facing +Z, x to its left). Repeatable.
    #[arg(long = "waypoint")]
    pub waypoints: Vec<String>,
    /// Motion: denoising steps (default 100).
    #[arg(long)]
    pub steps: Option<u32>,
    /// Motion: text guidance (default 2).
    #[arg(long)]
    pub guidance: Option<f32>,
    /// Motion: the clip's name (default `motion N`).
    #[arg(long)]
    pub clip_name: Option<String>,
    #[arg(long)]
    pub seed: Option<u64>,
    /// Write this file from `--character` instead of making a part:
    /// `bvh` = the motion clip `--clip-name` (default the last) as BVH.
    #[arg(long)]
    pub export: Option<CharacterExport>,
    /// Body or asset part: a vault asset to wear (`mh-asset` entries), `ENTRY` or
    /// `ENTRY:ITEM` for one asset of a pack (ITEM: its name or path).
    /// ENTRY is a name or id from `vault list --model mh-asset`. Repeatable.
    #[arg(long = "asset")]
    pub assets: Vec<String>,
    /// Asset part: take off a worn asset (its name or vault id). Repeatable.
    #[arg(long = "remove-asset")]
    pub remove_assets: Vec<String>,
    /// Vault directory for `--asset` (and for characters wearing vault
    /// assets). Defaults to the shared location.
    #[arg(long)]
    pub vault_dir: Option<PathBuf>,
    /// Output path: the character GLB, or the `--export` file.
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

/// `5`, or `3,2,4` / `3 2 4`.
fn parse_seconds(s: &str) -> Result<Seconds, String> {
    let v = s
        .split([',', ' '])
        .filter(|p| !p.trim().is_empty())
        .map(|p| {
            p.trim()
                .parse::<f32>()
                .map_err(|_| format!("--seconds {s}: {p} is not a number"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    match v.as_slice() {
        [] => Err("--seconds: no value".into()),
        [one] => Ok(Seconds::One(*one)),
        _ => Ok(Seconds::Each(v)),
    }
}

/// `SECONDS:X,Z`.
fn parse_waypoint(s: &str) -> Result<Waypoint, String> {
    let bad = || format!("--waypoint {s}: expected SECONDS:X,Z");
    let (t, xz) = s.split_once(':').ok_or_else(bad)?;
    let (x, z) = xz.split_once(',').ok_or_else(bad)?;
    let num = |v: &str| v.trim().parse::<f32>().map_err(|_| bad());
    Ok(Waypoint {
        seconds: num(t)?,
        x: num(x)?,
        z: num(z)?,
    })
}

/// `ENTRY[:ITEM]` with `ENTRY` taken as the vault id `id`.
fn asset_spec(arg: &str, id: &str) -> AssetSpec {
    AssetSpec {
        id: id.split_once(':').map_or(id, |(e, _)| e).to_string(),
        item: arg.split_once(':').map(|(_, i)| i.to_string()),
    }
}

/// Resolve `--asset` entries (name or id) against the local vault.
fn resolve_assets(
    vault_dir: Option<&std::path::Path>,
    args: &[String],
    password: &thinfer_app::request::Secret,
) -> Result<Vec<AssetSpec>, String> {
    use thinfer_app::vault::{self, Vault};
    let model = CharacterModelId::MhAsset.to_string();
    let entries = Vault::new(vault::resolve_dir(vault_dir))
        .list(password.expose(), &model)
        .map_err(|e| e.to_string())?;
    args.iter()
        .map(|a| {
            let key = a.split_once(':').map_or(a.as_str(), |(e, _)| e);
            let e = entries
                .iter()
                .find(|e| e.id == key || e.name == key)
                .ok_or_else(|| {
                    format!("no vault asset '{key}' (see `thinfer vault list --model {model}`)")
                })?;
            Ok(asset_spec(a, &e.id))
        })
        .collect()
}

pub async fn run_character(args: GenerateCharacter) -> Result<(), String> {
    let controls = args
        .controls
        .iter()
        .map(|c| {
            let (k, v) = c
                .split_once('=')
                .ok_or_else(|| format!("--control {c}: expected name=value"))?;
            let v: f64 = v
                .trim()
                .parse()
                .map_err(|_| format!("--control {c}: {v} is not a number"))?;
            Ok((k.trim().to_string(), v))
        })
        .collect::<Result<std::collections::BTreeMap<_, _>, String>>()?;
    // Vault assets: names resolve against the local vault (a remote server's
    // vault takes ids). A character already wearing assets needs the
    // password too: every part re-fits them.
    let wears_assets = match &args.character {
        Some(p) if args.export.is_none() => {
            let glb = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
            thinfer_app::character::Doc::from_glb(&glb)
                .map(|d| !d.assets.is_empty())
                .unwrap_or(false)
        }
        _ => false,
    };
    let (assets, password) = if args.assets.is_empty() && !wears_assets {
        (Vec::new(), None)
    } else {
        let password = crate::cmd::vault::read_password(false)?;
        let assets = if args.remote.remote.is_some() {
            args.assets.iter().map(|a| asset_spec(a, a)).collect()
        } else {
            resolve_assets(args.vault_dir.as_deref(), &args.assets, &password)?
        };
        (assets, Some(password.expose().to_string()))
    };
    let spec = CharacterSpec {
        model: args.model,
        part: args.part,
        prompt: args.prompt,
        character: args
            .character
            .as_deref()
            .map(super::video::base64_file)
            .transpose()?,
        ref_images: (!args.ref_images.is_empty())
            .then(|| {
                args.ref_images
                    .iter()
                    .map(|p| super::video::base64_file(p))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?,
        face_views: args.face_views,
        describe_only: args.describe_only.then_some(true),
        describe_model: args.describe_model,
        reading: args
            .reading
            .as_deref()
            .map(|p| -> Result<_, String> {
                let text =
                    std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
                serde_json::from_str(&text)
                    .map(Box::new)
                    .map_err(|e| format!("{}: {e}", p.display()))
            })
            .transpose()?,
        garments: args
            .garments
            .as_deref()
            .map(|p| -> Result<_, String> {
                let text =
                    std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
                let mut v: serde_json::Value =
                    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))?;
                serde_json::from_value::<Vec<thinfer_client::wire::GarmentReading>>(
                    v["garments"].take(),
                )
                .map_err(|e| format!("{}: garments: {e}", p.display()))
            })
            .transpose()?,
        view_images: (!args.view_images.is_empty())
            .then(|| {
                args.view_images
                    .iter()
                    .map(|p| super::video::base64_file(p))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?,
        face_shape: args.no_face_shape.then_some(false),
        head_views: args.no_head_views.then_some(false),
        face_refine: args.face_refine.then_some(true),
        hair_strands: args
            .hair_strands
            .as_deref()
            .map(super::video::base64_file)
            .transpose()?,
        hair_model: args.hair_model.clone(),
        portrait: args.no_portrait.then_some(false),
        controls: (!controls.is_empty()).then_some(controls),
        replace: args.replace.then_some(true),
        seconds: args.seconds.as_deref().map(parse_seconds).transpose()?,
        waypoints: (!args.waypoints.is_empty())
            .then(|| args.waypoints.iter().map(|w| parse_waypoint(w)).collect())
            .transpose()?,
        steps: args.steps,
        guidance: args.guidance,
        clip_name: args.clip_name,
        seed: args.seed,
        export: args.export,
        assets: (!assets.is_empty()).then_some(assets),
        remove_assets: (!args.remove_assets.is_empty()).then_some(args.remove_assets),
        password,
    };
    if args.remote.remote.is_some() {
        return super::run_remote(&args.remote, JobSpec::Character(spec), args.output)
            .await
            .map(drop);
    }
    let ram = parse_budget(
        "--ram-budget",
        Some(args.ram_budget.as_deref().unwrap_or(CHARACTER_DEFAULT_RAM)),
    )?;
    let vram = parse_budget(
        "--vram-budget",
        Some(
            args.vram_budget
                .as_deref()
                .unwrap_or(CHARACTER_DEFAULT_VRAM),
        ),
    )?;
    let decode = |field: &str, b64: &str| {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD
            .decode(b64.as_bytes())
            .map_err(|e| format!("{field}: {e}"))
    };
    let req = thinfer_app::character::request_from_spec(
        spec,
        decode,
        ResidencyBudget {
            ram_bytes: ram,
            vram_bytes: vram,
        },
        thinfer_app::vault::resolve_dir(args.vault_dir.as_deref()),
        args.output,
    )?;
    let files = req.required_files();
    super::run_job(
        JobRequest::Character(Box::new(req)),
        &files,
        args.download_as_needed,
        ram,
        vram,
    )
    .await
    .map(drop)
}
