//! Stock assets: MakeHuman's own CC0 skins, eyebrows and eyelashes, worn by
//! default (a vault asset of the same kind replaces them). They are public
//! model files (pinned members of the system-assets pack, fetched one by one
//! into the model cache), not vault entries; which ones a character wears is
//! part of its document. Hair is procedural (strand cards; the stock hair
//! meshes are a few flat strips).

use std::collections::BTreeMap;

use thinfer_core::manifest::FileRef;
use thinfer_models::character::stock::MANIFEST;

use super::asset::{Files, Kind};
use super::describe::age_from_years;

/// Every stock file (a body may pick any of them), the body relief maps
/// included.
pub fn files() -> Vec<FileRef> {
    MANIFEST
        .iter()
        .map(|(_, f)| *f)
        .chain(RELIEF.iter().map(|r| r.file))
        .collect()
}

/// A body relief map: the anatomy a statistical body smooths away
/// (collarbones, neck tendons, sternum, ribs, abdomen, knees) as a tangent
/// space normal map in MakeHuman's UV layout, for skins that bring none.
/// Attribution is its license's condition: it goes with every character
/// that uses it ([`Relief::credit`]).
pub struct Relief {
    pub file: FileRef,
    pub credit: &'static str,
}

/// Female, then male.
pub const RELIEF: [Relief; 2] = [
    Relief {
        file: FileRef::url(
            "MakeHuman community: Generic Female Skin A (CC-BY)",
            "generic_female_a_normal.png",
            "https://files.makehumancommunity.org/sites/default/files/skins/8124/1856242433/BaseCharacter_FemaleBase_Gerericfemalebase_A_NormalMap_Utility%20-%20Raw.png",
            "299ae48337e30783fe090a4ebd38b31b086358baf589c6fcf0b43f9a301059a9",
        ),
        credit: "Body relief: \"Generic Female Skin A\" by WojackOWL (MakeHuman community assets, CC-BY)",
    },
    Relief {
        file: FileRef::url(
            "MakeHuman community: Male Generic Skin A (CC-BY)",
            "generic_male_a_normal.png",
            "https://files.makehumancommunity.org/sites/default/files/skins/8124/656018867/BaseCharacter_Male_GenericMaleA_NormalMap_Utility%20-%20Raw.png",
            "4990e174b4f04b50f6d653a8353d5733129d37fe17758258a4968593e8c2eb48",
        ),
        credit: "Body relief: \"Male Generic Skin A\" by WojackOWL (MakeHuman community assets, CC-BY)",
    },
];

/// The relief map for a body (by its gender phenotype), and its credit.
pub fn relief(
    phenotypes: &BTreeMap<String, f64>,
) -> Result<(image::RgbImage, &'static str), String> {
    let female = phenotypes.get("gender").copied().unwrap_or(0.5) >= 0.5;
    let r = &RELIEF[if female { 0 } else { 1 }];
    let p = crate::download::resolve_file(&r.file)?;
    let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let img = image::load_from_memory(&bytes)
        .map_err(|e| format!("{}: {e}", p.display()))?
        .resize_exact(
            RELIEF_SIZE,
            RELIEF_SIZE,
            image::imageops::FilterType::Triangle,
        )
        .to_rgb8();
    Ok((img, r.credit))
}

/// The relief map's working size (the body sheet's).
const RELIEF_SIZE: u32 = thinfer_models::character::atlas::BODY_SIZE;

/// The mouth every character has, worn unless an asset replaces it:
/// MakeHuman's sculpted teeth and tongue (the body's own are a smooth
/// ribbon and a plain lump). Not in a character's document: older ones get
/// them too.
pub const MOUTH: [&str; 2] = [
    "teeth/teeth_base/teeth_base.mhclo",
    "tongue/tongue01/tongue01.mhclo",
];

/// The files of the stock assets `items` (their folders), and the mouth's.
pub fn files_of<'a>(items: impl IntoIterator<Item = &'a String>) -> Vec<FileRef> {
    let dirs: Vec<&str> = items
        .into_iter()
        .map(String::as_str)
        .chain(MOUTH)
        .map(|i| i.rsplit_once('/').map_or("", |(d, _)| d))
        .collect();
    MANIFEST
        .iter()
        .filter(|(p, _)| {
            dirs.iter()
                .any(|d| p.rsplit_once('/').is_some_and(|(pd, _)| pd == *d))
        })
        .map(|(_, f)| *f)
        .chain(RELIEF.iter().map(|r| r.file))
        .collect()
}

/// Whether `item` is in the stock set.
pub fn is_stock(item: &str) -> bool {
    MANIFEST.get(item).is_some()
}

/// Stock files from the model cache.
pub struct Cached;

impl Files for Cached {
    fn contains(&self, path: &str) -> bool {
        MANIFEST.get(path).is_some()
    }
    fn read(&self, path: &str) -> Result<Vec<u8>, String> {
        let f = MANIFEST
            .get(path)
            .ok_or_else(|| format!("{path} is not a stock file"))?;
        let p = crate::download::resolve_file(f)?;
        std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))
    }
}

/// A stock item's kind and MakeHuman category (its top folder).
pub fn describe(item: &str) -> (Kind, String) {
    let kind = if item.ends_with(".mhmat") {
        Kind::Skin
    } else {
        Kind::Mesh
    };
    let category = item.split('/').next().unwrap_or("").to_string();
    (kind, category)
}

fn phen(p: &BTreeMap<String, f64>, k: &str, d: f64) -> f64 {
    p.get(k).copied().unwrap_or(d)
}

/// The skin for a body: by sex, age and ancestry (the dominant ancestry
/// control when one was set, else the skin tone's lightness).
pub fn skin(phenotypes: &BTreeMap<String, f64>, tone: [u8; 3]) -> String {
    // Anny's gender runs 0 male .. 1 female.
    let sex = if phen(phenotypes, "gender", 0.5) > 0.5 {
        "female"
    } else {
        "male"
    };
    let age = phen(phenotypes, "age", age_from_years(30.0));
    let stage = if age < age_from_years(33.0) {
        "young"
    } else if age < age_from_years(55.0) {
        "middleage"
    } else {
        "old"
    };
    let set: Vec<(&str, f64)> = ["african", "asian", "caucasian"]
        .into_iter()
        .filter_map(|k| phenotypes.get(k).map(|v| (k, *v)))
        .collect();
    let ancestry = match set.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
        Some(&(k, v)) if v > 0.45 => k,
        _ => {
            let l = |v: u8| (v as f64 / 255.0).powf(2.2);
            let y = 0.2126 * l(tone[0]) + 0.7152 * l(tone[1]) + 0.0722 * l(tone[2]);
            if y < 0.17 { "african" } else { "caucasian" }
        }
    };
    let name = format!("{stage}_{ancestry}_{sex}");
    format!("skins/{name}/{name}.mhmat")
}

/// Eyebrows and eyelashes.
pub fn brows(female: bool) -> String {
    let name = if female { "eyebrow010" } else { "eyebrow001" };
    format!("eyebrows/{name}/{name}.mhclo")
}

pub fn lashes(female: bool) -> String {
    let name = if female { "eyelashes02" } else { "eyelashes01" };
    format!("eyelashes/{name}/{name}.mhclo")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_exist_in_the_pack() {
        let mut p = BTreeMap::new();
        for (g, a) in [(0.0, 20.0), (1.0, 45.0), (1.0, 70.0)] {
            p.insert("gender".to_string(), g);
            p.insert("age".to_string(), age_from_years(a));
            for tone in [[230, 190, 170], [90, 60, 45]] {
                assert!(
                    MANIFEST.get(&skin(&p, tone)).is_some(),
                    "{}",
                    skin(&p, tone)
                );
            }
        }
        for m in MOUTH {
            assert!(MANIFEST.get(m).is_some(), "{m}");
        }
        for f in [false, true] {
            assert!(MANIFEST.get(&brows(f)).is_some());
            assert!(MANIFEST.get(&lashes(f)).is_some());
        }
    }

    #[test]
    fn item_files_are_its_folder() {
        let f = files_of(&[brows(false)]);
        assert!(f.len() >= 3, "{}", f.len()); // mhclo, obj, mhmat, textures
    }
}
