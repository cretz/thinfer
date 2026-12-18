//! Two GLBs as one: the second's glTF appended to the first's (every index
//! moved past the first's, its binary after the first's), the same-named
//! animations made one (a pair's clip drives both rigs), its scene's nodes
//! joined to the first scene. The first's `asset` stays.

use serde_json::{Map, Value};

/// The GLB's JSON and binary chunks.
fn chunks(glb: &[u8]) -> Result<(Value, &[u8]), String> {
    let bad = |w: &str| format!("merge: not a GLB ({w})");
    if glb.len() < 20 || &glb[0..4] != b"glTF" {
        return Err(bad("header"));
    }
    let u32_at = |o: usize| -> Result<usize, String> {
        glb.get(o..o + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
            .ok_or_else(|| bad("truncated"))
    };
    let jl = u32_at(12)?;
    let json: Value = serde_json::from_slice(glb.get(20..20 + jl).ok_or_else(|| bad("json"))?)
        .map_err(|e| bad(&e.to_string()))?;
    let at = 20 + jl;
    let bin = if at + 8 <= glb.len() {
        let bl = u32_at(at)?;
        glb.get(at + 8..at + 8 + bl).ok_or_else(|| bad("bin"))?
    } else {
        &[]
    };
    Ok((json, bin))
}

fn len(v: &Value, key: &str) -> u64 {
    v.get(key)
        .and_then(Value::as_array)
        .map_or(0, |a| a.len() as u64)
}

/// Add `by` to the integer at `key` of `v`, if there.
fn shift(v: &mut Value, key: &str, by: u64) {
    if let Some(x) = v.get_mut(key)
        && let Some(n) = x.as_u64()
    {
        *x = Value::from(n + by);
    }
}

/// Add `by` to every integer in the array at `key`.
fn shift_all(v: &mut Value, key: &str, by: u64) {
    if let Some(Value::Array(a)) = v.get_mut(key) {
        for x in a {
            if let Some(n) = x.as_u64() {
                *x = Value::from(n + by);
            }
        }
    }
}

/// Every texture reference (`"index"`) under a material, moved by `by`.
fn shift_textures(v: &mut Value, by: u64) {
    match v {
        Value::Object(m) => {
            for (k, x) in m.iter_mut() {
                if k == "extras" {
                    continue;
                }
                if k == "index" {
                    if let Some(n) = x.as_u64() {
                        *x = Value::from(n + by);
                    }
                } else {
                    shift_textures(x, by);
                }
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| shift_textures(x, by)),
        _ => {}
    }
}

fn items(v: &mut Value, key: &str) -> Vec<Value> {
    v.get_mut(key)
        .map(Value::take)
        .and_then(|x| match x {
            Value::Array(a) => Some(a),
            _ => None,
        })
        .unwrap_or_default()
}

/// `b` appended to `a`.
pub fn merge(a: &[u8], b: &[u8]) -> Result<Vec<u8>, String> {
    let (mut ja, bin_a) = chunks(a)?;
    let (mut jb, bin_b) = chunks(b)?;
    let n = |k: &str| len(&ja, k);
    let (acc, views, imgs, samps, texs, mats, meshes, nodes, skins) = (
        n("accessors"),
        n("bufferViews"),
        n("images"),
        n("samplers"),
        n("textures"),
        n("materials"),
        n("meshes"),
        n("nodes"),
        n("skins"),
    );
    let pad = bin_a.len().div_ceil(4) * 4;
    let mut out_bin = bin_a.to_vec();
    out_bin.resize(pad, 0);
    out_bin.extend_from_slice(bin_b);
    out_bin.resize(out_bin.len().div_ceil(4) * 4, 0);

    let mut more: Map<String, Value> = Map::new();
    let mut accessors = items(&mut jb, "accessors");
    for x in &mut accessors {
        shift(x, "bufferView", views);
        if let Some(sp) = x.get_mut("sparse") {
            for k in ["indices", "values"] {
                if let Some(p) = sp.get_mut(k) {
                    shift(p, "bufferView", views);
                }
            }
        }
    }
    more.insert("accessors".into(), Value::Array(accessors));
    let mut buffer_views = items(&mut jb, "bufferViews");
    for x in &mut buffer_views {
        x["buffer"] = Value::from(0);
        let off = x.get("byteOffset").and_then(Value::as_u64).unwrap_or(0);
        x["byteOffset"] = Value::from(off + pad as u64);
    }
    more.insert("bufferViews".into(), Value::Array(buffer_views));
    let mut images = items(&mut jb, "images");
    for x in &mut images {
        shift(x, "bufferView", views);
    }
    more.insert("images".into(), Value::Array(images));
    more.insert("samplers".into(), Value::Array(items(&mut jb, "samplers")));
    let mut textures = items(&mut jb, "textures");
    for x in &mut textures {
        shift(x, "source", imgs);
        shift(x, "sampler", samps);
        if let Some(Value::Object(ext)) = x.get_mut("extensions") {
            for e in ext.values_mut() {
                shift(e, "source", imgs);
            }
        }
    }
    more.insert("textures".into(), Value::Array(textures));
    let mut materials = items(&mut jb, "materials");
    for x in &mut materials {
        shift_textures(x, texs);
    }
    more.insert("materials".into(), Value::Array(materials));
    let mut mesh_list = items(&mut jb, "meshes");
    for m in &mut mesh_list {
        if let Some(Value::Array(prims)) = m.get_mut("primitives") {
            for p in prims {
                if let Some(Value::Object(attrs)) = p.get_mut("attributes") {
                    for v in attrs.values_mut() {
                        if let Some(i) = v.as_u64() {
                            *v = Value::from(i + acc);
                        }
                    }
                }
                shift(p, "indices", acc);
                shift(p, "material", mats);
                if let Some(Value::Array(targets)) = p.get_mut("targets") {
                    for t in targets {
                        if let Value::Object(t) = t {
                            for v in t.values_mut() {
                                if let Some(i) = v.as_u64() {
                                    *v = Value::from(i + acc);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    more.insert("meshes".into(), Value::Array(mesh_list));
    let mut node_list = items(&mut jb, "nodes");
    for x in &mut node_list {
        shift(x, "mesh", meshes);
        shift(x, "skin", skins);
        shift(x, "camera", n("cameras"));
        shift_all(x, "children", nodes);
    }
    more.insert("nodes".into(), Value::Array(node_list));
    let mut skin_list = items(&mut jb, "skins");
    for x in &mut skin_list {
        shift_all(x, "joints", nodes);
        shift(x, "inverseBindMatrices", acc);
        shift(x, "skeleton", nodes);
    }
    more.insert("skins".into(), Value::Array(skin_list));
    more.insert("cameras".into(), Value::Array(items(&mut jb, "cameras")));
    for (k, v) in more {
        let Value::Array(v) = v else { continue };
        if v.is_empty() {
            continue;
        }
        match ja.get_mut(&k) {
            Some(Value::Array(a)) => a.extend(v),
            _ => ja[k.as_str()] = Value::Array(v),
        }
    }
    // Animations: one per name, both rigs' channels.
    for mut anim in items(&mut jb, "animations") {
        let mut samplers = items(&mut anim, "samplers");
        for s in &mut samplers {
            shift(s, "input", acc);
            shift(s, "output", acc);
        }
        let mut channels = items(&mut anim, "channels");
        for c in &mut channels {
            if let Some(t) = c.get_mut("target") {
                shift(t, "node", nodes);
            }
        }
        let name = anim.get("name").cloned();
        let list = match ja.get_mut("animations") {
            Some(Value::Array(a)) => a,
            _ => {
                ja["animations"] = Value::Array(Vec::new());
                ja["animations"].as_array_mut().expect("just set")
            }
        };
        let same = list
            .iter_mut()
            .find(|x| name.is_some() && x.get("name") == name.as_ref());
        match same {
            Some(x) => {
                let base = len(x, "samplers");
                for c in &mut channels {
                    shift(c, "sampler", base);
                }
                if let Some(Value::Array(s)) = x.get_mut("samplers") {
                    s.extend(samplers);
                }
                if let Some(Value::Array(c)) = x.get_mut("channels") {
                    c.extend(channels);
                }
            }
            None => {
                anim["samplers"] = Value::Array(samplers);
                anim["channels"] = Value::Array(channels);
                list.push(anim);
            }
        }
    }
    // The second scene's roots join the first scene.
    let roots: Vec<Value> = jb
        .get("scenes")
        .and_then(|s| s.get(jb.get("scene").and_then(Value::as_u64).unwrap_or(0) as usize))
        .and_then(|s| s.get("nodes"))
        .and_then(Value::as_array)
        .map(|r| {
            r.iter()
                .filter_map(Value::as_u64)
                .map(|i| Value::from(i + nodes))
                .collect()
        })
        .unwrap_or_default();
    let scene = ja.get("scene").and_then(Value::as_u64).unwrap_or(0) as usize;
    if let Some(Value::Array(r)) = ja
        .get_mut("scenes")
        .and_then(|s| s.get_mut(scene))
        .and_then(|s| s.get_mut("nodes"))
    {
        r.extend(roots);
    }
    // Extensions: both lists.
    for key in ["extensionsUsed", "extensionsRequired"] {
        let from_b: Vec<Value> = jb
            .get(key)
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if from_b.is_empty() {
            continue;
        }
        let list = match ja.get_mut(key) {
            Some(Value::Array(a)) => a,
            _ => {
                ja[key] = Value::Array(Vec::new());
                ja[key].as_array_mut().expect("just set")
            }
        };
        for e in from_b {
            if !list.contains(&e) {
                list.push(e);
            }
        }
    }
    if let Some(b0) = ja.get_mut("buffers").and_then(|b| b.get_mut(0)) {
        b0["byteLength"] = Value::from(out_bin.len() as u64);
    }
    let mut json = serde_json::to_vec(&ja).map_err(|e| e.to_string())?;
    json.resize(json.len().div_ceil(4) * 4, b' ');
    let total = 12 + 8 + json.len() + 8 + out_bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(&(out_bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&out_bin);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn glb(j: Value, bin: &[u8]) -> Vec<u8> {
        let mut js = serde_json::to_vec(&j).unwrap();
        js.resize(js.len().div_ceil(4) * 4, b' ');
        let mut b = bin.to_vec();
        b.resize(b.len().div_ceil(4) * 4, 0);
        let total = 12 + 8 + js.len() + 8 + b.len();
        let mut out = b"glTF".to_vec();
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(js.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&js);
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&b);
        out
    }

    fn one(name: &str) -> Value {
        json!({
            "asset": {"version": "2.0", "extras": {"who": name}},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"children": [1]}, {"mesh": 0, "skin": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}, "extras": {"index": 7}}],
            "textures": [{"source": 0, "sampler": 0}],
            "samplers": [{}],
            "images": [{"bufferView": 2, "mimeType": "image/png"}],
            "skins": [{"joints": [0], "inverseBindMatrices": 2}],
            "accessors": [{"bufferView": 0}, {"bufferView": 1}, {"bufferView": 0}, {"bufferView": 1}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 4}, {"buffer": 0, "byteOffset": 4, "byteLength": 2}, {"buffer": 0, "byteOffset": 8, "byteLength": 1}],
            "buffers": [{"byteLength": 9}],
            "animations": [{"name": "motion 1", "samplers": [{"input": 3, "output": 2}], "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}]}],
        })
    }

    #[test]
    fn merged_indices_point_past_the_first() {
        let m = merge(&glb(one("a"), &[1; 9]), &glb(one("b"), &[2; 9])).unwrap();
        let (j, bin) = chunks(&m).unwrap();
        assert_eq!(j["asset"]["extras"]["who"], "a");
        assert_eq!(j["nodes"].as_array().unwrap().len(), 4);
        assert_eq!(j["nodes"][2]["children"], json!([3]));
        assert_eq!(j["nodes"][3]["mesh"], 1);
        assert_eq!(j["nodes"][3]["skin"], 1);
        assert_eq!(j["scenes"][0]["nodes"], json!([0, 2]));
        assert_eq!(j["meshes"][1]["primitives"][0]["attributes"]["POSITION"], 4);
        assert_eq!(j["meshes"][1]["primitives"][0]["indices"], 5);
        assert_eq!(j["meshes"][1]["primitives"][0]["material"], 1);
        assert_eq!(
            j["materials"][1]["pbrMetallicRoughness"]["baseColorTexture"]["index"],
            1
        );
        assert_eq!(j["materials"][1]["extras"]["index"], 7);
        assert_eq!(j["textures"][1]["source"], 1);
        assert_eq!(j["images"][1]["bufferView"], 5);
        assert_eq!(j["skins"][1]["joints"], json!([2]));
        assert_eq!(j["bufferViews"][3]["byteOffset"], 12);
        assert_eq!(j["buffers"][0]["byteLength"], bin.len());
        assert_eq!(bin[12], 2);
        let anims = j["animations"].as_array().unwrap();
        assert_eq!(anims.len(), 1);
        assert_eq!(anims[0]["channels"][1]["sampler"], 1);
        assert_eq!(anims[0]["channels"][1]["target"]["node"], 2);
        assert_eq!(anims[0]["samplers"][1]["input"], 7);
    }
}
