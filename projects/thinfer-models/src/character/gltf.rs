//! Minimal glTF 2.0 binary (GLB) writer: one buffer, accessors, embedded PNG
//! images, PBR materials, skinned meshes with morph targets, node
//! hierarchies and sampled animations. Enough for game-ready characters.
//! Materials may use the KHR clearcoat / sheen / specular / volume /
//! diffuse-transmission extensions (skin, eyes, cloth) so engines pick
//! matching shaders; each degrades to plain PBR where unsupported.

use serde_json::{Value, json};

const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;
const FLOAT: u32 = 5126;
const UNSIGNED_SHORT: u32 = 5123;
const UNSIGNED_INT: u32 = 5125;
const UNSIGNED_BYTE: u32 = 5121;

#[derive(Default)]
pub struct Gltf {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
    images: Vec<Value>,
    textures: Vec<Value>,
    samplers: Vec<Value>,
    materials: Vec<Value>,
    /// Extensions the materials use.
    extensions: std::collections::BTreeSet<&'static str>,
    meshes: Vec<Value>,
    nodes: Vec<Value>,
    skins: Vec<Value>,
    animations: Vec<Value>,
    scene_roots: Vec<usize>,
    extras: Option<Value>,
    /// Embedded images by content (one copy of a texture shared by materials).
    by_content: std::collections::HashMap<u64, usize>,
}

/// A material: base color factor/texture, roughness (factor x map),
/// optional normal map, alpha mode, and the optional extension lobes.
#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub color: [f32; 4],
    pub texture: Option<usize>,
    pub normal: Option<usize>,
    /// glTF metallic-roughness texture (roughness in G, metal in B).
    pub roughness_map: Option<usize>,
    /// Strength of the ambient occlusion in the roughness map's red channel
    /// (glTF ORM packing); `None` = no occlusion map.
    pub occlusion: Option<f32>,
    pub roughness: f32,
    pub metallic: f32,
    /// `"OPAQUE"`, `"MASK"` or `"BLEND"`.
    pub alpha: &'static str,
    /// `MASK` threshold.
    pub cutoff: f32,
    pub double_sided: bool,
    /// Specular strength (KHR_materials_specular; 1 = F0 0.04).
    pub specular: Option<f32>,
    /// A clear wet coat of this roughness (KHR_materials_clearcoat).
    pub clearcoat: Option<f32>,
    /// Fabric sheen color and roughness (KHR_materials_sheen).
    pub sheen: Option<([f32; 3], f32)>,
    /// Light passing through thin flesh (KHR_materials_diffuse_transmission
    /// plus KHR_materials_volume thickness for its tint).
    pub scatter: Option<Scatter>,
    /// Anisotropic highlight (KHR_materials_anisotropy): strength (0..1) and
    /// the direction's rotation (rad) from the primitive's tangent.
    pub anisotropy: Option<(f32, f32)>,
    /// Application data in the material's `extras` (other importers ignore
    /// it), e.g. a hair's curl for renderers that grow fibers.
    pub extras: Option<Value>,
}

/// Subsurface hint for skin.
#[derive(Clone, Copy, Debug)]
pub struct Scatter {
    pub factor: f32,
    pub color: [f32; 3],
    /// Typical thickness (m) and the color light takes over a meter of it.
    pub thickness: f32,
    pub attenuation: [f32; 3],
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: String::new(),
            color: [1.0; 4],
            texture: None,
            normal: None,
            roughness_map: None,
            occlusion: None,
            roughness: 0.6,
            metallic: 0.0,
            alpha: "OPAQUE",
            cutoff: 0.5,
            double_sided: false,
            specular: None,
            clearcoat: None,
            sheen: None,
            scatter: None,
            anisotropy: None,
            extras: None,
        }
    }
}

/// One mesh primitive's per-vertex data (shared vertex arrays are fine).
pub struct Primitive {
    pub positions: usize,
    pub normals: Option<usize>,
    pub uvs: Option<usize>,
    /// `TANGENT` (xyz + handedness w).
    pub tangents: Option<usize>,
    /// `COLOR_0` (linear RGB, multiplies the base color).
    pub colors: Option<usize>,
    pub joints: Option<usize>,
    pub weights: Option<usize>,
    pub indices: usize,
    pub material: usize,
    /// Morph targets, one per target.
    pub targets: Vec<Target>,
}

/// One morph target of a primitive: its position deltas' accessor and,
/// optionally, its normal deltas'.
#[derive(Clone, Copy)]
pub struct Target {
    pub position: usize,
    pub normal: Option<usize>,
}

impl Target {
    /// A target that moves the positions only.
    pub fn positions(position: usize) -> Target {
        Target {
            position,
            normal: None,
        }
    }
}

impl Gltf {
    fn view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let mut v = json!({"buffer": 0, "byteOffset": self.bin.len(), "byteLength": bytes.len()});
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        self.bin.extend_from_slice(bytes);
        self.views.push(v);
        self.views.len() - 1
    }

    fn accessor(
        &mut self,
        view: usize,
        ct: u32,
        count: usize,
        ty: &str,
        minmax: Option<(Vec<f32>, Vec<f32>)>,
    ) -> usize {
        let mut a = json!({"bufferView": view, "componentType": ct, "count": count, "type": ty});
        if let Some((lo, hi)) = minmax {
            a["min"] = json!(lo);
            a["max"] = json!(hi);
        }
        self.accessors.push(a);
        self.accessors.len() - 1
    }

    /// Float vertex attribute (or animation data) of `n`-component elements.
    pub fn floats(&mut self, data: &[f32], n: usize, vertex: bool, with_bounds: bool) -> usize {
        let ty = match n {
            1 => "SCALAR",
            2 => "VEC2",
            3 => "VEC3",
            4 => "VEC4",
            16 => "MAT4",
            _ => panic!("unsupported component count {n}"),
        };
        let count = data.len() / n;
        let bounds = with_bounds.then(|| {
            let mut lo = vec![f32::INFINITY; n];
            let mut hi = vec![f32::NEG_INFINITY; n];
            for e in data.chunks(n) {
                for k in 0..n {
                    lo[k] = lo[k].min(e[k]);
                    hi[k] = hi[k].max(e[k]);
                }
            }
            (lo, hi)
        });
        let v = self.view(bytemuck::cast_slice(data), vertex.then_some(ARRAY_BUFFER));
        self.accessor(v, FLOAT, count, ty, bounds)
    }

    /// A sparse VEC3 float accessor of `count` elements: zero except at
    /// `idx` (ascending) where it takes `values` (morph target deltas).
    pub fn sparse_vec3(&mut self, count: usize, idx: &[u32], values: &[[f32; 3]]) -> usize {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in values.iter().chain(std::iter::once(&[0.0f32; 3])) {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        let mut a =
            json!({"componentType": FLOAT, "count": count, "type": "VEC3", "min": lo, "max": hi});
        if !idx.is_empty() {
            let iv = self.view(bytemuck::cast_slice(idx), None);
            let vv = self.view(bytemuck::cast_slice(values), None);
            a["sparse"] = json!({
                "count": idx.len(),
                "indices": {"bufferView": iv, "componentType": UNSIGNED_INT},
                "values": {"bufferView": vv},
            });
        }
        self.accessors.push(a);
        self.accessors.len() - 1
    }

    pub fn joints4(&mut self, data: &[[u16; 4]]) -> usize {
        let v = self.view(bytemuck::cast_slice(data), Some(ARRAY_BUFFER));
        self.accessor(v, UNSIGNED_SHORT, data.len(), "VEC4", None)
    }

    pub fn weights4_u8(&mut self, data: &[[u8; 4]]) -> usize {
        let v = self.view(bytemuck::cast_slice(data), Some(ARRAY_BUFFER));
        let a = self.accessor(v, UNSIGNED_BYTE, data.len(), "VEC4", None);
        self.accessors[a]["normalized"] = json!(true);
        a
    }

    pub fn indices(&mut self, data: &[u32]) -> usize {
        let v = self.view(bytemuck::cast_slice(data), Some(ELEMENT_ARRAY_BUFFER));
        self.accessor(v, UNSIGNED_INT, data.len(), "SCALAR", None)
    }

    /// An embedded PNG or JPEG image as a texture (repeat wrap, trilinear).
    /// A texture of an embedded PNG/JPEG; identical bytes share one texture.
    pub fn png_texture(&mut self, png: &[u8], name: &str) -> usize {
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            png.hash(&mut h);
            h.finish()
        };
        if let Some(&t) = self.by_content.get(&key) {
            return t;
        }
        let mime = if png.starts_with(&[0xff, 0xd8]) {
            "image/jpeg"
        } else {
            "image/png"
        };
        if self.samplers.is_empty() {
            self.samplers.push(
                json!({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}),
            );
        }
        let v = self.view(png, None);
        self.images
            .push(json!({"bufferView": v, "mimeType": mime, "name": name}));
        self.textures
            .push(json!({"source": self.images.len() - 1, "sampler": 0}));
        self.by_content.insert(key, self.textures.len() - 1);
        self.textures.len() - 1
    }

    pub fn material(&mut self, m: &Material) -> usize {
        let mut pbr = json!({
            "baseColorFactor": m.color,
            "metallicFactor": m.metallic,
            "roughnessFactor": m.roughness,
        });
        if let Some(t) = m.texture {
            pbr["baseColorTexture"] = json!({"index": t});
        }
        let mut v = json!({
            "name": m.name,
            "pbrMetallicRoughness": pbr,
            "alphaMode": m.alpha,
            "doubleSided": m.double_sided,
        });
        if m.alpha == "MASK" {
            v["alphaCutoff"] = json!(m.cutoff);
        }
        if let Some(n) = m.normal {
            v["normalTexture"] = json!({"index": n});
        }
        if let Some(t) = m.roughness_map {
            v["pbrMetallicRoughness"]["metallicRoughnessTexture"] = json!({"index": t});
            // The same texture's red channel holds ambient occlusion.
            if let Some(s) = m.occlusion {
                v["occlusionTexture"] = json!({"index": t, "strength": s});
            }
        }
        let mut ext: Vec<(&'static str, Value)> = Vec::new();
        if let Some(f) = m.specular {
            ext.push(("KHR_materials_specular", json!({"specularFactor": f})));
        }
        if let Some(r) = m.clearcoat {
            ext.push((
                "KHR_materials_clearcoat",
                json!({"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": r}),
            ));
        }
        if let Some((c, r)) = m.sheen {
            ext.push((
                "KHR_materials_sheen",
                json!({"sheenColorFactor": c, "sheenRoughnessFactor": r}),
            ));
        }
        if let Some(s) = m.scatter {
            ext.push((
                "KHR_materials_diffuse_transmission",
                json!({"diffuseTransmissionFactor": s.factor, "diffuseTransmissionColorFactor": s.color}),
            ));
            ext.push((
                "KHR_materials_volume",
                json!({"thicknessFactor": s.thickness, "attenuationDistance": 1.0, "attenuationColor": s.attenuation}),
            ));
        }
        if let Some((s, r)) = m.anisotropy {
            ext.push((
                "KHR_materials_anisotropy",
                json!({"anisotropyStrength": s, "anisotropyRotation": r}),
            ));
        }
        if let Some(x) = &m.extras {
            v["extras"] = x.clone();
        }
        if !ext.is_empty() {
            self.extensions.extend(ext.iter().map(|(k, _)| *k));
            v["extensions"] =
                Value::Object(ext.into_iter().map(|(k, x)| (k.to_string(), x)).collect());
        }
        self.materials.push(v);
        self.materials.len() - 1
    }

    pub fn mesh(&mut self, name: &str, prims: &[Primitive], target_names: &[String]) -> usize {
        let ps: Vec<Value> = prims
            .iter()
            .map(|p| {
                let mut attrs = json!({"POSITION": p.positions});
                for (k, v) in [
                    ("NORMAL", p.normals),
                    ("TEXCOORD_0", p.uvs),
                    ("TANGENT", p.tangents),
                    ("COLOR_0", p.colors),
                    ("JOINTS_0", p.joints),
                    ("WEIGHTS_0", p.weights),
                ] {
                    if let Some(v) = v {
                        attrs[k] = json!(v);
                    }
                }
                let mut o =
                    json!({"attributes": attrs, "indices": p.indices, "material": p.material});
                if !p.targets.is_empty() {
                    o["targets"] = json!(
                        p.targets
                            .iter()
                            .map(|t| match t.normal {
                                Some(n) => json!({"POSITION": t.position, "NORMAL": n}),
                                None => json!({"POSITION": t.position}),
                            })
                            .collect::<Vec<_>>()
                    );
                }
                o
            })
            .collect();
        let mut m = json!({"name": name, "primitives": ps});
        if !target_names.is_empty() {
            m["extras"] = json!({"targetNames": target_names});
            m["weights"] = json!(vec![0.0; target_names.len()]);
        }
        self.meshes.push(m);
        self.meshes.len() - 1
    }

    /// A node with local translation / rotation (xyzw quaternion).
    pub fn node(&mut self, name: &str, t: [f32; 3], q: [f32; 4]) -> usize {
        self.nodes
            .push(json!({"name": name, "translation": t, "rotation": q}));
        self.nodes.len() - 1
    }

    pub fn mesh_node(&mut self, name: &str, mesh: usize, skin: Option<usize>) -> usize {
        let mut n = json!({"name": name, "mesh": mesh});
        if let Some(s) = skin {
            n["skin"] = json!(s);
        }
        self.nodes.push(n);
        self.nodes.len() - 1
    }

    pub fn set_children(&mut self, node: usize, children: &[usize]) {
        if !children.is_empty() {
            self.nodes[node]["children"] = json!(children);
        }
    }

    /// Application data stored in `asset.extras`.
    pub fn set_extras(&mut self, v: Value) {
        self.extras = Some(v);
    }

    pub fn root(&mut self, node: usize) {
        self.scene_roots.push(node);
    }

    /// A skin over `joints` with column-major inverse bind matrices.
    pub fn skin(&mut self, joints: &[usize], inverse_bind: &[[f32; 16]], skeleton: usize) -> usize {
        let flat: Vec<f32> = inverse_bind.iter().flatten().copied().collect();
        let a = self.floats(&flat, 16, false, false);
        self.skins
            .push(json!({"joints": joints, "inverseBindMatrices": a, "skeleton": skeleton}));
        self.skins.len() - 1
    }

    /// A linearly sampled animation: `times` shared; per channel a node,
    /// path (`"translation"`/`"rotation"`/`"weights"`) and flat values.
    pub fn animation(
        &mut self,
        name: &str,
        times: &[f32],
        channels: &[(usize, &str, Vec<f32>)],
    ) -> usize {
        let input = self.floats(times, 1, false, true);
        let mut samplers = Vec::new();
        let mut chans = Vec::new();
        for (node, path, values) in channels {
            let n = match *path {
                "rotation" => 4,
                "weights" => 1,
                _ => 3,
            };
            let out = self.floats(values, n, false, false);
            samplers.push(json!({"input": input, "output": out, "interpolation": "LINEAR"}));
            chans.push(
                json!({"sampler": samplers.len() - 1, "target": {"node": node, "path": path}}),
            );
        }
        self.animations
            .push(json!({"name": name, "samplers": samplers, "channels": chans}));
        self.animations.len() - 1
    }

    /// Serialize to GLB bytes.
    pub fn glb(mut self, generator: &str) -> Vec<u8> {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let mut doc = json!({
            "asset": {"version": "2.0", "generator": generator},
            "scene": 0,
            "scenes": [{"nodes": self.scene_roots}],
            "buffers": [{"byteLength": self.bin.len()}],
            "bufferViews": self.views,
            "accessors": self.accessors,
            "nodes": self.nodes,
        });
        if let Some(x) = self.extras {
            // Attribution the parts' licenses ask for, where every glTF
            // reader shows it (the standard copyright field).
            if let Some(c) = x.get("credits").and_then(Value::as_array) {
                let lines: Vec<&str> = c.iter().filter_map(Value::as_str).collect();
                if !lines.is_empty() {
                    doc["asset"]["copyright"] = json!(lines.join("; "));
                }
            }
            doc["asset"]["extras"] = x;
        }
        if !self.extensions.is_empty() {
            doc["extensionsUsed"] = json!(self.extensions);
        }
        for (k, v) in [
            ("images", self.images),
            ("textures", self.textures),
            ("samplers", self.samplers),
            ("materials", self.materials),
            ("meshes", self.meshes),
            ("skins", self.skins),
            ("animations", self.animations),
        ] {
            if !v.is_empty() {
                doc[k] = Value::Array(v);
            }
        }
        let mut js = serde_json::to_vec(&doc).expect("json");
        while !js.len().is_multiple_of(4) {
            js.push(b' ');
        }
        let total = 12 + 8 + js.len() + 8 + self.bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(js.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&js);
        out.extend_from_slice(&(self.bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&self.bin);
        out
    }
}
