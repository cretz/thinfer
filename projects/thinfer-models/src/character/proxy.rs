//! MakeHuman / MPFB2 proxy assets (`.mhclo`): meshes bound to the base mesh
//! (Anny shares MakeHuman's vertex order). Each asset vertex sits at a
//! barycentric point of three body vertices plus an offset, the offset scaled
//! by how far apart reference vertex pairs are on this body, so one asset
//! refits every body shape. `delete_verts` names the body vertices the asset
//! covers. File units are MakeHuman's (decimeters, Y up, +Z forward).

use super::Layer;
use super::subdiv::mix_skin;
use crate::anny::AnnyData;
use crate::anny::geom::{V3, add, scale};
use crate::anny::mesh::{Obj, triangulate};
use crate::anny::model::Body;

/// One asset vertex: three body vertices, their weights, and the offset
/// (MakeHuman axes, file units).
#[derive(Clone, Debug)]
pub struct Bind {
    pub v: [u32; 3],
    pub w: [f64; 3],
    pub d: V3,
}

/// A reference distance: body vertices `a`, `b` lie `size` file units apart
/// along one axis on the body the asset was made for.
#[derive(Clone, Copy, Debug)]
pub struct Scale {
    pub a: u32,
    pub b: u32,
    pub size: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Proxy {
    pub name: String,
    /// The mesh and material files, relative to the `.mhclo`.
    pub obj_file: Option<String>,
    pub material: Option<String>,
    pub binds: Vec<Bind>,
    /// MakeHuman x, y (up), z (forward) references.
    pub scale: [Option<Scale>; 3],
    pub delete: Vec<u32>,
    /// Layering order among assets (MakeHuman `z_depth`; higher is outer).
    pub z_depth: i32,
}

/// Parse a `.mhclo` (lossy UTF-8 is fine: only ASCII keys matter).
pub fn parse_mhclo(text: &str) -> Result<Proxy, String> {
    let mut p = Proxy::default();
    #[derive(PartialEq)]
    enum Section {
        None,
        Verts,
        Delete,
    }
    let mut sec = Section::None;
    for (n, line) in text.lines().enumerate() {
        let w: Vec<&str> = line.split_whitespace().collect();
        let Some(&key) = w.first() else {
            sec = Section::None;
            continue;
        };
        if key.starts_with('#') {
            continue;
        }
        let bad = |what: &str| format!("mhclo line {}: bad {what}", n + 1);
        let numeric = key.parse::<f64>().is_ok() || key == "-";
        if sec == Section::Verts && numeric {
            let f = |i: usize| w[i].parse::<f64>().map_err(|_| bad("vertex binding"));
            let u = |i: usize| w[i].parse::<u32>().map_err(|_| bad("vertex binding"));
            p.binds.push(match w.len() {
                1 => {
                    let v = u(0)?;
                    Bind {
                        v: [v; 3],
                        w: [1.0, 0.0, 0.0],
                        d: [0.0; 3],
                    }
                }
                9 => Bind {
                    v: [u(0)?, u(1)?, u(2)?],
                    w: [f(3)?, f(4)?, f(5)?],
                    d: [f(6)?, f(7)?, f(8)?],
                },
                _ => return Err(bad("vertex binding")),
            });
            continue;
        }
        if sec == Section::Delete && numeric {
            // Indices and `a - b` ranges.
            let mut prev: Option<u32> = None;
            let mut range = false;
            for tok in &w {
                if *tok == "-" {
                    range = true;
                    continue;
                }
                let v: u32 = tok.parse().map_err(|_| bad("delete_verts"))?;
                match (range, prev) {
                    (true, Some(a)) => p.delete.extend(a + 1..=v),
                    _ => p.delete.push(v),
                }
                range = false;
                prev = Some(v);
            }
            continue;
        }
        // MPFB reads these anywhere, even inside the vertex list.
        if key == "material" {
            p.material = w.get(1).map(|s| s.to_string());
            continue;
        }
        if key.starts_with("vertexboneweights") {
            continue;
        }
        sec = Section::None;
        let scale = |w: &[&str]| -> Result<Scale, String> {
            if w.len() < 4 {
                return Err(bad("scale"));
            }
            Ok(Scale {
                a: w[1].parse().map_err(|_| bad("scale"))?,
                b: w[2].parse().map_err(|_| bad("scale"))?,
                size: w[3].parse().map_err(|_| bad("scale"))?,
            })
        };
        match key {
            "name" => p.name = w.get(1).unwrap_or(&"").to_string(),
            "obj_file" => p.obj_file = w.get(1).map(|s| s.to_string()),
            "x_scale" => p.scale[0] = Some(scale(&w)?),
            "y_scale" => p.scale[1] = Some(scale(&w)?),
            "z_scale" => p.scale[2] = Some(scale(&w)?),
            "z_depth" => p.z_depth = w.get(1).and_then(|s| s.parse().ok()).unwrap_or(0),
            "verts" => sec = Section::Verts,
            "delete_verts" => sec = Section::Delete,
            _ => {}
        }
    }
    if p.binds.is_empty() {
        return Err("mhclo has no vertex bindings".into());
    }
    Ok(p)
}

/// MakeHuman axis -> Anny axis and sign (Anny: Z up, -Y forward, meters).
const AXES: [(usize, f64); 3] = [(0, 1.0), (2, 1.0), (1, -1.0)];
/// Meters per file unit when an asset names no reference distances.
const FILE_UNIT: f64 = 0.1;

impl Proxy {
    /// The asset vertex positions on `body`.
    pub fn positions(&self, body: &Body) -> Result<Vec<V3>, String> {
        let nv = body.vertices.len() as u32;
        let size = |k: usize| -> Result<f64, String> {
            let Some(s) = self.scale[k] else {
                return Ok(FILE_UNIT);
            };
            if s.a >= nv || s.b >= nv || s.size <= 0.0 {
                return Err("asset scale references are not on this body".into());
            }
            let ax = AXES[k].0;
            Ok((body.vertices[s.a as usize][ax] - body.vertices[s.b as usize][ax]).abs() / s.size)
        };
        let sizes = [size(0)?, size(1)?, size(2)?];
        self.binds
            .iter()
            .map(|b| {
                if b.v.iter().any(|&v| v >= nv) {
                    return Err("asset binds to vertices this body does not have".into());
                }
                let mut p = [0.0; 3];
                for (&v, &w) in b.v.iter().zip(&b.w) {
                    p = add(p, scale(body.vertices[v as usize], w));
                }
                for (k, &(ax, sign)) in AXES.iter().enumerate() {
                    p[ax] += sign * b.d[k] * sizes[k];
                }
                Ok(p)
            })
            .collect()
    }

    /// The fitted asset as a layer: positions on `body`, skin weights
    /// interpolated from the body, UVs from the mesh (split where they seam),
    /// the body triangles it covers hidden (every corner deleted).
    pub fn fit(
        &self,
        data: &AnnyData,
        body: &Body,
        obj: &Obj,
        look: super::Look,
    ) -> Result<Layer, String> {
        let pos = self.positions(body)?;
        if pos.len() != obj.verts.len() {
            return Err(format!(
                "asset mesh has {} vertices, its bindings {}",
                obj.verts.len(),
                pos.len()
            ));
        }
        let skin: Vec<Vec<(u32, f32)>> = self
            .binds
            .iter()
            .map(|b| {
                let st: Vec<(u32, f64)> = b.v.iter().copied().zip(b.w).collect();
                mix_skin(&st, &data.skin)
            })
            .collect();
        let mut layer = Layer {
            motion: None,
            name: self.name.clone(),
            positions: Vec::new(),
            uvs: Vec::new(),
            colors: Vec::new(),
            tris: Vec::new(),
            skin: Vec::new(),
            normals: Vec::new(),
            tangents: Vec::new(),
            anchor: Vec::new(),
            hides: Vec::new(),
            look,
        };
        let mut index = std::collections::HashMap::new();
        for name in &obj.order {
            let g = &obj.groups[name];
            let has_uv = g
                .uv_faces
                .iter()
                .zip(&g.faces)
                .all(|(u, f)| u.len() == f.len());
            let (tris, uvt) = triangulate(&pos, &g.faces, has_uv.then_some(&g.uv_faces[..]));
            for (i, t) in tris.iter().enumerate() {
                let tri = [0, 1, 2].map(|c| {
                    let v = t[c];
                    let u = uvt.get(i).map(|u| u[c]);
                    *index.entry((v, u)).or_insert_with(|| {
                        layer.positions.push(pos[v as usize]);
                        layer.skin.push(skin[v as usize].clone());
                        let b = &self.binds[v as usize];
                        layer.anchor.push(b.v.iter().copied().zip(b.w).collect());
                        layer.uvs.push(
                            u.and_then(|u| obj.uvs.get(u as usize).copied())
                                .unwrap_or([0.0; 2]),
                        );
                        (layer.positions.len() - 1) as u32
                    })
                });
                layer.tris.push(tri);
            }
        }
        let deleted: std::collections::HashSet<u32> = self.delete.iter().copied().collect();
        layer.hides = (0..data.tris.len())
            .filter(|&i| data.tris[i].iter().all(|v| deleted.contains(v)))
            .collect();
        Ok(layer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bindings_scales_and_delete_ranges() {
        let text = "# c\nname hat\nobj_file hat.obj\nx_scale 1 2 1.5\nz_depth 40\nverts 0\nmaterial hat.mhmat\n 3\n 1 2 3 0.5 0.25 0.25 0.1 0.2 0.3\n\ndelete_verts\n4 - 6 9\n";
        let p = parse_mhclo(text).unwrap();
        assert_eq!(p.name, "hat");
        assert_eq!(p.material.as_deref(), Some("hat.mhmat"));
        assert_eq!(p.binds.len(), 2);
        assert_eq!(p.binds[0].v, [3, 3, 3]);
        assert_eq!(p.binds[1].d, [0.1, 0.2, 0.3]);
        assert_eq!(p.delete, vec![4, 5, 6, 9]);
        assert_eq!(p.z_depth, 40);
        assert!(p.scale[0].is_some() && p.scale[1].is_none());
    }
}
