//! Text asset parsers for the MakeHuman / MPFB2 data shipped with Anny:
//! Wavefront OBJ (with face groups) and sparse vertex-offset targets.

use std::collections::HashMap;

use super::geom::V3;

/// One OBJ face group: polygons (3 or 4 corners) and their texture indices.
#[derive(Clone, Debug, Default)]
pub struct Group {
    pub faces: Vec<Vec<u32>>,
    pub uv_faces: Vec<Vec<u32>>,
}

#[derive(Clone, Debug, Default)]
pub struct Obj {
    pub verts: Vec<V3>,
    pub uvs: Vec<[f64; 2]>,
    /// Groups by name in first-appearance order (`order`); faces before any
    /// `g` line land in `noname`. A repeated `g` appends to its group.
    pub groups: HashMap<String, Group>,
    pub order: Vec<String>,
}

impl Obj {
    pub fn group(&self, name: &str) -> Option<&Group> {
        self.groups.get(name)
    }
}

/// Parse an OBJ the way Anny's `load_obj_file` does: the first object only,
/// 1-based `v/vt` face corners.
pub fn parse_obj(text: &str) -> Result<Obj, String> {
    let mut o = Obj::default();
    let mut current = "noname".to_string();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        let mut it = line.split_whitespace();
        let Some(tag) = it.next() else { continue };
        let bad = |what: &str| format!("obj line {}: bad {what}", n + 1);
        match tag {
            "o" if !o.verts.is_empty() => break,
            "v" => {
                let c: Vec<f64> = it
                    .map(|x| x.parse().map_err(|_| bad("vertex")))
                    .collect::<Result<_, _>>()?;
                if c.len() != 3 {
                    return Err(bad("vertex"));
                }
                o.verts.push([c[0], c[1], c[2]]);
            }
            "vt" => {
                let c: Vec<f64> = it
                    .map(|x| x.parse().map_err(|_| bad("uv")))
                    .collect::<Result<_, _>>()?;
                // `vt u v` or `vt u v w` (the w is unused).
                if !(2..=3).contains(&c.len()) {
                    return Err(bad("uv"));
                }
                o.uvs.push([c[0], c[1]]);
            }
            "g" => {
                current = it.next().unwrap_or("noname").to_string();
            }
            "f" => {
                let mut vs = Vec::with_capacity(4);
                let mut ts = Vec::with_capacity(4);
                for corner in it {
                    let mut parts = corner.split('/');
                    let v: u32 = parts
                        .next()
                        .and_then(|x| x.parse().ok())
                        .ok_or_else(|| bad("face"))?;
                    vs.push(v - 1);
                    if let Some(t) = parts.next().filter(|t| !t.is_empty()) {
                        ts.push(t.parse::<u32>().map_err(|_| bad("face"))? - 1);
                    }
                }
                if !o.groups.contains_key(&current) {
                    o.order.push(current.clone());
                }
                let g = o.groups.entry(current.clone()).or_default();
                g.faces.push(vs);
                g.uv_faces.push(ts);
            }
            _ => {}
        }
    }
    Ok(o)
}

/// A MakeHuman target: sparse `(vertex, offset)` rows in file units.
pub fn parse_target(text: &str) -> Result<Vec<(u32, V3)>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let bad = || format!("target line {}: expected `id dx dy dz`", n + 1);
        if f.len() != 4 {
            return Err(bad());
        }
        let id: u32 = f[0].parse().map_err(|_| bad())?;
        let d: Vec<f64> = f[1..]
            .iter()
            .map(|x| x.parse().map_err(|_| bad()))
            .collect::<Result<_, _>>()?;
        out.push((id, [d[0], d[1], d[2]]));
    }
    Ok(out)
}

/// Split a quad along its shorter diagonal (Anny `_split_quad`; ties take the
/// second split, `diag1 < diag2` being strict).
pub fn split_quad(verts: &[V3], q: [u32; 4]) -> [[u32; 3]; 2] {
    let [a, b, c, d] = q;
    let len =
        |i: u32, j: u32| super::geom::norm(super::geom::sub(verts[i as usize], verts[j as usize]));
    if len(a, c) < len(b, d) {
        [[a, b, c], [c, d, a]]
    } else {
        [[a, b, d], [d, b, c]]
    }
}

/// Triangulate polygons (triangles pass through, quads split, larger ones
/// fanned), carrying the matching texture-index polygons when given.
pub fn triangulate(
    verts: &[V3],
    faces: &[Vec<u32>],
    uv_faces: Option<&[Vec<u32>]>,
) -> (Vec<[u32; 3]>, Vec<[u32; 3]>) {
    let mut tris = Vec::with_capacity(faces.len() * 2);
    let mut uv_tris = Vec::new();
    for (i, f) in faces.iter().enumerate() {
        let uv = uv_faces.map(|u| &u[i]);
        match f.len() {
            3 => {
                tris.push([f[0], f[1], f[2]]);
                if let Some(u) = uv {
                    uv_tris.push([u[0], u[1], u[2]]);
                }
            }
            4 => {
                let q = [f[0], f[1], f[2], f[3]];
                let [t1, t2] = split_quad(verts, q);
                tris.push(t1);
                tris.push(t2);
                if let Some(u) = uv {
                    // Same corner pattern as the vertex split.
                    let first = t1 == [q[0], q[1], q[2]];
                    if first {
                        uv_tris.push([u[0], u[1], u[2]]);
                        uv_tris.push([u[2], u[3], u[0]]);
                    } else {
                        uv_tris.push([u[0], u[1], u[3]]);
                        uv_tris.push([u[3], u[1], u[2]]);
                    }
                }
            }
            n if n > 4 => {
                // Larger polygons (community assets): a fan.
                for k in 1..n - 1 {
                    tris.push([f[0], f[k], f[k + 1]]);
                    if let Some(u) = uv {
                        uv_tris.push([u[0], u[k], u[k + 1]]);
                    }
                }
            }
            _ => {}
        }
    }
    (tris, uv_tris)
}
