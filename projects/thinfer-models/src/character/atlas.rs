//! Skin texture layout. The body keeps MakeHuman's UV layout on its own
//! sheet; the head's UV islands (face, scalp, ears, mouth) are repacked onto
//! a second sheet at [`HEAD_DENSITY`] times the body's texel density, so a
//! photo's face keeps its detail.

use crate::anny::AnnyData;

/// Body sheet edge (px).
pub const BODY_SIZE: u32 = 2048;
/// Head texels per body texel (linear).
pub const HEAD_DENSITY: f64 = 2.0;
/// An island belongs to the head when all of it lies within this of the
/// crown (m, rest template).
const HEAD_DEPTH: f64 = 0.3;
/// Gap around head islands (px), room for the bleed.
const PAD: f64 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sheet {
    Body,
    Head,
}

pub struct SkinAtlas {
    /// Per rendered triangle (`data.tris`), its sheet (skin triangles only;
    /// the rest stay on the body sheet).
    pub tri_sheet: Vec<Sheet>,
    /// Per UV index, its coordinates on its own sheet (glTF-style v up, as
    /// `data.uvs`).
    pub uv: Vec<[f64; 2]>,
    pub head_size: (u32, u32),
}

impl SkinAtlas {
    pub fn new(data: &AnnyData) -> Self {
        let skin_group = crate::anny::build::BODY_GROUPS
            .iter()
            .position(|b| *b == "body")
            .unwrap_or(0) as u8;
        // UV islands of the skin: triangles joined by shared UV indices.
        let nu = data.uvs.len();
        let mut parent: Vec<u32> = (0..nu as u32).collect();
        fn find(p: &mut [u32], mut a: u32) -> u32 {
            while p[a as usize] != a {
                p[a as usize] = p[p[a as usize] as usize];
                a = p[a as usize];
            }
            a
        }
        let skin: Vec<usize> = (0..data.tris.len())
            .filter(|&i| data.tri_group[i] == skin_group)
            .collect();
        for &i in &skin {
            let [a, b, c] = data.uv_tris[i];
            for (x, y) in [(a, b), (b, c)] {
                let (rx, ry) = (find(&mut parent, x), find(&mut parent, y));
                parent[rx as usize] = ry;
            }
        }
        let crown = skin
            .iter()
            .flat_map(|&i| data.tris[i])
            .map(|v| data.template[v as usize][2])
            .fold(f64::NEG_INFINITY, f64::max);
        // Per island: lowest point, UV bounds.
        struct Island {
            low: f64,
            lo: [f64; 2],
            hi: [f64; 2],
        }
        let mut islands: std::collections::BTreeMap<u32, Island> = Default::default();
        for &i in &skin {
            let root = find(&mut parent, data.uv_tris[i][0]);
            let e = islands.entry(root).or_insert(Island {
                low: f64::INFINITY,
                lo: [f64::INFINITY; 2],
                hi: [f64::NEG_INFINITY; 2],
            });
            for (&v, &u) in data.tris[i].iter().zip(&data.uv_tris[i]) {
                e.low = e.low.min(data.template[v as usize][2]);
                let uv = data.uvs[u as usize];
                for (k, &c) in uv.iter().enumerate() {
                    e.lo[k] = e.lo[k].min(c);
                    e.hi[k] = e.hi[k].max(c);
                }
            }
        }
        // Head islands, tallest first: the first fills a column, the rest
        // stack in further columns.
        let px = BODY_SIZE as f64 * HEAD_DENSITY;
        let mut head: Vec<(u32, &Island)> = islands
            .iter()
            .filter(|(_, is)| is.low > crown - HEAD_DEPTH)
            .map(|(r, is)| (*r, is))
            .collect();
        head.sort_by(|a, b| (b.1.hi[1] - b.1.lo[1]).total_cmp(&(a.1.hi[1] - a.1.lo[1])));
        let height = head
            .first()
            .map_or(0.0, |(_, is)| (is.hi[1] - is.lo[1]) * px + 2.0 * PAD);
        // Island offsets (px, y down from the top) on the head sheet.
        let mut place: std::collections::HashMap<u32, [f64; 2]> = Default::default();
        let (mut col_x, mut col_w, mut y) = (PAD, 0.0f64, PAD);
        for (r, is) in &head {
            let (w, h) = ((is.hi[0] - is.lo[0]) * px, (is.hi[1] - is.lo[1]) * px);
            if y + h + PAD > height && y > PAD {
                col_x += col_w + PAD;
                col_w = 0.0;
                y = PAD;
            }
            place.insert(*r, [col_x, y]);
            col_w = col_w.max(w);
            y += h + PAD;
        }
        let width = col_x + col_w + PAD;
        let round4 = |v: f64| (v.ceil() as u32).div_ceil(4) * 4;
        let head_size = (round4(width), round4(height));
        let (hw, hh) = (head_size.0 as f64, head_size.1 as f64);
        let mut uv = data.uvs.clone();
        for (u, out) in uv.iter_mut().enumerate() {
            let r = find(&mut parent, u as u32);
            if let (Some(o), Some(is)) = (place.get(&r), islands.get(&r)) {
                // Island top-left (u min, v max) goes to the offset.
                let x = o[0] + (out[0] - is.lo[0]) * px;
                let y = o[1] + (is.hi[1] - out[1]) * px;
                *out = [x / hw, 1.0 - y / hh];
            }
        }
        let tri_sheet = (0..data.tris.len())
            .map(|i| {
                let r = find(&mut parent, data.uv_tris[i][0]);
                if data.tri_group[i] == skin_group && place.contains_key(&r) {
                    Sheet::Head
                } else {
                    Sheet::Body
                }
            })
            .collect();
        Self {
            tri_sheet,
            uv,
            head_size,
        }
    }

    /// A sheet's size in pixels.
    pub fn size(&self, sheet: Sheet) -> (u32, u32) {
        match sheet {
            Sheet::Body => (BODY_SIZE, BODY_SIZE),
            Sheet::Head => self.head_size,
        }
    }
}
