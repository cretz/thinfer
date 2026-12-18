//! Studio lighting: a few softboxes plus a dim backdrop. The softboxes light
//! diffuse/transmission analytically (shadowed) and appear in the environment
//! map for reflections and catchlights; the backdrop alone gives the ambient
//! irradiance (SH9), so no light is counted twice.

use glam::Vec3;
use serde_json::Value;

/// A round softbox seen from the subject.
#[derive(Clone, Copy, Debug)]
pub struct Softbox {
    /// Unit direction from the subject toward the box.
    pub dir: Vec3,
    /// Angular radius (rad).
    pub radius: f32,
    /// Linear RGB irradiance it gives a surface facing it.
    pub irradiance: Vec3,
    /// Casts shadows (the key).
    pub shadows: bool,
}

#[derive(Clone, Debug)]
pub struct Studio {
    pub boxes: Vec<Softbox>,
    /// Backdrop radiance above / below the horizon.
    pub sky: Vec3,
    pub ground: Vec3,
    /// Background color behind the subject (linear).
    pub background: Vec3,
}

fn dir(azimuth_deg: f32, elevation_deg: f32) -> Vec3 {
    let (a, e) = (azimuth_deg.to_radians(), elevation_deg.to_radians());
    // Azimuth 0 = in front of the subject (+Z), positive = subject's left (+X).
    Vec3::new(a.sin() * e.cos(), e.sin(), a.cos() * e.cos())
}

impl Studio {
    /// The same rig turned `yaw` (rad) about the vertical axis, as a
    /// camera orbiting by it turns: a viewer's lights stay where the
    /// photographer's are, on the side being looked at (fixed, the back of a
    /// portrait-lit body saw only the dark room).
    pub fn turned(&self, yaw: f32) -> Studio {
        let q = glam::Quat::from_rotation_y(yaw);
        Studio {
            boxes: self
                .boxes
                .iter()
                .map(|b| Softbox {
                    dir: q * b.dir,
                    ..*b
                })
                .collect(),
            ..self.clone()
        }
    }

    /// Portrait (beauty) studio, matched to a beauty portrait (sD): a key
    /// small enough to make a catchlight (about the photo's: 11 o'clock,
    /// halfway out the iris, so ~25 deg to the camera's left and 35 up, ~18
    /// deg across), large dim fills for the soft shadows, a little bounce
    /// from below, and a dark room (ambient comes from the boxes, so shadowed
    /// skin reflects no grey haze). Against the photo by the face parse:
    /// hair contrast (p90 / p10 luminance) 6.0 vs 6.1, saturation 0.46 vs
    /// 0.46; the 55 deg key it replaces at the camera, with strong fills, gave
    /// 2.5 and flat skin (1.5 vs 3.6) and no catchlight at all.
    pub fn portrait() -> Studio {
        let bx = |az: f32, el: f32, r: f32, e: f32, shadows| Softbox {
            dir: dir(az, el),
            radius: r.to_radians(),
            // White: the photo-derived textures keep the photo's light color
            // (delighting takes out its shading, not its tint).
            irradiance: Vec3::splat(e),
            shadows,
        };
        Studio {
            boxes: vec![
                bx(-25.0, 35.0, 18.0, 3.8, true),
                bx(45.0, 15.0, 45.0, 0.45, false),
                bx(0.0, 0.0, 60.0, 0.4, false),
                bx(0.0, -40.0, 40.0, 0.25, false),
            ],
            sky: Vec3::splat(0.1),
            ground: Vec3::splat(0.08),
            background: Vec3::new(0.62, 0.62, 0.63),
        }
    }

    /// From JSON: `{"boxes": [{"azimuth", "elevation", "radius" (deg), "irradiance": [r,g,b] | x,
    /// "shadows"}], "sky", "ground", "background": [r,g,b]}`; missing fields keep `self`'s.
    pub fn with_json(&self, v: &Value) -> Studio {
        let rgb = |v: Option<&Value>, d: Vec3| match v {
            Some(Value::Array(a)) if a.len() == 3 => Vec3::new(
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
            ),
            Some(Value::Number(n)) => Vec3::splat(n.as_f64().unwrap_or(0.0) as f32),
            _ => d,
        };
        let num =
            |b: &Value, k: &str, d: f32| b.get(k).and_then(Value::as_f64).map_or(d, |x| x as f32);
        let mut s = self.clone();
        if let Some(Value::Array(bs)) = v.get("boxes") {
            s.boxes = bs
                .iter()
                .enumerate()
                .map(|(i, b)| Softbox {
                    dir: dir(num(b, "azimuth", 0.0), num(b, "elevation", 0.0)),
                    radius: num(b, "radius", 15.0).to_radians(),
                    irradiance: rgb(b.get("irradiance"), Vec3::ONE),
                    shadows: b.get("shadows").and_then(Value::as_bool).unwrap_or(i == 0),
                })
                .collect();
        }
        s.sky = rgb(v.get("sky"), s.sky);
        s.ground = rgb(v.get("ground"), s.ground);
        s.background = rgb(v.get("background"), s.background);
        s
    }

    /// Backdrop radiance (no boxes).
    pub fn backdrop(&self, d: Vec3) -> Vec3 {
        let t = (d.y * 0.5 + 0.5).clamp(0.0, 1.0);
        let t = t * t * (3.0 - 2.0 * t);
        self.ground.lerp(self.sky, t)
    }

    /// Full environment radiance (backdrop + boxes with soft edges).
    pub fn radiance(&self, d: Vec3) -> Vec3 {
        let mut c = self.backdrop(d);
        for b in &self.boxes {
            let cos_r = b.radius.cos();
            let solid = 2.0 * std::f32::consts::PI * (1.0 - cos_r);
            let x = d.dot(b.dir);
            if x > cos_r {
                let t = ((x - cos_r) / ((1.0 - cos_r) * 0.25)).min(1.0);
                c += b.irradiance / solid * t;
            }
        }
        c
    }

    /// SH9 irradiance coefficients of the backdrop (cosine-convolved,
    /// evaluated as `sum c_i * Y_i(n)`), linear RGB.
    pub fn sh9(&self) -> [Vec3; 9] {
        let mut c = [Vec3::ZERO; 9];
        let (nt, np) = (64, 128);
        let mut wsum = 0.0;
        for i in 0..nt {
            let th = (i as f32 + 0.5) / nt as f32 * std::f32::consts::PI;
            for j in 0..np {
                let ph = (j as f32 + 0.5) / np as f32 * 2.0 * std::f32::consts::PI;
                let d = Vec3::new(th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin());
                let w = th.sin();
                let l = self.backdrop(d);
                for (k, y) in sh_basis(d).iter().enumerate() {
                    c[k] += l * (y * w);
                }
                wsum += w;
            }
        }
        let norm = 4.0 * std::f32::consts::PI / wsum;
        // Cosine lobe convolution (Ramamoorthi-Hanrahan), divided by pi to
        // give irradiance / pi (the Lambert outgoing radiance for albedo 1).
        let a = [
            std::f32::consts::PI,
            2.0 * std::f32::consts::FRAC_PI_3,
            2.0 * std::f32::consts::FRAC_PI_3,
            2.0 * std::f32::consts::FRAC_PI_3,
            std::f32::consts::FRAC_PI_4,
            std::f32::consts::FRAC_PI_4,
            std::f32::consts::FRAC_PI_4,
            std::f32::consts::FRAC_PI_4,
            std::f32::consts::FRAC_PI_4,
        ];
        for k in 0..9 {
            c[k] *= norm * a[k] / std::f32::consts::PI;
        }
        c
    }
}

/// Direction through texel (u, v) in [-1, 1] of a cube face (WebGPU layout).
pub fn cube_dir(face: u32, u: f32, v: f32) -> Vec3 {
    match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    }
}

fn sh_basis(d: Vec3) -> [f32; 9] {
    [
        0.282_095,
        0.488_603 * d.y,
        0.488_603 * d.z,
        0.488_603 * d.x,
        1.092_548 * d.x * d.y,
        1.092_548 * d.y * d.z,
        0.315_392 * (3.0 * d.z * d.z - 1.0),
        1.092_548 * d.x * d.z,
        0.546_274 * (d.x * d.x - d.y * d.y),
    ]
}

/// f32 -> IEEE half bits (round to nearest, no NaN payloads needed here).
pub fn f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let h = sign as u32 | ((exp as u32) << 10) | (man >> 13);
    (h + ((man >> 12) & 1)) as u16
}
