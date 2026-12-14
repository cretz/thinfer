//! Native renders of a GLB to PNGs.
//!
//! shot <model.glb> <out_prefix> [--views face,l45,r45,body] [--size 800x1000]
//!      [--samples 64] [--shaders <dir>] [--watch] [--photo <png> (side by side)]
//!
//! `--watch` keeps the model loaded and re-renders whenever a WGSL file in
//! `--shaders` changes (seconds per iteration, no rebuild).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use glam::{Quat, Vec3};
use thinfer_render::{Camera, Renderer, Shaders, glb};

struct Args {
    model: PathBuf,
    out: String,
    views: Vec<String>,
    size: (u32, u32),
    samples: u32,
    shaders: Option<PathBuf>,
    watch: bool,
    photo: Option<PathBuf>,
    look: Option<PathBuf>,
    low: bool,
    /// Show the file's rigging pose, not standing at ease.
    rest: bool,
}

fn args() -> Args {
    let mut it = std::env::args().skip(1);
    let model = PathBuf::from(it.next().expect("model.glb"));
    let out = it.next().expect("out prefix");
    let mut a = Args {
        model,
        out,
        views: vec!["face".into()],
        size: (800, 1000),
        samples: 64,
        shaders: None,
        watch: false,
        photo: None,
        look: None,
        low: false,
        rest: false,
    };
    while let Some(k) = it.next() {
        match k.as_str() {
            "--views" => a.views = it.next().unwrap().split(',').map(String::from).collect(),
            "--size" => {
                let s = it.next().unwrap();
                let (w, h) = s.split_once('x').unwrap();
                a.size = (w.parse().unwrap(), h.parse().unwrap());
            }
            "--samples" => a.samples = it.next().unwrap().parse().unwrap(),
            "--shaders" => a.shaders = Some(it.next().unwrap().into()),
            "--watch" => a.watch = true,
            "--photo" => a.photo = Some(it.next().unwrap().into()),
            "--look" => a.look = Some(it.next().unwrap().into()),
            "--low" => a.low = true,
            "--rest" => a.rest = true,
            o => panic!("unknown arg {o}"),
        }
    }
    a
}

fn load_shaders(dir: Option<&Path>) -> Shaders {
    let Some(d) = dir else {
        return Shaders::default();
    };
    let r = |n: &str| std::fs::read_to_string(d.join(n)).unwrap_or_else(|e| panic!("{n}: {e}"));
    Shaders {
        common: r("common.wgsl"),
        scene: r("scene.wgsl"),
        post: r("post.wgsl"),
        prefilter: r("prefilter.wgsl"),
        hair: r("hair.wgsl"),
    }
}

/// Apply a look file: `{"studio": {..}, "exposure", "sss_scale", "hair_density", "ao_radius"}`.
fn apply_look(r: &mut Renderer, path: &Path, shaders: &Shaders) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    let v: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => return println!("look: {e}"),
    };
    let f = |k: &str, d: f32| v.get(k).and_then(|x| x.as_f64()).map_or(d, |x| x as f32);
    let s = r.settings.clone();
    r.settings = thinfer_render::Settings {
        exposure: f("exposure", s.exposure),
        sss_scale: f("sss_scale", s.sss_scale),
        hair_density: f("hair_density", s.hair_density),
        ao_radius: f("ao_radius", s.ao_radius),
        tessellation: f("tessellation", s.tessellation as f32) as u32,
        hair_children: f("hair_children", s.hair_children as f32) as u32,
        fiber_width: f("fiber_width", s.fiber_width),
        hair_spread: f("hair_spread", s.hair_spread),
        ..s
    };
    if let Some(st) = v.get("studio") {
        let studio = thinfer_render::env::Studio::portrait().with_json(st);
        r.set_studio(studio, shaders);
    }
}

fn mtime(p: &Path) -> SystemTime {
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn newest(dir: &Path) -> SystemTime {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok()?.metadata().ok()?.modified().ok())
                .max()
                .unwrap_or(SystemTime::UNIX_EPOCH)
        })
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

/// Camera for a named view: face (front portrait), l45/r45 (turned), body.
fn camera(view: &str, ch: &thinfer_render::Character, aspect: f32) -> Camera {
    let (lo, hi) = ch.bounds;
    let fwd = if ch.eyes.is_empty() {
        Vec3::Z
    } else {
        let a: Vec3 = ch.eyes.iter().map(|e| e.axis).sum();
        Vec3::new(a.x, 0.0, a.z).normalize_or(Vec3::Z)
    };
    let eyes_mid = if ch.eyes.is_empty() {
        Vec3::new(0.5 * (lo.x + hi.x), hi.y - 0.12, 0.5 * (lo.z + hi.z))
    } else {
        ch.eyes.iter().map(|e| e.center).sum::<Vec3>() / ch.eyes.len() as f32
    };
    let fov = 16f32.to_radians();
    let (target, dist, yaw) = match view {
        "body" => {
            let c = 0.5 * (lo + hi);
            let hgt = (hi.y - lo.y) * 1.1;
            (
                c,
                hgt * 0.5 / (fov * 0.5).tan() / aspect.clamp(0.4, 1.0),
                15f32,
            )
        }
        "mouth" => (eyes_mid - Vec3::Y * 0.068, 0.42, 0.0),
        // Head to upper chest, as portrait photos frame it.
        "portrait" => (eyes_mid - Vec3::Y * 0.13, 1.75, 0.0),
        // Neck, collarbones and upper ribs.
        "chest" => (eyes_mid - Vec3::Y * 0.3, 1.2, 0.0),
        "eyes" => (eyes_mid, 0.36, 0.0),
        // The crown from above and in front (parting, groom direction).
        "top" => {
            let target = eyes_mid + Vec3::Y * 0.08 - fwd * 0.06;
            let eye = target + (fwd * 0.35 + Vec3::Y * 0.9).normalize() * 0.9;
            return Camera {
                eye,
                target,
                up: fwd,
                fov_y: fov,
            };
        }
        v => {
            let yaw = match v {
                "l45" => 45.0,
                "r45" => -45.0,
                "l20" => 20.0,
                "l90" => 90.0,
                "back" => 180.0,
                "r20" => -20.0,
                _ => 0.0,
            };
            (eyes_mid - Vec3::Y * 0.035, 1.05, yaw)
        }
    };
    let dir = Quat::from_rotation_y(yaw.to_radians()) * fwd;
    Camera {
        eye: target + dir * dist,
        target,
        up: Vec3::Y,
        fov_y: fov,
    }
}

fn main() {
    let a = args();
    let t0 = Instant::now();
    let bytes = std::fs::read(&a.model).expect("read model");
    let pose = if a.rest {
        glb::Pose::Rest
    } else {
        glb::Pose::AtEase
    };
    let model = glb::load(&bytes, pose).expect("load");
    println!(
        "loaded {} meshes in {:.1}s",
        model.meshes.len(),
        t0.elapsed().as_secs_f32()
    );
    for (i, m) in model.materials.iter().enumerate() {
        println!("  material {i} {:?}: {:?}", m.name, model.roles[i]);
    }
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("shot"),
        required_limits: wgpu::Limits {
            max_texture_dimension_2d: 8192,
            ..Default::default()
        },
        ..Default::default()
    }))
    .expect("device");
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    let mut shaders = load_shaders(a.shaders.as_deref());
    let mut r = Renderer::new(device, queue, &shaders);
    if a.low {
        r.settings = thinfer_render::Settings::low();
    }
    if let Some(l) = &a.look {
        apply_look(&mut r, l, &shaders);
    }
    let ch = r.upload(&model);
    for e in &ch.eyes {
        println!(
            "  eye center {:?} r {:.4} axis {:?} k {:.3}",
            e.center, e.radius, e.axis, e.k
        );
    }
    println!("uploaded in {:.1}s", t0.elapsed().as_secs_f32());
    let photo = a
        .photo
        .as_ref()
        .map(|p| image::open(p).expect("photo").to_rgba8());
    let mut stamp = a.shaders.as_deref().map(newest);
    let mut look_stamp = a.look.as_deref().map(mtime);
    loop {
        for v in &a.views {
            let t = Instant::now();
            let img = shoot(&mut r, &ch, v, a.size, a.samples);
            let img = match &photo {
                Some(p) => side_by_side(p, &img),
                None => img,
            };
            let path = format!("{}_{v}.png", a.out);
            img.save(&path).expect("save");
            println!("{path} ({:.2}s)", t.elapsed().as_secs_f32());
        }
        if !a.watch {
            break;
        }
        let dir = a.shaders.as_deref().expect("--watch needs --shaders");
        loop {
            std::thread::sleep(Duration::from_millis(250));
            if let Some(l) = &a.look {
                let m = mtime(l);
                if Some(m) != look_stamp {
                    look_stamp = Some(m);
                    std::thread::sleep(Duration::from_millis(150));
                    apply_look(&mut r, l, &shaders);
                    break;
                }
            }
            let s = newest(dir);
            if Some(s) != stamp {
                stamp = Some(s);
                std::thread::sleep(Duration::from_millis(150));
                let next = load_shaders(Some(dir));
                // A broken shader must not kill the loop: validate first.
                match check(&next) {
                    Ok(()) => {
                        shaders = next;
                        r.reload(&shaders);
                    }
                    Err(e) => println!(
                        "shader error:
{e}"
                    ),
                }
                break;
            }
        }
    }
}

/// Parse + validate the WGSL modules (naga) so a typo reports instead of panicking.
fn check(s: &Shaders) -> Result<(), String> {
    for src in [
        format!(
            "{}
{}",
            s.common, s.scene
        ),
        s.post.clone(),
        s.prefilter.clone(),
    ] {
        let m = naga::front::wgsl::parse_str(&src).map_err(|e| e.emit_to_string(&src))?;
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

fn shoot(
    r: &mut Renderer,
    ch: &thinfer_render::Character,
    view: &str,
    size: (u32, u32),
    samples: u32,
) -> image::RgbaImage {
    let cam = camera(view, ch, size.0 as f32 / size.1 as f32);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let tex = r.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("out"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view_t = tex.create_view(&Default::default());
    r.reset_accumulation();
    for _ in 0..samples {
        r.render(ch, &cam, &view_t, format, size);
        // Bound the queue (no TDR from a long chain of heavy submits).
        let _ = r.device().poll(wgpu::PollType::wait_indefinitely());
    }
    let row = (size.0 * 4).div_ceil(256) * 256;
    let buf = r.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (row * size.1) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = r.device().create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(size.1),
            },
        },
        wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
    );
    r.queue().submit([enc.finish()]);
    buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = r.device().poll(wgpu::PollType::wait_indefinitely());
    let data = buf.slice(..).get_mapped_range();
    let mut img = image::RgbaImage::new(size.0, size.1);
    for y in 0..size.1 {
        let s = (y * row) as usize;
        img.as_mut()[(y * size.0 * 4) as usize..((y + 1) * size.0 * 4) as usize]
            .copy_from_slice(&data[s..s + (size.0 * 4) as usize]);
    }
    img
}

/// Photo (scaled to the render's height) beside the render.
fn side_by_side(photo: &image::RgbaImage, render: &image::RgbaImage) -> image::RgbaImage {
    let h = render.height();
    let pw = photo.width() * h / photo.height();
    let p = image::imageops::resize(photo, pw, h, image::imageops::FilterType::Lanczos3);
    let mut out = image::RgbaImage::new(pw + render.width(), h);
    image::imageops::overlay(&mut out, &p, 0, 0);
    image::imageops::overlay(&mut out, render, pw as i64, 0);
    out
}
