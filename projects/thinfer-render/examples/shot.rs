//! Native renders of a GLB to PNGs.
//!
//! shot <model.glb> <out_prefix> [--views face,l45,r45,body] [--size 800x1000]
//!      [--samples N (default: the viewer's)] [--shaders <dir>] [--watch] [--photo <png> (side by side)] [--pitch deg]
//!      [--gaze camera (the eyes look into the lens, as a portrait's subject does)]
//!
//! `--watch` keeps the model loaded and re-renders whenever a WGSL file in
//! `--shaders` changes (seconds per iteration, no rebuild).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use thinfer_render::{Renderer, Shaders, glb, views};

struct Args {
    model: PathBuf,
    out: String,
    views: Vec<String>,
    size: (u32, u32),
    samples: u32,
    shaders: Option<PathBuf>,
    watch: bool,
    photo: Option<PathBuf>,
    /// Camera elevation (deg, + above): match a photo's camera.
    pitch: f32,
    look: Option<PathBuf>,
    /// Quality tier (`Settings::tier`: high, low, lowest).
    quality: String,
    /// Pose by this clip (index) at `t` seconds.
    clip: Option<usize>,
    t: f32,
    /// Show the file's rigging pose, not standing at ease.
    rest: bool,
    /// The eyes look at each view's camera.
    gaze_camera: bool,
    /// Aim every view at a point instead (world x, y, z), from `dist` m at
    /// `yaw` deg about +Y off +Z: close-ups of a hand or a foot.
    aim: Option<([f32; 3], f32, f32)>,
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
        samples: thinfer_render::Settings::default().samples,
        shaders: None,
        watch: false,
        photo: None,
        pitch: 0.0,
        look: None,
        quality: "high".into(),
        clip: None,
        t: 0.0,
        rest: false,
        gaze_camera: false,
        aim: None,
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
            "--pitch" => a.pitch = it.next().unwrap().parse().expect("pitch"),
            "--look" => a.look = Some(it.next().unwrap().into()),
            "--quality" => a.quality = it.next().unwrap(),
            "--clip" => a.clip = Some(it.next().unwrap().parse().expect("clip index")),
            "--t" => a.t = it.next().unwrap().parse().expect("seconds"),
            "--rest" => a.rest = true,
            "--aim" => {
                let v: Vec<f32> = it
                    .next()
                    .unwrap()
                    .split(',')
                    .map(|x| x.parse().expect("--aim x,y,z,dist,yaw"))
                    .collect();
                assert_eq!(v.len(), 5, "--aim x,y,z,dist,yaw");
                a.aim = Some(([v[0], v[1], v[2]], v[3], v[4]));
            }
            "--gaze" => {
                let g = it.next().unwrap();
                assert_eq!(g, "camera", "--gaze takes camera");
                a.gaze_camera = true;
            }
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

/// Apply a look file: `{"studio": {..}, "exposure", "sss_scale", "fiber_share", "ao_radius"}`.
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
        ao_radius: f("ao_radius", s.ao_radius),
        tessellation: f("tessellation", s.tessellation as f32) as u32,
        hair_fibers: f("hair_fibers", 1.0) > 0.5,
        fiber_share: f("fiber_share", s.fiber_share),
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

fn main() {
    let a = args();
    let t0 = Instant::now();
    let bytes = std::fs::read(&a.model).expect("read model");
    let pose = if a.rest {
        glb::Pose::Rest
    } else {
        glb::Pose::AtEase
    };
    let mut model = glb::load(&bytes, pose).expect("load");
    println!(
        "loaded {} meshes in {:.1}s",
        model.meshes.len(),
        t0.elapsed().as_secs_f32()
    );
    for (i, m) in model.materials.iter().enumerate() {
        println!("  material {i} {:?}: {:?}", m.name, model.roles[i]);
    }
    let mut shaders = load_shaders(a.shaders.as_deref());
    let mut r = pollster::block_on(Renderer::headless(&shaders)).expect("device");
    r.device()
        .on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    r.settings = thinfer_render::Settings::tier(&a.quality).expect("--quality high|low|lowest");
    if let Some(l) = &a.look {
        apply_look(&mut r, l, &shaders);
    }
    let mut ch = r.upload(&model);
    // A posed clip's travel across the floor: the cameras follow it.
    let mut follow = glam::Vec3::ZERO;
    if let (Some(c), Some(rig)) = (a.clip, &model.rig) {
        let clip = rig.clips.get(c).expect("no such clip");
        println!(
            "clip {c} {:?}: {:.2} s, {} channels",
            clip.name,
            clip.duration,
            clip.channels.len()
        );
        let world = rig.world(Some((c, a.t)));
        r.pose(&mut ch, &model, &world, &rig.weights(Some((c, a.t))));
        follow = rig.travel(&world);
    }
    for e in &ch.eyes {
        println!(
            "  eye center {:?} r {:.4} axis {:?} k {:.3}",
            e.center, e.radius, e.axis, e.k
        );
    }
    for h in ch.hair() {
        println!(
            "  hair guides {} fibers {} ({}) width {:.0} um density {:.0}/m",
            h.guides,
            h.guides * h.children,
            h.children,
            h.fiber * 1e6,
            h.density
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
            let mut cam = views::camera(v, &ch, a.size.0 as f32 / a.size.1 as f32, a.pitch);
            cam.eye += follow;
            cam.target += follow;
            if let Some((at, dist, yaw)) = a.aim {
                let at = glam::Vec3::from(at);
                let dir = glam::Quat::from_rotation_y(yaw.to_radians()) * glam::Vec3::Z;
                let dir = glam::Quat::from_axis_angle(
                    dir.cross(glam::Vec3::Y).normalize(),
                    a.pitch.to_radians(),
                ) * dir;
                cam.target = at;
                cam.eye = at + dir * dist;
            }
            // The back as the viewer shows it: its lights turn with the
            // camera (`Studio::turned`).
            let lit = r.studio().clone();
            if v == "bodyback" {
                r.set_studio(lit.turned(std::f32::consts::PI), &shaders);
            }
            let img = if a.gaze_camera {
                model.aim_eyes(cam.eye);
                let aimed = r.upload(&model);
                r.capture(&aimed, &cam, a.size, a.samples)
            } else {
                r.capture(&ch, &cam, a.size, a.samples)
            };
            let img = match &photo {
                Some(p) => side_by_side(p, &img),
                None => img,
            };
            if v == "bodyback" {
                r.set_studio(lit, &shaders);
            }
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
