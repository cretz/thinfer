//! Browser binding: a canvas viewer (WebGPU) for one character. The page
//! drives it: `load` a GLB, `orbit`/`zoom` from pointer input, and call
//! `frame` every animation frame; a still view keeps refining (accumulated
//! samples) until `frame` reports it has converged.

use std::sync::{Arc, Mutex};

use glam::{Quat, Vec3};
use wasm_bindgen::prelude::*;

use crate::{Camera, Character, Renderer, Shaders, env::Studio, glb};

#[wasm_bindgen]
pub struct Viewer {
    r: Renderer,
    shaders: Shaders,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    ch: Option<Character>,
    /// The loaded file (its rig and bind data pose `ch`), the clip shown and
    /// its time (s), and whether it plays.
    model: Option<glb::Model>,
    clip: Option<usize>,
    clip_t: f32,
    playing: bool,
    /// How far the clip has carried the character across the floor from
    /// where it stood as loaded: the camera follows it.
    follow: Vec3,
    /// Orbit about `target`: yaw/pitch (rad) and distance (m).
    yaw: f32,
    pitch: f32,
    dist: f32,
    target: Vec3,
    forward: Vec3,
    /// The framing `load` chose (`reset` returns to it).
    home: (Vec3, f32),
    /// The studio as set, and the yaw it is turned to now (the lights turn
    /// with the camera: [`Studio::turned`]).
    studio: Studio,
    lit_yaw: f32,
    /// The device's first uncaptured error (a rejected shader, a bad
    /// binding), for the page to show.
    error: Arc<Mutex<Option<String>>>,
}

/// Camera distance over the body's height that frames it whole (16 degree
/// field of view, a margin around it).
const WHOLE_BODY: f32 = 4.6;

fn err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[wasm_bindgen]
impl Viewer {
    /// A viewer drawing into `canvas` (its current pixel size).
    pub async fn create(canvas: web_sys::HtmlCanvasElement) -> Result<Viewer, JsValue> {
        let (w, h) = (canvas.width().max(1), canvas.height().max(1));
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::BROWSER_WEBGPU;
        let instance = wgpu::Instance::new(desc);
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(err)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .map_err(err)?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("thinfer-render"),
                required_limits: wgpu::Limits {
                    max_texture_dimension_2d: 8192,
                    ..wgpu::Limits::default()
                },
                ..Default::default()
            })
            .await
            .map_err(err)?;
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .first()
            .copied()
            .ok_or_else(|| err("no surface format"))?;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: w,
            height: h,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        let error: Arc<Mutex<Option<String>>> = Arc::default();
        let sink = error.clone();
        device.on_uncaptured_error(Arc::new(move |e| {
            let mut slot = sink.lock().unwrap_or_else(|p| p.into_inner());
            if slot.is_none() {
                *slot = Some(e.to_string());
            }
        }));
        surface.configure(&device, &config);
        let shaders = Shaders::default();
        let r = Renderer::new(device, queue, &shaders);
        Ok(Viewer {
            r,
            shaders,
            surface,
            config,
            ch: None,
            model: None,
            clip: None,
            clip_t: 0.0,
            playing: false,
            follow: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            dist: 1.05,
            target: Vec3::ZERO,
            forward: Vec3::Z,
            home: (Vec3::ZERO, 1.05),
            studio: Studio::portrait(),
            lit_yaw: 0.0,
            error,
        })
    }

    /// Rebuild the shown character from its GLB at the current quality
    /// (`set_quality`), keeping the camera where it is.
    pub fn reload(&mut self, glb_bytes: &[u8]) -> Result<(), JsValue> {
        let model = glb::load(glb_bytes, glb::Pose::default()).map_err(err)?;
        self.ch = Some(self.r.upload(&model));
        self.model = Some(model);
        self.pose();
        self.r.reset_accumulation();
        Ok(())
    }

    /// The clips' names, in file order.
    pub fn clip_names(&self) -> Vec<String> {
        self.model
            .as_ref()
            .and_then(|m| m.rig.as_ref())
            .map_or_else(Vec::new, |r| {
                r.clips.iter().map(|c| c.name.clone()).collect()
            })
    }

    /// Show clip `index` from its start (-1: standing at ease, no clip).
    pub fn set_clip(&mut self, index: i32) {
        self.clip = usize::try_from(index)
            .ok()
            .filter(|&i| i < self.clip_names().len());
        self.clip_t = 0.0;
        self.pose();
    }

    pub fn set_playing(&mut self, on: bool) {
        self.playing = on;
    }

    /// Put the clip at `t` seconds (looping) and pose it: an outside clock
    /// (the clip's voice playing) drives it.
    pub fn set_time(&mut self, t: f32) {
        let Some(len) = self.clip_len() else { return };
        self.clip_t = t.rem_euclid(len.max(1e-3));
        self.pose();
    }

    /// Move the playing clip on by `dt` seconds (looping) and pose it.
    pub fn advance(&mut self, dt: f32) {
        let Some(len) = self.clip_len() else { return };
        if !self.playing {
            return;
        }
        self.clip_t = (self.clip_t + dt).rem_euclid(len.max(1e-3));
        self.pose();
    }

    fn clip_len(&self) -> Option<f32> {
        let c = self.clip?;
        Some(self.model.as_ref()?.rig.as_ref()?.clips.get(c)?.duration)
    }

    /// Pose the character by the clip at its time (or as loaded).
    fn pose(&mut self) {
        let (Some(model), Some(ch)) = (&self.model, &mut self.ch) else {
            return;
        };
        let Some(rig) = &model.rig else { return };
        let clip = self.clip.map(|c| (c, self.clip_t));
        let world = match clip {
            Some(c) => rig.world(Some(c)),
            None => rig.posed.clone(),
        };
        self.r.pose(ch, model, &world, &rig.weights(clip));
        self.follow = rig.travel(&world);
    }

    /// Show a GLB character, framed on its face.
    pub fn load(&mut self, glb_bytes: &[u8]) -> Result<(), JsValue> {
        let model = glb::load(glb_bytes, glb::Pose::default()).map_err(err)?;
        let ch = self.r.upload(&model);
        let (lo, hi) = ch.bounds;
        if ch.eyes.is_empty() {
            self.target = 0.5 * (lo + hi);
            self.dist = (hi - lo).max_element() * 1.8;
        } else {
            let mid = ch.eyes.iter().map(|e| e.center).sum::<Vec3>() / ch.eyes.len() as f32;
            let a: Vec3 = ch.eyes.iter().map(|e| e.axis).sum();
            self.forward = Vec3::new(a.x, 0.0, a.z).normalize_or(Vec3::Z);
            self.target = mid - Vec3::Y * 0.035;
            self.dist = 1.05;
        }
        // A file with clips plays its first one, framed whole (a face
        // framing loses the body to the motion).
        let clips = model.rig.as_ref().map_or(0, |r| r.clips.len());
        if clips > 0 {
            self.target = 0.5 * (lo + hi);
            self.dist = (hi.y - lo.y) * WHOLE_BODY;
        }
        self.yaw = 0.0;
        self.pitch = 0.0;
        self.home = (self.target, self.dist);
        self.follow = Vec3::ZERO;
        self.ch = Some(ch);
        self.model = Some(model);
        self.clip = (clips > 0).then_some(0);
        self.clip_t = 0.0;
        self.playing = clips > 0;
        self.pose();
        self.r.reset_accumulation();
        Ok(())
    }

    /// Match the canvas's new pixel size.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.surface.configure(self.r.device(), &self.config);
        self.r.reset_accumulation();
    }

    /// Turn the view (radians).
    pub fn orbit(&mut self, dyaw: f32, dpitch: f32) {
        self.yaw += dyaw;
        self.pitch = (self.pitch + dpitch).clamp(-1.4, 1.4);
        self.r.reset_accumulation();
    }

    /// Slide the view: `dx`, `dy` in view heights (right and up on screen).
    pub fn pan(&mut self, dx: f32, dy: f32) {
        let rot = self.rotation();
        let right = rot * self.forward.cross(Vec3::Y).normalize_or(Vec3::X) * -1.0;
        let up = rot * Vec3::Y;
        // One view height at the target's distance (16 deg field of view).
        let h = 2.0 * self.dist * (8f32.to_radians()).tan();
        self.target -= (right * dx + up * dy) * h;
        self.r.reset_accumulation();
    }

    /// Back to the framing the character was loaded with.
    pub fn reset(&mut self) {
        (self.target, self.dist) = self.home;
        self.yaw = 0.0;
        self.pitch = 0.0;
        self.r.reset_accumulation();
    }

    fn rotation(&self) -> Quat {
        Quat::from_rotation_y(self.yaw) * Quat::from_axis_angle(Vec3::X, -self.pitch)
    }

    /// Move closer (< 1) or farther (> 1).
    pub fn zoom(&mut self, factor: f32) {
        self.dist = (self.dist * factor).clamp(0.15, 8.0);
        self.r.reset_accumulation();
    }

    /// Quality tier: "high", "low" or "lowest" (phones, weak GPUs: see
    /// `Settings::tier`). Takes effect for the next `load` (tessellation and
    /// hair are built there).
    pub fn set_quality(&mut self, tier: &str) -> Result<(), JsValue> {
        let s = crate::Settings::tier(tier)
            .ok_or_else(|| JsValue::from_str(&format!("unknown quality {tier:?}")))?;
        self.r.settings = crate::Settings {
            exposure: self.r.settings.exposure,
            sss_scale: self.r.settings.sss_scale,
            ..s
        };
        self.r.reset_accumulation();
        Ok(())
    }

    /// Lighting and look from JSON (see `Studio::with_json` and `Settings`).
    pub fn set_look(&mut self, json: &str) -> Result<(), JsValue> {
        let v: serde_json::Value = serde_json::from_str(json).map_err(err)?;
        let f = |k: &str, d: f32| v.get(k).and_then(|x| x.as_f64()).map_or(d, |x| x as f32);
        let s = &mut self.r.settings;
        s.exposure = f("exposure", s.exposure);
        s.sss_scale = f("sss_scale", s.sss_scale);
        if let Some(st) = v.get("studio") {
            self.studio = Studio::portrait().with_json(st);
            self.r
                .set_studio(self.studio.turned(self.yaw), &self.shaders);
            self.lit_yaw = self.yaw;
        }
        self.r.reset_accumulation();
        Ok(())
    }

    /// The first GPU error the device reported, if any.
    pub fn error(&self) -> Option<String> {
        self.error.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Draw one sample. Returns false once a still view has converged (the
    /// page may stop calling until the next input).
    pub fn frame(&mut self) -> Result<bool, JsValue> {
        let Some(ch) = &self.ch else { return Ok(false) };
        // A playing clip redraws every frame; a still view settles.
        let moving = self.playing && self.clip.is_some();
        if !moving && self.r.accumulated() >= self.r.settings.samples {
            return Ok(false);
        }
        if self.yaw != self.lit_yaw {
            self.r
                .set_studio(self.studio.turned(self.yaw), &self.shaders);
            self.lit_yaw = self.yaw;
        }
        let rot = self.rotation();
        let target = self.target + self.follow;
        let cam = Camera {
            eye: target + rot * self.forward * self.dist,
            target,
            up: Vec3::Y,
            fov_y: 16f32.to_radians(),
        };
        let tex = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t)
            | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(self.r.device(), &self.config);
                return Ok(true);
            }
            _ => return Ok(true),
        };
        let view = tex.texture.create_view(&Default::default());
        let size = (self.config.width, self.config.height);
        self.r.render(ch, &cam, &view, self.config.format, size);
        tex.present();
        Ok(true)
    }
}
