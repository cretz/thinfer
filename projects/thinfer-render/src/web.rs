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
    /// Orbit about `target`: yaw/pitch (rad) and distance (m).
    yaw: f32,
    pitch: f32,
    dist: f32,
    target: Vec3,
    forward: Vec3,
    /// The framing `load` chose (`reset` returns to it).
    home: (Vec3, f32),
    /// The device's first uncaptured error (a rejected shader, a bad
    /// binding), for the page to show.
    error: Arc<Mutex<Option<String>>>,
}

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
            yaw: 0.0,
            pitch: 0.0,
            dist: 1.05,
            target: Vec3::ZERO,
            forward: Vec3::Z,
            home: (Vec3::ZERO, 1.05),
            error,
        })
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
        self.yaw = 0.0;
        self.pitch = 0.0;
        self.home = (self.target, self.dist);
        self.ch = Some(ch);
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

    /// Low quality (phones, weak GPUs: see `Settings::low`) or full. Takes
    /// effect for the next `load` (tessellation and hair are built there).
    pub fn set_low_quality(&mut self, low: bool) {
        let s = if low {
            crate::Settings::low()
        } else {
            crate::Settings::default()
        };
        self.r.settings = crate::Settings {
            exposure: self.r.settings.exposure,
            sss_scale: self.r.settings.sss_scale,
            ..s
        };
        self.r.reset_accumulation();
    }

    /// Lighting and look from JSON (see `Studio::with_json` and `Settings`).
    pub fn set_look(&mut self, json: &str) -> Result<(), JsValue> {
        let v: serde_json::Value = serde_json::from_str(json).map_err(err)?;
        let f = |k: &str, d: f32| v.get(k).and_then(|x| x.as_f64()).map_or(d, |x| x as f32);
        let s = &mut self.r.settings;
        s.exposure = f("exposure", s.exposure);
        s.sss_scale = f("sss_scale", s.sss_scale);
        if let Some(st) = v.get("studio") {
            let studio = Studio::portrait().with_json(st);
            self.r.set_studio(studio, &self.shaders);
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
        if self.r.accumulated() >= self.r.settings.samples {
            return Ok(false);
        }
        let rot = self.rotation();
        let cam = Camera {
            eye: self.target + rot * self.forward * self.dist,
            target: self.target,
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
