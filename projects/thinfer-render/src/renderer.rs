//! The frame: key-light shadow maps (opaque + hair), a depth/normal prepass,
//! GTAO, the forward pass (lit color, skin irradiance, skin albedo),
//! separable subsurface scattering, accumulation and tone mapping.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::env::Studio;
use crate::eyes::{self, Eyeball};
use crate::glb::{Model, Role};
use crate::gpu;
use crate::strands;

const ENV_SIZE: u32 = 128;
const ENV_MIPS: u32 = 7;
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Skin albedo for after the scatter: sRGB-encoded, so dark skin keeps its
/// precision (linear 8 bits stepped ~5% at albedo 0.08).
const ALBEDO: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// How far (m) the screen-space contact shadow looks toward the key: lid
/// and lash scale, what the shadow map's texels cannot resolve.
const CONTACT_REACH: f32 = 0.008;
const AO: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
const SSS_TAPS: usize = 25;

/// Shader sources; the native harness may load them from disk instead.
#[derive(Clone)]
pub struct Shaders {
    pub common: String,
    pub scene: String,
    pub post: String,
    pub prefilter: String,
    pub hair: String,
}

impl Default for Shaders {
    fn default() -> Self {
        Shaders {
            common: include_str!("shaders/common.wgsl").into(),
            scene: include_str!("shaders/scene.wgsl").into(),
            post: include_str!("shaders/post.wgsl").into(),
            prefilter: include_str!("shaders/prefilter.wgsl").into(),
            hair: include_str!("shaders/hair.wgsl").into(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BoxU {
    dir: [f32; 4],
    irradiance: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameU {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    shadow_vp: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    viewport: [f32; 4],
    jitter: [f32; 4],
    shadow: [f32; 4],
    shadow2: [f32; 4],
    env: [f32; 4],
    background: [f32; 4],
    boxes: [BoxU; 4],
    sh: [[f32; 4]; 9],
    sheen_e: [[f32; 4]; SHEEN_MU * SHEEN_ROUGH / 4],
}

/// The Charlie sheen's shadowing (its lambda, the specification's fit of
/// Estevez and Kulla's curves, between their smoothest and roughest).
fn charlie_lambda(cos: f64, alpha: f64) -> f64 {
    let t = (1.0 - alpha) * (1.0 - alpha);
    let mix = |r1: f64, r0: f64| r1 + (r0 - r1) * t;
    let (a, b, c, d, e) = (
        mix(21.5473, 25.3245),
        mix(3.82987, 3.32435),
        mix(0.19823, 0.16801),
        mix(-1.97760, -1.27393),
        mix(-4.32054, -4.85967),
    );
    let l = |x: f64| a / (1.0 + b * x.powf(c)) + d * x + e;
    let cos = cos.abs();
    if cos < 0.5 {
        l(cos).exp()
    } else {
        (2.0 * l(0.5) - l(1.0 - cos)).exp()
    }
}

/// The sheen albedo table's view cosines and roughnesses (common.wgsl's).
const SHEEN_MU: usize = 16;
const SHEEN_ROUGH: usize = 8;

/// KHR_materials_sheen's directional albedo E(cos view, roughness): the
/// Charlie distribution and visibility (Estevez and Kulla 2017, as the
/// extension's specification gives them), integrated over the hemisphere of light directions (no Fresnel), at
/// [`SHEEN_MU`] cosines 0..1 by [`SHEEN_ROUGH`] roughnesses 0..1.
fn sheen_albedo() -> &'static [[f32; 4]; SHEEN_MU * SHEEN_ROUGH / 4] {
    static TABLE: std::sync::OnceLock<[[f32; 4]; SHEEN_MU * SHEEN_ROUGH / 4]> =
        std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        // Light directions: midpoints in polar angle and in azimuth (the
        // view in the xz plane: the half over positive y mirrors the rest).
        const THETA: usize = 96;
        const PHI: usize = 48;
        let mut out = [[0.0f32; 4]; SHEEN_MU * SHEEN_ROUGH / 4];
        for j in 0..SHEEN_ROUGH {
            let r = j as f64 / (SHEEN_ROUGH - 1) as f64;
            // The sample viewer's floor on alpha (a delta lobe otherwise).
            let alpha = (r * r).max(1e-3);
            for i in 0..SHEEN_MU {
                let nov = (i as f64 / (SHEEN_MU - 1) as f64).max(1e-3);
                let v = [(1.0 - nov * nov).sqrt(), 0.0, nov];
                let (dt, dp) = (
                    std::f64::consts::FRAC_PI_2 / THETA as f64,
                    std::f64::consts::PI / PHI as f64,
                );
                let mut e = 0.0;
                for a in 0..THETA {
                    let th = (a as f64 + 0.5) * dt;
                    let (st, ct) = th.sin_cos();
                    for b in 0..PHI {
                        let ph = (b as f64 + 0.5) * dp;
                        let l = [st * ph.cos(), st * ph.sin(), ct];
                        let h = [v[0] + l[0], v[1] + l[1], v[2] + l[2]];
                        let hl = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
                        let noh = h[2] / hl;
                        let sin_h = (1.0 - noh * noh).max(0.0).sqrt();
                        let d = (2.0 + 1.0 / alpha) * sin_h.powf(1.0 / alpha)
                            / (2.0 * std::f64::consts::PI);
                        let vis = 1.0
                            / ((1.0 + charlie_lambda(nov, alpha) + charlie_lambda(ct, alpha))
                                * (4.0 * nov * ct));
                        e += 2.0 * d * vis * ct * st * dt * dp;
                    }
                }
                let k = j * SHEEN_MU + i;
                // At most all the light (the fit overshoots it at a
                // grazing view of the sharpest sheens).
                out[k / 4][k % 4] = e.min(1.0) as f32;
            }
        }
        out
    })
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct EyeU {
    center: [f32; 4],
    axis: [f32; 4],
    e1: [f32; 4],
    e2: [f32; 4],
    uv: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatU {
    color: [f32; 4],
    p0: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    tint: [f32; 4],
    sheen: [f32; 4],
    eyes: [EyeU; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostU {
    inv_proj: [[f32; 4]; 4],
    viewport: [f32; 4],
    proj: [f32; 4],
    dir: [f32; 4],
    tone: [f32; 4],
    /// The key light's direction in view space, contact shadow reach (m).
    light: [f32; 4],
    kernel: [[f32; 4]; SSS_TAPS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrefilterU {
    size: u32,
    samples: u32,
    rough: f32,
    src_size: f32,
}

/// A perspective camera.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    /// Vertical field of view (rad).
    pub fov_y: f32,
}

impl Camera {
    fn view(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye, self.target, self.up)
    }
}

/// Tunables for the look.
#[derive(Clone, Debug)]
pub struct Settings {
    pub exposure: f32,
    /// Subsurface width multiplier (1 = measured skin).
    pub sss_scale: f32,
    /// Ambient occlusion radius (m).
    pub ao_radius: f32,
    /// Phong tessellation levels applied to skin at upload (smooth silhouettes).
    pub tessellation: u32,
    /// Grow fibers on the hair strands (else draw the strands' textured
    /// ribbons, as other glTF renderers do).
    pub hair_fibers: bool,
    /// Share of the real hairs drawn as fibers (each drawn one widened by
    /// the rest, so the hair keeps its cross-section): 1 = every hair.
    pub fiber_share: f32,
    /// Child spread across a guide's clump (1 = its ribbon width).
    pub hair_spread: f32,
    /// Key-light shadow map side (texels).
    pub shadow_size: u32,
    /// Ambient occlusion: directions (slices) and steps per side.
    pub ao_slices: u32,
    pub ao_steps: u32,
    /// Samples a still view accumulates before it stops rendering. Hair's
    /// stochastic coverage is the slowest to settle: its strand-scale noise
    /// (log-luminance energy under a pixel) fell 0.239 / 0.214 / 0.173 at
    /// 64 / 128 / 256 samples and no further at 512 (photo 0.142), so a
    /// still view stopped at 48 kept hair streaked ("fiber optic").
    pub samples: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            // Portrait photos are exposed bright: at 1.31 a cheek (fair skin,
            // albedo at the physical 0.36) renders at the photo's luminance
            // (sD; 0.76x at 1.0).
            exposure: 1.6,
            sss_scale: 1.0,
            ao_radius: 0.03,
            tessellation: 1,
            hair_fibers: true,
            fiber_share: 1.0,
            hair_spread: 1.0,
            shadow_size: 4096,
            ao_slices: 2,
            ao_steps: 10,
            samples: 256,
        }
    }
}

impl Settings {
    /// For phones and weak GPUs: a quarter of the hair fibers (each wider, so
    /// the hair keeps its coverage), smaller shadow maps, no skin
    /// tessellation, cheaper ambient occlusion, fewer refinement samples.
    pub fn low() -> Settings {
        Settings {
            tessellation: 0,
            fiber_share: 0.25,
            shadow_size: 2048,
            ao_slices: 1,
            ao_steps: 5,
            samples: 64,
            ..Settings::default()
        }
    }

    /// For phones that stall even on [`Self::low`]: a twelfth of the hair
    /// fibers (still fibers: the strands' ribbons carry only their texture,
    /// not the solved hair color, so they read light and short), the
    /// smallest shadow map, the cheapest ambient occlusion, and a still view
    /// that settles (and stops drawing) after a few samples.
    pub fn lowest() -> Settings {
        Settings {
            fiber_share: 1.0 / 12.0,
            shadow_size: 1024,
            ao_steps: 3,
            samples: 16,
            ..Settings::low()
        }
    }

    /// A tier by name: "high" (the default), "low" or "lowest".
    pub fn tier(name: &str) -> Option<Settings> {
        match name {
            "high" => Some(Settings::default()),
            "low" => Some(Settings::low()),
            "lowest" => Some(Settings::lowest()),
            _ => None,
        }
    }
}

struct DrawMesh {
    /// The model mesh it draws (re-skinned from its bind data when posed).
    source: usize,
    buffers: [wgpu::Buffer; 4],
    index: wgpu::Buffer,
    count: u32,
    material: usize,
}

struct DrawMaterial {
    bind: wgpu::BindGroup,
    role: Role,
    double_sided: bool,
    /// Its uniform as uploaded and the buffer (eyes re-aimed when posed),
    /// and for an eye material the skin influence its eyeball follows.
    uniform: MatU,
    buffer: wgpu::Buffer,
    follow: Option<(usize, crate::anim::Influence)>,
}

/// A model on the GPU.
pub struct Character {
    meshes: Vec<DrawMesh>,
    materials: Vec<DrawMaterial>,
    pub bounds: (Vec3, Vec3),
    pub eyes: Vec<Eyeball>,
    /// Fiber hair: one set per strand mesh.
    strands: Vec<StrandSet>,
    /// Draw order: opaque first, then alpha-tested (better early-z).
    order: Vec<usize>,
    /// The fiber hair's color scaled per linear channel (as
    /// [`crate::glb::Model::scale_hair_color`] would before upload).
    pub hair_tint: Vec3,
    /// Draw no fiber hair (and cast none): what shows where it is not.
    pub hair_hidden: bool,
}

/// One fiber-hair set as drawn: guides, fibers per guide, fiber width (m),
/// extinction (1/m).
#[derive(Clone, Debug)]
pub struct HairDrawn {
    pub guides: u32,
    pub children: u32,
    pub fiber: f32,
    pub density: f32,
}

impl Character {
    /// The fiber hair as drawn, per strand mesh.
    pub fn hair(&self) -> Vec<HairDrawn> {
        self.strands
            .iter()
            .map(|s| HairDrawn {
                guides: s.guides,
                children: s.children,
                fiber: s.fiber,
                density: s.density,
            })
            .collect()
    }
}

struct StrandSet {
    bind: wgpu::BindGroup,
    /// The guide points as built (load pose), their buffer, and per guide
    /// point the skin joints it follows (empty: not rigged).
    guide_buf: wgpu::Buffer,
    rest: Vec<strands::Point>,
    follow: Vec<crate::anim::Influence>,
    skin: usize,
    params: wgpu::Buffer,
    guides: u32,
    /// Points per guide.
    points: u32,
    /// Fibers drawn per guide and their width (m).
    children: u32,
    fiber: f32,
    /// The hair's extinction (1/m), from its fibers.
    density: f32,
    /// The fibers' curl (period, radius; m), 0 for straight hair.
    curl: [f32; 2],
    /// The material's [`glb::Material::scatter_gain`].
    scatter_gain: f32,
    /// How much light crossing a fiber passes on (its own color's mean,
    /// square-rooted as the scene shader takes a fiber's): blond deep,
    /// black hardly.
    passes: f32,
    /// The strand colors over their mean (empty: none given).
    palette: Vec<[f32; 4]>,
    material: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HairU {
    points: u32,
    children: u32,
    fiber: f32,
    spread: f32,
    /// Curl period and radius (m), the palette's size, the scatter gain.
    curl: [f32; 4],
    /// Fiber color scale (rgb), padding.
    tint: [f32; 4],
    /// Strand colors over their mean.
    palette: [[f32; 4]; 8],
}

struct Targets {
    size: (u32, u32),
    pre_depth: wgpu::TextureView,
    pre_normal: wgpu::TextureView,
    ao: wgpu::TextureView,
    color: wgpu::TextureView,
    irr: wgpu::TextureView,
    albedo: wgpu::TextureView,
    depth: wgpu::TextureView,
    sss_tmp: wgpu::TextureView,
    sss: wgpu::TextureView,
    accum: [wgpu::TextureView; 2],
}

struct Pipelines {
    /// Per shadow depth (nearest, farthest).
    strand_shadow: [wgpu::RenderPipeline; 2],
    strand_prepass: wgpu::RenderPipeline,
    strand_main: wgpu::RenderPipeline,
    /// Per shadow depth (nearest, farthest), per cull mode.
    shadow: [[wgpu::RenderPipeline; 2]; 2],
    prepass: [wgpu::RenderPipeline; 2],
    main: [wgpu::RenderPipeline; 2],
    gtao: wgpu::RenderPipeline,
    sss: wgpu::RenderPipeline,
    compose: wgpu::RenderPipeline,
    post_module: wgpu::ShaderModule,
    post_layout: wgpu::PipelineLayout,
    tonemap: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    frame_bgl: wgpu::BindGroupLayout,
    mat_bgl: wgpu::BindGroupLayout,
    scene_bgl: wgpu::BindGroupLayout,
    post_bgl: wgpu::BindGroupLayout,
    strand_bgl: wgpu::BindGroupLayout,
    pipes: Pipelines,
    frame_buf: wgpu::Buffer,
    frame_bind: wgpu::BindGroup,
    post_bufs: [wgpu::Buffer; 4],
    shadow: wgpu::TextureView,
    /// The hair volume's front and back toward the key light: light passes
    /// through hair only between them (measured from the front alone, skin
    /// a hand's width behind hanging hair took its whole gap as hair, and
    /// the hair's shadow over the chest was black and hard).
    hair_shadow: [wgpu::TextureView; 2],
    /// Side of `shadow` / `hair_shadow` (follows `settings.shadow_size`).
    shadow_size: u32,
    env: wgpu::TextureView,
    s_cmp: wgpu::Sampler,
    s_lin: wgpu::Sampler,
    s_mat: wgpu::Sampler,
    white: wgpu::TextureView,
    white_srgb: wgpu::TextureView,
    flat_normal: wgpu::TextureView,
    targets: Option<Targets>,
    studio: Studio,
    sh: [Vec3; 9],
    pub settings: Settings,
    /// Frames averaged so far for the current view (reset on change).
    accumulated: u32,
    frame_index: u32,
    last_view: Option<[f32; 16]>,
}

fn tex_view(
    device: &wgpu::Device,
    size: (u32, u32),
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// A key-light shadow map (depth, `size` square).
fn shadow_map(device: &wgpu::Device, size: u32, label: &str) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn hair_shadow_maps(device: &wgpu::Device, size: u32) -> [wgpu::TextureView; 2] {
    ["hair shadow front", "hair shadow back"].map(|l| shadow_map(device, size, l))
}

fn bgl_entry(
    binding: u32,
    vis: wgpu::ShaderStages,
    ty: wgpu::BindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty,
        count: None,
    }
}

fn uniform_ty() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn tex_ty(sample: wgpu::TextureSampleType, dim: wgpu::TextureViewDimension) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type: sample,
        view_dimension: dim,
        multisampled: false,
    }
}

const FLOAT_TEX: wgpu::TextureSampleType = wgpu::TextureSampleType::Float { filterable: true };
const UNFILT_TEX: wgpu::TextureSampleType = wgpu::TextureSampleType::Float { filterable: false };
const D2: wgpu::TextureViewDimension = wgpu::TextureViewDimension::D2;

fn vertex_layouts() -> [wgpu::VertexBufferLayout<'static>; 4] {
    const A0: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
    const A1: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![1 => Float32x3];
    const A2: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![2 => Float32x2];
    const A3: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![3 => Float32x4];
    [
        wgpu::VertexBufferLayout {
            array_stride: 12,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &A0,
        },
        wgpu::VertexBufferLayout {
            array_stride: 12,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &A1,
        },
        wgpu::VertexBufferLayout {
            array_stride: 8,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &A2,
        },
        wgpu::VertexBufferLayout {
            array_stride: 16,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &A3,
        },
    ]
}

/// Separable skin kernel (Jimenez): 1D taps of the d'Eon six-Gaussian skin
/// profile, denser near the center, weights normalized per channel.
fn sss_kernel() -> [[f32; 4]; SSS_TAPS] {
    let g: [([f32; 3], f32); 6] = [
        ([0.233, 0.455, 0.649], 0.0064),
        ([0.100, 0.336, 0.344], 0.0484),
        ([0.118, 0.198, 0.0], 0.187),
        ([0.113, 0.007, 0.007], 0.567),
        ([0.358, 0.004, 0.0], 1.99),
        ([0.078, 0.0, 0.0], 7.41),
    ];
    let profile = |r: f32| -> [f32; 3] {
        let mut c = [0.0; 3];
        for (w, v) in g {
            let e = (-r * r / (2.0 * v)).exp() / (2.0 * std::f32::consts::PI * v).sqrt();
            for k in 0..3 {
                c[k] += w[k] * e;
            }
        }
        c
    };
    let range = 6.0f32; // mm
    let n = SSS_TAPS as i32;
    let mut taps: Vec<f32> = (0..n)
        .map(|i| {
            let t = (i as f32 / (n - 1) as f32) * 2.0 - 1.0;
            range * t * t.abs()
        })
        .collect();
    taps.sort_by(f32::total_cmp);
    let mut k = [[0.0f32; 4]; SSS_TAPS];
    let mut sum = [0.0f32; 3];
    for i in 0..SSS_TAPS {
        let w0 = if i > 0 { taps[i] - taps[i - 1] } else { 0.0 };
        let w1 = if i + 1 < SSS_TAPS {
            taps[i + 1] - taps[i]
        } else {
            0.0
        };
        let area = 0.5 * (w0 + w1);
        let p = profile(taps[i]);
        for c in 0..3 {
            k[i][c] = p[c] * area;
            sum[c] += k[i][c];
        }
        k[i][3] = taps[i];
    }
    for t in k.iter_mut() {
        for c in 0..3 {
            t[c] /= sum[c];
        }
    }
    k
}

impl Renderer {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, shaders: &Shaders) -> Renderer {
        let vs = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame"),
            entries: &[bgl_entry(0, vs, uniform_ty())],
        });
        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material"),
            entries: &[
                bgl_entry(0, vs, uniform_ty()),
                bgl_entry(1, fs, tex_ty(FLOAT_TEX, D2)),
                bgl_entry(2, fs, tex_ty(FLOAT_TEX, D2)),
                bgl_entry(3, fs, tex_ty(FLOAT_TEX, D2)),
                bgl_entry(4, fs, tex_ty(FLOAT_TEX, D2)),
                bgl_entry(
                    5,
                    fs,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        });
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene"),
            entries: &[
                bgl_entry(0, fs, tex_ty(wgpu::TextureSampleType::Depth, D2)),
                bgl_entry(1, fs, tex_ty(wgpu::TextureSampleType::Depth, D2)),
                bgl_entry(
                    2,
                    fs,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                ),
                bgl_entry(3, fs, tex_ty(FLOAT_TEX, wgpu::TextureViewDimension::Cube)),
                bgl_entry(
                    4,
                    fs,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                bgl_entry(5, fs, tex_ty(UNFILT_TEX, D2)),
                bgl_entry(6, fs, tex_ty(wgpu::TextureSampleType::Depth, D2)),
            ],
        });
        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post"),
            entries: &[
                bgl_entry(0, vs, uniform_ty()),
                bgl_entry(1, fs, tex_ty(wgpu::TextureSampleType::Depth, D2)),
                bgl_entry(2, fs, tex_ty(UNFILT_TEX, D2)),
                bgl_entry(3, fs, tex_ty(UNFILT_TEX, D2)),
                bgl_entry(4, fs, tex_ty(UNFILT_TEX, D2)),
                bgl_entry(5, fs, tex_ty(UNFILT_TEX, D2)),
            ],
        });
        let strand_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("strands"),
            entries: &[
                bgl_entry(
                    0,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                bgl_entry(1, wgpu::ShaderStages::VERTEX, uniform_ty()),
            ],
        });
        let pipes = Self::pipelines(
            &device,
            shaders,
            [&frame_bgl, &mat_bgl, &scene_bgl, &post_bgl, &strand_bgl],
        );

        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size: std::mem::size_of::<FrameU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame"),
            layout: &frame_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });
        let post_bufs = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("post"),
                size: std::mem::size_of::<PostU>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let settings = Settings::default();
        let shadow = shadow_map(&device, settings.shadow_size, "shadow");
        let hair_shadow = hair_shadow_maps(&device, settings.shadow_size);
        let s_cmp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow cmp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let s_lin = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let s_mat = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("material"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let view = |t: wgpu::Texture| t.create_view(&Default::default());
        let white = view(gpu::solid(&device, &queue, [255; 4], false));
        let white_srgb = view(gpu::solid(&device, &queue, [255; 4], true));
        let flat_normal = view(gpu::solid(&device, &queue, [128, 128, 255, 255], false));
        let studio = Studio::portrait();
        let env = Self::environment(&device, &queue, shaders, &studio);
        let sh = studio.sh9();
        Renderer {
            device,
            queue,
            frame_bgl,
            mat_bgl,
            scene_bgl,
            post_bgl,
            strand_bgl,
            pipes,
            frame_buf,
            frame_bind,
            post_bufs,
            shadow,
            hair_shadow,
            shadow_size: settings.shadow_size,
            env,
            s_cmp,
            s_lin,
            s_mat,
            white,
            white_srgb,
            flat_normal,
            targets: None,
            studio,
            sh,
            settings,
            accumulated: 0,
            frame_index: 0,
            last_view: None,
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Change the lighting.
    pub fn set_studio(&mut self, studio: Studio, shaders: &Shaders) {
        self.studio = studio;
        self.sh = self.studio.sh9();
        self.env = Self::environment(&self.device, &self.queue, shaders, &self.studio);
        self.accumulated = 0;
    }

    pub fn studio(&self) -> &Studio {
        &self.studio
    }

    /// Replace the shaders (native dev loop: edit WGSL, re-render).
    pub fn reload(&mut self, shaders: &Shaders) {
        self.pipes = Self::pipelines(
            &self.device,
            shaders,
            [
                &self.frame_bgl,
                &self.mat_bgl,
                &self.scene_bgl,
                &self.post_bgl,
                &self.strand_bgl,
            ],
        );
        self.env = Self::environment(&self.device, &self.queue, shaders, &self.studio);
        self.accumulated = 0;
    }

    fn pipelines(
        device: &wgpu::Device,
        shaders: &Shaders,
        bgls: [&wgpu::BindGroupLayout; 5],
    ) -> Pipelines {
        let [frame_bgl, mat_bgl, scene_bgl, post_bgl, strand_bgl] = bgls;
        let scene_src = format!("{}\n{}\n{}", shaders.common, shaders.scene, shaders.hair);
        let scene = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene"),
            source: wgpu::ShaderSource::Wgsl(scene_src.into()),
        });
        let post = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post"),
            source: wgpu::ShaderSource::Wgsl(shaders.post.clone().into()),
        });
        let geo_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("geo"),
            bind_group_layouts: &[Some(frame_bgl), Some(mat_bgl)],
            immediate_size: 0,
        });
        let main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("main"),
            bind_group_layouts: &[Some(frame_bgl), Some(mat_bgl), Some(scene_bgl)],
            immediate_size: 0,
        });
        let strand_geo_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("strand geo"),
            bind_group_layouts: &[Some(frame_bgl), Some(mat_bgl), None, Some(strand_bgl)],
            immediate_size: 0,
        });
        let strand_main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("strand main"),
            bind_group_layouts: &[
                Some(frame_bgl),
                Some(mat_bgl),
                Some(scene_bgl),
                Some(strand_bgl),
            ],
            immediate_size: 0,
        });
        let post_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post"),
            bind_group_layouts: &[Some(post_bgl)],
            immediate_size: 0,
        });
        let layouts = vertex_layouts();
        let geo = |label: &str,
                   layout: &wgpu::PipelineLayout,
                   buffers: &[wgpu::VertexBufferLayout],
                   vs: &str,
                   fs: &str,
                   targets: &[Option<wgpu::ColorTargetState>],
                   cull: Option<wgpu::Face>,
                   bias: wgpu::DepthBiasState,
                   compare: wgpu::CompareFunction| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &scene,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(compare),
                    stencil: Default::default(),
                    bias,
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &scene,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let t = |f| {
            Some(wgpu::ColorTargetState {
                format: f,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let culls = [Some(wgpu::Face::Back), None];
        let shadow_bias = wgpu::DepthBiasState {
            constant: 2,
            slope_scale: 1.5,
            clamp: 0.0,
        };
        let mrt = [t(HDR), t(HDR), t(ALBEDO)];
        use wgpu::CompareFunction::{Greater, Less};
        // Shadow maps: the nearest surface to the light, and for hair also
        // the farthest (the volume's back).
        let shadow = [Less, Greater].map(|cmp| {
            culls.map(|c| {
                geo(
                    "shadow",
                    &geo_layout,
                    &layouts,
                    "vs_shadow",
                    "fs_shadow",
                    &[],
                    c,
                    shadow_bias,
                    cmp,
                )
            })
        });
        let prepass = culls.map(|c| {
            geo(
                "prepass",
                &geo_layout,
                &layouts,
                "vs_main",
                "fs_prepass",
                &[t(HDR)],
                c,
                Default::default(),
                Less,
            )
        });
        let main = culls.map(|c| {
            geo(
                "main",
                &main_layout,
                &layouts,
                "vs_main",
                "fs_main",
                &mrt,
                c,
                Default::default(),
                Less,
            )
        });
        let strand_shadow = [Less, Greater].map(|cmp| {
            geo(
                "strand shadow",
                &strand_geo_layout,
                &[],
                "vs_strand_shadow",
                "fs_shadow",
                &[],
                None,
                shadow_bias,
                cmp,
            )
        });
        let strand_prepass = geo(
            "strand prepass",
            &strand_geo_layout,
            &[],
            "vs_strand",
            "fs_prepass",
            &[t(HDR)],
            None,
            Default::default(),
            Less,
        );
        let strand_main = geo(
            "strand main",
            &strand_main_layout,
            &[],
            "vs_strand",
            "fs_main",
            &mrt,
            None,
            Default::default(),
            Less,
        );
        let full = |label: &str, fs: &str, format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&post_layout),
                vertex: wgpu::VertexState {
                    module: &post,
                    entry_point: Some("vs_full"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &post,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[t(format)],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        Pipelines {
            strand_shadow,
            strand_prepass,
            strand_main,
            shadow,
            prepass,
            main,
            gtao: full("gtao", "fs_gtao", AO),
            sss: full("sss", "fs_sss", HDR),
            compose: full("compose", "fs_compose", wgpu::TextureFormat::Rgba32Float),
            tonemap: HashMap::new(),
            post_module: post,
            post_layout,
        }
    }

    /// Environment cube: radiance mip chain built on the CPU, then GGX
    /// prefiltered into a second cube on the GPU.
    fn environment(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shaders: &Shaders,
        studio: &Studio,
    ) -> wgpu::TextureView {
        let cube_desc = |label, mips, usage| wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: ENV_SIZE,
                height: ENV_SIZE,
                depth_or_array_layers: 6,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR,
            usage,
            view_formats: &[],
        };
        let src_mips = ENV_SIZE.ilog2() + 1;
        let src = device.create_texture(&cube_desc(
            "env src",
            src_mips,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        ));
        // CPU radiance + box mips (in f32, then to f16).
        let mut level: Vec<Vec3> = {
            let mut v = Vec::with_capacity((ENV_SIZE * ENV_SIZE * 6) as usize);
            for face in 0..6 {
                for y in 0..ENV_SIZE {
                    for x in 0..ENV_SIZE {
                        let u = (x as f32 + 0.5) / ENV_SIZE as f32 * 2.0 - 1.0;
                        let w = (y as f32 + 0.5) / ENV_SIZE as f32 * 2.0 - 1.0;
                        v.push(studio.radiance(crate::env::cube_dir(face, u, w).normalize()));
                    }
                }
            }
            v
        };
        let mut size = ENV_SIZE;
        for mip in 0..src_mips {
            let mut data: Vec<u16> = Vec::with_capacity(level.len() * 4);
            for c in &level {
                data.extend([
                    crate::env::f16(c.x),
                    crate::env::f16(c.y),
                    crate::env::f16(c.z),
                    crate::env::f16(1.0),
                ]);
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &src,
                    mip_level: mip,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 8),
                    rows_per_image: Some(size),
                },
                wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 6,
                },
            );
            if size == 1 {
                break;
            }
            let ns = size / 2;
            let mut next = Vec::with_capacity((ns * ns * 6) as usize);
            for f in 0..6 {
                for y in 0..ns {
                    for x in 0..ns {
                        let at =
                            |xx: u32, yy: u32| level[(f * size * size + yy * size + xx) as usize];
                        next.push(
                            (at(2 * x, 2 * y)
                                + at(2 * x + 1, 2 * y)
                                + at(2 * x, 2 * y + 1)
                                + at(2 * x + 1, 2 * y + 1))
                                * 0.25,
                        );
                    }
                }
            }
            level = next;
            size = ns;
        }
        let dst = device.create_texture(&cube_desc(
            "env",
            ENV_MIPS,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        ));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("prefilter"),
            source: wgpu::ShaderSource::Wgsl(shaders.prefilter.clone().into()),
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("prefilter"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let src_view = src.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let samp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let mut enc = device.create_command_encoder(&Default::default());
        for mip in 0..ENV_MIPS {
            let size = (ENV_SIZE >> mip).max(1);
            let rough = mip as f32 / (ENV_MIPS - 1) as f32;
            let prm = PrefilterU {
                size,
                samples: if mip == 0 { 1 } else { 512 },
                rough: if mip == 0 { 0.0 } else { rough },
                src_size: ENV_SIZE as f32,
            };
            let buf = gpu::buffer(device, &[prm], wgpu::BufferUsages::UNIFORM, "prefilter");
            let dst_view = dst.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: mip,
                mip_level_count: Some(1),
                ..Default::default()
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&samp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&dst_view),
                    },
                ],
            });
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), 6);
        }
        queue.submit([enc.finish()]);
        dst.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        })
    }

    /// Upload a model.
    pub fn upload(&self, model: &Model) -> Character {
        let d = &self.device;
        let textures: Vec<wgpu::TextureView> = model
            .images
            .iter()
            .enumerate()
            .map(|(i, im)| {
                gpu::texture_rgba8(
                    d,
                    &self.queue,
                    im.width,
                    im.height,
                    &im.rgba,
                    model.srgb[i],
                    "image",
                )
                .create_view(&Default::default())
            })
            .collect();
        let tex = |t: Option<usize>| {
            t.and_then(|t| model.texture_image.get(t))
                .map(|&i| &textures[i])
        };
        let mut eyes_all = Vec::new();
        let mut materials = Vec::new();
        for (mi, m) in model.materials.iter().enumerate() {
            let role = model.roles[mi];
            let mut eyes_u = [EyeU::default(); 2];
            let mut n_eyes = 0;
            if role == Role::Eye {
                let base = m
                    .base
                    .and_then(|t| model.texture_image.get(t))
                    .map(|&i| &model.images[i]);
                for mesh in model.meshes.iter().filter(|x| x.material == mi) {
                    for e in eyes::fit(mesh) {
                        if n_eyes < 2 {
                            let limbus = base
                                .and_then(|img| eyes::limbus(&e, img))
                                .unwrap_or(eyes::LIMBUS);
                            eyes_u[n_eyes] = EyeU {
                                center: e.center.extend(e.radius).into(),
                                axis: e.axis.extend(e.k).into(),
                                e1: e.e1.extend(limbus).into(),
                                e2: e.e2.extend(0.0).into(),
                                uv: [e.center_uv.x, e.center_uv.y, e.half_uv.x, e.half_uv.y],
                            };
                            n_eyes += 1;
                        }
                        eyes_all.push(e);
                    }
                }
            }
            let has_tan = model.meshes.iter().any(|x| {
                x.material == mi
                    && x.tangents
                        .iter()
                        .any(|t| t.truncate().length_squared() > 0.0)
            });
            let u = MatU {
                color: m.color.into(),
                p0: [
                    m.roughness,
                    m.metallic,
                    m.specular,
                    m.alpha_cutoff.unwrap_or(-1.0),
                ],
                p1: [
                    // Strand ribbons drawn as meshes (no fibers grown) shade as
                    // textured hair cards: the strand branch reads fiber data
                    // (color in the normal slot) a ribbon does not carry, and
                    // painted the hair with its normals (rainbow).
                    if role == Role::Strand && !self.settings.hair_fibers {
                        Role::Card
                    } else {
                        role
                    } as u32 as f32,
                    if m.normal.is_some() {
                        m.normal_scale
                    } else {
                        0.0
                    },
                    m.occlusion.map_or(0.0, |o| o.1),
                    if has_tan { 1.0 } else { 0.0 },
                ],
                p2: [
                    m.clearcoat.map_or(0.0, |c| c.0),
                    m.clearcoat.map_or(0.0, |c| c.1),
                    m.transmission.map_or(0.0, |t| t.0),
                    m.anisotropy,
                ],
                tint: m
                    .transmission
                    .map_or(Vec3::ONE, |t| t.1)
                    .extend(n_eyes as f32)
                    .into(),
                sheen: m.sheen.map_or([0.0; 4], |s| s.0.extend(s.1).into()),
                eyes: eyes_u,
            };
            let buf = gpu::buffer(
                d,
                &[u],
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                "material",
            );
            let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&m.name),
                layout: &self.mat_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            tex(m.base).unwrap_or(&self.white_srgb),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            tex(m.normal).unwrap_or(&self.flat_normal),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            tex(m.orm).unwrap_or(&self.white),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(
                            tex(m.occlusion.map(|o| o.0)).unwrap_or(&self.white),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.s_mat),
                    },
                ],
            });
            let follow = (role == Role::Eye)
                .then(|| {
                    model
                        .meshes
                        .iter()
                        .filter(|e| e.material == mi)
                        .find_map(|e| {
                            e.bind
                                .as_ref()
                                .map(|b| (b.skin, (b.joints[0], b.weights[0])))
                        })
                })
                .flatten();
            materials.push(DrawMaterial {
                uniform: u,
                buffer: buf,
                follow,
                bind,
                role,
                double_sided: m.double_sided
                    || matches!(role, Role::Strand | Role::Card | Role::Lash),
            });
        }
        // Fiber hair replaces ribbon strands; scalp cards stay only as the
        // fallback for renderers without strands.
        let mut strands = Vec::new();
        for m in model
            .meshes
            .iter()
            .filter(|m| self.settings.hair_fibers && model.roles[m.material] == Role::Strand)
        {
            let mat = &model.materials[m.material];
            let base = mat
                .base
                .and_then(|t| model.texture_image.get(t))
                .map(|&i| &model.images[i]);
            let strands::Guides { points, mut pts } =
                strands::guides(m, base, mat.color.truncate() * mat.fiber_gain, mat.curl);
            let skin: Vec<Vec3> = model
                .meshes
                .iter()
                .filter(|s| model.roles[s.material] == Role::Skin)
                .flat_map(|s| s.indices.iter().map(|&i| s.positions[i as usize]))
                .collect();
            if pts.is_empty() {
                continue;
            }
            // Every real hair a guide stands for, or the share drawn, each
            // widened to keep the guide's cross-section.
            let hairs = strands::fibers_per_guide(&pts, points);
            let children = (hairs * self.settings.fiber_share).round().max(1.0);
            let fiber = strands::FIBER_WIDTH * hairs / children;
            let density = strands::occlusion(&mut pts, points, &skin, hairs * strands::FIBER_WIDTH);
            let buf = gpu::buffer(
                d,
                &pts,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                "guides",
            );
            let params = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hair"),
                size: std::mem::size_of::<HairU>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("strands"),
                layout: &self.strand_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                ],
            });
            // Each guide point rides the card vertex nearest it: the cards'
            // own skin, as every glTF viewer moves them (long hair blends
            // from the head to the chest; a ponytail swings on its joints).
            // Cards without one: the whole guide rides the skin vertex
            // nearest its root.
            let skinned: Vec<(Vec3, crate::anim::Influence, usize)> = model
                .meshes
                .iter()
                .filter(|s| model.roles[s.material] == Role::Skin)
                .filter_map(|s| s.bind.as_ref().map(|b| (s, b)))
                .flat_map(|(s, b)| {
                    (0..s.positions.len())
                        .map(move |i| (s.positions[i], (b.joints[i], b.weights[i]), b.skin))
                })
                .collect();
            let (follow, follow_skin) = if let Some(b) = m.bind.as_ref() {
                let near: Vec<(Vec3, crate::anim::Influence)> = m
                    .positions
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| (p, (b.joints[i], b.weights[i])))
                    .collect();
                let at: Vec<Vec3> = pts.iter().map(|p| Vec3::from_slice(&p.pos[..3])).collect();
                (crate::anim::follow_roots(&at, &near), b.skin)
            } else if skinned.is_empty() {
                (Vec::new(), 0)
            } else {
                let roots: Vec<Vec3> = pts
                    .chunks(points)
                    .map(|g| Vec3::from_slice(&g[0].pos[..3]))
                    .collect();
                let near: Vec<(Vec3, crate::anim::Influence)> =
                    skinned.iter().map(|s| (s.0, s.1)).collect();
                let per_guide = crate::anim::follow_roots(&roots, &near);
                (
                    per_guide
                        .into_iter()
                        .flat_map(|f| std::iter::repeat_n(f, points))
                        .collect(),
                    skinned[0].2,
                )
            };
            let guides = (pts.len() / points) as u32;
            let passes = {
                let n = pts.len().max(1) as f32;
                let mean = pts
                    .iter()
                    .map(|p| (p.color[0] + p.color[1] + p.color[2]) / 3.0)
                    .sum::<f32>()
                    / n;
                (mean / mat.scatter_gain.max(1e-3)).clamp(0.0, 1.0).sqrt()
            };
            strands.push(StrandSet {
                bind,
                guide_buf: buf,
                rest: pts,
                follow,
                skin: follow_skin,
                params,
                guides,
                points: points as u32,
                children: children as u32,
                fiber,
                density,
                curl: mat.curl.map_or([0.0; 2], |(p, r)| [p, r]),
                scatter_gain: mat.scatter_gain,
                passes,
                palette: {
                    let n = mat.palette.len().min(8);
                    let mean = mat.palette[..n].iter().copied().sum::<Vec3>() / n.max(1) as f32;
                    mat.palette[..n]
                        .iter()
                        .map(|c| (*c / mean.max(Vec3::splat(1e-4))).extend(1.0).into())
                        .collect()
                },
                material: m.material,
            });
        }
        let has_strands = !strands.is_empty();
        let drawn = |m: &&crate::glb::Mesh| match model.roles[m.material] {
            Role::Strand => !has_strands,
            Role::Card => !has_strands,
            _ => true,
        };
        let v = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST;
        // A character with clips is re-skinned every frame: drawn untessellated.
        let animated = model.rig.as_ref().is_some_and(|r| !r.clips.is_empty());
        let levels = if animated {
            0
        } else {
            self.settings.tessellation
        };
        let smooth: Vec<(usize, std::borrow::Cow<crate::glb::Mesh>)> = model
            .meshes
            .iter()
            .enumerate()
            .filter(|(_, m)| drawn(m))
            .map(|(i, m)| {
                let mut c = std::borrow::Cow::Borrowed(m);
                if model.roles[m.material] == Role::Skin {
                    for _ in 0..levels {
                        c = std::borrow::Cow::Owned(crate::tessellate::phong(&c));
                    }
                }
                (i, c)
            })
            .collect();
        let meshes: Vec<DrawMesh> = smooth
            .iter()
            .map(|(i, m)| DrawMesh {
                source: *i,
                buffers: [
                    gpu::buffer(d, &m.positions, v, "pos"),
                    gpu::buffer(d, &m.normals, v, "nrm"),
                    gpu::buffer(d, &m.uvs, v, "uv"),
                    gpu::buffer(d, &m.tangents, v, "tan"),
                ],
                index: gpu::buffer(d, &m.indices, wgpu::BufferUsages::INDEX, "index"),
                count: m.indices.len() as u32,
                material: m.material,
            })
            .collect();
        let mut order: Vec<usize> = (0..meshes.len()).collect();
        order.sort_by_key(|&i| model.materials[meshes[i].material].alpha_cutoff.is_some());
        Character {
            meshes,
            materials,
            bounds: model.bounds,
            eyes: eyes_all,
            strands,
            order,
            hair_tint: Vec3::ONE,
            hair_hidden: false,
        }
    }

    /// Pose `ch` (uploaded from `model`) by these node world matrices
    /// (`Rig::world`): every skinned mesh re-skinned from its bind data, each
    /// hair guide point moved with the joints it follows. No-op unrigged.
    pub fn pose(
        &mut self,
        ch: &mut Character,
        model: &Model,
        world: &[Mat4],
        weights: &crate::anim::Weights,
    ) {
        let Some(rig) = &model.rig else { return };
        let joints: Vec<Vec<Mat4>> = (0..rig.skins.len())
            .map(|s| rig.joint_matrices(s, world))
            .collect();
        for m in &ch.meshes {
            let Some(b) = &model.meshes[m.source].bind else {
                continue;
            };
            let (p, n, t) = b.skin(&joints[b.skin], weights.get(&b.node).map(Vec::as_slice));
            self.queue
                .write_buffer(&m.buffers[0], 0, bytemuck::cast_slice(&p));
            self.queue
                .write_buffer(&m.buffers[1], 0, bytemuck::cast_slice(&n));
            if model.meshes[m.source].tangents.len() == t.len() {
                self.queue
                    .write_buffer(&m.buffers[3], 0, bytemuck::cast_slice(&t));
            }
        }
        // The eyeballs' frames move with the joints their mesh follows.
        let delta = |skin: usize| -> Vec<Mat4> {
            let loaded = rig.joint_matrices(skin, &rig.posed);
            joints[skin]
                .iter()
                .zip(&loaded)
                .map(|(now, was)| *now * was.inverse())
                .collect()
        };
        for mat in &ch.materials {
            let Some((skin, (j, w))) = mat.follow else {
                continue;
            };
            let m = crate::anim::blend(&delta(skin), j, w);
            let mut u = mat.uniform;
            for e in &mut u.eyes {
                let c = m.transform_point3(Vec3::from_slice(&e.center[..3]));
                e.center[..3].copy_from_slice(&c.to_array());
                for v in [&mut e.axis, &mut e.e1, &mut e.e2] {
                    let d = m
                        .transform_vector3(Vec3::from_slice(&v[..3]))
                        .normalize_or_zero();
                    v[..3].copy_from_slice(&d.to_array());
                }
            }
            self.queue
                .write_buffer(&mat.buffer, 0, bytemuck::bytes_of(&u));
        }
        for st in &ch.strands {
            if st.follow.is_empty() {
                continue;
            }
            // The guides were built in the load pose: move them by each
            // joint's change from it.
            let loaded = rig.joint_matrices(st.skin, &rig.posed);
            let delta: Vec<Mat4> = joints[st.skin]
                .iter()
                .zip(&loaded)
                .map(|(now, was)| *now * was.inverse())
                .collect();
            let mut pts = st.rest.clone();
            for (p, (j, w)) in pts.iter_mut().zip(&st.follow) {
                let m = crate::anim::blend(&delta, *j, *w);
                let pos = m.transform_point3(Vec3::from_slice(&p.pos[..3]));
                let side = m
                    .transform_vector3(Vec3::from_slice(&p.side[..3]))
                    .normalize_or_zero();
                let bent = m
                    .transform_vector3(Vec3::from_slice(&p.bent[..3]))
                    .normalize_or_zero();
                p.pos[..3].copy_from_slice(&pos.to_array());
                p.side[..3].copy_from_slice(&side.to_array());
                p.bent[..3].copy_from_slice(&bent.to_array());
            }
            self.queue
                .write_buffer(&st.guide_buf, 0, bytemuck::cast_slice(&pts));
        }
        self.reset_accumulation();
    }

    fn targets(&mut self, size: (u32, u32)) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let d = &self.device;
        self.targets = Some(Targets {
            size,
            pre_depth: tex_view(d, size, DEPTH, "pre depth"),
            pre_normal: tex_view(d, size, HDR, "pre normal"),
            ao: tex_view(d, size, AO, "ao"),
            color: tex_view(d, size, HDR, "color"),
            irr: tex_view(d, size, HDR, "irr"),
            albedo: tex_view(d, size, ALBEDO, "albedo"),
            depth: tex_view(d, size, DEPTH, "depth"),
            sss_tmp: tex_view(d, size, HDR, "sss tmp"),
            sss: tex_view(d, size, HDR, "sss"),
            accum: [
                tex_view(d, size, wgpu::TextureFormat::Rgba32Float, "accum 0"),
                tex_view(d, size, wgpu::TextureFormat::Rgba32Float, "accum 1"),
            ],
        });
        self.accumulated = 0;
    }

    /// Start accumulating anew (the scene changed without the camera moving).
    pub fn reset_accumulation(&mut self) {
        self.accumulated = 0;
    }

    /// Frames accumulated for the current view.
    pub fn accumulated(&self) -> u32 {
        self.accumulated
    }

    /// Key-light shadow frustum: orthographic around a sphere of `focus`.
    fn shadow_vp(&self, focus: Vec3, radius: f32, ch: &Character) -> (Mat4, f32) {
        let l = self.studio.boxes[0].dir;
        let up = if l.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };
        let view = Mat4::look_at_rh(focus + l, focus, up);
        // Depth range: every corner of the model's bounds (all occluders).
        let (lo, hi) = ch.bounds;
        let (mut zn, mut zf) = (f32::MAX, f32::MIN);
        for k in 0..8 {
            let c = Vec3::new(
                if k & 1 == 0 { lo.x } else { hi.x },
                if k & 2 == 0 { lo.y } else { hi.y },
                if k & 4 == 0 { lo.z } else { hi.z },
            );
            let z = -view.transform_point3(c).z;
            zn = zn.min(z);
            zf = zf.max(z);
        }
        let (zn, zf) = (zn - 0.05, zf + 0.05);
        (
            Mat4::orthographic_rh(-radius, radius, -radius, radius, zn, zf) * view,
            zf - zn,
        )
    }

    /// Render one frame into `output` (a `width` x `height` view of `format`).
    /// Frames from an unchanged camera accumulate (antialiasing, soft
    /// shadows, AO converge); any camera change restarts.
    pub fn render(
        &mut self,
        ch: &Character,
        cam: &Camera,
        output: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        size: (u32, u32),
    ) {
        self.targets(size);
        let key: [f32; 16] = cam.view().to_cols_array();
        if self.last_view != Some(key) {
            self.accumulated = 0;
            self.last_view = Some(key);
        }
        let (w, h) = (size.0 as f32, size.1 as f32);
        let near = 0.02;
        let far = 50.0;
        let mut proj = Mat4::perspective_rh(cam.fov_y, w / h, near, far);
        // Sub-pixel jitter (Halton 2,3) for accumulation antialiasing.
        let n = self.accumulated;
        let halton = |mut i: u32, b: u32| {
            let (mut f, mut r) = (1.0f32, 0.0f32);
            i += 1;
            while i > 0 {
                f /= b as f32;
                r += f * (i % b) as f32;
                i /= b;
            }
            r
        };
        let (jx, jy) = if n == 0 {
            (0.0, 0.0)
        } else {
            (
                (halton(n, 2) - 0.5) * 2.0 / w,
                (halton(n, 3) - 0.5) * 2.0 / h,
            )
        };
        proj.z_axis.x -= jx;
        proj.z_axis.y -= jy;
        let view = cam.view();
        let vp = proj * view;
        let focus_r =
            (cam.eye - cam.target).length() * (cam.fov_y * 0.5).tan() * 1.6 * (w / h).max(1.0);
        let (svp, range) = self.shadow_vp(cam.target, focus_r, ch);
        if self.shadow_size != self.settings.shadow_size {
            self.shadow_size = self.settings.shadow_size;
            self.shadow = shadow_map(&self.device, self.shadow_size, "shadow");
            self.hair_shadow = hair_shadow_maps(&self.device, self.shadow_size);
        }
        let texel_m = 2.0 * focus_r / self.shadow_size as f32;
        let texel_uv = 1.0 / self.shadow_size as f32;
        let key_box = self.studio.boxes[0];
        let search_uv = (key_box.radius.tan() * 0.08 * texel_uv / texel_m)
            .clamp(texel_uv * 2.0, texel_uv * 64.0);
        let mut boxes = [BoxU::zeroed(); 4];
        for (i, b) in self.studio.boxes.iter().take(4).enumerate() {
            boxes[i] = BoxU {
                dir: b.dir.extend(b.radius).into(),
                irradiance: b
                    .irradiance
                    .extend(if b.shadows { 1.0 } else { 0.0 })
                    .into(),
            };
        }
        // What the densest hair passes on, for light crossing it to
        // whatever is behind (skin, clothes; the screen passes' occlusion).
        let hair_passes = ch
            .strands
            .iter()
            .max_by(|a, b| a.density.total_cmp(&b.density))
            .map_or(0.0, |s| s.passes);
        let fu = FrameU {
            view_proj: vp.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            shadow_vp: svp.to_cols_array_2d(),
            cam_pos: cam.eye.extend(1.0).into(),
            viewport: [w, h, 1.0 / w, 1.0 / h],
            jitter: [jx, jy, self.frame_index as f32, 0.0],
            // One deep-shadow density for the frame: the densest hair's.
            shadow: [
                texel_uv,
                range,
                ch.strands.iter().map(|s| s.density).fold(0.0, f32::max),
                search_uv,
            ],
            // What the densest hair passes on, for light crossing it to
            // whatever is behind (skin, clothes).
            shadow2: [texel_m, hair_passes, 0.0, 0.0],
            env: [
                1.0,
                ENV_MIPS as f32,
                1.0,
                self.studio.boxes.len().min(4) as f32,
            ],
            background: self.studio.background.extend(1.0).into(),
            boxes,
            sh: self.sh.map(|c| c.extend(0.0).into()),
            sheen_e: *sheen_albedo(),
        };
        self.queue
            .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&fu));
        for st in &ch.strands {
            let mut palette = [[0.0; 4]; 8];
            palette[..st.palette.len()].copy_from_slice(&st.palette);
            let hu = HairU {
                points: st.points,
                children: st.children,
                fiber: st.fiber,
                spread: self.settings.hair_spread,
                curl: [
                    st.curl[0],
                    st.curl[1],
                    st.palette.len() as f32,
                    st.scatter_gain,
                ],
                tint: ch.hair_tint.extend(0.0).into(),
                palette,
            };
            self.queue
                .write_buffer(&st.params, 0, bytemuck::bytes_of(&hu));
        }

        let focal = h * 0.5 * proj.y_axis.y;
        let key_view = self.studio.boxes.first().map_or(Vec3::Z, |b| {
            view.transform_vector3(b.dir).normalize_or(Vec3::Z)
        });
        let kernel = sss_kernel();
        let post = |dir: [f32; 2], count: f32| PostU {
            inv_proj: proj.inverse().to_cols_array_2d(),
            viewport: [w, h, 1.0 / w, 1.0 / h],
            proj: [
                focal,
                self.settings.ao_radius,
                self.frame_index as f32,
                count,
            ],
            dir: [dir[0], dir[1], self.settings.sss_scale, hair_passes],
            tone: [
                self.settings.exposure,
                if format.is_srgb() { 0.0 } else { 1.0 },
                self.settings.ao_slices.max(1) as f32,
                self.settings.ao_steps.max(1) as f32,
            ],
            light: key_view.extend(CONTACT_REACH).into(),
            kernel,
        };
        self.queue.write_buffer(
            &self.post_bufs[0],
            0,
            bytemuck::bytes_of(&post([0.0, 0.0], n as f32)),
        );
        self.queue.write_buffer(
            &self.post_bufs[1],
            0,
            bytemuck::bytes_of(&post([1.0, 0.0], 0.0)),
        );
        self.queue.write_buffer(
            &self.post_bufs[2],
            0,
            bytemuck::bytes_of(&post([0.0, 1.0], 0.0)),
        );
        self.queue.write_buffer(
            &self.post_bufs[3],
            0,
            bytemuck::bytes_of(&post([0.0, 0.0], 0.0)),
        );

        if !self.pipes.tonemap.contains_key(&format) {
            let p = self
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("tonemap"),
                    layout: Some(&self.pipes.post_layout),
                    vertex: wgpu::VertexState {
                        module: &self.pipes.post_module,
                        entry_point: Some("vs_full"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &self.pipes.post_module,
                        entry_point: Some("fs_tonemap"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
            self.pipes.tonemap.insert(format, p);
        }

        let t = self.targets.as_ref().expect("targets");
        let d = &self.device;
        let scene_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene"),
            layout: &self.scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.shadow),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.hair_shadow[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.hair_shadow[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.s_cmp),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.env),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.s_lin),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&t.ao),
                },
            ],
        });
        let post_bind =
            |buf: &wgpu::Buffer, depth: &wgpu::TextureView, tex: [&wgpu::TextureView; 4]| {
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("post"),
                    layout: &self.post_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(depth),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(tex[0]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(tex[1]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(tex[2]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(tex[3]),
                        },
                    ],
                })
            };
        let (cur, prev) = ((n % 2) as usize, ((n + 1) % 2) as usize);
        let gtao_bind = post_bind(
            &self.post_bufs[0],
            &t.pre_depth,
            [&t.pre_normal, &t.pre_normal, &t.pre_normal, &t.pre_normal],
        );
        let sss_h = post_bind(
            &self.post_bufs[1],
            &t.depth,
            [&t.irr, &t.irr, &t.irr, &t.irr],
        );
        let sss_v = post_bind(
            &self.post_bufs[2],
            &t.depth,
            [&t.sss_tmp, &t.sss_tmp, &t.sss_tmp, &t.sss_tmp],
        );
        let compose = post_bind(
            &self.post_bufs[0],
            &t.depth,
            [&t.color, &t.sss, &t.albedo, &t.accum[prev]],
        );
        let tone = post_bind(
            &self.post_bufs[3],
            &t.depth,
            [&t.accum[cur], &t.accum[cur], &t.accum[cur], &t.accum[cur]],
        );

        let mut enc = d.create_command_encoder(&Default::default());
        let draw = |pass: &mut wgpu::RenderPass,
                    pipes: &[wgpu::RenderPipeline; 2],
                    filter: &dyn Fn(Role) -> bool| {
            for &i in &ch.order {
                let m = &ch.meshes[i];
                let mat = &ch.materials[m.material];
                if !filter(mat.role) {
                    continue;
                }
                pass.set_pipeline(&pipes[mat.double_sided as usize]);
                pass.set_bind_group(1, &mat.bind, &[]);
                for (k, b) in m.buffers.iter().enumerate() {
                    pass.set_vertex_buffer(k as u32, b.slice(..));
                }
                pass.set_index_buffer(m.index.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..m.count, 0, 0..1);
            }
        };
        let is_hair = |r: Role| matches!(r, Role::Strand | Role::Card | Role::Lash);
        let fibers = |pass: &mut wgpu::RenderPass, pipe: &wgpu::RenderPipeline| {
            if ch.hair_hidden {
                return;
            }
            pass.set_pipeline(pipe);
            for st in &ch.strands {
                pass.set_bind_group(1, &ch.materials[st.material].bind, &[]);
                pass.set_bind_group(3, &st.bind, &[]);
                pass.draw(0..6 * (st.points - 1), 0..st.guides * st.children);
            }
        };
        // (map, hair, depth side: 0 nearest, 1 farthest).
        for (target, hair, side) in [
            (&self.shadow, false, 0),
            (&self.hair_shadow[0], true, 0),
            (&self.hair_shadow[1], true, 1),
        ] {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: target,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(if side == 0 { 1.0 } else { 0.0 }),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.frame_bind, &[]);
            // Eyeballs do not cast: the lids over them do (an eyeball's own
            // depth in the map self-shadows it at grazing light).
            draw(&mut pass, &self.pipes.shadow[side], &|r| {
                is_hair(r) == hair && r != Role::Eye
            });
            if hair {
                fibers(&mut pass, &self.pipes.strand_shadow[side]);
            }
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("prepass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.pre_normal,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.pre_depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.frame_bind, &[]);
            draw(&mut pass, &self.pipes.prepass, &|_| true);
            fibers(&mut pass, &self.pipes.strand_prepass);
        }
        let fullscreen = |enc: &mut wgpu::CommandEncoder,
                          pipe: &wgpu::RenderPipeline,
                          bind: &wgpu::BindGroup,
                          target: &wgpu::TextureView| {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fullscreen"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bind, &[]);
            pass.draw(0..3, 0..1);
        };
        fullscreen(&mut enc, &self.pipes.gtao, &gtao_bind, &t.ao);
        {
            let bg = self.studio.background;
            let clear = |c: wgpu::Color| wgpu::Operations {
                load: wgpu::LoadOp::Clear(c),
                store: wgpu::StoreOp::Store,
            };
            let att = |view, c| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: clear(c),
                })
            };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[
                    att(
                        &t.color,
                        wgpu::Color {
                            r: bg.x as f64,
                            g: bg.y as f64,
                            b: bg.z as f64,
                            a: 1.0,
                        },
                    ),
                    att(&t.irr, wgpu::Color::TRANSPARENT),
                    att(&t.albedo, wgpu::Color::TRANSPARENT),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(clear_depth()),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.frame_bind, &[]);
            pass.set_bind_group(2, &scene_bind, &[]);
            draw(&mut pass, &self.pipes.main, &|_| true);
            fibers(&mut pass, &self.pipes.strand_main);
        }
        fullscreen(&mut enc, &self.pipes.sss, &sss_h, &t.sss_tmp);
        fullscreen(&mut enc, &self.pipes.sss, &sss_v, &t.sss);
        fullscreen(&mut enc, &self.pipes.compose, &compose, &t.accum[cur]);
        fullscreen(&mut enc, &self.pipes.tonemap[&format], &tone, output);
        self.queue.submit([enc.finish()]);
        self.accumulated += 1;
        self.frame_index = self.frame_index.wrapping_add(1);
    }
}

fn clear_depth() -> wgpu::Operations<f32> {
    wgpu::Operations {
        load: wgpu::LoadOp::Clear(1.0),
        store: wgpu::StoreOp::Store,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sheen reflects a share of the light (never more than all of it), the
    /// most at grazing view, and a rougher sheen reflects more head on.
    #[test]
    fn sheen_albedo_is_a_share_rising_to_grazing() {
        let t = sheen_albedo();
        let e = |i: usize, j: usize| {
            let k = j * SHEEN_MU + i;
            t[k / 4][k % 4]
        };
        for j in 1..SHEEN_ROUGH {
            for i in 0..SHEEN_MU {
                assert!(e(i, j) > 0.0 && e(i, j) <= 1.0, "E({i},{j}) = {}", e(i, j));
            }
            assert!(e(0, j) > e(SHEEN_MU - 1, j));
        }
        assert!(e(SHEEN_MU - 1, SHEEN_ROUGH - 1) > e(SHEEN_MU - 1, 1));
    }
}
