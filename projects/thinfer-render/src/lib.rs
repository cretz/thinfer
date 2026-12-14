//! Lifelike real-time character rendering on wgpu (native and web): skin
//! with subsurface scattering, refracting eyes, fiber-shaded hair, soft
//! studio lighting. Input is a standard glTF/GLB character.

pub mod env;
pub mod eyes;
pub mod glb;
mod gpu;
mod renderer;
mod strands;
mod tessellate;
#[cfg(target_arch = "wasm32")]
mod web;

pub use renderer::{Camera, Character, Renderer, Settings, Shaders};
