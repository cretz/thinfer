//! Kimodo (NVIDIA, Kimodo-SOMA-RP-v1.2): text + kinematic constraints ->
//! human motion on the SOMA skeleton. A two-stage transformer denoiser
//! (DDIM) conditioned on one LLM2Vec (Llama-3-8B, bidirectional) embedding
//! per prompt.

pub mod band;
pub mod bvh;
pub mod correct;
pub mod denoiser;
pub mod encode;
pub mod manifest;
pub mod motion;
pub mod skeleton;
pub mod source;
pub mod text;
pub mod timeline;
