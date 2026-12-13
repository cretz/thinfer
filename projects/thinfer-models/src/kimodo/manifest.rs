//! Kimodo files, used as shipped: the f32 denoiser safetensors + motion stats
//! (NVIDIA Open Model License), the Meta-Llama-3-8B-Instruct GGUF from an
//! ungated license-permitted mirror (bartowski; q8 = parity canary, q4 =
//! default), and the two LLM2Vec LoRAs + the Llama-3 tokenizer (McGill-NLP).

use thinfer_core::manifest::{FileRef, ModelManifest};

pub const REPO: &str = "nvidia/Kimodo-SOMA-RP-v1.2";
pub const REPO_LLAMA: &str = "bartowski/Meta-Llama-3-8B-Instruct-GGUF";
pub const REPO_MNTP: &str = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp";
pub const REPO_SUPERVISED: &str = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised";

pub mod role {
    pub const DENOISER: &str = "kimodo/denoiser";
    pub const STATS_ROOT_MEAN: &str = "kimodo/stats-global-root-mean";
    pub const STATS_ROOT_STD: &str = "kimodo/stats-global-root-std";
    pub const STATS_LOCAL_MEAN: &str = "kimodo/stats-local-root-mean";
    pub const STATS_LOCAL_STD: &str = "kimodo/stats-local-root-std";
    pub const STATS_BODY_MEAN: &str = "kimodo/stats-body-mean";
    pub const STATS_BODY_STD: &str = "kimodo/stats-body-std";
    pub const LLAMA: &str = "kimodo/llama";
    pub const LORA_MNTP: &str = "kimodo/lora-mntp";
    pub const LORA_SUPERVISED: &str = "kimodo/lora-supervised";
    pub const TOKENIZER: &str = "kimodo/tokenizer";
}

const COMMON: [(&str, FileRef); 10] = [
    (role::DENOISER, FileRef::new(REPO, "model.safetensors")),
    (
        role::STATS_ROOT_MEAN,
        FileRef::new(REPO, "stats/motion/global_root/mean.npy"),
    ),
    (
        role::STATS_ROOT_STD,
        FileRef::new(REPO, "stats/motion/global_root/std.npy"),
    ),
    (
        role::STATS_LOCAL_MEAN,
        FileRef::new(REPO, "stats/motion/local_root/mean.npy"),
    ),
    (
        role::STATS_LOCAL_STD,
        FileRef::new(REPO, "stats/motion/local_root/std.npy"),
    ),
    (
        role::STATS_BODY_MEAN,
        FileRef::new(REPO, "stats/motion/body/mean.npy"),
    ),
    (
        role::STATS_BODY_STD,
        FileRef::new(REPO, "stats/motion/body/std.npy"),
    ),
    (
        role::LORA_MNTP,
        FileRef::new(REPO_MNTP, "adapter_model.safetensors"),
    ),
    (
        role::LORA_SUPERVISED,
        FileRef::new(REPO_SUPERVISED, "adapter_model.safetensors"),
    ),
    (role::TOKENIZER, FileRef::new(REPO_MNTP, "tokenizer.json")),
];

const fn files(llama: &'static str) -> [(&'static str, FileRef); 11] {
    let mut out = [(role::LLAMA, FileRef::new(REPO_LLAMA, llama)); 11];
    let mut i = 0;
    while i < COMMON.len() {
        out[i + 1] = COMMON[i];
        i += 1;
    }
    out
}

const FILES_Q8: [(&str, FileRef); 11] = files("Meta-Llama-3-8B-Instruct-Q8_0.gguf");
const FILES_Q4: [(&str, FileRef); 11] = files("Meta-Llama-3-8B-Instruct-Q4_K_M.gguf");

/// Llama-3 text encoder at Q8_0: the parity canary.
pub static MANIFEST_Q8: ModelManifest = ModelManifest {
    id: "kimodo-q8",
    files: &FILES_Q8,
};

/// Llama-3 text encoder at Q4_K_M: the default.
pub static MANIFEST_Q4: ModelManifest = ModelManifest {
    id: "kimodo-q4",
    files: &FILES_Q4,
};
