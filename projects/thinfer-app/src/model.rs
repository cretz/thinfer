//! The engine side of the model ids ([`thinfer_client::model`]): manifests,
//! file roles and pipeline configs, as one extension trait per id type.

pub use thinfer_client::model::*;
use thinfer_core::manifest::ModelManifest;
use thinfer_models::hunyuan::manifest as hunmf;
use thinfer_models::ideogram4::manifest as idmf;
use thinfer_models::krea::manifest as kreamf;
use thinfer_models::llm::manifest as llmmf;
use thinfer_models::ltx::manifest as ltxmf;
use thinfer_models::minimax::manifest as mmmf;
use thinfer_models::moss_sfx::manifest as sfxmf;
use thinfer_models::qwen_image::manifest as qimf;
use thinfer_models::qwen_image21::manifest as qi21mf;
use thinfer_models::qwen3_tts::manifest as ttsmf;
use thinfer_models::wan::manifest as wanmf;
use thinfer_models::z_image::manifest as zmf;

/// An image id's engine side: its manifest and files.
pub trait ImageModelEngine {
    fn manifest(self) -> &'static ModelManifest;
    /// File set from the shared Z-Image variant registry (keyed by `Display`).
    /// Z-Image only: Ideogram-4 sources its files by role (see
    /// [`Self::required_roles`]); call sites must branch on [`ImageModelId::kind`].
    fn variant(self) -> &'static zmf::VariantFiles;
    /// For non-registry models (Ideogram-4), the manifest roles a generate
    /// needs. Empty for Z-Image (it uses the variant registry instead).
    fn required_roles(self) -> &'static [&'static str];
}

impl ImageModelEngine for ImageModelId {
    fn manifest(self) -> &'static ModelManifest {
        match self.kind() {
            ImageKind::ZImage => &zmf::MANIFEST,
            ImageKind::Ideogram4 => &idmf::MANIFEST,
            ImageKind::QwenImageEdit | ImageKind::QwenImage => &qimf::MANIFEST,
            ImageKind::Krea2 => &kreamf::MANIFEST,
            ImageKind::QwenImage21 => &qi21mf::MANIFEST,
        }
    }

    fn variant(self) -> &'static zmf::VariantFiles {
        debug_assert_eq!(self.kind(), ImageKind::ZImage, "variant() is Z-Image only");
        zmf::variant(&self.to_string()).expect("ImageModelId missing from VARIANTS registry")
    }

    fn required_roles(self) -> &'static [&'static str] {
        match self {
            ImageModelId::Ideogram4Q8 => idmf::RUNTIME_ROLES_Q8,
            // Q8_0 DiT for now (Q4_K_M streaming is a later perf task).
            ImageModelId::QwenImageEditRapid => qimf::RUNTIME_ROLES_Q8,
            // t2i omits the vision tower (mmproj) + preprocessor.
            ImageModelId::QwenImageRapid => qimf::RUNTIME_ROLES_T2I_Q8,
            // Krea sources by role (Q8_0 canary DiT + Qwen3-VL encoder + VAE).
            ImageModelId::Krea2Turbo => kreamf::RUNTIME_ROLES_Q8,
            ImageModelId::QwenImage21Turbo => qi21mf::RUNTIME_ROLES_Q4,
            // Z-Image uses the variant registry, not roles.
            _ => &[],
        }
    }
}

/// A video id's engine side: manifests, file roles, DiT configs.
pub trait VideoModelEngine {
    fn manifest(self) -> &'static ModelManifest;
    /// LTX DiT GGUF role for this variant: Q8_0 (quality baseline) or Q4_K_M
    /// (footprint). Panics for non-LTX -- guard with [`VideoModelId::is_ltx`].
    fn ltx_dit_role(self) -> &'static str;
    /// LTX text-encoder GGUF role for an [`EncoderQuant`] choice: the Q8_0
    /// baseline (uniform per-site, the conditioning-quality default) or the Q4_K_M
    /// variant (7.3G vs 12.5G; ~2.8x faster encode, lower-precision conditioning).
    /// The encoder's per-site dequant reads the Q4_K/Q6_K mix directly. Shared by
    /// every LTX variant (the encoder is common to all).
    fn ltx_encoder_role(self, encoder: EncoderQuant) -> &'static str;
    /// The distill-LoRA stack to fold into the `dev` DiT, as `(role, strength)`
    /// pairs accumulated in order (see `ltx::lora`). Default = the single distill
    /// slot at 1.0. `THINFER_LTX_DISTILL=stack` -> the distilled ComfyUI workflow
    /// recipe: the distill slot @ 0.7 + official `distilled-lora-384 @ 0.5` (the
    /// distill applied at <1.0 may cut the illustrative skew of the 1.0
    /// single-fold). Dev-only.
    fn distill_stack(self) -> Vec<(&'static str, f32)>;
    /// LTX joint-AV runtime role list for this variant (Q8_0 vs Q4_K_M DiT).
    fn ltx_runtime_roles(self) -> &'static [&'static str];
    /// Wan variant-registry entry. Wan models only (LTX sources by role; see
    /// [`VideoModelId::is_ltx`]). Panics for LTX -- guard call sites with `is_ltx`.
    fn variant(self) -> &'static wanmf::VariantFiles;
    /// The roles a MiniMax-family t2va generate downloads and opens.
    fn minimax_roles(self) -> &'static [&'static str];
    /// The packed-row limit of a MiniMax-family run: FastH3's NVFP4 block or
    /// the GGUF block when `accelerated`, else the backend block's.
    fn minimax_row_limit(self, accelerated: bool) -> usize;
    /// The DiT a MiniMax-family id runs.
    fn minimax_dit_config(self) -> thinfer_models::minimax::DitConfig;
    /// The Wan-manifest tiny-decoder role a `VaeChoice::Tiny` request pulls for
    /// this model: the tiny decoder must pair with the variant's FULL VAE
    /// latent space (`lighttaew2_2` for the Wan2.2 z48 line, `taew2_1` for the
    /// Wan2.1 z16 AnyFlow). Wan models only; others resolve their VAE roles
    /// through their own manifests.
    fn wan_tiny_vae_role(self) -> &'static str;
}

impl VideoModelEngine for VideoModelId {
    fn manifest(self) -> &'static ModelManifest {
        match self {
            VideoModelId::Ltx23Distilled | VideoModelId::Ltx23DistilledQ4 => &ltxmf::MANIFEST,
            VideoModelId::Ltx23Dev | VideoModelId::Ltx23DevQ4 => &ltxmf::DEV_MANIFEST,
            VideoModelId::Ltx2Rapid => &ltxmf::LTX2_RAPID_MANIFEST,
            VideoModelId::Hunyuan15T2v | VideoModelId::Hunyuan15I2v => &hunmf::MANIFEST,
            VideoModelId::MinimaxH3
            | VideoModelId::MinimaxH3Turbo
            | VideoModelId::MinimaxH3TurboRef
            | VideoModelId::Fasth3Trim
            | VideoModelId::Fasth3V2
            | VideoModelId::Fasth3Omni
            | VideoModelId::HyperflowFlash
            | VideoModelId::HyperflowFlashRef => &mmmf::MANIFEST,
            _ => &wanmf::MANIFEST,
        }
    }

    fn ltx_dit_role(self) -> &'static str {
        match self {
            VideoModelId::Ltx23DistilledQ4 | VideoModelId::Ltx23DevQ4 => {
                ltxmf::role::DIT_GGUF_Q4_K_M
            }
            VideoModelId::Ltx23Distilled | VideoModelId::Ltx23Dev => ltxmf::role::DIT_GGUF_Q8_0,
            VideoModelId::Ltx2Rapid => ltxmf::role::DIT_GGUF_Q5_K_M,
            other => panic!("ltx_dit_role on non-LTX model {other}"),
        }
    }

    fn ltx_encoder_role(self, encoder: EncoderQuant) -> &'static str {
        debug_assert!(self.is_ltx());
        match encoder {
            EncoderQuant::Q4 => ltxmf::role::ENCODER_GGUF_Q4,
            EncoderQuant::Q8 => ltxmf::role::ENCODER_GGUF,
        }
    }

    fn distill_stack(self) -> Vec<(&'static str, f32)> {
        debug_assert!(self.folds_distill_lora());
        match std::env::var("THINFER_LTX_DISTILL").ok().as_deref() {
            Some("stack") => vec![
                (ltxmf::role::DISTILL_LORA, 0.7),
                (ltxmf::role::DISTILL_LORA_384, 0.5),
            ],
            _ => vec![(ltxmf::role::DISTILL_LORA, 1.0)],
        }
    }

    fn ltx_runtime_roles(self) -> &'static [&'static str] {
        match self {
            VideoModelId::Ltx23DistilledQ4 | VideoModelId::Ltx23DevQ4 => ltxmf::RUNTIME_ROLES_AV_Q4,
            VideoModelId::Ltx2Rapid => ltxmf::RUNTIME_ROLES_RAPID,
            _ => ltxmf::RUNTIME_ROLES_AV_Q8,
        }
    }

    fn variant(self) -> &'static wanmf::VariantFiles {
        debug_assert!(!self.is_ltx(), "variant() is Wan-only; LTX sources by role");
        wanmf::variant(&self.to_string()).expect("VideoModelId missing from VARIANTS registry")
    }

    fn minimax_roles(self) -> &'static [&'static str] {
        use thinfer_models::minimax::manifest as m;
        match self {
            VideoModelId::Fasth3Trim => m::RUNTIME_ROLES_T2VA_FASTH3_TRIM,
            VideoModelId::Fasth3V2 => m::RUNTIME_ROLES_T2VA_FASTH3_V2,
            VideoModelId::Fasth3Omni => m::RUNTIME_ROLES_REF2VA_FASTH3_OMNI,
            VideoModelId::HyperflowFlash => m::RUNTIME_ROLES_T2VA_HYPERFLOW,
            VideoModelId::HyperflowFlashRef => m::RUNTIME_ROLES_REF2VA_HYPERFLOW,
            VideoModelId::MinimaxH3Turbo => m::RUNTIME_ROLES_T2VA_TURBO_V4,
            VideoModelId::MinimaxH3TurboRef => m::RUNTIME_ROLES_REF2VA_TURBO_V4,
            _ => m::RUNTIME_ROLES_T2VA_Q4,
        }
    }

    fn minimax_row_limit(self, accelerated: bool) -> usize {
        use thinfer_models::minimax::pipeline::{BlockPath, max_packed_rows};
        max_packed_rows(match (accelerated, self.is_fasth3()) {
            (false, _) => BlockPath::Backend,
            (true, true) => BlockPath::Fasth3Accel,
            (true, false) => BlockPath::GenericAccel,
        })
    }

    fn minimax_dit_config(self) -> thinfer_models::minimax::DitConfig {
        use thinfer_models::minimax::DitConfig;
        match self {
            VideoModelId::Fasth3Trim => DitConfig::fasth3_trim(),
            VideoModelId::Fasth3V2 => DitConfig::fasth3_v2(),
            VideoModelId::Fasth3Omni => DitConfig::fasth3_omni(),
            VideoModelId::HyperflowFlash => DitConfig::hyperflow(47),
            VideoModelId::HyperflowFlashRef => DitConfig::hyperflow(49),
            _ => DitConfig::h3_33b(),
        }
    }

    fn wan_tiny_vae_role(self) -> &'static str {
        use thinfer_models::wan::manifest::role;
        match self {
            VideoModelId::AnyflowT2v14b
            | VideoModelId::Fastwan21T2v13b
            | VideoModelId::Wan21T2v13b => role::TINY_VAE_WAN21,
            _ => role::TINY_VAE,
        }
    }
}

/// A VAE choice's engine side.
pub trait VaeChoiceEngine {
    /// The MiniMax-H3 NVFP4 decoder this selects, as (manifest role, decoder
    /// layers). `None` = the H3 family's own fp16 decoder.
    fn minimax_nvfp4(self) -> Option<(&'static str, usize)>;
    /// The Wan pipeline's decoder choice.
    fn engine(self) -> thinfer_models::wan::pipeline::VaeChoice;
}

impl VaeChoiceEngine for VaeChoice {
    fn minimax_nvfp4(self) -> Option<(&'static str, usize)> {
        use thinfer_models::minimax::manifest::role;
        match self {
            VaeChoice::Nvfp4 => Some((role::VAE_DECODER_NVFP4, 36)),
            VaeChoice::Nvfp4Fast => Some((role::VAE_DECODER_NVFP4_FAST, 8)),
            VaeChoice::Full | VaeChoice::Tiny | VaeChoice::TinyFt => None,
        }
    }

    fn engine(self) -> thinfer_models::wan::pipeline::VaeChoice {
        use thinfer_models::wan::pipeline::VaeChoice as E;
        match self {
            // The NVFP4 decoders are MiniMax-H3 only and rejected for every
            // other model at request validation.
            VaeChoice::Full | VaeChoice::Nvfp4 | VaeChoice::Nvfp4Fast => E::Full,
            // Wan has no fine-tuned tiny decoder; a `tiny-ft` request on a Wan
            // model degrades to its own tiny (the ft is a Hunyuan-only option,
            // and the web only offers it for Hunyuan).
            VaeChoice::Tiny | VaeChoice::TinyFt => E::Tiny,
        }
    }
}

/// A rewrite quality's engine side: the rewriter LM it runs.
pub trait RewriteQualityEngine {
    /// The Hunyuan manifest role for this quality's rewriter GGUF.
    fn gguf_role(self) -> &'static str;
    /// The `qwen3_lm` architecture config for this quality's GGUF.
    fn lm_config(self) -> thinfer_models::qwen3_lm::Qwen3LmConfig;
}

impl RewriteQualityEngine for RewriteQuality {
    fn gguf_role(self) -> &'static str {
        use thinfer_models::hunyuan::manifest::role;
        match self {
            RewriteQuality::Fast => role::REWRITER_GGUF_4B_Q5_K_M,
            RewriteQuality::Full => role::REWRITER_GGUF_8B_Q5_K_M,
        }
    }

    fn lm_config(self) -> thinfer_models::qwen3_lm::Qwen3LmConfig {
        use thinfer_models::qwen3_lm::Qwen3LmConfig;
        match self {
            RewriteQuality::Fast => Qwen3LmConfig::qwen3_vl_4b(),
            RewriteQuality::Full => Qwen3LmConfig::qwen3_vl_8b(),
        }
    }
}

/// A sampler choice's engine side.
pub trait VideoSamplerEngine {
    /// Build the engine sampler, folding in the user step count (UniPC only; DMD
    /// bakes its own 3-step schedule and ignores `steps`).
    fn into_engine(self, steps: u32) -> thinfer_models::wan::pipeline::VideoSampler;
}

impl VideoSamplerEngine for VideoSampler {
    fn into_engine(self, steps: u32) -> thinfer_models::wan::pipeline::VideoSampler {
        use thinfer_models::wan::pipeline::VideoSampler as E;
        match self {
            VideoSampler::UniPc => E::UniPc { steps },
            VideoSampler::Dmd => E::Dmd,
        }
    }
}

/// A swap model's engine side: its swapper and files.
pub trait SwapModelEngine {
    /// The per-frame swapper network; `None` for DreamID-V.
    fn swapper(self) -> Option<thinfer_models::faceswap::SwapperKind>;
    /// The per-frame swapper's weight file; `None` for DreamID-V (its files
    /// come from [`Self::dreamidv_files`]).
    fn file(self) -> Option<thinfer_core::manifest::FileRef>;
    /// DreamID-V's whole fetch set: the DiT `.pth`, the Wan2.1 VAE and the two
    /// DWPose ONNX nets (the Wan manifest's `dreamid-v` variant).
    fn dreamidv_files() -> Vec<thinfer_core::manifest::FileRef>;
}

impl SwapModelEngine for SwapModel {
    fn swapper(self) -> Option<thinfer_models::faceswap::SwapperKind> {
        use thinfer_models::faceswap::SwapperKind;
        match self {
            SwapModel::Hyperswap1a | SwapModel::Hyperswap1b | SwapModel::Hyperswap1c => {
                Some(SwapperKind::HyperSwap)
            }
            SwapModel::AlphaFace => Some(SwapperKind::AlphaFace),
            SwapModel::DreamIdV => None,
        }
    }

    fn file(self) -> Option<thinfer_core::manifest::FileRef> {
        let (repo, path) = match self {
            SwapModel::Hyperswap1a => ("facefusion/models-3.3.0", "hyperswap_1a_256.onnx"),
            SwapModel::Hyperswap1b => ("facefusion/models-3.3.0", "hyperswap_1b_256.onnx"),
            SwapModel::Hyperswap1c => ("facefusion/models-3.3.0", "hyperswap_1c_256.onnx"),
            SwapModel::AlphaFace => ("facefusion/models-3.9.0", "alphaface_256.onnx"),
            SwapModel::DreamIdV => return None,
        };
        Some(thinfer_core::manifest::FileRef::new(repo, path))
    }

    fn dreamidv_files() -> Vec<thinfer_core::manifest::FileRef> {
        wanmf::variant("dreamid-v")
            .expect("dreamid-v missing from the Wan VARIANTS registry")
            .files()
            .map(|(_, f)| *f)
            .collect()
    }
}

/// A text id's engine side: its manifest and files.
pub trait TextModelEngine {
    fn manifest(self) -> &'static ModelManifest;
    fn required_roles(self) -> &'static [&'static str];
}

impl TextModelEngine for TextModelId {
    fn manifest(self) -> &'static ModelManifest {
        match self {
            Self::Qwen36_35bA3b => &llmmf::QWEN36_MANIFEST,
            Self::Gemma4_26bA4b => &llmmf::GEMMA4_MANIFEST,
        }
    }

    fn required_roles(self) -> &'static [&'static str] {
        llmmf::RUNTIME_ROLES
    }
}

/// An audio id's engine side: its manifest and files.
pub trait AudioModelEngine {
    fn manifest(self) -> &'static ModelManifest;
    fn required_roles(self) -> &'static [&'static str];
}

impl AudioModelEngine for AudioModelId {
    fn manifest(self) -> &'static ModelManifest {
        match self {
            Self::Qwen3Tts => &ttsmf::BASE_MANIFEST,
            Self::Qwen3TtsDesign => &ttsmf::DESIGN_MANIFEST,
            Self::MossSfx => &sfxmf::MANIFEST,
        }
    }

    fn required_roles(self) -> &'static [&'static str] {
        match self {
            Self::Qwen3Tts | Self::Qwen3TtsDesign => ttsmf::RUNTIME_ROLES,
            Self::MossSfx => sfxmf::RUNTIME_ROLES,
        }
    }
}

/// The SCRFD detector + ArcFace embedder shared by every face-swap run.
pub const SCRFD: thinfer_core::manifest::FileRef =
    thinfer_core::manifest::FileRef::new("deepghs/insightface", "buffalo_s/det_500m.onnx");
pub const ARCFACE: thinfer_core::manifest::FileRef =
    thinfer_core::manifest::FileRef::new("facefusion/models-3.0.0", "arcface_w600k_r50.onnx");
/// 2DFAN4 68-point face landmarks (character likeness).
pub const FAN68: thinfer_core::manifest::FileRef =
    thinfer_core::manifest::FileRef::new("facefusion/models-3.0.0", "2dfan4.onnx");
/// MediaPipe Face Mesh V2 (478 points: the lids' contours and the irises;
/// character likeness), Google's model as ONNX (Apache-2.0) from a third
/// party's repo: pinned to the revision checked against Google's.
pub const FACE_MESH: thinfer_core::manifest::FileRef = thinfer_core::manifest::FileRef::pinned(
    "fernandotonon/QtMeshEditor-facemesh-onnx",
    "face_landmarks.onnx",
    "32714088ed9830a98df6ee653ad406a3b83ef014",
);
/// BiSeNet face parsing (character likeness).
pub const FACE_PARSER: thinfer_core::manifest::FileRef =
    thinfer_core::manifest::FileRef::new("facefusion/models-3.0.0", "bisenet_resnet_34.onnx");
/// MICA (fine-tuned ArcFace, mapping network and FLAME): the face's 3D
/// shape from its identity (character likeness).
pub const MICA: thinfer_core::manifest::FileRef =
    thinfer_core::manifest::FileRef::new("alexnasa/pixel3dmm", "mica.tar");
/// LAM Audio2Expression (wav2vec 2.0 and the face decoder, a torch
/// checkpoint inside the tar): speech to the face's ARKit units (character
/// motion with a voice).
pub const LAM_A2E: thinfer_core::manifest::FileRef =
    thinfer_core::manifest::FileRef::new("3DAIGC/LAM_audio2exp", "LAM_audio2exp_streaming.tar");
/// The checkpoint's path inside [`LAM_A2E`].
pub const LAM_A2E_ENTRY: &str = "pretrained_models/lam_audio2exp_streaming.tar";
/// Pixel3DMM's UV network: per pixel of a face crop, the FLAME UV it shows
/// (dense correspondences refining MICA's shape; character likeness).
pub const PIXEL3DMM_UV: thinfer_core::manifest::FileRef =
    thinfer_core::manifest::FileRef::new("alexnasa/pixel3dmm", "uv.ckpt");
/// SOAP's multi-view head diffusion (UNet, VAE, CLIP image encoder): the
/// head from the sides and back, drawn from the first photo (character
/// likeness: the hair's shape, the profile).
pub const HEAD_VIEWS: [thinfer_core::manifest::FileRef; 3] = [
    thinfer_core::manifest::FileRef::new(
        "Luffuly/head-mvimage-diffuser",
        "unet/diffusion_pytorch_model.safetensors",
    ),
    thinfer_core::manifest::FileRef::new(
        "Luffuly/head-mvimage-diffuser",
        "vae/diffusion_pytorch_model.safetensors",
    ),
    thinfer_core::manifest::FileRef::new(
        "Luffuly/head-mvimage-diffuser",
        "image_encoder/model.safetensors",
    ),
];
/// SAFE-Hair (strand hair from the photo): its checkpoint (CC-BY-NC-4.0)
/// and curl bank.
pub const SAFE_HAIR: [thinfer_core::manifest::FileRef; 2] = [
    thinfer_core::manifest::FileRef::new("WANGAndyYucheng/SAFE-Hair", "safehair_hair20k.pt"),
    thinfer_core::manifest::FileRef::new("WANGAndyYucheng/SAFE-Hair", "curl_bank.npz"),
];
/// The USC-HairSalon head and root layout SAFE-Hair's template is built
/// from (HairStep's copy, pinned; the head may not be redistributed, so it
/// is fetched, never shipped): both strand models' photo refinement runs on
/// that head.
pub const HAIR_TEMPLATE: [thinfer_core::manifest::FileRef; 2] = [
    thinfer_core::manifest::FileRef::url(
        "USC-HairSalon head (HairStep)",
        "head_model.obj",
        "https://raw.githubusercontent.com/GAP-LAB-CUHK-SZ/HairStep/40ef81a213ac32879bc127c1bc1683bbcacc1b09/data/head_model.obj",
        "5984a5ebd9b42a57525e021b35a948cc15487a61c44f718bc095a2b2044e92da",
    ),
    thinfer_core::manifest::FileRef::url(
        "USC-HairSalon roots (HairStep)",
        "roots10k.obj",
        "https://raw.githubusercontent.com/GAP-LAB-CUHK-SZ/HairStep/40ef81a213ac32879bc127c1bc1683bbcacc1b09/data/roots10k.obj",
        "f48f79ac1b5dde865a772c34e40e7df01b9aca9eee210e37ac75ccfa1d91b500",
    ),
];
/// DiffLocks (strand hair from the photo): its diffusion model's EMA
/// weights (safetensors) and strand codec, which the user supplies (the
/// authors' download is behind their non-commercial license); DINOv2-L with
/// registers (Meta's, pinned); its scalp and SMPL-X body (the authors'
/// repository, pinned).
pub const DIFFLOCKS: [thinfer_core::manifest::FileRef; 5] = [
    thinfer_core::manifest::FileRef::user("difflocks-diffusion"),
    thinfer_core::manifest::FileRef::user("difflocks-strand-codec"),
    thinfer_core::manifest::FileRef::url(
        "DINOv2 ViT-L/14 with registers",
        "dinov2_vitl14_reg4_pretrain.pth",
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
        "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51",
    ),
    thinfer_core::manifest::FileRef::url(
        "DiffLocks scalp",
        "scalp.ply",
        "https://raw.githubusercontent.com/summ2020/difflocks/fcc73747dc60320c30228b6711000a53fc0c9d84/data_loader/difflocks_bodydata/scalp.ply",
        "5f111210f98d5785ee7458cd87314987ec8f9416c4bfc7944fe114c1fa76883c",
    ),
    thinfer_core::manifest::FileRef::url(
        "DiffLocks body",
        "smplx_base.ply",
        "https://raw.githubusercontent.com/summ2020/difflocks/fcc73747dc60320c30228b6711000a53fc0c9d84/data_loader/difflocks_bodydata/smplx_base.ply",
        "09d708271ecb602e24dc4817bcbea7d8f0d3be6a4dd9af79f5d94583cef33525",
    ),
];
/// XSeg occlusion mask, pulled in only when `--occlusion-mask` is set.
pub const XSEG: thinfer_core::manifest::FileRef =
    thinfer_core::manifest::FileRef::new("facefusion/models-3.1.0", "xseg_1.onnx");
/// GFPGAN 1.4 face enhancer, pulled in only when `--enhance` is set.
pub const GFPGAN: thinfer_core::manifest::FileRef =
    thinfer_core::manifest::FileRef::new("facefusion/models-3.0.0", "gfpgan_1.4.onnx");

#[cfg(test)]
mod tests {
    #[test]
    fn hyperflow_steps_match_the_engine() {
        assert_eq!(
            super::HYPERFLOW_DEFAULT_STEPS as usize,
            thinfer_models::minimax::hyperflow::DEFAULT_STEPS
        );
    }
}
