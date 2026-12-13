//! Anny ships its model data (MakeHuman/MPFB2 CC0 assets, the SOMA rig and
//! orientation caches) inside its Python wheel and has no HF repo, so the
//! wheel itself is the pinned source: one file, sha256-checked.

use thinfer_core::manifest::{FileRef, ModelManifest};

pub mod role {
    pub const WHEEL: &str = "anny/wheel";
}

pub const WHEEL: FileRef = FileRef::url(
    "pypi.org/anny 0.6.2",
    "anny-0.6.2-py3-none-any.whl",
    "https://files.pythonhosted.org/packages/5d/da/f0c21b55e0880e19dc109fc7f414447e2e78101068ebf6368ede77b1c958/anny-0.6.2-py3-none-any.whl",
    "bad70bdc2be0dfa9880d60129c3a1339678f08f493184f637dc2825c3e27b8d2",
);

pub const MANIFEST: ModelManifest = ModelManifest {
    id: "anny",
    files: &[(role::WHEEL, WHEEL)],
};

/// SOMA-X pose correctives (NVIDIA, Apache-2.0): the net and the two meshes
/// that map it onto Anny. Only characters with motion clips need them.
pub mod correctives {
    use thinfer_core::manifest::{FileRef, ModelManifest};

    const REPO: &str = "nvidia/SOMA-X";
    const REV: &str = "75acbe89a5082d2d36f1150bde8fb7d7b8d77f42";

    pub mod role {
        pub const NET: &str = "soma/correctives";
        pub const WRAP: &str = "soma/anny-wrap";
        pub const BASE: &str = "soma/anny-base";
    }

    pub const NET: FileRef = FileRef::pinned(REPO, "correctives_model.pt", REV);
    pub const WRAP: FileRef = FileRef::pinned(REPO, "Anny/SOMA_wrap.obj", REV);
    pub const BASE: FileRef = FileRef::pinned(REPO, "Anny/base_body.obj", REV);

    pub const MANIFEST: ModelManifest = ModelManifest {
        id: "soma-correctives",
        files: &[(role::NET, NET), (role::WRAP, WRAP), (role::BASE, BASE)],
    };
}
