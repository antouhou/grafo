use thiserror::Error;

/// Maximum multisampling level requested for a scene.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Msaa {
    /// Use one sample per pixel. Path coverage antialiasing remains active.
    #[default]
    Disabled = 1,
    X2 = 2,
    X4 = 4,
    X8 = 8,
    X16 = 16,
}

impl Msaa {
    /// Number of samples per pixel, including one when MSAA is disabled.
    pub const fn sample_count(self) -> u32 {
        self as u32
    }
}

/// No render format on this context can use the requested mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("Unsupported MSAA mode: {0:?}")]
pub struct UnsupportedMsaa(pub Msaa);
