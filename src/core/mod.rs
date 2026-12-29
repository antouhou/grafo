//! CPU geometry, colors, fills, effects, and transforms.

pub use blend::BlendMode;
pub use bundle::{Bundle, BundleDrawOptions, BundleError, BundleNodeId};
pub use cache::{CachedTessellationData, Tessellation};
pub use clip_rect::ClipRectOptions;
pub use color::Color;
pub use effect::{
    BackdropCaptureArea, BackdropEffectConfig, EffectArguments, EffectInput, EffectInputSource,
    EffectPass, ShapeMaskEffectConfig, SubtreeEffectConfig,
};
pub use geometry::{
    MathRect, PhysicalRect, Size, UnsignedPhysicalPoint, UnsignedPhysicalRect, Viewport,
};
pub use gradient::errors::GradientError;
pub use gradient::types::{
    ColorInterpolation, ConicGradientDesc, Fill, Gradient, GradientCommonDesc, GradientDesc,
    GradientStop, GradientStopOffset, GradientStopPositions, GradientStops, GradientUnits,
    HueInterpolationMethod, LinearGradientDesc, LinearGradientLine, RadialGradientDesc,
    RadialGradientSize, SpreadMode,
};
pub use resource_ids::{BundleKey, EffectId, GeometryId, GeometryKey, NodeId, TextureId};
pub use shape::*;
pub use text::*;
pub use texture_sampling::{
    CubicResampler, TextureMipmapMode, TextureSampling, TextureSamplingError,
};
pub use vertex::InstanceTransform as TransformInstance;
pub use vertex::{TextureUvTransform, Vertex};

mod blend;
pub(crate) mod bundle;
pub(crate) mod cache;
mod clip_rect;
pub mod color;
pub mod colr;
pub(crate) mod effect;
pub(crate) mod geometry;
pub mod gradient;
pub(crate) mod math;
pub(crate) mod packed_slice_storage;
mod resource_ids;
pub(crate) mod shape;
pub(crate) mod slot_pool;
mod text;
mod texture_sampling;
pub(crate) mod util;
pub(crate) mod vertex;
