//! # Grafo
//!
//! [![Grafo crate](https://img.shields.io/crates/v/grafo.svg)](https://crates.io/crates/grafo)
//! [![Grafo documentation](https://docs.rs/grafo/badge.svg)](https://docs.rs/grafo)
//! [![Build and test](https://github.com/antouhou/grafo/actions/workflows/rust.yml/badge.svg?branch=main)](https://github.com/antouhou/grafo/actions)
//!
//! Grafo is a GPU-accelerated vector graphics library for Rust.
//!
//! ## Features
//!
//! * Path rendering with cached tessellation
//! * Hierarchical path clipping
//! * Per-instance 3D and perspective transforms
//! * Solid fills and linear, radial, and conic gradients
//! * Custom WGSL shader effects on shape masks, rendered content, and backdrops
//! * Pixel-area antialiasing for paths, with optional MSAA
//!
//! [Install Grafo from crates.io](https://crates.io/crates/grafo) or read the
//! [API documentation](https://docs.rs/grafo/).
//!
//! ## Getting started
//!
//! Add the following to your `Cargo.toml`:
//!
//! ```toml
//! [dependencies]
//! grafo = "0.20"
//! winit = "0.30"
//! futures = "0.3"
//! env_logger = "0.11"
//! ```
//!
//! ### Basic usage
//!
//! This is `examples/basic.rs`. It queues two rectangles once and renders them on each
//! redraw. Run it with `cargo run --example basic`.
//!
#![doc = concat!("```rust,no_run\n", include_str!("../examples/basic.rs"), "\n```\n")]
//!
//! ## Examples
//!
//! The [examples](https://github.com/antouhou/grafo/tree/main/examples) directory includes
//! hierarchical clipping, texture layers, transforms, and shader effects.

pub use crate::core::{
    color, colr, gradient, BackdropCaptureArea, BackdropEffectConfig, BlendMode, BorderRadii,
    Bundle, BundleDrawOptions, BundleError, BundleKey, BundleNodeId, ClipRectOptions, Color,
    ColorInterpolation, CompositingOptions, ConicGradientDesc, CubicResampler, DrawMode,
    EffectArguments, EffectId, EffectInput, EffectInputSource, EffectPass, Fill, FillRule,
    GeometryId, GeometryKey, GlyphBitmap, GlyphBitmapFormat, GlyphContent, Gradient,
    GradientCommonDesc, GradientDesc, GradientError, GradientStop, GradientStopOffset,
    GradientStopPositions, GradientStops, GradientUnits, HueInterpolationMethod, LineCap, LineJoin,
    LinearGradientDesc, LinearGradientLine, MathRect, NodeId, PaintOptions, PathShape,
    PhysicalRect, PositionedGlyph, RadialGradientDesc, RadialGradientSize, Shape, ShapeBuilder,
    ShapeDrawOptions, ShapeMaskEffectConfig, ShapeTextureFitMode, ShapeTextureOptions, Size,
    SpreadMode, StrokeGeometryError, StrokeGeometryOptions, SubtreeEffectConfig, TextSource,
    TextureId, TextureMipmapMode, TextureSampling, TextureSamplingError, TextureUvTransform,
    TransformInstance, UnsignedPhysicalPoint, UnsignedPhysicalRect, Vertex, Viewport,
};
#[cfg(feature = "cosmic-text")]
pub use cosmic_text;
pub use lyon;
pub use render_backend::render_target::{
    CompressionCurve, HdrHeadroomConfig, Pixmap, PixmapFormat, PixmapLayout, PixmapMut,
    ReferenceWhiteConfig, RenderTarget, RenderTargetError, SurfaceColorSpace,
    SurfaceColorSpaceConfig, SurfaceFormat, SurfaceFormatConfig, SurfaceOptions,
    SurfaceTextureFormat,
};
pub use render_backend::texture_manager::{
    AlphaMode, RgbEncoding, TextureManager, TextureMipmaps, TexturePixels, TextureStorageFormat,
    TextureStreamError, TextureUploadFormat, TextureUploadLayout,
};
pub use render_backend::{Msaa, PixelBufferError, RenderBackend, RenderContext, UnsupportedMsaa};
pub use scene_state::SceneError;
use std::sync::Arc;
#[cfg(feature = "cosmic-text")]
pub use text::{CosmicGlyphExtractor, CosmicText};
pub use wgpu;
#[cfg(feature = "render_metrics")]
#[doc(hidden)]
pub use wgpu_backend::metrics::{PhaseTimings, PipelineSwitchCounts, ShapeMaskEffectCacheMetrics};
pub use wgpu_backend::texture_manager::{TextureResourceCounts, WgpuTextureManager};
pub use wgpu_backend::{
    BackendCreationError as SceneCreationError, EffectResourceError, EffectShaderError,
    GeometryBufferError, ReadbackError, SurfaceError, WgpuBackend, WgpuBackendError,
    WgpuRenderTarget,
};
use wgpu_backend::{WgpuContext, WgpuSurfaceState};

pub mod commands;
pub mod core;
pub(crate) mod planner;
pub mod render_backend;
pub mod scene;
mod scene_state;
#[cfg(feature = "cosmic-text")]
mod text;
// Browser GPU handles stay local while retaining shared Arc ownership.
#[cfg_attr(
    all(target_family = "wasm", target_os = "unknown"),
    allow(clippy::arc_with_non_send_sync)
)]
pub mod wgpu_backend;
#[cfg_attr(
    all(target_family = "wasm", target_os = "unknown"),
    allow(clippy::arc_with_non_send_sync)
)]
mod wgpu_scene;

/// A retained scene of shapes, clipping rectangles, and effects, using WGPU by default.
pub type Scene<B = WgpuBackend> = scene::Scene<B>;
/// An exclusive scene borrow for one node, using WGPU by default.
pub type NodeHandle<'a, B = WgpuBackend> = scene::NodeHandle<'a, B>;
/// An exclusive scene borrow for one shape draw, using WGPU by default.
pub type ShapeHandle<'a, B = WgpuBackend> = scene::ShapeHandle<'a, B>;
/// Edits to a placed bundle, using WGPU by default.
pub type BundleHandle<'a, B = WgpuBackend> = scene::BundleHandle<'a, B>;
/// Edits to a text run, using WGPU by default.
pub type TextHandle<'a, B = WgpuBackend> = scene::TextHandle<'a, B>;
/// Edits to a clipping rectangle, using WGPU by default.
pub type ClipRectHandle<'a, B = WgpuBackend> = scene::ClipRectHandle<'a, B>;
/// A platform surface with size and vsync settings, using WGPU by default.
pub type Surface<Resource = WgpuSurfaceState> = render_backend::render_target::Surface<Resource>;
/// Shared CPU shape storage and backend context, using WGPU by default.
pub type SceneContext<C = Arc<WgpuContext>> = scene::SceneContext<C>;
/// Scene mutation or backend resource preparation failed.
pub type DrawCommandError<E = WgpuBackendError> = scene::DrawCommandError<E>;
/// Scene attachment or backend effect validation failed.
pub type EffectError<E = WgpuBackendError> = scene::EffectError<E>;
