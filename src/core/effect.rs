//! Custom shader effects on shape masks, rendered content, and backdrops.
//!
//! Each attachment supplies different input pixels:
//!
//! - Shape mask effects process one shape's padded white geometric coverage mask,
//!   without its fill, textures, or children. The result is drawn behind the shape.
//! - Subtree effects can process both the rendered content and the scene behind it. Content
//!   includes the shape, its mask effect and descendants within the capture bounds. Outsets
//!   extend both inputs with transparent content and the surrounding backdrop pixels.
//!   The result replaces the captured content.
//! - Backdrop effects process previously rendered scene pixels behind the node.
//!   The result is drawn through the shape beneath its fill.
//!
//! `Scene::load_effect()` loads an effect definition.
//! `set_subtree_effect()`, `set_backdrop_effect()`, and `set_shape_mask_effect()`
//! attach a loaded effect to a draw tree node. Each attachment supplies its own
//! [`EffectArguments`].

use crate::core::geometry;
use crate::core::vertex::InstanceTransform;
use crate::core::{EffectId, MathRect, Size, TextureId};
pub(crate) use content::content_capture_output_bounds;
pub use content::SubtreeEffectConfig;
use thiserror::Error;

pub(crate) mod backdrops;
mod content;

/// Pixels supplied to a named shader input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectInputSource {
    /// The shape's original white geometric coverage mask. Can be used only in mask effects.
    Mask,
    /// Previously rendered scene pixels behind the node. Can be used in backdrop and subtree effects.
    Backdrop,
    /// The node and its descendants rendered into the original content capture. Can be used only in subtree effects.
    Content,
    /// The output of an earlier pass, indexed from zero.
    PassOutput(usize),
    /// A managed texture, indexed from zero in [`EffectArguments::textures()`].
    /// An unloaded ID samples a transparent 1x1 texture.
    Texture(usize),
}

/// A texture input exposed to the shader under its WGSL name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EffectInput<'a> {
    /// A WGSL identifier, unique within this pass.
    /// `s_input`, `vs_triangle`, `TriangleOutput`, and `effect_main` are reserved.
    pub name: &'a str,
    pub source: EffectInputSource,
}

/// A WGSL fragment shader and its named texture inputs.
///
/// Passes execute in order, and the last pass produces the effect's result.
/// Each input is available in WGSL as a `texture_2d<f32>` under its declared name.
/// Use the shared `s_input` sampler to sample inputs.
/// Empty input lists are allowed. `PassOutput` may reference only earlier passes.
/// `Mask`, `Backdrop`, and `Content` always read their original captures, including in later passes.
/// Across all passes, `Texture` indices must start at zero and leave no gaps.
/// An attachment is rejected unless it supplies exactly one ID per distinct index.
/// Repeating a source under distinct names is allowed.
///
/// All passes share [`EffectArguments::params()`]. Its length must equal the size of the largest
/// uniform declared at `@group(1) @binding(0)`, including WGSL padding.
///
/// # Example
///
/// Two existing sibling nodes, `left` and `right`, share one effect. The first
/// pass produces a grayscale image. The second blends it with the original using
/// a black-to-white mask. Reversing the mask reverses the fade.
///
/// `Texture(0)` selects the first ID in each attachment's `textures` slice,
/// so the same shader reads texture 42 on the left node and 43 on the right.
///
/// ```
/// use grafo::{
///     AlphaMode, EffectArguments, EffectError, EffectId, EffectInput, EffectInputSource,
///     EffectPass, NodeId, Scene, SubtreeEffectConfig, TextureId, TextureManager, TextureMipmaps,
///     TexturePixels, TextureStorageFormat,
/// };
/// # fn example(scene: &mut Scene, left: NodeId, right: NodeId) -> Result<(), EffectError> {
///
/// let passes = [
///     EffectPass {
///         source: r#"
///             @fragment
///             fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
///                 let color = textureSample(image, s_input, uv);
///                 let gray = dot(color.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
///                 return vec4<f32>(vec3<f32>(gray), color.a);
///             }
///         "#,
///         inputs: &[EffectInput { name: "image", source: EffectInputSource::Content }],
///     },
///     EffectPass {
///         source: r#"
///             @fragment
///             fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
///                 let color = textureSample(original, s_input, uv);
///                 let gray = textureSample(grayscale, s_input, uv);
///                 let amount = textureSample(mask, s_input, uv).r;
///                 return mix(color, gray, amount);
///             }
///         "#,
///         inputs: &[
///             EffectInput { name: "original", source: EffectInputSource::Content },
///             EffectInput { name: "grayscale", source: EffectInputSource::PassOutput(0) },
///             EffectInput { name: "mask", source: EffectInputSource::Texture(0) },
///         ],
///     },
/// ];
/// let effect_id = EffectId(7);
/// scene.load_effect(effect_id, &passes)?;
///
/// let texture_manager = scene.texture_manager();
/// let left_mask = TextureId(42);
/// let right_mask = TextureId(43);
/// let black_to_white = [0, 0, 0, 255, 255, 255, 255, 255];
/// let white_to_black = [255, 255, 255, 255, 0, 0, 0, 255];
/// texture_manager
///     .allocate_texture_with_pixels(
///         left_mask,
///         TextureStorageFormat::Rgba8Srgb,
///         TextureMipmaps::None,
///         TexturePixels::rgba8_srgb(&black_to_white, (2, 1), AlphaMode::Opaque),
///     )
///     .map_err(EffectError::Backend)?;
/// texture_manager
///     .allocate_texture_with_pixels(
///         right_mask,
///         TextureStorageFormat::Rgba8Srgb,
///         TextureMipmaps::None,
///         TexturePixels::rgba8_srgb(&white_to_black, (2, 1), AlphaMode::Opaque),
///     )
///     .map_err(EffectError::Backend)?;
///
/// let effect = EffectArguments::new(effect_id);
/// scene.set_subtree_effect(left, effect.textures(&[left_mask]), SubtreeEffectConfig::new())?;
/// scene.set_subtree_effect(right, effect.textures(&[right_mask]), SubtreeEffectConfig::new())?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EffectPass<'a> {
    /// WGSL fragment shader with an `effect_main` entry point.
    pub source: &'a str,
    pub inputs: &'a [EffectInput<'a>],
}

/// An effect id and its inputs for one attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EffectArguments<'a> {
    pub effect_id: EffectId,
    /// Uniform bytes shared by all passes, including WGSL padding.
    pub params: &'a [u8],
    /// Texture IDs in [`EffectInputSource::Texture`] index order.
    pub textures: &'a [TextureId],
}

impl<'a> EffectArguments<'a> {
    /// Starts with no uniform bytes or texture IDs.
    pub fn new(effect_id: EffectId) -> Self {
        Self {
            effect_id,
            params: &[],
            textures: &[],
        }
    }

    pub fn params(mut self, params: &'a [u8]) -> Self {
        self.params = params;
        self
    }

    pub fn textures(mut self, textures: &'a [TextureId]) -> Self {
        self.textures = textures;
        self
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub(crate) enum TextureSizeError {
    #[error("Texture dimensions exceed the supported maximum")]
    DimensionExceeded,
    #[error("Texture requires {requested} texels, exceeding the budget of {maximum}")]
    TexelBudgetExceeded { requested: u64, maximum: u64 },
}

pub(crate) fn validate_texture_size(
    texture_size: Size,
    viewport_size: Size,
    maximum_texture_dimension: u32,
) -> Result<(), TextureSizeError> {
    if texture_size.width > maximum_texture_dimension
        || texture_size.height > maximum_texture_dimension
    {
        return Err(TextureSizeError::DimensionExceeded);
    }
    let viewport_texels = u64::from(viewport_size.width) * u64::from(viewport_size.height);
    let maximum_texels = viewport_texels.saturating_mul(4);
    let texture_texels = u64::from(texture_size.width) * u64::from(texture_size.height);
    if texture_texels > maximum_texels {
        return Err(TextureSizeError::TexelBudgetExceeded {
            requested: texture_texels,
            maximum: maximum_texels,
        });
    }
    Ok(())
}

/// The rendered region to capture as input to a backdrop effect.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum BackdropCaptureArea {
    /// Capture the node's transformed local bounds.
    #[default]
    NodeBounds,
    /// Capture the entire viewport.
    FullScene,
    /// Capture an explicit logical screen-space rectangle.
    ScreenRect([(f32, f32); 2]),
}

/// Per-node configuration for backdrop capture before the effect shader runs.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BackdropEffectConfig {
    /// The rendered region to capture, in logical screen coordinates.
    pub capture_area: BackdropCaptureArea,
    /// Additional logical screen-space padding applied around the requested capture area.
    ///
    /// Blur effects need pixels outside the node bounds to avoid clipped edges.
    pub padding: f32,
    /// Scale factor applied to the captured region before running the effect.
    /// `1.0` keeps full resolution, `0.5` halves each axis, and so on.
    pub downsample: f32,
}

impl Default for BackdropEffectConfig {
    fn default() -> Self {
        Self {
            capture_area: BackdropCaptureArea::NodeBounds,
            padding: 0.0,
            downsample: 1.0,
        }
    }
}

impl BackdropEffectConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn capture_area(mut self, capture_area: BackdropCaptureArea) -> Self {
        self.capture_area = capture_area;
        self
    }

    pub fn padding(mut self, padding: f32) -> Self {
        self.padding = padding;
        self
    }

    pub fn downsample(mut self, downsample: f32) -> Self {
        self.downsample = downsample;
        self
    }
}

/// Padding around a shape's local bounds and a scale for a mask effect.
/// Outsets are measured in logical pixels.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeMaskEffectConfig {
    pub left_outset: f32,
    pub top_outset: f32,
    pub right_outset: f32,
    pub bottom_outset: f32,
    /// Scale factor applied to the mask and effect textures before running the
    /// effect. `1.0` keeps full resolution, `0.5` halves each axis, and so on.
    /// The smaller result texture is bilinearly upscaled to the shape's full
    /// bounds when drawn. Effect shaders operate in texels of the downsampled
    /// texture, so texel-based radii and offsets scale up visually.
    pub downsample: f32,
}

impl Default for ShapeMaskEffectConfig {
    fn default() -> Self {
        Self {
            left_outset: 0.0,
            top_outset: 0.0,
            right_outset: 0.0,
            bottom_outset: 0.0,
            downsample: 1.0,
        }
    }
}

impl ShapeMaskEffectConfig {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets all four outsets to the same logical-space distance.
    pub fn outset(mut self, outset: f32) -> Self {
        self.left_outset = outset;
        self.top_outset = outset;
        self.right_outset = outset;
        self.bottom_outset = outset;
        self
    }

    /// Sets the left, top, right, and bottom logical-space outsets.
    pub fn outsets(mut self, left: f32, top: f32, right: f32, bottom: f32) -> Self {
        self.left_outset = left;
        self.top_outset = top;
        self.right_outset = right;
        self.bottom_outset = bottom;
        self
    }

    /// Sets the rasterization scale for the mask and effect textures.
    /// Must be in the range `(0.0, 1.0]`; values below `1.0` render the effect
    /// at reduced resolution and bilinearly upscale it when drawing.
    pub fn downsample(mut self, downsample: f32) -> Self {
        self.downsample = downsample;
        self
    }
}

/// Local raster bounds, texture dimensions, and the unclipped screen footprint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ShapeMaskEffectBounds {
    pub local_physical_origin: [i32; 2],
    pub texture_size: [u32; 2],
    pub local_bounds: [(f32, f32); 2],
    pub logical_screen_bounds: MathRect,
}

impl ShapeMaskEffectBounds {
    pub(crate) fn new(
        local_bounds: [(f32, f32); 2],
        config: ShapeMaskEffectConfig,
        transform: Option<InstanceTransform>,
        scale_factor: f64,
    ) -> Option<Self> {
        let bounds_and_outsets = [
            local_bounds[0].0,
            local_bounds[0].1,
            local_bounds[1].0,
            local_bounds[1].1,
            config.left_outset,
            config.top_outset,
            config.right_outset,
            config.bottom_outset,
        ];
        if !config.downsample.is_finite()
            || config.downsample <= 0.0
            || config.downsample > 1.0
            || !bounds_and_outsets.iter().all(|value| value.is_finite())
        {
            return None;
        }

        let minimum_x = local_bounds[0].0.min(local_bounds[1].0) - config.left_outset;
        let minimum_y = local_bounds[0].1.min(local_bounds[1].1) - config.top_outset;
        let maximum_x = local_bounds[0].0.max(local_bounds[1].0) + config.right_outset;
        let maximum_y = local_bounds[0].1.max(local_bounds[1].1) + config.bottom_outset;
        if ![minimum_x, minimum_y, maximum_x, maximum_y]
            .iter()
            .all(|value| value.is_finite())
        {
            return None;
        }

        // Keep a transparent border for filtering the mask texture.
        let guard = 1.0;
        let physical_minimum_x = (f64::from(minimum_x) * scale_factor).floor() - guard;
        let physical_minimum_y = (f64::from(minimum_y) * scale_factor).floor() - guard;
        let physical_maximum_x = (f64::from(maximum_x) * scale_factor).ceil() + guard;
        let physical_maximum_y = (f64::from(maximum_y) * scale_factor).ceil() + guard;

        let coordinates = [
            physical_minimum_x,
            physical_minimum_y,
            physical_maximum_x,
            physical_maximum_y,
        ];
        if !coordinates.iter().all(|value| {
            value.is_finite() && *value >= f64::from(i32::MIN) && *value <= f64::from(i32::MAX)
        }) {
            return None;
        }

        let local_physical_origin = [physical_minimum_x as i32, physical_minimum_y as i32];
        let physical_width = physical_maximum_x - physical_minimum_x;
        let physical_height = physical_maximum_y - physical_minimum_y;
        if physical_width <= 0.0
            || physical_height <= 0.0
            || physical_width > f64::from(u32::MAX)
            || physical_height > f64::from(u32::MAX)
        {
            return None;
        }

        let full_resolution_size = Size::new(physical_width as u32, physical_height as u32);
        let texture_size =
            geometry::compute_downsampled_dimensions(full_resolution_size, config.downsample);
        let local_bounds = [
            (
                physical_minimum_x as f32 / scale_factor as f32,
                physical_minimum_y as f32 / scale_factor as f32,
            ),
            (
                physical_maximum_x as f32 / scale_factor as f32,
                physical_maximum_y as f32 / scale_factor as f32,
            ),
        ];
        let logical_screen_bounds = geometry::transformed_bounds_to_logical_screen_rect(
            MathRect::new(local_bounds[0].into(), local_bounds[1].into()),
            transform,
        );
        Some(Self {
            local_physical_origin,
            texture_size: texture_size.to_array(),
            local_bounds,
            logical_screen_bounds,
        })
    }
}

#[cfg(test)]
mod tests;
