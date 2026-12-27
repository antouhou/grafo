use super::errors::GradientError;
use super::normalize::NormalizedGradient;
use super::sampling;
use crate::core::Color;
use ahash::RandomState;
use smallvec::SmallVec;
use std::hash::{Hash, Hasher};
use std::ops::{Deref, DerefMut};
use std::slice::{Iter, IterMut};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GradientKind {
    Linear,
    Radial,
    Conic,
}

#[derive(Debug, Clone)]
pub enum GradientDesc {
    Linear(LinearGradientDesc),
    Radial(RadialGradientDesc),
    Conic(ConicGradientDesc),
}

#[derive(Debug, Clone)]
pub struct GradientCommonDesc {
    pub units: GradientUnits,
    pub spread: SpreadMode,
    /// Interpolation space and hue path shared by every segment in this gradient.
    pub interpolation: ColorInterpolation,
    pub stops: GradientStops,
}

impl GradientCommonDesc {
    pub fn new(stops: impl Into<GradientStops>) -> Self {
        Self {
            units: GradientUnits::Local,
            spread: SpreadMode::Pad,
            interpolation: ColorInterpolation::Srgb,
            stops: stops.into(),
        }
    }

    pub fn with_units(mut self, units: GradientUnits) -> Self {
        self.units = units;
        self
    }

    pub fn with_spread(mut self, spread: SpreadMode) -> Self {
        self.spread = spread;
        self
    }

    pub fn with_interpolation(mut self, interpolation: ColorInterpolation) -> Self {
        self.interpolation = interpolation;
        self
    }
}

#[derive(Debug, Clone, Default)]
pub struct GradientStops {
    stops: SmallVec<[GradientStop; 8]>,
}

impl GradientStops {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn as_slice(&self) -> &[GradientStop] {
        self.stops.as_slice()
    }
}

impl Deref for GradientStops {
    type Target = [GradientStop];

    fn deref(&self) -> &Self::Target {
        self.stops.as_slice()
    }
}

impl DerefMut for GradientStops {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.stops.as_mut_slice()
    }
}

impl AsRef<[GradientStop]> for GradientStops {
    fn as_ref(&self) -> &[GradientStop] {
        self.as_slice()
    }
}

impl<const N: usize> From<[GradientStop; N]> for GradientStops {
    fn from(stops: [GradientStop; N]) -> Self {
        Self {
            stops: stops.into_iter().collect(),
        }
    }
}

impl From<Vec<GradientStop>> for GradientStops {
    fn from(stops: Vec<GradientStop>) -> Self {
        Self {
            stops: SmallVec::from_vec(stops),
        }
    }
}

impl FromIterator<GradientStop> for GradientStops {
    fn from_iter<T: IntoIterator<Item = GradientStop>>(iter: T) -> Self {
        Self {
            stops: iter.into_iter().collect(),
        }
    }
}

impl IntoIterator for GradientStops {
    type Item = GradientStop;
    type IntoIter = <SmallVec<[GradientStop; 8]> as IntoIterator>::IntoIter;

    fn into_iter(self) -> Self::IntoIter {
        self.stops.into_iter()
    }
}

impl<'a> IntoIterator for &'a GradientStops {
    type Item = &'a GradientStop;
    type IntoIter = Iter<'a, GradientStop>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &'a mut GradientStops {
    type Item = &'a mut GradientStop;
    type IntoIter = IterMut<'a, GradientStop>;

    fn into_iter(self) -> Self::IntoIter {
        self.stops.iter_mut()
    }
}

#[derive(Debug, Clone)]
pub struct LinearGradientDesc {
    pub common: GradientCommonDesc,
    pub line: LinearGradientLine,
}

impl LinearGradientDesc {
    pub fn new(line: LinearGradientLine, stops: impl Into<GradientStops>) -> Self {
        Self {
            common: GradientCommonDesc::new(stops),
            line,
        }
    }

    pub fn with_units(mut self, units: GradientUnits) -> Self {
        self.common = self.common.with_units(units);
        self
    }

    pub fn with_spread(mut self, spread: SpreadMode) -> Self {
        self.common = self.common.with_spread(spread);
        self
    }

    pub fn with_interpolation(mut self, interpolation: ColorInterpolation) -> Self {
        self.common = self.common.with_interpolation(interpolation);
        self
    }
}

#[derive(Debug, Clone)]
pub struct RadialGradientDesc {
    pub common: GradientCommonDesc,
    pub center: [f32; 2],
    pub size: RadialGradientSize,
}

impl RadialGradientDesc {
    pub fn new(
        center: [f32; 2],
        size: RadialGradientSize,
        stops: impl Into<GradientStops>,
    ) -> Self {
        Self {
            common: GradientCommonDesc::new(stops),
            center,
            size,
        }
    }

    pub fn with_units(mut self, units: GradientUnits) -> Self {
        self.common = self.common.with_units(units);
        self
    }

    pub fn with_spread(mut self, spread: SpreadMode) -> Self {
        self.common = self.common.with_spread(spread);
        self
    }

    pub fn with_interpolation(mut self, interpolation: ColorInterpolation) -> Self {
        self.common = self.common.with_interpolation(interpolation);
        self
    }
}

#[derive(Debug, Clone)]
pub struct ConicGradientDesc {
    pub common: GradientCommonDesc,
    pub center: [f32; 2],
    pub start_angle_radians: f32,
}

impl ConicGradientDesc {
    pub fn new(
        center: [f32; 2],
        start_angle_radians: f32,
        stops: impl Into<GradientStops>,
    ) -> Self {
        Self {
            common: GradientCommonDesc::new(stops),
            center,
            start_angle_radians,
        }
    }

    pub fn with_units(mut self, units: GradientUnits) -> Self {
        self.common = self.common.with_units(units);
        self
    }

    pub fn with_spread(mut self, spread: SpreadMode) -> Self {
        self.common = self.common.with_spread(spread);
        self
    }

    pub fn with_interpolation(mut self, interpolation: ColorInterpolation) -> Self {
        self.common = self.common.with_interpolation(interpolation);
        self
    }
}

#[derive(Debug, Clone)]
pub struct GradientStop {
    pub positions: GradientStopPositions,
    /// Encoded extended sRGB color, converted to the gradient's interpolation space when sampled.
    pub color: Color,
    pub hint_to_next_segment: Option<GradientStopOffset>,
}

impl GradientStop {
    /// Converts the input to a color with an automatically assigned position.
    pub fn auto(color: impl Into<Color>) -> Self {
        Self {
            positions: GradientStopPositions::Auto,
            color: color.into(),
            hint_to_next_segment: None,
        }
    }

    /// Converts the input to a color at the specified position.
    pub fn at_position(position: GradientStopOffset, color: impl Into<Color>) -> Self {
        Self {
            positions: GradientStopPositions::Single(position),
            color: color.into(),
            hint_to_next_segment: None,
        }
    }

    /// Converts the input to a color shared by both positions.
    pub fn between_positions(
        start_position: GradientStopOffset,
        end_position: GradientStopOffset,
        color: impl Into<Color>,
    ) -> Self {
        Self {
            positions: GradientStopPositions::Double(start_position, end_position),
            color: color.into(),
            hint_to_next_segment: None,
        }
    }

    pub fn with_hint_to_next_segment(mut self, hint_to_next_segment: GradientStopOffset) -> Self {
        self.hint_to_next_segment = Some(hint_to_next_segment);
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GradientUnits {
    /// Coordinates of the shape, text, or bundle that owns this fill.
    /// Inherited fills keep the owning bundle's coordinates.
    Local,
    /// Logical scene coordinates, independent of shape and bundle paint transforms.
    Canvas,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RadialGradientSize {
    ExplicitCircleRadius(f32),
    ExplicitEllipseRadii { radius_x: f32, radius_y: f32 },
}

/// Space used to interpolate all stop colors after converting them from encoded sRGB.
/// In polar spaces, powerless hues borrow the other endpoint's hue for each segment.
/// Like the CSS reference conversions, finite precision can lose small RGB components at extreme magnitudes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorInterpolation {
    Oklab,
    Srgb,
    SrgbLinear,
    /// Uses the [CSS Color 4 HSL conversion](https://www.w3.org/TR/2026/CRD-css-color-4-20261112/#rgb-to-hsl).
    /// Colors near lightness zero or one, or with nearly zero saturation, lose chroma.
    /// This can change intermediate extended RGB colors. Padded gradients retain authored endpoint colors in their padding.
    /// Sampled ramps approximate interior stops, including lossy conversions, at finite resolution.
    Hsl {
        hue: HueInterpolationMethod,
    },
    /// Near-neutral colors discard chroma and borrow hue according to CSS Color 4.
    Hwb {
        hue: HueInterpolationMethod,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HueInterpolationMethod {
    Shorter,
    Longer,
    Increasing,
    Decreasing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpreadMode {
    Pad,
    Repeat,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GradientStopPositions {
    Auto,
    Single(GradientStopOffset),
    Double(GradientStopOffset, GradientStopOffset),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GradientStopOffset {
    /// A unitless fraction of the gradient line or radius.
    ///
    /// For linear gradients, `0.0` is the start and `1.0` is the end.
    /// For radial gradients, `0.0` is the center and `1.0` is the edge of the circle or ellipse.
    /// In both cases, `0.5` is halfway. Finite offsets outside `0.0..=1.0` are valid.
    LinearRadialNormalized(f32),
    ConicRadians(f32),
}

impl GradientStopOffset {
    /// Creates a [normalized offset](Self::LinearRadialNormalized) for a linear or radial gradient.
    pub fn linear_radial_normalized(normalized_offset: f32) -> Self {
        Self::LinearRadialNormalized(normalized_offset)
    }

    pub fn conic_radians(value: f32) -> Self {
        Self::ConicRadians(value)
    }

    pub(crate) fn value(&self) -> f32 {
        match self {
            GradientStopOffset::LinearRadialNormalized(offset) => *offset,
            GradientStopOffset::ConicRadians(radians) => *radians,
        }
    }

    pub(crate) fn is_linear_radial(&self) -> bool {
        matches!(self, GradientStopOffset::LinearRadialNormalized(_))
    }

    pub(crate) fn is_conic(&self) -> bool {
        matches!(self, GradientStopOffset::ConicRadians(_))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct GradientRampStopKey {
    pub(crate) position_bits: u32,
    pub(crate) color_bits: [u32; 4],
    pub(crate) hint_bits: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradientRampCacheKey {
    content_hash: u64,
    pub(crate) spread: SpreadMode,
    pub(crate) interpolation: ColorInterpolation,
    pub(crate) stops: Arc<[GradientRampStopKey]>,
}

impl Hash for GradientRampCacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.content_hash.hash(state);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearGradientLine {
    pub start: [f32; 2],
    pub end: [f32; 2],
}

#[derive(Debug, Clone)]
pub enum Fill {
    Solid(Color),
    Gradient(Gradient),
}

impl Fill {
    /// Converts a solid fill to straight linear RGB and alpha; gradients return `None`.
    /// Decoded RGB that exceeds the `f32` range becomes infinite.
    #[inline]
    pub fn to_solid_linear_rgba(&self) -> Option<[f32; 4]> {
        match self {
            Fill::Solid(color) => Some(color.to_linear_rgba()),
            _ => None,
        }
    }
}

impl From<Color> for Fill {
    fn from(color: Color) -> Self {
        Self::Solid(color)
    }
}

impl From<Gradient> for Fill {
    fn from(gradient: Gradient) -> Self {
        Self::Gradient(gradient)
    }
}

/// The number of texels in a baked gradient ramp texture.
pub const RAMP_RESOLUTION: usize = 1024;

/// Describes how a gradient supplies its colors.
///
/// Use a constant color directly or call [`GradientRampSource::bake`] to read texels.
///
/// ```compile_fail,E0599
/// # fn read_texels(gradient: &grafo::Gradient) {
/// gradient.data().ramp.as_slice();
/// # }
/// ```
#[derive(Debug, Clone)]
pub enum GradientRamp {
    /// A constant linear premultiplied RGBA color.
    Constant([f32; 4]),
    /// A source that a backend can bake and cache.
    Source(Box<GradientRampSource>),
}

/// Sampled linear premultiplied RGBA texels. Clones share the texel storage.
#[derive(Debug, Clone)]
pub struct BakedGradientRamp(Arc<[[f32; 4]; RAMP_RESOLUTION]>);

impl BakedGradientRamp {
    pub(super) fn new(texels: [[f32; 4]; RAMP_RESOLUTION]) -> Self {
        Self(Arc::new(texels))
    }

    /// Borrows all [`RAMP_RESOLUTION`] texels in ramp order.
    pub fn as_slice(&self) -> &[[f32; 4]] {
        &self.0[..]
    }
}

/// The color stops and interpolation method used to sample a gradient.
#[derive(Debug, Clone)]
pub struct GradientRampSource {
    pub(super) interpolation: ColorInterpolation,
    pub(super) normalized: NormalizedGradient,
}

impl GradientRampSource {
    /// Samples this source without changing the gradient.
    /// Backends can cache the result using [`GradientData::ramp_cache_key`].
    pub fn bake(&self) -> BakedGradientRamp {
        sampling::bake_gradient_ramp(self)
    }
}

#[derive(Debug, Clone, Copy)]
pub enum GradientGeometry {
    Linear(LinearGradientLine),
    Radial { center: [f32; 2], radius: [f32; 2] },
    Conic { center: [f32; 2], start_angle: f32 },
}

#[derive(Debug, Clone)]
pub struct GradientData {
    pub geometry: GradientGeometry,
    pub units: GradientUnits,
    pub spread: SpreadMode,
    pub ramp_cache_key: GradientRampCacheKey,
    /// A constant color or a source for baking the gradient ramp.
    pub ramp: GradientRamp,
    /// Start of the ramp and repeating period in normalized coordinates, or turns for conics.
    pub period_start: f32,
    /// Length of the ramp and repeating period in normalized coordinates, or turns for conics.
    pub period_len: f32,
}

impl GradientData {
    fn new(
        common: &GradientCommonDesc,
        geometry: GradientGeometry,
        normalized: NormalizedGradient,
        is_degenerate: bool,
    ) -> Self {
        let ramp_cache_key =
            GradientRampCacheKey::from_normalized(&common.interpolation, &normalized);
        let period_start = normalized.period_start;
        let period_len = normalized.period_len;
        let constant_color = if is_degenerate {
            Some(normalized.degenerate_constant_color())
        } else {
            normalized.constant_color()
        };
        let ramp = match constant_color {
            Some(color) => GradientRamp::Constant(color),
            None => GradientRamp::Source(Box::new(GradientRampSource {
                interpolation: common.interpolation,
                normalized,
            })),
        };

        Self {
            geometry,
            units: common.units,
            spread: common.spread,
            ramp_cache_key,
            ramp,
            period_start,
            period_len,
        }
    }
}

/// A validated gradient whose data is shared when cloned.
#[derive(Debug, Clone)]
pub struct Gradient {
    data: Arc<GradientData>,
}

impl Gradient {
    /// Resolved CPU description borrowed by backend material preparation.
    pub fn data(&self) -> &GradientData {
        &self.data
    }

    pub fn new(desc: GradientDesc) -> Result<Self, GradientError> {
        match desc {
            GradientDesc::Linear(d) => Self::linear(d),
            GradientDesc::Radial(d) => Self::radial(d),
            GradientDesc::Conic(d) => Self::conic(d),
        }
    }

    pub fn linear(desc: LinearGradientDesc) -> Result<Self, GradientError> {
        validate_common(&desc.common, GradientKind::Linear)?;
        validate_finite_f32(desc.line.start[0], "line.start[0]")?;
        validate_finite_f32(desc.line.start[1], "line.start[1]")?;
        validate_finite_f32(desc.line.end[0], "line.end[0]")?;
        validate_finite_f32(desc.line.end[1], "line.end[1]")?;

        let normalized = NormalizedGradient::from_common(&desc.common, GradientKind::Linear);
        let dx = desc.line.end[0] - desc.line.start[0];
        let dy = desc.line.end[1] - desc.line.start[1];
        let axis_len_sq = dx * dx + dy * dy;
        let is_degenerate =
            axis_len_sq <= RESOLVED_DEGENERATE_EPSILON * RESOLVED_DEGENERATE_EPSILON;

        Ok(Gradient {
            data: Arc::new(GradientData::new(
                &desc.common,
                GradientGeometry::Linear(desc.line),
                normalized,
                is_degenerate,
            )),
        })
    }

    pub fn radial(desc: RadialGradientDesc) -> Result<Self, GradientError> {
        validate_common(&desc.common, GradientKind::Radial)?;
        validate_finite_f32(desc.center[0], "center[0]")?;
        validate_finite_f32(desc.center[1], "center[1]")?;

        let (radius_x, radius_y) = match desc.size {
            RadialGradientSize::ExplicitCircleRadius(radius) => {
                validate_finite_f32(radius, "radius")?;
                if radius < 0.0 {
                    return Err(GradientError::InvalidRadialDefinition);
                }
                (radius, radius)
            }
            RadialGradientSize::ExplicitEllipseRadii { radius_x, radius_y } => {
                validate_finite_f32(radius_x, "radius_x")?;
                validate_finite_f32(radius_y, "radius_y")?;
                if radius_x < 0.0 || radius_y < 0.0 {
                    return Err(GradientError::InvalidRadialDefinition);
                }
                (radius_x, radius_y)
            }
        };

        let normalized = NormalizedGradient::from_common(&desc.common, GradientKind::Radial);
        let is_degenerate = radius_x.abs() <= RESOLVED_DEGENERATE_EPSILON
            || radius_y.abs() <= RESOLVED_DEGENERATE_EPSILON;

        Ok(Gradient {
            data: Arc::new(GradientData::new(
                &desc.common,
                GradientGeometry::Radial {
                    center: desc.center,
                    radius: [radius_x, radius_y],
                },
                normalized,
                is_degenerate,
            )),
        })
    }

    pub fn conic(desc: ConicGradientDesc) -> Result<Self, GradientError> {
        validate_common(&desc.common, GradientKind::Conic)?;
        validate_finite_f32(desc.center[0], "center[0]")?;
        validate_finite_f32(desc.center[1], "center[1]")?;

        if !desc.start_angle_radians.is_finite() {
            return Err(GradientError::NonFiniteAngle {
                field: "start_angle_radians",
            });
        }

        let normalized = NormalizedGradient::from_common(&desc.common, GradientKind::Conic);
        Ok(Gradient {
            data: Arc::new(GradientData::new(
                &desc.common,
                GradientGeometry::Conic {
                    center: desc.center,
                    start_angle: desc.start_angle_radians,
                },
                normalized,
                false,
            )),
        })
    }
}

impl GradientRampCacheKey {
    pub(crate) fn from_normalized(
        interpolation: &ColorInterpolation,
        normalized: &NormalizedGradient,
    ) -> Self {
        let stops = normalized
            .stops
            .iter()
            .map(|stop| GradientRampStopKey {
                position_bits: stop.position.to_bits(),
                color_bits: stop.color.to_srgba_f32().map(f32::to_bits),
                hint_bits: stop.hint.map(f32::to_bits),
            })
            .collect();

        Self {
            content_hash: RandomState::with_seeds(0, 0, 0, 0).hash_one((
                interpolation,
                normalized.spread,
                &stops,
            )),
            spread: normalized.spread,
            interpolation: *interpolation,
            stops,
        }
    }
}

pub(crate) const RESOLVED_DEGENERATE_EPSILON: f32 = 1e-6;

fn validate_finite_f32(value: f32, field: &'static str) -> Result<(), GradientError> {
    if !value.is_finite() {
        return Err(GradientError::NonFiniteGeometryParameter { field });
    }
    Ok(())
}

fn validate_common(common: &GradientCommonDesc, kind: GradientKind) -> Result<(), GradientError> {
    if common.stops.is_empty() {
        return Err(GradientError::EmptyStops);
    }

    let is_conic = kind == GradientKind::Conic;

    for (stop_index, stop) in common.stops.iter().enumerate() {
        validate_color_finite(stop_index, &stop.color)?;

        match &stop.positions {
            GradientStopPositions::Auto => {}
            GradientStopPositions::Single(offset) => {
                validate_stop_offset_kind(stop_index, offset, is_conic)?;
                validate_stop_offset_finite(stop_index, offset)?;
            }
            GradientStopPositions::Double(a, b) => {
                validate_stop_offset_kind(stop_index, a, is_conic)?;
                validate_stop_offset_kind(stop_index, b, is_conic)?;
                validate_stop_offset_finite(stop_index, a)?;
                validate_stop_offset_finite(stop_index, b)?;
                if a.value() > b.value() {
                    return Err(GradientError::ReversedDoublePositionStop {
                        stop_index,
                        first: a.value(),
                        second: b.value(),
                    });
                }
            }
        }

        if let Some(hint) = &stop.hint_to_next_segment {
            if is_conic && !hint.is_conic() {
                return Err(GradientError::InvalidHintOffsetKind { stop_index });
            }
            if !is_conic && !hint.is_linear_radial() {
                return Err(GradientError::InvalidHintOffsetKind { stop_index });
            }
            if !hint.value().is_finite() {
                return Err(GradientError::NonFiniteHint { stop_index });
            }
        }
    }

    Ok(())
}

fn validate_stop_offset_kind(
    stop_index: usize,
    offset: &GradientStopOffset,
    is_conic: bool,
) -> Result<(), GradientError> {
    if is_conic && !offset.is_conic() {
        return Err(GradientError::InvalidStopOffsetKind { stop_index });
    }
    if !is_conic && !offset.is_linear_radial() {
        return Err(GradientError::InvalidStopOffsetKind { stop_index });
    }
    Ok(())
}

fn validate_stop_offset_finite(
    stop_index: usize,
    offset: &GradientStopOffset,
) -> Result<(), GradientError> {
    if !offset.value().is_finite() {
        return Err(GradientError::NonFiniteStopOffset { stop_index });
    }
    Ok(())
}

fn validate_color_finite(stop_index: usize, color: &Color) -> Result<(), GradientError> {
    let [red, green, blue, alpha] = color.to_srgba_f32();
    check_finite(stop_index, red, "red")?;
    check_finite(stop_index, green, "green")?;
    check_finite(stop_index, blue, "blue")?;
    check_finite(stop_index, alpha, "alpha")?;
    Ok(())
}

fn check_finite(
    stop_index: usize,
    value: f32,
    component: &'static str,
) -> Result<(), GradientError> {
    if !value.is_finite() {
        return Err(GradientError::NonFiniteColorComponent {
            stop_index,
            component,
        });
    }
    Ok(())
}
