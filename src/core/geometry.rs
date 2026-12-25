//! Geometry types and coordinate conversions backed by Lyon and Euclid.

use crate::core::vertex::InstanceTransform;
use lyon::algorithms::aabb;
use lyon::geom::euclid::default::{Transform2D, Transform3D};
use lyon::geom::{self, Box2D, Point};
use lyon::math;
use lyon::path::Path;

const HOMOGENEOUS_W_CLAMP: f64 = 1e-6;

/// Rectangle with floating-point coordinates.
pub type MathRect = math::Box2D;

const UNBOUNDED_LOGICAL_SCREEN_RECT: MathRect = MathRect::new(
    Point::new(f32::NEG_INFINITY, f32::NEG_INFINITY),
    Point::new(f32::INFINITY, f32::INFINITY),
);

/// Physical pixel bounds that can extend into negative offscreen coordinates.
pub type PhysicalRect = Box2D<i32>;

/// Physical pixel bounds with nonnegative coordinates.
pub type UnsignedPhysicalRect = Box2D<u32>;

/// Position in physical pixels with nonnegative coordinates.
pub type UnsignedPhysicalPoint = Point<u32>;

/// Width and height in physical pixels.
pub type Size = geom::Size<u32>;

/// Physical output dimensions and logical-to-physical coordinate scale.
#[derive(Clone, Copy, Debug)]
pub struct Viewport {
    pub physical_size: (u32, u32),
    /// Finite and positive, validated at scene creation and on scale changes.
    pub scale_factor: f64,
}

pub(crate) fn is_valid_scale_factor(scale_factor: f64) -> bool {
    scale_factor.is_finite() && scale_factor > 0.0
}

/// Maps permitted screen pixels into the source and destination textures.
pub(crate) fn texture_copy_coordinates(
    source_rect: Option<UnsignedPhysicalRect>,
    source_bounds: PhysicalRect,
    destination_bounds: PhysicalRect,
) -> Option<(UnsignedPhysicalRect, UnsignedPhysicalPoint)> {
    let overlap = source_rect?
        .to_i64()
        .intersection(&source_bounds.to_i64())?
        .intersection(&destination_bounds.to_i64())?;
    let source = overlap
        .translate(-source_bounds.min.to_i64().to_vector())
        .to_u32();
    let destination_origin = (overlap.min - destination_bounds.min.to_i64())
        .to_u32()
        .to_point();
    Some((source, destination_origin))
}

/// Clips screen pixels to the target's drawing area and converts them to texture coordinates.
pub(crate) fn target_scissor(
    screen_scissor: UnsignedPhysicalRect,
    target_bounds: PhysicalRect,
    draw_scissor: UnsignedPhysicalRect,
) -> UnsignedPhysicalRect {
    screen_scissor
        .intersection(&draw_scissor)
        .and_then(|scissor| scissor.to_i64().intersection(&target_bounds.to_i64()))
        .map_or_else(UnsignedPhysicalRect::zero, |scissor| {
            scissor
                .translate(-target_bounds.min.to_i64().to_vector())
                .to_u32()
        })
}

/// Embeds a shape plane's projected x/y/w coordinates in a Euclid transform.
pub(crate) fn project_transform(transform: InstanceTransform) -> Transform3D<f64> {
    let mut columns = [
        transform.col0,
        transform.col1,
        transform.col2,
        transform.col3,
    ]
    .map(|column| column.map(f64::from));
    columns[0][2] = 0.0;
    columns[1][2] = 0.0;
    columns[2] = [0.0, 0.0, 1.0, 0.0];
    columns[3][2] = 0.0;
    // Constant divisors follow the renderer's absolute-value clamp.
    if columns[0][3] == 0.0 && columns[1][3] == 0.0 && columns[3][3].is_finite() {
        columns[3][3] = columns[3][3].abs().max(HOMOGENEOUS_W_CLAMP);
    }
    Transform3D::from_arrays(columns)
}

// Largest singular value of the two columns of a 2D linear transform.
fn maximum_stretch(a: f64, b: f64, c: f64, d: f64) -> f64 {
    ((a + d).hypot(b - c) + (a - d).hypot(b + c)) * 0.5
}

/// Affine magnification is independent of the shape's bounds.
pub(super) fn affine_scale(projection: &Transform3D<f64>) -> Option<f64> {
    let [[a, b, _, wx], [c, d, _, wy], _, _] = projection.to_arrays();
    if wx != 0.0 || wy != 0.0 {
        return None;
    }
    Some(maximum_stretch(a, b, c, d) / projection.m44)
}

/// Bounds the magnification across the projected shape.
pub(super) fn perspective_scale(projection: &Transform3D<f64>, bounds: MathRect) -> f64 {
    let [[a, b, _, wx], [c, d, _, wy], _, _] = projection.to_arrays();
    let bounds = bounds.to_f64();
    let corners = [
        bounds.min,
        Point::new(bounds.max.x, bounds.min.y),
        bounds.max,
        Point::new(bounds.min.x, bounds.max.y),
    ]
    .map(|point| projection.transform_point2d_homogeneous(point));
    let min_w = corners.iter().map(|p| p.w).fold(f64::INFINITY, f64::min);
    let max_w = corners
        .iter()
        .map(|p| p.w)
        .fold(f64::NEG_INFINITY, f64::max);
    if min_w >= -HOMOGENEOUS_W_CLAMP && max_w <= HOMOGENEOUS_W_CLAMP {
        return maximum_stretch(a, b, c, d) / HOMOGENEOUS_W_CLAMP;
    }
    if min_w < HOMOGENEOUS_W_CLAMP && max_w > -HOMOGENEOUS_W_CLAMP {
        // Use the finest supported level across a projection clamp transition.
        return f64::INFINITY;
    }
    // Bound the perspective derivative over the projected quadrilateral, using
    // the greatest numerator stretch and the smallest divisor independently.
    let mut stretch = 0.0_f64;
    for point in corners {
        let x = point.x / point.w;
        let y = point.y / point.w;
        stretch = stretch.max(maximum_stretch(
            a - x * wx,
            b - y * wx,
            c - x * wy,
            d - y * wy,
        ));
    }
    stretch / min_w.abs().min(max_w.abs())
}

pub(crate) fn inverse_projected_transform(
    transform: InstanceTransform,
) -> Option<Transform3D<f64>> {
    let inverse_projection = project_transform(transform).inverse()?;

    if !inverse_projection
        .to_arrays()
        .iter()
        .flatten()
        .all(|value| value.is_finite())
    {
        return None;
    }

    Some(inverse_projection)
}

fn physical_pixel_bounds(bounds: MathRect, scale: f64) -> Box2D<f64> {
    bounds.to_f64().scale(scale, scale).round_out()
}

fn outward_logical_bounds(bounds: Box2D<f64>) -> MathRect {
    if bounds.is_empty() {
        return bounds.to_f32();
    }
    let minimum = bounds.min.to_array().map(|value| {
        let rounded = value as f32;
        if f64::from(rounded) > value {
            rounded.next_down()
        } else {
            rounded
        }
    });
    let maximum = bounds.max.to_array().map(|value| {
        let rounded = value as f32;
        if f64::from(rounded) < value {
            rounded.next_up()
        } else {
            rounded
        }
    });
    MathRect::new(minimum.into(), maximum.into())
}

pub(crate) fn physical_bounds_to_logical_screen_rect(
    bounds: UnsignedPhysicalRect,
    scale_factor: f64,
) -> MathRect {
    outward_logical_bounds(bounds.to_f64() / scale_factor)
}

/// Includes antialiasing coverage and clips logical bounds to the viewport.
pub(crate) fn logical_bounds_to_viewport_rect(
    logical_screen_bounds: MathRect,
    viewport: Viewport,
) -> Option<UnsignedPhysicalRect> {
    let bounds = physical_pixel_bounds(logical_screen_bounds, viewport.scale_factor);
    let viewport_bounds = UnsignedPhysicalRect::from_size(viewport.physical_size.into());
    if bounds.is_finite() {
        bounds
            .intersection(&viewport_bounds.to_f64())
            .map(|bounds| bounds.cast())
    } else {
        Some(viewport_bounds)
    }
}

pub(crate) fn is_axis_aligned_rect_transform(transform: Option<InstanceTransform>) -> bool {
    let transform = transform.unwrap_or_else(InstanceTransform::identity);

    if transform.col0[3] != 0.0 || transform.col1[3] != 0.0 || transform.col3[3] != 1.0 {
        return false;
    }

    if transform.col0[1] != 0.0 || transform.col1[0] != 0.0 {
        return false;
    }

    true
}

/// Resolves logical screen bounds to an outward-rounded viewport scissor.
pub(crate) fn logical_rect_to_scissor_rect(
    logical_screen_bounds: MathRect,
    scale_factor: f64,
    physical_size: Size,
) -> Option<UnsignedPhysicalRect> {
    let physical_rect = physical_pixel_bounds(logical_screen_bounds, scale_factor);
    let viewport = Box2D::from_size(physical_size.to_f64());

    physical_rect
        .intersection(&viewport)
        .unwrap_or_else(Box2D::zero)
        .try_cast()
}

pub(crate) fn transformed_bounds_to_logical_screen_rect(
    local_bounds: MathRect,
    transform: Option<InstanceTransform>,
) -> MathRect {
    let transform = Transform3D::from_arrays(
        transform
            .unwrap_or_else(InstanceTransform::identity)
            .as_cols()
            .map(|column| column.map(f64::from)),
    );
    let local_bounds = local_bounds.to_f64();
    let corners = [
        local_bounds.min,
        Point::new(local_bounds.max.x, local_bounds.min.y),
        local_bounds.max,
        Point::new(local_bounds.min.x, local_bounds.max.y),
    ];
    let homogeneous_corners = corners.map(|corner| transform.transform_point2d_homogeneous(corner));
    if homogeneous_corners.iter().any(|point| {
        [point.x, point.y, point.w]
            .into_iter()
            .any(|value| !(value as f32).is_finite())
    }) {
        return UNBOUNDED_LOGICAL_SCREEN_RECT;
    }
    let (minimum_w, maximum_w) = homogeneous_corners.iter().fold(
        (f64::INFINITY, f64::NEG_INFINITY),
        |(minimum, maximum), point| (minimum.min(point.w), maximum.max(point.w)),
    );
    let is_unclamped = minimum_w >= HOMOGENEOUS_W_CLAMP || maximum_w <= -HOMOGENEOUS_W_CLAMP;
    let is_fully_clamped = minimum_w >= -HOMOGENEOUS_W_CLAMP && maximum_w <= HOMOGENEOUS_W_CLAMP;
    if !is_unclamped && !is_fully_clamped {
        // Clamp transitions can project interior vertices beyond the corner bounds.
        return UNBOUNDED_LOGICAL_SCREEN_RECT;
    }
    let projected_corners = homogeneous_corners.map(|point| {
        let inverse_w = 1.0 / point.w.abs().max(HOMOGENEOUS_W_CLAMP);
        Point::new(point.x * inverse_w, point.y * inverse_w)
    });
    if projected_corners.iter().any(|point| !point.is_finite()) {
        return UNBOUNDED_LOGICAL_SCREEN_RECT;
    }
    outward_logical_bounds(Box2D::from_points(projected_corners))
}

/// Rotations and shears need the curve extrema in the transformed coordinates.
pub(super) fn transformed_path_bounds(
    path: &Path,
    transform: InstanceTransform,
    local_bounds: impl FnOnce() -> MathRect,
) -> MathRect {
    if path.as_slice().is_empty() {
        return MathRect::zero();
    }

    let projection = project_transform(transform);
    if projection.m14 != 0.0 || projection.m24 != 0.0 || !projection.m44.is_finite() {
        // Projecting Bezier control points individually changes the curve.
        return transformed_bounds_to_logical_screen_rect(local_bounds(), Some(transform));
    }

    let affine = projection.to_2d().cast::<f32>();
    let bounds =
        if (affine.m12 == 0.0 && affine.m21 == 0.0) || (affine.m11 == 0.0 && affine.m22 == 0.0) {
            affine.outer_transformed_box(&local_bounds())
        } else {
            aabb::bounding_box(path.iter().map(|event| event.transformed(&affine)))
        };
    bounds / projection.m44 as f32
}

/// Returns conservative local bounds, or no restriction for uncertain projections.
pub(crate) fn logical_screen_rect_to_local_bounds(
    bounds: MathRect,
    transform: Option<InstanceTransform>,
) -> Option<MathRect> {
    let transform = transform.unwrap_or_else(InstanceTransform::identity);
    if transform.col0[3] != 0.0 || transform.col1[3] != 0.0 || transform.col3[3] != 1.0 {
        return None;
    }
    let affine = Transform2D::new(
        f64::from(transform.col0[0]),
        f64::from(transform.col0[1]),
        f64::from(transform.col1[0]),
        f64::from(transform.col1[1]),
        f64::from(transform.col3[0]),
        f64::from(transform.col3[1]),
    );
    let inverse = affine.inverse()?;
    let local_bounds = outward_logical_bounds(inverse.outer_transformed_box(&bounds.to_f64()));
    local_bounds.is_finite().then_some(local_bounds)
}

/// Keeps signed offscreen coordinates and rejects bounds or extents that exceed i32.
pub(crate) fn logical_rect_to_physical_rect(
    logical_rect: MathRect,
    scale_factor: f64,
) -> Option<PhysicalRect> {
    if !logical_rect.is_finite() {
        return None;
    }

    let physical_rect = physical_pixel_bounds(logical_rect, scale_factor).try_cast::<i32>()?;
    if physical_rect.is_empty() {
        return None;
    }
    // Check the extent without overflowing when the endpoints span most of i32.
    physical_rect.to_i64().size().try_cast::<i32>()?;
    Some(physical_rect)
}

pub(crate) fn clip_physical_rect_to_viewport(
    bounds: PhysicalRect,
    physical_size: Size,
) -> Option<UnsignedPhysicalRect> {
    bounds
        .to_i64()
        .intersection(&UnsignedPhysicalRect::from_size(physical_size).to_i64())
        .map(|bounds| bounds.to_u32())
}

/// Rounds downsampled texture dimensions up and keeps at least one texel per axis.
pub(crate) fn compute_downsampled_dimensions(full_resolution_size: Size, downsample: f32) -> Size {
    let texture_size = (full_resolution_size.to_f32() * downsample)
        .ceil()
        .max(Size::new(1, 1).to_f32());
    Size::new(texture_size.width as u32, texture_size.height as u32)
}

/// Maps a unit quad to local bounds before applying the source transform.
pub(crate) fn unit_quad_transform(
    local_bounds: [(f32, f32); 2],
    source_transform: Option<InstanceTransform>,
) -> InstanceTransform {
    let [(minimum_x, minimum_y), (maximum_x, maximum_y)] = local_bounds;
    let bounds_transform = InstanceTransform::affine_2d(
        maximum_x - minimum_x,
        0.0,
        0.0,
        maximum_y - minimum_y,
        minimum_x,
        minimum_y,
    );
    source_transform.map_or(bounds_transform, |transform| {
        bounds_transform.then(&transform)
    })
}

#[cfg(test)]
mod tests;
