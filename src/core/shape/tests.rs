use super::{
    CachedShapeHandle, LineCap, Shape, ShapeDrawOptions, ShapeGeometry, ShapeInstance,
    ShapeResources, StrokeGeometryOptions,
};
use crate::core::{GeometryId, MathRect, TransformInstance};
use lyon::math::point;
use lyon::path::{Path, PathEvent};
use std::sync::Arc;

#[test]
fn path_bounds_follow_curve_extrema_in_the_transformed_plane() {
    let curve = Shape::builder()
        .begin((0.0, 0.0))
        .quadratic_bezier_to((5.0, 8.0), (10.0, 0.0))
        .close()
        .build();
    assert_eq!(
        curve.local_bounds(),
        MathRect::new(point(0.0, 0.0), point(10.0, 4.0))
    );

    let transform = TransformInstance::from_cols([
        [2.0, 0.0, 0.0, 0.0],
        [2.0, 4.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [8.0, -4.0, 3.0, -2.0],
    ]);
    assert_eq!(
        curve.transformed_bounds(transform),
        MathRect::new(point(4.0, -2.0), point(14.5625, 6.0))
    );
}

#[test]
fn perspective_bounds_include_the_curve_between_projected_endpoints() {
    let curve = Shape::builder()
        .begin((0.0, 0.0))
        .cubic_bezier_to((0.0, 8.0), (8.0, 8.0), (8.0, 0.0))
        .close()
        .build();
    let mut transform = TransformInstance::identity();
    transform.col1[3] = 0.5;
    assert_eq!(
        curve.transformed_bounds(transform),
        MathRect::new(point(0.0, 0.0), point(8.0, 1.5))
    );
    transform.col1[3] = -0.5;
    assert!(!curve.transformed_bounds(transform).is_finite());
}

#[test]
fn tessellation_reuse_survives_queue_rebuilds_in_independent_caches() {
    let mut first = ShapeResources::new();
    let mut second = ShapeResources::new();
    let rectangle =
        Shape::rect([(0.0, 0.0), (20.0, 20.0)]).with_stroke(StrokeGeometryOptions::new(2.0));
    let triangle = Shape::builder()
        .begin((0.0, 0.0))
        .line_to((20.0, 0.0))
        .line_to((0.0, 20.0))
        .close()
        .build();
    let cached_rect = CachedShapeHandle::new(&rectangle, &mut first, Some(GeometryId(12))).unwrap();
    let cached_triangle =
        CachedShapeHandle::new(&triangle, &mut second, Some(GeometryId(12))).unwrap();
    assert!(!Arc::ptr_eq(
        &cached_rect.fill_tessellation,
        &cached_triangle.fill_tessellation
    ));
    let cached_stroke = cached_rect.stroke_tessellation.as_ref().unwrap();
    assert!(!Arc::ptr_eq(&cached_rect.fill_tessellation, cached_stroke));
    assert!(cached_triangle.stroke_tessellation.is_none());
    for _ in 0..4 {
        first.tessellation_cache.end_frame();
        second.tessellation_cache.end_frame();
        let rebuilt_rect =
            CachedShapeHandle::new(&rectangle, &mut first, Some(GeometryId(12))).unwrap();
        let rebuilt_triangle =
            CachedShapeHandle::new(&triangle, &mut second, Some(GeometryId(12))).unwrap();
        assert!(Arc::ptr_eq(
            &cached_rect.fill_tessellation,
            &rebuilt_rect.fill_tessellation
        ));
        assert!(Arc::ptr_eq(
            cached_stroke,
            rebuilt_rect.stroke_tessellation.as_ref().unwrap()
        ));
        assert!(Arc::ptr_eq(
            &cached_triangle.fill_tessellation,
            &rebuilt_triangle.fill_tessellation
        ));
    }
}

#[test]
fn fill_and_stroke_retain_the_same_source_after_the_handle_is_dropped() {
    let cached = CachedShapeHandle::new(
        &Shape::rect([(0.0, 0.0), (20.0, 20.0)]).with_stroke(StrokeGeometryOptions::new(2.0)),
        &mut ShapeResources::new(),
        None,
    )
    .unwrap();
    let fill = Arc::clone(&cached.fill_tessellation);
    let stroke = Arc::clone(cached.stroke_tessellation.as_ref().unwrap());
    drop(cached);
    assert!(Arc::ptr_eq(&fill.source, &stroke.source));
    assert_eq!(stroke.source.stroke().unwrap().width, 2.0);
}

#[test]
fn nonfinite_empty_glyph_contour_returns_an_error() {
    let at = point(f32::NAN, 0.0);
    let events = [
        PathEvent::Begin { at },
        PathEvent::End {
            last: at,
            first: at,
            close: true,
        },
    ];
    assert!(CachedShapeHandle::from_fill_events(
        &events,
        &mut ShapeResources::new(),
        GeometryId(1)
    )
    .is_err());
}

#[test]
fn cached_glyph_retains_the_original_curve() {
    let mut resources = ShapeResources::new();
    let mut builder = Path::builder();
    builder.begin((0.0, 0.0).into());
    builder.quadratic_bezier_to((5.0, 12.0).into(), (10.0, 0.0).into());
    builder.close();
    let events: Vec<_> = builder.build().iter().collect();
    let cached =
        CachedShapeHandle::from_fill_events(&events, &mut resources, GeometryId(1)).unwrap();
    let ShapeGeometry::Path(retained) = &cached.fill_tessellation.source.geometry else {
        panic!("expected a glyph path");
    };
    assert!(retained.path.iter().eq(events));
}

#[test]
fn only_perspective_draws_need_path_control_point_bounds() {
    let curve = Shape::builder()
        .begin((0.0, 0.0))
        .quadratic_bezier_to((1.0, 2.0), (2.0, 0.0))
        .close()
        .build();
    let mut resources = ShapeResources::new();
    let cached_shape = CachedShapeHandle::new(&curve, &mut resources, None).unwrap();
    let ShapeGeometry::Path(path) = &cached_shape.fill_tessellation.source.geometry else {
        panic!("expected a cached path");
    };
    let mut transform = TransformInstance::scale(8.0, 8.0);
    ShapeInstance::new(
        cached_shape.clone(),
        ShapeDrawOptions::new().transform(transform),
        1.0,
        &mut resources,
    )
    .unwrap();
    assert!(path.control_point_bounds.get().is_none());

    transform.col0[3] = -0.25;
    ShapeInstance::new(
        cached_shape.clone(),
        ShapeDrawOptions::new().transform(transform),
        1.0,
        &mut resources,
    )
    .unwrap();
    assert!(path.control_point_bounds.get().is_some());
}

#[test]
fn stroke_tessellation_preserves_bounds_for_wide_strokes() {
    let mut resources = ShapeResources::new();
    let rectangle =
        Shape::rect([(0.0, 0.0), (4.0, 4.0)]).with_stroke(StrokeGeometryOptions::new(10.0));
    let line = Shape::builder()
        .begin((0.0, 0.0))
        .line_to((20.0, 0.0))
        .end()
        .build()
        .with_stroke(StrokeGeometryOptions::new(1_000_000.0).line_cap(LineCap::Round));

    for (shape, expected_bounds) in [
        (rectangle, [(-5.0, -5.0), (9.0, 9.0)]),
        (line, [(-500_000.0, -500_000.0), (500_020.0, 500_000.0)]),
    ] {
        let cached = CachedShapeHandle::new(&shape, &mut resources, None).unwrap();
        let stroke = cached.stroke_tessellation.unwrap();
        assert_eq!(stroke.base_lod_tessellation.local_bounds, expected_bounds);
    }
}

#[test]
fn thin_round_caps_extend_stroke_bounds() {
    let shape = Shape::builder()
        .begin((0.0, 0.0))
        .line_to((10.0, 0.0))
        .end()
        .build()
        .with_stroke(StrokeGeometryOptions::new(0.1).line_cap(LineCap::Round));
    let cached_shape = CachedShapeHandle::new(&shape, &mut ShapeResources::new(), None).unwrap();
    let stroke = cached_shape.stroke_tessellation.unwrap();

    assert_eq!(
        stroke.base_lod_tessellation.local_bounds,
        [(-0.05, -0.05), (10.05, 0.05)]
    );
}

#[test]
fn short_segments_preserve_end_cap_extent() {
    let shape = Shape::builder()
        .begin((0.0, 0.0))
        .line_to((0.04, 0.0))
        .end()
        .build()
        .with_stroke(StrokeGeometryOptions::new(1.0).end_cap(LineCap::Square));
    let cached_shape = CachedShapeHandle::new(&shape, &mut ShapeResources::new(), None).unwrap();
    let stroke = cached_shape.stroke_tessellation.unwrap();

    assert_eq!(
        stroke.base_lod_tessellation.local_bounds,
        [(0.0, -0.5), (0.54, 0.5)]
    );
}
