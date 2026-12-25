use super::{scene, Scene, TestBackend};
use crate::core::{
    DrawMode, GeometryId, LineCap, NodeId, Shape, ShapeDrawOptions, ShapeKey,
    StrokeGeometryOptions, Tessellation, TransformInstance,
};
use crate::scene_state::SceneStateContext;
use std::sync::Arc;

fn stroked_curve() -> Shape {
    Shape::builder()
        .begin((0.0, 0.0))
        .cubic_bezier_to((0.0, 2.0), (2.0, 2.0), (2.0, 0.0))
        .close()
        .build()
        .with_stroke(StrokeGeometryOptions::new(0.2))
}

fn draw_options(draw_mode: DrawMode, scale: f32) -> ShapeDrawOptions {
    ShapeDrawOptions::new()
        .draw_mode(draw_mode)
        .transform(TransformInstance::scale(scale, scale))
}

fn mesh(scene: &Scene<TestBackend>, draw_id: NodeId) -> &Arc<Tessellation> {
    scene
        .state
        .shape(draw_id.0)
        .unwrap()
        .tessellation()
        .unwrap()
}

#[test]
fn zoom_refines_cached_fills_and_strokes_without_changing_other_draws() {
    let mut scene = scene();
    scene
        .load_shape(stroked_curve(), ShapeKey(1), None)
        .unwrap();
    let group = scene.add_group(None, Default::default()).unwrap();
    for draw_mode in [DrawMode::Fill, DrawMode::Stroke] {
        let base_draw = scene
            .add_cached_shape(ShapeKey(1), Some(group), draw_options(draw_mode, 1.0))
            .unwrap();
        let zoomed_draw = scene
            .add_cached_shape(ShapeKey(1), Some(group), draw_options(draw_mode, 64.0))
            .unwrap();
        let zoomed_mesh = Arc::clone(mesh(&scene, zoomed_draw));
        let base_mesh = mesh(&scene, base_draw);
        assert!(
            zoomed_mesh.vertex_buffers.vertices.len() > base_mesh.vertex_buffers.vertices.len()
        );
        assert!(zoomed_mesh.boundary_edges.len() > base_mesh.boundary_edges.len());
        scene
            .replace_with_cached_shape(zoomed_draw, ShapeKey(1), draw_options(draw_mode, 0.5))
            .unwrap();
        assert!(Arc::ptr_eq(
            mesh(&scene, base_draw),
            mesh(&scene, zoomed_draw)
        ));
        scene
            .replace_with_cached_shape(zoomed_draw, ShapeKey(1), draw_options(draw_mode, 40.0))
            .unwrap();
        assert!(Arc::ptr_eq(&zoomed_mesh, mesh(&scene, zoomed_draw)));
    }
}

#[test]
fn direct_and_cached_draws_share_tessellations_at_the_same_physical_scale() {
    let context = SceneStateContext::default();
    let mut direct_scene = Scene::from_parts(TestBackend::default(), context.clone());
    let mut cached_scene = Scene::from_parts(TestBackend::default(), context);
    cached_scene.change_scale_factor(2.0).unwrap();
    let shape = stroked_curve();
    direct_scene
        .load_shape(&shape, ShapeKey(1), Some(GeometryId(2)))
        .unwrap();
    let direct_draw = direct_scene
        .add_shape(
            &shape,
            None,
            Some(GeometryId(2)),
            draw_options(DrawMode::Fill, 8.0),
        )
        .unwrap();
    let cached_draw = cached_scene
        .add_cached_shape(ShapeKey(1), None, draw_options(DrawMode::Fill, 4.0))
        .unwrap();
    assert!(Arc::ptr_eq(
        mesh(&direct_scene, direct_draw),
        mesh(&cached_scene, cached_draw)
    ));
    direct_scene
        .replace_with_shape(
            direct_draw,
            &shape,
            Some(GeometryId(2)),
            draw_options(DrawMode::Fill, 4.0),
        )
        .unwrap();
    assert!(!Arc::ptr_eq(
        mesh(&direct_scene, direct_draw),
        mesh(&cached_scene, cached_draw)
    ));
    direct_scene
        .replace_with_shape(direct_draw, &shape, None, draw_options(DrawMode::Fill, 8.0))
        .unwrap();
    assert_eq!(
        mesh(&direct_scene, direct_draw).vertex_buffers.indices,
        mesh(&cached_scene, cached_draw).vertex_buffers.indices
    );
}

#[test]
fn shear_and_perspective_select_levels_by_maximum_magnification() {
    let mut scene = scene();
    scene
        .load_shape(stroked_curve(), ShapeKey(1), None)
        .unwrap();
    let group = scene.add_group(None, Default::default()).unwrap();
    let mut crosses_w_zero = TransformInstance::scale(64.0, 64.0);
    crosses_w_zero.col0[3] = -1.0;
    let mut perspective = TransformInstance::identity();
    perspective.col0[3] = -0.25;
    let mut negative_w = TransformInstance::scale(8.0, 4.0);
    negative_w.col3[3] = -2.0;
    for (transform, scale) in [
        (
            TransformInstance::affine_2d(1.0, 0.0, 1.7, 1.0, 24.0, 0.0),
            4.0,
        ),
        (negative_w, 4.0),
        (perspective, 8.0),
        (crosses_w_zero, 1024.0),
        (TransformInstance::scale(1e20, 1.0), 1024.0),
    ] {
        let projected_draw = scene
            .add_cached_shape(
                ShapeKey(1),
                Some(group),
                ShapeDrawOptions::new().transform(transform),
            )
            .unwrap();
        let uniform_draw = scene
            .add_cached_shape(
                ShapeKey(1),
                Some(group),
                draw_options(DrawMode::Fill, scale),
            )
            .unwrap();
        assert!(
            Arc::ptr_eq(mesh(&scene, projected_draw), mesh(&scene, uniform_draw)),
            "{transform:?}"
        );
    }
}

#[test]
fn perspective_can_reveal_a_curve_missing_from_the_base_mesh() {
    let mut scene = scene();
    let curve = Shape::builder()
        .begin((100.0, 0.0))
        .cubic_bezier_to((100.02, 0.04), (100.04, 0.04), (100.0, 0.0))
        .close()
        .build();
    let mut transform = TransformInstance::translation(-100.0, 0.0);
    transform.col0[3] = -0.0099;
    let draw_id = scene
        .add_shape(
            curve,
            None,
            None,
            ShapeDrawOptions::new().transform(transform),
        )
        .unwrap();
    assert!(!mesh(&scene, draw_id).vertex_buffers.indices.is_empty());
}

#[test]
fn clearing_caches_preserves_selected_meshes_and_releases_unused_levels() {
    let mut scene = scene();
    let shape = stroked_curve();
    let draw_id = scene
        .add_shape(
            &shape,
            None,
            Some(GeometryId(1)),
            draw_options(DrawMode::Fill, 16.0),
        )
        .unwrap();
    let previous_mesh = Arc::downgrade(mesh(&scene, draw_id));
    scene
        .replace_with_shape(
            draw_id,
            &shape,
            Some(GeometryId(1)),
            draw_options(DrawMode::Fill, 4.0),
        )
        .unwrap();
    let selected_mesh = Arc::clone(mesh(&scene, draw_id));
    assert!(previous_mesh.upgrade().is_some());
    scene.clear_caches();
    assert!(previous_mesh.upgrade().is_none());
    assert!(Arc::ptr_eq(mesh(&scene, draw_id), &selected_mesh));
}

#[test]
fn zoom_can_reveal_a_stroke_that_collapsed_at_base_tolerance() {
    let mut scene = scene();
    let path = Shape::builder()
        .begin((0.0, 0.0))
        .cubic_bezier_to((0.02, 0.04), (0.04, 0.04), (0.0, 0.0))
        .end()
        .build()
        .with_stroke(StrokeGeometryOptions::new(0.005));
    scene.load_shape(path, ShapeKey(1), None).unwrap();
    let draw_id = scene
        .add_cached_shape(ShapeKey(1), None, draw_options(DrawMode::Stroke, 256.0))
        .unwrap();
    assert!(!mesh(&scene, draw_id).vertex_buffers.indices.is_empty());
}

#[test]
fn zoom_preserves_representable_wide_round_strokes() {
    let mut scene = scene();
    let line = Shape::builder()
        .begin((0.0, 0.0))
        .line_to((20.0, 0.0))
        .end()
        .build()
        .with_stroke(StrokeGeometryOptions::new(1_000_000.0).line_cap(LineCap::Round));
    let draw_id = scene
        .add_shape(line, None, None, draw_options(DrawMode::Stroke, 64.0))
        .unwrap();
    assert_eq!(
        mesh(&scene, draw_id).local_bounds,
        [(-500_000.0, -500_000.0), (500_020.0, 500_000.0)]
    );
}
