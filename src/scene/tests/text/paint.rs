use super::{glyph_ids, scene, surface, Glyphs};
use crate::core::{
    BundleDrawOptions, Color, Fill, Gradient, GradientStop, GradientUnits, LinearGradientDesc,
    LinearGradientLine, NodeId, ShapeInstance, TransformInstance,
};
use crate::scene::tests::TestBackend;
use crate::scene::{DrawCommandError, Scene};
use crate::scene_state::types::DrawTreeNode;
use crate::scene_state::SceneError;
use lyon::geom::euclid::default::Transform3D;
use std::{ptr, sync::Arc};

pub(super) fn gradient(units: GradientUnits) -> Fill {
    Gradient::linear(
        LinearGradientDesc::new(
            LinearGradientLine {
                start: [0.0, 0.0],
                end: [24.0, 0.0],
            },
            [
                GradientStop::auto(Color::BLACK),
                GradientStop::auto(Color::WHITE),
            ],
        )
        .with_units(units),
    )
    .unwrap()
    .into()
}

pub(super) fn instance(scene: &Scene<TestBackend>, id: NodeId) -> &ShapeInstance {
    let DrawTreeNode::CachedShape(shape) = scene.state.draw_tree.get(id.0).unwrap() else {
        panic!("expected a shape");
    };
    &shape.instance
}

pub(super) fn assert_fill(instance: &ShapeInstance, expected: &Fill) {
    match (instance.fill.as_ref().unwrap(), expected) {
        (Fill::Solid(actual), Fill::Solid(expected)) => assert_eq!(actual, expected),
        (Fill::Gradient(actual), Fill::Gradient(expected)) => {
            assert!(ptr::eq(actual.data(), expected.data()))
        }
        _ => panic!("wrong fill kind"),
    }
}

pub(super) fn assert_paint_position(
    instance: &ShapeInstance,
    position: (f32, f32),
    expected: (f32, f32),
) {
    let actual = instance
        .paint_transform
        .transform_point2d(position.into())
        .unwrap();
    assert!(
        (actual.x - expected.0).abs() < 0.001 && (actual.y - expected.1).abs() < 0.001,
        "{actual:?} != {expected:?}"
    );
}

#[test]
fn text_gradients_share_coordinates_and_cached_geometry_across_replacements() {
    let mut scene = scene();
    let mut target = surface();
    target.resize((256, 256));
    scene.resize((256, 256));
    let fill = gradient(GradientUnits::Local);
    let mut transform = TransformInstance::scale(1.25, 0.75)
        .then(&TransformInstance::rotation_z_deg(15.0))
        .then(&TransformInstance::translation(12.0, 18.0));
    transform.col0[3] = 0.002;
    transform.col1[3] = -0.001;
    // A singular unused z axis must not invalidate the projected paint plane.
    transform.col2 = [0.0; 4];
    let options = BundleDrawOptions::new()
        .default_fill(fill.clone())
        .transform(transform);
    let text = scene
        .add_text(Glyphs::new(&[10, 10, 10, 10]), None, options.clone())
        .unwrap();
    let original = glyph_ids(&scene, text);
    scene.render(&mut target).unwrap();
    let geometry = Arc::clone(
        instance(&scene, original[0])
            .cached_shape
            .fill_vertex_buffers(),
    );
    let zoomed_fill = gradient(GradientUnits::Local);
    let check_glyphs = |scene: &Scene<TestBackend>, expected: &Fill| {
        for (index, &id) in original.iter().enumerate() {
            let shape = instance(scene, id);
            assert_fill(shape, expected);
            assert_paint_position(shape, (1.0, 1.0), (index as f32 * 6.0 + 1.0, 3.0));
            assert!(Arc::ptr_eq(
                &geometry,
                shape.cached_shape.fill_vertex_buffers()
            ));
        }
    };
    check_glyphs(&scene, &fill);

    let mut handle = scene.get_node(text).unwrap().text().unwrap();
    handle.options().compositing.transform = Some(TransformInstance::scale(8.0, 8.0));
    handle.options().default_fill = Some(zoomed_fill.clone());
    handle.apply().unwrap();
    scene.render(&mut target).unwrap();
    assert_eq!(glyph_ids(&scene, text), original);
    check_glyphs(&scene, &zoomed_fill);

    let mut culled = Glyphs::new(&[10, 10, 10, 10]);
    culled.cursor = 2;
    scene.replace_with_text(text, culled, options).unwrap();
    scene.render(&mut target).unwrap();
    for (index, &id) in glyph_ids(&scene, text).iter().enumerate() {
        let shape = instance(&scene, id);
        assert_paint_position(shape, (1.0, 1.0), ((index + 2) as f32 * 6.0 + 1.0, 3.0));
        assert!(Arc::ptr_eq(
            &geometry,
            shape.cached_shape.fill_vertex_buffers()
        ));
    }

    scene
        .replace_with_text(text, Glyphs::new(&[10]), BundleDrawOptions::new())
        .unwrap();
    scene.render(&mut target).unwrap();
    let shape = instance(&scene, glyph_ids(&scene, text)[0]);
    assert!(shape.fill.is_none());
    assert_eq!(shape.paint_transform, Transform3D::identity());
}

#[test]
fn constant_divisors_preserve_text_paint_coordinates() {
    let mut scene = scene();
    let mut target = surface();
    for divisor in [1.0_f32, -1.0, -2.0, -0.5e-6, 0.5e-6] {
        scene.clear();
        let fill = gradient(GradientUnits::Local);
        let denominator = divisor.abs().max(1e-6);
        let mut shape_transform = TransformInstance::scale(denominator, denominator)
            .then(&TransformInstance::translation(8.0, 9.0));
        shape_transform.col3[0] *= denominator;
        shape_transform.col3[1] *= denominator;
        shape_transform.col3[3] = divisor;
        let text = scene
            .add_text(
                Glyphs::new(&[10, 10]),
                None,
                BundleDrawOptions::new()
                    .default_fill(fill)
                    .transform(shape_transform),
            )
            .unwrap();
        scene.render(&mut target).unwrap();
        for (index, id) in glyph_ids(&scene, text).into_iter().enumerate() {
            assert_paint_position(
                instance(&scene, id),
                (1.0, 1.0),
                (index as f32 * 6.0 + 1.0, 3.0),
            );
        }
    }
}

#[test]
fn invalid_text_paint_transform_preserves_existing_scene() {
    let mut scene = scene();
    let mut target = surface();
    let fill = gradient(GradientUnits::Local);
    let text = scene
        .add_text(
            Glyphs::new(&[10, 10]),
            None,
            BundleDrawOptions::new().default_fill(fill.clone()),
        )
        .unwrap();
    scene.render(&mut target).unwrap();
    let original = glyph_ids(&scene, text);
    let registrations = scene.backend.registered_shapes.clone();
    for transform in [
        TransformInstance::scale(0.0, 1.0),
        TransformInstance::translation(f32::NAN, 0.0),
    ] {
        let result = scene.replace_with_text(
            text,
            Glyphs::new(&[11]),
            BundleDrawOptions::new()
                .default_fill(fill.clone())
                .transform(transform),
        );
        assert!(matches!(
            result,
            Err(DrawCommandError::Scene(SceneError::InvalidPaintTransform))
        ));
        assert_eq!(glyph_ids(&scene, text), original);
        assert_eq!(scene.backend.registered_shapes, registrations);
        assert!(scene.dirty_bounds.is_none());
    }
    scene.backend.registration_failure = Some(NodeId(scene.state.next_node_id() + 1));
    assert!(scene
        .replace_with_text(
            text,
            Glyphs::new(&[11, 11]),
            BundleDrawOptions::new().default_color(Color::WHITE)
        )
        .is_err());
    scene.backend.registration_failure = None;
    scene.backend.refreshed_paints.clear();
    scene.render(&mut target).unwrap();
    assert_eq!(glyph_ids(&scene, text), original);
    assert!(scene.backend.refreshed_paints.is_empty());
    for id in original {
        assert_fill(instance(&scene, id), &fill);
    }

    let canvas = gradient(GradientUnits::Canvas);
    let canvas_text = scene
        .add_text(
            Glyphs::new(&[10]),
            None,
            BundleDrawOptions::new()
                .default_fill(canvas.clone())
                .transform(TransformInstance::scale(0.0, 1.0)),
        )
        .unwrap();
    scene.render(&mut target).unwrap();
    let shape = instance(&scene, glyph_ids(&scene, canvas_text)[0]);
    assert_fill(shape, &canvas);
    assert_eq!(shape.paint_transform, Transform3D::identity());
}
