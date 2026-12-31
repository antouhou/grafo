use super::preparation;
use super::{ShapeExecutionResources, TessellationIdentity};
use crate::commands::ShapeDrawId;
use crate::core::gradient::types::GradientRamp;
use crate::core::shape::{CachedShapeHandle, ShapeResources};
use crate::core::vertex::InstanceTransform;
use crate::core::{
    BorderRadii, Color, DrawMode, Fill, GeometryId, Gradient, GradientStop, LinearGradientDesc,
    LinearGradientLine, Shape, ShapeDrawOptions, ShapeInstance, StrokeGeometryOptions, Viewport,
};

#[test]
fn hdr_solid_uploads_match_single_stop_gradient_premultiplication() {
    for sign in [-1.0, 1.0] {
        let color = Color::from_srgba_f32(sign * 1e17, 0.0, 0.0, 1e-30);
        let gradient = Gradient::linear(LinearGradientDesc::new(
            LinearGradientLine {
                start: [0.0, 0.0],
                end: [1.0, 0.0],
            },
            [GradientStop::auto(color)],
        ))
        .unwrap();
        let expected = [sign * f32::from_bits(0x514e_b4df), 0.0, 0.0, 1e-30];
        let GradientRamp::Constant(constant) = gradient.data().ramp else {
            panic!("expected a constant gradient");
        };
        assert_eq!(constant, expected);
        assert_eq!(
            preparation::prepare_solid_fill_color(Some(&Fill::Solid(color))),
            expected
        );
    }
}

#[test]
fn transparent_hdr_solids_prepare_finite_black_for_upload() {
    for red in [-1e17, 1e17] {
        let color = Color::from_srgba_f32(red, 0.0, 0.0, 0.0);
        assert_eq!(
            preparation::prepare_solid_fill_color(Some(&Fill::Solid(color))),
            [0.0; 4]
        );
    }
    let color = Color::from_srgba_f32(2.0, -0.5, 0.25, 0.5);
    assert_eq!(
        preparation::prepare_solid_fill_color(Some(&Fill::Solid(color))),
        color.to_linear_premultiplied_rgba()
    );
}

fn shape_instance(
    cached_shape: CachedShapeHandle,
    draw_mode: DrawMode,
    shape_resources: &mut ShapeResources,
) -> ShapeInstance {
    let tessellation = cached_shape
        .select_tessellation(draw_mode, None, 1.0, shape_resources)
        .unwrap();
    ShapeInstance::new(
        cached_shape,
        ShapeDrawOptions::new().draw_mode(draw_mode),
        tessellation,
    )
}

fn fill_instance(
    shape: Shape,
    geometry_id: Option<GeometryId>,
    shape_resources: &mut ShapeResources,
) -> ShapeInstance {
    let cached_shape = CachedShapeHandle::new(&shape, shape_resources, geometry_id).unwrap();
    shape_instance(cached_shape, DrawMode::Fill, shape_resources)
}

fn insert_draw(resources: &mut ShapeExecutionResources, id: usize, shape: &ShapeInstance) {
    let geometry_range = preparation::append_aggregated_geometry_for_shape(
        shape,
        &mut resources.vertices,
        &mut resources.indices,
        &mut resources.geometry_ranges,
    )
    .unwrap();
    let draw = ShapeDrawId(id);
    resources.register_draw(draw, Default::default());
    resources.set_transform(
        draw,
        Some(InstanceTransform::translation(id as f32, 0.0)),
        None,
        geometry_range,
    );
    if let Some(location) = resources.draw_resources(draw).geometry_buffer_location {
        resources.instance_colors[location.instance_index].color = [id as f32; 4];
        let metadata = &mut resources.instance_metadata[location.instance_index];
        metadata.texture_uv_transform_layer0.scale = [id as f32; 2];
        metadata.texture_uv_transform_layer1.scale = [id as f32; 2];
        metadata.texture_cubic_coefficients = [id as f32 * 0.01; 4];
    }
}

fn assert_draw_data(resources: &ShapeExecutionResources, id: usize, shape: &ShapeInstance) {
    let location = resources.draws[&id].geometry_buffer_location.unwrap();
    let geometry = location.geometry_range;
    let expected = shape.vertex_buffers().unwrap();
    let vertices = &resources.vertices
        [geometry.vertex_start as usize..geometry.vertex_start as usize + geometry.vertex_count];
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(vertices),
        bytemuck::cast_slice::<_, u8>(&expected.vertices)
    );
    assert_eq!(
        &resources.indices[geometry.index_start as usize..geometry.indices().end as usize],
        expected.indices.as_slice()
    );
    assert_eq!(
        resources.instance_colors[location.instance_index].color,
        [id as f32; 4]
    );
    assert_eq!(
        resources.instance_transforms[location.instance_index].col3,
        [id as f32, 0.0, 0.0, 1.0]
    );
    let metadata = resources.instance_metadata[location.instance_index];
    assert_eq!(metadata.texture_cubic_coefficients, [id as f32 * 0.01; 4]);
    for transform in [
        metadata.texture_uv_transform_layer0,
        metadata.texture_uv_transform_layer1,
    ] {
        assert_eq!(transform.scale, [id as f32; 2]);
        assert_eq!(transform.offset, [0.0; 2]);
    }
    assert_eq!(resources.geometry_ranges[&identity(shape)], geometry);
}

fn identity(shape: &ShapeInstance) -> TessellationIdentity {
    TessellationIdentity(shape.tessellation().unwrap().clone())
}

#[test]
fn transform_refresh_reuses_the_instance_across_projection_changes() {
    let mut shape = fill_instance(
        Shape::rect([(0.0, 0.0), (8.0, 8.0)]),
        None,
        &mut ShapeResources::new(),
    );
    let mut resources = ShapeExecutionResources::new();
    let viewport = Viewport {
        physical_size: (64, 64),
        scale_factor: 2.0,
    };
    let id = ShapeDrawId(1);
    insert_draw(&mut resources, id.0, &shape);

    shape.transform = Some(InstanceTransform::translation(2.0, 1.0));
    let (coverage, range) = resources.prepare_draw_geometry(&shape, viewport).unwrap();
    resources.set_transform(id, shape.transform, coverage, range);
    resources.compact_draw_buffers();
    assert!(resources.indices.is_empty());
    assert_eq!(
        resources.instance_metadata[0].coverage_translation,
        [4.0, 2.0]
    );

    let mut perspective = InstanceTransform::identity();
    perspective.col0[3] = -0.25;
    shape.transform = Some(perspective);
    let (coverage, range) = resources.prepare_draw_geometry(&shape, viewport).unwrap();
    resources.set_transform(id, shape.transform, coverage, range);
    assert!(resources.draw_resources(id).path_coverage.is_none());
    assert_eq!(resources.indices, shape.vertex_buffers().unwrap().indices);
    assert_eq!(
        resources.instance_metadata[0].coverage_translation,
        [0.0; 2]
    );
    assert_eq!(resources.instance_colors[0].color, [1.0; 4]);
    assert_eq!(resources.instance_transforms.len(), 1);
}

#[test]
fn fill_and_stroke_ranges_remain_distinct_through_reuse_and_compaction() {
    let mut shape_resources = ShapeResources::new();
    let cached_shape = CachedShapeHandle::new(
        &Shape::rect([(4.0, 4.0), (28.0, 28.0)]).with_stroke(StrokeGeometryOptions::new(4.0)),
        &mut shape_resources,
        Some(GeometryId(1)),
    )
    .unwrap();
    let fill = shape_instance(cached_shape.clone(), DrawMode::Fill, &mut shape_resources);
    let stroke = shape_instance(cached_shape, DrawMode::Stroke, &mut shape_resources);
    let mut resources = ShapeExecutionResources::new();
    for (id, shape) in [(1, &fill), (2, &stroke), (3, &stroke)] {
        insert_draw(&mut resources, id, shape);
        assert_draw_data(&resources, id, shape);
    }
    assert_ne!(
        resources.geometry_ranges[&identity(&fill)],
        resources.geometry_ranges[&identity(&stroke)],
    );
    resources.remove_draws(&[ShapeDrawId(1), ShapeDrawId(2)]);
    resources.compact_draw_buffers();
    assert!(!resources.geometry_ranges.contains_key(&identity(&fill)));
    assert_draw_data(&resources, 3, &stroke);
    insert_draw(&mut resources, 4, &fill);
    assert_draw_data(&resources, 3, &stroke);
    assert_draw_data(&resources, 4, &fill);
}

#[test]
fn tessellation_preserves_large_path_indices_in_boundaries_and_draw_buffers() {
    // Three indices per triangle produce an odd count beyond the 16-bit range.
    let triangle_count = 21_847;
    let mut path = Shape::builder();
    for triangle in 0..triangle_count {
        let top = triangle as f32 * 2.0;
        path = path
            .begin((0.0, top))
            .line_to((1.0, top))
            .line_to((0.0, top + 1.0))
            .close();
    }
    let mut shape_resources = ShapeResources::new();
    let shape = fill_instance(path.build(), None, &mut shape_resources);
    let vertex_count = triangle_count * 3;
    assert_eq!(
        shape
            .cached_shape
            .fill_tessellation
            .base_lod_tessellation
            .boundary_edges
            .len(),
        vertex_count
    );

    let mut resources = ShapeExecutionResources::new();
    insert_draw(&mut resources, 0, &shape);
    assert_draw_data(&resources, 0, &shape);
    assert_eq!(resources.vertices.len(), vertex_count);
    assert_eq!(resources.indices.len(), vertex_count);
    assert_eq!(
        *resources.indices.iter().max().unwrap() as usize,
        vertex_count - 1
    );
}

#[test]
fn removal_compacts_buffers_and_keeps_shared_geometry_until_its_last_draw() {
    let mut shape_resources = ShapeResources::new();
    let shared = fill_instance(
        Shape::rect([(1.0, 2.0), (10.0, 12.0)]),
        Some(GeometryId(1)),
        &mut shape_resources,
    );
    let unique = fill_instance(
        Shape::rect([(20.0, 3.0), (27.0, 9.0)]),
        Some(GeometryId(2)),
        &mut shape_resources,
    );
    let uncached = fill_instance(
        Shape::rect([(3.0, 5.0), (18.0, 21.0)]),
        None,
        &mut shape_resources,
    );
    let mut resources = ShapeExecutionResources::new();
    insert_draw(&mut resources, 1, &shared);
    insert_draw(&mut resources, 2, &unique);
    insert_draw(&mut resources, 3, &shared);
    insert_draw(&mut resources, 4, &uncached);
    let initial_vertex_count = resources.vertices.len();
    resources.remove_draws(&[ShapeDrawId(1)]);
    resources.compact_draw_buffers();
    assert_eq!(resources.vertices.len(), initial_vertex_count);
    for (id, shape) in [(2, &unique), (3, &shared), (4, &uncached)] {
        assert_draw_data(&resources, id, shape);
    }
    resources.remove_draws(&[ShapeDrawId(3)]);
    resources.compact_draw_buffers();
    assert!(!resources.geometry_ranges.contains_key(&identity(&shared)));
    assert_draw_data(&resources, 2, &unique);
    assert_draw_data(&resources, 4, &uncached);
    resources.remove_draws(&[ShapeDrawId(2)]);
    resources.compact_draw_buffers();
    assert_draw_data(&resources, 4, &uncached);
    let retained_vertex_count = resources.vertices.len();
    for _ in 0..20 {
        insert_draw(&mut resources, 1, &shared);
        insert_draw(&mut resources, 2, &unique);
        assert_draw_data(&resources, 1, &shared);
        assert_draw_data(&resources, 2, &unique);
        resources.remove_draws(&[ShapeDrawId(1)]);
        resources.compact_draw_buffers();
        assert_draw_data(&resources, 2, &unique);
        resources.remove_draws(&[ShapeDrawId(2)]);
        resources.compact_draw_buffers();
        assert_draw_data(&resources, 4, &uncached);
        assert_eq!(resources.vertices.len(), retained_vertex_count);
        assert_eq!(resources.instance_transforms.len(), 1);
        assert_eq!(resources.instance_colors.len(), 1);
        assert_eq!(resources.instance_metadata.len(), 1);
    }
    resources.remove_draws(&[ShapeDrawId(4)]);
    resources.remove_draws(&[ShapeDrawId(4)]);
    resources.compact_draw_buffers();
    assert!(resources.vertices.is_empty());
    assert!(resources.indices.is_empty());
    assert!(resources.geometry_ranges.is_empty());
    assert!(resources.instance_transforms.is_empty());
    assert!(resources.instance_colors.is_empty());
    assert!(resources.instance_metadata.is_empty());
}

#[test]
fn batch_removal_keeps_surviving_geometry_and_instances() {
    let mut shape_resources = ShapeResources::new();
    let shared = fill_instance(
        Shape::rect([(1.0, 2.0), (10.0, 12.0)]),
        Some(GeometryId(1)),
        &mut shape_resources,
    );
    let removed_shape = fill_instance(
        Shape::rect([(20.0, 3.0), (27.0, 9.0)]),
        Some(GeometryId(2)),
        &mut shape_resources,
    );
    let uncached = fill_instance(
        Shape::rounded_rect([(3.0, 5.0), (18.0, 21.0)], BorderRadii::new(3.0)),
        None,
        &mut shape_resources,
    );
    let empty = fill_instance(Shape::builder().build(), None, &mut shape_resources);
    let mut resources = ShapeExecutionResources::new();
    for (id, shape) in [
        (10, &removed_shape),
        (20, &shared),
        (30, &uncached),
        (40, &shared),
        (50, &uncached),
        (60, &removed_shape),
        (70, &shared),
        (80, &uncached),
        (90, &empty),
    ] {
        insert_draw(&mut resources, id, shape);
    }
    let capacities = (
        resources.vertices.capacity(),
        resources.indices.capacity(),
        resources.instance_transforms.capacity(),
        resources.instance_colors.capacity(),
        resources.instance_metadata.capacity(),
    );
    let removed_ids = [60, 30, 90, 10, 20, 30, usize::MAX].map(ShapeDrawId);
    resources.remove_draws(&removed_ids);
    resources.compact_draw_buffers();
    for id in removed_ids {
        assert!(!resources.draws.contains_key(&id.0));
    }
    for (index, (id, shape)) in [
        (40, &shared),
        (50, &uncached),
        (70, &shared),
        (80, &uncached),
    ]
    .into_iter()
    .enumerate()
    {
        assert_draw_data(&resources, id, shape);
        assert_eq!(
            resources.draws[&id]
                .geometry_buffer_location
                .unwrap()
                .instance_index,
            index
        );
    }
    assert!(!resources
        .geometry_ranges
        .contains_key(&identity(&removed_shape)));
    assert_eq!(
        resources.vertices.len(),
        shared.cached_shape.fill_vertex_buffers().vertices.len()
            + uncached.cached_shape.fill_vertex_buffers().vertices.len()
    );
    assert_eq!(
        resources.indices.len(),
        shared.cached_shape.fill_vertex_buffers().indices.len()
            + uncached.cached_shape.fill_vertex_buffers().indices.len()
    );
    assert_eq!(
        capacities,
        (
            resources.vertices.capacity(),
            resources.indices.capacity(),
            resources.instance_transforms.capacity(),
            resources.instance_colors.capacity(),
            resources.instance_metadata.capacity(),
        )
    );

    insert_draw(&mut resources, 10, &removed_shape);
    assert_draw_data(&resources, 10, &removed_shape);
    resources.remove_draws(&[70, 40, 50, 80, 10].map(ShapeDrawId));
    resources.compact_draw_buffers();
    assert!(resources.draws.is_empty());
    assert!(resources.vertices.is_empty());
    assert!(resources.indices.is_empty());
    assert!(resources.geometry_ranges.is_empty());
    assert!(resources.instance_transforms.is_empty());
    assert!(resources.instance_colors.is_empty());
    assert!(resources.instance_metadata.is_empty());
    resources.remove_draws(&[]);
    insert_draw(&mut resources, 20, &shared);
    assert_draw_data(&resources, 20, &shared);
}

#[test]
fn batch_replacement_compacts_overwritten_instances_and_preserves_shared_geometry() {
    let mut shape_resources = ShapeResources::new();
    let shared = fill_instance(
        Shape::rect([(1.0, 2.0), (10.0, 12.0)]),
        Some(GeometryId(1)),
        &mut shape_resources,
    );
    let replacement = fill_instance(
        Shape::rounded_rect([(20.0, 20.0), (40.0, 40.0)], BorderRadii::new(3.0)),
        Some(GeometryId(2)),
        &mut shape_resources,
    );
    let uncached = fill_instance(
        Shape::rect([(3.0, 5.0), (18.0, 21.0)]),
        None,
        &mut shape_resources,
    );
    let empty = fill_instance(Shape::builder().build(), None, &mut shape_resources);
    let mut resources = ShapeExecutionResources::new();
    insert_draw(&mut resources, 1, &shared);
    insert_draw(&mut resources, 2, &shared);
    insert_draw(&mut resources, 3, &uncached);
    for _ in 0..20 {
        insert_draw(&mut resources, 1, &uncached);
        insert_draw(&mut resources, 3, &replacement);
        insert_draw(&mut resources, 1, &replacement);
        assert!(resources.instance_transforms.len() > resources.draws.len());
        resources.compact_draw_buffers();
        assert_draw_data(&resources, 1, &replacement);
        assert_draw_data(&resources, 2, &shared);
        assert_draw_data(&resources, 3, &replacement);
        assert_eq!(resources.instance_transforms.len(), 3);
        assert_eq!(resources.instance_colors.len(), 3);
        assert_eq!(resources.instance_metadata.len(), 3);
        assert_eq!(
            resources.draws[&1]
                .geometry_buffer_location
                .unwrap()
                .geometry_range,
            resources.draws[&3]
                .geometry_buffer_location
                .unwrap()
                .geometry_range
        );
        assert_eq!(
            resources.vertices.len(),
            shared.cached_shape.fill_vertex_buffers().vertices.len()
                + replacement
                    .cached_shape
                    .fill_vertex_buffers()
                    .vertices
                    .len()
        );
        insert_draw(&mut resources, 1, &empty);
        resources.compact_draw_buffers();
        assert!(resources.draws[&1].geometry_buffer_location.is_none());
        assert_draw_data(&resources, 2, &shared);
        assert_draw_data(&resources, 3, &replacement);
        assert_eq!(resources.instance_transforms.len(), 2);
    }
    insert_draw(&mut resources, 2, &replacement);
    resources.compact_draw_buffers();
    assert!(!resources.geometry_ranges.contains_key(&identity(&shared)));
    assert_draw_data(&resources, 2, &replacement);
    assert_draw_data(&resources, 3, &replacement);
}
