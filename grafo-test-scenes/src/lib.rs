use grafo::{
    DrawCommandError, GeometryKey, NodeId, Scene, Shape, ShapeDrawOptions, WgpuBackendError,
};
use std::ops::{Deref, DerefMut};

pub mod blend_modes;
pub mod caption_font;
pub mod expectations;
pub mod scene;
pub mod shaders;

pub use blend_modes::{
    build_blend_modes_scene, BlendModesScene, BLEND_CANVAS_HEIGHT, BLEND_CANVAS_WIDTH,
};
pub use expectations::{check_pixels, PixelExpectation};
pub use scene::{
    build_bounded_targets_scene, build_main_scene, build_nested_targets_scene, CANVAS_HEIGHT,
    CANVAS_WIDTH,
};

// Tiles with one-off paths share a key allocator separate from explicitly loaded assets.
struct FixtureScene<'a> {
    scene: &'a mut Scene,
    next_key: u64,
}

impl Deref for FixtureScene<'_> {
    type Target = Scene;
    fn deref(&self) -> &Scene {
        self.scene
    }
}

impl DerefMut for FixtureScene<'_> {
    fn deref_mut(&mut self) -> &mut Scene {
        self.scene
    }
}

impl<'a> FixtureScene<'a> {
    fn new(scene: &'a mut Scene) -> Self {
        Self {
            scene,
            next_key: 1_000_000,
        }
    }

    fn add_test_shape(
        &mut self,
        shape: impl AsRef<Shape>,
        parent: Option<NodeId>,
        options: ShapeDrawOptions,
    ) -> Result<NodeId, DrawCommandError<WgpuBackendError>> {
        let key = GeometryKey(self.next_key);
        self.next_key += 1;
        self.scene.load_geometry(shape, key)?;
        self.scene.add_shape(key, parent, options)
    }

    fn replace_test_shape(
        &mut self,
        node: NodeId,
        shape: impl AsRef<Shape>,
        options: ShapeDrawOptions,
    ) -> Result<(), DrawCommandError<WgpuBackendError>> {
        let key = GeometryKey(self.next_key);
        self.next_key += 1;
        self.scene.load_geometry(shape, key)?;
        self.scene.replace_with_shape(node, key, options)
    }
}
