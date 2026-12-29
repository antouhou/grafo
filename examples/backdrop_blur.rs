//! Blurs the colored shapes behind a translucent panel with a backdrop effect.
//! Uses the same two-pass Gaussian blur shader as the `gaussian_blur` example.

use futures::executor::block_on;
use grafo::{
    BackdropEffectConfig, BorderRadii, EffectArguments, EffectId, EffectInput, EffectInputSource,
    EffectPass, GeometryKey, Msaa, Scene, Shape, SurfaceOptions,
};
use grafo::{Color, ShapeDrawOptions};
use grafo::{SceneContext, Surface};
use grafo_test_scenes::shaders::{BlurParams, HORIZONTAL_BLUR_WGSL, VERTICAL_BLUR_WGSL};
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

mod window_rendering;

const BLUR_EFFECT: EffectId = EffectId(1);

#[derive(Default)]
struct App {
    window: Option<Arc<Window>>,
    scene: Option<Scene>,
    surface: Option<Surface>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title("Grafo backdrop blur"))
                .unwrap(),
        );

        let window_size = window.inner_size();
        let scale_factor = window.scale_factor();
        let physical_size = (window_size.width, window_size.height);

        let (context, surface) = block_on(SceneContext::try_new_with_surface(
            event_loop.owned_display_handle(),
            window.clone(),
            physical_size,
            SurfaceOptions::default(),
        ))
        .expect("create window rendering context and surface");
        let mut scene = Scene::try_new(context, physical_size, scale_factor, Msaa::Disabled)
            .expect("create scene");

        scene
            .load_effect(
                BLUR_EFFECT,
                &[
                    EffectPass {
                        source: HORIZONTAL_BLUR_WGSL,
                        inputs: &[EffectInput {
                            name: "image",
                            source: EffectInputSource::Backdrop,
                        }],
                    },
                    EffectPass {
                        source: VERTICAL_BLUR_WGSL,
                        inputs: &[EffectInput {
                            name: "image",
                            source: EffectInputSource::PassOutput(0),
                        }],
                    },
                ],
            )
            .expect("Failed to compile blur effect");

        self.window = Some(window);
        scene
            .load_geometry(Shape::rect([(20.0, 20.0), (780.0, 580.0)]), GeometryKey(1))
            .unwrap();
        scene
            .load_geometry(Shape::rect([(60.0, 80.0), (260.0, 260.0)]), GeometryKey(2))
            .unwrap();
        scene
            .load_geometry(
                Shape::rect([(180.0, 160.0), (420.0, 380.0)]),
                GeometryKey(3),
            )
            .unwrap();
        scene
            .load_geometry(
                Shape::rect([(340.0, 100.0), (560.0, 300.0)]),
                GeometryKey(4),
            )
            .unwrap();
        scene
            .load_geometry(
                Shape::rect([(100.0, 350.0), (700.0, 540.0)]),
                GeometryKey(5),
            )
            .unwrap();
        scene
            .load_geometry(
                Shape::rect([(120.0, 120.0), (520.0, 460.0)]),
                GeometryKey(6),
            )
            .unwrap();
        scene
            .load_geometry(
                Shape::rounded_rect([(240.0, 240.0), (600.0, 540.0)], BorderRadii::new(100.0)),
                GeometryKey(7),
            )
            .unwrap();
        scene
            .load_geometry(
                Shape::rect([(560.0, 200.0), (740.0, 400.0)]),
                GeometryKey(8),
            )
            .unwrap();

        self.scene = Some(scene);
        self.surface = Some(surface);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = &self.window else { return };
        let Some(scene) = &mut self.scene else {
            return;
        };
        let Some(surface) = &mut self.surface else {
            return;
        };

        if window_id != window.id() {
            return;
        }

        match event {
            WindowEvent::Occluded(false) => window.request_redraw(),
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(physical_size) => {
                let new_size = (physical_size.width, physical_size.height);
                surface.resize(new_size);
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                scene.clear();
                // Shapes behind the panel
                let bg_id = scene
                    .add_shape(
                        GeometryKey(1),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(245, 245, 250)),
                    )
                    .unwrap();

                // These rectangles remain visible through the blurred panel.
                scene
                    .add_shape(
                        GeometryKey(2),
                        Some(bg_id),
                        ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
                    )
                    .unwrap();

                scene
                    .add_shape(
                        GeometryKey(3),
                        Some(bg_id),
                        ShapeDrawOptions::new().color(Color::rgb(50, 160, 50)),
                    )
                    .unwrap();

                scene
                    .add_shape(
                        GeometryKey(4),
                        Some(bg_id),
                        ShapeDrawOptions::new().color(Color::rgb(50, 80, 220)),
                    )
                    .unwrap();

                scene
                    .add_shape(
                        GeometryKey(5),
                        Some(bg_id),
                        ShapeDrawOptions::new().color(Color::rgb(200, 180, 50)),
                    )
                    .unwrap();

                // The backdrop effect blurs the shapes already drawn behind this panel.
                let panel_id = scene
                    .add_shape(
                        GeometryKey(6),
                        None,
                        ShapeDrawOptions::new().color(Color::rgba(255, 255, 255, 100)),
                    )
                    .unwrap();

                // The panel clips this child.
                scene
                    .add_shape(
                        GeometryKey(7),
                        Some(panel_id),
                        ShapeDrawOptions::new().color(Color::rgba(200, 220, 255, 120)),
                    )
                    .unwrap();

                let blur_params = BlurParams::new(12.0);
                scene
                    .set_backdrop_effect(
                        panel_id,
                        EffectArguments::new(BLUR_EFFECT).params(bytemuck::bytes_of(&blur_params)),
                        BackdropEffectConfig::default().padding(blur_params.radius),
                    )
                    .expect("Failed to set backdrop effect");

                // A second, smaller frosted panel for comparison
                let panel2_id = scene
                    .add_shape(
                        GeometryKey(8),
                        None,
                        ShapeDrawOptions::new().color(Color::rgba(200, 220, 255, 120)),
                    )
                    .unwrap();

                let blur_params2 = BlurParams::new(20.0);
                scene
                    .set_backdrop_effect(
                        panel2_id,
                        EffectArguments::new(BLUR_EFFECT).params(bytemuck::bytes_of(&blur_params2)),
                        BackdropEffectConfig::default().padding(blur_params2.radius),
                    )
                    .expect("Failed to set backdrop effect");

                window_rendering::render(scene, surface, window, event_loop);
            }
            _ => {}
        }
    }
}

pub fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().expect("To create the event loop");

    let mut app = App::default();
    let _ = event_loop.run_app(&mut app);
}
