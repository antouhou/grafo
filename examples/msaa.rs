//! Press Space to cycle through supported MSAA modes and compare straight, diagonal, and curved edges.

use futures::executor::block_on;
use grafo::{BorderRadii, GeometryKey, Msaa, Scene, Shape, SurfaceOptions};
use grafo::{Color, ShapeDrawOptions};
use grafo::{SceneContext, Surface};
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

mod window_rendering;

#[derive(Default)]
struct App {
    window: Option<Arc<Window>>,
    scene: Option<Scene>,
    surface: Option<Surface>,
    modes: Vec<Msaa>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title("Press SPACE to cycle MSAA"))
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
        self.modes = context.supported_msaa_modes().to_vec();
        let mut scene = Scene::try_new(context, physical_size, scale_factor, self.modes[0])
            .expect("create scene");

        self.window = Some(window);
        scene
            .load_geometry(Shape::rect([(0.0, 0.0), (800.0, 600.0)]), GeometryKey(1))
            .unwrap();
        scene
            .load_geometry(
                Shape::builder()
                    .begin((200.0, 80.0))
                    .line_to((80.0, 350.0))
                    .line_to((320.0, 350.0))
                    .close()
                    .build(),
                GeometryKey(2),
            )
            .unwrap();
        scene
            .load_geometry(
                Shape::rounded_rect([(380.0, 100.0), (620.0, 330.0)], BorderRadii::new(30.0)),
                GeometryKey(3),
            )
            .unwrap();
        scene
            .load_geometry(
                Shape::rounded_rect([(100.0, 270.0), (260.0, 430.0)], BorderRadii::new(80.0)),
                GeometryKey(4),
            )
            .unwrap();
        scene
            .load_geometry(
                Shape::rect([(400.0, 280.0), (550.0, 420.0)]),
                GeometryKey(5),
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
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key: Key::Named(NamedKey::Space),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => {
                self.modes.rotate_left(1);
                scene
                    .set_msaa(self.modes[0])
                    .expect("select supported MSAA mode");
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                scene.clear();
                scene
                    .add_shape(
                        GeometryKey(1),
                        None,
                        ShapeDrawOptions::new().color(Color::BLACK),
                    )
                    .unwrap();

                // Diagonal edges make aliasing visible.
                scene
                    .add_shape(
                        GeometryKey(2),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(0, 128, 255)),
                    )
                    .unwrap();

                // Curved edges show the effect of MSAA.
                scene
                    .add_shape(
                        GeometryKey(3),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(255, 100, 50)),
                    )
                    .unwrap();

                // A corner radius of half the width makes this square circular.
                scene
                    .add_shape(
                        GeometryKey(4),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(50, 200, 100)),
                    )
                    .unwrap();

                scene
                    .add_shape(
                        GeometryKey(5),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(200, 200, 255)),
                    )
                    .unwrap();

                window_rendering::render(scene, surface, window, event_loop);
                window.set_title(&format!(
                    "MSAA requested {:?}, effective {:?} (Space to cycle)",
                    scene.requested_msaa(),
                    scene.effective_msaa()
                ));
            }
            _ => {}
        }
    }
}

pub fn main() {
    env_logger::init();
    println!("MSAA Demo: Press SPACE to cycle MSAA");
    let event_loop = EventLoop::new().expect("To create the event loop");

    let mut app = App::default();
    let _ = event_loop.run_app(&mut app);
}
