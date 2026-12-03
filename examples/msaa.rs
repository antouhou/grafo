//! Press Space to toggle 4x MSAA and compare straight, diagonal, and curved edges.

use futures::executor::block_on;
use grafo::{BorderRadii, Scene, Shape, SurfaceFormatConfig};
use grafo::{Color, ShapeDrawOptions};
use grafo::{SceneContext, Surface};
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

mod window_rendering;

struct App {
    window: Option<Arc<Window>>,
    scene: Option<Scene>,
    surface: Option<Surface>,
    msaa_enabled: bool,
}

impl Default for App {
    fn default() -> Self {
        Self {
            window: None,
            scene: None,
            surface: None,
            msaa_enabled: true,
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title("Press SPACE to toggle"))
                .unwrap(),
        );

        let window_size = window.inner_size();
        let scale_factor = window.scale_factor();
        let physical_size = (window_size.width, window_size.height);

        let msaa_samples = if self.msaa_enabled { 4 } else { 1 };

        let (context, surface) = block_on(SceneContext::try_new_with_surface(
            event_loop.owned_display_handle(),
            window.clone(),
            physical_size,
            true,
            false,
            SurfaceFormatConfig::AutoSdr,
        ))
        .expect("create window rendering context and surface");
        let scene = Scene::try_new(context, physical_size, scale_factor, msaa_samples)
            .expect("create scene");

        self.window = Some(window);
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
                self.msaa_enabled = !self.msaa_enabled;
                let new_samples = if self.msaa_enabled { 4 } else { 1 };
                scene.set_msaa_samples(new_samples);
                println!(
                    "MSAA: {} (sample count: {})",
                    if self.msaa_enabled { "ON" } else { "OFF" },
                    new_samples
                );
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                scene.clear();
                let background = Shape::rect([(0.0, 0.0), (800.0, 600.0)]);
                scene
                    .add_shape(
                        background,
                        None,
                        None,
                        ShapeDrawOptions::new().color(Color::BLACK),
                    )
                    .unwrap();

                // Diagonal edges make aliasing visible.
                let triangle = Shape::builder()
                    .begin((200.0, 80.0))
                    .line_to((80.0, 350.0))
                    .line_to((320.0, 350.0))
                    .close()
                    .build();
                scene
                    .add_shape(
                        triangle,
                        Some(0),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(0, 128, 255)),
                    )
                    .unwrap();

                // Curved edges show the effect of MSAA.
                let rounded_rect =
                    Shape::rounded_rect([(380.0, 100.0), (620.0, 330.0)], BorderRadii::new(30.0));
                scene
                    .add_shape(
                        rounded_rect,
                        Some(0),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(255, 100, 50)),
                    )
                    .unwrap();

                // A corner radius of half the width makes this square circular.
                let circle =
                    Shape::rounded_rect([(100.0, 270.0), (260.0, 430.0)], BorderRadii::new(80.0));
                scene
                    .add_shape(
                        circle,
                        Some(0),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(50, 200, 100)),
                    )
                    .unwrap();

                let small_rect = Shape::rect([(400.0, 280.0), (550.0, 420.0)]);
                scene
                    .add_shape(
                        small_rect,
                        None,
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(200, 200, 255)),
                    )
                    .unwrap();

                window_rendering::render(scene, surface, window, event_loop);
            }
            _ => {}
        }
    }
}

pub fn main() {
    env_logger::init();
    println!("MSAA Demo: Press SPACE to toggle MSAA on/off");
    let event_loop = EventLoop::new().expect("To create the event loop");

    let mut app = App::default();
    let _ = event_loop.run_app(&mut app);
}
