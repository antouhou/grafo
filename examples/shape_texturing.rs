use futures::executor::block_on;
use grafo::{
    AlphaMode, BorderRadii, GeometryKey, Msaa, Scene, Shape, SurfaceOptions, TextureId,
    TextureManager, TextureMipmaps, TexturePixels, TextureStorageFormat, TransformInstance,
};
use grafo::{Color, ShapeDrawOptions};
use grafo::{SceneContext, Surface};
use image::{ImageReader, RgbaImage};
use std::sync::Arc;
use std::time::Instant;
use tracing::warn;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

mod window_rendering;

const RUST_LOGO_TEXTURE_ID: TextureId = TextureId(100);

struct App {
    window: Option<Arc<Window>>,
    scene: Option<Scene>,
    surface: Option<Surface>,
    rust_logo: RgbaImage,
}

impl Default for App {
    fn default() -> Self {
        let rust_logo_png_bytes = include_bytes!("assets/rust-logo-256x256-blk.png");
        let rust_logo = ImageReader::new(std::io::Cursor::new(rust_logo_png_bytes))
            .with_guessed_format()
            .unwrap()
            .decode()
            .unwrap()
            .into_rgba8();

        Self {
            window: None,
            scene: None,
            surface: None,
            rust_logo,
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes())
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
            .load_geometry(Shape::rect([(0.0, 0.0), (1.0, 1.0)]), GeometryKey(1))
            .unwrap();
        scene
            .texture_manager()
            .allocate_texture_with_pixels(
                RUST_LOGO_TEXTURE_ID,
                TextureStorageFormat::Rgba8Srgb,
                TextureMipmaps::None,
                TexturePixels::rgba8_srgb(
                    &self.rust_logo,
                    self.rust_logo.dimensions(),
                    AlphaMode::Straight,
                ),
            )
            .expect("allocate Rust logo texture");

        self.window = Some(window);
        scene
            .load_geometry(
                Shape::rounded_rect([(0.0, 0.0), (300.0, 300.0)], BorderRadii::new(20.0)),
                GeometryKey(2),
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
                let window_size = window.inner_size();

                // Background
                let background_id = scene
                    .add_shape(
                        GeometryKey(1),
                        None,
                        ShapeDrawOptions::new()
                            .color(Color::rgb(30, 30, 30))
                            .transform(TransformInstance::scale(
                                window_size.width as f32,
                                window_size.height as f32,
                            )),
                    )
                    .unwrap();

                // A white rounded rect that we will texture
                scene
                    .add_shape(
                        GeometryKey(2),
                        Some(background_id),
                        ShapeDrawOptions::new()
                            .color(Color::rgb(255, 255, 255))
                            .background_texture_id(RUST_LOGO_TEXTURE_ID)
                            .transform(grafo::TransformInstance::translation(100.0, 100.0)),
                    )
                    .unwrap();

                let timer = Instant::now();
                window_rendering::render(scene, surface, window, event_loop);
                println!("Render time: {:?}", timer.elapsed());
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                if let Err(error) = scene.change_scale_factor(scale_factor) {
                    warn!(%error, scale_factor, "scale factor change rejected");
                }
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
