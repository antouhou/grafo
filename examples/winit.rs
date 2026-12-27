use futures::executor::block_on;
use grafo::core::color;
use grafo::{
    AlphaMode, BorderRadii, Msaa, Scene, Shape, SurfaceOptions, TextureId, TextureManager,
    TextureMipmaps, TexturePixels,
};
use grafo::{Color, ShapeDrawOptions};
use grafo::{SceneContext, Surface};
use image::ImageReader;
use std::sync::Arc;
use std::time::Instant;
use tracing::warn;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

mod window_rendering;

struct App {
    window: Option<Arc<Window>>,
    scene: Option<Scene>,
    surface: Option<Surface>,
    rust_logo_png_bytes: Vec<u8>,
    rust_logo_png_dimensions: (u32, u32),
    rust_logo_png_dimensions_f32: (f32, f32),
}

impl Default for App {
    fn default() -> Self {
        let rust_logo_png_bytes = include_bytes!("assets/rust-logo-256x256-blk.png");
        let rust_logo_png = ImageReader::new(std::io::Cursor::new(rust_logo_png_bytes))
            .with_guessed_format()
            .unwrap()
            .decode()
            .unwrap();
        let rust_logo_rgba = rust_logo_png.as_rgba8().unwrap();
        let rust_logo_png_dimensions = rust_logo_rgba.dimensions();
        let rust_logo_png_dimensions_f32 = (
            rust_logo_png_dimensions.0 as f32,
            rust_logo_png_dimensions.1 as f32,
        );
        let mut rust_logo_png_bytes = rust_logo_rgba.to_vec();
        color::premultiply_rgba8_srgb_inplace(&mut rust_logo_png_bytes);

        Self {
            window: None,
            scene: None,
            surface: None,
            rust_logo_png_bytes,
            rust_logo_png_dimensions,
            rust_logo_png_dimensions_f32,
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
        let scene = Scene::try_new(context, physical_size, scale_factor, Msaa::Disabled)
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
            WindowEvent::RedrawRequested => {
                scene.clear();
                let window_size = window.inner_size();

                let background = Shape::rect([
                    (0.0, 0.0),
                    (window_size.width as f32, window_size.height as f32),
                ]);
                let background_id = scene
                    .add_shape(
                        background,
                        None,
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(255, 255, 200)),
                    )
                    .unwrap();

                let red = Shape::rounded_rect([(0.0, 0.0), (200.0, 200.0)], BorderRadii::new(0.0));
                let red_id = scene
                    .add_shape(
                        red,
                        Some(background_id),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(255, 0, 0)),
                    )
                    .unwrap();

                let green =
                    Shape::rounded_rect([(0.0, 0.0), (200.0, 200.0)], BorderRadii::new(0.0));
                let green_id = scene
                    .add_shape(
                        green,
                        Some(red_id),
                        None,
                        ShapeDrawOptions::new()
                            .color(Color::rgb(0, 255, 0))
                            .transform(grafo::TransformInstance::translation(100.0, 100.0)),
                    )
                    .unwrap();

                let blue =
                    Shape::rounded_rect([(0.0, 0.0), (200.0, 200.0)], BorderRadii::new(10.0));
                let blue_id = scene
                    .add_shape(
                        blue,
                        Some(green_id),
                        None,
                        ShapeDrawOptions::new()
                            .color(Color::rgb(0, 0, 255))
                            .transform(grafo::TransformInstance::translation(150.0, 150.0)),
                    )
                    .unwrap();

                let yellow =
                    Shape::rounded_rect([(0.0, 0.0), (150.0, 150.0)], BorderRadii::new(0.0));
                scene
                    .add_shape(
                        yellow,
                        Some(green_id),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(255, 255, 0)),
                    )
                    .unwrap();

                let white = Shape::rounded_rect([(0.0, 0.0), (20.0, 20.0)], BorderRadii::new(0.0));
                scene
                    .add_shape(
                        white,
                        Some(red_id),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(255, 255, 255)),
                    )
                    .unwrap();

                let shape_that_doesnt_fit =
                    Shape::rounded_rect([(0.0, 0.0), (20.0, 20.0)], BorderRadii::new(0.0));
                scene
                    .add_shape(
                        shape_that_doesnt_fit,
                        Some(blue_id),
                        None,
                        ShapeDrawOptions::new(),
                    )
                    .unwrap();

                let texture_id = TextureId(1);
                scene
                    .texture_manager()
                    .allocate_texture(
                        texture_id,
                        self.rust_logo_png_dimensions,
                        TextureMipmaps::None,
                    )
                    .expect("allocate Rust logo texture");
                scene
                    .texture_manager()
                    .load_data_into_texture(
                        texture_id,
                        (0, 0),
                        TexturePixels::rgba8_srgb(
                            &self.rust_logo_png_bytes,
                            self.rust_logo_png_dimensions,
                            AlphaMode::PremultipliedInLinearSpace,
                        ),
                    )
                    .unwrap();
                let img_rect1 = Shape::rect([
                    (0.0, 0.0),
                    (
                        self.rust_logo_png_dimensions_f32.0,
                        self.rust_logo_png_dimensions_f32.1,
                    ),
                ]);
                let img_rect2 = img_rect1.clone();
                let img_rect3 = img_rect1.clone();

                scene
                    .add_shape(
                        img_rect1,
                        Some(red_id),
                        None,
                        ShapeDrawOptions::new()
                            .color(Color::rgb(255, 255, 255))
                            .background_texture_id(texture_id)
                            .transform(grafo::TransformInstance::translation(100.0, 100.0)),
                    )
                    .unwrap();
                scene
                    .add_shape(
                        img_rect2,
                        Some(background_id),
                        None,
                        ShapeDrawOptions::new()
                            .color(Color::rgb(255, 255, 255))
                            .background_texture_id(texture_id)
                            .transform(grafo::TransformInstance::translation(200.0, 200.0)),
                    )
                    .unwrap();
                scene
                    .add_shape(
                        img_rect3,
                        None,
                        None,
                        ShapeDrawOptions::new()
                            .color(Color::rgb(255, 255, 255))
                            .background_texture_id(texture_id)
                            .transform(grafo::TransformInstance::translation(400.0, 400.0)),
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
