//! Composites a background texture and a foreground texture on one shape.
//! Run with `cargo run --example multi_texture`.

use grafo::{
    AlphaMode, Color, GeometryKey, Msaa, Scene, Shape, ShapeDrawOptions, SurfaceOptions, TextureId,
    TextureManager, TextureMipmaps, TexturePixels, TextureStorageFormat,
};
use grafo::{SceneContext, Surface};
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::Window;

mod window_rendering;

struct App {
    window: Option<Arc<Window>>,
    scene: Option<Scene>,
    surface: Option<Surface>,
    bg_tex_id: TextureId,
    fg_tex_id: TextureId,
}

impl Default for App {
    fn default() -> Self {
        Self {
            window: None,
            scene: None,
            surface: None,
            bg_tex_id: TextureId(100),
            fg_tex_id: TextureId(101),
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
        let physical_size = (800, 600);
        let scale_factor = 1.0;
        let (context, surface) = futures::executor::block_on(SceneContext::try_new_with_surface(
            event_loop.owned_display_handle(),
            window.clone(),
            physical_size,
            SurfaceOptions::default(),
        ))
        .expect("create window rendering context and surface");
        let mut scene = Scene::try_new(context, physical_size, scale_factor, Msaa::Disabled)
            .expect("create scene");

        // Layer a circle mask over a checkerboard.
        let tex_mgr = scene.texture_manager();

        let w = 256u32;
        let h = 256u32;
        // Opaque checkerboard background.
        let mut bg = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let checker = ((x / 32) + (y / 32)) % 2 == 0;
                let c = if checker { 60 } else { 180 };
                bg[idx] = c;
                bg[idx + 1] = c;
                bg[idx + 2] = c;
                bg[idx + 3] = 255;
            }
        }
        tex_mgr
            .allocate_texture_with_pixels(
                self.bg_tex_id,
                TextureStorageFormat::Rgba8Srgb,
                TextureMipmaps::None,
                TexturePixels::rgba8_srgb(&bg, (w, h), AlphaMode::Opaque),
            )
            .expect("allocate checkerboard texture");

        // White circle with a soft edge on a transparent foreground.
        let mut fg = vec![0u8; (w * h * 4) as usize];
        let cx = w as f32 / 2.0;
        let cy = h as f32 / 2.0;
        let r = w.min(h) as f32 * 0.4;
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let d = (dx * dx + dy * dy).sqrt();
                if d <= r {
                    let a = ((r - d) / r).clamp(0.0, 1.0);
                    let alpha = (a * 255.0) as u8;
                    fg[idx] = 255;
                    fg[idx + 1] = 255;
                    fg[idx + 2] = 255;
                    fg[idx + 3] = alpha;
                }
            }
        }
        tex_mgr
            .allocate_texture_with_pixels(
                self.fg_tex_id,
                TextureStorageFormat::Rgba8Srgb,
                TextureMipmaps::None,
                TexturePixels::rgba8_srgb(&fg, (w, h), AlphaMode::Straight),
            )
            .expect("allocate circle texture");

        scene
            .load_geometry(
                Shape::rect([(100.0, 100.0), (500.0, 400.0)]),
                GeometryKey(1),
            )
            .unwrap();
        scene
            .add_shape(
                GeometryKey(1),
                None,
                ShapeDrawOptions::new()
                    .color(Color::rgb(200, 200, 200))
                    .background_texture_id(self.bg_tex_id)
                    .foreground_texture_id(self.fg_tex_id),
            )
            .unwrap();
        self.window = Some(window);
        self.scene = Some(scene);
        self.surface = Some(surface);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        let (Some(window), Some(scene), Some(surface)) =
            (&self.window, &mut self.scene, &mut self.surface)
        else {
            return;
        };

        match event {
            WindowEvent::Occluded(false) => window.request_redraw(),
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(physical_size) => {
                surface.resize((physical_size.width, physical_size.height));
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                // The draw queue is populated once in `resumed` and persists across frames.
                window_rendering::render(scene, surface, window, event_loop);
            }
            _ => {}
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().unwrap();
    let mut app = App::default();
    event_loop.run_app(&mut app).unwrap();
}
