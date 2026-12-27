use euclid::{default::Transform3D, Angle};
use futures::executor::block_on;
use grafo::core::color;
use grafo::{
    Color, GeometryId, Msaa, Scene, SceneContext, Shape, ShapeDrawOptions, ShapeKey, Surface,
    SurfaceOptions, TextureId, TextureManager, TextureMipmaps, TransformInstance,
};
use lyon::algorithms::hit_test::hit_test_path;
use lyon::algorithms::math::point as algo_point;
use lyon::geom::point;
use lyon::path::FillRule;
use lyon::path::Path;
use std::sync::Arc;
use tracing::warn;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

mod window_rendering;

fn transform_instance_from_euclid(transform: Transform3D<f32>) -> TransformInstance {
    // Euclid's packed vectors become columns in the GPU's matrix convention.
    TransformInstance::from_cols(transform.to_arrays())
}

// Map a world point back to the shape's z=0 plane through the inverse homography.
// Return None for a nearly singular transform or a point with near-zero homogeneous w.
fn world_to_local_2d(transform: &Transform3D<f32>, world: (f32, f32)) -> Option<(f32, f32)> {
    // On the z=0 plane, GPU multiplication gives [px, py, pw]^T = H * [x, y, 1]^T:
    //   H = [[m11, m21, m41],
    //        [m12, m22, m42],
    //        [m14, m24, m44]].
    let adjugate = [
        [
            transform.m22 * transform.m44 - transform.m42 * transform.m24,
            transform.m41 * transform.m24 - transform.m21 * transform.m44,
            transform.m21 * transform.m42 - transform.m41 * transform.m22,
        ],
        [
            transform.m42 * transform.m14 - transform.m12 * transform.m44,
            transform.m11 * transform.m44 - transform.m41 * transform.m14,
            transform.m41 * transform.m12 - transform.m11 * transform.m42,
        ],
        [
            transform.m12 * transform.m24 - transform.m22 * transform.m14,
            transform.m21 * transform.m14 - transform.m11 * transform.m24,
            transform.m11 * transform.m22 - transform.m21 * transform.m12,
        ],
    ];
    let determinant = transform.m11 * adjugate[0][0]
        + transform.m21 * adjugate[1][0]
        + transform.m41 * adjugate[2][0];
    if determinant.abs() < 1e-6 {
        return None;
    }
    let inverse_determinant = 1.0 / determinant;
    let [local_x, local_y, local_w] = adjugate.map(|row| {
        let [x_coefficient, y_coefficient, offset] = row.map(|value| value * inverse_determinant);
        x_coefficient * world.0 + y_coefficient * world.1 + offset
    });
    if local_w.abs() < 1e-6 {
        return None;
    }
    Some((local_x / local_w, local_y / local_w))
}
const RED_SHAPE_CACHE_KEY: ShapeKey = ShapeKey(1);
const GREEN_SHAPE_CACHE_KEY: ShapeKey = ShapeKey(2);
const BLUE_SHAPE_CACHE_KEY: ShapeKey = ShapeKey(3);
const JELLY_SHAPE_CACHE_KEY: ShapeKey = ShapeKey(4);
const HEART_SHAPE_CACHE_KEY: ShapeKey = ShapeKey(5);
const PERSPECTIVE_SHAPE_CACHE_KEY: ShapeKey = ShapeKey(6);

fn build_rect_path(w: f32, h: f32) -> Path {
    let mut pb = Path::builder();
    pb.begin(point(0.0, 0.0));
    pb.line_to(point(w, 0.0));
    pb.line_to(point(w, h));
    pb.line_to(point(0.0, h));
    pb.close();
    pb.build()
}

fn build_heart_path() -> Path {
    // Symmetric about x=0, with its tip at y=92.
    let mut hb = Path::builder();
    hb.begin(point(0.0, 30.0));
    hb.cubic_bezier_to(point(0.0, 0.0), point(50.0, 0.0), point(50.0, 30.0));
    hb.cubic_bezier_to(point(50.0, 55.0), point(25.0, 77.0), point(0.0, 92.0));
    hb.cubic_bezier_to(point(-25.0, 77.0), point(-50.0, 55.0), point(-50.0, 30.0));
    hb.cubic_bezier_to(point(-50.0, 0.0), point(0.0, 0.0), point(0.0, 30.0));
    hb.close();
    hb.build()
}

fn build_perspective_demo_path() -> Path {
    // A trapezoid to suggest perspective.
    let mut pb = Path::builder();
    pb.begin(point(-60.0, 0.0));
    pb.line_to(point(60.0, 0.0));
    pb.line_to(point(100.0, 40.0));
    pb.line_to(point(-100.0, 40.0));
    pb.close();
    pb.build()
}

#[derive(Default)]
struct App {
    window: Option<Arc<Window>>,
    scene: Option<Scene>,
    surface: Option<Surface>,
    angle: f32,
    // Last mouse position in logical window coordinates.
    last_mouse_pos: Option<(f32, f32)>,
    // Orbit angles from mouse movement, in degrees.
    orbit_yaw_deg: f32,
    orbit_pitch_deg: f32,
    // Update yaw and pitch only while dragging.
    orbit_dragging: bool,
    orbit_last_mouse_pos: Option<(f32, f32)>,
    orbit_sensitivity: f32,  // degrees per logical pixel
    blue_perspective_d: f32, // perspective distance for blue shape
    blue_follow_mouse: bool,
    blue_pos: (f32, f32),  // top-left world position of the blue rectangle
    blue_size: (f32, f32), // local size of blue rect
    scale_factor: f64,
    // Shape paths in local coordinates.
    red_path: Path,
    green_path: Path,
    blue_path: Path,
    heart_path: Path,
    perspective_path: Path,
    // Base and hover colors
    red_color: (Color, Color),
    green_color: (Color, Color),
    blue_color: (Color, Color),
    heart_color: (Color, Color),
    jelly_path: Path,
    jelly_color: (Color, Color),
    rust_logo_png_dimensions: (u32, u32),
    rust_logo_png_bytes: Vec<u8>,
    rust_logo_texture_id: TextureId,
    perspective_color: (Color, Color),
}

// Keyboard controls in this example:
// - Left/Right arrows decrease/increase yaw around the blue shape
// - Up/Down arrows decrease/increase pitch around the blue shape
// - [ and ] decrease/increase the blue shape's perspective distance
// - F toggles whether the camera origin follows the mouse
// - R resets yaw and pitch to zero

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

        let rust_logo_png_bytes = include_bytes!("assets/rust-logo-256x256-blk.png");
        let rust_logo_png = image::ImageReader::new(std::io::Cursor::new(rust_logo_png_bytes))
            .with_guessed_format()
            .unwrap()
            .decode()
            .unwrap();
        let rust_logo_rgba = rust_logo_png.as_rgba8().unwrap();
        let rust_logo_png_dimensions = rust_logo_rgba.dimensions();
        let mut rust_logo_png_bytes = rust_logo_rgba.to_vec();
        // Premultiply to avoid fringes when minifying near transparent edges
        color::premultiply_rgba8_srgb_inplace(&mut rust_logo_png_bytes);
        let rust_logo_texture_id = TextureId(1);
        scene
            .texture_manager()
            .allocate_texture_with_data(
                rust_logo_texture_id,
                rust_logo_png_dimensions,
                TextureMipmaps::None,
                &rust_logo_png_bytes,
            )
            .expect("allocate Rust logo texture");

        self.red_path = build_rect_path(200.0, 100.0);
        self.green_path = build_rect_path(200.0, 100.0);
        self.blue_path = build_rect_path(self.blue_size.0, self.blue_size.1);
        self.jelly_path = build_rect_path(200.0, 100.0);
        self.heart_path = build_heart_path();
        self.perspective_path = build_perspective_demo_path();

        scene
            .load_shape(
                Shape::path(self.red_path.clone()),
                RED_SHAPE_CACHE_KEY,
                Some(GeometryId(RED_SHAPE_CACHE_KEY.0)),
            )
            .expect("tessellate red path");
        scene
            .load_shape(
                Shape::path(self.green_path.clone()),
                GREEN_SHAPE_CACHE_KEY,
                Some(GeometryId(GREEN_SHAPE_CACHE_KEY.0)),
            )
            .expect("tessellate green path");
        scene
            .load_shape(
                Shape::path(self.blue_path.clone()),
                BLUE_SHAPE_CACHE_KEY,
                Some(GeometryId(BLUE_SHAPE_CACHE_KEY.0)),
            )
            .expect("tessellate blue path");
        scene
            .load_shape(
                Shape::path(self.jelly_path.clone()),
                JELLY_SHAPE_CACHE_KEY,
                Some(GeometryId(JELLY_SHAPE_CACHE_KEY.0)),
            )
            .expect("tessellate jelly path");
        scene
            .load_shape(
                Shape::path(self.heart_path.clone()),
                HEART_SHAPE_CACHE_KEY,
                Some(GeometryId(HEART_SHAPE_CACHE_KEY.0)),
            )
            .expect("tessellate heart path");
        scene
            .load_shape(
                Shape::path(self.perspective_path.clone()),
                PERSPECTIVE_SHAPE_CACHE_KEY,
                Some(GeometryId(PERSPECTIVE_SHAPE_CACHE_KEY.0)),
            )
            .expect("tessellate perspective path");

        self.red_color = (Color::rgb(200, 60, 60), Color::rgb(255, 120, 120));
        self.green_color = (Color::rgb(60, 200, 60), Color::rgb(120, 255, 120));
        self.blue_color = (Color::rgb(60, 60, 200), Color::rgb(120, 120, 255));
        self.heart_color = (Color::rgb(220, 0, 90), Color::rgb(255, 80, 150));
        self.perspective_color = (Color::rgb(255, 180, 0), Color::rgb(255, 220, 120));

        self.scale_factor = scale_factor;
        self.rust_logo_png_dimensions = rust_logo_png_dimensions;
        self.rust_logo_png_bytes = rust_logo_png_bytes;
        self.rust_logo_texture_id = rust_logo_texture_id;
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
            WindowEvent::CursorMoved { position, .. } => {
                // Convert physical coords to logical to match the scene's logical space
                let (x, y) = (
                    position.x as f32 / self.scale_factor as f32,
                    position.y as f32 / self.scale_factor as f32,
                );
                self.last_mouse_pos = Some((x, y));
                // Only update orbit while dragging; use a separate last position to avoid
                // interfering with the perspective origin tracking.
                if self.orbit_dragging {
                    if let Some((px, py)) = self.orbit_last_mouse_pos {
                        let dx = x - px;
                        let dy = y - py;
                        let sens = self.orbit_sensitivity; // degrees per logical pixel
                        self.orbit_yaw_deg = (self.orbit_yaw_deg + dx * sens) % 360.0;
                        self.orbit_pitch_deg =
                            (self.orbit_pitch_deg + dy * sens).clamp(-80.0, 80.0);
                    }
                    self.orbit_last_mouse_pos = Some((x, y));
                }
                window.request_redraw();
            }
            WindowEvent::MouseInput {
                state,
                button: winit::event::MouseButton::Left,
                ..
            } => {
                match state {
                    winit::event::ElementState::Pressed => {
                        self.orbit_dragging = true;
                        // Start orbit deltas from current cursor pos if available
                        self.orbit_last_mouse_pos = self.last_mouse_pos;
                    }
                    winit::event::ElementState::Released => {
                        self.orbit_dragging = false;
                        self.orbit_last_mouse_pos = None;
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed {
                    let yaw_step = 3.0f32;
                    let pitch_step = 3.0f32;
                    let dist_step = 100.0f32;
                    let key = event.logical_key.clone();
                    match key {
                        Key::Named(NamedKey::ArrowLeft) => {
                            self.orbit_yaw_deg = (self.orbit_yaw_deg - yaw_step).rem_euclid(360.0);
                        }
                        Key::Named(NamedKey::ArrowRight) => {
                            self.orbit_yaw_deg = (self.orbit_yaw_deg + yaw_step).rem_euclid(360.0);
                        }
                        Key::Named(NamedKey::ArrowUp) => {
                            self.orbit_pitch_deg =
                                (self.orbit_pitch_deg - pitch_step).clamp(-80.0, 80.0);
                        }
                        Key::Named(NamedKey::ArrowDown) => {
                            self.orbit_pitch_deg =
                                (self.orbit_pitch_deg + pitch_step).clamp(-80.0, 80.0);
                        }
                        Key::Character(ch) if ch == "[" => {
                            self.blue_perspective_d =
                                (self.blue_perspective_d - dist_step).max(1.0);
                        }
                        Key::Character(ch) if ch == "]" => {
                            self.blue_perspective_d =
                                (self.blue_perspective_d + dist_step).max(1.0);
                        }
                        Key::Character(ch) if ch.eq_ignore_ascii_case("f") => {
                            self.blue_follow_mouse = !self.blue_follow_mouse;
                        }
                        Key::Character(ch) if ch.eq_ignore_ascii_case("r") => {
                            self.orbit_yaw_deg = 0.0;
                            self.orbit_pitch_deg = 0.0;
                        }
                        _ => {}
                    }
                    window.request_redraw();
                }
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                match scene.change_scale_factor(scale_factor) {
                    Ok(()) => self.scale_factor = scale_factor,
                    Err(error) => warn!(%error, scale_factor, "scale factor change rejected"),
                }
                window.request_redraw();
            }
            WindowEvent::Resized(physical_size) => {
                let new_size = (physical_size.width, physical_size.height);
                surface.resize(new_size);
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                scene.clear();
                // The scene uses logical canvas coordinates for the background
                let logical_w = window.inner_size().width as f32 / self.scale_factor as f32;
                let logical_h = window.inner_size().height as f32 / self.scale_factor as f32;
                let background = Shape::rect([(0.0, 0.0), (logical_w, logical_h)]);
                scene
                    .add_shape(
                        background,
                        None,
                        None,
                        ShapeDrawOptions::new().color(Color::BLACK),
                    )
                    .unwrap();

                let red_tx = Transform3D::rotation(0.0, 0.0, 1.0, Angle::degrees(45.0))
                    .then(&Transform3D::translation(100.0, 100.0, 0.0));
                let green_tx = Transform3D::scale(0.5, 0.5, 1.0)
                    .then(&Transform3D::translation(400.0, 100.0, 0.0));

                // Add mouse-driven yaw to the blue shape's base 45 degrees Y rotation. Mouse
                // movement also sets its X rotation and shifts the perspective origin
                let d = self.blue_perspective_d; // Larger distances weaken the perspective
                let blue_pos = self.blue_pos;
                let blue_size = self.blue_size;
                let blue_center_local = (blue_size.0 * 0.5, blue_size.1 * 0.5);
                let blue_center = (
                    blue_pos.0 + blue_size.0 * 0.5,
                    blue_pos.1 + blue_size.1 * 0.5,
                );
                let (origin_x_for_blue, origin_y_for_blue) = if self.blue_follow_mouse {
                    match self.last_mouse_pos {
                        Some((mx, my)) => (mx, my),
                        None => blue_center,
                    }
                } else {
                    blue_center
                };
                let blue_perspective =
                    Transform3D::translation(origin_x_for_blue, origin_y_for_blue, 0.0)
                        .then(&Transform3D::perspective(d))
                        .then(&Transform3D::translation(
                            -origin_x_for_blue,
                            -origin_y_for_blue,
                            0.0,
                        ));

                let yaw = 45.0 + self.orbit_yaw_deg;
                let pitch = self.orbit_pitch_deg;

                // Rotate around the shape's local center to simulate orbiting
                let blue_tx =
                    Transform3D::translation(-blue_center_local.0, -blue_center_local.1, 0.0)
                        .then(&Transform3D::rotation(0.0, 1.0, 0.0, Angle::degrees(yaw)))
                        .then(&Transform3D::rotation(1.0, 0.0, 0.0, Angle::degrees(pitch)))
                        .then(&Transform3D::translation(
                            blue_center_local.0,
                            blue_center_local.1,
                            0.0,
                        ))
                        .then(&Transform3D::translation(blue_pos.0, blue_pos.1, 0.0))
                        .then(&blue_perspective);

                // Map the mouse into local coordinates and test the filled path.
                let mouse = self.last_mouse_pos;
                let is_hover =
                    |path: &Path, tx: &Transform3D<f32>, mouse: Option<(f32, f32)>| -> bool {
                        let Some((mx, my)) = mouse else {
                            return false;
                        };
                        if let Some((lx, ly)) = world_to_local_2d(tx, (mx, my)) {
                            return hit_test_path(
                                &algo_point(lx, ly),
                                path.iter(),
                                FillRule::NonZero,
                                0.01,
                            );
                        }
                        false
                    };

                let red_hover = is_hover(&self.red_path, &red_tx, mouse);
                let green_hover = is_hover(&self.green_path, &green_tx, mouse);
                let blue_hover = is_hover(&self.blue_path, &blue_tx, mouse);
                // The rectangle squashes and rotates around its bottom edge
                let jelly_pos = (750.0, 120.0); // Approximate top-left world position
                let jelly_local_size = (200.0, 100.0);
                let jelly_pivot = (jelly_local_size.0 * 0.5, jelly_local_size.1); // bottom-center
                let s = (self.angle * 3.0).sin();
                let wobble_x = 1.0 + 0.14 * s;
                let wobble_y = 1.0 - 0.14 * s;
                let wobble_rot = 5.0 * (self.angle * 2.0).sin(); // degrees
                let jelly_tx = Transform3D::translation(-jelly_pivot.0, -jelly_pivot.1, 0.0)
                    .then(&Transform3D::scale(wobble_x, wobble_y, 1.0))
                    .then(&Transform3D::rotation(
                        0.0,
                        0.0,
                        1.0,
                        Angle::degrees(wobble_rot),
                    ))
                    .then(&Transform3D::translation(jelly_pivot.0, jelly_pivot.1, 0.0))
                    .then(&Transform3D::translation(jelly_pos.0, jelly_pos.1, 0.0));
                let jelly_hover = is_hover(&self.jelly_path, &jelly_tx, mouse);
                let heart_tx = Transform3D::scale(1.8, 1.8, 1.0)
                    .then(&Transform3D::rotation(0.0, 0.0, 1.0, Angle::degrees(-20.0)))
                    .then(&Transform3D::translation(450.0, 300.0, 0.0));
                let heart_hover = is_hover(&self.heart_path, &heart_tx, mouse);
                // Perspective comes from the matrix row that changes homogeneous w
                // Start with a tilt around X and some translation in Z, plus tiny perspective.
                let persp = Transform3D::perspective(600.0);
                let tilt = Transform3D::rotation(1.0, 0.0, 0.0, Angle::degrees(60.0));
                let model = tilt.then(&Transform3D::translation(0.0, 0.0, 200.0));
                let perspective_tx = model
                    .then(&Transform3D::translation(500.0, 420.0, 0.0))
                    .then(&persp);
                let perspective_hover = is_hover(&self.perspective_path, &perspective_tx, mouse);

                scene
                    .add_cached_shape(
                        RED_SHAPE_CACHE_KEY,
                        None,
                        ShapeDrawOptions::new()
                            .color(if red_hover {
                                self.red_color.1
                            } else {
                                self.red_color.0
                            })
                            .transform(transform_instance_from_euclid(red_tx)),
                    )
                    .unwrap();
                scene
                    .add_cached_shape(
                        GREEN_SHAPE_CACHE_KEY,
                        None,
                        ShapeDrawOptions::new()
                            .color(if green_hover {
                                self.green_color.1
                            } else {
                                self.green_color.0
                            })
                            .transform(transform_instance_from_euclid(green_tx)),
                    )
                    .unwrap();
                scene
                    .add_cached_shape(
                        BLUE_SHAPE_CACHE_KEY,
                        None,
                        ShapeDrawOptions::new()
                            .color(if blue_hover {
                                self.blue_color.1
                            } else {
                                self.blue_color.0
                            })
                            .background_texture_id(self.rust_logo_texture_id)
                            .transform(transform_instance_from_euclid(blue_tx)),
                    )
                    .unwrap();
                scene
                    .add_cached_shape(
                        JELLY_SHAPE_CACHE_KEY,
                        None,
                        ShapeDrawOptions::new()
                            .color(if jelly_hover {
                                self.jelly_color.1
                            } else {
                                self.jelly_color.0
                            })
                            .transform(transform_instance_from_euclid(jelly_tx)),
                    )
                    .unwrap();
                scene
                    .add_cached_shape(
                        HEART_SHAPE_CACHE_KEY,
                        None,
                        ShapeDrawOptions::new()
                            .color(if heart_hover {
                                self.heart_color.1
                            } else {
                                self.heart_color.0
                            })
                            .transform(transform_instance_from_euclid(heart_tx)),
                    )
                    .unwrap();
                scene
                    .add_cached_shape(
                        PERSPECTIVE_SHAPE_CACHE_KEY,
                        None,
                        ShapeDrawOptions::new()
                            .color(if perspective_hover {
                                self.perspective_color.1
                            } else {
                                self.perspective_color.0
                            })
                            .transform(transform_instance_from_euclid(perspective_tx)),
                    )
                    .unwrap();

                self.angle = (self.angle + 0.02) % (std::f32::consts::TAU);

                if window_rendering::render(scene, surface, window, event_loop)
                    == window_rendering::RenderResult::Presented
                {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

pub fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().expect("To create the event loop");

    let mut app = App {
        window: None,
        scene: None,
        surface: None,
        angle: 0.0,
        last_mouse_pos: None,
        orbit_yaw_deg: 0.0,
        orbit_pitch_deg: 0.0,
        orbit_dragging: false,
        orbit_last_mouse_pos: None,
        orbit_sensitivity: 0.08,
        blue_perspective_d: 2000.0,
        blue_follow_mouse: true,
        blue_pos: (100.0, 300.0),
        blue_size: (200.0, 100.0),
        scale_factor: 1.0,
        red_path: Path::new(),
        green_path: Path::new(),
        blue_path: Path::new(),
        heart_path: Path::new(),
        perspective_path: Path::new(),
        red_color: (Color::rgb(200, 60, 60), Color::rgb(255, 120, 120)),
        green_color: (Color::rgb(60, 200, 60), Color::rgb(120, 255, 120)),
        blue_color: (Color::rgb(60, 60, 200), Color::rgb(120, 120, 255)),
        heart_color: (Color::rgb(220, 0, 90), Color::rgb(255, 80, 150)),
        jelly_path: Path::new(),
        jelly_color: (Color::rgb(90, 200, 255), Color::rgb(140, 235, 255)),
        perspective_color: (Color::rgb(255, 180, 0), Color::rgb(255, 220, 120)),
        rust_logo_png_dimensions: (0, 0),
        rust_logo_png_bytes: Vec::new(),
        rust_logo_texture_id: TextureId(0),
    };
    let _ = event_loop.run_app(&mut app);
}
