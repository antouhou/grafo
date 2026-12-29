# Grafo

[![Grafo crate](https://img.shields.io/crates/v/grafo.svg)](https://crates.io/crates/grafo)
[![Grafo documentation](https://docs.rs/grafo/badge.svg)](https://docs.rs/grafo)
[![Build and test](https://github.com/antouhou/grafo/actions/workflows/rust.yml/badge.svg?branch=main)](https://github.com/antouhou/grafo/actions)

Grafo is a GPU-accelerated vector graphics library for Rust.

## Features

* Path rendering with cached tessellation
* Hierarchical path clipping
* Per-instance 3D and perspective transforms
* Solid fills and linear, radial, and conic gradients
* Custom WGSL shader effects on shape masks, rendered content, and backdrops
* Pixel-area antialiasing, with optional MSAA

[Install Grafo from crates.io](https://crates.io/crates/grafo) or read the
[API documentation](https://docs.rs/grafo/).

## Getting started

Add the following to your `Cargo.toml`:

```toml
[dependencies]
grafo = "0.20"
winit = "0.30"
futures = "0.3"
env_logger = "0.11"
```

### Basic usage

Create a shape, set its fill and transform, then render it. For a complete window, run
`cargo run --example basic`. The same example appears in the [crate documentation](https://docs.rs/grafo/).

```rust
use grafo::{Color, GeometryKey, Shape, ShapeDrawOptions};

// Set the fill when queueing the shape.
let rect = Shape::rect([(0.0, 0.0), (200.0, 100.0)]);
let key = GeometryKey(1);
scene.load_geometry(rect, key).unwrap();
scene
    .add_shape(
        key,
        None,
        ShapeDrawOptions::new()
            .color(Color::rgb(0, 128, 255))
            .transform(grafo::TransformInstance::translation(100.0, 100.0)),
    )
    .unwrap();

// Call this on RedrawRequested in a winit event loop
scene.render(&mut surface).unwrap();
scene.clear();
```

`Scene` retains its contents between renders. `clear()` removes those contents while keeping
loaded shapes, textures, and effect definitions available for reuse.

### Render targets

Create a surface and scene from the same context:

```rust,no_run
use grafo::{Msaa, Scene, SceneContext, SurfaceOptions};

let (context, mut surface) = SceneContext::try_new_with_surface(
    event_loop.owned_display_handle(), platform_target, size, SurfaceOptions::default(),
).await?;
let mut scene = Scene::try_new(context, size, scale_factor, Msaa::Disabled)?;
scene.render(&mut surface)?;
```

Use `surface.resize(size)` to resize it and `surface.set_vsync(enabled)` to change vsync.
`render` borrows the target and uses its dimensions.

`SurfaceOptions` defaults to vsync enabled, opaque output, automatic SDR format selection,
and `HdrHeadroomConfig::None`.

To render without a window, create a context with `SceneContext::try_new()` and pass it to the scene.
`Pixmap` owns the output buffer and `PixmapMut` borrows a slice.

```rust
use grafo::{Msaa, Pixmap, PixmapFormat, PixmapLayout, PixmapMut, Scene, SceneContext};

let size = (640, 480);
let context = SceneContext::try_new().await?;
let mut scene = Scene::try_new(context, size, 1.0, Msaa::Disabled)?;
let mut image = Pixmap::new(size, PixmapFormat::Bgra8)?;
scene.render(&mut image)?;
let bytes = image.pixels();

let mut pixels = vec![0_u32; 640 * 480];
scene.render(PixmapMut::argb32(&mut pixels, size)?)?;

// RGBA rows with 32 bytes of padding.
let layout = PixmapLayout::new(size, PixmapFormat::Rgba8, 640 * 4 + 32);
let mut storage = vec![0; layout.byte_len()?];
let mut borrowed = PixmapMut::new(&mut storage, layout)?;
scene.render(&mut borrowed)?;
```

`Pixmap::resize` reuses buffer capacity when it can. A borrowed slice must fit its layout.
Rendering leaves row padding and trailing bytes untouched.

When rendering to memory, WGPU waits for readback. Errors leave the buffer unchanged.
Rendering to a surface submits and presents the frame.

After WGPU reports device loss, `scene.render()` returns `WgpuBackendError::DeviceLost`
for every scene sharing that context. Create a new `SceneContext`, recreate its surfaces
and scenes, and reload assets from application data. GPU failures can be reported after
a render call returns because surface rendering submits work asynchronously.

BGRA8 and RGBA8 store channels in that byte order. ARGB32 stores native-endian `0xAARRGGBB` words.
RGB is premultiplied in linear space, then encoded as sRGB. Alpha stays linear.

### Multiple independent windows

Additional windows can share a context's WGPU device, queue, and textures.

```rust,no_run
use futures::executor::block_on;
use grafo::{Msaa, Scene, SceneContext, Surface, SurfaceOptions};

let (context, first_surface) = block_on(SceneContext::try_new_with_surface(
    event_loop.owned_display_handle(), first_window, first_size, SurfaceOptions::default(),
))?;
let second_surface = Surface::new(
    &context, second_window, second_size, SurfaceOptions::default(),
)?;
let first_scene = Scene::try_new(context.clone(), first_size, first_scale_factor, Msaa::Disabled)?;
let second_scene = Scene::try_new(context, second_size, second_scale_factor, Msaa::Disabled)?;
```

Create a scene when you open a window and drop it when you close the window.
Draw calls added to one scene never appear in another scene's draw queue.

`load_geometry` stores a shape under `key` in the shared `SceneContext`. Any scene
using that context can queue the shape with `add_shape`. A successful load with
the same `key` replaces the entry, and `unload_geometry` removes it from the context.

Unloading preserves queued draws. Reloading the same key updates those draws
before each scene's next render.

`load_geometry` returns `SceneError::Tessellation` for a tessellation failure or
`SceneError::InvalidStrokeGeometry` for invalid stroke geometry. Loading a shape
without a stroke while a stroke draw still uses the key returns
`SceneError::MissingStrokeGeometry`. All three errors preserve any existing entry under `key`.

### Fill and stroke draws

`DrawMode::Fill` is the default. `DrawMode::Stroke` requires `Shape::with_stroke`.
Stroke draws must be leaf nodes. Queue the shape twice to draw both the fill and stroke.

```rust
use grafo::{Color, DrawMode, GeometryKey, Shape, ShapeDrawOptions, StrokeGeometryOptions};

let shape = Shape::rect([(10.0, 10.0), (110.0, 70.0)])
    .with_stroke(StrokeGeometryOptions::new(4.0));
let key = GeometryKey(42);
scene.load_geometry(shape, key).unwrap();
let fill = scene.add_shape(
    key,
    None,
    ShapeDrawOptions::new().color(Color::WHITE).clips_children(false),
).unwrap();
let stroke = scene.add_shape(
    key,
    Some(fill),
    ShapeDrawOptions::new()
        .draw_mode(DrawMode::Stroke)
        .color(Color::BLACK),
).unwrap();
```

### Shape hierarchy and overflow

Pass `None` as the parent to add an independent top-level node. Top-level
nodes draw in insertion order. To add a child, pass `Some(parent)` using the
`NodeId` of a filled shape or clipping rectangle. Stroke draws, text runs and
placed bundles cannot be parents. Use each ID only in the scene
that returned it. Removing a node or clearing the scene frees its ID for reuse.

By default, parents clip their children:

```rust
use grafo::{Color, GeometryKey, Shape, ShapeDrawOptions};

let parent = GeometryKey(1);
let child = GeometryKey(2);
scene.load_geometry(Shape::rect([(0.0, 0.0), (120.0, 80.0)]), parent).unwrap();
scene.load_geometry(Shape::rect([(80.0, 20.0), (160.0, 60.0)]), child).unwrap();

let clipping_parent_id = scene
    .add_shape(
        parent,
        None,
        ShapeDrawOptions::new().color(Color::rgb(220, 220, 220)),
    )
    .unwrap();

scene
    .add_shape(
        child,
        Some(clipping_parent_id),
        ShapeDrawOptions::new().color(Color::rgb(220, 80, 80)),
    )
    .unwrap();

// Let children render outside `overflow_parent_id`, while still respecting any ancestor clip.
let overflow_parent_id = scene
    .add_shape(
        parent,
        None,
        ShapeDrawOptions::new()
            .color(Color::rgb(220, 220, 220))
            .clips_children(false),
    )
    .unwrap();

scene
    .add_shape(
        child,
        Some(overflow_parent_id),
        ShapeDrawOptions::new().color(Color::rgb(220, 80, 80)),
    )
    .unwrap();
```

A clipping rectangle clips its children without drawing a visible shape.
Use `clips_children(false)` to let children extend past the rectangle while
keeping any ancestor clips.

```rust
use grafo::{ClipRectOptions, TransformInstance};

let bounds = [(0.0, 0.0), (120.0, 80.0)];
let clip = scene.add_clipping_rect(bounds, None, ClipRectOptions::new())?;

scene.replace_with_clipping_rect(
    clip,
    bounds,
    ClipRectOptions::new().transform(TransformInstance::translation(20.0, 0.0)),
)?;
```

## Examples

- `basic.rs` draws shapes using winit 0.30's `ApplicationHandler`.
- `transforms.rs` covers instance transforms, color, perspective, and hit-testing.
- `tiger` renders the Ghostscript tiger with scroll zoom, left-drag panning, and frame statistics.
  Run `cargo run --release --example tiger`. Space toggles clearing and requeueing all draw commands
  on every redraw; loaded geometry is reused in both modes. The default mode retains the scene
  and calls `render` on every redraw. Vsync is disabled.
  The tiger artwork is licensed under AGPL-3.0-or-later; see its
  [attribution and source](examples/assets/tiger.NOTICE) and [license](examples/assets/tiger.LICENSE).
- `benches/visual_regression.rs` benchmarks the visual regression scene with Criterion.

Run the visual-regression benchmark in release mode:

```sh
cargo bench --bench visual_regression
```

Run `cargo bench --bench path_coverage` to compare retained redraws, queue rebuilds,
moving paths, and paths whose outlines change. Each sample redraws the scene and
includes GPU readback.

The [examples](https://github.com/antouhou/grafo/tree/main/examples) directory includes
hierarchical clipping, texture layers, transforms, and shader effects.

### Background and foreground textures

Shapes composite up to two texture layers over the instance color using premultiplied alpha.

Set the layers with `ShapeDrawOptions::background_texture` and
`ShapeDrawOptions::foreground_texture`. Each accepts `ShapeTextureOptions`
with a texture ID, fit mode, and sampling method. Use `background_texture_id` and
`foreground_texture_id` to set just the IDs.

Composition from bottom to top:

`final = foreground + (background + color * (1 - background.a)) * (1 - foreground.a)`

API:

```rust
use grafo::{Color, GeometryKey, Shape, ShapeDrawOptions, TextureId};

// Use the same IDs passed to the texture manager when allocating the textures.
let background = TextureId(1);
let foreground = TextureId(2);
let panel = GeometryKey(1);
scene.load_geometry(Shape::rect([(0.0, 0.0), (300.0, 200.0)]), panel).unwrap();
scene
    .add_shape(
        panel,
        None,
        ShapeDrawOptions::new()
            .color(Color::rgb(40, 40, 40))
            .background_texture_id(background)
            .foreground_texture_id(foreground),
    )
    .unwrap();

// Transparent parts of the background texture reveal the white fill.
scene
    .add_shape(
        panel,
        None,
        ShapeDrawOptions::new()
            .color(Color::WHITE)
            .background_texture_id(background),
    )
    .unwrap();
```

See `examples/multi_texture.rs` for procedural background and foreground textures.

### Positioning shapes

Use per-shape transforms to position shapes. Common helpers:

- Translate: `TransformInstance::translation(tx, ty)`
- Scale: `TransformInstance::scale(sx, sy)`
- Rotate around Z: `TransformInstance::rotation_z_deg(deg)`
- Compose: `a.then(&b)` applies `a` first, then `b`.

Example:

```rust
use grafo::{GeometryKey, ShapeDrawOptions};

let key = GeometryKey(1);
scene.load_geometry(my_shape, key).unwrap();

let r = grafo::TransformInstance::rotation_z_deg(15.0);
let t = grafo::TransformInstance::translation(150.0, 80.0);
// Rotate first, then translate
scene
    .add_shape(
        key,
        None,
        ShapeDrawOptions::new().transform(r.then(&t)),
    )
    .unwrap();
```

## Documentation

[Documentation is available on docs.rs](https://docs.rs/grafo/).

## Contributing

Read [CONTRIBUTING.md](./CONTRIBUTING.md) for coding conventions and required checks.

## Authors

- [Anton Suprunchuk](https://github.com/antouhou). [Website](https://antouhou.com).

## License

This project is licensed under the MIT License - see the [LICENSE.md](./LICENSE.md) file for details
