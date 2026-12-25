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
use grafo::{Color, Shape, ShapeDrawOptions};

// Set the fill when queueing the shape.
let rect = Shape::rect([(0.0, 0.0), (200.0, 100.0)]);
scene
    .add_shape(
        rect,
        None,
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
use grafo::{Scene, SceneContext, SurfaceOptions};

let (context, mut surface) = SceneContext::try_new_with_surface(
    event_loop.owned_display_handle(), platform_target, size, SurfaceOptions::default(),
).await?;
let mut scene = Scene::try_new(context, size, scale_factor, 1)?;
scene.render(&mut surface)?;
```

Use `surface.resize(size)` to resize it and `surface.set_vsync(enabled)` to change vsync.
`render` borrows the target and uses its dimensions.

`SurfaceOptions` defaults to vsync enabled, opaque output, automatic SDR format selection,
and `HdrHeadroomConfig::None`.

To render without a window, create a context with `SceneContext::try_new()` and pass it to the scene.
`Pixmap` owns the output buffer and `PixmapMut` borrows a slice.

```rust
use grafo::{PixelFormat, PixelLayout, Pixmap, PixmapMut, Scene, SceneContext};

let size = (640, 480);
let context = SceneContext::try_new().await?;
let mut scene = Scene::try_new(context, size, 1.0, 1)?;
let mut image = Pixmap::new(size, PixelFormat::Bgra8)?;
scene.render(&mut image)?;
let bytes = image.pixels();

let mut pixels = vec![0_u32; 640 * 480];
scene.render(PixmapMut::argb32(&mut pixels, size)?)?;

// RGBA rows with 32 bytes of padding.
let layout = PixelLayout::new(size, PixelFormat::Rgba8, 640 * 4 + 32)?;
let mut storage = vec![0; layout.byte_len()];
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
use grafo::{Scene, SceneContext, Surface, SurfaceOptions};

let (context, first_surface) = block_on(SceneContext::try_new_with_surface(
    event_loop.owned_display_handle(), first_window, first_size, SurfaceOptions::default(),
))?;
let second_surface = Surface::new(
    &context, second_window, second_size, SurfaceOptions::default(),
)?;
let first_scene = Scene::try_new(context.clone(), first_size, first_scale_factor, 1)?;
let second_scene = Scene::try_new(context, second_size, second_scale_factor, 1)?;
```

Create a scene when you open a window and drop it when you close the window.
Draw calls added to one scene never appear in another scene's draw queue.

### Resource identifiers

Choose a `u64` value and wrap it in the type for the resource. For example,
`ShapeKey(42)` and `BundleKey(42)` can coexist in the same context. Use `GeometryId`
for tessellation reuse, `TextureId` for managed textures, and `EffectId` for effect definitions.

`load_shape` stores a shape under `cache_key` in the shared `SceneContext`. Any scene
using that context can queue the shape with `add_cached_shape`. A successful load with
the same `cache_key` replaces the entry, and `remove_shape` removes it from the context.

The optional `geometry_id` lets a scene reuse tessellation. Reuse an ID only when both
the fill and stroke geometry match. Pass `None` to skip reuse by ID.

`load_shape` returns `SceneError::Tessellation` for a tessellation failure or
`SceneError::InvalidStrokeGeometry` for invalid stroke geometry. Both errors preserve
any existing entry under `cache_key`.

### Fill and stroke draws

Attach stroke geometry to `Shape` before loading it. `DrawMode` selects which geometry
to draw, and the same color, gradient, texture, and effect APIs apply to either mode.
Queue the cached shape twice to draw both its interior and its stroke:

```rust
use grafo::{Color, DrawMode, Shape, ShapeDrawOptions, ShapeKey, StrokeGeometryOptions};

let shape = Shape::rect([(10.0, 10.0), (110.0, 70.0)])
    .with_stroke(StrokeGeometryOptions::new(4.0));
let key = ShapeKey(42);
scene.load_shape(shape, key, None).unwrap();
let fill = scene.add_cached_shape(
    key,
    None,
    ShapeDrawOptions::new().color(Color::WHITE).clips_children(false),
).unwrap();
let stroke = scene.add_cached_shape(
    key,
    Some(fill),
    ShapeDrawOptions::new()
        .draw_mode(DrawMode::Stroke)
        .color(Color::BLACK),
).unwrap();
```

`DrawMode::Fill` is the default. Stroke mode draws nothing if the shape has no stroke
mesh. Stroke draws must be leaf nodes. Inserting descendants beneath one returns
`SceneError::StrokeDrawMustBeLeaf`. Replacing text or a bundle with a stroke removes
its generated members. Replacement returns the same error if any children would remain.

### Shape hierarchy and overflow

Pass `None` as the parent to add an independent top-level node. Top-level
nodes draw in insertion order. To add a child, pass `Some(parent)` using the
`NodeId` returned when you added its parent. Use each ID only in the scene
that returned it. Removing a node or clearing the scene frees its ID for reuse.

By default, parents clip their children:

```rust
use grafo::{Color, Shape, ShapeDrawOptions};

let clipping_parent_id = scene
    .add_shape(
        Shape::rect([(0.0, 0.0), (120.0, 80.0)]),
        None,
        None,
        ShapeDrawOptions::new().color(Color::rgb(220, 220, 220)),
    )
    .unwrap();

scene
    .add_shape(
        Shape::rect([(80.0, 20.0), (160.0, 60.0)]),
        Some(clipping_parent_id),
        None,
        ShapeDrawOptions::new().color(Color::rgb(220, 80, 80)),
    )
    .unwrap();

// Let children render outside `overflow_parent_id`, while still respecting any ancestor clip.
let overflow_parent_id = scene
    .add_shape(
        Shape::rect([(0.0, 0.0), (120.0, 80.0)]),
        None,
        None,
        ShapeDrawOptions::new()
            .color(Color::rgb(220, 220, 220))
            .clips_children(false),
    )
    .unwrap();

scene
    .add_shape(
        Shape::rect([(80.0, 20.0), (160.0, 60.0)]),
        Some(overflow_parent_id),
        None,
        ShapeDrawOptions::new().color(Color::rgb(220, 80, 80)),
    )
    .unwrap();

// The same call works for ids returned by `add_clipping_rect`, so clip rectangles
// can also be used as non-clipping containers.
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
use grafo::{Color, Shape, ShapeDrawOptions, TextureId};

// Use the same IDs passed to the texture manager when allocating the textures.
let background = TextureId(1);
let foreground = TextureId(2);
scene
    .add_shape(
        Shape::rect([(0.0, 0.0), (300.0, 200.0)]),
        None,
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
        Shape::rect([(0.0, 0.0), (300.0, 200.0)]),
        None,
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
- Compose: `a.multiply(&b)` and `a.then(&b)` apply `a` first, then `b`.

Example:

```rust
use grafo::ShapeDrawOptions;

let r = grafo::TransformInstance::rotation_z_deg(15.0);
let t = grafo::TransformInstance::translation(150.0, 80.0);
// Rotate first, then translate
scene
    .add_shape(
        my_shape,
        None,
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
