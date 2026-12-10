# Coding style and best practices

## Structure of the project
The project consist of several modules that shouldn't mix responsibilities with each other:
- [`src/core`]: all basic math and geometry structures; If you need to use a math structure such as rect, color, color
conversion function, CPU representation of a tesellated vertex - look into core module. If you need to introduce a new
math/geometry structure, add it to the core. But first, make sure that the structure or helper are not yet present in
some shape or form in the core module.
- [`src/commands`]: the flat render stream and its operands, including shape and intermediate texture IDs.
- [`src/scene_state`]: CPU draw tree, tessellation and loaded-shape caches, and effect attachments.
- [`src/planner`]: borrows `SceneState` and yields commands via an iterator. Planning must not access backend resources.
- [`src/render_backend`]: backend and texture manager traits, shared by the coordinator and backend implementations. Owns the shared surface and pixmap render targets and depends only on core types and commands.
- [`src/wgpu_backend`]: WGPU resource uploads, GPU caches, command execution, surfaces, and readback. Backends borrow core data for resource preparation and never access the scene or planner.
- [`src/scene`]: public scene API and generic coordinator. All public API lives together in `src/scene/mod.rs`. Scene mutations go through `SceneState`; backend operations go through `RenderBackend`. Must not depend on a concrete backend.
- [`src/lib.rs`] and [`src/wgpu_scene.rs`]: public defaults and WGPU construction, assembling the coordinator, scene context and backend.

## Basic rules

- Use full, descriptive names for variables, functions, types, and modules. Do not abbreviate them. NEVER shorten the names, as it makes it extremely hard to read and review.
- Keep functions small, avoid deep nesting, and document behavior that a new contributor could miss. The new developer onboarding to the project should be able to easily grasp what the code does and why.
- Group all `use` imports at the top of the file.
- Do not define structs/enums/traits inside function bodies. Keep types at module/file scope unless there is a compelling, strictly local reason.
- Avoid `unwrap` except in tests or when failure is impossible, such as after checking `Option::is_some`. Use `?` to propagate errors or handle them where they occur. Log errors with `tracing::error!` or `tracing::warn!`. Reserve panics for critical, unrecoverable errors.
- When fixing a bug, write a failing regression test first, then fix the bug, and rerun the test.
- Put unit tests and their helpers in `foo/tests.rs`, alongside `foo/mod.rs`.
- Avoid dynamic dispatch wherever possible. Use generics and `impl Trait` instead of `Box<dyn Trait>`/`Arc<dyn Trait>`.
- All e2e tests must be as watertight as possible.
- Do not use global state whatsoever. It makes tests depend on shared state and execution order.
- Run `cargo test --workspace --all-features`.
- Run `cargo clippy --fix --all-features --tests -- -D warnings` and fix all warnings.
- Run `cargo fmt --all` to format the code after making changes.
- Avoid pyramids of doom and deep nesting, break down things into small, readable functions.
- Keep comments short. Explain behavior that the code does not make clear. Omit plans and thought processes.
- Use `thiserror` and derive `thiserror::Error` for error types.

## Project-specific guidelines

- Avoid heap allocations in the render loop. Reuse allocated storage where possible.
- Always run `tests/visual_regression.rs` to check for regressions.
- Cover every combination of a new feature with existing features in the visual regression tiles. Use the existing tiles as examples.
- For a rendering bug, add a tile covering the combination that caused it. Create a separate test only when a tile cannot cover the behavior.

## Test organization

- Do not put tests in the same file as implementation;
- Do not put test helpers next to implementation - put them into test file;
- Split modules into directories when they should contain tests: mod.rs for the implementation and tests.rs for tests;
- If the module doesn't need testing, do not create a directory for the module;
- Do not add tests that simply check setters or trivial functionality;
- Do not add tests for every tiny thing. Make sure that test is REALLY meaningful and REALLY covers a large piece of 
functionality.
- Do not add tests that require a GPU. That's because my CI doesn't have a GPU right now; There's only exception to this
rule: visual regression test scene. I run it manually to check that everything is fine.
- Visual test grid and visual tests are only for visual tests. Do not add assertions that can't be visually examined
into those tests.
- Do not add a new visual grid tile or a case for every little tiny fix and regression. This is a big regression
test, and is meant for visual examination that nothing has regressed.
- Validate main crate shaders and pipelines creation. Don't create new modules for new shaders and pipelines, put all 
- shader validation tests into the [`./src/wgpu_backend/tests/pipeline_compilation.rs`]. Keep in mind that this test should only validate that the shader compiles and that the pipeline is created. Do not test anything else in there.

## Performance
- After making changes that can affect performance, run [`./examples/ui_bench`]. You can read more about it in its 
[`./examples/ui_bench/README.md`]. This is for verification that nothing has regressed; Thus, avoid running it on targets with variable performance, such as laptops. Read bench's readme for more information.