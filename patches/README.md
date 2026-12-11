# Patched dependencies

Copies of third-party crates with a local fix, used through `[patch.crates-io]` in the workspace
`Cargo.toml` until the fix is in a release the program can use. Each keeps its own licence file;
the changed files say so at the top.

## winit-0.30.13

[winit](https://github.com/rust-windowing/winit) 0.30.13 as published on crates.io (Apache-2.0,
see `winit-0.30.13/LICENSE`), with the examples and tests left out and one change in
`src/platform_impl/macos/app_state.rs`.

**Why.** On macOS the program aborted when a file dialog was resized, or had a file dragged onto
it, while it was open (RustXMALab issue #1; upstream rust-windowing/winit#3992). The file dialogs
run a modal loop inside winit's event handler. Events for the main window that arrive meanwhile
are queued by winit for the run loop's default mode, but recent macOS runs that mode inside the
dialog's loop, so a queued event reached the handler while it was still in use, and winit
panicked where a panic cannot unwind.

**The change.** A queued event that runs while the handler is in use is kept, and the kept events
are handled in order as soon as the outer handler returns; the run loop is then woken so that
`AboutToWait` still comes last. This is the queued-event half of the upstream fix,
rust-windowing/winit#4796, backported to 0.30. The other half of that fix (wake-ups from an
event-loop proxy) is not needed in 0.30, where the proxy only wakes the run loop.

**Not covered.** A change of the screen's scale factor (moving the window to another display)
while a dialog is open could still reach the handler in the same way: winit queues that one
separately (`window_delegate.rs`, `handle_scale_factor_changed`) and needs its answer at once,
so it cannot simply be kept for later. The upstream fix leaves it too; it is rare.

**When to remove.** When eframe uses a winit release that contains the fix. Cargo then warns that
the patch "was not used in the crate graph"; delete the `[patch.crates-io]` entry and this folder.
