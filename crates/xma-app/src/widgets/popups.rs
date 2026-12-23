//! Whether a menu or a drop-down list was open when the frame began.
//!
//! egui closes an open popup when a mouse button pressed outside it is let go, and lets the
//! press through to whatever lies under the pointer. A view whose presses change the
//! project asks here, so that a press that only closes the popup does nothing else.
//!
//! What was open is noted before anything is drawn: the press and its release can come in
//! one frame, and a popup drawn before the view is closed by then. The note lives in the
//! context's memory, one per window, as egui's open popup does.
//!
//! Only a popup that was drawn counts. egui can hold one open that it never draws nor
//! closes: a row's menu asked for in the very frame in which the pointer leaves the window
//! has no place. It would otherwise take every press from then on.

use egui::{Context, Id};

fn note(ctx: &Context) -> Id {
    Id::unique(("xma popups: open at frame start", ctx.viewport_id()))
}

/// Called before anything is drawn in every frame of a window that holds an image view (the
/// main window and each floating panel).
pub fn begin_frame(ctx: &Context) {
    // A popup's layer carries the popup's id. (The memory must not be locked while asking
    // which is open.)
    let drawn = ctx.memory(|m| m.areas().visible_layer_ids());
    let open = drawn.iter().any(|l| egui::Popup::is_id_open(ctx, l.id));
    // The key first: it reads the context, which must not be locked then.
    let key = note(ctx);
    ctx.data_mut(|d| d.insert_temp(key, open));
}

/// Whether a menu or a list was open on screen in this window when the frame began.
#[must_use]
pub fn was_open(ctx: &Context) -> bool {
    let key = note(ctx);
    ctx.data(|d| d.get_temp(key)).unwrap_or(false)
}
