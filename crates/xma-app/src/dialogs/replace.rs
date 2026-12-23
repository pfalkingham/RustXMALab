//! The questions before a file is replaced (not in XMALab 3): a name the program completed
//! with an extension after the system's dialog had asked about the name as typed (ledger
//! U186), files an export into a folder would replace (also U186; "Denoise Images" and
//! Undistort sequence too), and a project's file that changed on disk since this window
//! opened or saved it (U187). Cancel, the safe answer,
//! writes nothing and drops what waited for the save.

use std::path::Path;

use super::form;
use crate::icons::{Icon, Icons};

/// The title of [`super::Dialog::Replace`].
pub const REPLACE_TITLE: &str = "Replace existing files?";
/// The title of [`super::Dialog::ChangedOnDisk`].
pub const CHANGED_TITLE: &str = "The dataset file has changed";

fn name_and_folder(path: &Path) -> (String, String) {
    (
        path.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        path.parent()
            .map_or_else(String::new, |d| d.display().to_string()),
    )
}

/// The question about one file.
#[must_use]
pub fn file_text(path: &Path) -> String {
    let (name, dir) = name_and_folder(path);
    format!("{name} already exists in {dir}.\nReplace it?")
}

/// The question about the files of an export into a folder, `place`.
#[must_use]
pub fn files_text(count: usize, place: &str) -> String {
    let (files, them) = if count == 1 {
        ("1 file", "it")
    } else {
        (&*format!("{count} files"), "them")
    };
    format!("{files} in {place} will be replaced.\nReplace {them}?")
}

/// Draws the question about a changed project file: `Some(true)` to replace it,
/// `Some(false)` to save under another name; the outer `Some(None)` is Cancel.
pub(super) fn changed_ui(ui: &mut egui::Ui, icons: &Icons, path: &Path) -> Option<Option<bool>> {
    let (name, dir) = name_and_folder(path);
    form::message_row(
        ui,
        icons,
        Icon::Alert,
        &format!(
            "{name} in {dir} has changed since this window opened or last saved it: another \
             window, person or program has written it.\nSaving here would replace that version."
        ),
    );
    let mut pressed = None;
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        if ui.button("Cancel").clicked() {
            pressed = Some(None);
        }
        if ui.button("Save under another name...").clicked() {
            pressed = Some(Some(false));
        }
        if ui.button("Replace it").clicked() {
            pressed = Some(Some(true));
        }
    });
    pressed
}
