//! The offer to open a recovery copy ([`super::Dialog::Recover`]; not in XMALab 3, ledger U54,
//! U188): every copy found, when it was made and whether it is newer or older than the
//! dataset's file. "Open recovered version" opens the copy chosen, "Open saved version"
//! declines them all; copies of datasets never saved are each of another dataset, and "Do not
//! open it" declines the one chosen. What is declined is kept under another name
//! (`crate::saving::decline_recoveries`). Cancel decides nothing.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use super::{DialogResult, form};
use crate::icons::{Icon, Icons};
use crate::saving::{RecoveryCopy, old_recovery, recovery_path};

/// The copies offered, each with the line that describes it.
#[derive(Clone, Debug, Default)]
pub struct Offer {
    copies: Vec<RecoveryCopy>,
    lines: Vec<String>,
}

/// What was pressed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pressed {
    Open { recovered: bool },
    Choose(PathBuf),
    Cancel,
}

/// A file's time as it is shown: `2026-12-22 14:03`.
fn time_text(t: SystemTime) -> String {
    let t = xma_engine::SaveTime::of(t).date_created;
    t.get(..16).unwrap_or(&t).replace('T', " ")
}

/// "pig.recovery.xma: made 2026-12-22 14:03, newer than the dataset (2026-12-22 13:50)";
/// `saved` is when the dataset's file was written (`None`: there is none).
fn line(copy: &RecoveryCopy, saved: Option<SystemTime>) -> String {
    let name = copy.path.file_name().unwrap_or_default().to_string_lossy();
    let Some(made) = copy.modified else {
        return name.into_owned();
    };
    let age = match saved {
        Some(s) => {
            let than = match made.cmp(&s) {
                std::cmp::Ordering::Greater => "newer than",
                std::cmp::Ordering::Less => "older than",
                std::cmp::Ordering::Equal => "as old as",
            };
            format!(", {than} the dataset ({})", time_text(s))
        }
        None => String::new(),
    };
    format!("{name}: made {}{age}", time_text(made))
}

impl Offer {
    /// `copies` the newest first, `saved` as for [`line`].
    #[must_use]
    pub fn new(saved: Option<SystemTime>, copies: Vec<RecoveryCopy>) -> Self {
        Offer {
            lines: copies.iter().map(|c| line(c, saved)).collect(),
            copies,
        }
    }

    /// The answer: the copy chosen (`recovered`), or the saved version.
    #[must_use]
    pub fn answer(&self, project: &Path, recovery: &Path, recovered: bool) -> DialogResult {
        DialogResult::Recover {
            project: project.to_path_buf(),
            recovery: recovery.to_path_buf(),
            recovered,
            copies: self.copies.clone(),
        }
    }

    /// Draws the offer for `project` (empty: datasets never saved), `recovery` chosen. All but
    /// the buttons scrolls when it is higher than the window.
    pub(super) fn ui(
        &self,
        ui: &mut egui::Ui,
        icons: &Icons,
        project: &Path,
        recovery: &Path,
    ) -> Option<Pressed> {
        ui.set_max_width(form::message_width(ui));
        let untitled = project.as_os_str().is_empty();
        let several = self.lines.len() > 1;
        let n = self.lines.len();
        let head = match (untitled, several) {
            (true, true) => {
                format!("There are recovery copies of {n} datasets that were never saved:")
            }
            (true, false) => {
                "There is a recovery copy of a dataset that was never saved:".to_owned()
            }
            (false, true) => {
                format!("There are {n} recovery copies of {}:", project.display())
            }
            (false, false) => format!("There is a recovery copy of {}:", project.display()),
        };
        let decline = if untitled {
            "Do not open it"
        } else {
            "Open saved version"
        };
        let mut pressed = None;
        // At its full height from the first frame: the buttons under it do not move.
        let height = form::message_height(ui);
        egui::ScrollArea::vertical()
            .id_salt("xma_recovery_offer")
            .min_scrolled_height(height)
            .max_height(height)
            .show(ui, |ui| {
                form::message_row(ui, icons, Icon::Alert, &head);
                for (c, line) in self.copies.iter().zip(&self.lines) {
                    if !several {
                        ui.add(egui::Label::new(line).wrap());
                    } else if ui.radio(c.path == recovery, line).clicked() {
                        pressed = Some(Pressed::Choose(c.path.clone()));
                    }
                }
                ui.add_space(6.0);
                let text = explanation(untitled, several, decline, project, recovery);
                ui.add(egui::Label::new(text).wrap());
            });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("Cancel").clicked() {
                pressed = Some(Pressed::Cancel);
            }
            if ui.button(decline).clicked() {
                pressed = Some(Pressed::Open { recovered: false });
            }
            if ui.button("Open recovered version").clicked() {
                pressed = Some(Pressed::Open { recovered: true });
            }
        });
        pressed
    }
}

/// What each answer does, under the list of copies.
fn explanation(
    untitled: bool,
    several: bool,
    decline: &str,
    project: &Path,
    recovery: &Path,
) -> String {
    let folder = recovery.parent().unwrap_or(Path::new(""));
    // The declined copies' names, by the first name for a copy.
    let old = |n| {
        let first = recovery_path((!untitled).then_some(project), Some(folder));
        let old = first.map(|f| old_recovery(&f, n)).unwrap_or_default();
        old.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    };
    let (file, declined, them) = match (untitled, several) {
        (true, true) => ("a dataset file", "the chosen copy is", "it"),
        (true, false) => ("a dataset file", "the copy is", "it"),
        (false, true) => ("the dataset file", "all these copies are", "them"),
        (false, false) => ("the dataset file", "the copy is", "it"),
    };
    let next = if untitled && several {
        " The others are then offered."
    } else {
        ""
    };
    format!(
        "Open the recovered version? Its changes are not in {file} until you save it.\n\
         After \"{decline}\" {declined} kept in {} as {} (or {}, and so on); the program neither \
         offers nor removes {them} again.{next}\n\
         If the dataset is open in another window, a copy may be that window's.",
        folder.display(),
        old(1),
        old(2),
    )
}
