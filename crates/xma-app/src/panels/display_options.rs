//! The Display Options panel.
//!
//! Ported from `DisplayOptionsDockWidget.ui` and ui/DisplayOptionsDockWidget.cpp
//! (ui-map.md, "DisplayOptionsDockWidget"). One group box, "Drawing", with a grid of eight
//! check boxes, a tool button and the filter's strength (not in XMALab), each bound to the per-machine setting it reads and writes
//! (the [`UiSettings`](crate::settings::UiSettings) keys are the C++ names):
//!
//! | Control | Label | Setting |
//! |---|---|---|
//! | `checkBoxHide` | Hide all | `TrialDrawHideAll` (through [`Action::ToggleHideAll`], the H key) |
//! | `checkBoxMarkers` | Marker cross | `TrialDrawMarkers` |
//! | `checkBoxMarkerIds` | Marker Ids | `TrialDrawMarkerIds` |
//! | `checkBoxEpipolar` | Epipolar line | `TrialDrawEpipolar` |
//! | `checkBoxRigidBodyConstellation` | Rigid body constellations | `TrialDrawRigidBodyConstellation` |
//! | `checkBoxRigidBodyMeshmodels` | Meshmodels | `TrialDrawRigidBodyMeshmodels` |
//! | `checkBox_DrawFiltered` | Use filtered transformations | `TrialDrawFiltered` |
//! | `checkBox_VisualFilter` | filter images | `VisualFilterEnabled` |
//! | `toolButton_VisualFilter` | (settings icon) | opens the Visual Filter dialog |
//! | (new) slider and number box | Strength | `VisualFilterStrength`, 0 to 100 % |
//!
//! The strength is not in XMALab 3 (parity ledger U191): how much of the filter the views
//! show, from the images as recorded (0 %) to the filter as set in its dialog (100 %). It
//! can be changed only while "filter images" is ticked. Exports do not follow it.
//!
//! "Hide all" disables the controls below it (`toggleEnabled`). The C++ reads the
//! settings into the check boxes once, when the panel is made, and the H key keeps "Hide
//! all" in step; here every check box shows its setting on every frame, so they are always
//! in step. The camera views read the same settings.
//!
//! The rows of the grid share the group box's height equally, as Qt's grid layout spreads
//! fixed-height rows when the panel is taller than they need. In a panel too low for them
//! the box scrolls.

use egui::{Ui, vec2};

use super::{Cx, Panel, PanelId};
use crate::actions::Action;
use crate::icons::Icon;
use crate::settings::UiSettings;

/// The Display Options panel.
#[derive(Debug, Default)]
pub struct DisplayOptionsPanel;

/// Rows of the grid: "Hide all", the check boxes of [`CHECKS`] and the filter's strength.
const ROWS: f32 = 9.0;

/// A setting a check box writes.
pub type SettingField = fn(&mut UiSettings) -> &mut bool;

/// The check boxes below "Hide all", in form order, with the setting each writes.
pub const CHECKS: [(&str, SettingField); 7] = [
    ("Marker cross", |s| &mut s.trial_draw_markers),
    ("Marker Ids", |s| &mut s.trial_draw_marker_ids),
    ("Epipolar line", |s| &mut s.trial_draw_epipolar),
    ("Rigid body constellations", |s| {
        &mut s.trial_draw_rigid_body_constellation
    }),
    ("Meshmodels", |s| &mut s.trial_draw_rigid_body_meshmodels),
    ("Use filtered transformations", |s| {
        &mut s.trial_draw_filtered
    }),
    ("filter images", |s| &mut s.visual_filter_enabled),
];

impl Panel for DisplayOptionsPanel {
    fn id(&self) -> PanelId {
        PanelId::DisplayOptions
    }

    fn ui(&mut self, ui: &mut Ui, cx: &mut Cx<'_>) {
        // In a panel too low for the rows the box keeps its least height and scrolls.
        egui::ScrollArea::vertical()
            .id_salt("display_options")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let size = ui.available_size();
                let (_, full) = ui.allocate_space(vec2(size.x, size.y.max(least_height(ui))));
                contents(ui, cx, full);
            });
    }
}

/// Space around the group box, and between its title and its frame.
const MARGIN: f32 = 6.0;
const TITLE_GAP: f32 = 4.0;

/// The least height that shows every row: [`contents`] with rows of the least height.
fn least_height(ui: &Ui) -> f32 {
    2.0 * MARGIN
        + ui.text_style_height(&egui::TextStyle::Body)
        + TITLE_GAP
        + ui.spacing().window_margin.sum().y
        + ROWS * ui.spacing().interact_size.y
}

/// The group box in `full`.
fn contents(ui: &mut Ui, cx: &mut Cx<'_>, full: egui::Rect) {
    let inner = full.shrink(MARGIN);
    ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
        // groupBox_Interpolation_2, "Drawing": the title above a framed box.
        let title = ui.label("Drawing");
        let frame_rect = egui::Rect::from_min_max(
            egui::pos2(inner.min.x, title.rect.max.y + TITLE_GAP),
            inner.max,
        );
        ui.painter().rect(
            frame_rect,
            ui.visuals().widgets.noninteractive.corner_radius,
            egui::Color32::TRANSPARENT,
            ui.visuals().widgets.noninteractive.bg_stroke,
            egui::StrokeKind::Inside,
        );
        let grid = frame_rect.shrink2(ui.spacing().window_margin.sum() / 2.0);
        let row_h = (grid.height() / ROWS).max(ui.spacing().interact_size.y);
        let hide_all = cx.settings.trial_draw_hide_all;
        let mut row = 0usize;
        let row_rect = |r: usize| {
            egui::Rect::from_min_size(
                egui::pos2(grid.min.x, grid.min.y + row_h * r as f32),
                vec2(grid.width(), row_h),
            )
        };

        // checkBoxHide.
        let r = row_rect(row);
        row += 1;
        ui.scope_builder(egui::UiBuilder::new().max_rect(r), |ui| {
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let mut v = hide_all;
                if ui.checkbox(&mut v, "Hide all").clicked() {
                    // on_checkBoxHide_clicked does what toggleHideAll (the H key) does.
                    cx.raise(Action::ToggleHideAll);
                }
            });
        });

        for (i, (label, field)) in CHECKS.iter().enumerate() {
            let r = row_rect(row);
            row += 1;
            ui.scope_builder(egui::UiBuilder::new().max_rect(r), |ui| {
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    let mut v = *field(cx.settings);
                    let resp = ui.add_enabled(!hide_all, egui::Checkbox::new(&mut v, *label));
                    if resp.clicked() {
                        *field(cx.settings) = v;
                    }
                    // toolButton_VisualFilter, beside "filter images" (row 7, column 1).
                    if i == CHECKS.len() - 1 {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let img = cx.icons.image(ui.ctx(), Icon::Settings, 16.0);
                            // Opens VisualFilterDialog (C67); disabled with
                            // "Hide all", as the check boxes are.
                            if ui
                                .add_enabled(!hide_all, egui::Button::image(img))
                                .accessible_name("Visual filter settings")
                                .clicked()
                            {
                                cx.raise(Action::VisualFilterSettings);
                            }
                        });
                    }
                });
            });
        }

        // Not in XMALab 3: the filter's strength, under "filter images".
        let enabled = !hide_all && cx.settings.visual_filter_enabled;
        ui.scope_builder(egui::UiBuilder::new().max_rect(row_rect(row)), |ui| {
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add_enabled_ui(enabled, |ui| strength_row(ui, cx.settings));
            });
        });
    });
}

/// The strength of the visual filter: label, slider and number box, indented under the
/// check box it belongs to.
fn strength_row(ui: &mut Ui, settings: &mut UiSettings) {
    const TIP: &str = "How much of the filter the views show: 0 % the images as recorded, \
                       100 % the filter as set. An image export uses the full filter \
                       unless \"follow the Display Options strength\" is ticked in its \
                       dialog. The filter works in grey: a colour image sequence is in \
                       colour at 0 % and in grey from 1 %.";
    let before = settings.visual_filter_percent();
    let mut percent = before;
    ui.add_space(ui.spacing().icon_width + ui.spacing().icon_spacing);
    ui.label("Strength").on_hover_text(TIP);
    let box_w = 48.0;
    ui.spacing_mut().slider_width =
        (ui.available_width() - box_w - ui.spacing().item_spacing.x).clamp(40.0, 200.0);
    ui.add(
        egui::Slider::new(&mut percent, 0..=100)
            .show_value(false)
            .step_by(1.0),
    )
    .on_hover_text(TIP)
    .accessible_name("Filter strength");
    ui.add_sized(
        [box_w, ui.spacing().interact_size.y],
        egui::DragValue::new(&mut percent)
            .range(0..=100)
            .suffix(" %")
            .custom_parser(parse_percent),
    )
    .on_hover_text(TIP)
    .accessible_name("Filter strength in percent");
    if percent != before {
        settings.visual_filter_strength = percent;
    }
}

/// The number typed into the strength's box, with or without the percent sign the box shows.
fn parse_percent(text: &str) -> Option<f64> {
    // Spaces are passed over and a typographic minus sign read, as egui's own reader does.
    let text: String = text
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| if c == '\u{2212}' { '-' } else { c })
        .collect();
    let value: f64 = text.strip_suffix('%').unwrap_or(&text).parse().ok()?;
    value.is_finite().then_some(value)
}
