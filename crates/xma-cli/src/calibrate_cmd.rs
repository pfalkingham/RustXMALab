//! `xma calibrate`: build or calibrate a project from a calibration script
//! ([`crate::parity::calibration::read_calib_script`]), headlessly: File > New dataset from raw files,
//! "compute undistortion", the reference clicks and "compute calibration", the outlier and
//! point edits, new trials, and saving, each operation applied as the window applies it
//! (the replay of `xma parity`, [`crate::parity::calibration::apply_op`]).

use std::path::{Path, PathBuf};
use std::time::Instant;

use xma_engine::export::write_output_with;
use xma_engine::{Document, Export, SaveOptions, WizardSettings};

use crate::args::{self, Opt, parse};
use crate::parity::calibration::{CalibOp, OpStatus, ReplayState, apply_op, read_calib_script};
use crate::settings::{self, SettingsArgs};
use crate::{CliError, Io};

pub const HELP: &str = "\
xma calibrate: build and calibrate a project from a calibration script

Usage: xma calibrate --script <file> [--project <start.xma>] [-o <out.xma>] [options]

The script holds one operation per line: its name, then its fields as key=value (a space in a
value is written %20; lists are separated by commas). Empty lines and lines that start with #
are skipped; paths are relative to the script's folder. In a script, cameras, calibration
images, trials and points are numbered from 0, one less than in the window: camera=0 image=0
is camera 1, image 1. For example:

  NewProject cameras=2 grid0=grid1.tif images0=cube1.tif grid1=grid2.tif images1=cube2.tif framespec=FrameSpecification.csv refs=Reference_points.ref
  UndistortionButton
  Workspace name=calibration
  ClickReference camera=0 image=0 x=518.2 y=615.7
  ...
  NewTrial cam0=Camera1.avi cam1=Camera2.avi
  Save name=calibrated.xma

Operations (<c> is a camera's number; a field in brackets may be left out):

  NewProject cameras [grid<c>] images<c> framespec refs
      File > New with a calibration cube. A camera without grid<c> gets no undistortion.
  NewProject target=checkerboard cameras [grid<c>] images<c> horizontal vertical square_size
      [light<c>=true] [flip<c>=true]
      File > New with a checkerboard: the dialog's three boxes; a light camera; a flipped one.
      An X-ray camera without grid<c> gets no undistortion.
  NewProjectExternal cameras
      File > New with an external calibration (then ImportMayaCam).
  NewTrial cam<c> or cam<c>dir [name]
      A new trial: cam<c> a video, cam<c>dir a folder of images.
  NewTrialNoCalibration cameras cam<c> or cam<c>dir
      A project without calibration.
  LoadWithDifferentCalibration calibration trials
      The trials of one project file with the calibration of another.
  Workspace name=undistortion|calibration|tracking
  SelectCalibrationImage camera image
  SelectTrial trial
  UndistortionButton
      Computes the undistortion.
  UndistToggleOutlier camera points x y
      points: 2 distorted, 3 undistorted, 4 references.
  UndistSetCenter camera x y
  UndistRemoveOutliers border circle
  ClickReference camera image x y [alt=true]
      The next reference point; alt snaps with DetectionMethodForCalibration. Checkerboard:
      the interior upper-left corner (or, with DisableCheckerboardDetection or after a failed
      detection, the next of the four corners).
  CalibMovePoint camera image x y
  CalibToggleInlier x y [camera image] [undistorted=true]
      A double click on a point.
  CalibrationButton [camera image]
      Computes the calibration.
  ManualMode on
  ManualCheckbox index
  CalibResetFrame [camera] [image]
  CalibResetCamera [camera] [image]
  CalibDeleteFrame [camera] [image]
  CalibDistortion on [camera] [image]
  Optimize [iterations] [method] [initial]
      The multi-camera optimisation; method (0 to 2) and initial need the setting
      ShowAdvancedCalibration=true, as CalibDistortion does.
  ImportMayaCam camera path [apply]
      This path is not relative to the script's folder; @out/ at its start stands for the
      folder given with --out-dir.
  ExportMayaCams2 dir [all=false]
      Writes the MayaCams 2.0 files into this folder within the one given with --out-dir: of
      every calibration image, or with all=false of the trial's reference image only.
      ExportMayaCam1 (the older format) is not available.
  Setting NAME=VALUE ...
      Settings, as in the comment line `# setting: NAME=VALUE`, which is applied before the
      first operation: those that `xma edit --script-help` lists, and
      AutoConfirmPendingChanges, AutoCalibAfterReference, ShowAdvancedCalibration and
      HideWarningsDuringCalibration (true or false). A comment that is almost such a line
      (`#setting:`, `# Settings:`) is invalid. SettingText is accepted and has no effect.
  Seed value
      The start of the random numbers of the cube calibration.
  Save name
      Saves the project under this name in the folder given with --out-dir, which is made
      when it is missing.
  Dump name
  Wait ms
      Have no effect.

Each operation's result is printed with its time: ok, rejected (XMALab's message; nothing
changed), invalid, or not implemented. When any was not ok, the others are applied and saved
all the same and the command ends with 1 (with --xmalab3-compat: 0).

Without --project the script must create the project (NewProject, ...). The project is
computed in the default mode (the known faults of XMALab 3 fixed), or as XMALab 3 with
--xmalab3-compat.

Options:
      --script <file>      The calibration script (required)
      --project <file>     Open this project first
  -o, --output <out.xma>   Save the result there at the end, as Save As does
      --out-dir <dir>      Folder for the script's own Save and ExportMayaCams2 operations
                           [default: the script's folder is not used: Save is skipped
                           without it, and ExportMayaCams2 is not applied]
      --save-time <YYYY-MM-DDTHH:MM:SS>
                           Stamp saved files with this time instead of now
      --xmalab3-compat     Reproduce the XMALab 3 faults this program fixes [default: off]
  -h, --help               Print help
";

const OPTS: [Opt; 6] = [
    Opt::value("script"),
    Opt::value("project"),
    Opt::value("output").short('o'),
    Opt::value("out-dir"),
    Opt::value("save-time"),
    Opt::flag("xmalab3-compat"),
];

/// Settings by name, with their values.
type Settings = Vec<(String, String)>;

/// The `# setting: NAME=VALUE` header lines of a script, with or without blanks around `=`,
/// and the lines meant as such that hold something else or are written otherwise
/// (`#setting:`, `# Settings:`), which would pass for comments.
fn header_settings(path: &Path) -> Result<(Settings, Vec<String>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut settings = Vec::new();
    let mut faulty = Vec::new();
    for l in text.lines().map(str::trim) {
        let good = if let Some(rest) = l.strip_prefix("# setting:") {
            let rest: Vec<&str> = rest.split('=').map(str::trim).collect();
            let rest = rest.join("=");
            let mut good = !rest.is_empty();
            for kv in rest.split_whitespace() {
                match kv.split_once('=') {
                    Some((k, v)) if !k.is_empty() => settings.push((k.to_owned(), v.to_owned())),
                    _ => good = false,
                }
            }
            good
        } else {
            let word = l.strip_prefix('#').and_then(|c| c.split_once(':'));
            let word = word.map(|(w, _)| w.trim().to_lowercase());
            !matches!(word.as_deref(), Some("setting" | "settings"))
        };
        if !good {
            faulty.push(l.to_owned());
        }
    }
    Ok((settings, faulty))
}

/// Why the setting `name` = `value` cannot be applied: nothing here knows it, or it is one of
/// [`WizardSettings`] with a value that is not true or false. The values of the others are
/// checked where they are applied.
fn setting_fault(name: &str, value: &str) -> Option<String> {
    if xma_model::setting_kind(name).is_some() {
        None
    } else if !WizardSettings::default().set(name, true) {
        Some(format!("unknown setting '{name}'"))
    } else if !matches!(value, "true" | "false") {
        Some(format!("{name}: '{value}' is not true or false"))
    } else {
        None
    }
}

/// `ExportMayaCams2`: the files of File > Export > MayaCams 2.0, written into `<out-dir>/<dir>`
/// (`xma parity`, which replays the same operation, compares them instead).
fn export_mayacams2(
    doc: Option<&mut Document>,
    fields: &[(String, String)],
    out_dir: Option<&Path>,
) -> OpStatus {
    let field = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    let Some(doc) = doc else {
        return OpStatus::Invalid("no project is open".to_owned());
    };
    let Some(dir) = field("dir") else {
        return OpStatus::Invalid("missing field dir".to_owned());
    };
    let Some(out_dir) = out_dir else {
        return OpStatus::Invalid("nothing written: no --out-dir".to_owned());
    };
    let all = match field("all") {
        None | Some("true" | "1") => true,
        Some("false" | "0") => false,
        Some(v) => return OpStatus::Invalid(format!("all: '{v}' is not true or false")),
    };
    let output = match doc.export(doc.project().active_trial, &Export::MayaCams { all }) {
        Ok(o) => o,
        Err(e) => return OpStatus::Rejected(e.to_string()),
    };
    let dir = out_dir.join(dir);
    let written = std::fs::create_dir_all(&dir)
        .and_then(|()| write_output_with(&dir, &output, "", doc.compat()));
    match written {
        Ok(files) if files.is_empty() => {
            OpStatus::Invalid("nothing written: no camera is calibrated".to_owned())
        }
        Ok(files) => OpStatus::Ok(format!("{} files in {}", files.len(), dir.display())),
        Err(e) => OpStatus::Invalid(format!("{}: {e}", dir.display())),
    }
}

fn status_text(s: &OpStatus) -> (&'static str, String) {
    match s {
        OpStatus::Ok(m) => ("ok", m.clone()),
        OpStatus::Rejected(m) => ("rejected", m.clone()),
        OpStatus::Invalid(m) => ("invalid", m.clone()),
        OpStatus::NotImplemented => ("not implemented", String::new()),
    }
}

pub fn run(args: &[String], io: &mut Io<'_>) -> Result<(), CliError> {
    let opts: Vec<Opt> = OPTS.iter().chain(&settings::OPTIONS).copied().collect();
    let p = parse(args, &opts)?;
    if p.has("help") {
        io.line(format_args!("{HELP}\n{}", settings::HELP));
        return Ok(());
    }
    p.at_most(0)?;
    let script = p
        .value("script")
        .ok_or_else(|| CliError::usage("--script <file> is required"))?;
    let settings = SettingsArgs::from_parsed(&p)?;
    let save_time = args::save_time(&p, false)?;
    let script_path = Path::new(script);
    let lines = read_calib_script(script_path).map_err(CliError::failed)?;
    let (mut header, faulty) = header_settings(script_path).map_err(CliError::failed)?;
    let compat = crate::compat_mode(&p);
    let out_dir = p.value("out-dir").map(PathBuf::from);
    let mut state = ReplayState {
        doc: None,
        seed: None,
        options: settings.open_options(compat),
        out_dir: out_dir.clone().unwrap_or_else(|| PathBuf::from(".")),
        wizard: WizardSettings::default(),
        engopt: Default::default(),
    };
    if let Some(project) = p.value("project") {
        let mut doc = crate::open_document(Path::new(project), &settings, compat)?;
        // Ledger A210: the load-time lines first, on stderr.
        crate::console_lines(&mut doc, io);
        doc.session_mut().wizard = state.wizard;
        state.doc = Some(doc);
    }
    io.line(format_args!(
        "{script}: {} operations (compatibility mode: {})",
        lines.len(),
        compat.describe()
    ));
    let mut failed = 0;
    let mut operations = lines
        .iter()
        .filter(|l| !matches!(l.op, CalibOp::Dump { .. }))
        .count();
    // A setting that is not known is reported, the others of the header are applied; the
    // XMALab 3 mode notes it only, as the reference runs do.
    let xmalab3 = p.has("xmalab3-compat");
    let mut whole = Ok(());
    if !xmalab3 {
        for line in &faulty {
            io.line(format_args!(
                "  header setting: invalid: '{line}' is not written as '# setting: NAME=VALUE'"
            ));
        }
        operations += faulty.len();
        failed += faulty.len();
        header.retain(|(name, value)| match setting_fault(name, value) {
            Some(why) => {
                io.line(format_args!("  header setting: invalid: {why}"));
                operations += 1;
                failed += 1;
                false
            }
            None => true,
        });
    }
    if !header.is_empty() {
        let s = apply_op(&mut state, &CalibOp::Setting(header));
        if !matches!(s, OpStatus::Ok(_)) {
            operations += 1;
            failed += 1;
        }
        let (label, msg) = status_text(&s);
        io.line(format_args!("  header settings: {label} {msg}"));
        if let Some(doc) = state.doc.as_mut() {
            crate::console_lines(doc, io);
        }
    }
    let save_options = || {
        let mut o = SaveOptions::default();
        if let Some(t) = &save_time {
            o.time = t.clone();
        }
        o
    };
    for line in &lines {
        match &line.op {
            CalibOp::Dump { name, .. } => {
                io.line(format_args!(
                    "  line {}: Dump {name}: noted (no state dump is written)",
                    line.line
                ));
                continue;
            }
            CalibOp::Save { name } => {
                let Some(doc) = state.doc.as_mut() else {
                    io.line(format_args!(
                        "  line {}: Save {name}: no project is open",
                        line.line
                    ));
                    failed += 1;
                    continue;
                };
                match &out_dir {
                    Some(dir) => {
                        let saved = crate::save_in(doc, dir, name, &save_options());
                        // Ledger A210: the save's lines, also when it fails.
                        crate::console_lines(doc, io);
                        match saved {
                            Ok(report) => {
                                io.line(format_args!(
                                    "  line {}: Save: {} ({} entries)",
                                    line.line,
                                    report.path.display(),
                                    report.entries
                                ));
                                let saved = crate::saved_whole(&report, doc.compat(), io);
                                whole = whole.and(saved);
                            }
                            Err(e) if xmalab3 => return Err(CliError::failed(e)),
                            Err(e) => {
                                io.line(format_args!("  line {}: Save: invalid: {e}", line.line));
                                failed += 1;
                            }
                        }
                    }
                    None => io.line(format_args!(
                        "  line {}: Save {name}: skipped (no --out-dir)",
                        line.line
                    )),
                }
                continue;
            }
            _ => {}
        }
        let start = Instant::now();
        let s = match &line.op {
            CalibOp::Setting(values)
                if !xmalab3
                    && let Some(why) = values.iter().find_map(|(n, v)| setting_fault(n, v)) =>
            {
                OpStatus::Invalid(why)
            }
            CalibOp::Later { op, fields } if op == "ExportMayaCams2" => {
                export_mayacams2(state.doc.as_mut(), fields, out_dir.as_deref())
            }
            CalibOp::Later { op, .. } if op == "ExportMayaCam1" => OpStatus::Invalid(
                "nothing written: the older MayaCam format is not available; ExportMayaCams2 \
                 writes MayaCams 2.0"
                    .to_owned(),
            ),
            op => apply_op(&mut state, op),
        };
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let (label, msg) = status_text(&s);
        if !matches!(s, OpStatus::Ok(_)) {
            failed += 1;
        }
        let mut text = format!(
            "  line {}: {}: {label} ({ms:.0} ms)",
            line.line,
            line.op.name()
        );
        if !msg.is_empty() {
            text.push_str(&format!(": {msg}"));
        }
        io.line(text);
        // Ledger A210: the operation's cap lines on stderr, after its line.
        if let Some(doc) = state.doc.as_mut() {
            crate::console_lines(doc, io);
        }
    }
    io.line(format_args!("{operations} operations, {failed} not ok"));
    if let Some(doc) = &state.doc {
        for w in doc.warnings() {
            io.line(format_args!("  warning: {w}"));
        }
    }
    if let Some(out) = p.value("output") {
        let Some(doc) = state.doc.as_mut() else {
            return Err(CliError::failed("no project to save: the script made none"));
        };
        let saved = doc.save_as(Path::new(out), &save_options());
        // Ledger A210: the save's lines, also when it fails.
        crate::console_lines(doc, io);
        let report = saved.map_err(|e| CliError::failed(format!("{out}: {e}")))?;
        io.line(format_args!(
            "saved {} ({} entries)",
            report.path.display(),
            report.entries
        ));
        whole = whole.and(crate::saved_whole(&report, doc.compat(), io));
    }
    if let Some(doc) = state.doc.as_mut() {
        crate::console_lines(doc, io);
    }
    if failed > 0 && !xmalab3 {
        return Err(crate::not_all_applied(
            failed,
            operations,
            p.value("output"),
        ));
    }
    whole
}
