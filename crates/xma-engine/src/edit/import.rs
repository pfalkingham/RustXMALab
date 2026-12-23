//! Imports that change the project: 2D points (E66), markers from a CSV file (E67, E68),
//! markers and bodies from another project file (E69) or another trial (E70), marker names
//! (E71), and trials from another project file (E72); `docs/cpp-editing.md` section 10.
//!
//! Every file is read before anything changes, and an edit that fails is taken back, so a
//! malformed file leaves the project as it was. What is recomputed follows the mode
//! ([`super::body_ops`]).

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use xma_io::cparse::{
    Cell, CsvRecord, CsvRecords, lines, qstring, qt_to_double, qt_to_int, split_commas,
};
use xma_model::{MarkerStatus, Point2, SETTING_NAMES, SettingsPatch, Trial};

use super::body_ops::{
    add_marker, add_point_idx, add_rigid_body, capped_penalty, cell_refusal, check_coordinates,
    check_trial, clear_point_idx, columns_hint, copy_data, count, cpp_recompute, filled,
    keeping_bodies_current, outcome, quoted_cell, read_file, read_reference_lines, reference_entry,
    remove_marker, remove_rigid_body, reset_references, separator_hint,
    set_reference_marker_references, trial_mut,
};
use super::{EditError, EditOutcome, EditResult, Import2dOptions};
use crate::create::{DEFAULT_TRIAL_NAME, free_the_default_name, free_trial_name};
use crate::document::{Document, OpenOptions, read_project, reset_references_at_load};
use crate::markers::{update_marker_frame, update_mean_size};

// ---------------------------------------------------------------------------------------
// E66: 2D points
// ---------------------------------------------------------------------------------------

/// One point of a 2D points file, as read: the new marker (0-based among the file's),
/// camera, row (frame) and the two fields.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FilePoint {
    pub marker: usize,
    pub camera: usize,
    pub frame: usize,
    pub x: f64,
    pub y: f64,
}

/// What a 2D points file holds.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Points2dFile {
    /// Markers the file adds: `(fields of the first non-empty line - offset) / 2 / cameras`.
    pub n_markers: usize,
    /// Names from the header (one per new marker), when the file has one.
    pub names: Option<Vec<String>>,
    /// The points that are not missing, in file order.
    pub points: Vec<FilePoint>,
    /// Data rows (frames) read.
    pub rows: usize,
    /// Cells the file lacks (a row shorter than the first line).
    pub missing_fields: usize,
}

/// True when a field holds a point coordinate: not containing "NaN" and, unless
/// `empty_is_zero`, not empty (white space only).
fn present(field: Option<&str>, empty_is_zero: bool) -> Option<f64> {
    let f = field?;
    if f.contains("NaN") || (!empty_is_zero && f.trim().is_empty()) {
        return None;
    }
    Some(qt_to_double(f))
}

/// Reads a 2D points file as `Trial::load2dPoints` does: comma-separated, empty lines
/// skipped; the first non-empty line fixes the number of new markers; with a header its
/// field `i * 2 * cameras + offset` is marker `i`'s name, with "_cam1_X" removed and spaces
/// trimmed; every other line is one frame from 0, with x and y of marker `i` in camera `j`
/// at fields `i * 2 * cameras + 2 j + offset` and the next; a pair is missing when either
/// field contains "NaN". For the XMALab 3 mode; the default mode reads the file with
/// [`read_points_2d`].
///
/// Ported from core/Trial.cpp, Trial::load2dPoints (`:1917-2016`), with D17 fixed: a field
/// past the end of a short line (an out-of-range read in the C++) is missing, and, unless
/// `empty_is_zero` ([`xma_model::CppCompat::import_2d_empty_cell_zero`], ledger F30), so is an empty field (the C++
/// reads 0).
pub(crate) fn parse_points_2d(
    data: &[u8],
    n_cameras: usize,
    offset_columns: bool,
    header: bool,
    empty_is_zero: bool,
) -> Points2dFile {
    let offset = if offset_columns { n_cameras } else { 0 };
    let mut out = Points2dFile::default();
    let mut first = true;
    let mut read_header = header;
    for line in lines(data) {
        if line.is_empty() {
            continue;
        }
        let text = qstring(line);
        let list = split_commas(&text);
        if first {
            // C++ int arithmetic: (size - offset) / 2 / cameras, truncated towards zero.
            let fields = list.len() as i64 - offset as i64;
            out.n_markers = usize::try_from(fields / 2 / n_cameras as i64).unwrap_or(0);
            first = false;
        }
        if read_header {
            let names = (0..out.n_markers)
                .map(|i| {
                    let field = list.get(i * 2 * n_cameras + offset).copied().unwrap_or("");
                    field.replace("_cam1_X", "").trim_matches(' ').to_owned()
                })
                .collect();
            out.names = Some(names);
            read_header = false;
            continue;
        }
        for marker in 0..out.n_markers {
            for camera in 0..n_cameras {
                let k = marker * n_cameras * 2 + 2 * camera + offset;
                if k + 1 >= list.len() {
                    out.missing_fields += 1;
                    continue;
                }
                let (Some(x), Some(y)) = (
                    present(list.get(k).copied(), empty_is_zero),
                    present(list.get(k + 1).copied(), empty_is_zero),
                ) else {
                    continue;
                };
                out.points.push(FilePoint {
                    marker,
                    camera,
                    frame: out.rows,
                    x,
                    y,
                });
            }
        }
        out.rows += 1;
    }
    out
}

/// Reads a 2D points file for the default mode: laid out as [`parse_points_2d`] says, with
/// quoted fields (ledger F96). The cells are read with [`Cell`] (ledger F94): a point is
/// missing when either coordinate is. Refused, naming the file and line:
///
/// - a cell that is text (F94) or not finite (F52; [`cell_refusal`]);
/// - columns that do not fit the cameras (F95): no marker results, a column left over in the
///   first line or a value beyond its columns in a later one (empty cells there are no fault:
///   a trailing comma), or a header whose names are of other columns ([`check_header`]).
///
/// XMALab 3's own header of offset columns, which has no separators (F2), is understood.
fn read_points_2d(
    path: &Path,
    data: &[u8],
    n_cameras: usize,
    options: Import2dOptions,
    empty_is_zero: bool,
) -> Result<Points2dFile, EditError> {
    let refuse = |text: String| {
        EditError::Rejected(format!("{}, {text}; nothing was imported", path.display()))
    };
    let offset = if options.offset_columns { n_cameras } else { 0 };
    let per_marker = 2 * n_cameras;
    let cameras = format!(
        "the project's {n_cameras} camera{}",
        if n_cameras == 1 { "" } else { "s" }
    );
    let mut out = Points2dFile::default();
    // The columns of the offsets and the markers, from the first line; 0 before it.
    let mut used = 0;
    for CsvRecord { line, mut fields } in CsvRecords::new(data) {
        if matches!(fields.as_slice(), [f] if f.is_empty()) {
            continue;
        }
        let first = used == 0;
        let header = first && options.header;
        if header && offset > 0 {
            separate_offset_header(&mut fields, n_cameras);
        }
        if first {
            out.n_markers = fields.len().saturating_sub(offset) / per_marker;
            used = offset + out.n_markers * per_marker;
        }
        if header && out.n_markers > 0 {
            check_header(&fields[offset..used], n_cameras)
                .map_err(|(k, e)| refuse(format!("line {line}, column {}: {e}", offset + k + 1)))?;
        }
        let beyond = (used..fields.len()).find(|&k| !fields[k].trim().is_empty());
        if first && (out.n_markers == 0 || beyond.is_some()) {
            let n = fields.len();
            let left = match out.n_markers {
                0 => String::new(),
                _ => format!(", with {} left over", n - used),
            };
            let offsets = match offset {
                0 => String::new(),
                _ => format!(", after {offset} camera offset columns"),
            };
            let advice = match columns_hint(&fields) {
                "" => {
                    ". Look for a frame column or camera offset columns, and for a file made \
                     with another number of cameras"
                }
                hint => hint,
            };
            return Err(refuse(format!(
                "line {line}: {n} column{} not fit {cameras}; a marker takes {per_marker} \
                 (x and y in each camera{offsets}){left}{advice}",
                if n == 1 { " does" } else { "s do" },
            )));
        }
        if let Some(k) = beyond {
            return Err(refuse(format!(
                "line {line}, column {}: a value beyond the {used} columns of the first line{}",
                k + 1,
                separator_hint(",")
            )));
        }
        if header {
            let name = |i: usize| {
                let field = &fields[offset + i * per_marker];
                let camera = header_column(field).map_or(1, |c| c.0);
                let field = field.replace(&format!("_cam{camera}_X"), "");
                field.trim_matches(' ').to_owned()
            };
            out.names = Some((0..out.n_markers).map(name).collect());
            continue;
        }
        let refuse_cell = |k: usize| {
            let ask = if first {
                ". Is the first line a header line? Then import the file with a header row"
            } else {
                ""
            };
            let more = format!("{ask}; nothing was imported");
            cell_refusal(path, line, k + 1, &fields[k], &more)
        };
        // `None` past the end of a short line.
        let coordinate = |k: usize| -> Result<Option<Cell>, EditError> {
            let Some(field) = fields.get(k) else {
                return Ok(None);
            };
            if empty_is_zero && field.trim().is_empty() {
                return Ok(Some(Cell::Number(0.0)));
            }
            match Cell::read(field) {
                Cell::Text => refuse_cell(k).map_or(Ok(None), Err),
                cell => Ok(Some(cell)),
            }
        };
        for marker in 0..out.n_markers {
            for camera in 0..n_cameras {
                let k = offset + marker * per_marker + 2 * camera;
                match (coordinate(k)?, coordinate(k + 1)?) {
                    (Some(Cell::Number(x)), Some(Cell::Number(y))) => {
                        if !(x.is_finite() && y.is_finite())
                            && let Some(e) = refuse_cell(k).or_else(|| refuse_cell(k + 1))
                        {
                            return Err(e);
                        }
                        out.points.push(FilePoint {
                            marker,
                            camera,
                            frame: out.rows,
                            x,
                            y,
                        });
                    }
                    (Some(_), Some(_)) => {}
                    _ => out.missing_fields += 1,
                }
            }
        }
        out.rows += 1;
    }
    if used == 0 {
        return Err(refuse("line 1: the file is empty".to_owned()));
    }
    Ok(out)
}

/// XMALab 3's header with offset columns starts with `cam0_offsetcam1_offset` and the first
/// marker's name in one field (ledger F2): puts a field for each offset column before it.
fn separate_offset_header(fields: &mut Vec<Cow<'_, str>>, n_cameras: usize) {
    let offsets: String = (0..n_cameras).map(|j| format!("cam{j}_offset")).collect();
    if let Some(name) = fields[0].strip_prefix(&offsets).map(str::to_owned) {
        fields[0] = Cow::Owned(name);
        fields.splice(0..0, vec![Cow::Borrowed(""); n_cameras]);
    }
}

/// A header name without the `.<number>` that pandas and R add to a repeated one.
fn without_repeat(name: &str) -> &str {
    let name = name.trim();
    match name.rsplit_once('.') {
        Some((n, k)) if !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()) => n,
        _ => name,
    }
}

/// The camera and the axis (true for y) a header name of the 2D points export states:
/// `<name>_cam<n>_X` or `<name>_cam<n>_Y`, in any case.
fn header_column(name: &str) -> Option<(usize, bool)> {
    let name = without_repeat(name).to_ascii_lowercase();
    let (name, y) = match name.strip_suffix("_x") {
        Some(n) => (n, false),
        None => (name.strip_suffix("_y")?, true),
    };
    Some((name.rsplit_once("_cam")?.1.parse().ok()?, y))
}

/// True when the header starts with a frame or time column. A marker can have such a name:
/// then the names of its other columns are empty or the same.
fn starts_with_frames(names: &[Cow<'_, str>]) -> bool {
    let word = |name: &str| -> String {
        let letters = without_repeat(name).chars().filter(|c| c.is_alphanumeric());
        letters.collect::<String>().to_lowercase()
    };
    let first = word(&names[0]);
    let frames = matches!(
        first.as_str(),
        "frame" | "frames" | "frameno" | "framenumber" | "time" | "times" | "timems" | "timestamp"
    );
    frames && !names[1].trim().is_empty() && word(&names[1]) != first
}

/// The axis (0 to 2) a column's name states, when it is `x`, `y` or `z` or ends in `_x`, `_y` or
/// `_z`, in any case. A marker's own name can end so: it states nothing when the other columns
/// of its marker, `width` in all, have no name or the same.
fn stated_axis<S: AsRef<str>>(names: &[S], k: usize, width: usize) -> Option<usize> {
    let name = without_repeat(names[k].as_ref());
    let first = k / width * width;
    let of_marker = &names[first..names.len().min(first + width)];
    let mut others = of_marker.iter().map(|n| without_repeat(n.as_ref()));
    if others.all(|n| n.is_empty() || n == name) {
        return None;
    }
    let lower = name.to_ascii_lowercase();
    let axis = lower.rsplit_once('_').map_or(lower.as_str(), |n| n.1);
    ["x", "y", "z"].iter().position(|a| *a == axis)
}

/// Ledger F95: the columns of the markers by their header names. Refused are a frame or time
/// column at the start ([`starts_with_frames`]), a name that states another camera or axis
/// ([`header_column`]) than its column is read as, and a z ([`stated_axis`]), which only 3D
/// points have; a name of another form says nothing. The cameras count from 1, or from 0 when
/// that fits the whole header; in a project of one camera the file can be any one camera's. The
/// error is the column's index and what is wrong.
fn check_header(names: &[Cow<'_, str>], n_cameras: usize) -> Result<(), (usize, String)> {
    let columns: Vec<_> = names.iter().map(|n| header_column(n)).collect();
    let mut stated = columns.iter().flatten().map(|c| c.0);
    let first_camera = match n_cameras {
        1 => stated.next().unwrap_or(1),
        _ => usize::from(!stated.any(|c| c == 0)),
    };
    let read_as = |k: usize| (k / 2 % n_cameras, k % 2 == 1);
    let conflict = (0..names.len()).find(|&k| {
        let (camera, y) = read_as(k);
        columns[k].is_some_and(|c| c != (first_camera + camera, y))
    });
    let (k, what) = if starts_with_frames(names) {
        (0, "is not a marker's coordinate".to_owned())
    } else if let Some(k) =
        (0..names.len()).find(|&k| stated_axis(names, k, 2 * n_cameras) == Some(2))
    {
        (k, "is the z of a 3D point".to_owned())
    } else if let Some(k) = conflict {
        let (camera, y) = read_as(k);
        let axis = if y { "y" } else { "x" };
        let what = format!(
            "stands over a column that is read as {axis} in camera {}",
            camera + 1
        );
        (k, what)
    } else {
        return Ok(());
    };
    let cameras = match n_cameras {
        1 => "1 camera".to_owned(),
        n => format!("{n} cameras"),
    };
    Err((
        k,
        format!(
            "{} {what}. The columns must be x and y in each of the project's cameras, marker by \
             marker. Delete other columns (a frame number, row names), choose cam offset columns \
             if the file has them, and check that it was made with {cameras}",
            quoted_cell(&names[k])
        ),
    ))
}

/// `Marker::update()` on the given markers: a marker flagged for recomputation is
/// triangulated at every frame (and its flag cleared), another only reprojected.
///
/// Ported from core/Marker.cpp, Marker::update (`:981-998`). The rigid-body step of
/// `reconstruct3DPoint` is left out. The markers it is used on are new ones, which are
/// usually in no body; but a body can list a marker index beyond the trial's markers (a
/// project file can give one), and the import then creates that marker. Such a body is
/// brought up to date by the refresh after the edit (`keeping_bodies_current`) in the
/// default mode; in the XMALab 3 mode the points went through `setPoint`, whose own step
/// has recomputed it.
fn update_markers(doc: &mut Document, trial: usize, markers: &[usize]) {
    let ctx = doc.frame_context(trial);
    let t = trial_mut(doc, trial);
    for &m in markers {
        let marker = &t.markers[m];
        let flagged = marker.requires_recomputation;
        let n = marker.views.first().map_or(0, |v| v.points.len());
        let patches: Vec<_> = (0..n)
            .filter(|&f| f < marker.n_frames() && marker.views.iter().all(|v| f < v.points.len()))
            .map(|f| update_marker_frame(&ctx, marker, f))
            .collect();
        let marker = Arc::make_mut(&mut t.markers[m]);
        for p in &patches {
            p.apply(marker);
        }
        if flagged {
            marker.requires_recomputation = false;
        }
    }
}

/// One file of E66.
///
/// Ported from core/Trial.cpp, Trial::load2dPoints (`:1917-2016`): the new markers are
/// appended and named, each point is corrected (Count 1: minus 1; Y up: `height - y - 1`;
/// undistorted: distorted with `Camera::undistortPoint(pt, false)`) and written with
/// `Marker::setPoint` ([`super::points::set_point`]) with status `SET` or `TRACKED`, then
/// `Marker::update()` runs on each new marker (ledger A216 fixed: the points are written
/// without `setPoint`'s triangulation, which `Marker::update()` repeats; XMALab 3 mode,
/// [`xma_model::CppCompat::point_edits_follow_up_per_point`]: through `setPoint`). D17
/// fixed: rows beyond the trial's frames (written past the marker's arrays in the C++) are
/// not imported, with a Console line.
fn load_2d_points(
    doc: &mut Document,
    trial: usize,
    path: &Path,
    file: &Points2dFile,
    options: Import2dOptions,
) -> Result<Vec<String>, EditError> {
    let n_frames = doc.project.trials[trial].n_frames;
    let first = doc.project.trials[trial].markers.len();
    for _ in 0..file.n_markers {
        add_marker(doc, trial);
    }
    if let Some(names) = &file.names {
        let t = trial_mut(doc, trial);
        for (k, name) in names.iter().enumerate() {
            Arc::make_mut(&mut t.markers[first + k]).description = name.clone();
        }
    }
    let status = if options.status_set {
        MarkerStatus::Set
    } else {
        MarkerStatus::Tracked
    };
    // Ledger A216: XMALab 3 triangulates (and recomputes bodies) after every point, then
    // again in `update_markers`; fixed, the points are written and triangulated once.
    let per_point = {
        let compat = doc.compat();
        compat.point_edits_follow_up_per_point || compat.edit_first_body_only
    };
    for p in &file.points {
        if p.frame >= n_frames {
            continue;
        }
        let (mut x, mut y) = (p.x, p.y);
        if options.count_from_one {
            x -= 1.0;
            y -= 1.0;
        }
        if options.y_up {
            y = f64::from(doc.project.cameras[p.camera].height) - y - 1.0;
        }
        if !options.distorted {
            let q =
                doc.camera(p.camera)
                    .model
                    .undistort_point(Point2::new(x, y), false, true, true);
            x = q.x;
            y = q.y;
        }
        if per_point {
            super::points::set_point(
                doc,
                trial,
                first + p.marker,
                p.camera,
                p.frame,
                x,
                y,
                status,
            )?;
        } else {
            // Ledger A216: the point alone; `update_markers` below triangulates every
            // frame of the new markers (flagged by `add_marker`). A body that lists one of
            // them (an index beyond the trial's markers, as a project file can give) is
            // recomputed by the refresh after the edit (`keeping_bodies_current`).
            let marker = first + p.marker;
            super::ops::check_cell(doc, trial, marker, p.camera, p.frame)?;
            let v = &mut doc.marker_mut(trial, marker).views[p.camera];
            v.points[p.frame] = Point2::new(x, y);
            v.status[p.frame] = status;
        }
    }
    let new: Vec<usize> = (first..first + file.n_markers).collect();
    update_markers(doc, trial, &new);
    let mut messages = Vec::new();
    if file.rows > n_frames {
        messages.push(format!(
            "{}: {} rows beyond the trial's {n_frames} frames were not imported.",
            path.display(),
            file.rows - n_frames
        ));
    }
    if file.missing_fields > 0 {
        messages.push(format!(
            "{}: {} points were missing from short rows.",
            path.display(),
            file.missing_fields
        ));
    }
    Ok(messages)
}

/// E66 File > Import > 2D Points: each file in turn ([`load_2d_points`]) appends its
/// markers. `Invalid` for a project without cameras; in the default mode a file can be refused
/// ([`read_points_2d`]). XMALab 3 mode
/// ([`xma_model::CppCompat::nonfinite_imports_accepted`]): read by [`parse_points_2d`],
/// which refuses nothing.
///
/// Ported from ui/MainWindow.cpp, MainWindow::on_actionImport2D_Points_triggered
/// (`:2110-2144`).
pub(super) fn import_2d_points(
    doc: &mut Document,
    trial: usize,
    files: &[PathBuf],
    options: Import2dOptions,
) -> EditResult {
    check_trial(doc, trial)?;
    if doc.project.cameras.is_empty() {
        return Err(EditError::Invalid("the project has no cameras".to_owned()));
    }
    let compat = doc.compat();
    let n_cameras = doc.project.cameras.len();
    let empty_is_zero = compat.import_2d_empty_cell_zero;
    let read = |path: &PathBuf| {
        let data = read_file(path)?;
        if compat.nonfinite_imports_accepted {
            return Ok(parse_points_2d(
                &data,
                n_cameras,
                options.offset_columns,
                options.header,
                empty_is_zero,
            ));
        }
        read_points_2d(path, &data, n_cameras, options, empty_is_zero)
    };
    let read_files = files.iter().map(read).collect::<Result<Vec<_>, _>>()?;
    keeping_bodies_current(doc, trial, &[], |doc| {
        let mut messages = Vec::new();
        for (path, file) in files.iter().zip(&read_files) {
            messages.extend(load_2d_points(doc, trial, path, file, options)?);
        }
        Ok(outcome(messages))
    })
}

// ---------------------------------------------------------------------------------------
// E67, E68, E71: CSV files of markers
// ---------------------------------------------------------------------------------------

/// E67 (`update_existing` false: one new marker per point of the file) and E68 (true:
/// point `i` updates marker `i`, added when missing; then every body whose references come
/// from its markers takes them again and is recomputed and filtered): the description is
/// the point's name and the marker's reference point is set.
///
/// Ported from core/Trial.cpp, Trial::loadMarkersFromCSV (`:787-840`), the format of
/// `setReferenceFromFile`. The number of points is the number of names divided by 3; a
/// coordinates line shorter than that (an out-of-range read in the C++) is `Invalid`. In the
/// default mode a coordinate that is missing, text or not finite is refused (ledger F52, F94;
/// [`check_coordinates`]), and so are names that do not fit (F95; [`markers_named`]) and more or
/// fewer values than they need.
pub(super) fn import_markers_csv(
    doc: &mut Document,
    trial: usize,
    path: &Path,
    update_existing: bool,
) -> EditResult {
    check_trial(doc, trial)?;
    let data = read_file(path)?;
    let as_xmalab3 = doc.compat().nonfinite_imports_accepted;
    let (names, coords, line) = read_reference_lines(&data, as_xmalab3);
    let n = if as_xmalab3 {
        names.len() / 3
    } else {
        markers_named(path, &names)?
    };
    if !as_xmalab3 {
        let values = filled(&coords, 0);
        check_coordinates(path, line, &coords[..values.min(3 * n)])?;
        if values != 3 * n {
            let hint = if values > 3 * n { "," } else { "" };
            return Err(EditError::Rejected(format!(
                "{}, line {line}: {} for {}; {MARKER_COLUMNS}{}",
                path.display(),
                count(values, "value"),
                count(n, "marker"),
                separator_hint(hint)
            )));
        }
    } else if coords.len() < 3 * n {
        return Err(EditError::Invalid(format!(
            "{}: {} coordinates for {n} points",
            path.display(),
            coords.len()
        )));
    }
    keeping_bodies_current(doc, trial, &[], |doc| {
        for i in 0..n {
            let (name, point) = reference_entry(&names, &coords, i);
            let m = if update_existing {
                if doc.project.trials[trial].markers.len() <= i {
                    add_marker(doc, trial);
                }
                i
            } else {
                add_marker(doc, trial)
            };
            let marker = Arc::make_mut(&mut trial_mut(doc, trial).markers[m]);
            marker.description = name;
            marker.reference_3d = Some(point);
        }
        if update_existing {
            for b in 0..doc.project.trials[trial].rigid_bodies.len() {
                if doc.project.trials[trial].rigid_bodies[b].references_set == 1 {
                    set_reference_marker_references(trial_mut(doc, trial), b);
                    cpp_recompute(doc, trial, b, true);
                }
            }
        }
        Ok(EditOutcome::none())
    })
}

/// What a refused marker file should have been.
const MARKER_COLUMNS: &str = "a marker takes three columns side by side, its x, y and z, and the \
                              file can have no other column, such as row names";

/// Ledger F95: the number of markers a marker file names, three columns each. Columns without a
/// name at the end count only as far as they complete the last marker, whose name can stand over
/// its first column alone. Refused when names are left over (XMALab drops them), when there are
/// none, and when a name states another axis than its column is read as ([`stated_axis`]).
fn markers_named(path: &Path, names: &[String]) -> Result<usize, EditError> {
    let named = filled(names, 0);
    let columns = named.next_multiple_of(3);
    let wrong_axis = |k: &usize| stated_axis(names, *k, 3).is_some_and(|axis| axis != k % 3);
    let what = if named == 0 || names.len() < columns {
        format!(": {}", count(named, "name"))
    } else if let Some(k) = (0..named).find(wrong_axis) {
        let (name, axis) = (quoted_cell(&names[k]), ["x", "y", "z"][k % 3]);
        format!(
            ", column {}: {name} stands over a column that is read as {axis}",
            k + 1
        )
    } else {
        return Ok(columns / 3);
    };
    Err(EditError::Rejected(format!(
        "{}, line 1{what}; {MARKER_COLUMNS}{}",
        path.display(),
        columns_hint(names)
    )))
}

/// E71 "Rename": each line `<number>,...,<name>` names marker `<number>` (1-based); numbers
/// out of range are ignored. A line whose first field is not a number is ignored by XMALab 3;
/// the default mode takes line 1 for a header line then, with a Console line, and refuses
/// another (ledger F94). It reads quoted names (F96).
///
/// Ported from core/Trial.cpp, Trial::renameMarkersFromCSV (`:768-785`).
pub(super) fn rename_markers_from_csv(doc: &mut Document, trial: usize, path: &Path) -> EditResult {
    check_trial(doc, trial)?;
    let data = read_file(path)?;
    let mut messages = Vec::new();
    let renames: Vec<(i64, String)> = if doc.compat().nonfinite_imports_accepted {
        let rename = |line| {
            let text = qstring(line);
            let fields = split_commas(&text);
            let id = i64::from(qt_to_int(fields[0])) - 1;
            (id, fields.last().copied().unwrap_or("").to_owned())
        };
        lines(&data).into_iter().map(rename).collect()
    } else {
        read_renames(path, &data, &mut messages)?
    };
    let n = doc.project.trials[trial].markers.len();
    for (id, name) in renames {
        if let Ok(m) = usize::try_from(id)
            && m < n
            && doc.project.trials[trial].markers[m].description != name
        {
            Arc::make_mut(&mut trial_mut(doc, trial).markers[m]).description = name;
        }
    }
    Ok(outcome(messages))
}

/// The marker indices (from 0; those outside the trial are ignored later) and new names of a
/// "Rename" file in the default mode; lines without any value are left out, and so is a header
/// line, with a line in `messages`.
fn read_renames(
    path: &Path,
    data: &[u8],
    messages: &mut Vec<String>,
) -> Result<Vec<(i64, String)>, EditError> {
    let mut renames = Vec::new();
    for CsvRecord { line, mut fields } in CsvRecords::new(data) {
        if filled(&fields, 0) == 0 {
            continue;
        }
        let Ok(id) = fields[0].trim().parse::<i32>() else {
            let cell = quoted_cell(&fields[0]);
            let hint = separator_hint(&fields[0]);
            let number = matches!(Cell::read(&fields[0]), Cell::Number(_));
            if line == 1 && !number && hint.is_empty() {
                messages.push(format!(
                    "{}, line 1: {cell} is not a marker number; the line was skipped as a header \
                     line.",
                    path.display()
                ));
                continue;
            }
            return Err(EditError::Rejected(format!(
                "{}, line {line}: {cell} is not a marker number. Each line after a header line \
                 must hold a marker's number and its new name{hint}; nothing was renamed",
                path.display()
            )));
        };
        let name = fields.pop().unwrap_or_default().into_owned();
        renames.push((i64::from(id) - 1, name));
    }
    Ok(renames)
}

// ---------------------------------------------------------------------------------------
// E69, E72: another project file
// ---------------------------------------------------------------------------------------

/// The settings patch that makes reading another project use this document's settings.
fn settings_patch(doc: &Document) -> SettingsPatch {
    let mut patch = SettingsPatch::default();
    for (name, _) in SETTING_NAMES {
        if let Some(v) = doc.settings().get(name) {
            patch.set(name, v);
        }
    }
    patch
}

/// Reads another project file with this document's settings and mode; `disable_image_search`
/// as in [`OpenOptions`].
fn read_other(
    doc: &Document,
    path: &Path,
    disable_image_search: bool,
) -> Result<xma_io::LoadedProject, EditError> {
    let options = OpenOptions {
        base_settings: doc.settings().clone(),
        overrides: settings_patch(doc),
        compat: doc.compat(),
        disable_image_search,
    };
    read_project(path, &options).map_err(|e| EditError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    })
}

/// E69 "Import from xma": the markers and bodies of trial `source_trial` of another
/// project file, applied over this trial's.
///
/// Ported from ui/ProjectFileIO.cpp, ProjectFileIO::loadMarker (`:684-868`), core/Trial.cpp,
/// Trial::loadMarkers (`:843-859`) and Trial::loadRigidBodies (`:861-896`), in their order:
///
/// 1. marker `i` takes the description of the file's marker `i` (markers added as needed);
/// 2. body `i` takes the file's body `i`'s description and markers (`clearPointIdx`, then
///    `addPointIdx` without the second recomputation for each), bodies added as needed;
/// 3. per `<Marker>` element: the reference point (when the file's loads), tracking penalty
///    (`setMaxPenalty`), detection method, size override, threshold offset;
/// 4. per `<RigidBody>` element: references from the file (`RigidBody::load`, no
///    recomputation) or `resetReferences`; optimised references (`loadOptimized`); visible,
///    colour, cutoff override and cutoff; mesh, draw flag and scale.
///
/// Nothing is deleted: extra markers and bodies stay, and kept markers keep their 2D data
/// (D11; the interface's prompt is what needs changing). Virtual points are not imported
/// (the C++ reads no `DummyMarker` here). No camera data is read, so the file's project may
/// have another number of cameras (a marker added here gets this project's cameras).
///
/// The file is read by the project reader, so attributes it lacks take the reader's
/// defaults (the C++ leaves the marker's value), the version conversions of old files apply
/// to the penalty (the C++ caps the raw value), and the legacy `InterpolationMethod`
/// attribute (written by XMALab before 0.2, which the C++ applies to every frame) is not
/// applied. A mesh whose file does not load is not imported (the C++ also removes the
/// body's own mesh then).
pub(super) fn import_markers_from_project(
    doc: &mut Document,
    trial: usize,
    path: &Path,
    source_trial: &str,
) -> EditResult {
    check_trial(doc, trial)?;
    // No video is needed for the markers and bodies.
    let loaded = read_other(doc, path, true)?;
    let Some(k) = loaded
        .project
        .trials
        .iter()
        .position(|t| t.name == source_trial)
    else {
        return Err(EditError::Invalid(format!(
            "{}: no trial named \"{source_trial}\"",
            path.display()
        )));
    };
    let src: Arc<Trial> = Arc::clone(&loaded.project.trials[k]);
    let without_element = loaded
        .trial_sources
        .get(k)
        .map(|s| s.markers_without_element.clone())
        .unwrap_or_default();
    let n_markers = doc.project.trials[trial]
        .markers
        .len()
        .max(src.markers.len());
    if let Some(m) = src
        .rigid_bodies
        .iter()
        .flat_map(|b| b.marker_indices.iter())
        .find(|&&m| m >= n_markers)
    {
        return Err(EditError::Invalid(format!(
            "{}: a rigid body of \"{source_trial}\" lists marker {} of {n_markers}",
            path.display(),
            m + 1
        )));
    }
    keeping_bodies_current(doc, trial, &[], |doc| {
        // Trial::loadMarkers.
        for (i, m) in src.markers.iter().enumerate() {
            if i >= doc.project.trials[trial].markers.len() {
                add_marker(doc, trial);
            }
            Arc::make_mut(&mut trial_mut(doc, trial).markers[i])
                .description
                .clone_from(&m.description);
        }
        // Trial::loadRigidBodies.
        for (i, b) in src.rigid_bodies.iter().enumerate() {
            if i >= doc.project.trials[trial].rigid_bodies.len() {
                add_rigid_body(doc, trial);
            }
            super::body_ops::body_mut(doc, trial, i)
                .description
                .clone_from(&b.description);
            clear_point_idx(doc, trial, i);
            for &m in &b.marker_indices {
                add_point_idx(doc, trial, i, m, false);
            }
        }
        // <Marker> elements.
        for (i, m) in src.markers.iter().enumerate() {
            if without_element.contains(&i) {
                continue;
            }
            let marker = Arc::make_mut(&mut trial_mut(doc, trial).markers[i]);
            if let Some(r) = m.reference_3d {
                marker.reference_3d = Some(r);
            }
            marker.max_penalty = capped_penalty(m.max_penalty);
            marker.method = m.method;
            marker.size_override = m.size_override;
            marker.threshold_offset = m.threshold_offset;
        }
        // <RigidBody> elements.
        for (i, b) in src.rigid_bodies.iter().enumerate() {
            if b.references_set == 2 {
                // RigidBody::load.
                let rb = super::body_ops::body_mut(doc, trial, i);
                rb.has_optimized_coordinates = false;
                let n = b.reference_points.len();
                rb.reference_points_original = if b.has_optimized_coordinates {
                    b.reference_points_original[..n.min(b.reference_points_original.len())].to_vec()
                } else {
                    b.reference_points.clone()
                };
                rb.reference_points = rb.reference_points_original.clone();
                rb.reference_names.clone_from(&b.reference_names);
                rb.references_set = 2;
                rb.initialised = true;
            } else {
                reset_references(doc, trial, i);
            }
            let rb = super::body_ops::body_mut(doc, trial, i);
            if b.has_optimized_coordinates {
                // RigidBody::loadOptimized.
                let n = rb
                    .reference_points
                    .len()
                    .min(rb.reference_points_original.len());
                let (orig, pts) = (&mut rb.reference_points_original, &rb.reference_points);
                orig[..n].copy_from_slice(&pts[..n]);
                rb.reference_points.clone_from(&b.reference_points);
                rb.has_optimized_coordinates = true;
            }
            rb.visible = b.visible;
            rb.color = b.color;
            rb.override_cutoff_frequency = b.override_cutoff_frequency;
            rb.cutoff_frequency = b.cutoff_frequency;
            if b.mesh_model.is_some() {
                rb.mesh_model.clone_from(&b.mesh_model);
                rb.mesh_readable = b.mesh_readable;
                rb.draw_mesh_model = b.draw_mesh_model;
                rb.mesh_scale = b.mesh_scale;
            }
        }
        Ok(EditOutcome::none())
    })
}

/// E70 "Copy From trial": this trial becomes linked to the Default trial when the source is
/// it; marker `i` takes the source marker's reference point (when set), description,
/// penalty, method, size override and threshold (markers added as needed); body `i` becomes
/// a copy of the source's (`RigidBody::copyData`, [`copy_data`]; bodies added as needed);
/// then extra bodies, then extra markers, are removed from the end. Kept markers keep their
/// 2D data. `Invalid` when the source is the trial itself (the dialog lists only others).
///
/// Ported from ui/ImportExportPointsDialog.cpp, ImportExportPointsDialog::copyFromTrial
/// (`:241-306`).
pub(super) fn copy_markers_from_trial(
    doc: &mut Document,
    trial: usize,
    source: usize,
) -> EditResult {
    check_trial(doc, trial)?;
    check_trial(doc, source)?;
    if source == trial {
        return Err(EditError::Invalid(
            "a trial cannot copy its markers from itself".to_owned(),
        ));
    }
    let src = Arc::clone(&doc.project.trials[source]);
    keeping_bodies_current(doc, trial, &[], |doc| {
        let mut messages = Vec::new();
        if doc.project.trials[trial].is_copy_from_default != src.is_default {
            trial_mut(doc, trial).is_copy_from_default = src.is_default;
        }
        for (i, m) in src.markers.iter().enumerate() {
            if i >= doc.project.trials[trial].markers.len() {
                add_marker(doc, trial);
            }
            let marker = Arc::make_mut(&mut trial_mut(doc, trial).markers[i]);
            if let Some(r) = m.reference_3d {
                marker.reference_3d = Some(r);
            }
            marker.description.clone_from(&m.description);
            marker.max_penalty = capped_penalty(m.max_penalty);
            marker.method = m.method;
            marker.size_override = m.size_override;
            marker.threshold_offset = m.threshold_offset;
        }
        for (i, b) in src.rigid_bodies.iter().enumerate() {
            if i >= doc.project.trials[trial].rigid_bodies.len() {
                add_rigid_body(doc, trial);
            }
            copy_data(doc, trial, i, b);
        }
        while doc.project.trials[trial].rigid_bodies.len() > src.rigid_bodies.len() {
            let last = doc.project.trials[trial].rigid_bodies.len() - 1;
            messages.extend(remove_rigid_body(doc, trial, last));
        }
        while doc.project.trials[trial].markers.len() > src.markers.len() {
            let last = doc.project.trials[trial].markers.len() - 1;
            remove_marker(doc, trial, last);
        }
        Ok(outcome(messages))
    })
}

/// E72 File > Import > Trial from xma-file: the named trials of another project file, in
/// the order given, each read as loading reads a trial (the after-load steps of
/// [`Document::from_loaded`] for it) and flagged for recomputation, then appended. A
/// Default trial, when the project has one, replaces it when `replace_default` is set; when
/// it is not, it is skipped and the trials after it are imported (ledger F31, D20, fixed in
/// both modes: XMALab 3 abandons them). After a Default trial is imported, it is applied to the trials linked to
/// it ("Apply to trials", E27). `Invalid` when a name is not in the file.
///
/// A trial whose name the project already has gets a free one, "Trial 1 (2)", and a message
/// says so (ledger F90; XMALab 3 mode: it keeps its name, and the two trials then share a
/// folder of the saved file). So does an ordinary trial named "Default" (ledger F93), and
/// one the project has when the Default trial is imported. What the reader had to say about
/// an imported trial is among the messages (not in the XMALab 3 mode).
///
/// A file whose project has another number of cameras is `Rejected` in both modes, with a
/// sentence giving both counts (ledger F33): the C++ builds the trial with this project's
/// cameras and reads each marker's 2D rows for that many cameras, so with fewer cameras in
/// the file it reads past the rows (and finds no video list for the extra camera, whose
/// `filenameList.at(0)` is out of range), and with more it drops the other cameras' data.
///
/// Ported from ui/MainWindow.cpp, MainWindow::on_actionImportTrial_triggered
/// (`:2146-2200`), ui/ProjectFileIO.cpp, ProjectFileIO::loadTrials (`:388`), and
/// core/Project.cpp, Project::addTrial and Project::replaceTrial (`:264-281`). Checking the
/// image paths, binding textures and re-entering the workspace (which updates the active
/// trial) are the interface's.
pub(super) fn import_trials(
    doc: &mut Document,
    path: &Path,
    trials: &[String],
    replace_default: bool,
) -> EditResult {
    let loaded = read_other(doc, path, doc.session().disable_image_search)?;
    let (theirs, ours) = (loaded.project.cameras.len(), doc.project.cameras.len());
    if theirs != ours {
        return Err(EditError::Rejected(format!(
            "The trials of {} were recorded with {theirs} camera{}, but this project has {ours} camera{}. A trial can only be imported from a project with the same number of cameras.",
            path.display(),
            if theirs == 1 { "" } else { "s" },
            if ours == 1 { "" } else { "s" },
        )));
    }
    let mut picked = Vec::new();
    for name in trials {
        let Some(k) = loaded.project.trials.iter().position(|t| &t.name == name) else {
            return Err(EditError::Invalid(format!(
                "{}: no trial named \"{name}\"",
                path.display()
            )));
        };
        picked.push(k);
    }
    let compat = doc.compat();
    let mut messages = Vec::new();
    for k in picked {
        let mut trial: Trial = loaded.project.trials[k].as_ref().clone();
        // The after-load steps of Document::from_loaded, for this trial.
        for m in &mut trial.markers {
            update_mean_size(Arc::make_mut(m), compat.size_range_from_sum);
        }
        for b in &mut trial.rigid_bodies {
            let initialised = b.references_set != 0;
            if b.initialised != initialised {
                Arc::make_mut(b).initialised = initialised;
            }
        }
        if compat.poses_at_load {
            let mut tmp = doc.project.clone();
            tmp.trials = vec![Arc::new(trial)];
            reset_references_at_load(&mut tmp, compat);
            trial = tmp.trials[0].as_ref().clone();
        }
        if !compat.imported_trial_keeps_taken_name && !trial.is_default {
            let reserved = trial.name == DEFAULT_TRIAL_NAME;
            let taken = doc.project.trials.iter().any(|t| t.name == trial.name);
            if (reserved || taken)
                && let Some(name) = free_trial_name(doc, &trial.name, trials)
            {
                messages.push(format!(
                    "The trial \"{}\" of {} was imported as \"{name}\": {}.",
                    trial.name,
                    path.display(),
                    if reserved {
                        "that name is kept for the Default trial"
                    } else {
                        "the project already has a trial of that name"
                    }
                ));
                trial.name = name;
            }
        }
        let source = loaded.trial_sources.get(k).cloned().map(|mut s| {
            s.imported_from = Some(path.to_path_buf());
            s
        });
        let existing_default = doc.project.trials.iter().position(|t| t.is_default);
        if trial.is_default && (replace_default || existing_default.is_none()) {
            messages.extend(free_the_default_name(doc, trials));
        }
        let index = match (trial.is_default, existing_default) {
            (true, Some(d)) => {
                if !replace_default {
                    messages.push(format!(
                        "The Default trial of {} was not imported.",
                        path.display()
                    ));
                    continue;
                }
                doc.project.trials[d] = Arc::new(trial);
                let n = doc.project.trials.len();
                let extras = doc.extras_mut();
                if let Some(s) = source
                    && extras.trial_sources.len() == n
                {
                    extras.trial_sources[d] = s;
                }
                d
            }
            _ => {
                let n = doc.project.trials.len();
                doc.project.trials.push(Arc::new(trial));
                let extras = doc.extras_mut();
                if let Some(s) = source
                    && extras.trial_sources.len() == n
                {
                    extras.trial_sources.push(s);
                }
                n
            }
        };
        if !compat.frame_count_from_stored_path_only {
            // How its frames were counted (ledger F91), whose points it shows (F89), ...
            let about = xma_io::about_trial(&loaded.project.trials[k].name);
            for w in loaded.warnings.iter().filter(|w| w.starts_with(&about)) {
                messages.push(format!("{}: {w}", path.display()));
            }
        }
        doc.set_trial_requires_recomputation(index, true);
        if doc.project.trials[index].is_default {
            messages.extend(super::trials::apply_default_to_trials(doc)?.messages);
        }
    }
    Ok(outcome(messages))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_2d_are_read_as_the_cpp_with_d17_fixed() {
        // Two cameras, offset columns, a header, an empty line, a short row, an empty cell.
        let data =
            b"c1,c2, a_cam1_X ,a_cam1_Y,a_cam2_X,a_cam2_Y,b_cam1_X,b_cam1_Y,b_cam2_X,b_cam2_Y\n\
                     \n\
                     0,0,1,2,3,4,5,6,7,8\r\n\
                     0,0,NaN,2,3,4,,6,7,8\n\
                     0,0,1,2\n";
        let f = parse_points_2d(data, 2, true, true, false);
        assert_eq!(f.n_markers, 2);
        assert_eq!(f.names, Some(vec!["a".to_owned(), "b".to_owned()]));
        assert_eq!(f.rows, 3);
        assert_eq!(f.missing_fields, 3);
        let at = |m, c, fr| {
            f.points
                .iter()
                .find(|p| (p.marker, p.camera, p.frame) == (m, c, fr))
        };
        assert_eq!(at(0, 0, 0).map(|p| (p.x, p.y)), Some((1.0, 2.0)));
        assert_eq!(at(1, 1, 0).map(|p| (p.x, p.y)), Some((7.0, 8.0)));
        assert!(at(0, 0, 1).is_none(), "NaN");
        assert!(at(1, 0, 1).is_none(), "empty cell");
        assert_eq!(at(0, 0, 2).map(|p| (p.x, p.y)), Some((1.0, 2.0)));
        assert!(at(0, 1, 2).is_none(), "short row");
        // XMALab 3 reads the empty cell as 0.
        let f = parse_points_2d(data, 2, true, true, true);
        assert_eq!(
            f.points
                .iter()
                .find(|p| (p.marker, p.camera, p.frame) == (1, 0, 1))
                .map(|p| (p.x, p.y)),
            Some((0.0, 6.0))
        );
    }

    #[test]
    fn a_first_line_shorter_than_the_offset_adds_no_marker() {
        let f = parse_points_2d(b"1\n1,2,3\n", 2, true, false, false);
        assert_eq!(f.n_markers, 0);
        assert!(f.points.is_empty());
        assert_eq!(f.rows, 2);
    }
}
