//! The format of edit scripts, printed by `xma edit --script-help`: what
//! [`xma_engine::edit::script::parse_line`] reads.

use xma_model::{SETTING_NAMES, SettingKind};

/// A line that starts with two spaces and a capital is an operation with its fields; a field
/// that may be left out is in brackets.
const SCRIPT_HELP: &str = "\
The format of edit scripts (xma edit --script)

One operation per line: its name, then its fields as key=value, separated by spaces. Empty
lines and lines that start with # are skipped. For example:

    # Marker 4, camera 2, frame 11 as the window numbers them:
    SetPoint trial=0 marker=3 camera=1 frame=10 x=540.25 y=456 status=60
    SetMarkerDescription trial=0 marker=3 description=left%20femur

Numbering: trials, markers, rigid bodies, cameras, events, calibration images and frames are
numbered from 0, one less than in the window, in exported files and in the options of the
other commands. Only the frame of SetStartFrame and SetEndFrame is numbered from 1. The
notes that xma edit prints after an operation are numbered from 0 too. An operation that
removes or adds something changes the numbers for the lines after it.

Values:
    text and paths      a space is written %20, a percent sign %25, a comma within a list %2C
    paths               relative to the script's folder, or absolute
    markers, trials     a list, separated by commas: markers=0,1,5
    cameras             all, or one camera
    first, last         a range of frames, both included
    yes or no           true or false
    color               #rrggbb
    x, y                pixels, from 0 at the centre of the top-left pixel
    status              0 undefined, 10 predicted, 20 interpolated, 40 tracked,
                        45 tracked and optimized, 50 set, 55 set and optimized, 60 manual,
                        65 manual and optimized, -10 lost, -20 deleted, -30 untrackable
    method              of a marker: 0 default X-ray marker, 1 blob detection, 2 white
                        marker, 3 corner detection, 4 no detection, 5 X-ray marker (centre of
                        mass), 6 white blob detection
                        of SetInterpolation: 0 none, 10 repeat, 20 linear, 30 cubic
In the list, a field in brackets may be left out: the value stays as it is, unless the
operation says otherwise.

Points:
  SetPoint trial marker camera frame x y status
      Sets a 2D point.
  SetDetectedPoint trial marker camera frame x y size status
      Sets a 2D point and the marker's size there.
  PlacePoint trial camera frame x y placement=add_next [active]
      A click that sets the next marker without a point there, looking from marker active on.
  PlacePoint trial camera frame x y placement=detect marker
      A click that sets this marker at what is detected there; placement=manual sets it as
      given. PlacePoint and RefinePoints read the trial's images.
  RefinePoints trial markers first last which
      The polynomial refinement; which: 0 set and tracked points, 1 tracked only, 2 all.
  ResetFrames trial markers cameras first last untrackable
      Deletes the points of these frames, or with untrackable=true marks them untrackable.
  ResetAboveError trial threshold target=marker marker cameras
      Deletes a marker's points with a reprojection error above the threshold.
  ResetAboveError trial threshold target=body body kind [error]
      Deletes the points of a body's markers in the frames where the body's error is above
      it; kind: 0 unfiltered, 1 filtered, 2 the larger; error: 0 3D (when left out), 1 2D.
  SwapMarkerData trial marker other cameras first last
      Exchanges the tracked data of two markers.
  SetInterpolation trial marker first last method
      Sets how gaps in these frames are filled.
  Interpolate trial markers
      Fills the gaps by each frame's interpolation method.

Markers:
  AddMarker trial
  RemoveMarkers trial markers
  SetMarkerCount trial count
  SetMarkerDescription trial marker description
  SetMarkerMethod trial markers method
      Sets the detection method of several markers.
  SetMarkerProperties trial marker [method] [threshold_offset] [size_override] [max_penalty]
      The Marker dialog; size_override -1 for none.
  ImportMarkersCsv trial path update_existing
      Markers from a CSV file: added, or with true the existing ones updated in order.
  ImportMarkersFromProject trial path source_trial
      Markers and bodies of a trial, given by its name, of another project file.
  CopyMarkersFromTrial trial source
      Markers and bodies of trial number source of this project.
  RenameMarkersFromCsv trial path
  Import2dPoints trial files distorted count_from_one y_up header offset_columns status_set
      2D points from files, separated by commas. The other fields are true or false: the
      points are distorted; coordinates count from 1; y goes up; the file has a header line;
      it has offset columns; points become set (true) or tracked (false).

Rigid bodies:
  CreateRigidBody trial markers
  SetRigidBodyCount trial count
  MoveMarkersToBody trial markers [body]
      Without body: out of the bodies they are in.
  SetBodyDescription trial body description
  SetBodyCorrespondences trial body markers
      The markers of the body's reference points, in the order of these points.
  SetBodyReferencesFromFile trial body path
  SetBodyReferencesFromFrame trial body frame
  ResetBodyReferences trial body
      Back to the references of the markers.
  SetBodyOptimized trial body optimized
      References optimized from the tracked points, or not.
  UpdateBodyOptimized trial body
  SetBodyVisible trial body visible
  SetBodyColor trial body color
  SetBodyMesh trial body [path]
      Without path: the mesh is removed.
  SetBodyDrawMesh trial body draw
  SetBodyMeshScale trial body scale
  SetBodyCutoffOverride trial body enabled cutoff_frequency
  AddVirtualPoint trial body name reference_file input=body input_body [driver_file]
      A virtual point moved by body input_body; without driver_file the reference file is
      used for both bodies.
  AddVirtualPoint trial body name reference_file input=coordinates file
      A virtual point moved by a file of coordinates, one line per frame.
  ClearVirtualPoints trial body
  RecomputeBodies trial

Events:
  AddEvent trial name
  RemoveEvent trial event
  SetEventFrames trial first last on
      Marks (true) or unmarks (false) the frames in every event that is drawn.
  SetEventColor trial event color
  SetEventDraw trial event draw

Trials:
  SetTrialProperties trial [recording_speed] [cutoff_frequency] [interpolate_3d] [reference_calibration] [force_update]
      The Trial dialog; force_update=true recomputes the whole trial.
  SetStartFrame trial frame
  SetEndFrame trial frame
      The first and last frame in use, numbered from 1.
  DeleteTrials trials
  UnlinkFromDefault trial
  ApplyDefaultToTrials
      Copies the Default trial's markers and bodies to every trial linked to it.
  ImportTrials path trials replace_default
      Trials, given by their names, of another project file; replace_default=true also takes
      its Default trial.

The script itself:
  Save name
      Saves the project under this name in the folder given with --out-dir, which is made
      when it is missing.
  Dump name
      Only reported.

Settings:
  SetSettings NAME=VALUE ...
      Changes settings that the project stores. Names and kinds of value:
";

/// The whole text, with the settings [`SETTING_NAMES`] lists.
pub fn text() -> String {
    let mut out = SCRIPT_HELP.to_owned();
    for (name, kind) in SETTING_NAMES {
        let kind = match kind {
            _ if name.starts_with("Merge") => "no longer used",
            SettingKind::Bool => "true or false",
            SettingKind::Int => "a whole number",
            SettingKind::Float => "a number",
        };
        out.push_str(&format!("        {name:<35}{kind}\n"));
    }
    out
}
