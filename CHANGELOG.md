# Changes

## 0.2.0

- **Wrong frames in some videos (also in version 0.1.0).** In some kinds of
  video, going to a frame showed a neighbouring one, and the frames after it
  stayed off by as much until the next jump. Tracking used the same wrong
  frames as the view, so nothing looked wrong. Reading forward from frame 1
  was right.
  - AVI files compressed with anything but MJPEG (H.264, DivX, Xvid, HuffYUV,
    FFV1 and all others), or uncompressed other than grey, 24-bit or 32-bit
    RGB. With B-frames (usual for H.264, Xvid and DivX): 1 to 3 frames early
    at every frame rate, and near the start of a file with close keyframes up
    to about 40 late. Without: one frame early at many frame rates, 24, 29.97,
    30, 60, 120 and 240 among them.
  - All `.mpg` and `.vob` files: 1 early to 2 late.
  - MP4 and MOV files whose time unit is one whole frame (rare), and MKV files
    above 1000 frames per second: one early.
  - Not affected: AVI files in MJPEG or uncompressed in grey, 24-bit or 32-bit
    RGB, `.cine`, image sequences, and other MP4, MOV, MKV, TS and WMV files.
  - If you tracked in an affected video, go through the trial again and
    compare the points with the images. The
    [Troubleshooting](https://github.com/pfalkingham/RustXMALab/wiki/Troubleshooting)
    page says how to find out what a video is.
- macOS: the program no longer quits suddenly when a file dialog (Open, Save,
  choose files or folder) is resized, or has a file dragged onto it, while it
  is open.
- Video frames kept in memory: up to 4 GB at first (was 1 GB), set in
  Settings > General, "Keep up to N GB of video frames in memory".
- The trial's frames, from its start frame to its end frame, are read into that
  memory in the background, so scrubbing is smooth from the first pass. It
  pauses during tracking and other jobs and can be switched off in Settings >
  General.
- Dragging the frame slider over frames that are not in memory yet: the camera
  views now follow the drag, showing the newest frame that has arrived. Before,
  they stood still until the slider stopped.
- The image filter of Display Options ("filter images") is about three times
  as fast, with the same picture, so stepping and dragging are smoother with it
  on.
- The Console says when a trial's images need more memory than is set in
  Settings > General.
- Display Options: a "Strength" slider under "filter images" sets how much of
  the image filter the camera views show, from the images as recorded (0 %) to
  the filter as set (100 %, as before). Exported images are not affected
  unless you ask for it (next item).
- File > Export > Undistorted Trial images: with "filtered" chosen, a new check
  box, "follow the Display Options strength", applies the filter as strongly as
  the Strength slider is set, so the exported images match the views. Unticked,
  as before, the full filter is used.
- Display Options scrolls when its panel is too low to show every control.
- Settings > General: the check box for File > Export > All Trials for External
  is now labelled with the menu item's name, without a stray quote mark or a
  request to restart (none is needed).
- Projects saved by early versions of XMALab, which do not store a trial's
  number of frames or recording speed, now open with the frame count and rate
  of the trial's first video, as XMALab reads them. They opened with no frames
  before, so nothing in such a trial could be tracked.
- Export to Blender: the cameras are locked, and each image plane moves only
  toward or away from its camera (grab it and move it), growing or shrinking to
  keep filling the view, as in the XROMM Blender tools. Its SID property shows
  its distance from the camera.
- Multi-camera tracking follows the whole animal's movement: when most markers in
  a camera jump by the same amount at once (a sudden start or change of speed),
  every marker's search follows that jump, so they are no longer all lost
  together. On by default; untick "Follow the whole body's movement" on the
  Marker tracking page to turn it off.
- Multi-camera tracking follows markers whose shadows join into one shape that
  is not two round dots, such as two pins crossing. A marker's position there
  is taken from its own picture and kept only if another camera agrees. Before,
  such markers were lost in that camera for as long as the shapes were joined,
  and the middle of the joined shape was sometimes written as a point. On one
  trial with two pins joined for about 240 frames, the two markers are now
  followed through about 90 % of them (about 75 % before). Points placed this
  way are less exact than ordinary ones. On by default; untick "Follow markers
  through joined shapes" on the Marker tracking page to turn it off.
- Export to Blender: a bone mesh is now hidden at frames where its body has no
  pose. Before, only the body's axes were hidden, and the mesh stayed in view,
  gliding between the poses on either side of the gap. Export such a trial
  again.
- Export to Blender: long trials are built in seconds. The time used to grow
  with the square of the number of frames, and a trial of well over 10,000
  frames could reach the time limit and leave no .blend file.
- Export to Blender: running the script again in the same Blender file shows
  the pictures as they are now on disk, and packing still images works from
  any folder.
- Filtered rigid-body transformations are right for a body that stays near, or
  swings back through, the position its reference was taken from ("Set Body
  from Frame"). The filter could throw such a body far off for many frames
  around; the unfiltered transformations were right. Export filtered
  transformations of such bodies again.
- Filtered rigid-body transformations are right for a body that turns a full
  360 degrees or more from its reference position. The filter could leave it up
  to 180 degrees wrong there. Rotations are now smoothed as quaternions, and the
  position at the body's centre. Export filtered transformations of such bodies
  again. For other bodies the filtered numbers change slightly: on the pig
  example at 20 Hz by at most 0.002 degrees and 0.006 cm, more for a fast
  movement filtered at a low cutoff. Frames where a body turns too fast for the
  cutoff (more than about 1.7 turns a second for every Hz) keep their unfiltered
  transformation. Unfiltered transformations and the file format are unchanged.
- Answering Yes when leaving the Undistortion workspace with changes now also
  calibrates the cameras again and recomputes the trials, as "recompute
  undistortion" does. Before, 3D points stayed on the old undistortion without
  a word.
- Rigid-body poses are optimized also when a camera is the origin of the world
  (an external calibration with no rotation) and at the frame a body's
  reference was taken from. They were silently left as the 3D fit gave them.
- Points panel, right-click menu: "Save the 3D data of selected points" and
  "Save the transformation of selected rigid bodies" can be chosen. They were
  always grey.
- Ctrl+X closes the dataset, and Shift+Delete works on Windows. Neither did
  anything.
- A click that only closes an open menu or drop-down list no longer moves the
  active marker in the view under it.
- With the Plot or another panel in its own window, holding Shift while
  stepping through frames selects a range in the plot, whichever window has
  the keyboard.
- On a slow disk, a click made before the new frame's picture has appeared no
  longer sets a point from the old picture. The view shows "Loading frame N"
  when the wait is noticeable.
- Import 2D Points, Import CSV, Set Body from File and Add virtual point no
  longer read text as 0. In 2D points, `NA`, `N/A`, `#N/A`, `NaN` in any case
  and empty cells mean "no point"; any other text stops the import with a
  message naming the file, line and column.
- Import 2D Points, Import CSV and Add virtual point refuse a file whose
  columns do not fit, when the header or the number of columns shows it (a
  frame column, row names, a file made with another number of cameras, 3D
  points imported as 2D points, semicolons for commas), and say what they
  expected.
- A refused import file is always reported in a message window; some refusals
  (too few values, infinite numbers) were only written to the Console.
- CSV exports put a marker's or body's name in quotes when it holds a comma, a
  quote or a line break, so column labels stay over their columns. The
  imports, and Rename, read such names.
- Rename from CSV skips a header line and stops with a message at any later
  line that does not start with a marker number.
- `xma edit` and `xma calibrate` end with status 1 when an operation of the
  script was not applied. The others are still applied and saved, also after a
  `Save` in the script that failed. A mistyped setting in a `calibrate` script
  counts as not applied.
- `Save` in a script of `xma edit` or `xma calibrate` makes the `--out-dir`
  folder when it is missing.
- `xma calibrate`: `ExportMayaCams2` in a script writes the MayaCams files
  into the `--out-dir` folder. It reported them as written before, but wrote
  none.
- `xma edit --script-help` prints the format of edit scripts. The help of
  `edit` and `calibrate` says that scripts number markers, cameras, trials and
  frames from 0.
- `xma track` refuses `--markers` with a kind that tracks every marker, checks
  that the output file can be written before it starts (an existing file that
  is read-only is refused), and saves what it tracked when a later frame
  cannot be read.
- `xma`: every command that saves a project names the files that could not be
  stored in it and then ends with status 1.
- `xma export trial-images` and `all-trials` end with status 1 when an image
  or file was not written.
- Undistorted trial images as AVI: a frame that cannot be read no longer moves
  the later frames; the frame before it is shown in its place.
- `xma import-portal` refuses `--metadata-only` together with `--delete`,
  which deleted the download without taking its videos.
- Windows: the programs no longer need the Visual C++ Redistributable.
- Linux: the `.deb` installs the system libraries that the window and the file
  dialogs need.
- Names that made a save lose data are now stored: accented and other letters
  in the names of trials, images and events ("Flügel 1" made a project that
  did not open again; most such projects now open), an event called
  "swing/stance", and a rigid body called "Femur [L]", which lost its markers.
  Two trials of the same name are refused when saving, with a sentence,
  instead of one replacing the other; a project that already has them opens,
  with one of them renamed. If a save still has to leave a file out, it says
  which and why.
- Importing a trial whose name the dataset already has (every dataset tends to
  have a "Trial 1") no longer loses one of the two at the next save: the
  imported trial gets a free name, "Trial 1 (2)", and the Console says so.
- Projects saved by early versions of XMALab without a number of frames now
  open in full when their videos have moved, for example to another computer:
  the videos are looked for beside the project, and without them the frames
  are counted from the marker data. Where a trial has no marker data, a video
  found this way is used with a warning that it may be another trial's.
  Projects that this program saved with 0 frames for that reason open right
  again.
- New dataset: an undistortion grid and a calibration image (or two
  calibration images) with the same file name in different folders are no
  longer mixed up. The second is stored under a name of its own, such as
  `cam1_grid.tif`.
- A trial named "Default" keeps its videos when the dataset is opened again;
  before, it was taken for the Default trial. New trials cannot be given that
  name, because XMALab 3 cannot open them properly, and a trial that has it is
  renamed when the Default trial is added or imported.
- Importing a trial also tells what opening its file would: how its frames
  were counted, or that it shows the points of another trial of the same name.
- Save subdataset as proposes `<name>_subset.xma` and no longer accepts the
  open dataset's own file, which deleted the other trials.
- The program asks before it replaces a file when it added `.xma` or `.csv` to
  the name you typed, and before an export into a folder, Denoise Images or
  Undistort sequence replaces files there ("12 files in ... will be
  replaced").
- Save asks first when the dataset's file has been changed by another window,
  person or program since you opened it: replace it, save under another name,
  or cancel.
- Recovery copies: a second window no longer overwrites or deletes the copy of
  the first, and a window whose copy is gone writes it again. All copies found
  are offered when you open a dataset, with their time, also older ones;
  copies of datasets never saved are offered when you start the program
  without a dataset. "Open saved version" deletes none: they are kept as
  `<name>.recovery.old.xma`, `<name>.recovery.old-2.xma` and so on until you
  delete them.
- "Save changes?" says when the unsaved work came from a recovery copy, which
  "Don't Save" removes.
- `pig.zip` and `pig.xma` in one folder no longer share a recovery copy.
- Saving a dataset opened through a symbolic link writes the file it leads to;
  the link was replaced before.
- When a dataset's folder was renamed or removed while it is open, the program
  says so instead of making the old folder again for its recovery copy.
- When a save has to leave files out, a dialog names them and the dataset
  stays open. If a dataset cannot be saved as it is, the first autosave says
  so.
- Undo and Redo no longer make the rigid bodies of the trial on screen
  disappear.
- Long messages are wrapped. With a long file path, the end of the message and
  its OK button could lie outside the window.
- Multi-camera tracking takes the points you set by hand into account for the
  other markers, also when you track the selected markers only. A marker is no
  longer put on a dot where you set another marker, unless the two touch there
  or your point is more than 1.5 pixels from the dot's centre; and markers set
  by hand can help to find a lost marker beside them.
- Videos with damaged frames (any video read through FFmpeg): a damaged frame
  shifted all later frames by one or more. Now it is unreadable and the later
  ones keep their numbers. In an AVI with B-frames a few frames around it are
  unreadable too, because it cannot be told which is which. In `.mpg`, `.ts`
  and `.mkv` files damage can remove a frame from the file's own list; then
  the later frames still count less.
- Images written again under the same names (Denoise Images twice into one
  folder, images exported again) are read again, instead of the old pictures
  being shown and tracked.
- After a disk or network folder was away for a moment, its frames are read
  again by themselves; the project need not be reopened. Image files missing
  from a sequence no longer hold up background reading.
- Image sequences saved in RGB: the camera views follow tracking with the
  visual filter off.

## 0.1.0

The first public release.

- Everything XMALab 3 does in daily use: building a dataset from raw files or an
  XMA Portal download, undistortion, cube and checkerboard calibration, trials,
  marker tracking and editing, rigid bodies, filtering, denoising, the plots and
  the 3D world view, and XMALab 3's exports apart from XROMM VR, DLT, MayaCam
  version 1 and the XRayProject Matlab format.
- Projects are XMALab 3's `.xma` files, readable by both programs.
- New: multi-camera tracking, undo and redo, autosaved recovery copies, settings
  stored in the project, tracking at full bit depth, and export to Blender.
- Known faults of XMALab 3 are fixed; [Coming from XMALab 3](docs/for-xmalab-users.md)
  lists every difference.
- Downloads for Windows (x86_64: a setup program and a zip), macOS (Apple
  Silicon: a disk image with the app) and Linux (x86_64: an AppImage, a `.deb` and an archive). Only the
  Linux build has been tried; the Windows installer and the macOS app are not
  yet signed.
