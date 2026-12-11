# Changes

## Unreleased

- macOS: the program no longer quits suddenly when a file dialog (Open, Save,
  choose files or folder) is resized, or has a file dragged onto it, while it
  is open.
- Video frames kept in memory: up to 4 GB at first (was 1 GB), set in
  Settings > General, "Keep up to N GB of video frames in memory".
- The trial's frames, from its start frame to its end frame, are read into that
  memory in the background, so scrubbing is smooth from the first pass. It
  pauses during tracking and other jobs and can be switched off in Settings >
  General.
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
