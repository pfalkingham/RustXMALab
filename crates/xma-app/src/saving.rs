//! Saving the document: Save, Save As and Save subdataset as on a worker thread, autosave
//! to a recovery file, and the file dialogs they use.
//!
//! Ported from ui/MainWindow.cpp, MainWindow::saveProject (`:971-995`), saveProjectAs
//! (`:997-1053`) and saveProjectFinished (`:1222-1229`), with the differences of parity
//! ledger U53 and U54:
//!
//! - The archive is written by a **copy** of the document (`Document` shares its parts, so
//!   the copy is cheap) on a worker thread while the Progress panel shows "Save dataset as
//!   <file>" and the window is disabled, as in XMALab 3. When the worker finishes, the
//!   session's document takes the saved state and is marked saved at the revision that was
//!   written ([`SaveJob::revision`]).
//! - The file is written to a temporary file next to the target and moved into place only
//!   when complete (`xma_io::project_write`), so a failed save leaves the previous file as
//!   it was. A failure is reported in the error dialog and the Console, and the document
//!   keeps its file name and its modified state (XMALab 3 reports from the worker thread and
//!   goes on as if the save had worked, `docs/cpp-editing.md` D8).
//! - A file that changed on disk since the window opened or saved it is not replaced without
//!   a question ([`FileStamp`], ledger U187), nor is one whose name the program completed
//!   after the system's dialog had asked ([`complete_name`], U186).
//! - **Autosave** (not in XMALab 3): while the document is modified, a copy is written every
//!   `AutosaveMinutes` minutes (default 5, 0 switches it off) to its recovery file
//!   ([`recovery_path`]), on a worker thread and without the Progress panel. The recovery
//!   file is removed after a successful save and when the project is closed without unsaved
//!   changes. At each interval the copy of unsaved work is looked for, and written again
//!   when it is not this window's any more, also without a new change.
//! - **Whose copy it is** (ledger U188): the program never removes or overwrites a recovery
//!   copy that this window did not write ([`Autosave::own`]) and that the user has not
//!   decided about. A name taken by another copy is left to it (`pig.recovery-2.xma` is the
//!   next). Opening a project offers every copy found ([`recoveries`]); those declined are
//!   kept as `pig.recovery.old.xma`, `pig.recovery.old-2.xma`, ... ([`decline_recoveries`])
//!   and removed by nobody but the user: no rule was found that tells a copy without unsaved
//!   work from one with it. Copies of datasets never saved are each of another dataset, and
//!   are offered and declined one by one.

use std::hash::Hasher;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use xma_engine::{Document, SaveOptions, SaveReport, SaveTime};

use crate::jobs::{JobHandle, Jobs, Polled, Worker};

/// Default of the `AutosaveMinutes` setting.
pub const DEFAULT_AUTOSAVE_MINUTES: u32 = 5;

/// What is written to the recovery file's name between the project's base name and `.xma`.
pub const RECOVERY_SUFFIX: &str = ".recovery.xma";

/// The name of the recovery file of a project never saved, in the settings folder.
pub const UNTITLED_RECOVERY: &str = "untitled.recovery.xma";

/// The recovery file of a project: next to the project file, the base name followed by
/// `.recovery.xma` (`pig.xma` → `pig.recovery.xma`), so that relative video paths and the
/// search for missing videos work for it as for the project. A dataset of another extension
/// keeps it in the name (`pig.zip` → `pig.zip.recovery.xma`): `pig.zip` beside `pig.xma` is
/// another dataset. A project never saved uses `untitled.recovery.xma` in the settings
/// folder (`config_dir`); `None` when there is none.
#[must_use]
pub fn recovery_path(project: Option<&Path>, config_dir: Option<&Path>) -> Option<PathBuf> {
    match project {
        Some(p) => {
            let name = p.file_name()?.to_string_lossy().into_owned();
            let base = match name.rsplit_once('.') {
                Some((b, ext)) if ext.eq_ignore_ascii_case("xma") => b,
                _ => name.as_str(),
            };
            Some(p.with_file_name(format!("{base}{RECOVERY_SUFFIX}")))
        }
        None => config_dir.map(|d| d.join(UNTITLED_RECOVERY)),
    }
}

/// The name of the `n`-th recovery copy (from 1), `first` being [`recovery_path`]:
/// `pig.recovery.xma`, `pig.recovery-2.xma`, ...
fn numbered_recovery(first: &Path, n: u32) -> PathBuf {
    if n <= 1 {
        return first.to_path_buf();
    }
    recovery_with_ending(first, &format!("-{n}.xma"))
}

/// The `n`-th name (from 1) for the declined recovery copies: `pig.recovery.old.xma`,
/// `pig.recovery.old-2.xma`, ...
#[must_use]
pub fn old_recovery(first: &Path, n: u32) -> PathBuf {
    if n <= 1 {
        return recovery_with_ending(first, ".old.xma");
    }
    recovery_with_ending(first, &format!(".old-{n}.xma"))
}

/// `pig.recovery.xma` with its `.xma` replaced.
fn recovery_with_ending(first: &Path, ending: &str) -> PathBuf {
    let name = first.file_name().unwrap_or_default().to_string_lossy();
    let stem = name.strip_suffix(".xma").unwrap_or(&name);
    first.with_file_name(format!("{stem}{ending}"))
}

/// What a recovery copy's file name says: the project's base name, and the copy's number
/// (`None`: a declined copy, `.old`). `None` for any other name.
fn parse_recovery(name: &str) -> Option<(&str, Option<u32>)> {
    let (stem, ext) = name.rsplit_once('.')?;
    if !ext.eq_ignore_ascii_case("xma") {
        return None;
    }
    let (base, tail) = stem.rsplit_once('.')?;
    let tail = tail.to_ascii_lowercase();
    if tail == "recovery" {
        return Some((base, Some(1)));
    }
    if let Some(n) = tail.strip_prefix("recovery-") {
        let n: u32 = n.parse().ok()?;
        return (n > 1).then_some((base, Some(n)));
    }
    let (base, recovery) = base.rsplit_once('.')?;
    let old = tail == "old"
        || (tail.strip_prefix("old-")).is_some_and(|n| n.parse::<u32>().is_ok_and(|n| n > 1));
    (old && recovery.eq_ignore_ascii_case("recovery")).then_some((base, None))
}

/// The base name (`pig` of `pig.xma` and of `pig.zip`) of the project a file is a recovery
/// copy of (declined ones included), by its name; `None` when it is not named like one. A
/// dataset is not saved under such a name: the program removes these files.
#[must_use]
pub fn recovery_copy_of(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_string_lossy();
    let (base, _) = parse_recovery(&name)?;
    let base = match base.rsplit_once('.') {
        Some((b, ext)) if ext.eq_ignore_ascii_case("zip") => b,
        _ => base,
    };
    Some(base.to_owned())
}

/// A recovery copy found beside a project (or, for a dataset never saved, in the settings
/// folder).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveryCopy {
    pub path: PathBuf,
    /// When it was written.
    pub modified: Option<SystemTime>,
    len: u64,
}

impl RecoveryCopy {
    /// `None` when there is no such file, or an empty one (a name another window has just
    /// taken, [`claim_name`]).
    fn read(path: PathBuf) -> Option<RecoveryCopy> {
        let m = std::fs::metadata(&path).ok()?;
        (m.is_file() && m.len() > 0).then(|| RecoveryCopy {
            path,
            modified: m.modified().ok(),
            len: m.len(),
        })
    }
}

/// Every recovery copy of a project, the newest first; `first` is its [`recovery_path`].
/// Declined copies are not among them.
#[must_use]
pub fn recoveries(first: &Path) -> Vec<RecoveryCopy> {
    let name = first.file_name().unwrap_or_default().to_string_lossy();
    let Some((base, _)) = parse_recovery(&name) else {
        return Vec::new();
    };
    // By number, so that the names looked for are this project's where letter case matters.
    let mut numbers = std::collections::BTreeSet::from([1]);
    let dir = first.parent().filter(|d| !d.as_os_str().is_empty());
    if let Ok(entries) = std::fs::read_dir(dir.unwrap_or(Path::new("."))) {
        for e in entries.flatten() {
            if let Some((b, Some(n))) = parse_recovery(&e.file_name().to_string_lossy())
                && b.to_lowercase() == base.to_lowercase()
            {
                numbers.insert(n);
            }
        }
    }
    let mut found: Vec<RecoveryCopy> = numbers
        .into_iter()
        .filter_map(|n| RecoveryCopy::read(numbered_recovery(first, n)))
        .collect();
    found.sort_by_key(|c| std::cmp::Reverse(c.modified));
    found
}

/// Removes a recovery file; a missing file is not an error.
pub fn remove_recovery(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// The user does not want these copies: each is renamed to the first free
/// [`old_recovery`], the last in `copies` first (they come the newest first), so that none is
/// lost: they may be work of a crash, or of a window still open. The program does not remove
/// them. A copy written since it was offered is another window's newer work, which the user
/// has not seen: it stays.
///
/// # Errors
/// When a copy cannot be renamed.
pub fn decline_recoveries(first: &Path, copies: &[RecoveryCopy]) -> std::io::Result<()> {
    for c in copies.iter().rev() {
        if RecoveryCopy::read(c.path.clone()).as_ref() == Some(c) {
            let old = claim_name(|n| old_recovery(first, n))?;
            std::fs::rename(&c.path, &old).inspect_err(|_| {
                let _ = std::fs::remove_file(&old);
            })?;
        }
    }
    Ok(())
}

/// What a file was when it was read or written: its size and a hash of its contents. Its time
/// says nothing: a network or cloud folder may round it or write a file back unchanged, and
/// two versions of a dataset can have the same time and size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileStamp {
    len: u64,
    hash: u64,
}

impl FileStamp {
    /// # Errors
    /// When the file cannot be read.
    pub fn read(path: &Path) -> std::io::Result<FileStamp> {
        Ok(FileStamp {
            len: std::fs::metadata(path)?.len(),
            hash: hash_contents(path)?,
        })
    }

    /// Whether the file is still what it was.
    ///
    /// # Errors
    /// When the file cannot be read (also when it is gone).
    pub fn matches(&self, path: &Path) -> std::io::Result<bool> {
        Ok(std::fs::metadata(path)?.len() == self.len && hash_contents(path)? == self.hash)
    }
}

fn hash_contents(path: &Path) -> std::io::Result<u64> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = std::hash::DefaultHasher::new();
    let mut part = vec![0; 1 << 16];
    loop {
        match file.read(&mut part)? {
            0 => return Ok(hasher.finish()),
            n => hasher.write(&part[..n]),
        }
    }
}

/// Whether two paths lead to one file: through links and relative parts, and, on Unix, also
/// under another name of the same file (another letter case where the file system ignores
/// it).
#[must_use]
pub fn same_file(a: &Path, b: &Path) -> bool {
    // A file that does not exist (yet) is known by its folder and name.
    let full = |p: &Path| {
        p.canonicalize().ok().or_else(|| {
            let p = std::path::absolute(p).ok()?;
            Some(p.parent()?.canonicalize().ok()?.join(p.file_name()?))
        })
    };
    if let (Some(x), Some(y)) = (full(a), full(b))
        && x == y
    {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(x), Ok(y)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            return x.ino() != 0 && (x.dev(), x.ino()) == (y.dev(), y.ino());
        }
    }
    false
}

/// The extensions of a dataset; the first is the one added.
pub const DATASET_EXTENSIONS: [&str; 2] = ["xma", "zip"];

/// A file name from the system's save dialog, with the first of `extensions` appended unless
/// it ends in one of them (ignoring case; `ensureExtension` of ui/MainWindow.cpp). The second
/// value says that a file of the completed name exists: the system's dialog asked about the
/// name as typed, so the program has to ask before replacing that file (ledger U186).
#[must_use]
pub fn complete_name(path: PathBuf, extensions: &[&str]) -> (PathBuf, bool) {
    let lower = path.to_string_lossy().to_lowercase();
    if extensions.iter().any(|e| lower.ends_with(&format!(".{e}"))) {
        return (path, false);
    }
    let mut s = path.into_os_string();
    s.push(format!(".{}", extensions[0]));
    let path = PathBuf::from(s);
    let exists = path.exists();
    (path, exists)
}

/// Ported from ui/MainWindow.cpp, `ensureExtension` as `saveProjectAs` calls it: `.xma` is
/// appended when the name ends in neither `.xma` nor `.zip` (ignoring case).
#[must_use]
pub fn ensure_extension(path: PathBuf) -> PathBuf {
    complete_name(path, &DATASET_EXTENSIONS).0
}

/// Which save.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaveKind {
    /// File > Save dataset.
    Save,
    /// The same, over a file that changed on disk: "Replace it" was answered.
    Replace,
    /// File > Save dataset as: the document takes the new file name.
    SaveAs,
    /// File > Save subdataset as: these trials only; the document keeps its file name and
    /// its modified state.
    Subset(Vec<usize>),
}

/// Why nothing was saved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaveFailure {
    /// The file is not what this window opened or last saved (ledger U187).
    ChangedOnDisk,
    /// The error's text.
    Error(String),
}

/// What the save worker sends back.
pub struct SaveOutcome {
    pub path: PathBuf,
    pub kind: SaveKind,
    /// The document's revision when the copy was taken.
    pub revision: u64,
    /// The saved copy (with the file name and creation date the save set) and the report,
    /// or why there is none.
    pub result: Result<(Document, SaveReport), SaveFailure>,
    /// The file as written.
    pub stamp: Option<FileStamp>,
}

/// A save running on a worker thread.
pub struct SaveJob {
    worker: Worker<SaveOutcome>,
    pub path: PathBuf,
    pub revision: u64,
}

impl SaveJob {
    /// Starts writing `doc` (a copy of the session's document) to `path`. The progress job
    /// is "Save dataset as <file>" and disables the window, as in XMALab 3 (all three saves
    /// use that title). `known` is the project's file as this window last saw it, `None` when
    /// it saw none: "Save" writes nothing when there is another one now
    /// ([`SaveFailure::ChangedOnDisk`]); a file that is gone is written again.
    #[must_use]
    pub fn start(
        mut doc: Document,
        path: PathBuf,
        kind: SaveKind,
        known: Option<FileStamp>,
        recompute_when_saving: bool,
        jobs: &mut Jobs,
    ) -> SaveJob {
        let job = jobs.start(format!("Save dataset as {}", path.display()), false);
        let revision = doc.revision();
        let p = path.clone();
        let work = move |_: &JobHandle| {
            // (Something else than a file there: the save itself fails and says why.)
            let as_known = || known.is_some_and(|k| k.matches(&p).unwrap_or(false));
            if kind == SaveKind::Save && p.is_file() && !as_known() {
                return SaveOutcome {
                    path: p,
                    kind,
                    revision,
                    result: Err(SaveFailure::ChangedOnDisk),
                    stamp: None,
                };
            }
            let options = SaveOptions {
                recompute_when_saving,
                time: SaveTime::now(),
                trials: match &kind {
                    SaveKind::Subset(t) => Some(t.clone()),
                    _ => None,
                },
            };
            let result = match kind {
                SaveKind::Save | SaveKind::Replace => doc.save(&options),
                SaveKind::SaveAs | SaveKind::Subset(_) => doc.save_as(&p, &options),
            };
            SaveOutcome {
                stamp: FileStamp::read(&p).ok(),
                path: p,
                kind,
                revision,
                result: result
                    .map(|r| (doc, r))
                    .map_err(|e| SaveFailure::Error(e.to_string())),
            }
        };
        let worker = match Worker::spawn("xma-save", &job, work) {
            Ok(w) => w,
            // The closure is gone: poll reports the thread's failure.
            Err(e) => Worker::ready(
                job,
                SaveOutcome {
                    path: path.clone(),
                    kind: SaveKind::Save,
                    revision,
                    result: Err(SaveFailure::Error(format!(
                        "Cannot start the saving thread: {e}"
                    ))),
                    stamp: None,
                },
            ),
        };
        SaveJob {
            worker,
            path,
            revision,
        }
    }

    /// The finished save, if the worker is done. Ends the progress job.
    pub fn poll(&mut self, jobs: &mut Jobs) -> Option<SaveOutcome> {
        match self.worker.poll(jobs) {
            Polled::Done(r) => Some(r),
            Polled::Running => None,
            Polled::Stopped => Some(SaveOutcome {
                path: self.path.clone(),
                kind: SaveKind::Save,
                revision: self.revision,
                result: Err(SaveFailure::Error(
                    "The saving thread stopped unexpectedly.".to_owned(),
                )),
                stamp: None,
            }),
        }
    }

    /// Waits for the worker (tests).
    pub fn wait(&mut self, jobs: &mut Jobs) -> SaveOutcome {
        loop {
            if let Some(r) = self.poll(jobs) {
                return r;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

/// The recovery copy that belongs to this window: one it wrote, or one the user chose to
/// open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnCopy {
    pub path: PathBuf,
    /// The file as this window left it.
    pub stamp: FileStamp,
}

impl OwnCopy {
    /// Whether the file is still this window's: another window that opened the copy may have
    /// written its own work there since.
    #[must_use]
    pub fn is_ours(&self) -> bool {
        self.stamp.matches(&self.path).unwrap_or(false)
    }
}

/// Why no recovery copy was written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutosaveFailure {
    /// The file it was to be written to.
    pub path: PathBuf,
    pub text: String,
    /// The document itself cannot be saved as it is, wherever the copy goes.
    pub refused: bool,
}

/// What the autosave worker sends back.
pub struct AutosaveOutcome {
    /// The revision written.
    pub revision: u64,
    pub result: Result<OwnCopy, AutosaveFailure>,
}

/// The autosave timer and the write in progress.
pub struct Autosave {
    /// When the interval is counted from: opening, the last save or autosave.
    pub since: Instant,
    /// The revision last written to the recovery file.
    pub written: Option<u64>,
    /// This window's recovery copy of the open document.
    pub own: Option<OwnCopy>,
    /// The last save left files out (ledger U190): the copy is not removed.
    pub keep: bool,
    running: Option<Worker<AutosaveOutcome>>,
    /// The last failure, so that a failing autosave is told once, not once per interval.
    pub last_error: Option<String>,
}

impl Default for Autosave {
    fn default() -> Self {
        Autosave {
            since: Instant::now(),
            written: None,
            own: None,
            keep: false,
            running: None,
            last_error: None,
        }
    }
}

impl Autosave {
    /// Starts the interval again (a project saved).
    pub fn reset(&mut self) {
        self.since = Instant::now();
        self.written = None;
    }

    /// For another document: [`Autosave::reset`], and the copy of the one before is no
    /// longer this window's.
    pub fn new_document(&mut self) {
        self.reset();
        self.own = None;
        self.keep = false;
        self.last_error = None;
    }

    #[must_use]
    pub fn is_running(&self) -> bool {
        self.running.is_some()
    }

    /// Time left before the next autosave is due, `None` when none is (off, or nothing
    /// unsaved). One is due also when nothing changed since the last: another window may have
    /// renamed, removed or replaced the copy ([`Autosave::start`] looks).
    #[must_use]
    pub fn due_in(&self, minutes: u32, modified: bool) -> Option<Duration> {
        if minutes == 0 || !modified {
            return None;
        }
        let interval = Duration::from_secs(u64::from(minutes) * 60);
        Some(interval.saturating_sub(self.since.elapsed()))
    }

    /// Starts writing `doc` (a copy) on a worker thread: to this window's copy, or, when it
    /// has none (any more), to the first name not taken by another ([`claim_name`]; `first`
    /// is the document's [`recovery_path`]). Nothing is written when this window's copy is in
    /// its place and holds this revision. Returns the failure to start the thread.
    pub fn start(&mut self, mut doc: Document, first: PathBuf) -> Option<AutosaveOutcome> {
        let revision = doc.revision();
        self.since = Instant::now();
        let own = self.own.clone();
        let written = self.written == Some(revision);
        let path = first.clone();
        let work = move || AutosaveOutcome {
            revision,
            result: match own.filter(OwnCopy::is_ours) {
                Some(o) if written => Ok(o),
                o => write_copy(&mut doc, &first, o),
            },
        };
        match Worker::spawn_untracked("xma-autosave", work) {
            Ok(w) => {
                self.running = Some(w);
                None
            }
            Err(e) => Some(AutosaveOutcome {
                revision,
                result: Err(AutosaveFailure {
                    path,
                    text: format!("cannot start the thread: {e}"),
                    refused: false,
                }),
            }),
        }
    }

    /// The finished autosave, if any.
    pub fn poll(&mut self) -> Option<AutosaveOutcome> {
        match self.running.as_ref()?.try_recv() {
            Polled::Running => None,
            // A thread that stopped without a result reports nothing.
            Polled::Done(r) => {
                self.running = None;
                Some(r)
            }
            Polled::Stopped => {
                self.running = None;
                None
            }
        }
    }

    /// Where this window's copy is after a save that keeps it: one that left files out (ledger
    /// U190), or during which the dataset changed; `None` when there is none. When the save gave the dataset another file
    /// (`new_file`), the copy is moved beside that one, where opening it finds the copy. One
    /// that cannot be moved stays, but is no longer this window's: later work on the new file
    /// would be offered as the old one's.
    pub fn keep_copy(&mut self, new_file: Option<&Path>) -> Option<PathBuf> {
        let mut own = self.own.take().filter(OwnCopy::is_ours)?;
        if let Some(first) = new_file.and_then(|f| recovery_path(Some(f), None)) {
            match move_copy(&own.path, &first) {
                Ok(to) => own.path = to,
                Err(_) => return Some(own.path),
            }
        }
        let path = own.path.clone();
        self.own = Some(own);
        Some(path)
    }

    /// Waits for the running autosave.
    pub fn wait(&mut self) -> Option<AutosaveOutcome> {
        while self.running.is_some() {
            if let Some(r) = self.poll() {
                return Some(r);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        None
    }
}

/// Takes the first free one of the names `name(1)`, `name(2)`, ... by making an empty file,
/// so that two windows cannot take the same one.
fn claim_name(name: impl Fn(u32) -> PathBuf) -> std::io::Result<PathBuf> {
    let mut n = 1;
    loop {
        let path = name(n);
        match std::fs::File::create_new(&path) {
            Ok(_) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && path.is_file() => n += 1,
            Err(e) => return Err(e),
        }
    }
}

/// Moves a recovery copy to the first free name for the dataset with the [`recovery_path`]
/// `first`, which can be on another drive. When it fails the copy is where it was.
fn move_copy(from: &Path, first: &Path) -> std::io::Result<PathBuf> {
    let to = claim_name(|n| numbered_recovery(first, n))?;
    std::fs::rename(from, &to)
        .or_else(|_| {
            std::fs::copy(from, &to)?;
            std::fs::remove_file(from)
        })
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&to);
        })?;
    Ok(to)
}

/// Writes a recovery copy and says which file it is ([`Autosave::start`]); `own` is this
/// window's copy, if there is one. Only the settings folder is made when it is not there: a
/// dataset's own folder that is gone was renamed or removed, or its drive is away, and a new
/// one in its place would take the next save.
fn write_copy(
    doc: &mut Document,
    first: &Path,
    own: Option<OwnCopy>,
) -> Result<OwnCopy, AutosaveFailure> {
    let io = |e: std::io::Error| AutosaveFailure {
        path: first.to_path_buf(),
        text: e.to_string(),
        refused: false,
    };
    if doc.path().is_none()
        && let Some(dir) = first.parent()
    {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    let (path, claimed) = match own {
        Some(o) => (o.path, false),
        None => {
            let free = claim_name(|n| numbered_recovery(first, n));
            (free.map_err(io)?, true)
        }
    };
    let options = SaveOptions {
        recompute_when_saving: false,
        time: SaveTime::now(),
        trials: None,
    };
    if let Err(e) = doc.save_as(&path, &options) {
        if claimed {
            let _ = std::fs::remove_file(&path);
        }
        return Err(AutosaveFailure {
            path,
            text: e.to_string(),
            refused: e.is_refusal(),
        });
    }
    let stamp = FileStamp::read(&path).map_err(io)?;
    Ok(OwnCopy { path, stamp })
}

/// What the file dialogs answer. The application asks [`FileChooser::save_file`] instead
/// of calling the operating system's dialog itself, so that tests can answer.
#[derive(Debug, Default)]
pub enum FileChooser {
    /// The operating system's file dialog (`rfd`).
    #[default]
    Native,
    /// Answers given in advance, in order (tests); `None` is Cancel. When empty, Cancel.
    Scripted(std::collections::VecDeque<Option<PathBuf>>),
    /// Answers given in advance, in order, each a list of chosen paths (empty: Cancel;
    /// several: `getOpenFileNames`), with every question recorded (tests check the titles
    /// and filters). When no answer is left, Cancel.
    Script(ScriptedFiles),
}

/// The answers and the record of [`FileChooser::Script`].
#[derive(Debug, Default)]
pub struct ScriptedFiles {
    /// The answers still to give, in order.
    pub answers: std::collections::VecDeque<Vec<PathBuf>>,
    /// Every question asked, in order.
    pub asked: Vec<FileQuestion>,
}

/// Which file dialog was asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileQuestionKind {
    /// `getOpenFileName`.
    OpenFile,
    /// `getOpenFileNames`.
    OpenFiles,
    /// `getSaveFileName`.
    SaveFile,
    /// `getExistingDirectory`.
    PickFolder,
}

/// One file dialog asked for, as [`FileChooser::Script`] records it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileQuestion {
    pub kind: FileQuestionKind,
    pub title: String,
    /// The filters: name and extensions.
    pub filters: Vec<(String, Vec<String>)>,
    /// Where the dialog starts.
    pub start: Option<PathBuf>,
}

impl ScriptedFiles {
    fn ask(
        &mut self,
        kind: FileQuestionKind,
        title: &str,
        start: Option<&Path>,
        filters: &[(&str, &[&str])],
    ) -> Vec<PathBuf> {
        self.asked.push(FileQuestion {
            kind,
            title: title.to_owned(),
            filters: filters
                .iter()
                .map(|(n, e)| ((*n).to_owned(), e.iter().map(|x| (*x).to_owned()).collect()))
                .collect(),
            start: start.map(Path::to_path_buf),
        });
        self.answers.pop_front().unwrap_or_default()
    }
}

impl FileChooser {
    /// A [`FileChooser::Script`] with these answers (each a list of chosen paths; empty is
    /// Cancel).
    #[must_use]
    pub fn script(answers: Vec<Vec<PathBuf>>) -> Self {
        FileChooser::Script(ScriptedFiles {
            answers: answers.into(),
            asked: Vec::new(),
        })
    }

    /// The questions a [`FileChooser::Script`] was asked (empty for the others).
    #[must_use]
    pub fn asked(&self) -> &[FileQuestion] {
        match self {
            FileChooser::Script(s) => &s.asked,
            _ => &[],
        }
    }

    /// `QFileDialog::getSaveFileName(parent, title, start, "Dataset (*.xma *.zip)")`.
    pub fn save_file(&mut self, title: &str, start: Option<&Path>) -> Option<PathBuf> {
        match self {
            FileChooser::Native => {
                let mut dlg = rfd::FileDialog::new()
                    .set_title(title)
                    .add_filter("Dataset", &["xma", "zip"]);
                if let Some(s) = start {
                    if s.is_dir() {
                        dlg = dlg.set_directory(s);
                    } else {
                        if let Some(d) = s.parent() {
                            dlg = dlg.set_directory(d);
                        }
                        if let Some(n) = s.file_name() {
                            dlg = dlg.set_file_name(n.to_string_lossy());
                        }
                    }
                }
                dlg.save_file()
            }
            FileChooser::Scripted(answers) => answers.pop_front().flatten(),
            FileChooser::Script(s) => s
                .ask(
                    FileQuestionKind::SaveFile,
                    title,
                    start,
                    &[("Dataset", &["xma", "zip"])],
                )
                .into_iter()
                .next(),
        }
    }

    /// `QFileDialog::getOpenFileName(parent, title, start, "<filter> (*.ext ...)")`.
    /// Scripted: the next answer.
    pub fn open_file(
        &mut self,
        title: &str,
        start: Option<&Path>,
        filter: (&str, &[&str]),
    ) -> Option<PathBuf> {
        match self {
            FileChooser::Native => native_dialog(title, start, filter).pick_file(),
            FileChooser::Scripted(answers) => answers.pop_front().flatten(),
            FileChooser::Script(s) => s
                .ask(FileQuestionKind::OpenFile, title, start, &[filter])
                .into_iter()
                .next(),
        }
    }

    /// `QFileDialog::getOpenFileNames`: several files; empty for Cancel. Scripted: the next
    /// answer, as one file.
    pub fn open_files(
        &mut self,
        title: &str,
        start: Option<&Path>,
        filter: (&str, &[&str]),
    ) -> Vec<PathBuf> {
        match self {
            FileChooser::Native => native_dialog(title, start, filter)
                .pick_files()
                .unwrap_or_default(),
            FileChooser::Scripted(answers) => answers.pop_front().flatten().into_iter().collect(),
            FileChooser::Script(s) => s.ask(FileQuestionKind::OpenFiles, title, start, &[filter]),
        }
    }

    /// `QFileDialog::getSaveFileName` with a filter other than the dataset one.
    /// Scripted: the next answer.
    pub fn save_file_filtered(
        &mut self,
        title: &str,
        start: Option<&Path>,
        filter: (&str, &[&str]),
    ) -> Option<PathBuf> {
        match self {
            FileChooser::Native => native_dialog(title, start, filter).save_file(),
            FileChooser::Scripted(answers) => answers.pop_front().flatten(),
            FileChooser::Script(s) => s
                .ask(FileQuestionKind::SaveFile, title, start, &[filter])
                .into_iter()
                .next(),
        }
    }

    /// `QFileDialog::getOpenFileName` with several filters (none: any file).
    /// Scripted: the next answer.
    pub fn open_file_filters(
        &mut self,
        title: &str,
        start: Option<&Path>,
        filters: &[(&str, &[&str])],
    ) -> Option<PathBuf> {
        match self {
            FileChooser::Native => {
                let mut dlg = start_at(rfd::FileDialog::new().set_title(title), start);
                for (name, exts) in filters {
                    dlg = dlg.add_filter(*name, exts);
                }
                dlg.pick_file()
            }
            FileChooser::Scripted(answers) => answers.pop_front().flatten(),
            FileChooser::Script(s) => s
                .ask(FileQuestionKind::OpenFile, title, start, filters)
                .into_iter()
                .next(),
        }
    }

    /// `QFileDialog::getExistingDirectory`. Scripted: the next answer.
    pub fn pick_folder(&mut self, title: &str, start: Option<&Path>) -> Option<PathBuf> {
        match self {
            FileChooser::Native => {
                start_at(rfd::FileDialog::new().set_title(title), start).pick_folder()
            }
            FileChooser::Scripted(answers) => answers.pop_front().flatten(),
            FileChooser::Script(s) => s
                .ask(FileQuestionKind::PickFolder, title, start, &[])
                .into_iter()
                .next(),
        }
    }
}

/// The operating system's file dialog with a title, a start (a folder, or a file whose
/// folder and name are used) and one filter.
fn native_dialog(title: &str, start: Option<&Path>, filter: (&str, &[&str])) -> rfd::FileDialog {
    let dlg = rfd::FileDialog::new()
        .set_title(title)
        .add_filter(filter.0, filter.1);
    start_at(dlg, start)
}

/// The dialog's start: a folder, or a file whose folder and name are used.
fn start_at(mut dlg: rfd::FileDialog, start: Option<&Path>) -> rfd::FileDialog {
    if let Some(s) = start {
        if s.is_dir() {
            dlg = dlg.set_directory(s);
        } else {
            if let Some(d) = s.parent().filter(|d| d.is_dir()) {
                dlg = dlg.set_directory(d);
            }
            if let Some(n) = s.file_name() {
                dlg = dlg.set_file_name(n.to_string_lossy());
            }
        }
    }
    dlg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_file_names() {
        assert_eq!(
            recovery_path(Some(Path::new("/a/pig.data.xma")), None),
            Some(PathBuf::from("/a/pig.data.recovery.xma"))
        );
        assert_eq!(
            recovery_path(Some(Path::new("/a/pig.XMA")), None),
            Some(PathBuf::from("/a/pig.recovery.xma"))
        );
        // Another dataset than pig.xma.
        assert_eq!(
            recovery_path(Some(Path::new("/a/pig.zip")), None),
            Some(PathBuf::from("/a/pig.zip.recovery.xma"))
        );
        for copy in ["pig.zip.recovery-2.xma", "pig.recovery.old-3.xma"] {
            assert_eq!(recovery_copy_of(Path::new(copy)).as_deref(), Some("pig"));
        }
        assert_eq!(
            recovery_path(None, Some(Path::new("/cfg"))),
            Some(PathBuf::from("/cfg/untitled.recovery.xma"))
        );
        assert_eq!(recovery_path(None, None), None);
    }

    #[test]
    fn recovery_copies_are_known_by_their_names() {
        let first = Path::new("/a/pig.data.recovery.xma");
        assert_eq!(numbered_recovery(first, 1), first);
        assert_eq!(
            numbered_recovery(first, 12),
            Path::new("/a/pig.data.recovery-12.xma")
        );
        assert_eq!(
            old_recovery(first, 1),
            Path::new("/a/pig.data.recovery.old.xma")
        );
        assert_eq!(
            old_recovery(first, 3),
            Path::new("/a/pig.data.recovery.old-3.xma")
        );
        for (name, of) in [
            ("pig.data.recovery.xma", Some(("pig.data", Some(1)))),
            ("pig.recovery-2.xma", Some(("pig", Some(2)))),
            ("PIG.Recovery-10.XMA", Some(("PIG", Some(10)))),
            ("pig.recovery.old.xma", Some(("pig", None))),
            ("pig.recovery.old-2.xma", Some(("pig", None))),
            ("pig.recovery.old-x.xma", None),
            ("pig.recovery.recovery.xma", Some(("pig.recovery", Some(1)))),
            ("pig.xma", None),
            ("recovery.xma", None),
            ("pig.old.xma", None),
            ("pig.recovery-1.xma", None),
            ("pig.recovery-x.xma", None),
            ("pig.recovery.zip", None),
            ("pig_recovery.xma", None),
        ] {
            assert_eq!(parse_recovery(name), of, "{name}");
        }
    }

    #[test]
    fn default_extension_like_cpp() {
        assert_eq!(ensure_extension("a/b".into()), PathBuf::from("a/b.xma"));
        assert_eq!(ensure_extension("a/b.XMA".into()), PathBuf::from("a/b.XMA"));
        assert_eq!(ensure_extension("a/b.zip".into()), PathBuf::from("a/b.zip"));
        assert_eq!(
            ensure_extension("a/b.txt".into()),
            PathBuf::from("a/b.txt.xma")
        );
    }

    #[test]
    fn autosave_due_only_when_modified() {
        let a = Autosave::default();
        assert_eq!(a.due_in(0, true), None);
        assert_eq!(a.due_in(5, false), None);
        assert!(a.due_in(5, true).unwrap() > Duration::from_secs(200));
    }

    #[test]
    fn scripted_chooser_answers_in_order() {
        let mut c = FileChooser::Scripted([Some(PathBuf::from("x")), None].into());
        assert_eq!(c.save_file("t", None), Some(PathBuf::from("x")));
        assert_eq!(c.save_file("t", None), None);
        assert_eq!(c.save_file("t", None), None);
    }
}
