//! A [`FrameSource`] for any video FFmpeg can decode, through the `ffmpeg`
//! and `ffprobe` executables (no linking; `std::process` only).
//!
//! The design is the one spike 4 recommended (`spikes/ffmpeg-scrub/README.md`,
//! "Recommendation"):
//!
//! - **Index.** On opening, one `ffprobe` run lists every packet's timestamp
//!   and keyframe flag ([`FrameIndex`]). Frame `n` is the `n`-th entry in
//!   presentation order; frames are never addressed by `n / frame rate`, which
//!   is wrong on variable-rate files.
//! - **Forward stream.** One `ffmpeg` process decodes forwards into a pipe; a
//!   reader thread converts frames and keeps a few ready. Stepping forwards and
//!   sequential reading read on from it.
//! - **Window.** The most recent decoded frames (32 by default) are kept, so
//!   stepping backwards is served from memory. A backward step that leaves the
//!   window restarts the stream that many frames earlier and reads up to the
//!   target, filling the window again.
//! - **Jumps.** Anything else restarts the stream at the target with the
//!   keyframe-anchored seek: input `-ss` just before the last keyframe at or
//!   before the target, then a `trim` filter at the target's timestamp. It is
//!   exact on open-GOP HEVC, where a plain input seek returns the wrong frame.
//! - **Which frame a picture is.** Its timestamp says so, looked up in the index
//!   (`pictures`), not its place in the pipe: ffmpeg leaves out a frame it cannot
//!   decode (ledger V38). Where the container states decoding times only (AVI and MPEG
//!   program streams with B-frames), the pictures near a loss whose number cannot be
//!   told are unreadable; none is given under a number that is in doubt.
//! - **Grey.** Frames are reduced to the 8-bit grey the C++ program holds; see
//!   [`GreyConversion`]. Colour uses [`FfmpegOptions::grey_weights`]: correct by
//!   default, the C++'s swapped weights (ledger V2) in XMALab 3 mode.
//! - **Unreadable frames.** A frame the container counts but that does not decode
//!   (the pig videos declare 146 frames and decode 145, ledger V7; a damaged packet
//!   in the middle): `read_frame` returns an error, so the viewer shows no image. The C++ shows frame 0 there
//!   (`AviVideo::setActiveFrame` reopens the file, which reads frame 0; measured on an
//!   AVI, dataset `video_avi_raw`).
//!
//! Child processes are killed and reaped when they are replaced and when the
//! source is dropped. A process that fails reports its stderr in the error.

mod grey;
mod pictures;
mod probe;
mod tools;

use std::collections::{HashMap, VecDeque};
use std::ffi::OsString;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel, sync_channel};
use std::thread::JoinHandle;
use std::time::Duration;

pub use grey::{GreyConversion, luma_table};
pub use probe::FrameIndex;
pub use tools::{FFMPEG_ENV, FFPROBE_ENV, FfmpegTools};

use grey::Post;
use pictures::{LogLine, Numbering, Picture, Place, Timestamps, parse_line};
use tools::{Running, lost_file};

use crate::{Frame, FrameSource, GreyWeights, SourceInfo, SourceKind, VideoError};

/// Settings of an [`FfmpegSource`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfmpegOptions {
    /// Decoder threads (`-threads`); `None` lets ffmpeg choose (about one per
    /// core). Spike 4 found 8 threads as fast as the default with less memory.
    pub threads: Option<usize>,
    /// Number of recent decoded frames kept for stepping backwards (at least 1).
    pub window: usize,
    /// Frames the reader thread decodes ahead of the last one asked for.
    pub prefetch: usize,
    /// How frames are reduced to 8-bit grey.
    pub grey: GreyConversion,
    /// The weights of colour to grey (ledger V2) on the BGR path; correct by
    /// default, [`GreyWeights::Swapped`] as the C++.
    pub grey_weights: GreyWeights,
}

impl Default for FfmpegOptions {
    fn default() -> Self {
        FfmpegOptions {
            threads: None,
            window: 32,
            prefetch: 4,
            grey: GreyConversion::Exact,
            grey_weights: GreyWeights::Correct,
        }
    }
}

/// Counters of an [`FfmpegSource`], for tests and measurements.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FfmpegStats {
    /// ffmpeg processes started.
    pub spawns: u64,
    /// Requests served from the window.
    pub window_hits: u64,
    /// Requests served by reading on in the running stream.
    pub stream_reads: u64,
    /// Frames decoded and passed over to reach a requested one.
    pub skipped_frames: u64,
}

/// Largest gap over which a forward request reads on in the stream even when a
/// keyframe lies between (restarting would cost more than decoding a few
/// frames).
const READ_ON_GAP: usize = 8;

/// How much earlier than told ffmpeg looks for a keyframe, in seconds, in a container that is
/// searched by decoding times and whose frames are reordered (`dts_heuristic` in its
/// `ffmpeg_demux.c`: three frames at 23 per second).
const SEEK_BACK: f64 = 3.0 / 23.0;

/// The most B-frames in a row that x264 and ffmpeg's MPEG encoders write.
const MOST_B_FRAMES: usize = 16;

/// How long the reader waits for the log line of a picture it has. The line is written before
/// the picture, so this only ends the wait if a version of ffmpeg writes none.
const LOG_WAIT: Duration = Duration::from_secs(10);

/// Why a frame near damage is not shown although ffmpeg may have decoded it.
const NOT_TOLD: &str = "the video is damaged here: a frame is missing, and which of the pictures \
                        around it is which frame cannot be told";
/// As [`NOT_TOLD`], when the keyframe ffmpeg started at is damaged.
const NO_KEYFRAME: &str = "the keyframe this frame depends on is damaged";

/// A video decoded by the `ffmpeg` executable.
pub struct FfmpegSource {
    path: PathBuf,
    tools: FfmpegTools,
    options: FfmpegOptions,
    index: FrameIndex,
    times: Timestamps,
    info: SourceInfo,
    /// The filter and pixel format of what ffmpeg writes, and the work left to do here.
    filter: &'static str,
    pix_fmt: &'static str,
    post: Post,
    stream: Option<Stream>,
    window: HashMap<usize, Frame>,
    /// Window frames, least recently used first.
    order: VecDeque<usize>,
    last_request: Option<usize>,
    stats: FfmpegStats,
}

impl std::fmt::Debug for FfmpegSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FfmpegSource")
            .field("path", &self.path)
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl FfmpegSource {
    /// Indexes `path` with `ffprobe` and prepares to decode it. No `ffmpeg`
    /// process starts until the first frame is read.
    pub fn open(
        path: &Path,
        tools: &FfmpegTools,
        options: &FfmpegOptions,
    ) -> Result<FfmpegSource, VideoError> {
        if !path.is_file() {
            return Err(VideoError::Io {
                path: path.to_path_buf(),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "file not found"),
            });
        }
        let index = FrameIndex::probe(tools, path)?;
        Ok(Self::from_index(index, tools, options))
    }

    /// A source over an index made earlier (for example one cached on disk).
    pub fn from_index(index: FrameIndex, tools: &FfmpegTools, options: &FfmpegOptions) -> Self {
        let (filter, pix_fmt, post) = grey::plan(&index, options.grey, options.grey_weights);
        let fps = index.opencv_fps();
        let info = SourceInfo {
            kind: SourceKind::Ffmpeg,
            frame_count: index.cpp_frame_count(),
            readable_frames: index.len(),
            width: index.width,
            height: index.height,
            // OpenCV hands the C++ program 8-bit BGR whatever the video's depth,
            // and frames here are 8-bit for the same reason.
            bit_depth: 8,
            frame_rate: (fps > 0.0).then_some(fps),
        };
        let mut options = options.clone();
        options.window = options.window.max(1);
        options.prefetch = options.prefetch.max(1);
        FfmpegSource {
            path: index.path.clone(),
            tools: tools.clone(),
            options,
            times: Timestamps::of(&index),
            index,
            info,
            filter,
            pix_fmt,
            post,
            stream: None,
            window: HashMap::new(),
            order: VecDeque::new(),
            last_request: None,
            stats: FfmpegStats::default(),
        }
    }

    /// The frame index made on opening.
    pub fn index(&self) -> &FrameIndex {
        &self.index
    }

    /// Counters since the source was opened.
    pub fn stats(&self) -> FfmpegStats {
        self.stats
    }

    /// The `ffmpeg` arguments that decode from frame `start` onwards.
    ///
    /// Ported from spike 4, `spikes/ffmpeg-scrub/src/source.rs`, `Ff::args`
    /// with `Seek::Key`; the frames before `start` are dropped by a `trim` filter at the
    /// timestamp of `start`, which unlike an output `-ss` in seconds is exact in a coarse
    /// time base (an AVI's is one frame).
    pub fn decode_args(&self, start: usize) -> Vec<OsString> {
        self.args_from(self.key_for(start), start)
    }

    fn args_from(&self, key: usize, start: usize) -> Vec<OsString> {
        let idx = &self.index;
        // Errors, and `showinfo`'s line of each picture. `-copyts`: with the timestamps of
        // the file, those of the index.
        let mut a: Vec<OsString> = [
            "-hide_banner",
            "-nostdin",
            "-nostats",
            "-loglevel",
            "repeat+level+info",
            "-copyts",
        ]
        .iter()
        .map(OsString::from)
        .collect();
        if let Some(t) = self.options.threads {
            a.push("-threads".into());
            a.push(t.to_string().into());
        }
        if idx.strict {
            a.extend(probe::STRICT.map(OsString::from));
        }
        if let Some(x) = idx.seek_mid(key) {
            a.push("-ss".into());
            a.push(format!("{x:.6}").into());
        }
        a.push("-i".into());
        a.push(self.path.as_os_str().to_owned());
        for s in [
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-fps_mode",
            "passthrough",
            "-vf",
        ] {
            a.push(s.into());
        }
        const LOG: &str = "showinfo=checksum=0,";
        let trim = self
            .trim_for(start)
            .map_or_else(String::new, |t| format!("trim=start_pts={t},"));
        // Pictures are numbered from those before as well where a timestamp alone does not say.
        let mut filter = OsString::from(if self.times.packets.is_some() {
            format!("{LOG}{trim}")
        } else {
            format!("{trim}{LOG}")
        });
        filter.push(self.filter);
        a.push(filter);
        for s in ["-pix_fmt", self.pix_fmt, "-f", "rawvideo", "pipe:1"] {
            a.push(s.into());
        }
        a
    }

    /// The keyframe from which frame `start` is decoded.
    fn key_for(&self, start: usize) -> usize {
        let before = |k: usize| self.index.keyframe_at_or_before(k.saturating_sub(1));
        let mut k = self.index.keyframe_at_or_before(start);
        if !self.times.exact {
            // The index is not in the order shown: frames shown before a keyframe can follow
            // it, and need the one before.
            let last = before(k);
            k = last;
            if self.times.packets.is_some() {
                while k > 0 && !self.certain_by(k, last, start) {
                    k = before(k);
                }
            }
        }
        // Where frames are held back ffmpeg looks for a keyframe that much earlier than told.
        // Before the start of the file it finds none, and reads on from anywhere.
        if self.index.held_back != Some(0)
            && !self.times.exact
            && self.index.seek_mid(k).is_some_and(|t| t < SEEK_BACK)
        {
            k = 0;
        }
        // ffmpeg looks for a keyframe a little earlier than told, and reads nothing if the file
        // has none there (its first is missing).
        if !self.index.starts_with_key && before(k) == 0 {
            k = 0;
        }
        k
    }

    /// With [`Timestamps::packets`]: the pictures of a stream from keyframe `k` have certain
    /// numbers when it comes to frame `start`; `last` is the keyframe before the last one at or
    /// before `start`.
    ///
    /// The first picture is that of `k`. It comes later than `held` packets after `k` when
    /// frames shown before it follow it in the file (up to `ahead`; they need the keyframe
    /// before and are left out), which looks like a loss, so that the pictures after it are in
    /// doubt ([`Numbering`]). The doubt ends in one of two ways.
    fn certain_by(&self, k: usize, last: usize, start: usize) -> bool {
        let held = self.times.held.unwrap_or(0);
        let next = (k + 1..self.index.len())
            .find(|&i| self.index.key[i])
            .unwrap_or(self.index.len());
        let most = if held > 0 { MOST_B_FRAMES } else { 0 };
        let ahead = (next - k - 1).min(most);
        // At a keyframe that lies in the file after the packet the first picture came with; it is
        // shown before the keyframe that follows it, so in time if it is `last`.
        k + held + ahead <= last
            // After `held` + 1 pictures that are no B-frames, each with B-frames before it.
            || k + ahead + (held + 1) * (ahead + 1) <= start
    }

    /// The timestamp before which ffmpeg leaves out the pictures of a stream meant to reach
    /// frame `start`.
    fn trim_for(&self, start: usize) -> Option<i64> {
        (start > 0).then(|| self.times.start(start).1).flatten()
    }

    /// Starts decoding at frame `n`, or a little before it.
    fn start_stream(&mut self, n: usize) -> Result<(), VideoError> {
        self.start_stream_at(self.key_for(n), n)
    }

    fn start_stream_at(&mut self, key: usize, n: usize) -> Result<(), VideoError> {
        if n > 0 && !self.times.exact && self.times.shift.get().is_none() {
            // How the timestamps of the pictures relate to the index is seen at the first.
            self.start_stream(0)?;
            if let Some(s) = &mut self.stream {
                let _ = s.next_frame();
            }
        }
        // Stop the old process before starting the next one.
        self.stream = None;
        let (start, _) = self.times.start(n);
        let args = self.args_from(key, n);
        let trim = self.times.packets.as_ref().and(self.trim_for(n));
        self.stream = Some(Stream::start(
            &self.tools.ffmpeg,
            &args,
            Numbering::new(self.times.clone(), key, start),
            (key, start, trim),
            &self.index,
            self.post.clone(),
            self.options.prefetch,
        )?);
        self.stats.spawns += 1;
        Ok(())
    }

    fn remember(&mut self, n: usize, frame: Frame) {
        if self.window.insert(n, frame).is_some() {
            self.order.retain(|&i| i != n);
        }
        self.order.push_back(n);
        while self.order.len() > self.options.window {
            if let Some(old) = self.order.pop_front() {
                self.window.remove(&old);
            }
        }
    }

    fn touch(&mut self, n: usize) {
        if let Some(pos) = self.order.iter().position(|&i| i == n) {
            self.order.remove(pos);
            self.order.push_back(n);
        }
    }

    /// Reads on in the running stream up to frame `n`, keeping every frame in
    /// the window.
    fn read_on(&mut self, n: usize) -> Result<Frame, VideoError> {
        loop {
            let stream = self.stream.as_mut().expect("a running stream");
            let at = stream.next;
            let got = stream.next_frame();
            match got {
                Ok(frame) => {
                    if at == n {
                        self.remember(n, frame.clone());
                        return Ok(frame);
                    }
                    self.stats.skipped_frames += 1;
                    self.remember(at, frame);
                }
                Err(e) if stream.ended => {
                    self.stream = None;
                    return Err(e);
                }
                // This frame alone is unreadable.
                Err(e) if at == n => return Err(e),
                Err(_) => {}
            }
        }
    }

    fn can_read_on(&self, n: usize) -> bool {
        match &self.stream {
            Some(s) if !s.ended && n >= s.next => {
                n - s.next <= READ_ON_GAP || self.index.keyframe_at_or_before(n) <= s.next
            }
            _ => false,
        }
    }

    /// [`FfmpegSource::read_on`]; a frame the stream does not give is tried once more by a
    /// jump, unless that would do the same again.
    fn read_on_or_jump(&mut self, n: usize) -> Result<Frame, VideoError> {
        let key = self.key_for(n);
        let same = self.stream.as_ref().is_some_and(|s| {
            // Pictures are numbered from the keyframe on, or from the frame started for.
            if self.times.packets.is_some() {
                s.from == key
            } else {
                s.start == n
            }
        });
        let mut read = self.read_on(n);
        // Where timestamps identify the pictures, a frame left out is lost.
        if matches!(read, Err(VideoError::Decode { .. }))
            && (self.stream.is_none() || !self.times.exact)
            && !same
        {
            self.start_stream(n)?;
            read = self.read_on(n);
        }
        if key > 0
            && matches!(&read, Err(VideoError::Decode { reason, .. }) if reason == NO_KEYFRAME)
        {
            self.start_stream_at(self.index.keyframe_at_or_before(key - 1), n)?;
            read = self.read_on(n);
        }
        read
    }
}

impl FrameSource for FfmpegSource {
    fn info(&self) -> &SourceInfo {
        &self.info
    }

    fn read_frame(&mut self, n: usize) -> Result<Frame, VideoError> {
        if n >= self.index.len() {
            return Err(VideoError::FrameOutOfRange {
                index: n,
                readable: self.index.len(),
            });
        }
        let last = self.last_request.replace(n);
        if let Some(f) = self.window.get(&n).cloned() {
            self.stats.window_hits += 1;
            self.touch(n);
            return Ok(f);
        }
        if self.can_read_on(n) {
            self.stats.stream_reads += 1;
            return self.read_on_or_jump(n);
        }
        // A backward step: decode the window that ends at the target, so the
        // next steps back are in memory and the stream continues forwards.
        let backward = matches!(last, Some(l) if n < l && l - n <= self.options.window);
        let start = if backward {
            (n + 1).saturating_sub(self.options.window)
        } else {
            n
        };
        self.start_stream(start)?;
        self.read_on_or_jump(n)
    }
}

/// What the reader thread hands over.
enum Item {
    /// A picture, the frame it is, and why pictures before it were left out, if any were.
    Picture(usize, Vec<u8>, Option<&'static str>),
    /// The stream ended or failed; `None` for the file: it is there and can be read, so the
    /// reason lies in what it holds.
    End(String, Option<VideoError>),
}

/// One running `ffmpeg` decoding forwards, with a reader thread that converts
/// frames and keeps up to `prefetch` of them ready.
///
/// Ported from spike 4, `spikes/ffmpeg-scrub/src/source.rs`, `Persistent`.
struct Stream {
    rx: Option<Receiver<Item>>,
    /// The keyframe it was started at, and the first frame it was started for.
    from: usize,
    start: usize,
    /// The frame the next read returns.
    next: usize,
    /// A picture that came where a frame before it was expected.
    held: Option<(usize, Vec<u8>, Option<&'static str>)>,
    /// Set once the stream has failed or ended.
    ended: bool,
    width: u32,
    height: u32,
    path: PathBuf,
    // Dropped in this order: the receiver first (a reader blocked on sending
    // then stops), then the process (killed and reaped), then the thread.
    process: std::sync::Arc<std::sync::Mutex<Running>>,
    reader: Option<JoinHandle<()>>,
}

impl Stream {
    /// `start`: the keyframe ffmpeg starts at, the first frame to be handed over, and the
    /// timestamp before which ffmpeg leaves out the pictures it logs.
    fn start(
        ffmpeg: &Path,
        args: &[OsString],
        mut numbering: Numbering,
        (from, start, trim): (usize, usize, Option<i64>),
        index: &FrameIndex,
        post: Post,
        prefetch: usize,
    ) -> Result<Stream, VideoError> {
        // Each picture, whether ffmpeg has reported an error so far, and whether the timestamps
        // are in the index's time base.
        let (log, pictures) = channel();
        let (mut errors, mut comparable) = (false, true);
        let (num, den) = index.time_base;
        let mut running = Running::spawn(ffmpeg, args, move |line| match parse_line(line) {
            LogLine::Picture(picture, other) => {
                errors |= other.is_some();
                let _ = log.send((picture, errors, comparable));
                other
            }
            LogLine::TimeBase(n, d) => {
                comparable = i128::from(n) * i128::from(den) == i128::from(num) * i128::from(d);
                None
            }
            LogLine::Error(text) => {
                errors = true;
                Some(text)
            }
            LogLine::Other => None,
        })?;
        let (width, height) = (index.width, index.height);
        let pixels = width as usize * height as usize;
        let indexed = index.len();
        let path = index.path.clone();
        let mut out = running.child.stdout.take().expect("piped stdout");
        let process = std::sync::Arc::new(std::sync::Mutex::new(running));
        let (tx, rx) = sync_channel(prefetch);
        let reader_process = std::sync::Arc::clone(&process);
        let reader = std::thread::Builder::new()
            .name("ffmpeg-reader".to_string())
            .spawn(move || {
                let in_bytes = pixels * post.bytes_per_pixel();
                let mut buf = vec![0u8; in_bytes];
                // The frame after the last picture.
                let mut at = start;
                let mut logged = true;
                // Pictures kept back, and why some were left out since the last one.
                let mut kept = VecDeque::new();
                let mut left = None;
                let what = loop {
                    match read_full(&mut out, &mut buf) {
                        Ok(true) => {}
                        Ok(false) => {
                            break format!(
                                "ffmpeg stopped before frame {at} (the index lists {indexed} \
                                 frames)"
                            );
                        }
                        Err(_) => break format!("reading frame {at} from ffmpeg failed"),
                    }
                    let (place, errors) = loop {
                        let line = logged
                            .then(|| pictures.recv_timeout(LOG_WAIT).ok())
                            .flatten();
                        logged = line.is_some();
                        let (mut picture, errors, comparable) =
                            line.unwrap_or((Picture::default(), false, true));
                        let left_out =
                            logged && trim.is_some_and(|from| picture.pts.is_none_or(|t| t < from));
                        picture.pts = picture.pts.filter(|_| comparable);
                        let place = numbering.place(picture, errors);
                        if !left_out {
                            break (place, errors);
                        }
                    };
                    let n = match place {
                        Place::Frame(n) => n,
                        Place::Before => continue,
                        Place::Doubt => {
                            left.get_or_insert(NOT_TOLD);
                            continue;
                        }
                        Place::NoKey => {
                            left = Some(NO_KEYFRAME);
                            continue;
                        }
                        Place::Unknown => {
                            let what = format!(
                                "the video is damaged, and the timestamps of the pictures from \
                                 frame {at} on do not say which frames they are"
                            );
                            let _ = tx.send(Item::End(what, None));
                            return;
                        }
                    };
                    let mut frame = Vec::with_capacity(pixels);
                    post.apply(&buf, &mut frame);
                    kept.push_back(Item::Picture(n, frame, left.take()));
                    while kept.len() > numbering.keep_back(errors) {
                        if let Some(item) = kept.pop_front()
                            && tx.send(item).is_err()
                        {
                            return;
                        }
                    }
                    at = n + 1;
                };
                if numbering.complete() {
                    for item in kept.drain(..) {
                        if tx.send(item).is_err() {
                            return;
                        }
                    }
                }
                drop(out);
                let detail = reader_process
                    .lock()
                    .map(|mut p| p.finish())
                    .unwrap_or_default();
                let lost = lost_file(&path, &detail);
                let what = match left {
                    Some(why) => why.to_string(),
                    None if !kept.is_empty() => NOT_TOLD.to_string(),
                    None => format!("{what}; exit {detail}"),
                };
                let _ = tx.send(Item::End(what, lost));
            })
            .expect("spawning a thread");
        Ok(Stream {
            rx: Some(rx),
            from,
            start,
            next: start,
            held: None,
            ended: false,
            width,
            height,
            path: index.path.clone(),
            process,
            reader: Some(reader),
        })
    }

    /// Frame `next`, which is then the one after it. An error with `ended` unset is that
    /// frame's alone.
    fn next_frame(&mut self) -> Result<Frame, VideoError> {
        let at = self.next;
        let err = |reason: String| VideoError::Decode {
            path: self.path.clone(),
            frame: Some(at),
            reason,
        };
        if self.held.is_none() {
            let got = match &self.rx {
                Some(rx) => rx.recv(),
                None => Err(std::sync::mpsc::RecvError),
            };
            match got {
                Ok(Item::Picture(n, data, left)) => self.held = Some((n, data, left)),
                Ok(Item::End(reason, lost)) => {
                    self.ended = true;
                    return Err(lost.unwrap_or_else(|| err(reason)));
                }
                Err(_) => {
                    self.ended = true;
                    return Err(err("the ffmpeg reader stopped".to_string()));
                }
            }
        }
        self.next += 1;
        match self.held.take_if(|(n, ..)| *n <= at) {
            Some((_, data, _)) => Ok(Frame::gray8(self.width, self.height, data)),
            None => {
                let left = self.held.as_ref().and_then(|h| h.2);
                Err(err(left
                    .unwrap_or("ffmpeg could not decode this frame (damaged in the file)")
                    .to_string()))
            }
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // Unblock a reader waiting to send, then end the process; the reader
        // then sees the pipe close.
        drop(self.rx.take());
        // The reader holds the lock only while the process is ending.
        if let Ok(mut p) = self.process.lock() {
            p.kill();
        }
        if let Some(r) = self.reader.take() {
            let _ = r.join();
        }
    }
}

/// Fills `buf` from `r`. `Ok(false)` when the stream ended cleanly before the
/// first byte; an error when it ended part-way.
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        match r.read(&mut buf[filled..]) {
            Ok(0) => {
                return if filled == 0 {
                    Ok(false)
                } else {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "ffmpeg ended part-way through a frame",
                    ))
                };
            }
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}
