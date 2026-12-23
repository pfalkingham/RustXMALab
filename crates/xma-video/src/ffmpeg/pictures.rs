//! Which frame each picture ffmpeg decodes is.
//!
//! ffmpeg leaves out a frame it cannot decode and goes on, so the place of a picture in the
//! pipe does not say which frame it is (parity ledger V38). ffmpeg's `showinfo` filter writes
//! the timestamp of every picture to the log, in the order of the pictures in the pipe
//! ([`parse_line`]), and [`Numbering`] finds that timestamp in the index.
//!
//! An AVI or an MPEG program stream with B-frames states only when each packet is decoded.
//! ffmpeg then gives a picture the time of the packet that brought it out of the decoder, which
//! comes a fixed number of packets after the picture's own place in the order shown (the frames
//! the decoder holds back to sort them). A packet whose time no picture has was lost, unless an
//! H.264 decoder began there, at a keyframe, to hold back more frames. The
//! picture lost is shown somewhere near it, at the latest just before the next keyframe or the
//! next I or P frame decoded after it. Until one of these is certain to have been shown, a
//! picture's number is in doubt, and the picture is left out ([`Place::Doubt`]).

use std::sync::{Arc, OnceLock};

use super::FrameIndex;

/// What one line of ffmpeg's log says (`-loglevel level+info`).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum LogLine {
    /// The time base of the timestamps that follow.
    TimeBase(i64, i64),
    /// A picture, and what another thread of ffmpeg wrote into the same line, if anything.
    Picture(Picture, Option<String>),
    /// An error, without its level tag.
    Error(String),
    Other,
}

/// What the log says of a picture.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Picture {
    /// Its timestamp; `None`: it has none.
    pub pts: Option<i64>,
    pub key: bool,
    /// `I`, `P`, `B` ...; `?` when the decoder does not say.
    pub kind: char,
}

/// Reads one line of ffmpeg's log.
pub(crate) fn parse_line(line: &str) -> LogLine {
    let line = line.trim();
    if let Some((_, rest)) = line.split_once("config in time_base:") {
        let ratio = rest.split(',').next().unwrap_or("");
        if let Some((n, d)) = ratio.split_once('/')
            && let (Ok(n), Ok(d)) = (n.trim().parse(), d.trim().parse())
        {
            return LogLine::TimeBase(n, d);
        }
        return LogLine::Other;
    }
    // `[Parsed_showinfo_1 @ 0x..] [info] n:   0 pts:  17920 pts_time:1.16667 ... type:B`.
    // Lines of ffmpeg itself (a file's metadata) begin with the level.
    if !line.starts_with("[info]")
        && let Some((head, rest)) = line.split_once(" pts:")
        && head.contains("n:")
        && let Some((pts, rest)) = rest.split_once(" pts_time:")
    {
        let (before, after) = rest.split_once(" type:").unwrap_or((rest, ""));
        let kind = after.chars().next().unwrap_or('?');
        let other = after
            .trim_start_matches(|c: char| !c.is_whitespace())
            .trim();
        let picture = Picture {
            pts: pts.trim().parse().ok(),
            key: before.contains(" iskey:1"),
            kind,
        };
        return LogLine::Picture(picture, (!other.is_empty()).then(|| other.to_owned()));
    }
    for tag in ["[error] ", "[fatal] ", "[panic] "] {
        if line.contains(tag) {
            return LogLine::Error(line.replacen(tag, "", 1));
        }
    }
    LogLine::Other
}

/// Where a picture belongs.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// It is this frame.
    Frame(usize),
    /// It lies before the frame the stream was started for.
    Before,
    /// Something was lost just before, and this picture's number cannot be told; that of a
    /// later one can.
    Doubt,
    /// The stream did not begin with a keyframe, though it was started at one (damaged): the
    /// pictures up to the next are made from nothing.
    NoKey,
    /// Its timestamp does not say which frame it is; nor will those that follow.
    Unknown,
}

/// The timestamps of a video's frames, and how far they can be trusted.
#[derive(Debug, Clone)]
pub(crate) struct Timestamps {
    /// The index's timestamps, ascending.
    pub pts: Arc<[i64]>,
    /// They are presentation timestamps, each different: a picture's timestamp is its frame's.
    /// Otherwise (decoding timestamps only, as AVI and MPEG program streams with B-frames
    /// have, or frames that share one) pictures are counted, and the timestamps are used only
    /// to notice that one is missing.
    pub exact: bool,
    /// When not `exact`: how many frames ahead of its own a picture's timestamp is (a decoder
    /// that reorders frames gives each the decoding timestamp of a later packet). Set by the
    /// first picture of a stream that starts at frame 0.
    pub shift: Arc<OnceLock<usize>>,
    /// How many frames the decoder says it holds back, which is what `shift` should be; 0 with
    /// presentation timestamps.
    pub held: Option<usize>,
    /// Decoding timestamps only, each different, so that they tell a lost packet: which packets
    /// are keyframes, as the file says.
    pub packets: Option<Arc<[bool]>>,
    /// H.264, whose decoder can find in the middle of a video that it must hold back more
    /// frames (two recordings joined into one): which packets are too small for a picture.
    grows: Option<Arc<[bool]>>,
}

impl Timestamps {
    pub fn new(pts: &[i64], decoding: bool) -> Timestamps {
        Timestamps {
            exact: !decoding && pts.windows(2).all(|w| w[0] < w[1]),
            pts: pts.into(),
            shift: Arc::default(),
            held: None,
            packets: None,
            grows: None,
        }
    }

    /// Those of a video's index.
    pub fn of(index: &FrameIndex) -> Timestamps {
        let mut times = Timestamps::new(&index.pts, index.pts_from_dts);
        times.held = index
            .held_back
            .map(|h| if index.pts_from_dts { h } else { 0 });
        if times.held.is_some() && index.pts_from_dts && index.pts.windows(2).all(|w| w[0] < w[1]) {
            let mut key: Arc<[bool]> = index.key.as_slice().into();
            if let Some(first) = Arc::make_mut(&mut key).first_mut() {
                *first = index.starts_with_key;
            }
            times.packets = Some(key);
            times.grows = (index.codec == "h264").then(|| index.hollow.as_slice().into());
        }
        times
    }

    /// The first index entry with timestamp `t`.
    fn find(&self, t: i64) -> Option<usize> {
        let i = self.pts.partition_point(|&p| p < t);
        (self.pts.get(i) == Some(&t)).then_some(i)
    }

    /// The frame at or before `n` that a stream meant to reach frame `n` starts at, and the
    /// timestamp of its picture (`None`: the video has no frames).
    pub fn start(&self, n: usize) -> (usize, Option<i64>) {
        let shift = self.shift.get().copied().or(self.held).unwrap_or(0);
        let last = self.pts.len().saturating_sub(1);
        let t = self.pts.get((n + shift).min(last)).copied();
        let first = t.and_then(|t| self.find(t)).unwrap_or(0);
        (first.saturating_sub(shift), t)
    }
}

/// Numbers the pictures of one stream.
#[derive(Debug)]
pub(crate) struct Numbering {
    times: Timestamps,
    /// The number of the next picture when none is missing.
    at: usize,
    /// When timestamps identify frames: one of this stream's has been found in the index.
    matched: bool,
    /// When counting: position in the index of the next timestamp, less `at`.
    shift: Option<usize>,
    /// The keyframe the stream was started at.
    from: usize,
    /// With [`Timestamps::packets`]: a keyframe has been seen.
    keyed: bool,
    /// With [`Timestamps::packets`]: the packet that brought out the last picture, the last one
    /// that brought out none though it should have, and how many I and P pictures must still
    /// come before one is certain to have been decoded after that.
    last: Option<usize>,
    lost: Option<usize>,
    doubt: usize,
    /// With [`Timestamps::grows`]: how many frames more than at the start are held back now.
    grown: usize,
}

impl Numbering {
    /// For a stream decoded from keyframe `from` that hands over pictures from frame `start`.
    pub fn new(times: Timestamps, from: usize, start: usize) -> Numbering {
        let shift = times.shift.get().copied().filter(|_| start > 0);
        Numbering {
            times,
            at: start,
            matched: false,
            shift,
            from,
            keyed: from == 0,
            last: None,
            lost: None,
            doubt: 0,
            grown: 0,
        }
    }

    /// How many pictures to keep back until the stream goes on or ends: the last ones come out
    /// without a packet of their own, so that a loss at the end shows only in their count.
    pub fn keep_back(&self, errors: bool) -> usize {
        match (&self.times.packets, self.times.held) {
            (Some(_), Some(held)) if errors => held + self.grown,
            _ => 0,
        }
    }

    /// At the end of the stream: a picture came for every packet.
    pub fn complete(&self) -> bool {
        let held = self.times.held.unwrap_or(0) + self.grown;
        self.times.packets.is_none()
            || self.last.map_or(0, |l| l + 1) == self.times.pts.len() + held
    }

    /// [`Numbering::place`] with [`Timestamps::packets`] (`keys`).
    fn place_by_packet(&mut self, keys: &[bool], pic: Picture, errors: bool) -> Place {
        let pts = &self.times.pts;
        let held = self.times.held.unwrap_or(0);
        let at = match pic.pts {
            Some(t) if pts.last().is_some_and(|&l| t > l) => {
                // Held back until the end.
                Some(self.last.map_or(pts.len(), |l| pts.len().max(l + 1)))
            }
            t => t.and_then(|t| self.times.find(t)),
        };
        let Some(at) = at.filter(|&a| self.last.is_none_or(|l| a > l)) else {
            self.doubt = held + 1;
            return Place::Doubt;
        };
        let is_key = |i: usize| keys.get(i) == Some(&true);
        if self.from == 0 && self.last.is_none() {
            // More frames held back than the decoder says: something is missing, unless the
            // file begins like that (cut at a keyframe with frames that need the one before;
            // the first picture is then frame 0, as for every program that counts them).
            let step = |w: &[i64], i: usize| w[i + 1].wrapping_sub(w[i]);
            let whole = pts
                .get(..=at)
                .is_some_and(|p| p.windows(3).all(|w| step(w, 0) == step(w, 1)));
            let own = !errors && pic.key && is_key(0) && whole;
            let _ = self.times.shift.set(if own { at } else { held });
        }
        if let (Some(l), Some(hollow)) = (self.last, &self.times.grows)
            && !errors
            && is_key(l + 1)
            && hollow.get(l + 1..at).is_some_and(|h| !h.contains(&true))
        {
            // The wait begins at a keyframe, the only place where a video can state another
            // number of frames to hold back, and every packet since the last picture can hold
            // one. Anywhere else pictures were lost, though ffmpeg reports no error: where a
            // packet is missing from the file it fills the gap in H.264's count of frames
            // itself, and may throw away the next pictures as out of order.
            self.grown += at - l - 1;
            self.last = Some(at - 1);
        }
        let held = held + self.grown;
        let shift = self.times.shift.get().map_or(held, |s| s + self.grown);
        let next = match self.last {
            Some(l) => at == l + 1,
            None => at == self.from + shift || pic.key && at.checked_sub(shift).is_some_and(is_key),
        };
        if !next {
            self.lost = Some(at.saturating_sub(1));
            self.doubt = held + 1;
        }
        // Without the first keyframe an MPEG decoder begins with a picture of its own making.
        let made_up = self.last.is_none() && !pic.key && pic.kind == '?';
        self.last = Some(at);
        let Some(n) = at.checked_sub(shift) else {
            return Place::Before;
        };
        if self.doubt > 0 {
            let group = (0..=n.min(pts.len() - 1)).rev().find(|&i| is_key(i));
            if pic.key && group > self.lost {
                // Everything lost belongs to the group before.
                self.doubt = 0;
            } else if matches!(pic.kind, 'I' | 'P' | 'S') {
                self.doubt -= 1;
            }
        }
        self.keyed |= pic.key;
        // A decoder that holds back one frame gives out a B-frame at once.
        if !self.keyed || made_up {
            Place::NoKey
        } else if self.doubt == 0 || held == 1 && pic.kind == 'B' {
            Place::Frame(n)
        } else {
            Place::Doubt
        }
    }

    /// The frame the next picture is, by its timestamp; `errors`: ffmpeg has reported an
    /// error in this stream.
    pub fn place(&mut self, pic: Picture, errors: bool) -> Place {
        let t = pic.pts;
        let found = t.and_then(|t| self.times.find(t));
        if self.at == 0 && self.last.is_none() && found.is_none() && !errors {
            // Timestamps that are not those of the packets at all.
            self.times.packets = None;
        }
        if let Some(packets) = self.times.packets.clone() {
            return self.place_by_packet(&packets, pic, errors);
        }
        if self.times.exact {
            match found {
                Some(i) if i >= self.at => {
                    self.matched = true;
                    self.at = i + 1;
                    return Place::Frame(i);
                }
                Some(_) if !self.matched => return Place::Before,
                None if !self.matched => self.times.exact = false,
                _ => return Place::Unknown,
            }
        }
        // Counting. After an error, a timestamp that is not the next one means that a frame
        // is missing, and which one cannot be told: with B-frames the timestamps are those
        // of other frames. One that cannot be compared does not even tell that.
        if self.shift.is_none() && errors {
            let held = self.times.held;
            if found.is_none_or(|i| held.is_some_and(|h| i > self.at + h)) {
                if self.at == 0 {
                    let _ = self.times.shift.set(held.unwrap_or(0));
                }
                return Place::Unknown;
            }
        }
        if let (Some(s), Some(t)) = (self.shift, t)
            && self.times.pts.get(self.at + s).is_some_and(|&p| p != t)
        {
            if errors {
                return Place::Unknown;
            }
            self.shift = None;
        }
        if self.shift.is_none() {
            self.shift = found.and_then(|i| i.checked_sub(self.at));
            if self.at == 0
                && let Some(s) = self.shift
            {
                let _ = self.times.shift.set(s);
            }
        }
        self.at += 1;
        Place::Frame(self.at - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_lines() {
        let p = "[Parsed_showinfo_1 @ 0x7f33] [info] n:   7 pts:  21504 pts_time:1.4     \
                 duration:    512 duration_time:0.0333333 fmt:yuv420p sar:1/1 s:320x240 i:P \
                 iskey:0 type:B ";
        let picture = |pts, kind| Picture {
            pts,
            key: false,
            kind,
        };
        assert_eq!(
            parse_line(p),
            LogLine::Picture(picture(Some(21504), 'B'), None)
        );
        assert_eq!(
            parse_line(&p.replace("iskey:0 type:B", "iskey:1 type:I")),
            LogLine::Picture(
                Picture {
                    pts: Some(21504),
                    key: true,
                    kind: 'I'
                },
                None
            )
        );
        assert_eq!(
            parse_line(&format!("{p}Invalid NAL unit size (0 > 29).\n")),
            LogLine::Picture(
                picture(Some(21504), 'B'),
                Some("Invalid NAL unit size (0 > 29).".into())
            )
        );
        assert_eq!(
            parse_line("[Parsed_showinfo_0 @ 0x1] [info] n:   0 pts:  NOPTS pts_time:NOPTS "),
            LogLine::Picture(picture(None, '?'), None)
        );
        assert_eq!(
            parse_line("[x @ 0x1] [info] config in time_base: 1/15360, frame_rate: 30/1"),
            LogLine::TimeBase(1, 15360)
        );
        assert_eq!(
            parse_line("[png @ 0x5] [error] Invalid PNG signature 0x0.\r\n"),
            LogLine::Error("[png @ 0x5] Invalid PNG signature 0x0.".into())
        );
        assert_eq!(
            parse_line("[info]     title           : n: 1 pts: 5 pts_time:5"),
            LogLine::Other
        );
    }

    fn places(times: &Timestamps, start: usize, seen: &[i64], errors: bool) -> Vec<Place> {
        let mut n = Numbering::new(times.clone(), 0, start);
        let picture = |t| Picture {
            pts: Some(t),
            ..Picture::default()
        };
        seen.iter().map(|&t| n.place(picture(t), errors)).collect()
    }

    #[test]
    fn timestamps_number_the_pictures() {
        use Place::{Before, Frame, Unknown};
        // Variable rate, not starting at 0.
        let t = Timestamps::new(&[90, 100, 130, 140, 200], false);
        assert_eq!(t.start(3), (3, Some(140)));
        assert_eq!(
            places(&t, 0, &[90, 100, 140, 200], true),
            [Frame(0), Frame(1), Frame(3), Frame(4)]
        );
        // The first is lost; one before the start is passed over.
        assert_eq!(places(&t, 0, &[100, 130], true), [Frame(1), Frame(2)]);
        assert_eq!(places(&t, 3, &[130, 200], true), [Before, Frame(4)]);
        // A timestamp of no frame, or one that goes back, after others that fitted.
        assert_eq!(places(&t, 0, &[90, 95], false), [Frame(0), Unknown]);
        assert_eq!(places(&t, 0, &[100, 90], false), [Frame(1), Unknown]);
        // Timestamps that never fit: counted, but not once ffmpeg has reported an error.
        assert_eq!(
            places(&t, 0, &[1, 2, 3], false),
            [Frame(0), Frame(1), Frame(2)]
        );
        assert_eq!(places(&t, 0, &[1], true), [Unknown]);
    }

    #[test]
    fn decoding_timestamps_only_show_that_a_picture_is_missing() {
        use Place::{Frame, Unknown};
        let t = Timestamps::new(&[0, 1, 2, 3, 4, 5], true);
        // Each picture has the timestamp two packets on, the last ones past the index.
        assert_eq!(
            places(&t, 0, &[2, 3, 4, 5, 6, 7], true),
            [Frame(0), Frame(1), Frame(2), Frame(3), Frame(4), Frame(5)]
        );
        assert_eq!(t.start(3), (3, Some(5)));
        assert_eq!(
            t.start(5),
            (3, Some(5)),
            "the last frames are reached by reading on"
        );
        assert_eq!(places(&t, 3, &[5, 6], true), [Frame(3), Frame(4)]);
        assert_eq!(
            places(&t, 0, &[2, 3, 5], true),
            [Frame(0), Frame(1), Unknown]
        );
        // Without an error an uneven timestamp is the file's own.
        assert_eq!(
            places(&t, 0, &[2, 3, 5], false),
            [Frame(0), Frame(1), Frame(2)]
        );
        // Frames that share a timestamp.
        let t = Timestamps::new(&[0, 1, 1, 2], false);
        assert!(!t.exact);
        assert_eq!(t.start(2), (1, Some(1)));
        assert_eq!(
            places(&t, 0, &[0, 1, 1, 2], true),
            [Frame(0), Frame(1), Frame(2), Frame(3)]
        );
        assert_eq!(
            places(&t, 0, &[0, 1, 2], true),
            [Frame(0), Frame(1), Unknown]
        );
    }

    /// The frames given to the pictures `seen` (timestamp and kind; `K` for a keyframe), `-1`
    /// for one in doubt.
    fn numbers(times: &Timestamps, from: usize, seen: &[(i64, char)], errors: bool) -> Vec<i64> {
        let mut n = Numbering::new(times.clone(), from, from);
        seen.iter()
            .map(|&(t, kind)| {
                let picture = Picture {
                    pts: Some(t),
                    key: kind == 'K',
                    kind: if kind == 'K' { 'I' } else { kind },
                };
                match n.place(picture, errors) {
                    Place::Frame(n) => n as i64,
                    Place::Doubt => -1,
                    other => panic!("{other:?} at {t}"),
                }
            })
            .collect()
    }

    /// `frames` packets a time unit apart, keyframes every 9.
    fn packets(frames: i64, held: usize) -> Timestamps {
        let mut t = Timestamps::new(&(0..frames).collect::<Vec<_>>(), true);
        t.held = Some(held);
        t.packets = Some((0..frames).map(|i| i % 9 == 0).collect());
        t
    }

    #[test]
    fn a_lost_packet_leaves_the_pictures_near_it_in_doubt() {
        // One frame held back (MPEG-4). Packets 1 to 3 are lost: the first picture comes late.
        let t = packets(18, 1);
        let seen = [(4, 'K'), (5, 'B'), (6, 'B'), (7, 'P'), (8, 'B')];
        assert_eq!(numbers(&t, 0, &seen, true), [-1, 4, 5, 6, 7]);
        assert_eq!(t.shift.get(), Some(&1), "not 4");
        // A file that begins with frames that cannot be decoded counts from the first picture.
        let t = packets(18, 1);
        let seen = [(3, 'K'), (4, 'B'), (5, 'B'), (6, 'P')];
        assert_eq!(numbers(&t, 0, &seen, false), [0, 1, 2, 3]);
        // Two held back (H.264), one lost in the middle, ffmpeg saying nothing: certain again
        // at the third I or P picture, or at a keyframe after the loss.
        let t = packets(18, 2);
        let seen = [(2, 'K'), (3, 'B'), (5, 'P'), (6, 'B'), (7, 'P'), (8, 'B')];
        let more = [(9, 'P'), (10, 'B')];
        assert_eq!(
            numbers(&t, 0, &[&seen[..], &more].concat(), false),
            [0, 1, -1, -1, -1, -1, 7, 8]
        );
        let more = [(11, 'K'), (12, 'B')];
        assert_eq!(
            numbers(
                &t,
                0,
                &[&seen[..], &[(9, 'B'), (10, 'B')], &more].concat(),
                false
            ),
            [0, 1, -1, -1, -1, -1, -1, -1, 9, 10]
        );
        // That keyframe is not certain when what was lost can belong to its own group.
        assert_eq!(numbers(&t, 0, &[(2, 'K'), (12, 'K')], true), [0, -1]);
    }

    #[test]
    fn a_decoder_that_begins_to_hold_frames_back_has_lost_none() {
        // H.264, none held back at first, two from the keyframe at packet 3 on.
        let mut t = packets(9, 0);
        t.packets = Some((0..9).map(|i| i % 3 == 0).collect());
        t.grows = Some([false; 9].into());
        let seen = [(0, 'K'), (1, 'P'), (2, 'P'), (5, 'P'), (6, 'B')];
        assert_eq!(numbers(&t, 0, &seen, false), [0, 1, 2, 3, 4]);
        // After an error, or where a packet holds no picture, those were lost.
        assert_eq!(numbers(&t, 0, &seen, true), [0, 1, 2, 5, 6]);
        t.grows = Some((0..9).map(|i| i == 3).collect());
        assert_eq!(numbers(&t, 0, &seen, false), [0, 1, 2, 5, 6]);
        // Nor does a decoder begin to hold frames back between keyframes.
        t.grows = Some([false; 9].into());
        t.packets = Some((0..9).map(|i| i == 0).collect());
        assert_eq!(numbers(&t, 0, &seen, false), [0, 1, 2, 5, 6]);
    }

    #[test]
    fn a_loss_at_the_end_shows_in_the_count() {
        let t = packets(5, 1);
        for (last, complete) in [(5, true), (4, false)] {
            let mut n = Numbering::new(t.clone(), 0, 0);
            for t in 1..=last {
                n.place(
                    Picture {
                        pts: Some(t),
                        key: t == 1,
                        kind: 'P',
                    },
                    true,
                );
            }
            assert_eq!(n.keep_back(true), 1);
            assert_eq!(n.complete(), complete);
        }
    }
}
