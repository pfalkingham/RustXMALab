//! Byte helpers shared by the native readers ([`crate::avi`], [`crate::cine`]): little-endian
//! fields, reading a block at an offset, and the order in which stored rows are taken.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// `len` bytes of `file` from `offset`.
pub(crate) fn read_at(file: &mut File, offset: u64, len: usize) -> std::io::Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

/// [`read_at`] of a source's open file. After an error the file at `path` is opened again and
/// read once more: one on a disk that went away and came back can be read only so.
pub(crate) fn read_open(
    file: &mut File,
    path: &Path,
    offset: u64,
    len: usize,
) -> std::io::Result<Vec<u8>> {
    read_at(file, offset, len).or_else(|e| {
        *file = File::open(path).map_err(|_| e)?;
        read_at(file, offset, len)
    })
}

pub(crate) fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

pub(crate) fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

pub(crate) fn i32_at(b: &[u8], o: usize) -> i32 {
    u32_at(b, o) as i32
}

/// Where each of `height` stored rows, `stride` units apart, starts, in the order of a
/// top-down image: the last stored row first when the rows are stored `bottom_up`.
pub(crate) fn row_starts(
    height: usize,
    stride: usize,
    bottom_up: bool,
) -> impl Iterator<Item = usize> {
    (0..height).map(move |k| if bottom_up { height - 1 - k } else { k } * stride)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_that_cannot_be_read_any_more_is_opened_again() {
        let path = std::env::temp_dir().join(format!("xma_read_open_{}", std::process::id()));
        std::fs::write(&path, b"0123456789").unwrap();
        // Open for writing only: reading fails, as from a disk that was taken away.
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        assert!(read_at(&mut file, 2, 3).is_err());
        assert_eq!(read_open(&mut file, &path, 2, 3).unwrap(), b"234");
        assert_eq!(read_at(&mut file, 5, 2).unwrap(), b"56", "it stays open");
        assert!(read_open(&mut file, &path, 8, 3).is_err(), "past the end");
        std::fs::remove_file(&path).unwrap();
    }
}
