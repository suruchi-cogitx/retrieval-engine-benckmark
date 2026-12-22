//! The chunk log: an append-only file, `chunks.jsonl`, with one JSON line per
//! committed batch.
//!
//! One line holds every change of one upload, so a batch is in the log
//! completely or not at all. If the program stops while a line is being
//! written, that line is incomplete. It is found and cut off when the
//! collection is opened, and the lines before it are never touched.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::Error;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum LineKind {
    /// One upload or delete. Removed again if the index never saved it.
    Batch,
    /// Written by compaction, and holds the whole collection. Never removed.
    Snapshot,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Line {
    pub kind: LineKind,
    pub ops: Vec<Op>,
}

/// One change. A replaced chunk is a `Delete` of its old vector plus a `Put`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub(super) enum Op {
    Put {
        /// The vector's ID in the index. Assigned by the collection, never reused.
        id: u64,
        version: u64,
        chunk_id: String,
        text_sha256: String,
        text: String,
        metadata: Map<String, Value>,
    },
    /// New metadata for an unchanged text. The vector stays.
    Metadata {
        id: u64,
        version: u64,
        metadata: Map<String, Value>,
    },
    Delete {
        id: u64,
    },
    /// Written by compaction, so that IDs and versions of deleted chunks are not reused.
    Counters {
        next_id: u64,
        next_version: u64,
    },
}

/// A complete line and where it starts in the file.
#[derive(Debug)]
pub(super) struct LogLine {
    pub offset: u64,
    pub line: Line,
}

#[derive(Debug)]
pub(super) struct LogContents {
    pub lines: Vec<LogLine>,
    /// Bytes up to the end of the last complete line. Anything after it is incomplete.
    pub valid_len: u64,
}

/// Reads every complete line.
///
/// The last line is incomplete if it has no newline or cannot be read: lines are
/// written whole and flushed to disk before the index changes, so such a line
/// was never committed. A damaged line anywhere else is real damage and an error.
pub(super) fn read(path: &Path) -> Result<LogContents, Error> {
    let bytes = fs::read(path).map_err(|e| Error::file(path, e))?;
    let mut lines = Vec::new();
    let mut offset = 0;
    while let Some(length) = bytes[offset..].iter().position(|&b| b == b'\n') {
        let end = offset + length + 1;
        match serde_json::from_slice::<Line>(&bytes[offset..offset + length]) {
            Ok(line) => lines.push(LogLine {
                offset: offset as u64,
                line,
            }),
            Err(_) if end == bytes.len() => break,
            Err(error) => {
                return Err(Error::Unavailable(format!(
                    "{} is damaged at byte {offset}: {error}",
                    path.display()
                )));
            }
        }
        offset = end;
    }
    Ok(LogContents {
        lines,
        valid_len: offset as u64,
    })
}

/// The log file, open for appending.
pub(super) struct ChunkLog {
    path: PathBuf,
    file: File,
    /// Bytes of complete lines.
    len: u64,
    /// True if a failed write could not be undone, so the file end is unknown.
    damaged: bool,
}

impl ChunkLog {
    /// Creates an empty log. Fails if the file exists.
    pub fn create(path: &Path) -> Result<Self, Error> {
        let file = OpenOptions::new()
            .append(true)
            .create_new(true)
            .open(path)
            .map_err(|e| Error::file(path, e))?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
            len: 0,
            damaged: false,
        })
    }

    /// Opens a log for appending, after cutting it to `len` bytes if it is longer.
    pub fn open(path: &Path, len: u64) -> Result<Self, Error> {
        let file = OpenOptions::new()
            .append(true)
            .open(path)
            .map_err(|e| Error::file(path, e))?;
        let current = file.metadata().map_err(|e| Error::file(path, e))?.len();
        if current != len {
            file.set_len(len)
                .and_then(|()| file.sync_all())
                .map_err(|e| Error::file(path, e))?;
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            len,
            damaged: false,
        })
    }

    /// Appends one line and waits until it is on disk.
    /// On failure, whatever part of the line reached the file is removed again.
    pub fn append(&mut self, line: &Line) -> Result<(), Error> {
        let mut bytes =
            serde_json::to_vec(line).map_err(|e| Error::file(&self.path, e.into()))?;
        bytes.push(b'\n');
        match self
            .file
            .write_all(&bytes)
            .and_then(|()| self.file.sync_data())
        {
            Ok(()) => {
                self.len += bytes.len() as u64;
                Ok(())
            }
            Err(error) => {
                let undone = self
                    .file
                    .set_len(self.len)
                    .and_then(|()| self.file.sync_data());
                self.damaged = undone.is_err();
                Err(Error::file(&self.path, error))
            }
        }
    }

    pub fn is_damaged(&self) -> bool {
        self.damaged
    }
}

/// Replaces a file in one step: a crash leaves either the old or the new file.
pub(super) fn write_atomically(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let temporary = path.with_extension("tmp");
    let write = || -> std::io::Result<()> {
        let mut file = File::create(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temporary, path)
    };
    if let Err(error) = write() {
        let _ = fs::remove_file(&temporary);
        return Err(Error::file(path, error));
    }
    sync_folder(path)
}

/// Makes a rename or a new file in the folder of `path` durable.
pub(super) fn sync_folder(path: &Path) -> Result<(), Error> {
    let folder = path.parent().unwrap_or(Path::new("."));
    File::open(folder)
        .and_then(|folder| folder.sync_all())
        .map_err(|e| Error::file(folder, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(id: u64) -> String {
        let line = Line {
            kind: LineKind::Batch,
            ops: vec![Op::Delete { id }],
        };
        serde_json::to_string(&line).unwrap() + "\n"
    }

    /// Writes `contents` to a file of its own and reads it back.
    fn read_text(name: &str, contents: &str) -> Result<LogContents, Error> {
        let path = std::env::temp_dir().join(format!("chunk-log-{name}-{}", std::process::id()));
        fs::write(&path, contents).unwrap();
        let result = read(&path);
        fs::remove_file(&path).unwrap();
        result
    }

    #[test]
    fn complete_lines_are_read() {
        let contents = read_text("complete", &(line(1) + &line(2))).unwrap();
        assert_eq!(contents.lines.len(), 2);
        assert_eq!(contents.lines[1].offset, line(1).len() as u64);
        assert_eq!(contents.valid_len, (line(1).len() + line(2).len()) as u64);
    }

    #[test]
    fn a_last_line_without_newline_is_incomplete() {
        let text = line(1) + r#"{"kind":"batch","ops":[{"op":"del"#;
        let contents = read_text("no-newline", &text).unwrap();
        assert_eq!(contents.lines.len(), 1);
        assert_eq!(contents.valid_len, line(1).len() as u64);
    }

    #[test]
    fn an_unreadable_last_line_is_incomplete() {
        let text = line(1) + "\0\0\0\0\n";
        let contents = read_text("zeros", &text).unwrap();
        assert_eq!(contents.lines.len(), 1);
        assert_eq!(contents.valid_len, line(1).len() as u64);
    }

    #[test]
    fn a_damaged_line_before_the_end_is_an_error() {
        let text = line(1) + "not json\n" + &line(2);
        let result = read_text("damaged", &text);
        assert!(matches!(result, Err(Error::Unavailable(_))));
    }
}
