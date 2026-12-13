//! In-memory ZIP archive reader (STORED and DEFLATE entries), for packaged
//! data archives such as Python wheels. Whole-archive bytes in, entry bytes
//! out. Classic (non-ZIP64) archives only: data packages stay far below 4 GB.
//! [`write_stored`] packs files into a STORED archive (assets gathered from
//! separate downloads).

use std::collections::HashMap;

#[derive(Debug)]
pub enum ZipError {
    /// Signature missing, truncated record or an entry past the end.
    Bad(&'static str),
    /// Compression method other than STORED (0) / DEFLATE (8).
    Method(u16),
    Inflate(String),
    Missing(String),
}

impl std::fmt::Display for ZipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bad(w) => write!(f, "bad zip: {w}"),
            Self::Method(m) => write!(f, "unsupported zip compression method {m}"),
            Self::Inflate(e) => write!(f, "zip inflate: {e}"),
            Self::Missing(n) => write!(f, "{n} is not in the zip"),
        }
    }
}

impl std::error::Error for ZipError {}

struct Entry {
    method: u16,
    comp: usize,
    size: usize,
    local: usize,
}

pub struct ZipArchive<'a> {
    bytes: &'a [u8],
    entries: HashMap<String, Entry>,
}

fn u16_at(b: &[u8], o: usize) -> Result<u16, ZipError> {
    b.get(o..o + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or(ZipError::Bad("truncated"))
}

fn u32_at(b: &[u8], o: usize) -> Result<u32, ZipError> {
    b.get(o..o + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or(ZipError::Bad("truncated"))
}

impl<'a> ZipArchive<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Self, ZipError> {
        const EOCD: u32 = 0x0605_4b50;
        let lo = bytes.len().saturating_sub(65_557);
        let eocd = (lo..=bytes.len().saturating_sub(22))
            .rev()
            .find(|&i| u32_at(bytes, i).is_ok_and(|s| s == EOCD))
            .ok_or(ZipError::Bad("no end of central directory"))?;
        let count = u16_at(bytes, eocd + 10)? as usize;
        let mut p = u32_at(bytes, eocd + 16)? as usize;
        let mut entries = HashMap::with_capacity(count);
        for _ in 0..count {
            if u32_at(bytes, p)? != 0x0201_4b50 {
                return Err(ZipError::Bad("bad central directory header"));
            }
            let name_len = u16_at(bytes, p + 28)? as usize;
            let extra = u16_at(bytes, p + 30)? as usize;
            let comment = u16_at(bytes, p + 32)? as usize;
            let name = bytes
                .get(p + 46..p + 46 + name_len)
                .ok_or(ZipError::Bad("truncated name"))?;
            entries.insert(
                String::from_utf8_lossy(name).into_owned(),
                Entry {
                    method: u16_at(bytes, p + 10)?,
                    comp: u32_at(bytes, p + 20)? as usize,
                    size: u32_at(bytes, p + 24)? as usize,
                    local: u32_at(bytes, p + 42)? as usize,
                },
            );
            p += 46 + name_len + extra + comment;
        }
        Ok(Self { bytes, entries })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// The uncompressed bytes of entry `name`.
    pub fn read(&self, name: &str) -> Result<Vec<u8>, ZipError> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| ZipError::Missing(name.to_string()))?;
        let b = self.bytes;
        if u32_at(b, e.local)? != 0x0403_4b50 {
            return Err(ZipError::Bad("bad local header"));
        }
        let start =
            e.local + 30 + u16_at(b, e.local + 26)? as usize + u16_at(b, e.local + 28)? as usize;
        let data = b
            .get(start..start + e.comp)
            .ok_or(ZipError::Bad("entry past end"))?;
        match e.method {
            0 => Ok(data.to_vec()),
            8 => {
                let out = miniz_oxide::inflate::decompress_to_vec_with_limit(data, e.size)
                    .map_err(|err| ZipError::Inflate(format!("{name}: {err:?}")))?;
                if out.len() != e.size {
                    return Err(ZipError::Inflate(format!("{name}: size mismatch")));
                }
                Ok(out)
            }
            m => Err(ZipError::Method(m)),
        }
    }
}

/// Decompress a gzip member (RFC 1952), e.g. a `.gz` file read from an archive.
/// A STORED (uncompressed) zip of `files` (name, bytes), in order.
pub fn write_stored(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    let le16 = |v: &mut Vec<u8>, x: u16| v.extend_from_slice(&x.to_le_bytes());
    let le32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
    for (name, data) in files {
        let crc = crc32fast::hash(data);
        let offset = out.len() as u32;
        let (n, len) = (name.len() as u16, data.len() as u32);
        // Local header: version 20, no flags, STORED, zero time/date.
        le32(&mut out, 0x0403_4b50);
        for x in [20u16, 0, 0, 0, 0] {
            le16(&mut out, x);
        }
        for x in [crc, len, len] {
            le32(&mut out, x);
        }
        le16(&mut out, n);
        le16(&mut out, 0);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
        le32(&mut central, 0x0201_4b50);
        for x in [20u16, 20, 0, 0, 0, 0] {
            le16(&mut central, x);
        }
        for x in [crc, len, len] {
            le32(&mut central, x);
        }
        for x in [n, 0, 0, 0, 0] {
            le16(&mut central, x);
        }
        le32(&mut central, 0);
        le32(&mut central, offset);
        central.extend_from_slice(name.as_bytes());
    }
    let (cd_at, cd_len, count) = (out.len() as u32, central.len() as u32, files.len() as u16);
    out.extend_from_slice(&central);
    le32(&mut out, 0x0605_4b50);
    for x in [0u16, 0, count, count] {
        le16(&mut out, x);
    }
    le32(&mut out, cd_len);
    le32(&mut out, cd_at);
    le16(&mut out, 0);
    out
}

/// Inflate a raw deflate stream (a zip member's stored bytes).
pub fn inflate_raw(data: &[u8]) -> Result<Vec<u8>, ZipError> {
    miniz_oxide::inflate::decompress_to_vec(data).map_err(|e| ZipError::Inflate(format!("{e:?}")))
}

pub fn gunzip(gz: &[u8]) -> Result<Vec<u8>, ZipError> {
    if gz.len() < 18 || gz[0] != 0x1f || gz[1] != 0x8b || gz[2] != 8 {
        return Err(ZipError::Bad("not a gzip member"));
    }
    let flags = gz[3];
    let mut p = 10usize;
    if flags & 4 != 0 {
        p += 2 + u16_at(gz, p)? as usize; // FEXTRA
    }
    for bit in [8u8, 16] {
        if flags & bit != 0 {
            // FNAME / FCOMMENT: zero-terminated
            p += gz
                .get(p..)
                .and_then(|s| s.iter().position(|&c| c == 0))
                .ok_or(ZipError::Bad("unterminated gzip header field"))?
                + 1;
        }
    }
    if flags & 2 != 0 {
        p += 2; // FHCRC
    }
    let body = gz
        .get(p..gz.len() - 8)
        .ok_or(ZipError::Bad("truncated gzip"))?;
    miniz_oxide::inflate::decompress_to_vec(body).map_err(|e| ZipError::Inflate(format!("{e:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_round_trip() {
        let files = vec![
            ("a/b.txt".to_string(), b"hello".to_vec()),
            ("c.bin".to_string(), vec![0u8, 1, 2, 255]),
        ];
        let z = write_stored(&files);
        let r = ZipArchive::new(&z).unwrap();
        for (n, d) in &files {
            assert_eq!(&r.read(n).unwrap(), d);
        }
    }
}
