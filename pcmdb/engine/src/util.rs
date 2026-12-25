//! Hashing, checksums and the byte format. Everything is little-endian.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// A fast hasher for small keys (the FxHash scheme). Not for untrusted input
/// that is trying to collide; the string keys here use the std hasher.
#[derive(Default, Clone, Copy)]
pub struct FxHasher(u64);

impl Hasher for FxHasher {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

pub type Map<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

const fn crc_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut n = 1;
    while n < 8 {
        let mut i = 0;
        while i < 256 {
            t[n][i] = (t[n - 1][i] >> 8) ^ t[0][(t[n - 1][i] & 255) as usize];
            i += 1;
        }
        n += 1;
    }
    t
}
static CRC: [[u32; 256]; 8] = crc_tables();

/// CRC-32 (IEEE), eight bytes at a time.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    let mut chunks = data.chunks_exact(8);
    for b in &mut chunks {
        let lo = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) ^ c;
        let hi = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        c = CRC[7][(lo & 255) as usize]
            ^ CRC[6][(lo >> 8 & 255) as usize]
            ^ CRC[5][(lo >> 16 & 255) as usize]
            ^ CRC[4][(lo >> 24) as usize]
            ^ CRC[3][(hi & 255) as usize]
            ^ CRC[2][(hi >> 8 & 255) as usize]
            ^ CRC[1][(hi >> 16 & 255) as usize]
            ^ CRC[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        c = CRC[0][((c ^ b as u32) & 255) as usize] ^ (c >> 8);
    }
    !c
}

#[derive(Default)]
pub struct Writer(pub Vec<u8>);

impl Writer {
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn f64(&mut self, v: f64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    /// Small numbers in few bytes (LEB128).
    pub fn len(&mut self, v: usize) {
        let mut v = v as u64;
        while v >= 128 {
            self.0.push(v as u8 | 128);
            v >>= 7;
        }
        self.0.push(v as u8);
    }
    pub fn bytes(&mut self, v: &[u8]) {
        self.len(v.len());
        self.0.extend_from_slice(v);
    }
    pub fn str(&mut self, v: &str) {
        self.bytes(v.as_bytes());
    }
    pub fn list<T>(&mut self, items: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.len(items.len());
        for x in items {
            f(self, x);
        }
    }
}

/// The data doesn't have the expected form.
#[derive(Debug, Clone, Copy)]
pub struct Malformed;

pub struct Reader<'a> {
    pub data: &'a [u8],
    pub at: usize,
}

type R<T> = Result<T, Malformed>;

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Reader { data, at: 0 }
    }
    pub fn done(&self) -> bool {
        self.at == self.data.len()
    }
    pub fn take(&mut self, n: usize) -> R<&'a [u8]> {
        let end = self.at.checked_add(n).ok_or(Malformed)?;
        let out = self.data.get(self.at..end).ok_or(Malformed)?;
        self.at = end;
        Ok(out)
    }
    fn array<const N: usize>(&mut self) -> R<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| Malformed)
    }
    pub fn u8(&mut self) -> R<u8> {
        Ok(self.array::<1>()?[0])
    }
    pub fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    pub fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    pub fn f32(&mut self) -> R<f32> {
        Ok(f32::from_le_bytes(self.array()?))
    }
    pub fn f64(&mut self) -> R<f64> {
        Ok(f64::from_le_bytes(self.array()?))
    }
    pub fn len(&mut self) -> R<usize> {
        let mut v = 0u64;
        for shift in (0..63).step_by(7) {
            let b = self.u8()?;
            v |= ((b & 127) as u64) << shift;
            if b < 128 {
                return usize::try_from(v).map_err(|_| Malformed);
            }
        }
        Err(Malformed)
    }
    pub fn bytes(&mut self) -> R<&'a [u8]> {
        let n = self.len()?;
        self.take(n)
    }
    pub fn str(&mut self) -> R<&'a str> {
        std::str::from_utf8(self.bytes()?).map_err(|_| Malformed)
    }
    pub fn list<T>(&mut self, mut f: impl FnMut(&mut Self) -> R<T>) -> R<Vec<T>> {
        let n = self.len()?;
        if n > self.data.len() - self.at {
            return Err(Malformed); // every item takes at least one byte
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(f(self)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_matches_the_standard() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn numbers_and_strings_round_trip() {
        let mut w = Writer::default();
        for n in [0, 1, 127, 128, 300, 1 << 40] {
            w.len(n);
        }
        w.str("héllo 巴黎");
        w.f64(-0.5);
        let mut r = Reader::new(&w.0);
        for n in [0, 1, 127, 128, 300, 1 << 40] {
            assert_eq!(r.len().unwrap(), n);
        }
        assert_eq!(r.str().unwrap(), "héllo 巴黎");
        assert_eq!(r.f64().unwrap(), -0.5);
        assert!(r.done() && r.u8().is_err());
    }
}
