//! Operations: the only way to change a graph.
//!
//! The log holds operations, not results. Recovery applies them with the same
//! code as live use, and applying is deterministic, so a replayed graph equals
//! the one that was lost. Parameters that affect the outcome are part of the
//! operation, so changing a default later doesn't change old logs.

use crate::util::{crc32, Malformed, Reader, Writer};

type R<T> = Result<T, Malformed>;

#[derive(Clone, Debug, PartialEq)]
pub enum CueVec {
    Sparse(Box<[(u32, f32)]>),
    Dense(Box<[f32]>),
}

impl CueVec {
    /// Keeps only the non-zero values when there are few (character-trigram vectors).
    pub fn new(v: &[f32]) -> CueVec {
        let nonzero = v.iter().filter(|x| **x != 0.0).count();
        if nonzero * 4 < v.len() {
            CueVec::Sparse(
                v.iter().enumerate().filter(|(_, x)| **x != 0.0).map(|(i, x)| (i as u32, *x)).collect(),
            )
        } else {
            CueVec::Dense(v.into())
        }
    }
    pub fn write(this: &Option<CueVec>, w: &mut Writer) {
        match this {
            None => w.u8(0),
            Some(CueVec::Sparse(v)) => {
                w.u8(1);
                w.list(v, |w, (i, x)| {
                    w.len(*i as usize);
                    w.f32(*x);
                });
            }
            Some(CueVec::Dense(v)) => {
                w.u8(2);
                w.list(v, |w, x| w.f32(*x));
            }
        }
    }
    pub fn read(r: &mut Reader) -> R<Option<CueVec>> {
        Ok(match r.u8()? {
            0 => None,
            1 => Some(CueVec::Sparse(r.list(|r| Ok((r.len()? as u32, r.f32()?)))?.into())),
            2 => Some(CueVec::Dense(r.list(|r| r.f32())?.into())),
            _ => return Err(Malformed),
        })
    }
}

/// A memory's text. Checksummed on its own, because it is read on its own.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Text {
    pub gist: String,
    pub meta: String,
    pub raw: String,
}

/// Sizes of the three parts, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TextSize {
    pub gist: u32,
    pub meta: u32,
    pub raw: u32,
}

impl TextSize {
    /// Bytes on disk: two checksums and the parts. The raw text comes last, so
    /// dropping it needs no rewrite.
    pub fn stored(&self) -> usize {
        8 + self.gist as usize + self.meta as usize + self.raw as usize
    }
}

impl Text {
    pub fn size(&self) -> TextSize {
        TextSize {
            gist: self.gist.len() as u32,
            meta: self.meta.len() as u32,
            raw: self.raw.len() as u32,
        }
    }
    pub fn write(&self, out: &mut Vec<u8>) {
        let start = out.len();
        out.extend_from_slice(&[0; 8]);
        out.extend_from_slice(self.gist.as_bytes());
        out.extend_from_slice(self.meta.as_bytes());
        let kept = crc32(&out[start + 8..]);
        out.extend_from_slice(self.raw.as_bytes());
        out[start..start + 4].copy_from_slice(&kept.to_le_bytes());
        out[start + 4..start + 8].copy_from_slice(&crc32(self.raw.as_bytes()).to_le_bytes());
    }
    pub fn read(data: &[u8], size: TextSize) -> R<Text> {
        let mut r = Reader::new(data);
        let (kept, raw_crc) = (r.u32()?, r.u32()?);
        let head = r.take(size.gist as usize + size.meta as usize)?;
        let raw = r.take(size.raw as usize)?;
        if crc32(head) != kept || (size.raw > 0 && crc32(raw) != raw_crc) {
            return Err(Malformed);
        }
        let text = |b: &[u8]| String::from_utf8(b.to_vec()).map_err(|_| Malformed);
        let (gist, meta) = head.split_at(size.gist as usize);
        Ok(Text { gist: text(gist)?, meta: text(meta)?, raw: text(raw)? })
    }
}

/// Text inside an operation: the content when it is new, its place when it was
/// read back from a log.
#[derive(Clone, Debug)]
pub enum Body {
    New(Text),
    /// Offset within the record's payload.
    At(usize, TextSize),
}

#[derive(Clone, Debug)]
pub struct Store {
    pub id: u64,
    pub created: f64,
    pub importance: f64,
    pub valence: f32,
    pub kind: String,
    pub sig: u64,
    pub order: Vec<u32>,
    pub cues: Vec<(String, u8, f32, Option<CueVec>)>,
    pub facets: Vec<u64>,
    /// The memory just before this one, if they belong together in time.
    pub prev: Option<u64>,
    pub learning_rate: f64,
    pub max_pairs: u32,
    pub vector: Vec<f32>,
    pub body: Body,
}

#[derive(Clone, Debug)]
pub enum Op {
    Store(Box<Store>),
    Touch { id: u64, now: f64, importance: f64, stated: bool },
    Link { a: u64, b: u64, weight: f64 },
    Cue { label: String, kind: u8, now: f64, vec: Option<CueVec> },
    Associate { a: String, b: String, weight: f64 },
    Remove { ids: Vec<u64> },
    RemoveCues { labels: Vec<String> },
    SetText { id: u64, facets: Vec<u64>, keep_vector: bool, body: Body },
    Merge { keep: u64, drop: u64, now: f64 },
    DropRaw { before: f64 },
    /// Applies to the cues whose label hash falls in one of `parts` parts.
    Decay { factor: f64, prune_below: f64, part: u32, parts: u32 },
    PruneOrphans,
    Consolidated { now: f64 },
    /// Vectors of another embedder were in use; forget them all.
    Embedder { name: String },
    CueVector { label: String, vec: Option<CueVec> },
    TextVector { id: u64, vector: Vec<f32> },
    /// Something was forgotten on purpose: no older file may survive.
    Purge,
}

fn write_body(w: &mut Writer, body: &Body) {
    let Body::New(text) = body else { unreachable!("only new text is written") };
    let size = text.size();
    w.u32(size.gist);
    w.u32(size.meta);
    w.u32(size.raw);
    text.write(&mut w.0);
}

fn read_body(r: &mut Reader) -> R<Body> {
    let size = TextSize { gist: r.u32()?, meta: r.u32()?, raw: r.u32()? };
    let at = r.at;
    r.take(size.stored())?;
    Ok(Body::At(at, size))
}

impl Op {
    pub fn write(&self, w: &mut Writer) {
        match self {
            Op::Store(s) => {
                w.u8(1);
                w.u64(s.id);
                w.f64(s.created);
                w.f64(s.importance);
                w.f32(s.valence);
                w.str(&s.kind);
                w.u64(s.sig);
                w.list(&s.order, |w, x| w.u32(*x));
                w.list(&s.cues, |w, (label, kind, sal, vec)| {
                    w.str(label);
                    w.u8(*kind);
                    w.f32(*sal);
                    CueVec::write(vec, w);
                });
                w.list(&s.facets, |w, x| w.u64(*x));
                w.u8(s.prev.is_some() as u8);
                w.u64(s.prev.unwrap_or(0));
                w.f64(s.learning_rate);
                w.u32(s.max_pairs);
                w.list(&s.vector, |w, x| w.f32(*x));
                write_body(w, &s.body);
            }
            Op::Touch { id, now, importance, stated } => {
                w.u8(2);
                w.u64(*id);
                w.f64(*now);
                w.f64(*importance);
                w.u8(*stated as u8);
            }
            Op::Link { a, b, weight } => {
                w.u8(3);
                w.u64(*a);
                w.u64(*b);
                w.f64(*weight);
            }
            Op::Cue { label, kind, now, vec } => {
                w.u8(4);
                w.str(label);
                w.u8(*kind);
                w.f64(*now);
                CueVec::write(vec, w);
            }
            Op::Associate { a, b, weight } => {
                w.u8(5);
                w.str(a);
                w.str(b);
                w.f64(*weight);
            }
            Op::Remove { ids } => {
                w.u8(6);
                w.list(ids, |w, x| w.u64(*x));
            }
            Op::RemoveCues { labels } => {
                w.u8(7);
                w.list(labels, |w, x| w.str(x));
            }
            Op::SetText { id, facets, keep_vector, body } => {
                w.u8(8);
                w.u64(*id);
                w.list(facets, |w, x| w.u64(*x));
                w.u8(*keep_vector as u8);
                write_body(w, body);
            }
            Op::Merge { keep, drop, now } => {
                w.u8(9);
                w.u64(*keep);
                w.u64(*drop);
                w.f64(*now);
            }
            Op::DropRaw { before } => {
                w.u8(10);
                w.f64(*before);
            }
            Op::Decay { factor, prune_below, part, parts } => {
                w.u8(11);
                w.f64(*factor);
                w.f64(*prune_below);
                w.u32(*part);
                w.u32(*parts);
            }
            Op::PruneOrphans => w.u8(12),
            Op::Consolidated { now } => {
                w.u8(13);
                w.f64(*now);
            }
            Op::Embedder { name } => {
                w.u8(14);
                w.str(name);
            }
            Op::CueVector { label, vec } => {
                w.u8(15);
                w.str(label);
                CueVec::write(vec, w);
            }
            Op::TextVector { id, vector } => {
                w.u8(16);
                w.u64(*id);
                w.list(vector, |w, x| w.f32(*x));
            }
            Op::Purge => w.u8(17),
        }
    }

    pub fn read(r: &mut Reader) -> R<Op> {
        Ok(match r.u8()? {
            1 => Op::Store(Box::new(Store {
                id: r.u64()?,
                created: r.f64()?,
                importance: r.f64()?,
                valence: r.f32()?,
                kind: r.str()?.into(),
                sig: r.u64()?,
                order: r.list(|r| r.u32())?,
                cues: r.list(|r| Ok((r.str()?.into(), r.u8()?, r.f32()?, CueVec::read(r)?)))?,
                facets: r.list(|r| r.u64())?,
                prev: {
                    let some = r.u8()? != 0;
                    let id = r.u64()?;
                    some.then_some(id)
                },
                learning_rate: r.f64()?,
                max_pairs: r.u32()?,
                vector: r.list(|r| r.f32())?,
                body: read_body(r)?,
            })),
            2 => Op::Touch { id: r.u64()?, now: r.f64()?, importance: r.f64()?, stated: r.u8()? != 0 },
            3 => Op::Link { a: r.u64()?, b: r.u64()?, weight: r.f64()? },
            4 => Op::Cue { label: r.str()?.into(), kind: r.u8()?, now: r.f64()?, vec: CueVec::read(r)? },
            5 => Op::Associate { a: r.str()?.into(), b: r.str()?.into(), weight: r.f64()? },
            6 => Op::Remove { ids: r.list(|r| r.u64())? },
            7 => Op::RemoveCues { labels: r.list(|r| Ok(r.str()?.into()))? },
            8 => Op::SetText {
                id: r.u64()?,
                facets: r.list(|r| r.u64())?,
                keep_vector: r.u8()? != 0,
                body: read_body(r)?,
            },
            9 => Op::Merge { keep: r.u64()?, drop: r.u64()?, now: r.f64()? },
            10 => Op::DropRaw { before: r.f64()? },
            11 => Op::Decay { factor: r.f64()?, prune_below: r.f64()?, part: r.u32()?, parts: r.u32()?.max(1) },
            12 => Op::PruneOrphans,
            13 => Op::Consolidated { now: r.f64()? },
            14 => Op::Embedder { name: r.str()?.into() },
            15 => Op::CueVector { label: r.str()?.into(), vec: CueVec::read(r)? },
            16 => Op::TextVector { id: r.u64()?, vector: r.list(|r| r.f32())? },
            17 => Op::Purge,
            _ => return Err(Malformed),
        })
    }
}
