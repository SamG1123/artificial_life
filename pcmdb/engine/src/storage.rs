//! Files: the log, the snapshots and reading texts back.
//!
//! A store is a directory with, for some number N,
//!
//!   pcmdb.N.snap       the graph and all texts as they were when log N began
//!   pcmdb.N.snap.bak   a second copy, in case the first gets damaged
//!   pcmdb.N.log        every operation since (and pcmdb.N+1.log, ... while a
//!                      new snapshot is being written)
//!
//! Records in both are framed as magic, length, CRC-32, payload. A half-written
//! record at the end of a log is what a crash leaves behind and is cut off.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::graph::{Graph, Place, Source, Trace, NONE};
use crate::op::{CueVec, Op, Text, TextSize};
use crate::util::{crc32, Malformed, Map, Reader, Writer};

const RECORD: [u8; 4] = [0xF5, b'P', b'C', 0x01];
const FRAME: usize = 12;
const LOG_MAGIC: &[u8; 8] = b"PCMDBLOG";
const SNAP_MAGIC: &[u8; 8] = b"PCMDBSNP";
const VERSION: u32 = 1;
const LOG_HEADER: u64 = 12;
const SNAP_HEADER: u64 = 40;
const BLOCK: usize = 1 << 20;
/// Bytes of a text's two checksums.
const TEXT_HEAD: usize = 8;

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Locked,
    ReadOnly,
    Closed,
    /// Damaged beyond what the backup can repair (only when opened read-only).
    Damaged(String),
    Version(u32),
    TooBig,
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

pub fn path(dir: &Path, n: u32, suffix: &str) -> PathBuf {
    dir.join(format!("pcmdb.{n}.{suffix}"))
}

/// Numbers of the files with this suffix, ascending.
pub fn list(dir: &Path, suffix: &str) -> io::Result<Vec<u32>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir)? {
        let name = entry?.file_name();
        let number = name.to_str().and_then(|n| n.strip_prefix("pcmdb.")).and_then(|n| n.split_once('.'));
        if let Some((n, rest)) = number {
            if rest == suffix {
                out.extend(n.parse::<u32>());
            }
        }
    }
    out.sort_unstable();
    Ok(out)
}

/// Makes created, renamed and deleted names survive a power loss.
pub fn sync_dir(_dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    File::open(_dir)?.sync_all()?;
    Ok(())
}

pub fn read_at(file: &File, buf: &mut [u8], at: u64) -> io::Result<()> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_exact_at(file, buf, at);
    #[cfg(windows)]
    {
        let (mut done, len) = (0, buf.len());
        while done < len {
            match std::os::windows::fs::FileExt::seek_read(file, &mut buf[done..], at + done as u64) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

fn frame(payload: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&RECORD);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&crc32(payload).to_le_bytes());
    out.extend_from_slice(payload);
}

/// The payload of the record at `at`, if it is whole and undamaged.
fn record(data: &[u8], at: usize) -> Option<&[u8]> {
    let head = data.get(at..at + FRAME)?;
    if head[..4] != RECORD {
        return None;
    }
    let len = u32::from_le_bytes(head[4..8].try_into().ok()?) as usize;
    let payload = data.get(at + FRAME..(at + FRAME).checked_add(len)?)?;
    (crc32(payload).to_le_bytes() == head[8..12]).then_some(payload)
}

// ── texts ────────────────────────────────────────────────────────

/// Files that texts are read from, by number (see `snap_key`, `log_key`).
#[derive(Default, Clone)]
pub struct Files(Map<u32, (Arc<File>, Option<Arc<File>>)>);

pub fn snap_key(n: u32) -> u32 {
    n * 2
}
pub fn log_key(n: u32) -> u32 {
    n * 2 + 1
}

impl Files {
    pub fn add(&mut self, key: u32, file: Arc<File>, copy: Option<Arc<File>>) {
        self.0.insert(key, (file, copy));
    }
    pub fn drop_before(&mut self, key: u32) {
        self.0.retain(|k, _| *k >= key);
    }

    /// The bytes of a text, checked. Falls back to the snapshot's second copy.
    fn bytes(&self, file: u32, at: u64, size: TextSize) -> io::Result<Vec<u8>> {
        let (main, copy) = self.0.get(&file).ok_or(io::ErrorKind::NotFound)?;
        let mut buf = vec![0; size.stored()];
        let mut result = read_at(main, &mut buf, at);
        for next in [Some(main), copy.as_ref()].into_iter().flatten() {
            result = read_at(next, &mut buf, at);
            if result.is_ok() {
                if Text::read(&buf, size).is_ok() {
                    return Ok(buf);
                }
                result = Err(io::Error::new(io::ErrorKind::InvalidData, "a memory's text is damaged"));
            }
        }
        Err(result.err().unwrap_or(io::ErrorKind::InvalidData.into()))
    }

    pub fn text(&self, place: &Place, size: TextSize) -> io::Result<Text> {
        match place {
            Place::Memory(text) => Ok((**text).clone()),
            Place::Disk { file, at } => {
                let bytes = self.bytes(*file, *at, size)?;
                Text::read(&bytes, size).map_err(|_| io::ErrorKind::InvalidData.into())
            }
        }
    }
}

// ── log ──────────────────────────────────────────────────────────

pub struct Log {
    pub number: u32,
    pub file: Arc<File>,
    pub len: u64,
}

impl Log {
    pub fn create(dir: &Path, number: u32) -> io::Result<Log> {
        let mut file = OpenOptions::new().read(true).write(true).create_new(true).open(path(dir, number, "log"))?;
        file.write_all(LOG_MAGIC)?;
        file.write_all(&VERSION.to_le_bytes())?;
        file.sync_all()?;
        sync_dir(dir)?;
        Ok(Log { number, file: Arc::new(file), len: LOG_HEADER })
    }

    /// Writes one record and returns its payload and where the payload begins.
    /// After an error the log is as it was.
    pub fn append(&mut self, ops: &[Op]) -> Result<(Vec<u8>, u64)> {
        let mut w = Writer::default();
        w.list(ops, |w, op| op.write(w));
        if w.0.len() > u32::MAX as usize {
            return Err(Error::TooBig);
        }
        let mut data = Vec::with_capacity(w.0.len() + FRAME);
        frame(&w.0, &mut data);
        let mut file = &*self.file;
        let written = file.seek(SeekFrom::Start(self.len)).and_then(|_| file.write_all(&data));
        if let Err(e) = written {
            let _ = self.file.set_len(self.len);
            return Err(e.into());
        }
        let at = self.len + FRAME as u64;
        self.len += data.len() as u64;
        Ok((w.0, at))
    }
}

pub fn read_ops(payload: &[u8]) -> std::result::Result<Vec<Op>, Malformed> {
    let mut r = Reader::new(payload);
    let ops = r.list(Op::read)?;
    if r.done() { Ok(ops) } else { Err(Malformed) }
}

/// What replaying a log found.
pub struct Replayed {
    /// Where the next record goes.
    pub end: u64,
    /// Damage before the end, as opposed to a half-written last record.
    pub damaged: bool,
}

/// Applies a log to the graph, skipping damaged parts.
pub fn replay(file: &mut File, number: u32, graph: &mut Graph) -> Result<Replayed> {
    let mut data = Vec::new();
    file.seek(SeekFrom::Start(0))?;
    file.read_to_end(&mut data)?;
    let header = data.get(..LOG_HEADER as usize);
    let mut damaged = false;
    match header {
        Some(h) if h[..8] == *LOG_MAGIC => {
            let version = u32::from_le_bytes([h[8], h[9], h[10], h[11]]);
            if version != VERSION {
                return Err(Error::Version(version));
            }
        }
        _ => damaged = !data.is_empty(),
    }
    let mut at = LOG_HEADER as usize;
    let mut end = at;
    while at < data.len() {
        let ops = record(&data, at).and_then(|p| Some((read_ops(p).ok()?, p.len())));
        if let Some((ops, len)) = ops {
            damaged |= at != end; // something unreadable lies between
            let source = Source { file: log_key(number), payload: (at + FRAME) as u64 };
            ops.into_iter().for_each(|op| graph.apply(op, source));
            at += FRAME + len;
            end = at;
        } else {
            let next = data[at + 1..].windows(4).position(|w| *w == RECORD);
            at = next.map_or(data.len(), |n| at + 1 + n);
        }
    }
    Ok(Replayed { end: end as u64, damaged })
}

// ── snapshots ────────────────────────────────────────────────────

struct Blocks<W: Write> {
    out: W,
    block: Writer,
    written: u64,
}

impl<W: Write> Blocks<W> {
    /// Call after each item, so that a block holds whole items.
    fn item(&mut self) -> io::Result<()> {
        if self.block.0.len() >= BLOCK { self.flush() } else { Ok(()) }
    }
    fn flush(&mut self) -> io::Result<()> {
        let mut framed = Vec::with_capacity(self.block.0.len() + FRAME);
        frame(&self.block.0, &mut framed);
        self.written += framed.len() as u64;
        self.block.0.clear();
        self.out.write_all(&framed)
    }
}

/// A text to copy into a snapshot: whose, from where, and to where.
pub struct Copy {
    pub slot: u32,
    pub id: u64,
    pub from: Place,
    pub size: TextSize,
    pub to: u64,
}

/// Writes the graph part of a snapshot. The texts follow with `write_texts`.
pub fn write_graph(file: &File, g: &Graph) -> io::Result<(u64, Vec<Copy>)> {
    let mut out = BufWriter::with_capacity(BLOCK, file);
    out.write_all(&[0; SNAP_HEADER as usize])?;
    let mut b = Blocks { out, block: Writer::default(), written: SNAP_HEADER };

    let mut order: Vec<(u64, u32)> = g.live().map(|(s, t)| (t.seq, s)).collect();
    order.sort_unstable();
    let mut trace_number = vec![NONE; g.traces.len()];
    for (n, (_, s)) in order.iter().enumerate() {
        trace_number[*s as usize] = n as u32;
    }
    let mut cue_number = vec![NONE; g.cues.len()];
    for (n, (c, _)) in g.live_cues().enumerate() {
        cue_number[c as usize] = n as u32;
    }

    let w = &mut b.block;
    w.len(order.len());
    w.len(g.live_cues().count());
    w.list(&g.kinds, |w, k| w.str(k));
    w.str(&g.embedder);
    w.len(g.dim);
    w.u8(g.last.is_some() as u8);
    w.u64(g.last.unwrap_or(0));
    w.u8(g.last_consolidation.is_some() as u8);
    w.f64(g.last_consolidation.unwrap_or(0.0));
    w.len(order.partition_point(|x| x.0 < g.unmerged_from));
    b.flush()?;

    for (_, cue) in g.live_cues() {
        let w = &mut b.block;
        w.str(&cue.label);
        w.u8(cue.kind);
        w.f64(cue.created);
        w.f64(cue.last_seen);
        w.len(cue.posts.len());
        CueVec::write(&cue.vec, w);
        b.item()?;
    }
    b.flush()?;

    let mut copies = Vec::with_capacity(order.len());
    let mut to = 0;
    for &(_, s) in &order {
        let (t, i) = (g.trace(s), s as usize);
        let w = &mut b.block;
        w.u64(t.id);
        w.f64(t.created);
        w.f64(g.stated[i]);
        w.f64(g.importance[i]);
        w.f32(t.valence);
        w.len(t.kind as usize);
        w.len(t.merged as usize);
        w.u64(t.sig);
        w.list(&t.cues, |w, (c, x)| {
            w.len(cue_number[*c as usize] as usize);
            w.f32(*x);
        });
        w.list(&t.order, |w, x| w.u32(*x));
        w.list(&t.facets, |w, x| w.u64(*x));
        w.list(&t.accesses, |w, x| w.f64(*x));
        w.list(&t.links, |w, (o, x)| {
            w.u32(trace_number[*o as usize]);
            w.f64(*x);
        });
        let next = g.next[i];
        w.u32(if next == NONE { NONE } else { trace_number[next as usize] });
        w.u64(to);
        w.u32(t.size.gist);
        w.u32(t.size.meta);
        w.u32(t.size.raw);
        w.u8(t.has_vector as u8);
        if t.has_vector {
            g.vector(s).iter().for_each(|x| w.f32(*x));
        }
        copies.push(Copy { slot: s, id: t.id, from: t.place.clone(), size: t.size, to });
        to += t.size.stored() as u64;
        b.item()?;
    }
    b.flush()?;

    for (c, cue) in g.live_cues() {
        let (a, w) = (cue_number[c as usize], &mut b.block);
        let mut later: Vec<(u32, f32)> = cue.edges.iter().map(|(o, x)| (cue_number[*o as usize], *x))
            .filter(|x| x.0 > a).collect();
        later.sort_unstable_by_key(|x| x.0);
        let mut before = a;
        w.list(&later, |w, (o, x)| {
            w.len((o - before) as usize);
            w.f32(*x);
            before = *o;
        });
        b.item()?;
    }
    b.flush()?;
    b.out.flush()?;
    Ok((b.written, copies))
}

/// Copies the texts behind the graph part and completes the file.
pub fn write_texts(file: &File, begin: u64, copies: &[Copy], files: &Files) -> io::Result<()> {
    let mut out = BufWriter::with_capacity(BLOCK, file);
    let mut len = begin;
    let mut window = Window::default();
    for c in copies {
        let bytes = match &c.from {
            Place::Memory(text) => {
                let mut v = Vec::new();
                text.write(&mut v);
                v
            }
            Place::Disk { file, at } => match window.read(files, *file, *at, c.size) {
                Some(v) => v,
                None => match files.bytes(*file, *at, c.size) {
                    Ok(v) => v,
                    // Damaged in both copies: keep its place, so it still reads as damaged.
                    Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                        let mut v = vec![0; c.size.stored()];
                        v[..TEXT_HEAD].fill(0xFF);
                        v
                    }
                    Err(e) => return Err(e),
                },
            },
        };
        debug_assert_eq!(begin + c.to, len);
        len += bytes.len() as u64;
        out.write_all(&bytes)?;
    }
    out.flush()?;
    let mut w = Writer::default();
    w.0.extend_from_slice(SNAP_MAGIC);
    w.u32(VERSION);
    w.u64(begin);
    w.u64(len);
    w.u64(0);
    let crc = crc32(&w.0);
    w.u32(crc);
    let mut file = file;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&w.0)?;
    file.sync_all()
}

/// Reads ahead, since texts mostly lie one after the other.
#[derive(Default)]
struct Window {
    file: u32,
    begin: u64,
    data: Vec<u8>,
}

impl Window {
    fn read(&mut self, files: &Files, file: u32, at: u64, size: TextSize) -> Option<Vec<u8>> {
        let inside = |w: &Window| {
            let from = usize::try_from(at.checked_sub(w.begin)?).ok()?;
            w.data.get(from..from.checked_add(size.stored())?).map(<[u8]>::to_vec)
        };
        let mut found = if file == self.file { inside(self) } else { None };
        if found.is_none() {
            let main = &files.0.get(&file)?.0;
            let left = main.metadata().ok()?.len().checked_sub(at)?;
            self.data.resize(left.min(BLOCK as u64) as usize, 0);
            (self.file, self.begin) = (file, at);
            if read_at(main, &mut self.data, at).is_err() {
                self.data.clear();
            }
            found = inside(self);
        }
        found.filter(|bytes| Text::read(bytes, size).is_ok())
    }
}

enum Load {
    Damaged(&'static str),
    Failed(Error),
}

impl From<Malformed> for Load {
    fn from(_: Malformed) -> Self {
        Load::Damaged("a block has an unexpected form")
    }
}

impl From<io::Error> for Load {
    fn from(e: io::Error) -> Self {
        Load::Failed(e.into())
    }
}

/// Hands out the items of consecutive blocks.
struct BlockReader<'a> {
    file: &'a File,
    at: u64,
    end: u64,
    buf: Vec<u8>,
}

impl BlockReader<'_> {
    fn next(&mut self) -> std::result::Result<&[u8], Load> {
        const BAD: Load = Load::Damaged("a block fails its checksum");
        let mut head = [0; FRAME];
        if self.at + FRAME as u64 > self.end {
            return Err(BAD);
        }
        read_at(self.file, &mut head, self.at)?;
        let len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as u64;
        if self.at + FRAME as u64 + len > self.end {
            return Err(BAD);
        }
        self.buf.resize(FRAME + len as usize, 0);
        read_at(self.file, &mut self.buf, self.at)?;
        self.at += FRAME as u64 + len;
        record(&self.buf, 0).ok_or(BAD)
    }

    /// Calls `f` for each of `count` items spread over blocks.
    fn items(&mut self, count: usize, mut f: impl FnMut(usize, &mut Reader) -> std::result::Result<(), Malformed>)
        -> std::result::Result<(), Load>
    {
        let mut n = 0;
        loop {
            let block = self.next()?;
            let mut r = Reader::new(block);
            while !r.done() {
                if n == count {
                    return Err(Malformed.into());
                }
                f(n, &mut r)?;
                n += 1;
            }
            // Writers end every section with a block that isn't full.
            if n == count && block.len() < BLOCK {
                return Ok(());
            }
        }
    }
}

fn load(file: &File, number: u32) -> std::result::Result<Graph, Load> {
    let mut head = [0; SNAP_HEADER as usize];
    let len = file.metadata()?.len();
    if len < SNAP_HEADER {
        return Err(Load::Damaged("it is too short"));
    }
    read_at(file, &mut head, 0)?;
    let mut r = Reader::new(&head);
    if r.take(8)? != SNAP_MAGIC {
        return Err(Load::Damaged("it isn't a snapshot"));
    }
    let version = r.u32()?;
    let (begin, expected, _) = (r.u64()?, r.u64()?, r.u64()?);
    if r.u32()? != crc32(&head[..36]) {
        return Err(Load::Damaged("its header fails the checksum"));
    }
    if version != VERSION {
        return Err(Load::Failed(Error::Version(version)));
    }
    if len != expected || begin > len {
        return Err(Load::Damaged("its length is wrong"));
    }

    let mut g = Graph::default();
    let mut blocks = BlockReader { file, at: SNAP_HEADER, end: begin, buf: Vec::new() };
    let mut r = Reader::new(blocks.next()?);
    let (traces, cues) = (r.len()?, r.len()?);
    if traces as u64 > len || cues as u64 > len {
        return Err(Malformed.into());
    }
    g.kinds = r.list(|r| Ok(r.str()?.into()))?;
    g.embedder = r.str()?.into();
    let dim = r.len()?;
    let some = r.u8()? != 0;
    let last = r.u64()?;
    g.last = some.then_some(last);
    let some = r.u8()? != 0;
    let when = r.f64()?;
    g.last_consolidation = some.then_some(when);
    g.unmerged_from = r.len()? as u64;
    if dim > 0 {
        g.dim = dim;
        g.vectors.reserve_exact(traces.checked_mul(dim).ok_or(Malformed)?.min(len as usize));
    }

    g.labels.reserve(cues);
    blocks.items(cues, |n, r| {
        let label = r.str()?;
        let (kind, created, last_seen) = (r.u8()?, r.f64()?, r.f64()?);
        let holders = r.len()?.min(traces);
        let vec = CueVec::read(r)?;
        if g.add_cue(label, kind, created, vec) as usize != n {
            return Err(Malformed);
        }
        let cue = g.cues[n].as_mut().ok_or(Malformed)?;
        cue.last_seen = last_seen;
        cue.posts.reserve_exact(holders);
        Ok(())
    })?;

    let mut chain = Vec::with_capacity(traces);
    let mut links: Vec<(u32, u32, f64)> = Vec::new();
    g.slots.reserve(traces);
    blocks.items(traces, |n, r| {
        let (id, created, stated, importance) = (r.u64()?, r.f64()?, r.f64()?, r.f64()?);
        let valence = r.f32()?;
        let (kind, merged, sig) = (r.len()? as u32, r.len()? as u32, r.u64()?);
        let held = r.list(|r| Ok((r.len()? as u32, r.f32()?)))?;
        if held.iter().any(|c| c.0 as usize >= cues) || kind as usize >= g.kinds.len() {
            return Err(Malformed);
        }
        let (order, facets, accesses) = (r.list(|r| r.u32())?, r.list(|r| r.u64())?, r.list(|r| r.f64())?);
        for (o, w) in r.list(|r| Ok((r.u32()?, r.f64()?)))? {
            links.push((n as u32, o, w));
        }
        chain.push(r.u32()?);
        let place = Place::Disk { file: snap_key(number), at: begin + r.u64()? };
        let size = TextSize { gist: r.u32()?, meta: r.u32()?, raw: r.u32()? };
        let trace = Trace {
            id, seq: n as u64, created, valence, kind, merged, sig, has_vector: false, cues: held.into(),
            order: order.into(), facets: facets.into(), accesses, links: Vec::new(), place, size,
        };
        if g.slots.contains_key(&id) || g.insert(trace, importance, stated) as usize != n {
            return Err(Malformed);
        }
        if r.u8()? != 0 {
            let vector = (0..dim).map(|_| r.f32()).collect::<std::result::Result<Vec<_>, _>>()?;
            g.set_vector(n as u32, &vector);
        }
        Ok(())
    })?;
    for (n, next) in chain.into_iter().enumerate() {
        if next != NONE {
            *g.prev.get_mut(next as usize).ok_or(Malformed)? = n as u32;
            g.next[n] = next;
        }
    }
    for (a, b, w) in links {
        if b as usize >= traces {
            return Err(Malformed.into());
        }
        g.traces[a as usize].as_mut().ok_or(Malformed)?.links.push((b, w));
    }

    blocks.items(cues, |n, r| {
        let mut o = n;
        for (step, w) in r.list(|r| Ok((r.len()?, r.f32()?)))? {
            o = o.checked_add(step).filter(|o| *o < cues).ok_or(Malformed)?;
            g.set_weight(n as u32, o as u32, w);
        }
        Ok(())
    })?;
    Ok(g)
}

/// Copies a file so that the copy is either whole or absent.
pub fn copy(dir: &Path, from: &Path, to: &Path) -> io::Result<()> {
    let part = dir.join("pcmdb.copy.tmp");
    fs::copy(from, &part)?;
    OpenOptions::new().write(true).open(&part)?.sync_all()?;
    fs::rename(&part, to)?;
    sync_dir(dir)
}

/// Keeps a damaged file under another name.
pub fn set_aside(dir: &Path, file: &Path, keep: bool) -> io::Result<PathBuf> {
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let name = file.file_name().and_then(|n| n.to_str()).unwrap_or("pcmdb");
    let aside = dir.join(format!("{name}.corrupt-{stamp}"));
    if keep { fs::copy(file, &aside).map(|_| ())? } else { fs::rename(file, &aside)? }
    Ok(aside)
}

/// Loads snapshot `n`, or its second copy if that one is damaged.
pub fn load_snapshot(dir: &Path, n: u32, read_only: bool, warnings: &mut Vec<String>) -> Result<(Graph, Files)> {
    let (main, bak) = (path(dir, n, "snap"), path(dir, n, "snap.bak"));
    let mut why = "it is missing";
    match File::open(&main) {
        Ok(file) => match load(&file, n) {
            Ok(g) => {
                let mut files = Files::default();
                files.add(snap_key(n), Arc::new(file), File::open(&bak).ok().map(Arc::new));
                return Ok((g, files));
            }
            Err(Load::Failed(e)) => return Err(e),
            Err(Load::Damaged(e)) => why = e,
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    let mut files = Files::default();
    let restored = match File::open(&bak) {
        Ok(file) => match load(&file, n) {
            Ok(g) => {
                files.add(snap_key(n), Arc::new(file), None);
                Some(g)
            }
            Err(Load::Failed(e)) => return Err(e),
            Err(Load::Damaged(_)) => None,
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    if read_only {
        if !main.exists() && list(dir, "snap")?.last() > Some(&n) {
            return Err(io::Error::from(io::ErrorKind::NotFound).into()); // replaced meanwhile
        }
        let g = restored.ok_or_else(|| Error::Damaged(format!("{}: {why}", main.display())))?;
        warnings.push(format!("{} is damaged ({why}); reading its second copy", main.display()));
        return Ok((g, files));
    }
    let aside = if main.exists() { Some(set_aside(dir, &main, false)?) } else { None };
    let kept = aside.map_or(String::new(), |a| format!("; kept as {}", a.display()));
    match restored {
        Some(g) => {
            copy(dir, &bak, &main)?;
            warnings.push(format!("{} was damaged ({why}){kept}; restored from its second copy", main.display()));
            Ok((g, files))
        }
        None => {
            if bak.exists() {
                set_aside(dir, &bak, false)?;
            }
            warnings.push(format!("{} and its second copy were damaged ({why}){kept}; \
                                   only what the log holds is left", main.display()));
            Ok((Graph::default(), files))
        }
    }
}
