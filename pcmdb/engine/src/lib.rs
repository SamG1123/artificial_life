//! The engine of PCMDB: a memory graph kept in RAM (PCGM), with its own log and
//! snapshot files. Only the standard library is used; `python` adds the binding.

pub mod engine;
pub mod graph;
pub mod op;
pub mod recall;
pub mod storage;
pub mod util;

#[cfg(feature = "python")]
mod python;
