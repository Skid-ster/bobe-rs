//! bobeRS: a small, native reimplementation of the base of Bob
//! (<https://github.com/Bndrwe/bob>) - a 3D modelling engine with a tiny
//! scripting language, written in Rust for Windows.
//!
//! The pipeline is [`lexer`] -> [`parser`] -> [`eval`] -> [`export`], with
//! [`geom`] holding the mesh type and primitives. See the README for the
//! supported subset.

pub mod anim;
pub mod ast;
pub mod bevel;
pub mod boolean;
pub mod eval;
pub mod export;
pub mod geom;
pub mod import;
pub mod lexer;
pub mod mcp;
pub mod ops;
pub mod parser;
pub mod render;
