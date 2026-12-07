//! Foreign Function Interface (FFI) layer for Irvin SDK.
//!
//! This module provides language bindings that allow external programs to
//! interact with the Irvin engine. Currently supports Python via PyO3, with
//! the architecture designed to accommodate future bindings for C, WASM, or
//! other languages.
//!
//! Each binding module (e.g., `python`) is conditionally compiled behind its
//! corresponding feature flag to avoid pulling unnecessary dependencies when
//! only native Rust usage is required.

#[cfg(feature = "python")]
pub mod python;

#[cfg(feature = "python")]
pub use python::*;
