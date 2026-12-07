//! Stub metadata gatherer for the Irvin Python SDK.
//!
//! This module exposes a single function, `gather_stubs`, produced by the
//! `pyo3_stub_gen` macro. The function walks every `#[pyclass]` and
//! `#[pymethods]` declaration registered in the crate and returns a
//! `StubInfo` structure that the `pyo3-stub-gen` CLI consumes to emit
//! `.pyi` type hints for Python clients.
//!
//! Regenerate the stubs from the workspace root with:
//!
//! ```sh
//! cargo run --bin pyo3-stub-gen -- --manifest-path crates/irvin-sdk/Cargo.toml
//! ```
//!
//! The generated file lands at `python/irvin/irvin_core.pyi` and is
//! distributed alongside the compiled extension module so that IDEs and
//! type checkers like `mypy` can resolve every class and method exposed
//! through the FFI boundary.

use pyo3_stub_gen::define_stub_info_gatherer;

define_stub_info_gatherer!(gather_stubs);
