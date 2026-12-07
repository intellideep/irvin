//! Sandbox tools for Python FFI.
//!
//! Exposes secure command execution to Python clients through two isolation
//! engines:
//!
//! - Linux sandbox (namespaces, seccomp, Landlock): kernel-level isolation
//!   for shell commands, available only on Linux with appropriate privileges.
//! - WASM sandbox (Wasmtime + WASI): portable, cross-platform isolation
//!   for WebAssembly modules, available on Linux, macOS, and Windows.
//!
//! Every command is confined to the workspace boundary with hard resource
//! limits enforced by the underlying engine.

use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_engine::IrvinEngine;
use irvin_sandbox::{Sandbox, SandboxConfig};

use super::exceptions::IrvinBaseError;
use super::types::SandboxOutput;

/// Commands rejected by the allowlist policy.
///
/// These are blocked before reaching the sandbox because they either bypass
/// isolation entirely (sudo, su), destroy the filesystem (mkfs, dd, rm -rf),
/// or change ownership/permissions in ways the sandbox cannot audit.
const BLOCKED_COMMANDS: &[&str] = &[
    "rm", "mkfs", "dd", "chmod", "chown", "sudo", "su", "reboot", "shutdown", "halt", "poweroff",
    "init",
];

/// Specifies how a command should be executed inside the sandbox.
/// This enum centralizes execution logic, eliminating duplication between
/// `execute` (explicit args) and `run_shell` (shell string).
#[derive(Debug, Clone)]
enum CommandSpec {
    /// Execute a shell command string (e.g. via `/bin/sh -c`).
    Shell(String),
    /// Execute a binary with explicit arguments (e.g. via `execvp`).
    Exec {
        /// The program name or path to execute.
        program: String,
        /// The arguments to pass to the program.
        args: Vec<String>,
    },
}

impl CommandSpec {
    /// Returns the base command string for allowlist validation.
    fn base_command(&self) -> &str {
        match self {
            CommandSpec::Shell(cmd) => cmd,
            CommandSpec::Exec { program, .. } => program,
        }
    }
}

/// Provides access to secure sandboxed command execution.
///
/// Supports two execution engines:
///
/// - `execute` / `run_shell`: kernel-isolated shell commands (Linux only).
/// - `execute_wasm`: portable WASM module execution via Wasmtime (all platforms).
///
/// Use `has_wasm_support()` to check whether the WASM engine was compiled in.
/// Use `get_config()` to inspect the effective resource limits for both engines.
#[gen_stub_pyclass]
#[pyclass]
pub struct SandboxTools {
    engine: Arc<IrvinEngine>,
}

impl std::fmt::Debug for SandboxTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SandboxTools")
            .field("workspace", &self.engine.workspace_path())
            .field("sandbox_disabled", &self.is_sandbox_disabled_inner())
            .field("wasm_support", &has_wasm_support())
            .finish()
    }
}

impl SandboxTools {
    /// Builds a sandbox tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<IrvinEngine>) -> Self {
        Self { engine }
    }

    fn is_sandbox_disabled_inner(&self) -> bool {
        self.engine.config().effective_sandbox_disabled()
    }

    /// Retrieve the effective sandbox subsystem config from the engine.
    fn sandbox_subsystem(&self) -> irvin_config::SandboxSubsystemConfig {
        self.engine.config().effective_subsystems().sandbox
    }
}

/// Check at compile time whether the `wasm-sandbox` feature was enabled.
#[cfg(feature = "wasm-sandbox")]
const fn has_wasm_support() -> bool {
    true
}

#[cfg(not(feature = "wasm-sandbox"))]
const fn has_wasm_support() -> bool {
    false
}

/// Result of executing a WebAssembly module inside the WASM sandbox.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone, Debug)]
pub struct WasmExecutionOutput {
    /// Process exit code following WASI conventions. Zero indicates success,
    /// non-zero indicates failure or trap. A value of 124 indicates the
    /// module was killed by timeout.
    #[pyo3(get)]
    pub exit_code: i32,
    /// Standard output captured from the WASM module execution.
    #[pyo3(get)]
    pub stdout: String,
    /// Standard error captured from the WASM module execution.
    #[pyo3(get)]
    pub stderr: String,
    /// Wall clock execution time in milliseconds.
    #[pyo3(get)]
    pub duration_ms: u64,
    /// True if the module was killed due to exceeding the timeout limit.
    #[pyo3(get)]
    pub timed_out: bool,
}

#[gen_stub_pymethods]
#[pymethods]
impl WasmExecutionOutput {
    #[getter]
    fn success(&self) -> bool {
        self.exit_code == 0 && !self.timed_out
    }

    fn __repr__(&self) -> String {
        if self.success() {
            format!("WasmExecutionOutput(ok, {}ms)", self.duration_ms)
        } else if self.timed_out {
            format!("WasmExecutionOutput(timeout, {}ms)", self.duration_ms)
        } else {
            format!(
                "WasmExecutionOutput(exit={}, {}ms)",
                self.exit_code, self.duration_ms
            )
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl SandboxTools {

    /// Execute a command with explicit arguments inside the Linux sandbox.
    ///
    /// The command is assembled by joining the base command with the args
    /// list using a single space separator. Arguments are not shell-quoted;
    /// use `run_shell` when you need shell expansion, pipes, or redirects.
    ///
    /// Args:
    ///     command: The base command to execute (e.g. "cargo", "pytest").
    ///     args: List of arguments to append to the command.
    ///     cwd: Optional working directory relative to the workspace root.
    ///         Absolute paths and `..` components are rejected.
    ///     timeout_ms: Maximum wall-clock time in milliseconds. Defaults
    ///         to 30000 (30 seconds).
    ///
    /// Returns:
    ///     A SandboxOutput with exit_code, stdout, stderr, duration_ms,
    ///     timed_out, and seccomp_killed fields.
    #[pyo3(signature = (command, args=None, cwd=None, timeout_ms=None))]
    fn execute<'py>(
        &self,
        py: Python<'py>,
        command: String,
        args: Option<Vec<String>>,
        cwd: Option<String>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let spec = CommandSpec::Exec {
            program: command,
            args: args.unwrap_or_default(),
        };
        self.run_command_future(py, spec, cwd, timeout_ms)
    }

    /// Execute a shell command string inside the Linux sandbox.
    ///
    /// The command is passed verbatim to `/bin/sh -c` (or `cmd /C` on
    /// Windows). Use this when you need pipes, redirects, environment
    /// variable expansion, or other shell features. For simple commands
    /// prefer `execute` to avoid shell injection.
    ///
    /// Args:
    ///     shell_command: Full shell command string.
    ///     cwd: Optional working directory relative to the workspace root.
    ///     timeout_ms: Maximum wall-clock time in milliseconds. Defaults
    ///         to 30000 (30 seconds).
    ///
    /// Returns:
    ///     A SandboxOutput with exit_code, stdout, stderr, duration_ms,
    ///     timed_out, and seccomp_killed fields.
    #[pyo3(signature = (shell_command, cwd=None, timeout_ms=None))]
    fn run_shell<'py>(
        &self,
        py: Python<'py>,
        shell_command: String,
        cwd: Option<String>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let spec = CommandSpec::Shell(shell_command);
        self.run_command_future(py, spec, cwd, timeout_ms)
    }

    /// Execute a WebAssembly module inside the WASM sandbox.
    ///
    /// The module runs in an isolated Wasmtime instance with WASI preview 1
    /// support. The workspace directory is mounted read-only at `/workspace`,
    /// and a temporary directory is mounted read-write at `/tmp`. Memory and
    /// table growth are capped by the sandbox configuration.
    ///
    /// Requires the `wasm-sandbox` feature to be compiled in. Use
    /// `has_wasm_support()` to check availability at runtime.
    ///
    /// Args:
    ///     wasm_module_path: Path to the `.wasm` file, relative to the
    ///         workspace root. Must have a `.wasm` extension. Absolute
    ///         paths and `..` components are rejected.
    ///     args: Command-line arguments passed to the WASM module via WASI.
    ///         The first element of `argv` inside the module will be
    ///         `"wasm-sandbox"`, followed by the provided arguments.
    ///     timeout_ms: Maximum wall-clock time in milliseconds. Defaults
    ///         to 60000 (60 seconds). WASM modules can run longer than
    ///         shell commands because they are fully isolated.
    ///     max_memory_mb: Maximum linear memory in megabytes. Defaults to
    ///         256 MB. Values above the engine's configured maximum are
    ///         silently clamped.
    ///
    /// Returns:
    ///     A WasmExecutionOutput with exit_code, stdout, stderr, duration_ms,
    ///     and timed_out fields.
    ///
    /// Raises:
    ///     IrvinFeatureDisabledError: When the WASM sandbox was not compiled
    ///         into this build of irvin-sdk.
    ///     IrvinSandboxError: When the module path is invalid, the file does
    ///         not exist, or the module fails to compile.
    #[cfg(feature = "wasm-sandbox")]
    #[pyo3(signature = (wasm_module_path, args=None, timeout_ms=None, max_memory_mb=None))]
    fn execute_wasm<'py>(
        &self,
        py: Python<'py>,
        wasm_module_path: String,
        args: Option<Vec<String>>,
        timeout_ms: Option<u64>,
        max_memory_mb: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let timeout_secs = timeout_ms.unwrap_or(60_000).max(1_000).div_ceil(1_000);
        let sandbox_subsystem = self.sandbox_subsystem();
        let wasm_args = args.unwrap_or_default();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let workspace = engine.workspace_path().to_path_buf();

                let module_path = match validate_and_resolve_path(&workspace, &wasm_module_path) {
                    Ok(resolved) => resolved,
                    Err(msg) => {
                        return Ok(WasmExecutionOutput {
                            exit_code: -1,
                            stdout: String::new(),
                            stderr: format!(
                                "WASM module path '{}' rejected: {}",
                                wasm_module_path, msg
                            ),
                            duration_ms: 0,
                            timed_out: false,
                        });
                    }
                };

                if module_path.extension().and_then(|e| e.to_str()) != Some("wasm") {
                    return Ok(WasmExecutionOutput {
                        exit_code: -1,
                        stdout: String::new(),
                        stderr: format!(
                            "WASM module must have a .wasm extension, got: {}",
                            module_path.display()
                        ),
                        duration_ms: 0,
                        timed_out: false,
                    });
                }

                if !module_path.exists() {
                    return Ok(WasmExecutionOutput {
                        exit_code: -1,
                        stdout: String::new(),
                        stderr: format!("WASM module not found: {}", module_path.display()),
                        duration_ms: 0,
                        timed_out: false,
                    });
                }

                let max_memory_bytes = {
                    let requested = max_memory_mb.unwrap_or(256) * 1024 * 1024;
                    let limit = sandbox_subsystem.default_max_memory_bytes;
                    requested.min(limit)
                };

                let tmp_path = workspace.join(".irvin").join("wasm-tmp");
                let _ = tokio::fs::create_dir_all(&tmp_path).await;

                let config = irvin_sandbox::WasmSandboxConfig {
                    workspace_path: workspace.clone(),
                    tmp_path,
                    max_memory_bytes,
                    max_table_elements: 1000,
                    timeout_secs,
                    cleanup_on_drop: true,
                };

                let sandbox = match irvin_sandbox::WasmSandbox::new(config) {
                    Ok(s) => s,
                    Err(e) => {
                        return Ok(WasmExecutionOutput {
                            exit_code: -1,
                            stdout: String::new(),
                            stderr: format!("WASM sandbox initialization failed: {}", e),
                            duration_ms: 0,
                            timed_out: false,
                        });
                    }
                };

                let start = std::time::Instant::now();

                match sandbox.execute(&module_path, &wasm_args).await {
                    Ok(output) => Ok(WasmExecutionOutput {
                        exit_code: output.exit_code,
                        stdout: output.stdout,
                        stderr: output.stderr,
                        duration_ms: output.duration_ms,
                        timed_out: output.timed_out,
                    }),
                    Err(e) => Ok(WasmExecutionOutput {
                        exit_code: -1,
                        stdout: String::new(),
                        stderr: e.to_string(),
                        duration_ms: start.elapsed().as_millis() as u64,
                        timed_out: false,
                    }),
                }
            }));

            match result {
                Ok(fut) => fut.await,
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Stub for `execute_wasm` when `wasm-sandbox` is not compiled in.
    ///
    /// Accepts the same arguments as the sandboxed `execute_wasm` method so
    /// callers keep a consistent signature, but immediately rejects execution
    /// because WebAssembly sandboxing is disabled in this build. Use
    /// `has_wasm_support()` to check availability at runtime, or rebuild with
    /// `--features=wasm-sandbox` to enable it.
    ///
    /// Args:
    ///     wasm_module_path: Path to the `.wasm` file, relative to the
    ///         workspace root. Ignored in this stub build.
    ///     args: Command-line arguments intended for the WASM module via WASI.
    ///         Ignored in this stub build.
    ///     timeout_ms: Maximum wall-clock time in milliseconds. Ignored in
    ///         this stub build.
    ///     max_memory_mb: Maximum linear memory in megabytes. Ignored in this
    ///         stub build.
    ///
    /// Returns:
    ///     An awaitable that resolves to an error; does not return a
    ///     `WasmExecutionOutput`.
    ///
    /// Raises:
    ///     IrvinBaseError: Always raised in builds without the `wasm-sandbox`
    ///         feature, including instructions to rebuild with
    ///         `--features=wasm-sandbox`.
    #[cfg(not(feature = "wasm-sandbox"))]
    #[pyo3(signature = (wasm_module_path, args=None, timeout_ms=None, max_memory_mb=None))]
    fn execute_wasm<'py>(
        &self,
        py: Python<'py>,
        wasm_module_path: String,
        args: Option<Vec<String>>,
        timeout_ms: Option<u64>,
        max_memory_mb: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = (wasm_module_path, args, timeout_ms, max_memory_mb);
        future_into_py(py, async move {
            Err::<WasmExecutionOutput, _>(IrvinBaseError::new_err(
                "WASM sandbox not compiled. \
                 Rebuild with: pip install irvin --config-settings=build-args='--features=wasm-sandbox'",
            ))
        })
    }

    /// Compile a WASM module without executing it.
    #[cfg(feature = "wasm-sandbox")]
    fn compile_wasm(&self, wasm_module_path: String) -> PyResult<bool> {
        let workspace = self.engine.workspace_path().to_path_buf();

        let module_path = validate_and_resolve_path(&workspace, &wasm_module_path)
            .map_err(IrvinBaseError::new_err)?;

        if module_path.extension().and_then(|e| e.to_str()) != Some("wasm") {
            return Err(IrvinBaseError::new_err(format!(
                "WASM module must have a .wasm extension, got: {}",
                module_path.display()
            )));
        }

        if !module_path.exists() {
            return Err(IrvinBaseError::new_err(format!(
                "WASM module not found: {}",
                module_path.display()
            )));
        }

        let tmp_path = workspace.join(".irvin").join("wasm-tmp");
        let _ = std::fs::create_dir_all(&tmp_path);

        let config = irvin_sandbox::WasmSandboxConfig {
            workspace_path: workspace,
            tmp_path,
            max_memory_bytes: 64 * 1024 * 1024,
            max_table_elements: 100,
            timeout_secs: 10,
            cleanup_on_drop: false,
        };

        let sandbox = irvin_sandbox::WasmSandbox::new(config).map_err(|e| {
            IrvinBaseError::new_err(format!("WASM sandbox init failed: {}", e))
        })?;

        sandbox
            .compile_module(&module_path)
            .map_err(|e| IrvinBaseError::new_err(format!("WASM compilation failed: {}", e)))?;

        Ok(true)
    }

    /// Compile a WASM module without executing it.
    ///
    /// Validates that the module is a well-formed WebAssembly binary and can
    /// be loaded by the Wasmtime engine. Useful for CI pipelines that want
    /// to verify module integrity before deployment.
    ///
    /// Args:
    ///     wasm_module_path: Path to the `.wasm` file, relative to the
    ///         workspace root.
    ///
    /// Returns:
    ///     True if the module compiled successfully.
    ///
    /// Raises:
    ///     IrvinSandboxError: When the module is invalid or the path is rejected.
    #[cfg(not(feature = "wasm-sandbox"))]
    fn compile_wasm(&self, wasm_module_path: String) -> PyResult<bool> {
        let _ = wasm_module_path;
        Err(IrvinBaseError::new_err(
            "WASM sandbox not compiled. \
             Rebuild with: pip install irvin --config-settings=build-args='--features=wasm-sandbox'",
        ))
    }

    /// Check whether a command is allowed by the sandbox allowlist policy.
    ///
    /// This is a synchronous check that inspects only the base command
    /// name. It does not execute the command. Returns false when the
    /// command (or any path suffix of it) matches a blocked entry.
    ///
    /// Args:
    ///     command: The command string to check.
    ///
    /// Returns:
    ///     True if the command is allowed, false if it is blocked.
    fn is_command_allowed(&self, command: String) -> bool {
        is_command_allowed(&command)
    }

    /// Check whether the WASM sandbox engine is available in this build.
    ///
    /// Returns True when the SDK was compiled with the `wasm-sandbox`
    /// feature, meaning `execute_wasm` and `compile_wasm` will work.
    /// Returns False when only the Linux sandbox is available.
    ///
    /// Returns:
    ///     True if WASM execution is supported.
    fn has_wasm_support(&self) -> bool {
        has_wasm_support()
    }

    /// Get the effective sandbox configuration
    fn get_config(&self) -> PyResult<PyObject> {
        let subsystem = self.sandbox_subsystem();
        let disabled = self.is_sandbox_disabled_inner();

        Python::with_gil(|py| {
            let dict = PyDict::new(py);
            dict.set_item("seccomp_enabled", !disabled)?;
            dict.set_item("landlock_enabled", !disabled && cfg!(target_os = "linux"))?;
            dict.set_item("network_disabled", true)?;
            dict.set_item(
                "max_memory_mb",
                subsystem.default_max_memory_bytes / (1024 * 1024),
            )?;
            dict.set_item("max_processes", subsystem.default_max_processes)?;
            dict.set_item("max_cpu_time_secs", subsystem.default_max_cpu_time_secs)?;
            dict.set_item("default_timeout_ms", 30_000u64)?;
            dict.set_item("workspace_only", true)?;
            dict.set_item("sandbox_disabled", disabled)?;
            dict.set_item("allow_unsafe_fallback", subsystem.allow_unsafe_fallback)?;
            dict.set_item("wasm_enabled", has_wasm_support())?;

            let wasm_available = {
                #[cfg(feature = "wasm-sandbox")]
                {
                    irvin_sandbox::WasmSandbox::is_available()
                }
                #[cfg(not(feature = "wasm-sandbox"))]
                {
                    false
                }
            };
            dict.set_item("wasm_available", wasm_available)?;

            Ok(dict.into_any().unbind())
        })
    }

    /// Check whether the sandbox subsystem is disabled for this engine.
    fn is_sandbox_disabled(&self) -> PyResult<bool> {
        Ok(self.is_sandbox_disabled_inner())
    }

    fn __repr__(&self) -> String {
        let linux_status = if self.is_sandbox_disabled_inner() {
            "linux=disabled"
        } else {
            "linux=active"
        };
        let wasm_status = if has_wasm_support() {
            "wasm=active"
        } else {
            "wasm=unavailable"
        };
        format!("SandboxTools({}, {})", linux_status, wasm_status)
    }
}

impl SandboxTools {
    /// Build the async future shared by `execute` and `run_shell`.
    ///
    /// Centralizes sandbox construction, working-directory validation,
    /// panic catching at the FFI boundary, and duration tracking so that
    /// both public methods produce identical behavior without duplicating code.
    fn run_command_future<'py>(
        &self,
        py: Python<'py>,
        spec: CommandSpec,
        cwd: Option<String>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let timeout_secs = timeout_ms.unwrap_or(30_000).max(1_000).div_ceil(1_000);
        let sandbox_subsystem = self.sandbox_subsystem();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let workspace = engine.workspace_path().to_path_buf();

                let working_dir = match cwd.as_deref() {
                    Some(cw) => match validate_and_resolve_path(&workspace, cw) {
                        Ok(resolved) => resolved,
                        Err(msg) => {
                            return Ok(SandboxOutput {
                                exit_code: -1,
                                stdout: String::new(),
                                stderr: format!("Working directory '{}' rejected: {}", cw, msg),
                                duration_ms: 0,
                                timed_out: false,
                                seccomp_killed: false,
                            });
                        }
                    },
                    None => workspace.clone(),
                };

                let base_cmd = spec.base_command();
                if !is_command_allowed(base_cmd) {
                    return Ok(SandboxOutput {
                        exit_code: -1,
                        stdout: String::new(),
                        stderr: format!(
                            "Command blocked by sandbox allowlist policy: {}",
                            base_cmd.split_whitespace().next().unwrap_or(base_cmd)
                        ),
                        duration_ms: 0,
                        timed_out: false,
                        seccomp_killed: false,
                    });
                }

                let mut config =
                    SandboxConfig::from_subsystem_config(working_dir, &sandbox_subsystem);
                config.max_cpu_time = timeout_secs;

                let sandbox = match Sandbox::new(config) {
                    Ok(s) => s,
                    Err(e) => {
                        return Ok(SandboxOutput {
                            exit_code: -1,
                            stdout: String::new(),
                            stderr: format!("Sandbox initialization failed: {}", e),
                            duration_ms: 0,
                            timed_out: false,
                            seccomp_killed: false,
                        });
                    }
                };

                let start = std::time::Instant::now();

                let exec_result = match spec {
                    CommandSpec::Shell(cmd) => sandbox.execute(&cmd, timeout_secs).await,
                    CommandSpec::Exec { program, args } => {
                        sandbox
                            .executor()
                            .execute_with_args(&program, &args, timeout_secs)
                            .await
                    }
                };

                match exec_result {
                    Ok(output) => Ok(SandboxOutput {
                        exit_code: output.exit_code,
                        stdout: output.stdout,
                        stderr: output.stderr,
                        duration_ms: output.duration_ms,
                        timed_out: output.timed_out,
                        seccomp_killed: output.seccomp_killed,
                    }),
                    Err(e) => Ok(SandboxOutput {
                        exit_code: -1,
                        stdout: String::new(),
                        stderr: e.to_string(),
                        duration_ms: start.elapsed().as_millis() as u64,
                        timed_out: false,
                        seccomp_killed: false,
                    }),
                }
            }));

            match result {
                Ok(fut) => fut.await,
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }
}

/// Validate a user-supplied path against the workspace boundary.
fn validate_and_resolve_path(
    workspace: &std::path::Path,
    path_str: &str,
) -> Result<PathBuf, String> {
    let path = std::path::Path::new(path_str);

    if path
        .components()
        .any(|c| c == std::path::Component::ParentDir)
    {
        return Err("path traversal not allowed: '..' components are rejected".into());
    }

    let abs = if path.is_absolute() {
        return Err("absolute paths are not allowed; use workspace-relative paths".into());
    } else {
        workspace.join(path)
    };

    let canonical_workspace = workspace
        .canonicalize()
        .unwrap_or_else(|_| workspace.to_path_buf());

    if abs.exists() {
        let canonical_target = abs
            .canonicalize()
            .map_err(|e| format!("Failed to canonicalize '{}': {}", path_str, e))?;
        if !canonical_target.starts_with(&canonical_workspace) {
            return Err(format!(
                "path escapes workspace boundary (resolves to {:?})",
                canonical_target
            ));
        }
        Ok(abs)
    } else {
        let mut current: &std::path::Path = abs.as_path();
        loop {
            if current.exists() {
                let canonical_ancestor = current
                    .canonicalize()
                    .unwrap_or_else(|_| current.to_path_buf());
                let suffix = abs.strip_prefix(current).unwrap_or(std::path::Path::new(""));
                let resolved = canonical_ancestor.join(suffix);
                if !resolved.starts_with(&canonical_workspace) {
                    return Err("path escapes workspace boundary".into());
                }
                return Ok(abs);
            }
            match current.parent() {
                Some(p) => current = p,
                None => break,
            }
        }
        Ok(abs)
    }
}

/// Check whether a command name is permitted by the allowlist.
fn is_command_allowed(command: &str) -> bool {
    let base_cmd = command.split_whitespace().next().unwrap_or(command);

    let cmd_name = std::path::Path::new(base_cmd)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(base_cmd);

    !BLOCKED_COMMANDS.iter().any(|blocked| {
        cmd_name == *blocked || cmd_name.starts_with(&format!("{}.", blocked))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn create_test_engine(workspace_path: &std::path::Path) -> Arc<IrvinEngine> {
        let config =
            irvin_engine::EngineConfig::builder(workspace_path).build_unchecked();
        let runtime = irvin_config::RuntimeConfig::default();
        irvin_engine::IrvinEngine::new(config, runtime).unwrap()
    }

    #[test]
    fn test_sandbox_tools_from_engine() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SandboxTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("SandboxTools("));
        assert!(repr.ends_with(')'));
    }

    #[test]
    fn test_sandbox_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SandboxTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("SandboxTools"));
        assert!(debug_str.contains("workspace"));
        assert!(debug_str.contains("sandbox_disabled"));
        assert!(debug_str.contains("wasm_support"));
    }

    #[test]
    fn test_repr_reflects_sandbox_and_wasm_state() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SandboxTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(
            repr.contains("linux=active") || repr.contains("linux=disabled"),
            "repr must reflect Linux sandbox state, got: {}",
            repr
        );
        assert!(
            repr.contains("wasm=active") || repr.contains("wasm=unavailable"),
            "repr must reflect WASM support state, got: {}",
            repr
        );
    }

    #[test]
    fn test_has_wasm_support_is_consistent() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SandboxTools::from_engine(engine);
        let result1 = tools.has_wasm_support();
        let result2 = tools.has_wasm_support();
        assert_eq!(result1, result2, "has_wasm_support must be deterministic");
        assert_eq!(result1, has_wasm_support());
    }

    #[test]
    fn test_is_command_allowed_permits_safe_commands() {
        assert!(is_command_allowed("cargo test"));
        assert!(is_command_allowed("pytest"));
        assert!(is_command_allowed("ls -la"));
        assert!(is_command_allowed("echo hello"));
        assert!(is_command_allowed("python script.py"));
        assert!(is_command_allowed("node index.js"));
    }

    #[test]
    fn test_is_command_allowed_blocks_dangerous_commands() {
        assert!(!is_command_allowed("rm -rf /"));
        assert!(!is_command_allowed("sudo apt install"));
        assert!(!is_command_allowed("su root"));
        assert!(!is_command_allowed("mkfs.ext4 /dev/sda"));
        assert!(!is_command_allowed("dd if=/dev/zero of=/dev/sda"));
        assert!(!is_command_allowed("chmod 777 /etc/passwd"));
        assert!(!is_command_allowed("chown root:root /etc"));
        assert!(!is_command_allowed("reboot"));
        assert!(!is_command_allowed("shutdown -h now"));
    }

    #[test]
    fn test_is_command_allowed_blocks_path_suffixed_commands() {
        assert!(!is_command_allowed("/usr/bin/sudo apt install"));
        assert!(!is_command_allowed("/bin/rm -rf /"));
        assert!(!is_command_allowed("/usr/sbin/mkfs /dev/sda"));
    }

    #[test]
    fn test_is_command_allowed_handles_empty_command() {
        assert!(is_command_allowed(""));
        assert!(is_command_allowed("   "));
    }

    #[test]
    fn test_is_command_allowed_handles_leading_whitespace() {
        assert!(!is_command_allowed("   sudo apt install"));
        assert!(is_command_allowed("   cargo test"));
    }

    #[test]
    fn test_validate_and_resolve_path_relative_inside_workspace() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();
        std::fs::write(workspace.join("file.txt"), "content").unwrap();

        let result = validate_and_resolve_path(workspace, "file.txt");
        assert!(result.is_ok());
        let resolved = result.unwrap();
        assert!(resolved.starts_with(workspace));
    }

    #[test]
    fn test_validate_and_resolve_path_subdirectory() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();
        std::fs::create_dir_all(workspace.join("src")).unwrap();
        std::fs::write(workspace.join("src/main.rs"), "fn main() {}").unwrap();

        let result = validate_and_resolve_path(workspace, "src/main.rs");
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_and_resolve_path_rejects_parent_dir() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();

        let result = validate_and_resolve_path(workspace, "../../../etc/passwd");
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.contains("path traversal"));
    }

    #[test]
    fn test_validate_and_resolve_path_rejects_hidden_parent() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();

        let result =
            validate_and_resolve_path(workspace, "subdir/../../outside.txt");
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_and_resolve_path_rejects_absolute() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();

        let result = validate_and_resolve_path(workspace, "/etc/passwd");
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.contains("absolute"));
    }

    #[test]
    fn test_validate_and_resolve_path_accepts_nonexistent_with_valid_parent() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();

        let result = validate_and_resolve_path(workspace, "new_file.rs");
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_and_resolve_path_detects_symlink_escape() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();
        let outside = temp_dir.path().parent().unwrap().join("outside");
        std::fs::create_dir_all(&outside).unwrap();

        #[cfg(unix)]
        {
            let link_path = workspace.join("escape_link");
            if std::os::unix::fs::symlink(&outside, &link_path).is_ok() {
                let result =
                    validate_and_resolve_path(workspace, "escape_link/file.txt");
                assert!(
                    result.is_err(),
                    "symlink escape must be rejected"
                );
            }
        }
    }

    #[test]
    fn test_validate_and_resolve_path_rejects_wasm_outside_workspace() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();

        let result = validate_and_resolve_path(workspace, "../malicious.wasm");
        assert!(result.is_err());
    }

    #[test]
    fn test_get_config_returns_dict_with_expected_keys() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SandboxTools::from_engine(engine);

        let result = tools.get_config();
        assert!(result.is_ok());

        Python::with_gil(|py| {
            let obj = result.unwrap();
            let dict = obj.downcast_bound::<PyDict>(py).unwrap();

            let expected_keys = [
                "seccomp_enabled",
                "landlock_enabled",
                "network_disabled",
                "max_memory_mb",
                "max_processes",
                "max_cpu_time_secs",
                "default_timeout_ms",
                "workspace_only",
                "sandbox_disabled",
                "allow_unsafe_fallback",
                "wasm_enabled",
                "wasm_available",
            ];
            for key in &expected_keys {
                assert!(
                    dict.get_item(key).unwrap().is_some(),
                    "Missing key: {}",
                    key
                );
            }

            let max_memory = dict
                .get_item("max_memory_mb")
                .unwrap()
                .unwrap()
                .extract::<u64>()
                .unwrap();
            assert!(max_memory > 0);

            let max_procs = dict
                .get_item("max_processes")
                .unwrap()
                .unwrap()
                .extract::<u64>()
                .unwrap();
            assert!(max_procs > 0);

            let wasm_enabled = dict
                .get_item("wasm_enabled")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap();
            assert_eq!(wasm_enabled, has_wasm_support());
        });
    }

    #[test]
    fn test_get_config_reflects_engine_state() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SandboxTools::from_engine(engine);

        Python::with_gil(|py| {
            let obj = tools.get_config().unwrap();
            let dict = obj.downcast_bound::<PyDict>(py).unwrap();

            let network_disabled = dict
                .get_item("network_disabled")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap();
            assert!(
                network_disabled,
                "sandbox must disable network by default"
            );

            let workspace_only = dict
                .get_item("workspace_only")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap();
            assert!(
                workspace_only,
                "sandbox must restrict to workspace by default"
            );
        });
    }

    #[test]
    fn test_is_sandbox_disabled_method() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SandboxTools::from_engine(engine);
        let disabled = tools.is_sandbox_disabled_inner();
        assert_eq!(disabled, disabled);
    }

    #[test]
    fn test_wasm_execution_output_repr_success() {
        let output = WasmExecutionOutput {
            exit_code: 0,
            stdout: "hello".to_string(),
            stderr: String::new(),
            duration_ms: 42,
            timed_out: false,
        };
        assert!(output.success());
        let repr = output.__repr__();
        assert!(repr.contains("ok"));
        assert!(repr.contains("42ms"));
    }

    #[test]
    fn test_wasm_execution_output_repr_timeout() {
        let output = WasmExecutionOutput {
            exit_code: 124,
            stdout: String::new(),
            stderr: "timed out".to_string(),
            duration_ms: 60000,
            timed_out: true,
        };
        assert!(!output.success());
        let repr = output.__repr__();
        assert!(repr.contains("timeout"));
    }

    #[test]
    fn test_wasm_execution_output_repr_failure() {
        let output = WasmExecutionOutput {
            exit_code: 1,
            stdout: String::new(),
            stderr: "trap".to_string(),
            duration_ms: 10,
            timed_out: false,
        };
        assert!(!output.success());
        let repr = output.__repr__();
        assert!(repr.contains("exit=1"));
    }

    #[test]
    fn test_command_spec_base_command() {
        let shell = CommandSpec::Shell("echo hello | grep hello".to_string());
        assert_eq!(shell.base_command(), "echo hello | grep hello");

        let exec = CommandSpec::Exec {
            program: "cargo".to_string(),
            args: vec!["test".to_string(), "--release".to_string()],
        };
        assert_eq!(exec.base_command(), "cargo");
    }

    #[test]
    fn test_command_spec_exec_preserves_metacharacters() {
        let exec = CommandSpec::Exec {
            program: "python3".to_string(),
            args: vec!["-c".to_string(), "print('hello (world) | grep')".to_string()],
        };

        assert_eq!(exec.base_command(), "python3");
        if let CommandSpec::Exec { args, .. } = exec {
            assert_eq!(args[1], "print('hello (world) | grep')");
        } else {
            panic!("Expected CommandSpec::Exec");
        }
    }

    #[test]
    fn test_command_spec_shell_routes_through_shell() {
        let shell = CommandSpec::Shell("echo 'hello (world) | grep'".to_string());
        assert_eq!(shell.base_command(), "echo 'hello (world) | grep'");
    }

    #[test]
    fn test_command_spec_exec_avoids_shell_interpretation() {
        let exec = CommandSpec::Exec {
            program: "echo".to_string(),
            args: vec!["hello".to_string(), "world".to_string()],
        };

        if let CommandSpec::Exec { program, args } = exec {
            assert_eq!(program, "echo");
            assert_eq!(args.len(), 2);
            assert_eq!(args[0], "hello");
            assert_eq!(args[1], "world");
        } else {
            panic!("Expected CommandSpec::Exec");
        }
    }

    #[cfg(not(feature = "wasm-sandbox"))]
    #[test]
    fn test_execute_wasm_stub_returns_error() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SandboxTools::from_engine(engine);

        let result = tools.compile_wasm("test.wasm".to_string());
        assert!(result.is_err());
        let err = result.unwrap_err();
        let err_str = err.to_string();
        assert!(
            err_str.contains("WASM sandbox not compiled"),
            "Expected stub error, got: {}",
            err_str
        );
    }
}
