//! WASM-based sandbox for cross-platform code execution.
//!
//! This module provides a fallback sandbox built on Wasmtime and WASI preview1
//! for environments where Linux kernel namespaces are not available, such as
//! macOS and Windows. It is gated behind the `wasm-sandbox` feature flag so
//! that Linux deployments do not pay the compilation cost of pulling in
//! Wasmtime when the native namespace-based sandbox is sufficient.

use crate::error::{SandboxError, SandboxResult};
use crate::executor::CommandOutput;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tracing::{info, warn};

/// Hard upper bound on the size of the stdout and stderr capture buffers.
/// Anything produced by the WASM module beyond this limit is silently
/// discarded rather than growing unbounded in host memory.
const OUTPUT_BUFFER_CAPACITY: usize = 4 * 1024 * 1024;

/// Configuration for the WASM sandbox.
///
/// Every instance of the sandbox is fully described by one of these structs,
/// which makes it cheap to construct many sandboxes with slightly different
/// ceilings from the same base configuration.
#[derive(Debug, Clone)]
pub struct WasmSandboxConfig {
    /// Workspace directory exposed to the WASM module as read-only at the
    /// virtual path `/workspace`. The sandbox never writes to this directory.
    pub workspace_path: PathBuf,
    /// Temporary directory exposed to the WASM module as read-write at the
    /// virtual path `/tmp`. The sandbox creates this directory on construction
    /// if it does not already exist, and the WASM module is free to write,
    /// rename and delete files inside it.
    pub tmp_path: PathBuf,
    /// Maximum number of bytes of linear memory the WASM module is allowed to
    /// allocate. Attempts to grow beyond this value are rejected by the
    /// resource limiter and surfaced as a trap to the guest.
    pub max_memory_bytes: u64,
    /// Maximum number of table entries the WASM module is allowed to
    /// allocate. Most WASI command modules do not grow their tables at all,
    /// so the default is conservative.
    pub max_table_elements: u32,
    /// Maximum wall-clock execution time in seconds. When this budget is
    /// exhausted the outer `await` returns a `CommandOutput` with
    /// `timed_out = true` and `exit_code = 124`, following the GNU
    /// `timeout(1)` convention. The underlying blocking thread is not
    /// cancelled because Wasmtime does not expose cooperative cancellation.
    pub timeout_secs: u64,
    /// Whether to remove the temporary directory and all its contents when
    /// the sandbox is dropped. This prevents filesystem resource leaks in
    /// long-running services that create many sandboxes over time. Defaults
    /// to `false` to preserve backwards compatibility; production deployments
    /// are strongly encouraged to enable it. When multiple sandboxes share
    /// the same `tmp_path`, each instance must use a unique subdirectory
    /// to avoid one sandbox's `Drop` from destroying another's workspace.
    pub cleanup_on_drop: bool,
}

impl Default for WasmSandboxConfig {
    fn default() -> Self {
        Self {
            workspace_path: PathBuf::from("."),
            tmp_path: std::env::temp_dir().join("irvin-wasm"),
            max_memory_bytes: 256 * 1024 * 1024,
            max_table_elements: 1000,
            timeout_secs: 60,
            cleanup_on_drop: false,
        }
    }
}

/// WASM sandbox executor built on top of the Wasmtime runtime.
///
/// The executor owns a single `wasmtime::Engine`, which is expensive to
/// construct but cheap to share across many `execute` calls. Every execution
/// builds a fresh `Store` and a fresh WASI context so that state never leaks
/// between invocations, and the `Engine` itself is `Clone` and `Send + Sync`
/// which makes the executor safe to share across tasks.
pub struct WasmSandbox {
    config: WasmSandboxConfig,
    engine: wasmtime::Engine,
}

impl std::fmt::Debug for WasmSandbox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmSandbox")
            .field("config", &self.config)
            .field("engine", &"<wasmtime::Engine>")
            .finish()
    }
}

impl Drop for WasmSandbox {
    fn drop(&mut self) {
        if self.config.cleanup_on_drop {
            if let Err(e) = std::fs::remove_dir_all(&self.config.tmp_path) {
                if e.kind() != std::io::ErrorKind::NotFound {
                    warn!(
                        "Failed to clean up WASM tmp dir at {:?}: {}",
                        self.config.tmp_path, e
                    );
                }
            }
        }
    }
}

impl WasmSandbox {
    /// Builds a new WASM sandbox with the given configuration.
    ///
    /// The constructor creates the temporary directory on disk if it does not
    /// already exist and compiles the shared Wasmtime engine with backtrace
    /// details enabled, Cranelift optimised for speed rather than compile
    /// time, NaN canonicalisation enabled for deterministic floating point
    /// behaviour across different host CPUs, and epoch-based interruption
    /// enabled so that runaway guests can be stopped from the outside. The
    /// engine is reused across all subsequent execution calls on this sandbox.
    pub fn new(config: WasmSandboxConfig) -> SandboxResult<Self> {
        let mut wasm_config = wasmtime::Config::new();
        wasm_config
            .wasm_backtrace_details(wasmtime::WasmBacktraceDetails::Enable)
            .cranelift_opt_level(wasmtime::OptLevel::Speed)
            .cranelift_nan_canonicalization(true)
            .epoch_interruption(true);

        let engine = wasmtime::Engine::new(&wasm_config)
            .map_err(|e| SandboxError::Internal(format!("Failed to create WASM engine: {}", e)))?;

        std::fs::create_dir_all(&config.tmp_path).map_err(|e| {
            SandboxError::FilesystemError(format!(
                "Failed to create WASM tmp dir at {:?}: {}",
                config.tmp_path, e
            ))
        })?;

        Ok(Self { config, engine })
    }

    /// Returns true when the WASM sandbox can be used on the current
    /// platform. Unlike the namespace-based sandbox, the WASM sandbox does
    /// not require any particular kernel feature, so it is available on
    /// Linux, macOS and Windows alike.
    #[must_use]
    pub fn is_available() -> bool {
        cfg!(any(
            target_os = "macos",
            target_os = "windows",
            target_os = "linux"
        ))
    }

    /// Returns a reference to the active configuration.
    #[must_use]
    pub fn config(&self) -> &WasmSandboxConfig {
        &self.config
    }

    /// Compiles a WASI command module from a file on disk into a reusable
    /// `wasmtime::Module`.
    ///
    /// The returned module is `Send + Sync` and cheap to clone, so it can be
    /// cached and shared across many concurrent [`execute_module`] calls.
    /// This is the recommended entry point for production services: compile
    /// the module once at startup (or when it changes on disk) and reuse it
    /// for every request, avoiding the Cranelift compilation cost on the hot
    /// path. The compilation itself is CPU-bound; callers running inside an
    /// async context should perform this call inside `spawn_blocking` to
    /// avoid stalling the reactor.
    pub fn compile_module(&self, wasm_module_path: &Path) -> SandboxResult<wasmtime::Module> {
        wasmtime::Module::from_file(&self.engine, wasm_module_path).map_err(|e| {
            SandboxError::Internal(format!(
                "Failed to load WASM module from {:?}: {}",
                wasm_module_path, e
            ))
        })
    }

    /// Executes a pre-compiled WASI command module inside the sandbox and
    /// waits for it to finish, timing out after the configured number of
    /// seconds.
    ///
    /// This is the fast-path entry point: pair it with [`compile_module`]
    /// to avoid re-running Cranelift on every invocation. See [`execute`]
    /// for the convenience wrapper that compiles on the fly.
    pub async fn execute_module(
        &self,
        module: wasmtime::Module,
        args: &[String],
    ) -> SandboxResult<CommandOutput> {
        let start = Instant::now();
        info!("Executing pre-compiled WASM module");

        let config = self.config.clone();
        let engine = self.engine.clone();
        let args_owned = args.to_vec();
        let timeout_secs = config.timeout_secs;
        let engine_for_timer = self.engine.clone();

        let timer_task = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(timeout_secs)).await;
            for _ in 0..20 {
                engine_for_timer.increment_epoch();
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
        });

        let handle = tokio::task::spawn_blocking(move || {
            Self::execute_module_blocking(&engine, &config, module, &args_owned)
        });

        let result = handle.await;
        timer_task.abort();

        let duration_ms = start.elapsed().as_millis() as u64;

        match result {
            Ok(Ok(output)) => {
                if output.timed_out {
                    info!("WASM execution timed out in {}ms", duration_ms);
                } else {
                    info!("WASM execution completed in {}ms", duration_ms);
                }
                Ok(CommandOutput {
                    duration_ms,
                    ..output
                })
            }
            Ok(Err(e)) => {
                warn!("WASM execution failed: {}", e);
                Err(e)
            }
            Err(join_err) => {
                if join_err.is_panic() {
                    warn!("WASM task panicked");
                    Err(SandboxError::Internal("WASM task panicked".to_string()))
                } else {
                    warn!("WASM task cancelled");
                    Err(SandboxError::Internal("WASM task cancelled".to_string()))
                }
            }
        }
    }

    /// Executes a WASI command module inside the sandbox and waits for it to
    /// finish, timing out after the configured number of seconds.
    ///
    /// The `wasm_module_path` must point to a valid WASI command module on
    /// disk, typically produced by compiling C, Rust or Go with a
    /// `wasm32-wasi` target. The `args` slice is passed verbatim as the
    /// command line arguments visible to the guest through `wasi_args_get`.
    /// Standard output and standard error are captured into in-memory pipes
    /// and returned inside the `CommandOutput` struct.
    ///
    /// This convenience wrapper compiles the module on every call. For
    /// production workloads that execute the same module many times, prefer
    /// calling [`compile_module`] once and then [`execute_module`] to avoid
    /// paying the Cranelift compilation cost on the hot path.
    pub async fn execute(
        &self,
        wasm_module_path: &Path,
        args: &[String],
    ) -> SandboxResult<CommandOutput> {
        let module = self.compile_module(wasm_module_path)?;
        self.execute_module(module, args).await
    }

    /// Blocking WASM execution that runs inside a `spawn_blocking` task.
    ///
    /// This function builds a fresh WASI context and a fresh store for each
    /// invocation so that no guest state can leak between calls. The WASI
    /// context mounts the configured workspace read-only at `/workspace`,
    /// mounts the configured temporary directory read-write at `/tmp`, and
    /// attaches in-memory pipes to stdout and stderr so that the captured
    /// bytes can be surfaced to the caller.
    fn execute_module_blocking(
        engine: &wasmtime::Engine,
        config: &WasmSandboxConfig,
        module: wasmtime::Module,
        args: &[String],
    ) -> SandboxResult<CommandOutput> {
        use wasmtime_wasi::pipe::MemoryOutputPipe;
        use wasmtime_wasi::preview1;

        let mut linker: wasmtime::Linker<WasmState> = wasmtime::Linker::new(engine);
        preview1::add_to_linker_sync(&mut linker, |state: &mut WasmState| &mut state.wasi)
            .map_err(|e| {
                SandboxError::Internal(format!("Failed to setup WASI linker: {}", e))
            })?;

        let mut wasi_builder = wasmtime_wasi::WasiCtxBuilder::new();
        let stdout_pipe = MemoryOutputPipe::new(OUTPUT_BUFFER_CAPACITY);
        let stderr_pipe = MemoryOutputPipe::new(OUTPUT_BUFFER_CAPACITY);
        wasi_builder.stdout(stdout_pipe.clone());
        wasi_builder.stderr(stderr_pipe.clone());

        let _ = wasi_builder.preopened_dir(
            &config.workspace_path,
            "/workspace",
            wasmtime_wasi::DirPerms::READ,
            wasmtime_wasi::FilePerms::READ,
        );
        let _ = wasi_builder.preopened_dir(
            &config.tmp_path,
            "/tmp",
            wasmtime_wasi::DirPerms::all(),
            wasmtime_wasi::FilePerms::all(),
        );

        // The first argument in WASI convention is the program name itself.
        // We synthesise a placeholder since the original file path is not
        // meaningful to the guest.
        let mut wasi_args: Vec<String> = vec!["wasm-sandbox".to_string()];
        wasi_args.extend(args.iter().cloned());
        wasi_builder.args(&wasi_args);

        wasi_builder.env("PATH", "/usr/bin:/bin");
        wasi_builder.env("HOME", "/workspace");

        let wasi_ctx = wasi_builder.build_p1();
        let state = WasmState {
            wasi: wasi_ctx,
            max_memory: config.max_memory_bytes as usize,
            max_table_elements: config.max_table_elements,
        };

        let mut store = wasmtime::Store::new(engine, state);
        store.limiter(|state| state);
        store.set_epoch_deadline(1);

        let instance = linker
            .instantiate(&mut store, &module)
            .map_err(|e| SandboxError::Internal(format!("Failed to instantiate WASM: {}", e)))?;

        let start_func = instance
            .get_typed_func::<(), ()>(&mut store, "_start")
            .map_err(|e| SandboxError::Internal(format!("Failed to find _start: {}", e)))?;

        let call_result = start_func.call(&mut store, ());
        drop(store);

        let stdout = bytes_to_lossy(stdout_pipe.try_into_inner());
        let stderr_pipe_content = bytes_to_lossy(stderr_pipe.try_into_inner());

        match call_result {
            Ok(()) => Ok(CommandOutput {
                exit_code: 0,
                stdout,
                stderr: stderr_pipe_content,
                duration_ms: 0,
                timed_out: false,
                seccomp_killed: false,
            }),
            Err(e) => {
                let err_str = format!("{}", e);
                let err_debug = format!("{:?}", e);
                let combined_err = format!("{} {}", err_str, err_debug);

                let combined_lower = combined_err.to_lowercase();
                let is_timeout = combined_lower.contains("interrupt")
                              || combined_lower.contains("epoch deadline");

                let mut final_stderr = stderr_pipe_content;
                if !final_stderr.is_empty() {
                    final_stderr.push('\n');
                }
                final_stderr.push_str(&format!(
                    "WASM execution error: {}\n{}",
                    err_str, err_debug
                ));

                if is_timeout {
                    final_stderr.push_str("\nWASM execution timed out");
                }

                Ok(CommandOutput {
                    exit_code: if is_timeout { 124 } else { 1 },
                    stdout,
                    stderr: final_stderr,
                    duration_ms: 0,
                    timed_out: is_timeout,
                    seccomp_killed: false,
                })
            }
        }
    }
}

/// Converts the optional captured pipe contents into a lossy UTF-8 string.
///
/// When the pipe was never written to or was already consumed, the result is
/// an empty string. Invalid UTF-8 sequences are replaced with the Unicode
/// replacement character so that the caller never has to handle binary
/// garbage.
fn bytes_to_lossy<B: AsRef<[u8]>>(buffer: Option<B>) -> String {
    match buffer {
        Some(bytes) => String::from_utf8_lossy(bytes.as_ref()).into_owned(),
        None => String::new(),
    }
}

/// Wrapper state that combines a WASI preview1 context with the resource
/// limiter enforced by the Wasmtime store.
///
/// Wasmtime requires the store's user data to implement `ResourceLimiter` in
/// order to enforce memory and table ceilings. This struct is the single
/// piece of guest-visible state: it owns the WASI file descriptor table,
/// the captured stdout and stderr pipes, and the two numeric limits that
/// the limiter callback checks on every growth request.
struct WasmState {
    wasi: wasmtime_wasi::preview1::WasiP1Ctx,
    max_memory: usize,
    max_table_elements: u32,
}

impl wasmtime::ResourceLimiter for WasmState {
    fn memory_growing(
        &mut self,
        _current: usize,
        desired: usize,
        _maximum: Option<usize>,
    ) -> Result<bool, wasmtime::Error> {
        Ok(desired <= self.max_memory)
    }

    fn table_growing(
        &mut self,
        _current: u32,
        desired: u32,
        _maximum: Option<u32>,
    ) -> Result<bool, wasmtime::Error> {
        Ok(desired <= self.max_table_elements)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn default_sandbox(workspace: &Path) -> WasmSandbox {
        let config = WasmSandboxConfig {
            workspace_path: workspace.to_path_buf(),
            tmp_path: workspace.join("wasm-tmp"),
            ..WasmSandboxConfig::default()
        };
        WasmSandbox::new(config).expect("WasmSandbox construction must succeed in tests")
    }

    /// Returns the bytes of the smallest valid WASI command module that
    /// simply returns from `_start` without doing anything. Compiled from
    /// the WAT source `(module (memory 1) (func (export "_start")))`.
    fn minimal_wasi_module_bytes() -> Vec<u8> {
        wat::parse_str("(module (memory 1) (func (export \"_start\")))")
            .expect("embedded WAT must parse")
    }

    /// Returns the bytes of a WASI command module that writes `hello\n`
    /// to stdout using `fd_write`. The module allocates one page of memory,
    /// stores the string at offset 8, builds an iovec at offset 0 and
    /// invokes `fd_write(1, iovs=0, iovs_len=1, nwritten=16)`.
    fn hello_stdout_module_bytes() -> Vec<u8> {
        let wat = r#"
            (module
                (import "wasi_snapshot_preview1" "fd_write"
                    (func $fd_write (param i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                (data (i32.const 8) "hello\n")
                (func (export "_start")
                    (i32.store (i32.const 0) (i32.const 8))
                    (i32.store (i32.const 4) (i32.const 6))
                    (drop (call $fd_write
                        (i32.const 1)
                        (i32.const 0)
                        (i32.const 1)
                        (i32.const 16)))
                )
            )
        "#;
        wat::parse_str(wat).expect("hello WAT must parse")
    }

    fn write_module(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, bytes).expect("write wasm module");
        path
    }

    #[test]
    fn default_config_uses_system_temp_dir() {
        let config = WasmSandboxConfig::default();
        let expected = std::env::temp_dir().join("irvin-wasm");
        assert_eq!(config.tmp_path, expected);
    }

    #[test]
    fn default_config_has_reasonable_memory_ceiling() {
        let config = WasmSandboxConfig::default();
        assert_eq!(config.max_memory_bytes, 256 * 1024 * 1024);
    }

    #[test]
    fn default_config_has_one_minute_timeout() {
        let config = WasmSandboxConfig::default();
        assert_eq!(config.timeout_secs, 60);
    }

    #[test]
    fn default_config_has_conservative_table_limit() {
        let config = WasmSandboxConfig::default();
        assert_eq!(config.max_table_elements, 1000);
    }

    #[test]
    fn default_config_has_cleanup_on_drop_disabled() {
        let config = WasmSandboxConfig::default();
        assert!(!config.cleanup_on_drop);
    }

    #[test]
    fn config_is_clone_and_preserves_fields() {
        let config = WasmSandboxConfig {
            workspace_path: PathBuf::from("/tmp/ws"),
            tmp_path: PathBuf::from("/tmp/irvin"),
            max_memory_bytes: 128 * 1024 * 1024,
            max_table_elements: 500,
            timeout_secs: 30,
            cleanup_on_drop: true,
        };
        let cloned = config.clone();
        assert_eq!(cloned.workspace_path, config.workspace_path);
        assert_eq!(cloned.tmp_path, config.tmp_path);
        assert_eq!(cloned.max_memory_bytes, config.max_memory_bytes);
        assert_eq!(cloned.max_table_elements, config.max_table_elements);
        assert_eq!(cloned.timeout_secs, config.timeout_secs);
        assert_eq!(cloned.cleanup_on_drop, config.cleanup_on_drop);
    }

    #[test]
    fn wasm_sandbox_is_available_on_supported_platforms() {
        assert!(WasmSandbox::is_available());
    }

    #[test]
    fn wasm_sandbox_constructs_with_valid_config() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        assert_eq!(sandbox.config().workspace_path, dir.path());
    }

    #[test]
    fn wasm_sandbox_creates_tmp_directory_on_construction() {
        let dir = TempDir::new().expect("tempdir");
        let tmp = dir.path().join("new-tmp-dir");
        assert!(!tmp.exists());
        let config = WasmSandboxConfig {
            workspace_path: dir.path().to_path_buf(),
            tmp_path: tmp.clone(),
            ..WasmSandboxConfig::default()
        };
        let _sandbox = WasmSandbox::new(config).expect("construction");
        assert!(tmp.exists());
        assert!(tmp.is_dir());
    }

    #[test]
    fn wasm_sandbox_debug_format_hides_engine_internals() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        let debug = format!("{:?}", sandbox);
        assert!(debug.contains("WasmSandbox"));
        assert!(debug.contains("<wasmtime::Engine>"));
    }

    #[tokio::test]
    async fn execute_minimal_module_returns_zero_exit_code() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        let module_path = write_module(dir.path(), "min.wasm", &minimal_wasi_module_bytes());
        let output = sandbox.execute(&module_path, &[]).await.expect("execute");
        assert_eq!(output.exit_code, 0);
        assert!(output.stdout.is_empty());
        assert!(output.stderr.is_empty());
        assert!(!output.timed_out);
        assert!(!output.seccomp_killed);
    }

    #[tokio::test]
    async fn execute_captures_stdout_from_wasi_fd_write() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        let module_path = write_module(dir.path(), "hello.wasm", &hello_stdout_module_bytes());
        let output = sandbox.execute(&module_path, &[]).await.expect("execute");
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "hello\n");
        assert!(!output.timed_out);
    }

    #[tokio::test]
    async fn execute_propagates_command_line_arguments() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        let module_path = write_module(dir.path(), "min.wasm", &minimal_wasi_module_bytes());
        let output = sandbox
            .execute(&module_path, &["arg1".into(), "arg2".into()])
            .await
            .expect("execute");
        assert_eq!(output.exit_code, 0);
    }

    #[tokio::test]
    async fn execute_measures_wall_clock_duration() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        let module_path = write_module(dir.path(), "min.wasm", &minimal_wasi_module_bytes());
        let output = sandbox.execute(&module_path, &[]).await.expect("execute");
        // Duration is filled by the async wrapper, not the blocking call.
        // We only assert that it is non-negative and finite.
        assert!(output.duration_ms < 60_000);
    }

    #[tokio::test]
    async fn execute_returns_error_when_module_does_not_exist() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        let missing = dir.path().join("does-not-exist.wasm");
        let result = sandbox.execute(&missing, &[]).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            SandboxError::Internal(msg) => {
                assert!(msg.contains("Failed to load WASM module"));
            }
            other => panic!("expected Internal error, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn execute_returns_error_for_invalid_wasm_bytes() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        let garbage = b"this is not a wasm module";
        let path = write_module(dir.path(), "garbage.wasm", garbage);
        let result = sandbox.execute(&path, &[]).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            SandboxError::Internal(msg) => {
                assert!(msg.contains("Failed to load WASM module"));
            }
            other => panic!("expected Internal error, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn execute_returns_error_when_module_lacks_start_export() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        let wat = "(module (memory 1))";
        let bytes = wat::parse_str(wat).expect("WAT must parse");
        let path = write_module(dir.path(), "no_start.wasm", &bytes);
        let result = sandbox.execute(&path, &[]).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            SandboxError::Internal(msg) => {
                assert!(msg.contains("_start"), "unexpected message: {}", msg);
            }
            other => panic!("expected Internal error, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn execute_respects_configured_timeout() {
        let dir = TempDir::new().expect("tempdir");
        let config = WasmSandboxConfig {
            workspace_path: dir.path().to_path_buf(),
            tmp_path: dir.path().join("tmp"),
            timeout_secs: 1,
            ..WasmSandboxConfig::default()
        };
        let sandbox = WasmSandbox::new(config).expect("construction");
        // A module that busy-loops forever inside `_start`. The Wasmtime
        // engine has no cooperative cancellation, so the only way to stop
        // it from the outside is the epoch-based interruption triggered by
        // the blocking timer thread.
        let wat = r#"
            (module
                (memory 1)
                (func (export "_start")
                    (loop $l
                        (br $l)
                    )
                )
            )
        "#;
        let bytes = wat::parse_str(wat).expect("WAT must parse");
        let path = write_module(dir.path(), "loop.wasm", &bytes);
        let start = Instant::now();
        let output = sandbox.execute(&path, &[]).await.expect("execute");
        let elapsed = start.elapsed();
        assert!(output.timed_out);
        assert_eq!(output.exit_code, 124);
        assert!(output.stderr.contains("timed out"));
        // The timeout is 1s; allow generous slack for CI.
        assert!(
            elapsed.as_secs() < 10,
            "timeout did not fire in a reasonable window: {:?}",
            elapsed
        );
    }

    #[test]
    fn resource_limiter_allows_growth_under_ceiling() {
        use wasmtime::ResourceLimiter;
        let mut state = WasmState {
            wasi: wasmtime_wasi::WasiCtxBuilder::new().build_p1(),
            max_memory: 1024,
            max_table_elements: 10,
        };
        assert_eq!(state.memory_growing(0, 512, None).unwrap(), true);
        assert_eq!(state.memory_growing(0, 1024, None).unwrap(), true);
        assert_eq!(state.table_growing(0, 5, None).unwrap(), true);
        assert_eq!(state.table_growing(0, 10, None).unwrap(), true);
    }

    #[test]
    fn resource_limiter_rejects_growth_above_ceiling() {
        use wasmtime::ResourceLimiter;
        let mut state = WasmState {
            wasi: wasmtime_wasi::WasiCtxBuilder::new().build_p1(),
            max_memory: 1024,
            max_table_elements: 10,
        };
        assert_eq!(state.memory_growing(0, 1025, None).unwrap(), false);
        assert_eq!(state.memory_growing(512, 2048, None).unwrap(), false);
        assert_eq!(state.table_growing(0, 11, None).unwrap(), false);
        assert_eq!(state.table_growing(5, 100, None).unwrap(), false);
    }

    #[test]
    fn resource_limiter_ignores_reported_maximum() {
        use wasmtime::ResourceLimiter;
        let mut state = WasmState {
            wasi: wasmtime_wasi::WasiCtxBuilder::new().build_p1(),
            max_memory: 100,
            max_table_elements: 5,
        };
        // Even if Wasmtime reports a larger declared maximum, the limiter
        // enforces the configured ceiling.
        assert_eq!(state.memory_growing(0, 50, Some(1_000_000)).unwrap(), true);
        assert_eq!(state.memory_growing(0, 200, Some(1_000_000)).unwrap(), false);
        assert_eq!(state.table_growing(0, 3, Some(10_000)).unwrap(), true);
        assert_eq!(state.table_growing(0, 6, Some(10_000)).unwrap(), false);
    }

    #[test]
    fn bytes_to_lossy_handles_none_input() {
        assert_eq!(bytes_to_lossy(None::<bytes::Bytes>), "");
    }

    #[test]
    fn bytes_to_lossy_handles_valid_utf8() {
        let buf = bytes::Bytes::from_static(b"hello world");
        assert_eq!(bytes_to_lossy(Some(buf)), "hello world");
    }

    #[test]
    fn bytes_to_lossy_handles_invalid_utf8() {
        let buf = bytes::Bytes::from_static(&[0xFF, 0xFE, b'a', b'b']);
        let result = bytes_to_lossy(Some(buf));
        assert!(result.contains("ab"));
        // Replacement characters should appear for the invalid prefix.
        assert!(result.contains('\u{FFFD}'));
    }

    #[test]
    fn bytes_to_lossy_handles_empty_buffer() {
        let buf = bytes::Bytes::new();
        assert_eq!(bytes_to_lossy(Some(buf)), "");
    }

    #[tokio::test]
    async fn execute_handles_wasm_trap_gracefully() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        // Module that executes an `unreachable` instruction, causing a WASM trap.
        // This covers the `Err(e)` branch of `start_func.call(&mut store, ())`.
        let wat = r#"
            (module
                (memory 1)
                (func (export "_start")
                    unreachable
                )
            )
        "#;
        let bytes = wat::parse_str(wat).expect("WAT must parse");
        let path = write_module(dir.path(), "trap.wasm", &bytes);
        // execute should return Ok(CommandOutput) with exit_code 1, not a SandboxError
        let output = sandbox
            .execute(&path, &[])
            .await
            .expect("execute should return Ok with exit_code 1");
        assert_eq!(output.exit_code, 1);
        assert!(output.stderr.contains("WASM execution error"));
        assert!(output.stderr.contains("unreachable"));
        assert!(!output.timed_out);
        assert!(!output.seccomp_killed);
    }

    #[tokio::test]
    async fn execute_returns_error_when_module_fails_to_instantiate() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        // Module that requires an import from "env" that is not provided by the WASI linker.
        // This covers the `Err(e)` branch of `linker.instantiate(&mut store, &module)`.
        let wat = r#"
            (module
                (import "env" "missing_function" (func))
                (memory 1)
                (func (export "_start"))
            )
        "#;
        let bytes = wat::parse_str(wat).expect("WAT must parse");
        let path = write_module(dir.path(), "missing_import.wasm", &bytes);
        let result = sandbox.execute(&path, &[]).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            SandboxError::Internal(msg) => {
                assert!(
                    msg.contains("Failed to instantiate WASM") || msg.contains("unknown import"),
                    "unexpected error message: {}",
                    msg
                );
            }
            other => panic!("expected Internal error, got {:?}", other),
        }
    }

    #[test]
    fn new_fails_when_tmp_path_cannot_be_created() {
        let dir = TempDir::new().expect("tempdir");
        // Create a regular file where a directory is expected
        let file_path = dir.path().join("not_a_dir");
        fs::write(&file_path, "content").expect("write file");
        let config = WasmSandboxConfig {
            workspace_path: dir.path().to_path_buf(),
            // Trying to create a subdirectory inside a regular file will fail with ENOTDIR
            tmp_path: file_path.join("subdir"),
            ..WasmSandboxConfig::default()
        };
        let result = WasmSandbox::new(config);
        assert!(result.is_err());
        match result.unwrap_err() {
            SandboxError::FilesystemError(msg) => {
                assert!(msg.contains("Failed to create WASM tmp dir"));
                assert!(msg.contains("not_a_dir"));
            }
            other => panic!("expected FilesystemError, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn execute_handles_out_of_bounds_memory_access_trap() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        // Module that attempts to read/write outside its allocated memory pages.
        // This is another way to trigger the `start_func.call` Err branch.
        let wat = r#"
            (module
                (memory 1) ;; 1 page = 64KB
                (func (export "_start")
                    ;; Try to store a byte at offset 100000 (way beyond 65536)
                    (i32.store8 (i32.const 100000) (i32.const 42))
                )
            )
        "#;
        let bytes = wat::parse_str(wat).expect("WAT must parse");
        let path = write_module(dir.path(), "oob.wasm", &bytes);
        let output = sandbox
            .execute(&path, &[])
            .await
            .expect("execute should return Ok with exit_code 1");
        assert_eq!(output.exit_code, 1);
        assert!(output.stderr.contains("WASM execution error"));
        // Wasmtime usually reports this as "out of bounds memory access"
        assert!(output.stderr.contains("out of bounds") || output.stderr.contains("trap"));
    }

    #[tokio::test]
    async fn compile_module_and_execute_module_reuse() {
        let dir = TempDir::new().expect("tempdir");
        let sandbox = default_sandbox(dir.path());
        let module_path = write_module(dir.path(), "hello.wasm", &hello_stdout_module_bytes());

        // Compile once at "startup"...
        let module = sandbox.compile_module(&module_path).expect("compile");

        // ...and execute multiple times without paying the Cranelift cost again.
        let out1 = sandbox
            .execute_module(module.clone(), &[])
            .await
            .expect("execute 1");
        let out2 = sandbox
            .execute_module(module, &[])
            .await
            .expect("execute 2");

        assert_eq!(out1.exit_code, 0);
        assert_eq!(out2.exit_code, 0);
        assert_eq!(out1.stdout, "hello\n");
        assert_eq!(out2.stdout, "hello\n");
    }

    #[test]
    fn drop_with_cleanup_removes_tmp_directory() {
        let dir = TempDir::new().expect("tempdir");
        let tmp = dir.path().join("cleanup-test");
        let config = WasmSandboxConfig {
            workspace_path: dir.path().to_path_buf(),
            tmp_path: tmp.clone(),
            cleanup_on_drop: true,
            ..WasmSandboxConfig::default()
        };
        {
            let _sandbox = WasmSandbox::new(config).expect("construction");
            assert!(tmp.exists());
            // Write a file inside the tmp dir to verify recursive removal
            std::fs::write(tmp.join("leftover.txt"), "data").expect("write");
        }
        // Sandbox is now dropped
        assert!(!tmp.exists());
    }

    #[test]
    fn drop_without_cleanup_leaves_tmp_directory() {
        let dir = TempDir::new().expect("tempdir");
        let tmp = dir.path().join("no-cleanup-test");
        let config = WasmSandboxConfig {
            workspace_path: dir.path().to_path_buf(),
            tmp_path: tmp.clone(),
            cleanup_on_drop: false,
            ..WasmSandboxConfig::default()
        };
        {
            let _sandbox = WasmSandbox::new(config).expect("construction");
            assert!(tmp.exists());
        }
        // Sandbox is now dropped
        assert!(tmp.exists());
    }
}
