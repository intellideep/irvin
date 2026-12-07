//! Python Stub Generator
//!
//! This integration test generates `.pyi` stub files for all PyO3 bindings in irvin-sdk.
//!
//! How It Works:
//!
//! 1. `StubInfo::from_pyproject_toml()` reads module configuration from `pyproject.toml`
//! 2. `force_linker_to_include_ffi_modules()` creates references to all FFI types to prevent DCE
//! 3. `stub_info.generate()` iterates the inventory and writes `.pyi` files
//! 4. The test validates that at least one stub was generated with meaningful content
//!
//! Usage
//!
//! ```bash
//! cargo test -p irvin-sdk --features python generate_python_stubs -- --nocapture
//! ```
//!
//! Stubs will be generated in `python/irvin/*.pyi` relative to the workspace root.

use pyo3_stub_gen::StubInfo;
use std::path::PathBuf;
use std::time::{Duration, SystemTime};

#[cfg(feature = "python")]
#[allow(dead_code)]
fn force_linker_to_include_ffi_modules() {
    use irvin_sdk::ffi::python::*;

    let _ = std::any::TypeId::of::<IrvinEnginePy>();
    let _ = std::any::TypeId::of::<GitTools>();
    let _ = std::any::TypeId::of::<SwarmTools>();
    let _ = std::any::TypeId::of::<GraphTools>();
    let _ = std::any::TypeId::of::<MemoryTools>();
    let _ = std::any::TypeId::of::<SearchTools>();
    let _ = std::any::TypeId::of::<LspTools>();
    let _ = std::any::TypeId::of::<SandboxTools>();
    let _ = std::any::TypeId::of::<LicenseTools>();
    let _ = std::any::TypeId::of::<HistorianTools>();
    let _ = std::any::TypeId::of::<EngramTools>();
    let _ = std::any::TypeId::of::<ChangelogTools>();
    let _ = std::any::TypeId::of::<TelemetryTools>();
    let _ = std::any::TypeId::of::<RiskTools>();
    let _ = std::any::TypeId::of::<StatsTools>();
    let _ = std::any::TypeId::of::<SecurityTools>();
    let _ = std::any::TypeId::of::<SkillTools>();
    let _ = std::any::TypeId::of::<McpServerPy>();
    let _ = std::any::TypeId::of::<GitHubTools>();
    let _ = std::any::TypeId::of::<LiveAgentPy>();
    let _ = std::any::TypeId::of::<FileOpResult>();
    let _ = std::any::TypeId::of::<CodeLocation>();
    let _ = std::any::TypeId::of::<DiagnosticInfo>();
    let _ = std::any::TypeId::of::<ValidationResult>();
    let _ = std::any::TypeId::of::<AsyncJsonStream>();
    let _ = std::any::TypeId::of::<SearchResultPy>();
    let _ = std::any::TypeId::of::<HistorianEntryPy>();

    #[cfg(feature = "circuit-breaker")]
    let _ = std::any::TypeId::of::<irvin_sdk::ffi::python::circuit_breaker_tools::CircuitBreakerTools>();
}

#[test]
#[cfg(feature = "python")]
fn generate_python_stubs() {
    force_linker_to_include_ffi_modules();

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("Should have workspace root directory");

    let pyproject_path = workspace_root.join("pyproject.toml");

    assert!(
        pyproject_path.exists(),
        "pyproject.toml not found at {}",
        pyproject_path.display()
    );

    println!("Generating stubs...");
    println!("  pyproject.toml: {}", pyproject_path.display());

    let stub_info = StubInfo::from_pyproject_toml(&pyproject_path)
        .expect("Failed to load stub info from pyproject.toml");

    println!("  StubInfo loaded successfully");

    stub_info
        .generate()
        .expect("Failed to generate stubs");

    println!("  Generate completed, searching for .pyi files...");

    let recent_files = find_recent_pyi_files(&workspace_root, Duration::from_secs(30));

    if recent_files.is_empty() {
        panic!(
            "No .pyi files were generated in the last 30 seconds.\n\
             Check your pyproject.toml configuration and ensure #[gen_stub_pyclass] attributes are present."
        );
    }

    println!("✓ Found {} generated stub file(s):", recent_files.len());
    for (path, size_kb, lines) in &recent_files {
        println!("  {} ({:.1} KB, {} lines)", path.display(), size_kb, lines);
    }

    let has_valid_stub = recent_files.iter().any(|(_, _, lines)| *lines > 10);
    assert!(
        has_valid_stub,
        "All generated stubs are suspiciously small (< 10 lines)"
    );
}

fn find_recent_pyi_files(
    root: &std::path::Path,
    max_age: Duration,
) -> Vec<(PathBuf, f64, usize)> {
    let now = SystemTime::now();
    let mut results = Vec::new();

    fn walk_dir(
        dir: &std::path::Path,
        now: SystemTime,
        max_age: Duration,
        results: &mut Vec<(PathBuf, f64, usize)>,
    ) {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if !matches!(name, "target" | ".git" | "node_modules" | "__pycache__") {
                        walk_dir(&path, now, max_age, results);
                    }
                } else if path.extension().and_then(|e| e.to_str()) == Some("pyi") {
                    if let Ok(metadata) = entry.metadata() {
                        if let Ok(modified) = metadata.modified() {
                            if let Ok(age) = now.duration_since(modified) {
                                if age < max_age {
                                    let size_kb = metadata.len() as f64 / 1024.0;
                                    let lines = if let Ok(content) = std::fs::read_to_string(&path) {
                                        content.lines().count()
                                    } else {
                                        0
                                    };
                                    results.push((path, size_kb, lines));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    walk_dir(root, now, max_age, &mut results);
    results
}
