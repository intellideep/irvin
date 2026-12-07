//! LSP reaper for cleaning up orphaned language server processes.
//!
//! Tracks LSP process IDs in a workspace-local lock file and terminates any
//! zombies that survived a previous unclean shutdown. Each newly spawned LSP
//! process registers its PID here, and the reaper cleans up stale entries on
//! the next startup by sending SIGTERM on Unix or `taskkill` on Windows.
//!
//! The reaper is deliberately conservative: it only sends termination signals
//! to processes that are still alive according to the OS, and clears the PID
//! file after every cleanup pass so subsequent startups begin with a clean
//! slate.

use fs2::FileExt;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use tracing::{debug, info, warn};

#[cfg(unix)]
use nix::sys::signal::{kill, Signal};
#[cfg(unix)]
use nix::unistd::Pid;

/// Tracks and cleans up orphaned LSP processes across Irvin sessions.
#[derive(Debug, Clone)]
pub struct LspReaper {
    pid_file: PathBuf,
}

impl LspReaper {
    /// Creates a new reaper scoped to the given workspace.
    ///
    /// Ensures the `.irvin` directory exists so the PID file can be written
    /// later when LSP processes are spawned.
    pub fn new(workspace_path: &Path) -> Self {
        let irvin_dir = workspace_path.join(".irvin");
        let _ = std::fs::create_dir_all(&irvin_dir);
        Self {
            pid_file: irvin_dir.join(".lsp_pids.lock"),
        }
    }

    /// Terminates any orphaned LSP processes left over from previous sessions.
    ///
    /// Reads the PID file, probes each recorded PID to determine whether it
    /// is still alive, and sends a termination signal to any living
    /// processes. The PID file is removed after cleanup so the next session
    /// starts with a blank slate.
    pub fn reap_orphans(&self) {
        if !self.pid_file.exists() {
            debug!("No PID file at {:?}, nothing to reap", self.pid_file);
            return;
        }

        let file = match File::open(&self.pid_file) {
            Ok(f) => f,
            Err(e) => {
                warn!(
                    path = %self.pid_file.display(),
                    error = %e,
                    "Failed to open PID file for reaping"
                );
                return;
            }
        };

        if file.try_lock_shared().is_err() {
            debug!("Another Irvin instance holds the PID file lock, skipping zombie cleanup");
            return;
        }

        let pids = Self::read_pids_from_file(&file);
        drop(file);

        let mut cleaned_count = 0u32;
        for pid in &pids {
            if Self::terminate_if_alive(*pid) {
                cleaned_count += 1;
            }
        }

        let _ = std::fs::remove_file(&self.pid_file);

        if cleaned_count > 0 {
            info!(
                count = cleaned_count,
                "Cleaned up orphaned LSP processes"
            );
        } else {
            debug!("No orphaned LSP processes found");
        }
    }

    /// Registers a PID for a newly spawned LSP process.
    ///
    /// Acquires an exclusive lock on the PID file so concurrent spawns from
    /// multiple threads do not corrupt the file contents.
    pub fn register_pid(&self, pid: u32) {
        let mut file = match OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.pid_file)
        {
            Ok(f) => f,
            Err(e) => {
                warn!(
                    path = %self.pid_file.display(),
                    error = %e,
                    "Failed to open PID file for writing"
                );
                return;
            }
        };

        if let Err(e) = file.lock_exclusive() {
            warn!(error = %e, "Failed to acquire exclusive lock on PID file");
            return;
        }

        if let Err(e) = writeln!(file, "{}", pid) {
            warn!(pid = pid, error = %e, "Failed to write PID to file");
        }

        let _ = file.unlock();
        debug!(pid = pid, "Registered LSP PID");
    }

    /// Removes a specific PID from the PID file after a graceful shutdown.
    ///
    /// Reads all recorded PIDs, filters out the one being unregistered, and
    /// rewrites the file. If the PID was the only entry, the file is
    /// removed entirely.
    pub fn unregister_pid(&self, pid: u32) {
        if !self.pid_file.exists() {
            return;
        }

        let file = match File::open(&self.pid_file) {
            Ok(f) => f,
            Err(e) => {
                warn!(
                    pid = pid,
                    error = %e,
                    "Failed to open PID file for unregistration"
                );
                return;
            }
        };

        let remaining: Vec<String> = BufReader::new(&file)
            .lines()
            .filter_map(|line| line.ok())
            .filter(|line| line.trim() != pid.to_string())
            .collect();
        drop(file);

        if remaining.is_empty() {
            let _ = std::fs::remove_file(&self.pid_file);
            debug!(pid = pid, "PID unregistered, PID file removed (empty)");
            return;
        }

        match File::create(&self.pid_file) {
            Ok(mut file) => {
                for line in &remaining {
                    let _ = writeln!(file, "{}", line);
                }
                debug!(pid = pid, "PID unregistered from PID file");
            }
            Err(e) => {
                warn!(
                    pid = pid,
                    error = %e,
                    "Failed to rewrite PID file after unregistration"
                );
            }
        }
    }

    fn read_pids_from_file(file: &File) -> Vec<u32> {
        BufReader::new(file)
            .lines()
            .filter_map(|line| line.ok())
            .filter_map(|line| line.trim().parse::<u32>().ok())
            .collect()
    }

    /// Returns true if the process was alive and a termination signal was sent.
    #[cfg(unix)]
    fn terminate_if_alive(pid: u32) -> bool {
        let nix_pid = Pid::from_raw(pid as i32);
        if kill(nix_pid, None).is_err() {
            return false;
        }
        warn!(pid = pid, "Detected zombie LSP process, sending SIGTERM");
        let _ = kill(nix_pid, Signal::SIGTERM);
        true
    }

    /// Returns true if the process was alive and a termination signal was sent.
    #[cfg(not(unix))]
    fn terminate_if_alive(pid: u32) -> bool {
        use std::process::Command;

        let output = match Command::new("tasklist")
            .arg("/NH")
            .arg("/FI")
            .arg(format!("PID eq {}", pid))
            .output()
        {
            Ok(out) => out,
            Err(e) => {
                debug!(pid = pid, error = %e, "Failed to query process via tasklist");
                return false;
            }
        };

        let stdout = String::from_utf8_lossy(&output.stdout);
        let pid_str = pid.to_string();
        if !stdout.contains(&pid_str) {
            return false;
        }

        warn!(pid = pid, "Detected zombie LSP process, sending taskkill");
        let _ = Command::new("taskkill")
            .arg("/F")
            .arg("/PID")
            .arg(pid_str)
            .output();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tempfile::TempDir;

    fn make_reaper() -> (LspReaper, TempDir) {
        let tmp = TempDir::new().unwrap();
        let reaper = LspReaper::new(tmp.path());
        (reaper, tmp)
    }

    #[test]
    fn new_creates_irvin_directory() {
        let tmp = TempDir::new().unwrap();
        let reaper = LspReaper::new(tmp.path());

        assert!(tmp.path().join(".irvin").is_dir());
        assert!(!reaper.pid_file.exists());
    }

    #[test]
    fn pid_file_path_is_under_irvin_dir() {
        let tmp = TempDir::new().unwrap();
        let reaper = LspReaper::new(tmp.path());

        assert!(reaper.pid_file.starts_with(tmp.path().join(".irvin")));
        assert_eq!(
            reaper.pid_file.file_name().unwrap().to_str().unwrap(),
            ".lsp_pids.lock"
        );
    }

    #[test]
    fn reap_orphans_does_not_panic_on_missing_file() {
        let (reaper, _tmp) = make_reaper();
        assert!(!reaper.pid_file.exists());
        reaper.reap_orphans();
    }

    #[test]
    fn register_pid_creates_file_and_appends() {
        let (reaper, _tmp) = make_reaper();

        reaper.register_pid(1234);
        reaper.register_pid(5678);

        assert!(reaper.pid_file.exists());

        let file = File::open(&reaper.pid_file).unwrap();
        let pids = LspReaper::read_pids_from_file(&file);
        assert_eq!(pids, vec![1234, 5678]);
    }

    #[test]
    fn register_pid_is_idempotent_across_calls() {
        let (reaper, _tmp) = make_reaper();

        for _ in 0..5 {
            reaper.register_pid(9999);
        }

        let file = File::open(&reaper.pid_file).unwrap();
        let pids = LspReaper::read_pids_from_file(&file);
        assert_eq!(pids.len(), 5);
        assert!(pids.iter().all(|&p| p == 9999));
    }

    #[test]
    fn unregister_pid_removes_specific_entry() {
        let (reaper, _tmp) = make_reaper();

        reaper.register_pid(100);
        reaper.register_pid(200);
        reaper.register_pid(300);

        reaper.unregister_pid(200);

        let file = File::open(&reaper.pid_file).unwrap();
        let pids = LspReaper::read_pids_from_file(&file);
        assert_eq!(pids, vec![100, 300]);
    }

    #[test]
    fn unregister_last_pid_removes_file() {
        let (reaper, _tmp) = make_reaper();

        reaper.register_pid(42);
        assert!(reaper.pid_file.exists());

        reaper.unregister_pid(42);
        assert!(!reaper.pid_file.exists());
    }

    #[test]
    fn unregister_nonexistent_pid_is_noop() {
        let (reaper, _tmp) = make_reaper();

        reaper.register_pid(100);
        reaper.register_pid(200);

        reaper.unregister_pid(999);

        let file = File::open(&reaper.pid_file).unwrap();
        let pids = LspReaper::read_pids_from_file(&file);
        assert_eq!(pids, vec![100, 200]);
    }

    #[test]
    fn unregister_pid_on_missing_file_is_noop() {
        let (reaper, _tmp) = make_reaper();
        assert!(!reaper.pid_file.exists());

        reaper.unregister_pid(12345);
        assert!(!reaper.pid_file.exists());
    }

    #[test]
    fn reap_orphans_clears_pid_file() {
        let (reaper, _tmp) = make_reaper();

        reaper.register_pid(99999);
        assert!(reaper.pid_file.exists());

        reaper.reap_orphans();
        assert!(!reaper.pid_file.exists());
    }

    #[test]
    fn reap_orphans_ignores_malformed_lines() {
        let (reaper, _tmp) = make_reaper();

        reaper.register_pid(100);
        {
            let mut file = OpenOptions::new()
                .append(true)
                .open(&reaper.pid_file)
                .unwrap();
            writeln!(file, "not_a_number").unwrap();
            writeln!(file, "").unwrap();
            writeln!(file, "   ").unwrap();
        }
        reaper.register_pid(200);

        reaper.reap_orphans();
        assert!(!reaper.pid_file.exists());
    }

    #[test]
    fn read_pids_from_file_handles_empty_file() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("pids.lock");
        File::create(&path).unwrap();

        let file = File::open(&path).unwrap();
        let pids = LspReaper::read_pids_from_file(&file);
        assert!(pids.is_empty());
    }

    #[test]
    fn read_pids_from_file_skips_invalid_entries() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("pids.lock");
        {
            let mut f = File::create(&path).unwrap();
            writeln!(f, "100").unwrap();
            writeln!(f, "abc").unwrap();
            writeln!(f, "200").unwrap();
            writeln!(f, "").unwrap();
            writeln!(f, "300").unwrap();
        }

        let file = File::open(&path).unwrap();
        let pids = LspReaper::read_pids_from_file(&file);
        assert_eq!(pids, vec![100, 200, 300]);
    }

    #[test]
    fn concurrent_register_calls_produce_consistent_file() {
        use std::thread;

        let (reaper, _tmp) = make_reaper();
        let reaper = Arc::new(reaper);

        let mut handles = Vec::new();
        for i in 0..20u32 {
            let r = Arc::clone(&reaper);
            handles.push(thread::spawn(move || {
                r.register_pid(1000 + i);
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        let file = File::open(&reaper.pid_file).unwrap();
        let mut pids = LspReaper::read_pids_from_file(&file);
        pids.sort();

        let expected: Vec<u32> = (1000..1020).collect();
        assert_eq!(pids, expected);
    }

    #[test]
    fn unregister_preserves_order_of_remaining_pids() {
        let (reaper, _tmp) = make_reaper();

        for i in 1..=5 {
            reaper.register_pid(i * 100);
        }

        reaper.unregister_pid(300);

        let file = File::open(&reaper.pid_file).unwrap();
        let pids = LspReaper::read_pids_from_file(&file);
        assert_eq!(pids, vec![100, 200, 400, 500]);
    }
}

#[cfg(test)]
mod production_tests {
    use super::*;
    use std::fs;
    use std::io::Write;
    use std::sync::Arc;

    #[test]
    fn prod_reaper_creates_irvin_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let _reaper = LspReaper::new(tmp.path());
        assert!(tmp.path().join(".irvin").exists());
        assert!(tmp.path().join(".irvin").is_dir());
    }

    #[test]
    fn prod_reaper_register_pid_creates_file() {
        let tmp = tempfile::tempdir().unwrap();
        let reaper = LspReaper::new(tmp.path());

        reaper.register_pid(12345);

        let pid_file = tmp.path().join(".irvin/.lsp_pids.lock");
        assert!(pid_file.exists());
        let contents = fs::read_to_string(&pid_file).unwrap();
        assert!(contents.contains("12345"));
    }

    #[test]
    fn prod_reaper_register_multiple_pids_appends() {
        let tmp = tempfile::tempdir().unwrap();
        let reaper = LspReaper::new(tmp.path());

        reaper.register_pid(111);
        reaper.register_pid(222);
        reaper.register_pid(333);

        let pid_file = tmp.path().join(".irvin/.lsp_pids.lock");
        let contents = fs::read_to_string(&pid_file).unwrap();
        assert!(contents.contains("111"));
        assert!(contents.contains("222"));
        assert!(contents.contains("333"));
    }

    #[test]
    fn prod_reaper_unregister_pid_removes_entry() {
        let tmp = tempfile::tempdir().unwrap();
        let reaper = LspReaper::new(tmp.path());

        reaper.register_pid(100);
        reaper.register_pid(200);
        reaper.register_pid(300);

        reaper.unregister_pid(200);

        let pid_file = tmp.path().join(".irvin/.lsp_pids.lock");
        let contents = fs::read_to_string(&pid_file).unwrap();
        assert!(contents.contains("100"));
        assert!(!contents.contains("200"));
        assert!(contents.contains("300"));
    }

    #[test]
    fn prod_reaper_unregister_last_pid_removes_file() {
        let tmp = tempfile::tempdir().unwrap();
        let reaper = LspReaper::new(tmp.path());

        reaper.register_pid(42);
        reaper.unregister_pid(42);

        let pid_file = tmp.path().join(".irvin/.lsp_pids.lock");
        assert!(!pid_file.exists(), "El archivo debe eliminarse cuando queda vacío");
    }

    #[test]
    fn prod_reaper_unregister_nonexistent_is_noop() {
        let tmp = tempfile::tempdir().unwrap();
        let reaper = LspReaper::new(tmp.path());
        reaper.unregister_pid(9999);
    }

    #[test]
    fn prod_reaper_reap_orphans_without_file_is_noop() {
        let tmp = tempfile::tempdir().unwrap();
        let reaper = LspReaper::new(tmp.path());
        reaper.reap_orphans();
    }

    #[test]
    fn prod_reaper_reap_orphans_clears_file_after() {
        let tmp = tempfile::tempdir().unwrap();
        let reaper = LspReaper::new(tmp.path());
        let pid_file = tmp.path().join(".irvin/.lsp_pids.lock");
        {
            let mut f = fs::File::create(&pid_file).unwrap();
            writeln!(f, "4294967").unwrap();
            writeln!(f, "4294968").unwrap();
        }

        reaper.reap_orphans();

        assert!(!pid_file.exists(), "PID file should be removed after reap");
    }

    #[test]
    fn prod_reaper_read_pids_filters_garbage() {
        let tmp = tempfile::tempdir().unwrap();
        let pid_file = tmp.path().join("test_pids");
        {
            let mut f = fs::File::create(&pid_file).unwrap();
            writeln!(f, "123").unwrap();
            writeln!(f, "not_a_number").unwrap();
            writeln!(f, "456").unwrap();
            writeln!(f, "").unwrap();
            writeln!(f, "  789  ").unwrap();
        }

        let file = fs::File::open(&pid_file).unwrap();
        let pids = LspReaper::read_pids_from_file(&file);

        assert!(pids.contains(&123));
        assert!(pids.contains(&456));
        assert!(pids.contains(&789));
        assert_eq!(pids.len(), 3, "Debe ignorar líneas inválidas");
    }

    #[test]
    fn prod_reaper_concurrent_register_does_not_corrupt() {
        let tmp = tempfile::tempdir().unwrap();
        let reaper = Arc::new(LspReaper::new(tmp.path()));

        let handles: Vec<_> = (0..10)
            .map(|i| {
                let r = Arc::clone(&reaper);
                std::thread::spawn(move || {
                    for j in 0..10 {
                        r.register_pid(i * 1000 + j);
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }

        let pid_file = tmp.path().join(".irvin/.lsp_pids.lock");
        let contents = fs::read_to_string(&pid_file).unwrap();
        let lines: Vec<_> = contents
            .lines()
            .filter(|l| !l.trim().is_empty())
            .collect();

        assert_eq!(
            lines.len(),
            100,
            "Todos los PIDs deben escribirse sin corrupción: got {} lines",
            lines.len()
        );
    }

    #[test]
    fn prod_reaper_terminate_if_alive_with_dead_pid() {
        let was_terminated = LspReaper::terminate_if_alive(4_294_967_200);
        assert!(
            !was_terminated,
            "No debe intentar matar un PID inexistente"
        );
    }
}
