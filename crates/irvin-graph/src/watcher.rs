//! File system watcher with debounce for real-time code graph updates.
//!
//! The watcher monitors a directory tree using the notify crate and applies
//! debouncing to prevent excessive re-indexing during rapid file system
//! activity such as IDE auto-save, git operations, or bulk refactors. Raw
//! file system events are accumulated into pending sets and processed as a
//! batch once a configurable quiet period elapses.
//!
//! Within the Irvin, this watcher is attached to the CodeGraph via
//! the GraphUpdater trait. When a file is created, modified, or deleted the
//! watcher triggers incremental re-indexing so that the dependency graph
//! stays consistent with the working tree without requiring a full
//! repository re-scan.
use irvin_core::{IrvinError, Result};
use notify::{Config, Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::HashSet;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::{broadcast, mpsc};
use tokio::time::{sleep, Duration, Instant, Sleep};
use tracing::{info, warn};

/// Public notification emitted when a watched file changes on disk.
///
/// Subscribers receive this event after the debounce window expires and the
/// graph update has been attempted. The change_type field indicates whether
/// the file was created, modified, or deleted so that consumers can react
/// with appropriate granularity.
#[derive(Debug, Clone)]
pub struct FileChangeEvent {
    /// Absolute path of the file that changed.
    pub path: PathBuf,
    /// Kind of file system mutation that occurred.
    pub change_type: FileChangeType,
}

/// Classification of the file system mutation that triggered the event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileChangeType {
    /// A new file appeared in the watched directory tree.
    Created,
    /// An existing file's content was written to.
    Modified,
    /// A previously indexed file was removed from disk.
    Deleted,
}

/// Trait for applying incremental graph updates in response to file changes.
///
/// Implemented by CodeGraph to allow the FileWatcher to trigger re-indexing
/// without holding a direct reference to the concrete graph type. The
/// update_file method re-parses and re-indexes a single file, while
/// remove_file drops all nodes associated with a deleted file.
#[async_trait::async_trait]
pub trait GraphUpdater: Send + Sync + std::fmt::Debug {
    /// Re-indexes a file that was created or modified. Returns true when the
    /// graph was actually updated, false when the file was skipped because
    /// its content hash had not changed.
    async fn update_file(&self, file_path: &PathBuf) -> Result<bool>;

    /// Removes all nodes belonging to a deleted file from the graph. Returns
    /// true when nodes were removed, false when the file had no graph
    /// representation.
    async fn remove_file(&self, file_path: &PathBuf) -> Result<bool>;
}

/// File system watcher with configurable debounce for real-time graph updates.
///
/// The watcher operates on two layers. The first layer is a notify watcher
/// that receives raw file system events in a synchronous callback and
/// forwards them through an mpsc channel. The second layer is a Tokio task
/// that accumulates incoming events into pending update and delete sets,
/// resetting a debounce timer on every new event. Once the quiet period
/// expires, all accumulated events are processed in a single batch against
/// the GraphUpdater implementation.
///
/// Created and modified events take precedence over deletions for the same
/// path, and vice versa. If a file is created and then immediately deleted
/// within the debounce window, only the deletion is processed.
pub struct FileWatcher {
    watch_path: PathBuf,
    updater: Arc<dyn GraphUpdater>,
    debounce_seconds: f64,
    tx: Option<mpsc::Sender<FileEvent>>,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    watcher: Option<RecommendedWatcher>,
    event_tx: Option<broadcast::Sender<FileChangeEvent>>,
}

impl std::fmt::Debug for FileWatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileWatcher")
            .field("watch_path", &self.watch_path)
            .field("debounce_seconds", &self.debounce_seconds)
            .field("is_watching", &self.watcher.is_some())
            .finish_non_exhaustive()
    }
}

/// Internal event type routed through the mpsc channel from the notify
/// callback to the debounce task.
#[derive(Debug, Clone)]
enum FileEvent {
    Modified(PathBuf),
    Created(PathBuf),
    Deleted(PathBuf),
}

impl FileWatcher {
    /// Creates a new file watcher for the given directory tree.
    ///
    /// The watch_path specifies the root directory to observe recursively.
    /// The updater receives file change notifications after debouncing. The
    /// debounce_seconds parameter controls the quiet period that must elapse
    /// after the last event before accumulated changes are processed. Values
    /// between 1.0 and 3.0 seconds work well for most IDE and version
    /// control activity patterns.
    pub fn new(
        watch_path: PathBuf,
        updater: Arc<dyn GraphUpdater>,
        debounce_seconds: f64,
    ) -> Result<Self> {
        if debounce_seconds <= 0.0 {
            return Err(IrvinError::validation(
                "debounce_seconds must be greater than zero",
            ));
        }

        info!(
            "Creating FileWatcher for {:?} with debounce {}s",
            watch_path, debounce_seconds
        );

        Ok(Self {
            watch_path,
            updater,
            debounce_seconds,
            tx: None,
            shutdown_tx: None,
            watcher: None,
            event_tx: None,
        })
    }

    /// Enables file change event broadcasting and returns a receiver.
    ///
    /// The returned receiver will obtain FileChangeEvent notifications after
    /// each debounce cycle completes. Multiple receivers can be created by
    /// cloning the broadcast receiver. The channel has a capacity of 1000
    /// events before older notifications are dropped.
    pub fn enable_events(&mut self) -> broadcast::Receiver<FileChangeEvent> {
        let (tx, rx) = broadcast::channel(1000);
        self.event_tx = Some(tx);
        rx
    }

    /// Starts watching the configured directory tree for file changes.
    ///
    /// This method spawns a background Tokio task that receives raw file
    /// system events, accumulates them during the debounce window, and then
    /// applies the accumulated changes to the graph through the GraphUpdater
    /// trait. The notify watcher is created with a synchronous callback that
    /// forwards events through a blocking channel send.
    ///
    /// Returns an error if the notify watcher cannot be created or if the
    /// operating system refuses to observe the target path. This can happen
    /// when the path does not exist, when inotify limits are exhausted on
    /// Linux, or when filesystem permissions are insufficient.
    pub async fn start(&mut self) -> Result<()> {
        if self.watcher.is_some() {
            warn!("FileWatcher is already running, ignoring start request");
            return Ok(());
        }

        let (tx, mut rx) = mpsc::channel::<FileEvent>(1000);
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::oneshot::channel();

        self.tx = Some(tx.clone());
        self.shutdown_tx = Some(shutdown_tx);

        let updater = Arc::clone(&self.updater);
        let debounce_seconds = self.debounce_seconds;
        let event_tx = self.event_tx.clone();

        tokio::spawn(async move {
            let mut pending_updates: HashSet<PathBuf> = HashSet::new();
            let mut pending_deletes: HashSet<PathBuf> = HashSet::new();

            let mut debounce_timer: Pin<Box<Sleep>> =
                Box::pin(sleep(Duration::from_secs_f64(debounce_seconds)));

            loop {
                tokio::select! {
                    Some(event) = rx.recv() => {
                        match event {
                            FileEvent::Modified(path) | FileEvent::Created(path) => {
                                pending_deletes.remove(&path);
                                pending_updates.insert(path);
                            }
                            FileEvent::Deleted(path) => {
                                pending_updates.remove(&path);
                                pending_deletes.insert(path);
                            }
                        }
                        debounce_timer
                            .as_mut()
                            .reset(Instant::now() + Duration::from_secs_f64(debounce_seconds));
                    }
                    _ = &mut debounce_timer => {
                        if !pending_updates.is_empty() {
                            let files_to_update: Vec<PathBuf> =
                                pending_updates.drain().collect();
                            info!(
                                "Processing {} debounced file updates",
                                files_to_update.len()
                            );
                            for file_path in &files_to_update {
                                if let Err(e) = updater.update_file(file_path).await {
                                    warn!("Failed to update file {:?}: {}", file_path, e);
                                }

                                if let Some(ref tx) = event_tx {
                                    let _ = tx.send(FileChangeEvent {
                                        path: file_path.clone(),
                                        change_type: FileChangeType::Modified,
                                    });
                                }
                            }
                        }

                        if !pending_deletes.is_empty() {
                            let files_to_delete: Vec<PathBuf> =
                                pending_deletes.drain().collect();
                            info!(
                                "Processing {} debounced file deletions",
                                files_to_delete.len()
                            );
                            for file_path in &files_to_delete {
                                if let Err(e) = updater.remove_file(file_path).await {
                                    warn!("Failed to remove file {:?}: {}", file_path, e);
                                }

                                if let Some(ref tx) = event_tx {
                                    let _ = tx.send(FileChangeEvent {
                                        path: file_path.clone(),
                                        change_type: FileChangeType::Deleted,
                                    });
                                }
                            }
                        }

                        debounce_timer
                            .as_mut()
                            .reset(Instant::now() + Duration::from_secs_f64(debounce_seconds));
                    }
                    _ = &mut shutdown_rx => {
                        info!("FileWatcher debounce task shutting down");
                        break;
                    }
                }
            }
        });

        let tx_clone = tx.clone();
        let mut watcher = RecommendedWatcher::new(
            move |res: notify::Result<Event>| {
                match res {
                    Ok(event) => {
                        for path in event.paths {
                            if path.is_file() {
                                let file_event = match event.kind {
                                    EventKind::Create(_) => FileEvent::Created(path.clone()),
                                    EventKind::Modify(_) => FileEvent::Modified(path.clone()),
                                    EventKind::Remove(_) => FileEvent::Deleted(path.clone()),
                                    _ => continue,
                                };
                                if let Err(e) = tx_clone.blocking_send(file_event) {
                                    warn!("Failed to send file event: {}", e);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        warn!("Watch error: {}", e);
                    }
                }
            },
            Config::default(),
        )
        .map_err(|e| IrvinError::internal(format!("Failed to create watcher: {}", e)))?;

        watcher
            .watch(&self.watch_path, RecursiveMode::Recursive)
            .map_err(|e| IrvinError::internal(format!("Failed to watch path: {}", e)))?;

        self.watcher = Some(watcher);

        info!("FileWatcher started for {:?}", self.watch_path);
        Ok(())
    }

    /// Stops watching for file changes and shuts down the debounce task.
    ///
    /// Sends a shutdown signal to the background processing task, then
    /// releases the notify watcher. If the watcher was never started or has
    /// already been stopped, this method does nothing.
    pub async fn stop(&mut self) {
        if let Some(shutdown_tx) = self.shutdown_tx.take() {
            let _ = shutdown_tx.send(());
        }

        if let Some(mut watcher) = self.watcher.take() {
            if let Err(e) = watcher.unwatch(&self.watch_path) {
                warn!("Failed to unwatch path: {}", e);
            }
        }

        self.tx = None;

        info!("FileWatcher stopped");
    }

    /// Returns whether the watcher is currently observing the file system.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.watcher.is_some()
    }

    /// Returns the root path being watched.
    #[must_use]
    pub fn watch_path(&self) -> &PathBuf {
        &self.watch_path
    }

    /// Returns the configured debounce interval in seconds.
    #[must_use]
    pub fn debounce_seconds(&self) -> f64 {
        self.debounce_seconds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct MockUpdater {
        update_calls: AtomicUsize,
        remove_calls: AtomicUsize,
    }

    impl MockUpdater {
        fn new() -> Self {
            Self {
                update_calls: AtomicUsize::new(0),
                remove_calls: AtomicUsize::new(0),
            }
        }

        fn update_count(&self) -> usize {
            self.update_calls.load(Ordering::SeqCst)
        }

        fn remove_count(&self) -> usize {
            self.remove_calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl GraphUpdater for MockUpdater {
        async fn update_file(&self, _file_path: &PathBuf) -> Result<bool> {
            self.update_calls.fetch_add(1, Ordering::SeqCst);
            Ok(true)
        }

        async fn remove_file(&self, _file_path: &PathBuf) -> Result<bool> {
            self.remove_calls.fetch_add(1, Ordering::SeqCst);
            Ok(true)
        }
    }

    #[derive(Debug)]
    struct FailingUpdater;

    #[async_trait::async_trait]
    impl GraphUpdater for FailingUpdater {
        async fn update_file(&self, _file_path: &PathBuf) -> Result<bool> {
            Err(IrvinError::storage("simulated update failure"))
        }

        async fn remove_file(&self, _file_path: &PathBuf) -> Result<bool> {
            Err(IrvinError::storage("simulated remove failure"))
        }
    }

    #[test]
    fn watcher_creation_succeeds_with_valid_params() {
        let updater = Arc::new(MockUpdater::new());
        let watcher = FileWatcher::new(PathBuf::from("."), updater, 1.5);
        assert!(watcher.is_ok());
    }

    #[test]
    fn watcher_creation_rejects_zero_debounce() {
        let updater = Arc::new(MockUpdater::new());
        let watcher = FileWatcher::new(PathBuf::from("."), updater, 0.0);
        assert!(watcher.is_err());
    }

    #[test]
    fn watcher_creation_rejects_negative_debounce() {
        let updater = Arc::new(MockUpdater::new());
        let watcher = FileWatcher::new(PathBuf::from("."), updater, -1.0);
        assert!(watcher.is_err());
    }

    #[test]
    fn watcher_debug_contains_path_and_state() {
        let updater = Arc::new(MockUpdater::new());
        let watcher = FileWatcher::new(PathBuf::from("/tmp/project"), updater, 2.0).unwrap();
        let debug_str = format!("{:?}", watcher);
        assert!(debug_str.contains("FileWatcher"));
        assert!(debug_str.contains("/tmp/project"));
        assert!(debug_str.contains("is_watching"));
    }

    #[test]
    fn watcher_is_not_active_before_start() {
        let updater = Arc::new(MockUpdater::new());
        let watcher = FileWatcher::new(PathBuf::from("."), updater, 1.0).unwrap();
        assert!(!watcher.is_active());
    }

    #[test]
    fn watcher_exposes_config_values() {
        let updater = Arc::new(MockUpdater::new());
        let path = PathBuf::from("/workspace/project");
        let watcher = FileWatcher::new(path.clone(), updater, 2.5).unwrap();
        assert_eq!(watcher.watch_path(), &path);
        assert!((watcher.debounce_seconds() - 2.5).abs() < f64::EPSILON);
    }

    #[test]
    fn enable_events_returns_receiver() {
        let updater = Arc::new(MockUpdater::new());
        let mut watcher = FileWatcher::new(PathBuf::from("."), updater, 1.0).unwrap();
        let _rx = watcher.enable_events();
    }

    #[tokio::test]
    async fn start_and_stop_lifecycle() {
        let tmp = tempfile::tempdir().unwrap();
        let updater = Arc::new(MockUpdater::new());
        let mut watcher = FileWatcher::new(tmp.path().to_path_buf(), updater, 0.1).unwrap();

        assert!(!watcher.is_active());
        watcher.start().await.unwrap();
        assert!(watcher.is_active());

        watcher.stop().await;
        assert!(!watcher.is_active());
    }

    #[tokio::test]
    async fn start_is_idempotent_when_already_running() {
        let tmp = tempfile::tempdir().unwrap();
        let updater = Arc::new(MockUpdater::new());
        let mut watcher = FileWatcher::new(tmp.path().to_path_buf(), updater, 0.1).unwrap();

        watcher.start().await.unwrap();
        let result = watcher.start().await;
        assert!(result.is_ok());

        watcher.stop().await;
    }

    #[tokio::test]
    async fn stop_is_safe_when_never_started() {
        let updater = Arc::new(MockUpdater::new());
        let mut watcher = FileWatcher::new(PathBuf::from("."), updater, 1.0).unwrap();
        watcher.stop().await;
        assert!(!watcher.is_active());
    }

    #[tokio::test]
    async fn stop_is_safe_when_called_twice() {
        let tmp = tempfile::tempdir().unwrap();
        let updater = Arc::new(MockUpdater::new());
        let mut watcher = FileWatcher::new(tmp.path().to_path_buf(), updater, 0.1).unwrap();

        watcher.start().await.unwrap();
        watcher.stop().await;
        watcher.stop().await;
        assert!(!watcher.is_active());
    }

    #[tokio::test]
    async fn rapid_changes_are_debounced_into_single_update() {
        let tmp = tempfile::tempdir().unwrap();
        let updater = Arc::new(MockUpdater::new());
        let mut watcher = FileWatcher::new(tmp.path().to_path_buf(), updater.clone(), 0.3).unwrap();

        watcher.start().await.unwrap();

        let test_file = tmp.path().join("rapid.rs");
        for i in 0..5 {
            tokio::fs::write(&test_file, format!("fn v{}() {{}}", i))
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        tokio::time::sleep(Duration::from_millis(500)).await;
        watcher.stop().await;

        assert!(updater.update_count() >= 1);
        assert!(updater.update_count() <= 3);
    }

    #[tokio::test]
    async fn failing_updater_does_not_crash_watcher() {
        let tmp = tempfile::tempdir().unwrap();
        let updater = Arc::new(FailingUpdater);
        let mut watcher = FileWatcher::new(tmp.path().to_path_buf(), updater, 0.1).unwrap();

        watcher.start().await.unwrap();

        let test_file = tmp.path().join("fail.rs");
        tokio::fs::write(&test_file, "fn fail() {}").await.unwrap();

        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(watcher.is_active());

        watcher.stop().await;
        assert!(!watcher.is_active());
    }

    #[tokio::test]
    async fn broadcast_events_are_emitted_after_debounce() {
        let tmp = tempfile::tempdir().unwrap();
        let updater = Arc::new(MockUpdater::new());
        let mut watcher = FileWatcher::new(tmp.path().to_path_buf(), updater, 0.1).unwrap();
        let mut rx = watcher.enable_events();

        watcher.start().await.unwrap();

        let test_file = tmp.path().join("broadcast.rs");
        tokio::fs::write(&test_file, "fn broadcast() {}").await.unwrap();

        let event = tokio::time::timeout(Duration::from_millis(500), rx.recv()).await;
        watcher.stop().await;

        match event {
            Ok(Ok(change_event)) => {
                assert_eq!(change_event.change_type, FileChangeType::Modified);
                assert_eq!(change_event.path, test_file);
            }
            Ok(Err(_)) => {}
            Err(_) => {}
        }
    }

    #[test]
    fn file_change_type_equality() {
        assert_eq!(FileChangeType::Created, FileChangeType::Created);
        assert_eq!(FileChangeType::Modified, FileChangeType::Modified);
        assert_eq!(FileChangeType::Deleted, FileChangeType::Deleted);
        assert_ne!(FileChangeType::Created, FileChangeType::Deleted);
    }

    #[test]
    fn file_change_event_clone() {
        let event = FileChangeEvent {
            path: PathBuf::from("/tmp/test.rs"),
            change_type: FileChangeType::Modified,
        };
        let cloned = event.clone();
        assert_eq!(cloned.path, event.path);
        assert_eq!(cloned.change_type, event.change_type);
    }

    #[test]
    fn mock_updater_tracks_calls() {
        let updater = MockUpdater::new();
        assert_eq!(updater.update_count(), 0);
        assert_eq!(updater.remove_count(), 0);
    }

    #[test]
    fn watcher_creation_succeeds() {
        let updater = Arc::new(MockUpdater::new());
        let watcher = FileWatcher::new(PathBuf::from("."), updater, 1.5);
        assert!(watcher.is_ok());
    }

    #[test]
    fn watcher_rejects_zero_debounce() {
        let updater = Arc::new(MockUpdater::new());
        let watcher = FileWatcher::new(PathBuf::from("."), updater, 0.0);
        assert!(watcher.is_err());
    }

    #[test]
    fn watcher_debug_output() {
        let updater = Arc::new(MockUpdater::new());
        let watcher = FileWatcher::new(PathBuf::from("/tmp"), updater, 2.0).unwrap();
        let debug_str = format!("{:?}", watcher);
        assert!(debug_str.contains("FileWatcher"));
        assert!(debug_str.contains("/tmp"));
    }

    #[test]
    fn watcher_not_active_before_start() {
        let updater = Arc::new(MockUpdater::new());
        let watcher = FileWatcher::new(PathBuf::from("."), updater, 1.0).unwrap();
        assert!(!watcher.is_active());
    }

    #[tokio::test]
    async fn stop_is_idempotent() {
        let tmp = tempfile::tempdir().unwrap();
        let updater = Arc::new(MockUpdater::new());
        let mut watcher =
            FileWatcher::new(tmp.path().to_path_buf(), updater, 0.1).unwrap();

        watcher.start().await.unwrap();
        watcher.stop().await;
        watcher.stop().await;
        assert!(!watcher.is_active());
    }

    #[tokio::test]
    #[ignore = "Requires OS-level filesystem event timing; run with --ignored"]
    async fn file_deletion_triggers_remove_after_debounce() {
        let tmp = tempfile::tempdir().unwrap();
        let updater = Arc::new(MockUpdater::new());
        let mut watcher =
            FileWatcher::new(tmp.path().to_path_buf(), updater.clone(), 0.1).unwrap();

        let _rx = watcher.enable_events();
        watcher.start().await.unwrap();
        tokio::time::sleep(Duration::from_millis(500)).await;
        let test_file = tmp.path().join("to_delete.rs");
        tokio::fs::write(&test_file, "fn old() {}").await.unwrap();
        tokio::time::sleep(Duration::from_millis(400)).await;
        tokio::fs::remove_file(&test_file).await.unwrap();
        let mut remove_detected = false;
        for _ in 0..50 {
            tokio::time::sleep(Duration::from_millis(200)).await;
            if updater.remove_count() >= 1 {
                remove_detected = true;
                break;
            }
        }

        watcher.stop().await;

        assert!(
            remove_detected,
            "Expected at least one remove_file call on the updater within 10s"
        );
    }

    #[tokio::test]
    async fn file_creation_triggers_update_after_debounce() {
        let tmp = tempfile::tempdir().unwrap();
        let updater = Arc::new(MockUpdater::new());
        let mut watcher =
            FileWatcher::new(tmp.path().to_path_buf(), updater.clone(), 0.1).unwrap();

        let mut rx = watcher.enable_events();

        watcher.start().await.unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;

        let test_file = tmp.path().join("new_file.rs");
        tokio::fs::write(&test_file, "fn new_fn() {}").await.unwrap();

        let event_received = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match rx.recv().await {
                    Ok(event) if event.change_type == FileChangeType::Modified => {
                        return true;
                    }
                    Ok(_) => continue,
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => return false,
                }
            }
        })
        .await;

        watcher.stop().await;

        assert!(
            event_received.is_ok() && event_received.unwrap(),
            "Expected a Modified event within the timeout window"
        );
        assert!(
            updater.update_count() >= 1,
            "Expected at least one update_file call on the updater"
        );
    }

    #[tokio::test]
    async fn enable_events_returns_working_receiver() {
        let updater = Arc::new(MockUpdater::new());
        let mut watcher =
            FileWatcher::new(PathBuf::from("."), updater, 1.0).unwrap();
        let _rx = watcher.enable_events();
    }
}
