//! Backend-agnostic model storage operations via Apache `OpenDAL`.
//!
//! Implements download and upload for the storage cache tier using
//! `OpenDAL`'s [`Operator`] abstraction. Works identically across S3, GCS,
//! local filesystem, and in-memory backends (RSLV-01, RSLV-04, D-11).
//!
//! Downloads use an atomic temp-dir-then-rename pattern to prevent
//! serving partial files (D-12). Files stream to and from disk in
//! chunks, so multi-GB external data files are never held in memory.
//! Uploads are unconditional with non-fatal failure handling.

use std::path::{Path, PathBuf};

use futures_util::TryStreamExt;
use opendal::{ErrorKind, Operator};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::error::ResolveError;
use crate::onnx;

/// Required model files for a complete model directory.
pub(crate) const MODEL_ONNX: &str = "model.onnx";
pub(crate) const TOKENIZER_JSON: &str = "tokenizer.json";
pub(crate) const CONFIG_JSON: &str = "config.json";
/// Alternative ONNX file location used by some `HuggingFace` models.
pub(crate) const ONNX_SUBDIR_MODEL: &str = "onnx/model.onnx";

/// Storage cache subdirectory under the `HuggingFace` home directory.
/// Keeps storage-downloaded models separate from hf-hub's content-addressed
/// blob layout.
pub(crate) const STORAGE_CACHE_SUBDIR: &str = "hephaestus/storage-cache";

/// Construct a storage path from model ID and filename.
///
/// Returns `"{model_id}/{filename}"`. No prefix parameter because
/// the `OpenDAL` `Operator` root already includes the prefix (D-04,
/// Pitfall 1 from RESEARCH.md).
fn format_storage_path(model_id: &str, filename: &str) -> String {
    format!("{model_id}/{filename}")
}

/// Chunk size for streaming model files to and from storage. Above the
/// 5 MiB multipart minimum of S3 and GCS.
const CHUNK_SIZE: usize = 8 * 1024 * 1024;

/// Stream a single file from storage to `dest`, creating parent dirs.
///
/// Returns `Ok(true)` on hit, `Ok(false)` on cache miss
/// (`ErrorKind::NotFound`), or `Err` on other storage errors. The file is
/// never held in memory whole: weights can exceed 2 GB.
async fn download_file(op: &Operator, path: &str, dest: &Path) -> Result<bool, ResolveError> {
    match op.stat(path).await {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(ResolveError::Storage(format!("stat {path}: {e}"))),
    }

    let storage_err = |e: opendal::Error| ResolveError::Storage(format!("read {path}: {e}"));
    let mut stream = op
        .reader_with(path)
        .chunk(CHUNK_SIZE)
        .await
        .map_err(storage_err)?
        .into_bytes_stream(..)
        .await
        .map_err(storage_err)?;

    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let mut file = tokio::fs::File::create(dest).await?;
    while let Some(chunk) = stream
        .try_next()
        .await
        .map_err(|e| ResolveError::Storage(format!("read {path}: {e}")))?
    {
        file.write_all(&chunk).await?;
    }
    file.flush().await?;
    Ok(true)
}

/// Find the ONNX file in a model directory: `model.onnx`, then
/// `onnx/model.onnx`.
fn find_onnx(dir: &Path) -> Option<&'static str> {
    [MODEL_ONNX, ONNX_SUBDIR_MODEL]
        .into_iter()
        .find(|f| dir.join(f).is_file())
}

/// Whether a locally cached model directory has every file it needs,
/// including the external data files its ONNX file names.
async fn is_complete(dir: &Path) -> bool {
    let Some(onnx_rel) = find_onnx(dir) else {
        return false;
    };
    if !dir.join(TOKENIZER_JSON).is_file() || !dir.join(CONFIG_JSON).is_file() {
        return false;
    }
    match onnx::external_data_files(&dir.join(onnx_rel)).await {
        Ok(locations) => locations
            .iter()
            .all(|loc| dir.join(onnx::sibling_path(onnx_rel, loc)).is_file()),
        Err(_) => false,
    }
}

/// Download a model directory from storage into the local cache.
///
/// Constructs storage paths as `{model_id}/{filename}`. Streams the ONNX
/// file, `tokenizer.json`, `config.json` and every external data file
/// the ONNX file names into a temporary directory on the same filesystem
/// as `cache_dir`, then atomically renames it to the final path (D-12).
///
/// A local copy is reused only if it is complete; an incomplete one (for
/// example, from a build that skipped external data) is replaced.
///
/// Returns `Ok(Some(path))` on cache hit, `Ok(None)` on cache miss (any
/// required file not found), or `Err` on other errors.
pub(crate) async fn download_model(
    op: &Operator,
    model_id: &str,
    cache_dir: &Path,
) -> Result<Option<PathBuf>, ResolveError> {
    let final_dir = cache_dir.join(STORAGE_CACHE_SUBDIR).join(model_id);

    if final_dir.exists() {
        if is_complete(&final_dir).await {
            tracing::debug!(model_id, path = %final_dir.display(), "model already cached locally");
            return Ok(Some(final_dir));
        }
        tracing::warn!(model_id, path = %final_dir.display(), "local model cache incomplete, downloading again");
        tokio::fs::remove_dir_all(&final_dir).await?;
    }

    // Atomic download: create temp dir on same filesystem as final path (D-12).
    // On any early return the TempDir destructor removes partial files.
    let parent = final_dir.parent().unwrap_or(cache_dir);
    tokio::fs::create_dir_all(parent).await?;
    let temp_dir = tempfile::TempDir::new_in(parent)
        .map_err(|e| ResolveError::Storage(format!("failed to create temp dir: {e}")))?;
    let fetch = |filename: &str| {
        let path = format_storage_path(model_id, filename);
        let dest = temp_dir.path().join(filename);
        async move { download_file(op, &path, &dest).await }
    };

    // Check model.onnx first, then onnx/model.onnx.
    let mut onnx_rel = None;
    for candidate in [MODEL_ONNX, ONNX_SUBDIR_MODEL] {
        if fetch(candidate).await? {
            onnx_rel = Some(candidate);
            break;
        }
    }
    let Some(onnx_rel) = onnx_rel else {
        return Ok(None);
    };

    for filename in [TOKENIZER_JSON, CONFIG_JSON] {
        if !fetch(filename).await? {
            return Ok(None);
        }
    }

    // External data (weights of models over protobuf's 2 GB limit).
    for location in onnx::external_data_files(&temp_dir.path().join(onnx_rel)).await? {
        let filename = onnx::sibling_path(onnx_rel, &location);
        if !fetch(&filename).await? {
            tracing::warn!(
                model_id,
                file = filename,
                "external data file missing from storage"
            );
            return Ok(None);
        }
    }

    // Atomic rename (same filesystem guarantees atomicity).
    tokio::fs::rename(temp_dir.path(), &final_dir).await?;
    // Prevent TempDir destructor from removing the now-renamed directory (D-12).
    let _ = temp_dir.keep();

    tracing::info!(model_id, path = %final_dir.display(), "downloaded model from storage cache");
    Ok(Some(final_dir))
}

/// Upload a model directory to storage for cache-back.
///
/// Iterates files in `local_dir`, constructs storage paths as
/// `{model_id}/{filename}`, and streams each to storage.
/// Upload is unconditional -- no existence check.
///
/// On failure, returns `Err` so the caller can handle retry or
/// log a warning.
pub(crate) async fn upload_model(
    op: &Operator,
    model_id: &str,
    local_dir: &Path,
) -> Result<(), ResolveError> {
    upload_files_recursive(op, model_id, local_dir, local_dir).await
}

/// Recursively upload files from a directory to storage.
async fn upload_files_recursive(
    op: &Operator,
    model_id: &str,
    base_dir: &Path,
    current_dir: &Path,
) -> Result<(), ResolveError> {
    let mut entries = tokio::fs::read_dir(current_dir).await?;
    while let Some(entry) = entries.next_entry().await? {
        let path = entry.path();
        if path.is_dir() {
            Box::pin(upload_files_recursive(op, model_id, base_dir, &path)).await?;
        } else {
            let relative = path
                .strip_prefix(base_dir)
                .map_err(|e| ResolveError::Storage(format!("path strip prefix failed: {e}")))?;
            let filename = relative.to_string_lossy();
            let storage_path = format_storage_path(model_id, &filename);
            upload_file(op, &path, &storage_path).await?;
            tracing::debug!(model_id, path = storage_path, "uploaded file to storage");
        }
    }
    Ok(())
}

/// Stream one local file to storage in [`CHUNK_SIZE`] pieces.
async fn upload_file(op: &Operator, path: &Path, storage_path: &str) -> Result<(), ResolveError> {
    let write_err =
        |e: opendal::Error| ResolveError::Storage(format!("write failed for {storage_path}: {e}"));
    let read_err = |e: std::io::Error| {
        ResolveError::Storage(format!("failed to read {}: {e}", path.display()))
    };

    let mut file = tokio::fs::File::open(path).await.map_err(read_err)?;
    let mut writer = op
        .writer_with(storage_path)
        .chunk(CHUNK_SIZE)
        .await
        .map_err(write_err)?;
    loop {
        let mut buf = Vec::with_capacity(CHUNK_SIZE);
        let n = (&mut file)
            .take(CHUNK_SIZE as u64)
            .read_to_end(&mut buf)
            .await
            .map_err(read_err)?;
        if n == 0 {
            break;
        }
        if let Err(e) = writer.write(buf).await {
            // The write error is the one worth returning; log the abort's.
            if let Err(abort) = writer.abort().await {
                tracing::warn!(path = storage_path, error = %abort, "failed to abort upload");
            }
            return Err(write_err(e));
        }
    }
    writer.close().await.map_err(write_err)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::test_support::model_with_external_data;
    use std::fs;
    use tempfile::TempDir;

    /// Create a memory-backed `OpenDAL` operator for testing.
    fn memory_operator() -> Operator {
        Operator::new(opendal::services::Memory::default()).unwrap()
    }

    // --- Constants tests ---

    #[test]
    fn constants_match_expected_filenames() {
        assert_eq!(MODEL_ONNX, "model.onnx");
        assert_eq!(TOKENIZER_JSON, "tokenizer.json");
        assert_eq!(CONFIG_JSON, "config.json");
        assert_eq!(ONNX_SUBDIR_MODEL, "onnx/model.onnx");
    }

    #[test]
    fn storage_cache_subdir_value() {
        assert_eq!(STORAGE_CACHE_SUBDIR, "hephaestus/storage-cache");
    }

    // --- Path formatting tests ---

    #[test]
    fn format_storage_path_basic() {
        assert_eq!(
            format_storage_path("org/model", "model.onnx"),
            "org/model/model.onnx"
        );
    }

    #[test]
    fn format_storage_path_preserves_slashes() {
        assert_eq!(
            format_storage_path("sentence-transformers/all-MiniLM-L6-v2", "config.json"),
            "sentence-transformers/all-MiniLM-L6-v2/config.json"
        );
    }

    // --- download_file tests ---

    #[tokio::test]
    async fn download_file_returns_false_on_miss() {
        let op = memory_operator();
        let dir = TempDir::new().unwrap();
        let dest = dir.path().join("file.onnx");

        let result = download_file(&op, "nonexistent/file.onnx", &dest).await;

        assert!(matches!(result, Ok(false)));
        assert!(!dest.exists());
    }

    #[tokio::test]
    async fn download_file_writes_bytes_on_hit() {
        let op = memory_operator();
        let data = b"test model data";
        op.write("test/model.onnx", data.to_vec()).await.unwrap();
        let dir = TempDir::new().unwrap();
        let dest = dir.path().join("nested/model.onnx");

        let result = download_file(&op, "test/model.onnx", &dest).await;

        assert!(matches!(result, Ok(true)));
        assert_eq!(fs::read(&dest).unwrap(), data);
    }

    #[tokio::test]
    async fn download_file_streams_files_larger_than_a_chunk() {
        let op = memory_operator();
        let data = patterned_bytes(CHUNK_SIZE * 2 + 123);
        op.write("test/model.onnx_data", data.clone())
            .await
            .unwrap();
        let dir = TempDir::new().unwrap();
        let dest = dir.path().join("model.onnx_data");

        let result = download_file(&op, "test/model.onnx_data", &dest).await;

        assert!(matches!(result, Ok(true)));
        assert_eq!(fs::read(&dest).unwrap(), data);
    }

    // --- download_model tests ---

    /// Bytes that differ from position to position, so a reordered or
    /// dropped chunk changes the content.
    fn patterned_bytes(len: usize) -> Vec<u8> {
        (0..len).map(|i| u8::try_from(i % 251).unwrap()).collect()
    }

    /// Write a model with external data to the operator under `org/model`.
    async fn write_external_data_model(op: &Operator, onnx_rel: &str, data: &[u8]) {
        let onnx = model_with_external_data(&["model.onnx_data"]);
        op.write(&format!("org/model/{onnx_rel}"), onnx)
            .await
            .unwrap();
        let data_rel = onnx::sibling_path(onnx_rel, "model.onnx_data");
        op.write(&format!("org/model/{data_rel}"), data.to_vec())
            .await
            .unwrap();
        op.write("org/model/tokenizer.json", b"{}".to_vec())
            .await
            .unwrap();
        op.write("org/model/config.json", b"{}".to_vec())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn download_model_returns_none_on_cache_miss() {
        let op = memory_operator();
        let cache_dir = TempDir::new().unwrap();
        let result = download_model(&op, "org/model", cache_dir.path()).await;
        assert!(matches!(result, Ok(None)));
    }

    #[tokio::test]
    async fn download_model_returns_path_on_hit() {
        let op = memory_operator();

        // Write all required model files to the memory operator.
        op.write("org/model/model.onnx", Vec::<u8>::new())
            .await
            .unwrap();
        op.write("org/model/tokenizer.json", b"{}".to_vec())
            .await
            .unwrap();
        op.write("org/model/config.json", b"{}".to_vec())
            .await
            .unwrap();

        let cache_dir = TempDir::new().unwrap();
        let result = download_model(&op, "org/model", cache_dir.path()).await;

        assert!(result.is_ok());
        let path = result.unwrap();
        assert!(path.is_some());
        let model_dir = path.unwrap();
        assert!(model_dir.join("model.onnx").exists());
        assert!(model_dir.join("tokenizer.json").exists());
        assert!(model_dir.join("config.json").exists());
    }

    #[tokio::test]
    async fn download_model_fetches_external_data() {
        let op = memory_operator();
        let data = patterned_bytes(CHUNK_SIZE + 7);
        write_external_data_model(&op, MODEL_ONNX, &data).await;
        let cache_dir = TempDir::new().unwrap();

        let model_dir = download_model(&op, "org/model", cache_dir.path())
            .await
            .unwrap()
            .unwrap();

        assert_eq!(fs::read(model_dir.join("model.onnx_data")).unwrap(), data);
        assert!(model_dir.join("model.onnx").exists());
    }

    #[tokio::test]
    async fn download_model_fetches_external_data_next_to_onnx_subdir_model() {
        let op = memory_operator();
        write_external_data_model(&op, ONNX_SUBDIR_MODEL, b"weights").await;
        let cache_dir = TempDir::new().unwrap();

        let model_dir = download_model(&op, "org/model", cache_dir.path())
            .await
            .unwrap()
            .unwrap();

        assert_eq!(
            fs::read(model_dir.join("onnx/model.onnx_data")).unwrap(),
            b"weights"
        );
    }

    #[tokio::test]
    async fn download_model_misses_when_external_data_absent() {
        let op = memory_operator();
        write_external_data_model(&op, MODEL_ONNX, b"weights").await;
        op.delete("org/model/model.onnx_data").await.unwrap();
        let cache_dir = TempDir::new().unwrap();

        let result = download_model(&op, "org/model", cache_dir.path()).await;

        assert!(matches!(result, Ok(None)), "{result:?}");
        let final_dir = cache_dir
            .path()
            .join(STORAGE_CACHE_SUBDIR)
            .join("org/model");
        assert!(!final_dir.exists());
    }

    #[tokio::test]
    async fn download_model_returns_existing_local_cache() {
        let op = memory_operator();
        let cache_dir = TempDir::new().unwrap();

        // Pre-create a complete final directory.
        let model_dir = cache_dir
            .path()
            .join(STORAGE_CACHE_SUBDIR)
            .join("test/model");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("model.onnx"), b"").unwrap();
        fs::write(model_dir.join("tokenizer.json"), b"{}").unwrap();
        fs::write(model_dir.join("config.json"), b"{}").unwrap();

        // Should return immediately without touching the (empty) operator.
        let result = download_model(&op, "test/model", cache_dir.path()).await;
        assert!(result.is_ok());
        let path = result.unwrap();
        assert!(path.is_some());
        assert_eq!(path.unwrap(), model_dir);
    }

    #[tokio::test]
    async fn download_model_replaces_local_cache_missing_external_data() {
        let op = memory_operator();
        write_external_data_model(&op, MODEL_ONNX, b"weights").await;
        let cache_dir = TempDir::new().unwrap();

        // A cache left by a build that fetched only model.onnx.
        let model_dir = cache_dir
            .path()
            .join(STORAGE_CACHE_SUBDIR)
            .join("org/model");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("model.onnx"),
            model_with_external_data(&["model.onnx_data"]),
        )
        .unwrap();
        fs::write(model_dir.join("tokenizer.json"), b"{}").unwrap();
        fs::write(model_dir.join("config.json"), b"{}").unwrap();

        let path = download_model(&op, "org/model", cache_dir.path())
            .await
            .unwrap()
            .unwrap();

        assert_eq!(path, model_dir);
        assert_eq!(
            fs::read(model_dir.join("model.onnx_data")).unwrap(),
            b"weights"
        );
    }

    // --- upload_model tests ---

    #[tokio::test]
    async fn upload_model_writes_files() {
        let op = memory_operator();
        let dir = TempDir::new().unwrap();

        fs::write(dir.path().join("model.onnx"), b"model data").unwrap();
        fs::write(dir.path().join("tokenizer.json"), b"{}").unwrap();
        fs::write(dir.path().join("config.json"), b"{}").unwrap();

        let result = upload_model(&op, "org/model", dir.path()).await;
        assert!(result.is_ok());

        // Verify files are readable from the operator.
        let model_data = op.read("org/model/model.onnx").await.unwrap();
        assert_eq!(model_data.to_vec(), b"model data");

        let tokenizer_data = op.read("org/model/tokenizer.json").await.unwrap();
        assert_eq!(tokenizer_data.to_vec(), b"{}");

        let config_data = op.read("org/model/config.json").await.unwrap();
        assert_eq!(config_data.to_vec(), b"{}");
    }

    #[tokio::test]
    async fn upload_model_streams_files_larger_than_a_chunk() {
        let op = memory_operator();
        let dir = TempDir::new().unwrap();
        let data = patterned_bytes(CHUNK_SIZE * 2 + 5);
        fs::write(dir.path().join("model.onnx_data"), &data).unwrap();

        upload_model(&op, "org/model", dir.path()).await.unwrap();

        let stored = op.read("org/model/model.onnx_data").await.unwrap();
        assert_eq!(stored.to_vec(), data);
    }

    #[tokio::test]
    async fn upload_model_handles_subdirectories() {
        let op = memory_operator();
        let dir = TempDir::new().unwrap();

        fs::create_dir_all(dir.path().join("onnx")).unwrap();
        fs::write(dir.path().join("onnx/model.onnx"), b"model data").unwrap();
        fs::write(dir.path().join("tokenizer.json"), b"{}").unwrap();
        fs::write(dir.path().join("config.json"), b"{}").unwrap();

        let result = upload_model(&op, "org/model", dir.path()).await;
        assert!(result.is_ok());

        // Verify nested path is accessible.
        let data = op.read("org/model/onnx/model.onnx").await.unwrap();
        assert_eq!(data.to_vec(), b"model data");
    }

    // --- Atomic download pattern verification ---

    #[tokio::test]
    async fn atomic_download_creates_final_dir_via_rename() {
        let cache_dir = TempDir::new().unwrap();
        let final_dir = cache_dir
            .path()
            .join(STORAGE_CACHE_SUBDIR)
            .join("test-model");

        // Simulate the atomic pattern.
        let parent = final_dir.parent().unwrap();
        tokio::fs::create_dir_all(parent).await.unwrap();
        let temp = tempfile::TempDir::new_in(parent).unwrap();

        // Write test files.
        tokio::fs::write(temp.path().join("model.onnx"), b"fake model")
            .await
            .unwrap();
        tokio::fs::write(temp.path().join("tokenizer.json"), b"{}")
            .await
            .unwrap();
        tokio::fs::write(temp.path().join("config.json"), b"{}")
            .await
            .unwrap();

        // Atomic rename.
        tokio::fs::rename(temp.path(), &final_dir).await.unwrap();
        let _ = temp.keep();

        // Verify files exist at final location.
        assert!(final_dir.join("model.onnx").exists());
        assert!(final_dir.join("tokenizer.json").exists());
        assert!(final_dir.join("config.json").exists());
    }

    #[tokio::test]
    async fn keep_prevents_destructor_cleanup() {
        let cache_dir = TempDir::new().unwrap();
        let parent = cache_dir.path().join("test-parent");
        fs::create_dir_all(&parent).unwrap();

        let temp = tempfile::TempDir::new_in(&parent).unwrap();
        let temp_path = temp.path().to_path_buf();
        fs::write(temp_path.join("test.txt"), b"data").unwrap();

        // Rename to final location.
        let final_path = parent.join("final");
        fs::rename(&temp_path, &final_path).unwrap();

        // keep() prevents destructor from removing temp_path.
        let _ = temp.keep();

        // Final location should still have the file.
        assert!(final_path.join("test.txt").exists());
    }
}
