//! Write-then-rename for the artifacts a run cannot afford to lose.
//!
//! `std::fs::write` truncates the destination before the first byte of the new
//! content exists. On a resume the destination is usually the file the run
//! resumed from, so a kill or a full disk mid-write would destroy the old
//! adapter without producing a new one. [`write_atomically`] keeps the old file
//! until the new one is complete and on disk.
//!
//! `safetensors::serialize_to_file` renames a temporary of its own into place,
//! but does not sync it, and leaves it readable by its owner only
//! ([`with_ordinary_mode`]).

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Produce `path` by running `write` on a temporary sibling, syncing it, and
/// renaming it into place. If anything fails the temporary is removed and
/// whatever was at `path` before is untouched.
///
/// `path`'s parent directory must exist. A symlink at `path` is followed, so an
/// output linked into another folder keeps updating the file there.
pub(crate) fn write_atomically(path: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let path = &link_target(path);
    let tmp = temp_sibling(path);
    let result = with_ordinary_mode(&tmp, write)
        .and_then(|()| {
            // Opened for writing because Windows refuses to flush a read-only
            // handle. Synced before the rename so a power loss cannot publish
            // a name whose data never reached the disk.
            std::fs::OpenOptions::new()
                .write(true)
                .open(&tmp)
                .and_then(|f| match f.sync_all() {
                    Err(err) if sync_unsupported(&err) => Ok(()),
                    result => result,
                })
                .with_context(|| format!("syncing {}", tmp.display()))
        })
        .and_then(|()| {
            std::fs::rename(&tmp, path)
                .with_context(|| format!("moving {} to {}", tmp.display(), path.display()))
        });
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Run `write` on `tmp` and leave the file with the mode `File::create` gives a
/// new one. `tmp` is truncated first, so it must not be a file worth keeping.
///
/// safetensors 0.8 creates its files with mode 0600, which would keep an adapter
/// from a ComfyUI that runs as another user.
pub(crate) fn with_ordinary_mode(
    tmp: &Path,
    write: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let ordinary = std::fs::File::create(tmp)
        .and_then(|file| file.metadata())
        .with_context(|| format!("creating {}", tmp.display()))?
        .permissions();
    write(tmp)?;
    std::fs::set_permissions(tmp, ordinary)
        .with_context(|| format!("setting the mode of {}", tmp.display()))
}

/// The file a write to `path` lands in: `path` itself, or what it links to.
fn link_target(path: &Path) -> PathBuf {
    if !path.is_symlink() {
        return path.to_path_buf();
    }
    path.canonicalize()
        .or_else(|_| {
            // A dangling link: the write creates its target.
            std::fs::read_link(path).map(|to| path.parent().unwrap_or(Path::new("")).join(to))
        })
        .unwrap_or_else(|_| path.to_path_buf())
}

/// Whether the filesystem cannot sync at all, which is no reason to lose the
/// artifact. macOS syncs with `F_FULLFSYNC`, which SMB mounts reject with
/// `ENOTSUP` (45), an error Rust does not map to `Unsupported`.
fn sync_unsupported(err: &std::io::Error) -> bool {
    err.kind() == std::io::ErrorKind::Unsupported
        || (cfg!(target_vendor = "apple") && err.raw_os_error() == Some(45))
}

/// A sibling of `path` no other writer uses: the process id separates
/// processes, and the counter separates concurrent runs inside one
/// `loractl-api` process. Appended to the full file name, so
/// `x.safetensors` and `x.safetensors.json` cannot collide.
fn temp_sibling(path: &Path) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(
        ".tmp{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    path.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::bail;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir =
                std::env::temp_dir().join(format!("loractl-{tag}-{}-{nanos}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn names(&self) -> Vec<String> {
            std::fs::read_dir(&self.0)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_failed_write_leaves_the_old_file_and_no_temporary() {
        let dir = TempDir::new("atomic-fail");
        let path = dir.0.join("lora.safetensors");
        std::fs::write(&path, b"the only good copy").unwrap();

        let err = write_atomically(&path, |tmp| {
            std::fs::write(tmp, b"half a fi")?;
            bail!("disk full")
        })
        .expect_err("the writer's error is returned");

        assert!(format!("{err:#}").contains("disk full"), "{err:#}");
        assert_eq!(std::fs::read(&path).unwrap(), b"the only good copy");
        assert_eq!(dir.names(), vec!["lora.safetensors"]);
    }

    #[test]
    fn a_successful_write_replaces_the_file_and_leaves_no_temporary() {
        let dir = TempDir::new("atomic-ok");
        let path = dir.0.join("lora.safetensors");
        std::fs::write(&path, b"old").unwrap();
        write_atomically(&path, |tmp| Ok(std::fs::write(tmp, b"new")?)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        assert_eq!(dir.names(), vec!["lora.safetensors"]);
    }

    /// safetensors replaces the path it is given with a temporary of its own,
    /// which only its owner can read.
    #[cfg(unix)]
    #[test]
    fn a_private_file_from_the_writer_is_published_with_an_ordinary_mode() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new("atomic-mode");
        let mode = |name: &str| {
            let meta = std::fs::metadata(dir.0.join(name)).unwrap();
            meta.permissions().mode() & 0o777
        };
        std::fs::write(dir.0.join("ordinary"), b"").unwrap();
        let path = dir.0.join("lora.safetensors");
        write_atomically(&path, |tmp| {
            let private = tmp.with_extension("private");
            std::fs::write(&private, b"new")?;
            std::fs::set_permissions(&private, PermissionsExt::from_mode(0o600))?;
            Ok(std::fs::rename(&private, tmp)?)
        })
        .unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        assert_eq!(mode("lora.safetensors"), mode("ordinary"));
    }

    /// `output/lora.safetensors` may link into a consumer's model folder.
    #[cfg(unix)]
    #[test]
    fn a_symlink_is_followed_and_kept() {
        let dir = TempDir::new("atomic-link");
        let real = dir.0.join("loras");
        std::fs::create_dir(&real).unwrap();
        for (link, target) in [("a", "loras/a"), ("dangling", "loras/new")] {
            let link = dir.0.join(link);
            std::os::unix::fs::symlink(target, &link).unwrap();
            if target == "loras/a" {
                std::fs::write(real.join("a"), b"old").unwrap();
            }
            write_atomically(&link, |tmp| {
                assert_eq!(tmp.parent().unwrap().file_name().unwrap(), "loras");
                Ok(std::fs::write(tmp, b"new")?)
            })
            .unwrap();
            assert!(link.is_symlink());
            assert_eq!(std::fs::read(dir.0.join(target)).unwrap(), b"new");
        }
    }

    #[test]
    fn only_a_filesystem_that_cannot_sync_is_forgiven() {
        use std::io::{Error, ErrorKind};
        assert!(sync_unsupported(&Error::from(ErrorKind::Unsupported)));
        assert!(!sync_unsupported(&Error::from(ErrorKind::StorageFull)));
    }

    /// A temporary on another filesystem could not be renamed into place.
    #[test]
    fn the_temporary_is_beside_its_target() {
        let path = Path::new("/out/lora.safetensors");
        assert_eq!(temp_sibling(path).parent(), path.parent());
    }

    /// Two runs inside one `loractl-api` process share a process id, so the
    /// temporary name needs more than that to be private to one write.
    #[test]
    fn concurrent_writes_in_one_process_get_different_temporaries() {
        let path = Path::new("/out/lora.safetensors");
        assert_ne!(temp_sibling(path), temp_sibling(path));
    }
}
