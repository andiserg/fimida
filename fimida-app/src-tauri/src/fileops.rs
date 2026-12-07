use serde::Serialize;
use std::path::Path;

#[cfg(target_os = "macos")]
use trash::macos::{DeleteMethod, TrashContextExtMacos};

/// Outcome of a batch file operation. Processing continues past a failing file, so the UI can
/// drop exactly the files that are gone and report the rest.
#[derive(Debug, Default, Serialize)]
pub struct BatchResult {
    /// Source paths that were processed successfully.
    pub done: Vec<String>,
    /// One message per file that failed.
    pub errors: Vec<String>,
}

/// On macOS the crate's default method drives Finder through AppleScript, which needs the
/// "control Finder" Automation permission; `NSFileManager` moves files to the Trash without it.
/// Trade-offs: no Finder sound, and on some macOS versions no "Put Back" menu item (files are
/// still restorable by dragging them out of the Trash).
fn trash_context() -> trash::TrashContext {
    #[allow(unused_mut)]
    let mut ctx = trash::TrashContext::default();
    #[cfg(target_os = "macos")]
    ctx.set_delete_method(DeleteMethod::NsFileManager);
    ctx
}

pub fn delete_to_trash(paths: &[String]) -> BatchResult {
    let ctx = trash_context();
    let mut res = BatchResult::default();
    for p in paths {
        match ctx.delete(Path::new(p)) {
            Ok(()) => res.done.push(p.clone()),
            Err(e) => res.errors.push(format!("Failed to delete {p}: {e}")),
        }
    }
    res
}

/// Fails as a whole only if the destination folder cannot be created.
pub fn move_to_folder(paths: &[String], destination: &str) -> Result<BatchResult, String> {
    let dest = Path::new(destination);
    if !dest.exists() {
        std::fs::create_dir_all(dest)
            .map_err(|e| format!("Failed to create {destination}: {e}"))?;
    }

    let mut res = BatchResult::default();
    for p in paths {
        match move_one(Path::new(p), dest) {
            Ok(()) => res.done.push(p.clone()),
            Err(e) => res.errors.push(format!("Failed to move {p}: {e}")),
        }
    }
    Ok(res)
}

fn move_one(src: &Path, dest: &Path) -> Result<(), String> {
    let filename = src.file_name().ok_or("no file name")?;
    let mut target = dest.join(filename);

    // Handle name collisions
    if target.exists() {
        let stem = target
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("file")
            .to_string();
        let ext = target
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();

        let mut counter = 1;
        loop {
            let new_name = if ext.is_empty() {
                format!("{stem}_{counter}")
            } else {
                format!("{stem}_{counter}.{ext}")
            };
            target = dest.join(new_name);
            if !target.exists() {
                break;
            }
            counter += 1;
        }
    }

    std::fs::rename(src, &target)
        .or_else(|_| {
            // rename fails across filesystems, fallback to copy+delete
            std::fs::copy(src, &target).and_then(|_| std::fs::remove_file(src))
        })
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("fimida_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn touch(dir: &Path, name: &str) -> String {
        let p = dir.join(name);
        std::fs::write(&p, b"fimida").unwrap();
        p.display().to_string()
    }

    #[test]
    fn delete_to_trash_reports_missing_file_without_marking_it_done() {
        let dir = temp_dir("trash_missing");
        let missing = dir.join("missing.jpg").display().to_string();

        let res = delete_to_trash(&[missing.clone()]);

        assert!(res.done.is_empty());
        assert_eq!(res.errors.len(), 1);
        assert!(res.errors[0].contains("missing.jpg"), "{:?}", res.errors);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn move_to_folder_moves_the_rest_when_one_file_fails() {
        let src = temp_dir("move_src");
        let dest = temp_dir("move_dest");
        let a = touch(&src, "a.txt");
        let missing = src.join("missing.txt").display().to_string();
        let b = touch(&src, "b.txt");

        let res = move_to_folder(&[a.clone(), missing, b.clone()], dest.to_str().unwrap()).unwrap();

        assert_eq!(res.done, vec![a.clone(), b.clone()]);
        assert_eq!(res.errors.len(), 1);
        assert!(res.errors[0].contains("missing.txt"), "{:?}", res.errors);
        assert!(!Path::new(&a).exists() && !Path::new(&b).exists());
        assert!(dest.join("a.txt").exists() && dest.join("b.txt").exists());
        let _ = std::fs::remove_dir_all(&src);
        let _ = std::fs::remove_dir_all(&dest);
    }

    /// Moves two real files into the user's Trash, so it is opt-in:
    /// `cargo test --lib fileops -- --ignored`
    #[test]
    #[ignore]
    fn delete_to_trash_trashes_the_rest_when_one_file_fails() {
        let dir = temp_dir("trash_batch");
        let a = touch(&dir, "fimida_trash_test_a.txt");
        let missing = dir.join("missing.txt").display().to_string();
        let b = touch(&dir, "fimida_trash_test_b.txt");

        let res = delete_to_trash(&[a.clone(), missing, b.clone()]);

        assert_eq!(res.done, vec![a.clone(), b.clone()]);
        assert_eq!(res.errors.len(), 1);
        assert!(!Path::new(&a).exists() && !Path::new(&b).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
