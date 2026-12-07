use std::path::{Path, PathBuf};
use walkdir::WalkDir;

const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif"];

pub fn scan_for_images(paths: &[String]) -> Vec<PathBuf> {
    let mut images = Vec::new();

    for path_str in paths {
        let path = Path::new(path_str);
        if path.is_file() && is_image(path) {
            images.push(path.to_path_buf());
        } else if path.is_dir() {
            for entry in WalkDir::new(path).into_iter().filter_map(|e| e.ok()) {
                let p = entry.path();
                if p.is_file() && is_image(p) {
                    images.push(p.to_path_buf());
                }
            }
        }
    }

    images.sort();
    images.dedup();
    images
}

fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| IMAGE_EXTENSIONS.contains(&ext.to_lowercase().as_str()))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_scanned_extension_has_an_enabled_decoder() {
        for ext in IMAGE_EXTENSIONS {
            let format = image::ImageFormat::from_extension(ext)
                .unwrap_or_else(|| panic!("unknown image extension: {ext}"));
            assert!(format.reading_enabled(), "decoder for .{ext} is not enabled in Cargo.toml");
        }
    }
}
