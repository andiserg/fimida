use crate::embedding::{generate_thumbnail, EmbeddingEngine, MODEL_FILE};
use crate::hashes;
use crate::fileops;
use crate::scanner;
use crate::similarity;
use serde::Serialize;
use std::path::PathBuf;
use std::sync::Arc;
use tauri::{AppHandle, Emitter, Manager, State};
use std::sync::Mutex;

pub struct AppState {
    pub engine: Mutex<Option<Arc<EmbeddingEngine>>>,
}

#[derive(Clone, Serialize)]
pub struct ProgressPayload {
    pub stage: String,
    pub current: usize,
    pub total: usize,
    pub message: String,
}

#[derive(Serialize)]
pub struct ImageInfo {
    pub path: String,
    pub filename: String,
    pub size_bytes: u64,
    pub width: u32,
    pub height: u32,
    pub thumbnail: String,
}

#[derive(Serialize)]
pub struct DuplicateGroup {
    /// Ordered so the reference image (highest resolution, then largest file) comes first.
    pub images: Vec<ImageInfo>,
    /// Weighted score 0..1 for every pair, in the order of `images`.
    pub similarities: Vec<Vec<f32>>,
    /// Average-linkage merges over `similarities` (indices into `images`), highest score first.
    /// The UI applies those with `score >= threshold` to get the groups at that threshold.
    pub merges: Vec<similarity::Merge>,
}

#[derive(Serialize)]
pub struct SearchResult {
    pub groups: Vec<DuplicateGroup>,
    pub total_images: usize,
    pub total_duplicates: usize,
}

fn get_or_init_engine(app: &AppHandle, state: &State<'_, AppState>) -> Result<Arc<EmbeddingEngine>, String> {
    let mut engine_guard = state.engine.lock().map_err(|e| e.to_string())?;
    if let Some(ref engine) = *engine_guard {
        return Ok(Arc::clone(engine));
    }

    let resource_dir = app
        .path()
        .resource_dir()
        .map_err(|e| format!("Failed to get resource dir: {e}"))?;
    let model_path = resource_dir.join("models").join(MODEL_FILE);

    if !model_path.exists() {
        return Err(format!("Model not found at {}", model_path.display()));
    }

    let engine = EmbeddingEngine::new(&model_path)?;
    *engine_guard = Some(Arc::clone(&engine));
    Ok(engine)
}

#[tauri::command]
pub async fn find_duplicates(
    paths: Vec<String>,
    threshold: f32,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<SearchResult, String> {
    // Init engine
    let _ = app.emit("progress", ProgressPayload {
        stage: "init".into(),
        current: 0,
        total: 0,
        message: "Loading model...".into(),
    });

    let engine = get_or_init_engine(&app, &state)?;

    // Scan for images
    let _ = app.emit("progress", ProgressPayload {
        stage: "scan".into(),
        current: 0,
        total: 0,
        message: "Scanning folders...".into(),
    });

    let image_paths = scanner::scan_for_images(&paths);
    let total = image_paths.len();

    if total < 2 {
        return Err(format!("Found only {total} image(s). Need at least 2."));
    }

    // Extract features: GAP embedding + aHash/mHash (one decode per image)
    let mut features: Vec<similarity::ImageFeatures> = Vec::with_capacity(total);
    let mut valid_paths: Vec<PathBuf> = Vec::with_capacity(total);
    let mut dims: Vec<(u32, u32)> = Vec::with_capacity(total);

    for (i, path) in image_paths.iter().enumerate() {
        let _ = app.emit("progress", ProgressPayload {
            stage: "embedding".into(),
            current: i + 1,
            total,
            message: format!("Extracting features: {}/{}", i + 1, total),
        });

        let img = match image::open(path) {
            Ok(img) => img,
            Err(e) => {
                eprintln!("Skipping {}: {e}", path.display());
                continue;
            }
        };
        match engine.extract(&img) {
            Ok(embedding) => {
                features.push(similarity::ImageFeatures { embedding, hashes: hashes::compute(&img) });
                valid_paths.push(path.clone());
                dims.push((img.width(), img.height()));
            }
            Err(e) => {
                eprintln!("Skipping {}: {e}", path.display());
            }
        }
    }

    // Find duplicates
    let _ = app.emit("progress", ProgressPayload {
        stage: "comparing".into(),
        current: 0,
        total: 0,
        message: "Comparing images...".into(),
    });

    // Components at `threshold` (the UI's lowest); average linkage then splits each one.
    let pairs = similarity::find_duplicate_pairs(&features, threshold);
    let groups_indices = similarity::group_duplicates(&pairs, valid_paths.len());

    // Build result with thumbnails
    let _ = app.emit("progress", ProgressPayload {
        stage: "thumbnails".into(),
        current: 0,
        total: groups_indices.len(),
        message: "Generating previews...".into(),
    });

    let mut groups = Vec::new();
    for (gi, group_idx) in groups_indices.iter().enumerate() {
        let _ = app.emit("progress", ProgressPayload {
            stage: "thumbnails".into(),
            current: gi + 1,
            total: groups_indices.len(),
            message: format!("Generating previews: {}/{}", gi + 1, groups_indices.len()),
        });

        let mut members: Vec<(usize, u64)> = group_idx
            .iter()
            .map(|&idx| (idx, std::fs::metadata(&valid_paths[idx]).map(|m| m.len()).unwrap_or(0)))
            .collect();
        members.sort_by_key(|&(idx, size)| {
            let (w, h) = dims[idx];
            std::cmp::Reverse((u64::from(w) * u64::from(h), size))
        });

        let similarities: Vec<Vec<f32>> = members
            .iter()
            .map(|&(i, _)| {
                members
                    .iter()
                    .map(|&(j, _)| if i == j { 1.0 } else { similarity::score(&features[i], &features[j]) })
                    .collect()
            })
            .collect();

        let images = members
            .iter()
            .map(|&(idx, size_bytes)| {
                let path = &valid_paths[idx];
                let (width, height) = dims[idx];
                ImageInfo {
                    path: path.display().to_string(),
                    filename: path.file_name().unwrap_or_default().to_string_lossy().to_string(),
                    size_bytes,
                    width,
                    height,
                    thumbnail: generate_thumbnail(path, 200).unwrap_or_default(),
                }
            })
            .collect();

        let merges = similarity::average_linkage(&similarities);
        groups.push(DuplicateGroup { images, similarities, merges });
    }

    // Sort groups by size (largest first)
    groups.sort_by(|a, b| b.images.len().cmp(&a.images.len()));

    let total_duplicates: usize = groups.iter().map(|g| g.images.len() - 1).sum();

    Ok(SearchResult {
        groups,
        total_images: total,
        total_duplicates,
    })
}

#[tauri::command]
pub async fn count_images(paths: Vec<String>) -> Result<usize, String> {
    Ok(scanner::scan_for_images(&paths).len())
}

#[tauri::command]
pub async fn read_full_image(path: String) -> Result<String, String> {
    generate_thumbnail(std::path::Path::new(&path), 1200)
        .map_err(|e| format!("Failed to read image: {e}"))
}

#[tauri::command]
pub async fn delete_files(paths: Vec<String>) -> Result<fileops::BatchResult, String> {
    Ok(fileops::delete_to_trash(&paths))
}

#[tauri::command]
pub async fn move_files(paths: Vec<String>, destination: String) -> Result<fileops::BatchResult, String> {
    fileops::move_to_folder(&paths, &destination)
}
