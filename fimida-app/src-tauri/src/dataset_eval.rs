//! Наскрізна перевірка алгоритму на експериментальному наборі даних (401 зображення).
//! Відтворює F1 фінального методу з розділу 4 і звіряє геші з Python-реалізацією.
//! Важкий тест, запускається явно:
//!   cargo test --release dataset_eval -- --ignored --nocapture

use crate::embedding::{EmbeddingEngine, MODEL_FILE};
use crate::hashes::{self, ImageHashes};
use crate::similarity::{
    average_linkage, clusters_at, find_duplicate_pairs, group_duplicates, score, ImageFeatures, DEFAULT_THRESHOLD,
};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

fn manifest(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn dataset() -> Vec<(String, PathBuf)> {
    let mut files = Vec::new();
    for dir in ["../../src/fimida/data", "../../src/fimida/data/data2"] {
        for entry in std::fs::read_dir(manifest(dir)).expect("dataset dir") {
            let path = entry.unwrap().path();
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
            if ["jpg", "jpeg", "png"].contains(&ext.as_str()) {
                files.push((path.file_name().unwrap().to_string_lossy().to_string(), path));
            }
        }
    }
    files.sort();
    files
}

fn parse_bits(s: &str) -> u64 {
    s.bytes().fold(0u64, |acc, c| (acc << 1) | (c == b'1') as u64)
}

#[test]
#[ignore]
fn dataset_eval_reproduces_thesis_f1() {
    let files = dataset();
    assert_eq!(files.len(), 401, "expected 401 images");
    let engine = EmbeddingEngine::new(&manifest("models").join(MODEL_FILE)).expect("model");

    let reference: HashMap<String, HashMap<String, String>> = serde_json::from_str(
        &std::fs::read_to_string(manifest("../../src/fimida/experiments_v2/cache/hashes_ref.json")).expect("hashes_ref.json"),
    )
    .unwrap();

    let mut features = Vec::new();
    let (mut a_exact, mut m_exact, mut a_bits, mut m_bits) = (0usize, 0usize, 0u32, 0u32);
    for (name, path) in &files {
        let img = image::open(path).expect("open image");
        let h: ImageHashes = hashes::compute(&img);
        let r = &reference[name];
        let (ra, rm) = (parse_bits(&r["ahash"]), parse_bits(&r["mhash"]));
        a_exact += (h.ahash == ra) as usize;
        m_exact += (h.mhash == rm) as usize;
        a_bits += (h.ahash ^ ra).count_ones();
        m_bits += (h.mhash ^ rm).count_ones();
        features.push(ImageFeatures { embedding: engine.extract(&img).expect("embedding"), hashes: h });
    }
    let n = files.len();
    println!(
        "hashes vs Python: aHash identical {a_exact}/{n} (differing bits {:.2}%), mHash identical {m_exact}/{n} (differing bits {:.2}%)",
        a_bits as f64 / (n * 64) as f64 * 100.0,
        m_bits as f64 / (n * 64) as f64 * 100.0
    );

    let group = |i: usize| files[i].0.split('_').next().unwrap().to_string();
    let predicted: HashSet<(usize, usize)> =
        find_duplicate_pairs(&features, DEFAULT_THRESHOLD).into_iter().map(|(i, j, _)| (i, j)).collect();
    let (tp, fp, fn_) = confusion(n, &group, |i, j| predicted.contains(&(i, j)));
    let f1 = report("pairs", tp, fp, fn_);
    assert_eq!(tp + fn_, 1827, "ground-truth positive pairs");
    // Записка: F1 = 96,6 %. Невеликі відхилення можливі через відмінності ресемплінгу Rust image vs PIL.
    assert!(f1 >= 0.955, "F1 {f1:.4} is below the expected ~0.966");

    // Groups as the app builds them: components at the slider's lowest value (0.60), each split
    // by average linkage at the default threshold. "Predicted" = the two images share a group.
    let mut cluster_of = vec![usize::MAX; n];
    let mut next = 0;
    for comp in group_duplicates(&find_duplicate_pairs(&features, 0.60), n) {
        let sim: Vec<Vec<f32>> =
            comp.iter().map(|&i| comp.iter().map(|&j| if i == j { 1.0 } else { score(&features[i], &features[j]) }).collect()).collect();
        for cluster in clusters_at(&average_linkage(&sim), comp.len(), DEFAULT_THRESHOLD) {
            cluster.iter().for_each(|&k| cluster_of[comp[k]] = next);
            next += 1;
        }
    }
    let (tp, fp, fn_) = confusion(n, &group, |i, j| cluster_of[i] != usize::MAX && cluster_of[i] == cluster_of[j]);
    let f1 = report("average-linkage groups", tp, fp, fn_);
    // Python (experiments_v2, scipy average linkage on the same scores): F1 96,7 %.
    assert!(f1 >= 0.955, "group F1 {f1:.4} is below the expected ~0.967");
}

fn confusion(n: usize, group: &dyn Fn(usize) -> String, predicted: impl Fn(usize, usize) -> bool) -> (usize, usize, usize) {
    let (mut tp, mut fp, mut fn_) = (0usize, 0usize, 0usize);
    for i in 0..n {
        for j in (i + 1)..n {
            match (group(i) == group(j), predicted(i, j)) {
                (true, true) => tp += 1,
                (false, true) => fp += 1,
                (true, false) => fn_ += 1,
                _ => {}
            }
        }
    }
    (tp, fp, fn_)
}

fn report(label: &str, tp: usize, fp: usize, fn_: usize) -> f64 {
    let p = tp as f64 / (tp + fp) as f64;
    let r = tp as f64 / (tp + fn_) as f64;
    let f1 = 2.0 * tp as f64 / (2 * tp + fp + fn_) as f64;
    println!(
        "{label} at {DEFAULT_THRESHOLD}: TP {tp} FP {fp} FN {fn_} | P {:.2}% R {:.2}% F1 {:.2}%",
        p * 100.0,
        r * 100.0,
        f1 * 100.0
    );
    f1
}
