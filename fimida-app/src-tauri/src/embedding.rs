use image::imageops::FilterType;
use image::DynamicImage;
use ndarray::Array4;
use ort::session::Session;
use std::path::Path;
use std::sync::{Arc, Mutex};

const INPUT_SIZE: u32 = 256;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

pub struct EmbeddingEngine {
    session: Mutex<Session>,
}

impl EmbeddingEngine {
    pub fn new(model_path: &Path) -> Result<Arc<Self>, String> {
        let session = Session::builder()
            .map_err(|e| format!("Session builder error: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("Thread config error: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("Failed to load ONNX model: {e}"))?;

        Ok(Arc::new(Self { session: Mutex::new(session) }))
    }

    /// Ембединг зображення: вихід шару глобального усереднення (GAP, 2048 елементів)
    /// моделі bat_resnext26ts, L2-нормалізований. Модель експортовано скриптом
    /// src/fimida/experiments_v2/03_export_app_model.py (класифікаційний шар прибрано).
    pub fn extract(&self, img: &DynamicImage) -> Result<Vec<f32>, String> {
        let img = img.resize_exact(INPUT_SIZE, INPUT_SIZE, FilterType::Triangle);
        let rgb = img.to_rgb8();

        // Build NCHW tensor [1, 3, 256, 256] with ImageNet normalization
        let mut input = Array4::<f32>::zeros((1, 3, INPUT_SIZE as usize, INPUT_SIZE as usize));
        for y in 0..INPUT_SIZE as usize {
            for x in 0..INPUT_SIZE as usize {
                let pixel = rgb.get_pixel(x as u32, y as u32);
                let [r, g, b] = pixel.0;
                input[[0, 0, y, x]] = (r as f32 / 255.0 - MEAN[0]) / STD[0];
                input[[0, 1, y, x]] = (g as f32 / 255.0 - MEAN[1]) / STD[1];
                input[[0, 2, y, x]] = (b as f32 / 255.0 - MEAN[2]) / STD[2];
            }
        }

        // Run inference
        let input_value = ort::value::Tensor::from_array(input)
            .map_err(|e| format!("Tensor creation error: {e}"))?;

        let mut session = self.session.lock().map_err(|e| format!("Lock error: {e}"))?;
        let outputs = session
            .run(ort::inputs![input_value])
            .map_err(|e| format!("Inference error: {e}"))?;

        // Extract output tensor
        let output_tensor = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Output extraction error: {e}"))?;

        // Flatten and L2-normalize
        let (_shape, data) = output_tensor;
        let vec: Vec<f32> = data.iter().copied().collect();
        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm < 1e-10 {
            return Err("Zero-norm embedding".to_string());
        }
        let normalized: Vec<f32> = vec.iter().map(|x| x / norm).collect();
        Ok(normalized)
    }
}

pub const MODEL_FILE: &str = "bat_resnext26ts_gap_Opset18.onnx";

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn generate_thumbnail(image_path: &Path, max_size: u32) -> Result<String, String> {
    let img = image::open(image_path)
        .map_err(|e| format!("Failed to open {}: {e}", image_path.display()))?;
    let thumb = img.resize(max_size, max_size, FilterType::Triangle);

    let mut buf = std::io::Cursor::new(Vec::new());
    thumb
        .write_to(&mut buf, image::ImageFormat::Jpeg)
        .map_err(|e| format!("Failed to encode thumbnail: {e}"))?;

    use base64::Engine;
    Ok(base64::engine::general_purpose::STANDARD.encode(buf.into_inner()))
}
