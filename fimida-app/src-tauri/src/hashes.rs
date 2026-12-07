//! Перцептивні геші aHash і mHash, сумісні з бібліотекою hashinator (Python):
//! зображення зменшується до 8×8 бікубічним фільтром (як `PIL.Image.resize` за замовчуванням),
//! переводиться у відтінки сірого за формулою PIL (ITU-R 601-2), і кожен піксель порівнюється
//! із середнім (aHash) або медіаною (mHash) яскравості. Біти йдуть рядок за рядком.

use image::imageops::FilterType;
use image::DynamicImage;

/// 64-бітні геші одного зображення.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageHashes {
    pub ahash: u64,
    pub mhash: u64,
}

/// Яскравість пікселя так само, як `Image.convert("L")` у PIL.
fn pil_luma(r: u8, g: u8, b: u8) -> u8 {
    ((r as u32 * 19595 + g as u32 * 38470 + b as u32 * 7471 + 0x8000) >> 16) as u8
}

fn gray_8x8(img: &DynamicImage) -> [u8; 64] {
    let small = img.resize_exact(8, 8, FilterType::CatmullRom).to_rgb8();
    let mut out = [0u8; 64];
    for (i, p) in small.pixels().enumerate() {
        out[i] = pil_luma(p.0[0], p.0[1], p.0[2]);
    }
    out
}

fn bits_at_least(pixels: &[u8; 64], level: f64) -> u64 {
    pixels
        .iter()
        .enumerate()
        .fold(0u64, |acc, (i, &px)| if px as f64 >= level { acc | (1u64 << (63 - i)) } else { acc })
}

fn mean(pixels: &[u8; 64]) -> f64 {
    pixels.iter().map(|&p| p as f64).sum::<f64>() / 64.0
}

fn median(pixels: &[u8; 64]) -> f64 {
    let mut sorted = *pixels;
    sorted.sort_unstable();
    (sorted[31] as f64 + sorted[32] as f64) / 2.0
}

pub fn compute(img: &DynamicImage) -> ImageHashes {
    let gray = gray_8x8(img);
    ImageHashes {
        ahash: bits_at_least(&gray, mean(&gray)),
        mhash: bits_at_least(&gray, median(&gray)),
    }
}

/// Частка однакових бітів двох гешів (0..1), як `hashinator.utils.compare_hashes / 100`.
pub fn bit_similarity(a: u64, b: u64) -> f32 {
    (64 - (a ^ b).count_ones()) as f32 / 64.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn luma_matches_pil_formula() {
        assert_eq!(pil_luma(0, 0, 0), 0);
        assert_eq!(pil_luma(255, 255, 255), 255);
        // PIL: L = R*299/1000 + G*587/1000 + B*114/1000 → (255,0,0) = 76
        assert_eq!(pil_luma(255, 0, 0), 76);
        assert_eq!(pil_luma(0, 255, 0), 150);
        assert_eq!(pil_luma(0, 0, 255), 29);
    }

    #[test]
    fn median_of_even_count_is_mean_of_two_middle_values() {
        let mut px = [0u8; 64];
        for (i, p) in px.iter_mut().enumerate() {
            *p = i as u8;
        }
        assert_eq!(median(&px), 31.5);
        assert_eq!(mean(&px), 31.5);
    }

    #[test]
    fn bits_follow_row_major_order_msb_first() {
        let mut px = [0u8; 64];
        px[0] = 200;
        px[63] = 200;
        let h = bits_at_least(&px, 100.0);
        assert_eq!(h, (1u64 << 63) | 1);
    }

    #[test]
    fn similarity_counts_equal_bits() {
        assert_eq!(bit_similarity(0, 0), 1.0);
        assert_eq!(bit_similarity(0, u64::MAX), 0.0);
        assert_eq!(bit_similarity(0, 0xFFFF_FFFF), 0.5);
    }
}
