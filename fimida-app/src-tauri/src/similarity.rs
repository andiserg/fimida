use crate::embedding::cosine_similarity;
use crate::hashes::{bit_similarity, ImageHashes};
use serde::Serialize;

/// Ваги та поріг зваженої оцінки (розділ 4 записки, формула 4.1):
/// score = 0,75·cos(NN) + 0,10·aHash + 0,15·mHash, дублікат якщо score ≥ 0,675.
pub const W_NN: f32 = 0.75;
pub const W_AHASH: f32 = 0.10;
pub const W_MHASH: f32 = 0.15;
pub const DEFAULT_THRESHOLD: f32 = 0.675;

/// Ознаки одного зображення: GAP-ембединг і перцептивні геші.
pub struct ImageFeatures {
    pub embedding: Vec<f32>,
    pub hashes: ImageHashes,
}

/// Зважена оцінка подібності двох зображень (0..1).
pub fn score(a: &ImageFeatures, b: &ImageFeatures) -> f32 {
    W_NN * cosine_similarity(&a.embedding, &b.embedding)
        + W_AHASH * bit_similarity(a.hashes.ahash, b.hashes.ahash)
        + W_MHASH * bit_similarity(a.hashes.mhash, b.hashes.mhash)
}

/// Усі пари з оцінкою не нижче порогу. Повертає (idx_a, idx_b, score).
pub fn find_duplicate_pairs(features: &[ImageFeatures], threshold: f32) -> Vec<(usize, usize, f32)> {
    let n = features.len();
    let mut pairs = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let s = score(&features[i], &features[j]);
            if s >= threshold {
                pairs.push((i, j, s));
            }
        }
    }
    pairs
}

/// Connected components of the pair graph (Union-Find), only those with 2+ items.
/// Used to split the images before average linkage: two images in different
/// components at `threshold` can never land in one cluster at that threshold or above.
pub fn group_duplicates(pairs: &[(usize, usize, f32)], n: usize) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..n).collect();
    let mut rank = vec![0u32; n];

    fn find(parent: &mut [usize], x: usize) -> usize {
        if parent[x] != x {
            parent[x] = find(parent, parent[x]);
        }
        parent[x]
    }

    fn union(parent: &mut [usize], rank: &mut [u32], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra == rb {
            return;
        }
        if rank[ra] < rank[rb] {
            parent[ra] = rb;
        } else if rank[ra] > rank[rb] {
            parent[rb] = ra;
        } else {
            parent[rb] = ra;
            rank[ra] += 1;
        }
    }

    for &(a, b, _) in pairs {
        union(&mut parent, &mut rank, a, b);
    }

    // Collect groups
    let mut groups: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
    for i in 0..n {
        let root = find(&mut parent, i);
        groups.entry(root).or_default().push(i);
    }

    groups
        .into_values()
        .filter(|g| g.len() >= 2)
        .collect()
}

/// One step of average-linkage clustering: the clusters holding images `a` and `b`
/// (indices into the similarity matrix) merge at average pairwise similarity `score`.
#[derive(Serialize, Clone, Copy, Debug, PartialEq)]
pub struct Merge {
    pub a: usize,
    pub b: usize,
    pub score: f32,
}

/// Average linkage (UPGMA) over a symmetric similarity matrix, via the
/// nearest-neighbour chain, O(n²). Returns all n-1 merges sorted by score, highest first.
/// Average linkage has no inversions, so the clusters at a threshold `t` are exactly
/// the result of applying every merge with `score >= t` (see `clusters_at`).
pub fn average_linkage(sim: &[Vec<f32>]) -> Vec<Merge> {
    let n = sim.len();
    // Sum of pairwise similarities between active clusters; average = sum / (size_i·size_j).
    let mut sums: Vec<Vec<f64>> = sim.iter().map(|row| row.iter().map(|&v| f64::from(v)).collect()).collect();
    let mut size = vec![1usize; n];
    let mut rep: Vec<usize> = (0..n).collect(); // an image inside each active cluster
    let mut active = vec![true; n];
    let avg = |sums: &Vec<Vec<f64>>, size: &[usize], i: usize, j: usize| sums[i][j] / (size[i] * size[j]) as f64;

    let mut merges = Vec::with_capacity(n.saturating_sub(1));
    let mut chain: Vec<usize> = Vec::new();
    while merges.len() + 1 < n {
        if chain.is_empty() {
            chain.push((0..n).find(|&i| active[i]).expect("an active cluster"));
        }
        let top = *chain.last().unwrap();
        let prev = chain.len().checked_sub(2).map(|k| chain[k]);
        // Most similar active neighbour; on a tie keep the previous chain element, so the chain ends.
        let mut best = prev;
        for j in (0..n).filter(|&j| active[j] && j != top) {
            let better = match best {
                None => true,
                Some(b) => avg(&sums, &size, top, j) > avg(&sums, &size, top, b),
            };
            if better {
                best = Some(j);
            }
        }
        let best = best.expect("two active clusters");
        if Some(best) != prev {
            chain.push(best);
            continue;
        }
        // top and prev are reciprocal nearest neighbours: merge prev into top.
        chain.truncate(chain.len() - 2);
        merges.push(Merge { a: rep[top], b: rep[prev.unwrap()], score: avg(&sums, &size, top, best) as f32 });
        let p = best;
        for k in (0..n).filter(|&k| active[k] && k != top && k != p) {
            let joined = sums[top][k] + sums[p][k];
            sums[top][k] = joined;
            sums[k][top] = joined;
        }
        size[top] += size[p];
        active[p] = false;
    }
    merges.sort_by(|x, y| y.score.total_cmp(&x.score));
    merges
}

/// Clusters at threshold `t`: images joined by every merge with `score >= t`.
/// Returns only clusters of 2+ images.
pub fn clusters_at(merges: &[Merge], n: usize, t: f32) -> Vec<Vec<usize>> {
    let pairs: Vec<(usize, usize, f32)> =
        merges.iter().filter(|m| m.score >= t).map(|m| (m.a, m.b, m.score)).collect();
    group_duplicates(&pairs, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sorted(mut groups: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
        groups.iter_mut().for_each(|g| g.sort());
        groups.sort();
        groups
    }

    #[test]
    fn average_linkage_does_not_chain_through_one_link() {
        // 0~1 and 1~2 are strong, 0~2 weak: Union-Find would put all three together.
        let sim = vec![
            vec![1.0, 0.9, 0.3, 0.1],
            vec![0.9, 1.0, 0.8, 0.1],
            vec![0.3, 0.8, 1.0, 0.1],
            vec![0.1, 0.1, 0.1, 1.0],
        ];
        let merges = average_linkage(&sim);
        let scores: Vec<f32> = merges.iter().map(|m| m.score).collect();
        // {0,1} at 0.9; then {0,1}+2 at (0.3+0.8)/2; then everything + 3 at 0.1.
        assert_eq!(scores.len(), 3);
        assert!((scores[0] - 0.9).abs() < 1e-6 && (scores[1] - 0.55).abs() < 1e-6 && (scores[2] - 0.1).abs() < 1e-6);
        assert_eq!(sorted(clusters_at(&merges, 4, 0.675)), vec![vec![0, 1]]);
        assert_eq!(sorted(clusters_at(&merges, 4, 0.5)), vec![vec![0, 1, 2]]);
    }

    #[test]
    fn average_linkage_matches_greedy_upgma_on_two_blobs() {
        // Two tight groups {0,1,2} and {3,4} with weak links between them.
        let s = |i: usize, j: usize| -> f32 {
            if i == j {
                1.0
            } else if (i < 3) == (j < 3) {
                0.85 + 0.01 * (i + j) as f32
            } else {
                0.2 + 0.05 * ((i * j) % 3) as f32
            }
        };
        let sim: Vec<Vec<f32>> = (0..5).map(|i| (0..5).map(|j| s(i, j)).collect()).collect();
        let merges = average_linkage(&sim);
        assert!(merges.windows(2).all(|w| w[0].score >= w[1].score));
        assert_eq!(sorted(clusters_at(&merges, 5, 0.675)), vec![vec![0, 1, 2], vec![3, 4]]);
    }
}
