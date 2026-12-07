import json
import os
import time
from itertools import combinations_with_replacement
from multiprocessing import Pool, cpu_count
from functools import partial
from PIL import Image
from hashinator import hashes, utils
from dataclasses import dataclass, field


@dataclass
class HashResult:
    efficiency: float | None = None
    compare_results: dict = field(default_factory=dict)
    false_positives: int = 0


DUPLICATE_HOLE = 90
hash_list = [hashes.ahash, hashes.phash, hashes.dhash, hashes.whash, hashes.mhash]


def process_pair(hashfunc, data_dir, pair):
    p1, p2 = pair
    h1 = hashfunc(Image.open(os.path.join(data_dir, p1)))
    h2 = hashfunc(Image.open(os.path.join(data_dir, p2)))
    compare_res = utils.compare_hashes(h1, h2)
    if compare_res > DUPLICATE_HOLE:
        is_correct = p1.split("_")[0] == p2.split("_")[0]
        is_false_positive = not (p1.split("_")[0] == p2.split("_")[0])
    else:
        is_correct = is_false_positive = False

    return pair, compare_res, is_correct, is_false_positive

all_pairs = 0
total_duplicates = 0


def process_hash_function(hashfunc, files, data_dir):
    print(f"Running hash function {hashfunc.__name__}")
    start_time = time.time()

    # Create a partial function with fixed arguments
    worker_func = partial(process_pair, hashfunc, data_dir)

    # Process pairs in parallel
    num_cores = max(1, cpu_count() - 1)  # Leave one core free
    with Pool(processes=num_cores) as pool:
        results = pool.map(worker_func, all_pairs)

    # Compile results
    compare_results = {}
    num_correct = 0
    false_positives = 0
    for pair, compare_res, is_correct, is_false_positive in results:
        compare_results[" - ".join(pair)] = compare_res
        if is_correct:
            num_correct += 1
        if is_false_positive:
            false_positives += 1

    res = HashResult()
    res.compare_results = compare_results
    res.efficiency = num_correct / total_duplicates
    res.false_positives = false_positives

    print(f"Completed {hashfunc.__name__} in {time.time() - start_time:.2f} seconds. Efficiency: {res.efficiency:.2f}. False positives: {res.false_positives}")
    return hashfunc.__name__, res


def main():
    global all_pairs
    global total_duplicates

    data_dir = './data'
    files = os.listdir(data_dir)
    print(f"Found {len(files)} files, will process {len(list(combinations_with_replacement(files, 2)))} combinations")

    # Generate all combinations
    all_pairs = list(combinations_with_replacement(files, 2))
    total_pairs = len(all_pairs)

    total_duplicates = 0
    for pair in all_pairs:
        if pair[0].split("_")[0] == pair[1].split("_")[0]:
            total_duplicates += 1
    print(f"{total_duplicates=}")

    start_time = time.time()
    results = {}

    # Process hash functions one by one (could also be parallelized if memory allows)
    for hashfunc in hash_list:
        hash_name, hash_result = process_hash_function(hashfunc, files, data_dir)
        results[hash_name] = {"compares": hash_result.compare_results}

    print(f"Total execution time: {time.time() - start_time:.2f} seconds")
    return results


if __name__ == "__main__":
    results = main()
    json.dump(results, open("results.json", "w"))
    print("Processing complete!")