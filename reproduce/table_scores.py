"""Recompute Tables A2 and A7 from recorded scores using Python's standard library."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("clip_cosine", "predicted_aesthetic", "clip_image_distance", "native_ssim")


def main():
    groups = defaultdict(lambda: defaultdict(dict))
    with (ROOT / "results/sd15_scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            seeds = groups[row["method"]][row["prompt_id"]]
            if row["seed"] in seeds:
                raise ValueError(f"Duplicate sample {row['id']} for {row['method']}")
            seeds[row["seed"]] = row
    for method, prompts in sorted(groups.items()):
        if len(prompts) != 1000 or any(len(seeds) != 2 for seeds in prompts.values()):
            raise ValueError(f"Incomplete prompt pairs for {method}")
        for metric in METRICS:
            if method == "native" and metric in ("clip_image_distance", "native_ssim"):
                continue
            values = [mean(float(row[metric]) for row in seeds.values()) for seeds in prompts.values()]
            print(f"{method:16} {metric:20} {mean(values):.4f} ± {stdev(values):.4f}")


if __name__ == "__main__":
    main()
