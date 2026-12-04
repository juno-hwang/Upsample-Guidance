"""Table 3 paired prompt bootstrap, using the fixed held-out confirmation set."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

SCORES = Path(__file__).resolve().parents[1] / "results/confirmation_scores.csv"


def main():
    with SCORES.open() as stream:
        rows = list(csv.DictReader(stream))
    for metric in ("clip_cosine", "predicted_aesthetic", "native_ssim"):
        scores = defaultdict(lambda: defaultdict(dict))
        for row in rows:
            if row[metric]:
                scores[row["method"]][row["prompt_id"]][row["id"]] = float(row[metric])
        means = {}
        prompt_ids = sorted(scores["ug_selected"])
        assert len(prompt_ids) == 64
        for method, prompts in scores.items():
            assert sorted(prompts) == prompt_ids
            values = []
            for pid in prompt_ids:
                assert len(prompts[pid]) == 2 and prompts[pid].keys() == scores["ug_selected"][pid].keys()
                values.append(np.mean(list(prompts[pid].values())))
            means[method] = np.array(values)
            print(f"{metric:20} {method:12} {np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}")
        rng = np.random.default_rng(20261006)
        indices = rng.integers(64, size=(2000, 64))
        for reference in ("ug_default", "no_ug"):
            diff = means["ug_selected"] - means[reference]
            lo, hi = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
            print(f"  selected minus {reference}: {diff.mean():+.4f} [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
