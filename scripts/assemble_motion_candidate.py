"""Assemble the validated translation and recognition predictions into one finals CSV."""
import argparse
import json
from pathlib import Path

import pandas as pd

from aida_nsl.training.metrics import load_official_metric_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recognition_csv", type=Path)
    parser.add_argument("translation_csv", type=Path)
    args = parser.parse_args()
    root = Path("outputs/finals")
    data = root / "data/final-public"
    output = root / "motion_match/submission_bilstm_motion_final.csv"
    keys = ["sequence_id", "task_type"]
    test = pd.read_csv(data / "test.csv", dtype=str)[keys]
    if not test.sequence_id.is_unique:
        raise ValueError("Duplicate finals test ID")
    new = test.copy()
    new["prediction"] = ""
    for task, path in (("translation", args.translation_csv), ("recognition", args.recognition_csv)):
        source = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not source[keys].equals(test):
            raise ValueError(f"Finals row mismatch in {path}")
        mask = new.task_type == task
        new.loc[mask, "prediction"] = source.loc[mask, "prediction"]
    signs = json.loads((data / "sign_to_prediction_index_map.json").read_text())
    if not new.prediction.str.strip().ne("").all() or not new.loc[new.task_type == "recognition", "prediction"].isin(signs).all():
        raise ValueError("Empty prediction or unknown recognition label")
    base = pd.read_csv(root / "submissions/submission_bilstm_beam3.csv", dtype=str, keep_default_na=False)
    load_official_metric_module(data)._align(base, new, "sequence_id")
    tmp = output.with_suffix(".tmp")
    new.to_csv(tmp, index=False)
    if not pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(new):
        raise ValueError("CSV did not round-trip")
    tmp.replace(output)
    print(output, len(new), "rows")
    print("Changed relative to public 0.04410:", (new.prediction != base.prediction).groupby(new.task_type).sum().to_dict())


if __name__ == "__main__":
    main()
