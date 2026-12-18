"""Train an episodic sign recognizer and compare it with the current finals baseline."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from finals_motion_match import DATA, FINALS, OUT, describe
from aida_nsl.data.aida_dataset import load_aida_tables
from aida_nsl.data.splits import make_cv_splits
from aida_nsl.training.metrics import compute_track2_metrics, load_official_metric_module


class MotionEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.frames = nn.Sequential(nn.Conv1d(channels, 128, 3, padding=1), nn.GroupNorm(8, 128),
                                    nn.GELU(), nn.Conv1d(128, 96, 3, padding=1), nn.GELU())
        self.embed = nn.Linear(96 * 4, 128)

    def forward(self, x):
        h = self.frames(x.transpose(1, 2))
        pooled = F.adaptive_avg_pool1d(h, 4).flatten(1)
        return F.normalize(self.embed(pooled), dim=1)


def augment(x):
    n, t, d = x.shape
    speed = torch.empty(n, 1, device=x.device).uniform_(0.8, 1.2)
    offset = torch.empty_like(speed).uniform_(-1.5, 1.5)
    time = torch.arange(t, device=x.device) - (t - 1) / 2
    pos = (speed * time + (t - 1) / 2 + offset).clamp(0, t - 1)
    lo = pos.long()
    batch = torch.arange(n, device=x.device)[:, None]
    warped = torch.lerp(x[batch, lo], x[batch, (lo + 1).clamp_max(t - 1)], (pos - lo).unsqueeze(-1))
    keep = torch.rand(n, 1, d, device=x.device) > 0.12
    return warped * keep + torch.randn_like(warped) * 0.05


def fit(bank, query, clips, device, steps, save=None):
    assert set(bank.sequence_id).isdisjoint(query.sequence_id)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    def tensor(frame):
        return torch.from_numpy(np.stack([clips[p] for p in frame.path])).to(device)
    x = tensor(bank)
    mean = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(0.015)
    x = ((x - mean) / scale).clamp(-6, 6)
    model = MotionEncoder(x.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    groups = list(bank.groupby("label_id").indices.values())
    weights = np.array([4 if len(g) > 1 else 1 for g in groups], dtype=float)
    target = torch.arange(64, device=device)
    for step in range(steps):
        episode = rng.choice(len(groups), 64, replace=False, p=weights / weights.sum())
        pairs = np.array([rng.choice(groups[i], 2, replace=len(groups[i]) == 1) for i in episode])
        left, right = model(augment(x[pairs[:, 0]])), model(augment(x[pairs[:, 1]]))
        logits = left @ right.T / 0.08
        loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 250 == 0:
            print(f"Step {step+1}/{steps} loss {loss.item():.3f}", flush=True)
    model.eval()
    with torch.no_grad():
        refs = torch.cat([model(chunk) for chunk in x.split(64)])
        labels = torch.tensor(bank.label_id.to_numpy(), device=device)
        centers = refs.new_zeros((int(labels.max())+1, refs.shape[1]))
        centers.index_add_(0, labels, refs)
        centers = F.normalize(centers)
        query_x = ((tensor(query) - mean) / scale).clamp(-6, 6)
        preds = (torch.cat([model(chunk) for chunk in query_x.split(64)]) @ centers.T).argmax(1)
    if save:
        torch.save(dict(model=model.state_dict(), mean=mean, scale=scale, centers=centers), save)
    return preds.cpu().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1500)
    steps = parser.parse_args().steps
    if steps < 1:
        parser.error("--steps must be positive")
    _, train, test, signs = load_aida_tables(DATA)
    _, old, former, old_map = load_aida_tables("aida-2026-nsl-semifinal")
    assert signs == old_map
    labels = {i: s for s, i in signs.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    folder = FINALS / "fewshot"
    folder.mkdir(exist_ok=True)
    recognition = test[test.task_type == "recognition"]
    print(f"Preparing motion features on {device}", flush=True)
    clips = {p: describe(p) for p in pd.concat([train.path, recognition.path]).unique()}
    splits = make_cv_splits(train, strategy="multishot_cv", seed=42)
    runs = [(f"fold{i}", train.iloc[a], train.iloc[b]) for i, (a,b) in enumerate(splits[:2])]
    runs.append(("former_semifinal_test", old, train[train.sequence_id.isin(former.sequence_id)]))
    baseline = json.loads((OUT / "pair_validation.json").read_text())
    scores = {}
    for name, bank, query in runs:
        print(f"Training {name}", flush=True)
        words = [labels[i] for i in fit(bank, query, clips, device, steps)]
        scores[name] = compute_track2_metrics(words, query.sign.tolist(), data_dir=DATA)["t2_score"]
        print(name, "few-shot", scores[name], "current", baseline[name]["combined"]["score"], flush=True)
    (folder / "validation.json").write_text(json.dumps(scores, indent=2))
    if not all(scores[k] > baseline[k]["combined"]["score"] for k in scores):
        print("Validation completed. Current submission retained.", flush=True)
        return
    ids = fit(train, recognition, clips, device, steps, folder / "model.pt")
    base = pd.read_csv(OUT / "submission_bilstm_fourth.csv", keep_default_na=False)
    assert base[["sequence_id","task_type"]].equals(test[["sequence_id","task_type"]])
    sub = base.copy()
    sub.loc[sub.task_type == "recognition", "prediction"] = [labels[i] for i in ids]
    load_official_metric_module(DATA)._align(base, sub, "sequence_id")
    sub.to_csv(folder / "submission_fewshot.csv", index=False)
    print("Saved", folder / "submission_fewshot.csv", flush=True)


if __name__ == "__main__":
    main()
