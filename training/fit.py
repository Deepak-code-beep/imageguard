"""One validation-selected, regularized binary readout. Test labels never enter fitting."""

import csv
import hashlib
import json
from collections import Counter

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import confusion_matrix, roc_auc_score

from training.audit import Index, upstream
from training.features import CACHE, DATA, ROOT

FILES = [
    "cashbowman",
    "sdtrain",
    "modern",
    "tiny",
    "matched",
    "reserve",
    "validation",
    "opentrain",
    "opentrain2",
    "open",
    "reddit",
]
RESULTS = ROOT / "results"
COLS = [
    "digest",
    "label",
    "generator",
    "source",
    "role",
    "file_sha256",
    "phash",
    "width",
    "height",
]


def load():
    x = []
    rows = []
    for f in FILES:
        arr = np.load(CACHE / (f + ".npz"))
        with (CACHE / (f + ".csv")).open() as file:
            m = list(csv.reader(file))
        assert np.array_equal(np.asarray(m)[:, :6], arr["meta"]), f
        rows.extend(m)
        x.extend(arr["X"])
    # Some archives repeat a decoded image. Preserve one record for each inherited benchmark digest.
    m = np.asarray(rows)
    seen = set()
    ids = []
    for j, row in enumerate(m):
        if row[4] in ("test", "fresh", "reserve"):
            if row[0] in seen:
                continue
            seen.add(row[0])
        ids.append(j)
    assert len(seen) == 2374
    return np.asarray(x, dtype=np.float64)[ids], m[ids]


def split(m):
    original = upstream()
    idx = Index()
    seen = set()
    notes = [""] * len(m)
    role = m[:, 4]
    # Prioritize independent tests, then historical tests, then tuning, then fit.
    # The inherited model can have seen training rows. Drop upstream matches from
    # validation and independent evaluation; retain a paired legacy comparison.
    for part in ["external", "test", "fresh", "reserve", "calibration", "training"]:
        for i in np.where(role == part)[0]:
            d, y, g, s, r, sha, ph, w, h = m[i]
            val = int(ph, 16)
            match = original.match(val, sha)
            if match and part in ("external", "calibration"):
                notes[i] = "upstream_" + match
                continue
            repeat = idx.match(val, sha)
            if d in seen or repeat:
                notes[i] = "local_" + ("pixels" if d in seen else repeat)
                continue
            if match:
                notes[i] = "inherited_" + match
            seen.add(d)
            idx.add(val, sha)
    keep = np.asarray([not s.startswith(("upstream_", "local_")) for s in notes])
    with (RESULTS / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS + ["used", "audit"])
        for row, k, n in zip(m, keep, notes):
            w.writerow([*row, int(k), n])
    print("Audit", Counter(notes))
    return keep, np.array(notes)


def sample_weight(group, y):
    # Equalize the two classes per source and soften corpus-size imbalance.
    weight = np.zeros(len(y))
    for src in np.unique(group):
        mask = group == src
        for label in (0, 1):
            take = mask & (y == label)
            weight[take] = np.sqrt(mask.sum()) / max(1, take.sum())
    return weight / weight.sum()


def objective(v, X, y, w, offset, strength):
    z = X @ v + offset
    error = (expit(z) - y) * w
    reg = strength * v.copy()
    reg[-1] *= 0.05
    return w @ (np.logaddexp(0, z) - z * y) + 0.5 * (reg @ v), X.T @ error + reg


def choose(x, y, groups, fit, val, w0, b0):
    center = x[fit].mean(0)
    scale = np.maximum(x[fit].std(0), 1e-4) * np.sqrt(x.shape[1])
    z = np.column_stack([(x - center) / scale, np.ones(len(x))])
    prior = x @ w0 + b0
    wt = sample_weight(groups[fit], y[fit])
    wv = sample_weight(groups[val], y[val])
    trials = []
    best = None
    for strength in (2.0, 0.2, 0.05, 0.01, 0.002, 0.0004):
        ans = minimize(
            objective,
            np.zeros(z.shape[1]),
            args=(z[fit], y[fit], wt, prior[fit], strength),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 500},
        )
        assert ans.success, ans.message
        # Limit the average displacement of the pretrained margin on adaptation data.
        # Strong domain-specific shifts reduced cross-source recall in the pilot.
        change = np.sqrt(np.mean((z[fit] @ ans.x) ** 2))
        fraction = min(1.0, 0.35 / max(1e-12, change))
        delta = fraction * ans.x[:-1] / scale
        w = w0 + delta
        b = b0 + fraction * ans.x[-1] - center @ delta
        margin = x[val] @ w + b
        q = np.column_stack((margin, np.ones(len(margin))))
        cal = minimize(
            objective,
            np.array([1.0, 0.0]),
            args=(q, y[val], wv, 0.0, 0.0002),
            jac=True,
            bounds=[(0.15, 2.0), (0.0, 0.0)],
            method="L-BFGS-B",
        )
        assert cal.success
        slope, bias = cal.x
        raw = margin * slope + bias
        loss = float(wv @ (np.logaddexp(0, raw) - y[val] * raw))
        info = dict(
            regularization=strength,
            update_fraction=float(fraction),
            slope=float(slope),
            offset=float(bias),
            weighted_validation_logloss=loss,
            validation_accuracy=float(np.mean((raw >= 0) == y[val])),
        )
        trials.append(info)
        if best is None or loss < best[0]:
            best = (loss, w * slope, b * slope + bias, info)
    (RESULTS / "selection.json").write_text(json.dumps(trials, indent=2))
    return best[1:]


def metric(y, p):
    decision = p >= 0.5
    cm = confusion_matrix(y, decision, labels=[0, 1])
    decided = (p > 0.75) | (p < 0.25)
    hit = decision == y
    return dict(
        n=len(y),
        correct=int(hit.sum()),
        accuracy=float(hit.mean()),
        balanced_accuracy=float(np.mean(cm.diagonal() / cm.sum(1))),
        real_recall=float(cm[0, 0] / cm[0].sum()),
        ai_recall=float(cm[1, 1] / cm[1].sum()),
        confusion=cm.tolist(),
        roc_auc=float(roc_auc_score(y, p)),
        decided=int(decided.sum()),
        decided_correct=int(hit[decided].sum()),
        decided_accuracy=float(hit[decided].mean()) if decided.any() else None,
    )


def main():
    RESULTS.mkdir(exist_ok=True)
    x, m = load()
    keep, notes = split(m)
    y = m[:, 1].astype(int)
    source = m[:, 3]
    role = m[:, 4]
    fit = keep & (role == "training")
    val = keep & (role == "calibration")
    path = DATA / "low/model.safetensors"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "c09206330c97a759ff4d38cc9a05617928525ecdc0a8ebc1552ffc361bae1791"
    )
    weights = load_file(str(path))
    w0 = weights["head.weight"][0].numpy().astype(float) * 0.6352260751077209
    b0 = float(weights["head.bias"][0]) * 0.6352260751077209 - 0.2643220522904507
    w, b, selection = choose(x, y, source, fit, val, w0, b0)
    weights["head.weight"] = torch.tensor(w[None, :], dtype=torch.float32)
    weights["head.bias"] = torch.tensor([b], dtype=torch.float32)
    checkpoint = ROOT / "models/imageguard.pth"
    torch.save({"version": "IG4", "weights": weights}, checkpoint)
    p = (
        torch.nn.functional.linear(
            torch.tensor(x, dtype=torch.float32),
            weights["head.weight"],
            weights["head.bias"],
        )
        .flatten()
        .sigmoid()
        .numpy()
        .astype(float)
    )
    previous = {
        r["digest"]: float(r["score"])
        for r in csv.DictReader((ROOT / "training/baseline.csv").open())
    }
    history = np.isin(role, ["test", "fresh", "reserve"])
    external = role == "external"
    with (RESULTS / "predictions.csv").open("w", newline="") as file:
        wr = csv.writer(file)
        wr.writerow(COLS + ["score", "previous", "used", "audit"])
        for i in np.where(history | external)[0]:
            wr.writerow(
                [*m[i], p[i], previous.get(m[i, 0], ""), int(keep[i]), notes[i]]
            )
    groups = {
        "external": external & keep,
        "legacy": history,
        "legacy_screened": history & keep & (notes == ""),
        "original": role == "test",
        "web400": (role == "test") & (source == "cashbowman"),
    }
    for s in np.unique(source[history | external]):
        groups[s] = (source == s) & (history | (keep & external))
    out = {
        "selection": selection,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "train": int(fit.sum()),
        "validation": int(val.sum()),
        "train_ai": int(y[fit].sum()),
        "train_by_source": dict(Counter(source[fit])),
        "metrics": {},
    }
    for name, mask in groups.items():
        if len(np.unique(y[mask])) != 2:
            continue
        stats = metric(y[mask], p[mask])
        if (mask & history).any():
            stats["previous"] = metric(
                y[mask], np.array([previous[h] for h in m[mask, 0]])
            )
        out["metrics"][name] = stats
        print(
            name,
            stats["n"],
            stats["confusion"],
            round(stats["accuracy"], 4),
            round(stats["balanced_accuracy"], 4),
        )
    print(out["train"], out["validation"], selection)
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
