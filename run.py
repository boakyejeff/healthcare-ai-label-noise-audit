"""Clinical label noise audit on synthetic triage cases.

Built for a Batch 14 outreach follow-up (Dec 2026). Synthetic data only.
No patient data. Not past employment work.
Run: python3 run.py  (writes results.json and results.md)
"""
import json
from collections import Counter
from pathlib import Path
import numpy as np

SEED = 42
HERE = Path(__file__).resolve().parent

def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    po = float(np.mean(a == b))
    pe = 0.0
    for k in (0, 1):
        pe += float(np.mean(a == k)) * float(np.mean(b == k))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

def fleiss_kappa(labels):
    # labels: n x raters, binary
    n, r = labels.shape
    counts = np.stack([np.sum(labels == 0, axis=1), np.sum(labels == 1, axis=1)], axis=1)
    p_j = counts.sum(axis=0) / (n * r)
    pe = float(np.sum(p_j ** 2))
    p_i = (np.sum(counts ** 2, axis=1) - r) / (r * (r - 1))
    po = float(np.mean(p_i))
    return (po - pe) / (1 - pe)

def train_logistic(X, y, epochs=800, lr=0.3):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g) / len(y)
        b -= lr * float(np.mean(g))
    return w, b

def main():
    rng = np.random.default_rng(SEED)
    n = 1200
    case_types = rng.choice(
        ["clear", "borderline", "atypical", "low_quality"],
        size=n, p=[0.45, 0.25, 0.15, 0.15])
    # Latent severity drives the hidden true triage label (1 = urgent referral).
    severity = rng.normal(0, 1, n)
    severity += np.where(case_types == "atypical", 0.4, 0.0)
    true_label = (severity + rng.normal(0, 0.55, n) > 0.25).astype(int)
    # Observable features a model could use.
    img_score = severity + rng.normal(0, 0.7, n)
    img_score += np.where(case_types == "low_quality", rng.normal(0, 0.9, n), 0.0)
    symptom_score = severity + rng.normal(0, 0.8, n)
    age_band = rng.integers(0, 4, n) / 3.0
    X = np.column_stack([img_score, symptom_score, age_band])
    X = (X - X.mean(axis=0)) / X.std(axis=0)

    # Three synthetic raters. Flip probability depends on case type.
    flip_base = {"clear": 0.03, "borderline": 0.28, "atypical": 0.22, "low_quality": 0.18}
    rater_skill = [1.0, 1.25, 0.8]  # multiplier on flip probability
    raters = np.zeros((n, 3), dtype=int)
    for j, skill in enumerate(rater_skill):
        flip_p = np.array([min(0.49, flip_base[t] * skill) for t in case_types])
        flips = rng.random(n) < flip_p
        raters[:, j] = np.where(flips, 1 - true_label, true_label)
    majority = (raters.sum(axis=1) >= 2).astype(int)
    unanimous = np.all(raters == raters[:, [0]], axis=1)

    # Split, train a simple logistic model on majority labels only.
    idx = rng.permutation(n)
    train_idx, test_idx = idx[:800], idx[800:]
    w, b = train_logistic(X[train_idx], majority[train_idx].astype(float))
    p_test = 1 / (1 + np.exp(-(X[test_idx] @ w + b)))
    pred = (p_test >= 0.5).astype(int)

    def acc(a, c):
        return float(np.mean(np.asarray(a) == np.asarray(c)))

    # Disagreement clustering on the full set, model refit view via test set.
    disagree_test = pred != majority[test_idx]
    by_type = {}
    for t in ["clear", "borderline", "atypical", "low_quality"]:
        mask_all = case_types == t
        mask_test = case_types[test_idx] == t
        by_type[t] = {
            "n": int(mask_all.sum()),
            "share_pct": round(100 * float(mask_all.mean()), 1),
            "unanimous_pct": round(100 * float(unanimous[mask_all].mean()), 1),
            "majority_vs_true_pct": round(100 * acc(majority[mask_all], true_label[mask_all]), 1),
            "test_n": int(mask_test.sum()),
            "model_vs_majority_disagree_pct": round(100 * float(disagree_test[mask_test].mean()), 1) if mask_test.sum() else None,
        }

    total_disagree = int(disagree_test.sum())
    cluster_share = {}
    for t in by_type:
        mask_test = case_types[test_idx] == t
        cluster_share[t] = round(100 * float(np.sum(disagree_test & mask_test)) / total_disagree, 1) if total_disagree else 0.0

    results = {
        "seed": SEED,
        "data": "synthetic only, no patient data",
        "n_cases": n,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "urgent_share_true_pct": round(100 * float(true_label.mean()), 1),
        "pairwise_kappa": {
            "rater1_rater2": round(cohen_kappa(raters[:, 0], raters[:, 1]), 3),
            "rater1_rater3": round(cohen_kappa(raters[:, 0], raters[:, 2]), 3),
            "rater2_rater3": round(cohen_kappa(raters[:, 1], raters[:, 2]), 3),
        },
        "fleiss_kappa_all_raters": round(float(fleiss_kappa(raters)), 3),
        "unanimous_pct": round(100 * float(unanimous.mean()), 1),
        "majority_vs_true_accuracy_pct": round(100 * acc(majority, true_label), 1),
        "single_rater_vs_true_accuracy_pct": [round(100 * acc(raters[:, j], true_label), 1) for j in range(3)],
        "model_vs_majority_test_accuracy_pct": round(100 * acc(pred, majority[test_idx]), 1),
        "model_vs_true_test_accuracy_pct": round(100 * acc(pred, true_label[test_idx]), 1),
        "majority_vs_true_test_accuracy_pct": round(100 * acc(majority[test_idx], true_label[test_idx]), 1),
        "accuracy_ceiling_note": "A model scored against majority labels cannot honestly claim accuracy above the majority label agreement with the hidden truth on the same cases.",
        "model_disagreements_test": total_disagree,
        "disagreement_share_by_case_type_pct": cluster_share,
        "by_case_type": by_type,
        "audit_checklist": [
            "Report inter-rater kappa overall and by case type before training.",
            "Keep a hidden adjudicated set that no rater majority can contaminate.",
            "Cluster model versus label disagreements by case type, image quality, and site.",
            "Quote accuracy against the adjudicated set, with the label ceiling stated.",
            "Route borderline and low quality cases to adjudication, not majority vote.",
        ],
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    lines = [
        "# Results (synthetic data only, no patient data)", "",
        f"- Cases: {n} (train {len(train_idx)}, test {len(test_idx)}), seed {SEED}",
        f"- Fleiss kappa, 3 raters: {results['fleiss_kappa_all_raters']}",
        f"- Pairwise kappa: {results['pairwise_kappa']}",
        f"- Unanimous rater agreement: {results['unanimous_pct']}% of {n} cases",
        f"- Majority label vs hidden truth: {results['majority_vs_true_accuracy_pct']}% of {n} cases",
        f"- Model vs majority labels (test): {results['model_vs_majority_test_accuracy_pct']}% of {len(test_idx)} cases",
        f"- Model vs hidden truth (test): {results['model_vs_true_test_accuracy_pct']}% of {len(test_idx)} cases",
        f"- Majority vs hidden truth (test, the ceiling): {results['majority_vs_true_test_accuracy_pct']}% of {len(test_idx)} cases",
        f"- Model disagreements: {total_disagree} of {len(test_idx)} test cases, share by type {cluster_share}",
        "", "## By case type", "",
        "| Type | n | Unanimous % | Majority vs truth % | Model disagreement % (test) |",
        "|---|---|---|---|---|",
    ]
    for t, d in by_type.items():
        lines.append(f"| {t} | {d['n']} | {d['unanimous_pct']} | {d['majority_vs_true_pct']} | {d['model_vs_majority_disagree_pct']} |")
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
