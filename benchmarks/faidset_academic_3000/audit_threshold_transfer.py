"""CPU-only verification and threshold-transfer audit for the 3,000-excerpt FAIDSet academic benchmark.

Runs with Python, NumPy, and scikit-learn (zero GPU required; never fits model weights):
1. Verifies all 4 frozen dataset SHA-256 checksums in `protocol.json` and exact 3,000 ID / hash parity
   between `dataset/faidset_vi_3000.jsonl` and `results/faidset_predictions.jsonl` (or `results_full/`).
2. Recomputes pooled (1,000 human-written vs. 1,000 AI-generated), length-balanced (409 vs. 409),
   generator-stratified (250 AI per family), and three-class collaborative metrics at the three
   SoftwareX 2026 fixed news thresholds, plus historical VietBinoculars 2025 thresholds for comparison.
3. Executes and archives the deterministic five-fold stratified row-level internal recalibration check
   (`StratifiedKFold(n_splits=5, shuffle=True, random_state=20261209)`) using the exact majority-vote
   order statistic `sorted(chunk_scores)[len(chunk_scores) // 2] < cutoff`, writing fold assignments,
   cutoffs, and out-of-fold predictions to `internal_5fold_recalibration.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

HISTORICAL_VIETBINOCULARS_THRESHOLDS = {
    "vietbinoculars_2025_youden": 0.8607142567634583,
    "vietbinoculars_2025_closest_point": 0.8728813529014587,
    "vietbinoculars_2025_tpr_at_0.06pct_fpr": 0.7023,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def majority_vote_ai(record: dict, cutoff: float) -> bool:
    scores = record["chunk_scores"]
    return 2 * sum(s < cutoff for s in scores) > len(scores)


def evaluate_subset(records: list[dict], thresholds: dict[str, float]) -> dict:
    y = np.array([r["label"] == "LLM-generated" for r in records], dtype=bool)
    mean_scores = np.array([r["mean_score"] for r in records], dtype=np.float64)
    auroc = float(roc_auc_score(y, -mean_scores))
    out = {"n": int(len(y)), "n_human": int((~y).sum()), "n_ai": int(y.sum()), "mean_score_auroc": round(auroc, 4), "thresholds": {}}
    for name, cutoff in thresholds.items():
        pred = np.array([majority_vote_ai(r, cutoff) for r in records], dtype=bool)
        fp = int((pred & ~y).sum())
        fn = int((~pred & y).sum())
        fpr = float(pred[~y].mean())
        rec = float(pred[y].mean())
        mf1 = float(f1_score(y, pred, average="macro"))
        out["thresholds"][name] = {
            "cutoff": cutoff,
            "fp": fp,
            "fn": fn,
            "human_fpr": round(fpr, 4),
            "ai_recall": round(rec, 4),
            "macro_f1": round(mf1, 4),
        }
    return out


def main() -> None:
    base = Path(__file__).resolve().parent
    default_results = base / "results" if (base / "results" / "faidset_predictions.jsonl").is_file() else base / "results_full"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=base / "dataset")
    parser.add_argument("--results-dir", type=Path, default=default_results)
    parser.add_argument("--fold-output", type=Path, default=None)
    args = parser.parse_args()

    dataset_dir: Path = args.dataset_dir
    results_dir: Path = args.results_dir
    fold_output: Path = args.fold_output or (results_dir / "internal_5fold_recalibration.json")

    protocol = json.loads((dataset_dir / "protocol.json").read_text(encoding="utf-8"))
    out_hashes = protocol["outputs"]
    expected_hashes = {
        "faidset_vi_3000.jsonl": out_hashes["faidset_vi_3000_sha256"],
        "manifest.csv": out_hashes["manifest_sha256"],
        "pilot_30_ids.json": out_hashes["pilot_30_ids_sha256"],
        "length_balanced_ids.json": out_hashes["length_balanced_ids_sha256"],
        "vi_filter_audit_sample.json": out_hashes["vi_filter_audit_sample_sha256"],
    }
    for fname, exp_sha in expected_hashes.items():
        got_sha = sha256_file(dataset_dir / fname)
        assert got_sha == exp_sha, f"Checksum mismatch on {fname}: expected {exp_sha}, got {got_sha}"

    rows = read_jsonl(results_dir / "faidset_predictions.jsonl")
    source_rows = read_jsonl(dataset_dir / "faidset_vi_3000.jsonl")
    source = {r["id"]: r for r in source_rows}
    assert len(rows) == len({r["id"] for r in rows}) == len(source) == 3000
    for r in rows:
        src = source[r["id"]]
        assert all(r[k] == src[k] for k in ("label", "model", "preprocessed_sha256", "num_tokens"))

    # Keep deterministic evaluation order matching dataset/faidset_vi_3000.jsonl
    row_by_id = {r["id"]: r for r in rows}
    ordered_rows = [row_by_id[src["id"]] for src in source_rows]

    class_counts = Counter(r["label"] for r in ordered_rows)
    multi_chunk = sum(r["num_chunks"] > 1 for r in ordered_rows)
    print(f"Verified 5 dataset checksums and 3,000 predictions | classes={dict(class_counts)} | multi_chunk={multi_chunk}")

    metrics_json = json.loads((results_dir / "faidset_metrics.json").read_text(encoding="utf-8"))
    now_thresholds: dict[str, float] = metrics_json["thresholds"]
    all_thresholds = {**now_thresholds, **HISTORICAL_VIETBINOCULARS_THRESHOLDS}

    lb_spec = json.loads((dataset_dir / "length_balanced_ids.json").read_text(encoding="utf-8"))
    lb_ids = set(lb_spec["human_ids"] + lb_spec["ai_ids"])
    binary = [r for r in ordered_rows if r["label"] in ("human-written", "LLM-generated")]
    binary_lb = [r for r in binary if r["id"] in lb_ids]

    pooled_eval = evaluate_subset(binary, all_thresholds)
    lb_eval = evaluate_subset(binary_lb, all_thresholds)

    # Assert exact parity with archived faidset_metrics.json on the 3 SoftwareX 2026 thresholds
    assert pooled_eval["mean_score_auroc"] == metrics_json["binary_pooled_1to1"]["mean_score_auroc"]
    assert lb_eval["mean_score_auroc"] == metrics_json["binary_length_balanced_25tok_groups"]["mean_score_auroc"]
    for tname in now_thresholds:
        got_p = pooled_eval["thresholds"][tname]
        exp_p = metrics_json["binary_pooled_1to1"]["by_threshold"][tname]
        assert (got_p["fp"], got_p["fn"], got_p["macro_f1"]) == (exp_p["fp"], exp_p["fn"], exp_p["macro_f1"])

    print(f"Pooled binary (n={pooled_eval['n']}): Mean-score AUROC = {pooled_eval['mean_score_auroc']:.4f}")
    for name, vals in pooled_eval["thresholds"].items():
        print(
            f"  {name:38s} cutoff={vals['cutoff']:.4f} | FP={vals['fp']:3d} FN={vals['fn']:3d} | "
            f"FPR={vals['human_fpr']*100:5.2f}% Recall={vals['ai_recall']*100:6.2f}% Macro-F1={vals['macro_f1']:.4f}"
        )

    print(f"Length-balanced (n={lb_eval['n']}): Mean-score AUROC = {lb_eval['mean_score_auroc']:.4f}")
    for name in now_thresholds:
        vals = lb_eval["thresholds"][name]
        print(
            f"  {name:38s} cutoff={vals['cutoff']:.4f} | FP={vals['fp']:3d} FN={vals['fn']:3d} | "
            f"FPR={vals['human_fpr']*100:5.2f}% Recall={vals['ai_recall']*100:6.2f}% Macro-F1={vals['macro_f1']:.4f}"
        )

    for gen in ("deepseek", "llama", "gpt", "gemini"):
        sub = [r for r in binary if r["model"] in (gen, "human")]
        auroc_g = roc_auc_score([r["model"] == gen for r in sub], [-r["mean_score"] for r in sub])
        print(f"Generator {gen:8s} vs 1,000 human: Mean-score AUROC = {auroc_g:.4f}")

    collab_rows = [r for r in ordered_rows if "collaborative" in r["label"]]
    for name, cutoff in now_thresholds.items():
        flagged = sum(majority_vote_ai(r, cutoff) for r in collab_rows)
        print(f"Collaborative flagged @ {name:14s}: {flagged}/1000 ({flagged / 10.0:.2f}%)")

    # Deterministic 5-fold stratified row-level internal recalibration check.
    # For K chunks, strict majority (2 * sum(s < t) > K) holds iff sorted(chunk_scores)[K // 2] < t.
    order_scores = np.array([sorted(r["chunk_scores"])[len(r["chunk_scores"]) // 2] for r in binary], dtype=np.float64)
    y = np.array([r["label"] == "LLM-generated" for r in binary], dtype=bool)
    pred = np.zeros(len(y), dtype=bool)
    cutoffs: list[float] = []
    folds_meta: list[dict] = []
    oof_records: list[dict] = []

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261209)
    for fold_idx, (tr, te) in enumerate(skf.split(order_scores, y)):
        cutoff = float(np.quantile(order_scores[tr][~y[tr]], 0.05))
        cutoffs.append(cutoff)
        fold_pred = order_scores[te] < cutoff
        pred[te] = fold_pred
        assert all(bool(fold_pred[j]) == majority_vote_ai(binary[idx], cutoff) for j, idx in enumerate(te))
        te_fp = int((fold_pred & ~y[te]).sum())
        te_fn = int((~fold_pred & y[te]).sum())
        folds_meta.append(
            {
                "fold": fold_idx,
                "cutoff": round(cutoff, 6),
                "n_train_human": int((~y[tr]).sum()),
                "n_train_ai": int(y[tr].sum()),
                "n_test_human": int((~y[te]).sum()),
                "n_test_ai": int(y[te].sum()),
                "test_fp": te_fp,
                "test_fn": te_fn,
                "train_ids": [binary[i]["id"] for i in tr],
                "test_ids": [binary[i]["id"] for i in te],
            }
        )
        for j, idx in enumerate(te):
            oof_records.append(
                {
                    "id": binary[idx]["id"],
                    "fold": fold_idx,
                    "label": binary[idx]["label"],
                    "order_stat_score": round(float(order_scores[idx]), 6),
                    "fold_cutoff": round(cutoff, 6),
                    "predicted_ai": bool(fold_pred[j]),
                }
            )

    oof_fp = int((pred & ~y).sum())
    oof_fn = int((~pred & y).sum())
    oof_fpr = float(pred[~y].mean())
    oof_rec = float(pred[y].mean())
    oof_mf1 = float(f1_score(y, pred, average="macro"))
    cutoff_mean = float(np.mean(cutoffs))
    cutoff_sd_sample = float(np.std(cutoffs, ddof=1))

    fold_artifact = {
        "description": (
            "Internal five-fold stratified row-level cross-validation on 1,000 human-written and "
            "1,000 AI-generated FAIDSet Vietnamese academic excerpts. Each fold selects its cutoff "
            "from the 5th percentile of training human-written upper-middle chunk scores without using AI labels."
        ),
        "caveat": (
            "Row-level internal validation on FAIDSet; public FAIDSet files omit source-document IDs, "
            "so domain-specific thresholds still require external validation on independent source documents."
        ),
        "n_splits": 5,
        "shuffle": True,
        "random_state": 20261209,
        "human_quantile": 0.05,
        "majority_order_statistic": "sorted(chunk_scores)[len(chunk_scores) // 2] < cutoff",
        "cutoff_mean": round(cutoff_mean, 4),
        "cutoff_sample_sd_ddof1": round(cutoff_sd_sample, 4),
        "cutoffs_by_fold": [round(c, 6) for c in cutoffs],
        "oof_n_human": int((~y).sum()),
        "oof_n_ai": int(y.sum()),
        "oof_fp": oof_fp,
        "oof_fn": oof_fn,
        "oof_human_fpr": round(oof_fpr, 4),
        "oof_ai_recall": round(oof_rec, 4),
        "oof_macro_f1": round(oof_mf1, 4),
        "historical_vietbinoculars_2025_comparison_pooled_1to1": {
            k: pooled_eval["thresholds"][k] for k in HISTORICAL_VIETBINOCULARS_THRESHOLDS
        },
        "folds": folds_meta,
        "oof_predictions": oof_records,
    }
    fold_output.parent.mkdir(parents=True, exist_ok=True)
    fold_output.write_text(json.dumps(fold_artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Internal row-level 5-fold CV (seed=20261209): cutoff={cutoff_mean:.4f} ± {cutoff_sd_sample:.4f} (ddof=1) | "
        f"FP={oof_fp}/1000 ({oof_fpr*100:.2f}%) | FN={oof_fn}/1000 (Recall={oof_rec*100:.2f}%) | "
        f"Macro-F1={oof_mf1:.4f} -> saved {fold_output}"
    )


if __name__ == "__main__":
    main()
