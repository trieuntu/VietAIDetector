"""Build a deterministic 3,000-sample Vietnamese academic benchmark from FAIDSet test.jsonl.

Selection protocol:
- Source: Hugging Face ngocminhta/FAIDSet (test.jsonl, MIT license).
- Language filter: Vietnamese diacritic character ratio > 0.04 computed on
  unicodedata.normalize("NFC", text).casefold() (raw text preserved unchanged for scoring).
  Threshold refined from 0.03 to 0.04 based on manual audit of all borderline rows in [0.005, 0.06],
  which found 6/6 rows in (0.03, 0.04] were English text/tables and 0/16 rows <= 0.04 were Vietnamese prose.
- Preprocessing: Exact 3-step VietAIDetector pipeline matching preprocessing/normalizer.py
  and benchmarks/human_news_60/common.py:
    1) DEHYPHEN_RE de-hyphenation
    2) TextNormalizer.filter_paragraphs() (drops <5-word or >50% special-char paragraphs)
    3) TextNormalizer.normalize() per surviving paragraph, joined by newline
- Deduplication: exact preprocessed-text SHA-256 deduplication (first occurrence kept).
- Minimum length: >= 64 PhoGPT BPE tokens (matches VietAIDetector MINIMUM_TOKENS).
- Stratified main benchmark (seed=20261209, N=3,000):
    * 1,000 human-written
    * 1,000 LLM-generated (250 each from deepseek, gemini, gpt, llama)
    * 1,000 human–LLM collaborative (250 each from deepseek, gemini, gpt, llama)
- Subsets defined before scoring (frozen before any detector scoring):
    * length_balanced_ids.json: equal counts of human-written and LLM-generated per
      25-token bin across [100, 399] (two length-balanced groups, not matched source pairs).
    * pilot_30_ids.json: stratified 30-sample pilot subset (10 per class, covering all 4 LLM families).
    * vi_filter_audit_sample.json: borderline [0.01, 0.05] plus random samples on both sides of 0.03
      for manual inspection of false keeps and false rejects.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

# Lowercase Vietnamese diacritic letters (matched on NFC + casefold text so uppercase is never missed)
VI_DIACRITICS_LOWER_RE = re.compile(
    r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]"
)
MODELS = ("deepseek", "gemini", "gpt", "llama")
LABELS = ("human-written", "LLM-generated", "human–LLM collaborative")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def vi_diacritic_ratio(raw_text: str) -> float:
    """Compute Vietnamese diacritic ratio on NFC-normalized, casefolded text."""
    if not raw_text:
        return 0.0
    folded = unicodedata.normalize("NFC", raw_text).casefold()
    if not folded:
        return 0.0
    return len(VI_DIACRITICS_LOWER_RE.findall(folded)) / len(folded)


def length_bin(num_tokens: int) -> str:
    if num_tokens < 100:
        return "64-99"
    if num_tokens <= 200:
        return "100-200"
    if num_tokens <= 400:
        return "201-400"
    if num_tokens <= 650:
        return "401-650"
    return ">650"


def exact_app_preprocess(raw_text: str, normalizer, dehyphen_re) -> str:
    """Exact 3-step preprocessing matching TextNormalizer.preprocess() and human_news_60/common.py."""
    dehyphened = dehyphen_re.sub(r"\1\2", raw_text)
    paragraphs = normalizer.filter_paragraphs(dehyphened)
    paragraphs = [normalizer.normalize(p) for p in paragraphs]
    return "\n".join(paragraphs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Path to FAIDSet test.jsonl")
    parser.add_argument("--repo", type=Path, required=True, help="Path to official VietAIDetector repo")
    parser.add_argument("--output", type=Path, required=True, help="Output dataset directory")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--min-tokens", type=int, default=64)
    parser.add_argument("--diacritic-threshold", type=float, default=0.04)
    args = parser.parse_args()

    if args.per_class % len(MODELS) != 0:
        raise ValueError("--per-class must be divisible by 4 (the 4 LLM families).")
    per_model = args.per_class // len(MODELS)

    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    from preprocessing.normalizer import TextNormalizer
    from preprocessing.text_utils import DEHYPHEN_RE
    from tokenizers import Tokenizer

    tok_path = repo / "benchmarks/concatenated_news/inputs/phogpt-tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    normalizer = TextNormalizer()

    seen_norm = set()
    audit = Counter()
    pools: dict[tuple[str, str], list[dict]] = {}

    # Collect language-filter audit pools on both sides of the threshold
    borderline_below: list[dict] = []  # 0.005 <= ratio <= threshold
    borderline_above: list[dict] = []  # threshold < ratio <= 0.06
    all_kept_lang: list[dict] = []
    all_rejected_lang: list[dict] = []

    with args.input.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue
            audit["total_test_rows"] += 1
            row = json.loads(line)
            raw_text = row.get("text", "")
            ratio = vi_diacritic_ratio(raw_text)
            audit_entry = {
                "id": str(row["id"]),
                "label": row["label"],
                "model": row["model"],
                "ratio": round(ratio, 5),
                "chars": len(raw_text),
                "preview": raw_text[:280].replace("\n", " "),
            }

            if ratio <= args.diacritic_threshold:
                audit["excluded_non_vi"] += 1
                all_rejected_lang.append(audit_entry)
                if ratio >= 0.005:
                    borderline_below.append(audit_entry)
                continue

            audit["vi_rows"] += 1
            all_kept_lang.append(audit_entry)
            if ratio <= 0.06:
                borderline_above.append(audit_entry)

            cleaned = exact_app_preprocess(raw_text, normalizer, DEHYPHEN_RE)
            if not cleaned:
                audit["excluded_empty_after_preprocess"] += 1
                continue

            norm_hash = sha256_bytes(cleaned.encode("utf-8"))
            if norm_hash in seen_norm:
                audit["excluded_duplicate_preprocessed"] += 1
                continue
            seen_norm.add(norm_hash)

            num_tokens = len(tokenizer.encode(cleaned, add_special_tokens=False).ids)
            if num_tokens < args.min_tokens:
                audit[f"excluded_short_{row['label']}"] += 1
                continue

            label = row["label"]
            model = row["model"]
            audit[f"eligible_{label}"] += 1
            pools.setdefault((label, model), []).append(
                {
                    "id": str(row["id"]),
                    "source_line": line_idx,
                    "label": label,
                    "model": model,
                    "text": raw_text,
                    "num_words_preprocessed": len(cleaned.split()),
                    "num_tokens": num_tokens,
                    "length_bin": length_bin(num_tokens),
                    "diacritic_ratio": round(ratio, 5),
                    "text_sha256": sha256_bytes(raw_text.encode("utf-8")),
                    "preprocessed_sha256": norm_hash,
                }
            )

    rng = random.Random(args.seed)
    selected: list[dict] = []

    # 1. Human-written
    human_pool = sorted(pools[("human-written", "human")], key=lambda x: x["id"])
    if len(human_pool) < args.per_class:
        raise ValueError(f"Only {len(human_pool)} eligible human-written samples (< {args.per_class}).")
    selected.extend(rng.sample(human_pool, args.per_class))

    # 2. LLM-generated and human–LLM collaborative (balanced across 4 LLM families)
    for label in ("LLM-generated", "human–LLM collaborative"):
        for model in MODELS:
            pool = sorted(pools[(label, model)], key=lambda x: x["id"])
            if len(pool) < per_model:
                raise ValueError(f"Only {len(pool)} eligible samples for ({label}, {model}) (< {per_model}).")
            selected.extend(rng.sample(pool, per_model))

    # Deterministic shuffled evaluation order so classes/models are interleaved
    rng.shuffle(selected)

    args.output.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output / "faidset_vi_3000.jsonl"
    manifest_path = args.output / "manifest.csv"
    pilot_ids_path = args.output / "pilot_30_ids.json"
    lb_ids_path = args.output / "length_balanced_ids.json"
    filter_audit_path = args.output / "vi_filter_audit_sample.json"
    protocol_path = args.output / "protocol.json"

    with jsonl_path.open("w", encoding="utf-8") as out_f:
        for idx, item in enumerate(selected):
            record = {"eval_index": idx, **item}
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    manifest_fields = [
        "eval_index", "id", "source_line", "label", "model",
        "num_words_preprocessed", "num_tokens", "length_bin", "diacritic_ratio",
        "text_sha256", "preprocessed_sha256",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=manifest_fields)
        writer.writeheader()
        for idx, item in enumerate(selected):
            writer.writerow({"eval_index": idx, **{k: item[k] for k in manifest_fields if k != "eval_index"}})

    # Define stratified 30-sample pilot IDs before scoring (10 human, 10 LLM-generated, 10 collaborative)
    rng_pilot = random.Random(args.seed + 1)
    pilot_ids: list[str] = []
    human_sel = sorted([x["id"] for x in selected if x["label"] == "human-written"])
    pilot_ids.extend(rng_pilot.sample(human_sel, 10))
    # 3+3+2+2 = 10 across the 4 LLM families for each of the two LLM classes
    quotas = {"deepseek": 3, "gemini": 3, "gpt": 2, "llama": 2}
    for label in ("LLM-generated", "human–LLM collaborative"):
        for m, q in quotas.items():
            cand = sorted([x["id"] for x in selected if x["label"] == label and x["model"] == m])
            pilot_ids.extend(rng_pilot.sample(cand, q))
    rng_pilot.shuffle(pilot_ids)
    pilot_payload = {
        "seed": args.seed + 1,
        "count": len(pilot_ids),
        "description": "Stratified 30-sample pilot subset (10 human-written, 10 LLM-generated, 10 human–LLM collaborative across all 4 LLM families).",
        "ids": pilot_ids,
    }
    pilot_ids_path.write_text(json.dumps(pilot_payload, indent=2) + "\n", encoding="utf-8")

    # Define exact 25-token length-balanced sensitivity groups across [100, 399] before scoring
    rng_lb = random.Random(args.seed + 2)
    lb_bins = {}
    lb_human_ids: list[str] = []
    lb_ai_ids: list[str] = []
    for lo in range(100, 400, 25):
        hi = lo + 24
        h_bin = sorted(
            [x["id"] for x in selected if x["label"] == "human-written" and lo <= x["num_tokens"] <= hi]
        )
        a_bin = sorted(
            [x["id"] for x in selected if x["label"] == "LLM-generated" and lo <= x["num_tokens"] <= hi]
        )
        k = min(len(h_bin), len(a_bin))
        chosen_h = rng_lb.sample(h_bin, k) if k > 0 else []
        chosen_a = rng_lb.sample(a_bin, k) if k > 0 else []
        lb_human_ids.extend(chosen_h)
        lb_ai_ids.extend(chosen_a)
        lb_bins[f"{lo}-{hi}"] = {
            "available_human": len(h_bin),
            "available_ai": len(a_bin),
            "selected_per_class": k,
        }
    # Note: description text is kept verbatim to preserve the frozen pre-scoring SHA-256 in protocol.json;
    # "independent samples" below denotes separate unpaired class draws per bin, not source-document independence.
    lb_payload = {
        "seed": args.seed + 2,
        "description": (
            "Two length-balanced groups (human-written vs LLM-generated) with equal sample counts "
            "within each 25-token bin across [100, 399]. Documents in the same bin are independent "
            "samples and are not paired by topic or source document."
        ),
        "n_per_class": len(lb_human_ids),
        "n_total": len(lb_human_ids) + len(lb_ai_ids),
        "bins": lb_bins,
        "human_ids": lb_human_ids,
        "ai_ids": lb_ai_ids,
    }
    lb_ids_path.write_text(json.dumps(lb_payload, indent=2) + "\n", encoding="utf-8")

    # Save deterministic Vietnamese-filter audit sample around the configured diacritic threshold
    rng_aud = random.Random(args.seed + 3)
    audit_payload = {
        "threshold": args.diacritic_threshold,
        "seed": args.seed + 3,
        "counts": {
            "total_kept_above_threshold": len(all_kept_lang),
            "total_rejected_le_threshold": len(all_rejected_lang),
            "borderline_below_0_005_to_threshold": len(borderline_below),
            "borderline_above_threshold_to_0_06": len(borderline_above),
        },
        "borderline_below_all": sorted(borderline_below, key=lambda x: -x["ratio"]),
        "borderline_above_all": sorted(borderline_above, key=lambda x: x["ratio"]),
        "random_50_kept": rng_aud.sample(all_kept_lang, min(50, len(all_kept_lang))),
        "random_50_rejected": rng_aud.sample(all_rejected_lang, min(50, len(all_rejected_lang))),
    }
    filter_audit_path.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Class summaries
    class_summary = {}
    for label in LABELS:
        sub = [x for x in selected if x["label"] == label]
        toks = sorted(x["num_tokens"] for x in sub)
        class_summary[label] = {
            "count": len(sub),
            "by_model": dict(sorted(Counter(x["model"] for x in sub).items())),
            "tokens_min": toks[0],
            "tokens_median": statistics.median(toks),
            "tokens_mean": round(statistics.mean(toks), 2),
            "tokens_max": toks[-1],
            "count_100_400_tokens": sum(1 for t in toks if 100 <= t <= 400),
            "count_gt_650_tokens": sum(1 for t in toks if t > 650),
        }

    protocol = {
        "source_dataset": "ngocminhta/FAIDSet (test.jsonl)",
        "license": "MIT",
        "paper": "FAID: Fine-Grained AI-Generated Text Detection Using Multi-Task Auxiliary and Multi-Level Contrastive Learning (EACL 2026)",
        "preprocessing": "Exact 3-step VietAIDetector pipeline: DEHYPHEN_RE -> filter_paragraphs -> normalize -> join(\\n)",
        "language_filter": f"NFC + casefold Vietnamese diacritic ratio > {args.diacritic_threshold} (raw text unmodified for scoring)",
        "input_sha256": sha256_file(args.input),
        "tokenizer_sha256": sha256_file(tok_path),
        "seed": args.seed,
        "diacritic_threshold": args.diacritic_threshold,
        "min_tokens": args.min_tokens,
        "total_selected": len(selected),
        "length_balanced_25tok_per_class": len(lb_human_ids),
        "pilot_count": len(pilot_ids),
        "audit": dict(sorted(audit.items())),
        "class_summary": class_summary,
        "outputs": {
            "faidset_vi_3000_sha256": sha256_file(jsonl_path),
            "manifest_sha256": sha256_file(manifest_path),
            "pilot_30_ids_sha256": sha256_file(pilot_ids_path),
            "length_balanced_ids_sha256": sha256_file(lb_ids_path),
            "vi_filter_audit_sample_sha256": sha256_file(filter_audit_path),
        },
    }
    protocol_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(protocol, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
