"""Check the archived GPTZero labels against the 60 reference document IDs."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = ("claude-sonnet-4.6", "gemini-3.7-flash", "gpt-5.6-luna")
CSV_SHA256 = "d3947d9d4f744506e579e6b68197d6cf83eb32e72d19471680f61d6013db3614"


def main():
    path = HERE / "predictions.csv"
    records = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(records).hexdigest() != CSV_SHA256:
        raise ValueError("Unexpected predictions.csv checksum")
    rows = list(csv.DictReader(records.decode("utf-8").splitlines()))
    references = {}
    for dataset in DATASETS:
        source = HERE.parents[1] / "datasets" / (dataset + ".json")
        docs = json.loads(source.read_text(encoding="utf-8"))
        if len(docs) != 20 or len({d["id"] for d in docs}) != 20:
            raise ValueError(f"Expected 20 unique documents in {dataset}")
        for doc in docs:
            references[dataset, doc["id"]] = hashlib.sha256(doc["text"].encode()).hexdigest()

    for row in rows:
        key = row["dataset"], row["document_id"]
        if references.pop(key, None) != row["reference_text_sha256"]:
            raise ValueError(f"Unknown, duplicated or changed reference: {key}")
        if row["classification"] not in {"ai", "human"}:
            raise ValueError(f"Invalid label: {key}")
    if references:
        raise ValueError(f"Missing predictions: {list(references)}")

    for dataset in (*DATASETS, "overall"):
        group = [r for r in rows if dataset == "overall" or r["dataset"] == dataset]
        hits = sum(r["classification"] == "ai" for r in group)
        mean = sum(int(r["ai_probability_pct"]) for r in group) / len(group)
        print(f"{dataset}: recall {hits}/{len(group)} ({hits/len(group):.2%}), "
              f"mean AI probability {mean:.2f}%")


if __name__ == "__main__":
    main()
