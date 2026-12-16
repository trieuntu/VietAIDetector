# Check the source documents used in the Vietnamese OCR study

This companion to the numerical audit identifies the 454 reference texts and checks their SHA-256 values against the public news benchmark. No detector weights or Hugging Face login are needed for this stage. Use the public benchmark version below for text construction. It predates the Tesseract changes.

## Rebuild the digital source texts

The validation used the benchmark files from commit c2eb48b3e76aa51618252fc46b817527ec405ec8, Python 3.11, tokenizers 0.15.2 and transformers 4.39.3. The public benchmark has its own [installation instructions](https://github.com/trieuntu/VietAIDetector/blob/c2eb48b3e76aa51618252fc46b817527ec405ec8/benchmarks/concatenated_news/README.md). Use a fresh working directory containing this README, the CSV and the verification script. The output directory must not already exist.

```sh
git clone https://github.com/trieuntu/VietAIDetector.git
cd VietAIDetector
git checkout c2eb48b3e76aa51618252fc46b817527ec405ec8
# Use an environment with the dependencies from the linked README.
python3 benchmarks/concatenated_news/build_benchmark.py \
  --source benchmarks/concatenated_news/inputs/source.jsonl \
  --output ../news-rebuilt
python3 benchmarks/concatenated_news/verify_benchmark.py \
  --benchmark ../news-rebuilt --check-reference
cd ..
python3 verify_ocr_sources.py news-rebuilt/data/test.json
```

The full test split contains 1,179 pairs. The OCR study sampled 354 pairs from five strata of mean pair token length using NumPy default_rng(20261001), with quotas 71, 71, 71, 71 and 70 in ascending order. Sorting the selected pairs by pair ID and the documents within each pair by numeric label gives the execution order. The first 227 pairs in that order form the OCR sample. Use the CSV as the frozen list. Selecting the first 227 pairs directly from the full test split would yield only 76 pairs in common.

Join the CSV field id to id in news-rebuilt/data/test.json. Read text from that JSON and follow the order column. Column label is 0 for human-written and 1 for AI-generated. The pilot column identifies 12 pairs retained in the analysis. The control150 column identifies 40 pairs used for the separate resolution check. The two subsets can overlap.

## Optional PDF verification

If the original PDF tree is available, pass it as the second argument. It must contain the folders native, clean_scan and degraded_scan, each with files named by document ID followed by .pdf.

```sh
python3 verify_ocr_sources.py news-rebuilt/data/test.json /path/to/pdf
```

This checks 1,362 PDF byte streams. Different PDF metadata or library versions can change file hashes even for visually identical pages. The additional 150 dpi control was rendered from the native PDFs without distortion and has no fourth PDF folder.

The CSV and script do not contain document text, PDFs, OCR transcripts, weights or credentials. They identify the exact text inputs and can verify original PDFs when available. They do not render PDFs, run OCR, score PhoGPT or replace the numerical audit.
