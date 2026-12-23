# GPTZero predictions on Vietnamese news

The [archived predictions](predictions.csv) cover 60 AI-generated articles from
[three news datasets](../../datasets). The scan records are dated 17 August 2026.
The study recorded GPTZero Web Dashboard model 4.9b. The CSV exports do not
independently identify the model version.

## Offline verification

From the repository root, run the following command with Python 3.9 or later.
It uses only the standard library and makes no requests to GPTZero.

```bash
python3 benchmarks/results/GPTZero/verify.py
```

The script checks the CSV checksum, document IDs and reference text hashes,
then calculates recall from the exported classification for each document.

| Dataset | Detected / total | AI recall | Mean AI probability |
| --- | ---: | ---: | ---: |
| Claude-Sonnet-4.6-News | 19/20 | 95% | 72.75% |
| Gemini-3.7-Flash-News | 19/20 | 95% | 69.55% |
| GPT-5.6-Luna-News | 20/20 | 100% | 81.70% |
| Overall | 58/60 | 96.67% | 74.67% |

## Interpretation and provenance

- The key consists of `dataset` and `document_id`. We matched 54 rows by
  filename and six Claude rows by a unique opening text fragment. Author
  names, original filenames, text fragments and plagiarism fields are omitted.
- `classification` is the dashboard label. `ai_probability_pct` is the
  exported percentage. We use the label directly, without thresholding the
  percentage. VietAIDetector's fraction of AI votes has a different meaning.
- `reference_text_sha256` covers the UTF-8 encoded `text` field after JSON
  decoding. The archived TXT copies for Claude and Gemini match the reference
  texts after converting literal `\n` sequences to line breaks. The GPT files
  match directly. The exports do not establish the exact line breaks received
  by the dashboard.
- All documents are AI-generated. These results support recall estimates only
  for this sample. Human false-positive rates and two-class macro-F1 require
  human-written examples. The script reproduces the archived statistics.
  A new service run may use a different model.
