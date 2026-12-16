# Vietnamese OCR and document detection

This numerical supplement accompanies Tables 8–10 of the manuscript and Table R.2 of the response. Use a writable copy of the extracted directory. All reported detection metrics concern the 454 documents before the page check, unless explicitly described as conditional on retention.

## Reproduce the numerical results

The tested CPU environment used Python 3.11.1, NumPy 1.24.2 and SciPy 1.15.2. Run the commands below in order with assertions enabled. The first script uses only the Python standard library.

```sh
python3 verify_run.py
python3 paired_metrics.py
python3 verify_effects.py
```

The scripts read local files without network access. The second and third scripts recreate the numerical summaries in place. SHA256SUMS records the original files before execution. Last digits may depend on the library versions.

- Table 8 uses transcription_metrics.json. The unit is a proportion, multiplied by 100 for publication. All rows use the same source pairs. Divide the total Levenshtein edit distance by the total reference length after Unicode NFC and whitespace collapse. For WER split on whitespace. Preserve case and punctuation.
- Tables 9 and 10 use the L4 entries in paired_metrics.json. Each triple gives the estimate and the lower and upper 95% percentile limits. The 2,000 resamples of complete pairs use the length strata in archived_scores.csv and seed 20261001. Correlations use within-document changes from digital to OCR among human-written documents. The raw score is the arithmetic mean of the chunk scores. AUROC uses either its negative or the fraction of AI votes. A strict majority determines binary macro-F1. Intermediate labels count as negative.
- Table R.2 uses the A100 and L4 rows for original and vintern. decision_changes.csv lists each changed binary decision. Each entry in crossings gives the one-based chunk index followed by the original and revised scores. The same_input field records the input check performed before export. Text equality cannot be independently verified without the source texts.
- effects.json gives paired FPR differences, exact binomial intervals, image diagnostics and the changed human prediction. The two Tesseract arms share one false positive. The other human document that changed label is identified by changed_human. decisions.csv and detection_summary.json include the separate retrospective page check. vintern_pages.csv records repetitions of a ten-token sequence at least five times, allowing overlaps. The one failed Vintern page was omitted from the transcription and the remaining pages of that document were scored.
- edit_diagnostics.csv records counts from a minimum-edit alignment, including substitutions of U+0069 by U+1EC9 (i_hook) and U+1ECB (i_dot). Ties in optimal alignments can change the attribution of individual edits. The diagnostic subset consists of 40 pairs drawn with Python random.Random(20261216).sample from the sorted list of 227 pair IDs. For control150, each native PDF page was rendered directly in grayscale at 150 dpi with PyMuPDF and encoded as lossless PNG. Tesseract read the rendered pixels only. This additional condition has no detector scores.

## Experimental conditions

The first 227 pairs in the fixed OCR test execution order were used, including 12 pilot pairs. Label 0 denotes human-written and label 1 denotes AI-generated. The 454 documents were rendered as 2,589 pages per condition. See protocol_details.json for the font checksums, rendering parameters, decoding prompt and runtime versions. study.json records the Vietnamese language-data hash and both PhoGPT revisions. The prediction checkpoint in l4/progress.json records 10,174 chunk scores for 1,816 document inputs.

Clean images were rendered at 300 dpi. The degraded condition starts with a fresh 150 dpi rendering followed by rotation, blur, noise and JPEG compression. For each embedded image, Tesseract 5.5.0 used the Vietnamese tessdata_best model on CPU. Set the DPI argument to the actual rendering resolution. An example for a clean page follows.

```sh
tesseract page.png stdout --tessdata-dir ./tessdata --dpi 300 -l vie --psm 6 --oem 1
```

The Tesseract pipeline rejoins wrapped lines within paragraphs before short-paragraph filtering. Vintern uses the existing clean-page transcriptions and their original preprocessing. Detection uses the two pinned PhoGPT revisions, BF16, batches of at most eight chunks per document, a window of 650 tokens, an overlap of 150 and a chunk threshold of 0.9279661178588868. An AI vote requires a score strictly below the threshold.

This archive is for numerical reproduction. It contains no source documents, scans, raw transcripts, model weights or access credentials. New inference would require the original inputs, model access and the application environment.
