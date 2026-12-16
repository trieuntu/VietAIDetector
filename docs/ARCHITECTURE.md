# Software Architecture: VietAIDetector

## 1. Overall Software Architecture

The architecture of VietAIDetector is designed to be highly modular, scalable, and optimized for multi-GPU inference. It is structured into five distinct layers, each responsible for a specific stage of the pipeline—from data ingestion to final report generation. This separation of concerns ensures that the AI models can be easily swapped, chunking logic can be fine-tuned, and the system can efficiently handle diverse input formats, including scanned documents requiring OCR.

### Architecture Layers:
1. **Presentation Layer (Frontend):** A responsive Gradio-based web interface that handles user inputs (text or files), configures dynamic parameters (e.g., threshold modes, chunk sizes), and displays the highlighted results and analytical charts.
2. **Data Ingestion & Preprocessing Layer:** The reader extracts native text and checks for mixed PDFs. Image-only PDFs use Tesseract on CPU by default. Users can select Vintern-1B-v2 on GPU. Both OCR paths check each page before normalization and scoring.
3. **Processing Layer (Chunker & Aggregator):** The `Chunker` splits the normalized text using a dynamic sliding-window approach (configurable Window and Overlap sizes) to preserve context without exceeding the model's token limits. The `Aggregator` collects the results of all chunks to compute document-level statistics (e.g., AI percentage) and formulates the final decision based on selected thresholds.
4. **Core Detection Layer (AI Inference):** The heart of the system, utilizing the **VietBinoculars** algorithm. It employs a dual-model scoring mechanism: `PhoGPT-4B-Chat` acts as the performer to compute log perplexity, while the combination of the observer (`PhoGPT-4B`) and performer computes log cross-perplexity. This layer is optimized for multi-GPU setups (e.g., distributing the models across `cuda:0` and `cuda:1`).
5. **Reporting Layer:** Generates downloadable, highly detailed PDF reports utilizing `fpdf2`, featuring color-coded chunk highlights and fully transparent detection metrics.

> **Note:** In execution order, the data flows from the Chunker (Layer 3) to the Core Detection Layer (Layer 4) for scoring, and then back to the Aggregator (Layer 3) to compile the final document-level verdict.

## 2. Pictorial Overview

The following Mermaid diagram illustrates the data flow and component interactions within the system.

```mermaid
flowchart TD
    %% Define Styles
    classDef frontend fill:#3b82f6,stroke:#1e3a8a,stroke-width:2px,color:#fff;
    classDef preproc fill:#10b981,stroke:#064e3b,stroke-width:2px,color:#fff;
    classDef process fill:#f59e0b,stroke:#78350f,stroke-width:2px,color:#fff;
    classDef core fill:#ef4444,stroke:#7f1d1d,stroke-width:2px,color:#fff;
    classDef report fill:#8b5cf6,stroke:#4c1d95,stroke-width:2px,color:#fff;

    %% Nodes
    User(("User"))
    UI["Gradio UI<br/>(frontend/gradio_app.py)"]:::frontend

    subgraph DataIngestion [Data Ingestion & Preprocessing]
        DocReader["Document Reader<br/>(txt, docx, pdf)"]:::preproc
        OCR["OCR<br/>Tesseract (default)<br/>Vintern-1B-v2 (optional)"]:::preproc
        Normalizer["Text Normalizer"]:::preproc
    end

    subgraph ProcessingLayer [Processing Layer]
        Chunker["Sliding Window Chunker"]:::process
        Aggregator["Result Aggregator"]:::process
    end

    subgraph CoreDetection [Core Detection Layer]
        PhoGPTBase["PhoGPT-4B (Observer)"]:::core
        PhoGPTChat["PhoGPT-4B-Chat (Performer)"]:::core
        Scorer["Scorer Engine<br/>Compute log PPL / log X-PPL"]:::core
    end

    subgraph ReportingLayer [Reporting Layer]
        PDFGen["PDF Report Generator<br/>(reporting/pdf_report.py)"]:::report
    end

    %% Edges
    User -- "Upload File / Text" --> UI
    UI --> DocReader
    DocReader -- "Scanned PDF" --> OCR
    OCR --> Normalizer
    DocReader -- "Native Text" --> Normalizer
    
    Normalizer --> Chunker
    Chunker -- "List of Chunks" --> Scorer
    
    Scorer --> PhoGPTBase
    Scorer --> PhoGPTChat
    PhoGPTBase -- "Logits" --> Scorer
    PhoGPTChat -- "Logits" --> Scorer
    
    Scorer -- "ChunkDetail[]" --> Aggregator
    Aggregator -- "DetectionResult" --> UI
    Aggregator -- "DetectionResult" --> PDFGen
    PDFGen -- "Downloadable PDF" --> UI
    UI -- "Display Results" --> User
```

### Generate the architecture diagram

Install Graphviz with Cairo support and run the following command from the repository root.

```bash
bash diagram/generate_diagrams.sh
```

The script reads `diagram/architecture.dot` and writes PDF, EPS, SVG and 300 dpi PNG files to `diagram/`. Git ignores these generated files. To update the figure, edit the DOT source and rerun the script.

## 3. Implementation Details

1. **OCR and page review**
   - Tesseract uses Vietnamese language data, OEM 1 and PSM 6. It joins wrapped lines within paragraphs. Vintern-1B-v2 uses greedy decoding with a 2,048-token page limit.
   - Both paths withhold the entire prediction when a page yields no readable text or a sequence of ten whitespace-delimited tokens occurs at least five times. A Vintern output shorter than ten characters counts as empty.
   - The reader measures the union of raster bounding boxes in unrotated coordinates. A page is treated as a possible scan when images cover at least 50% and it has no alphabetic body words, or at least 85% and it has fewer than 15 such words. Body words here contain at least one letter. This heuristic can flag diagrams or miss partial scans. Mixed documents require manual review.
   - Successful scans retain a warning in the interface and report. Users should verify the transcription before interpreting the scores.

2. **Dual-Model Scoring (VietBinoculars):**
   - Implemented in `core/scorer.py`. The algorithm calculates the ratio of log perplexity from `PhoGPT-4B-Chat` (performer) and log cross-perplexity from the observer/performer combination.
   - The inference batch size is carefully tuned (`SCORER_BATCH_SIZE = 8`) to maximize throughput on 16GB T4 GPUs without encountering Out-Of-Memory (OOM) exceptions.

3. **Dynamic Sliding Window Chunking:**
   - Implemented in `processing/chunker.py`. To analyze lengthy documents without breaching the 768-token limit of the underlying models, the text is split dynamically.
   - Default parameters: Window = 650 tokens, Overlap = 150 tokens (Stride = 500 tokens). The overlap ensures that contextual boundaries are preserved, preventing the artificial truncation of sentences from skewing the perplexity scores.

4. **Decision Aggregation & Thresholds:**
   - Implemented in `core/metrics.py` and `processing/aggregator.py`. The system aggregates chunk-level scores and classifies them based on pre-calculated thresholds recalibrated in August 2026 on `VietAIDetector-Calibration-News-2026-08`.
   - Three operational modes are supported: `Youden's J` (maximizing Youden's J statistic on the calibration set), `Closest Point`, and `Low FPR`. A document is flagged as AI-generated if more than 50\% of its chunks score below the selected threshold.
