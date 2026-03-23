# 🔬 Multimodal Vision-Language

Image captioning, visual QA, defect classification, and image-text alignment with GPT-4o-mini vision on semiconductor manufacturing images. The pipeline processes 52 synthetic wafer maps and PCB inspection photos across 14 defect classes, achieving **100% classification accuracy** and **0.731 caption similarity** — demonstrating production-ready multimodal AI for manufacturing quality engineering.

## 📁 Project Structure

```
034_multimodal_vision_language/
├── assets/
│   ├── p34_01_caption_similarity.png
│   ├── p34_02_vqa_performance.png
│   ├── p34_03_classification_accuracy.png
│   ├── p34_04_alignment_margins.png
│   ├── p34_05_latency_comparison.png
│   ├── p34_06_performance_radar.png
│   ├── p34_07_performance_heatmap.png
│   ├── p34_08_pipeline_comparison.png
│   └── p34_09_unseen_performance.png
├── data/
│   ├── images/           # 52 PNG images (40 wafer + 12 PCB)
│   ├── dataset.json      # Image metadata + ground truth captions
│   ├── results.json      # Full evaluation results
│   └── vqa_pairs.json    # 87 VQA question-answer pairs
├── docs/
│   ├── Multimodal_Vision_Language_Report.html
│   └── Multimodal_Vision_Language_Report.pdf
├── notebooks/
├── src/
│   ├── data_generator.py  # Synthetic image generation
│   └── train.py           # 5-phase evaluation pipeline
├── web/
│   └── dashboard.html     # Interactive Plotly.js dashboard
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## 📊 Results

| Metric | Value |
|---|---|
| Caption Similarity | 0.731 |
| VQA Similarity | 0.673 |
| Classification Accuracy | 100.0% |
| Alignment Ranking | 30.0% |
| Unseen Caption Similarity | 0.723 |
| Unseen Classification Accuracy | 100.0% |

## 📦 Datasets

| Dataset | Images | Defect Types | Description |
|---|---|---|---|
| Wafer Maps | 40 | 8 | Die-level yield maps with center cluster, edge ring, scratch, random scatter, zone failure, radial, clean, half moon |
| PCB Inspection | 12 | 6 | Board-level defects: solder bridge, missing component, tombstone, cold solder, trace crack, no defect |

## 🧠 Advanced Concepts

- **Zero-shot vision classification** — GPT-4o-mini correctly classifies all 14 defect types without fine-tuning
- **Multimodal captioning** — Rich engineering descriptions generated from synthetic manufacturing images
- **Visual question answering** — 87 domain-specific questions about yield, defects, and root causes
- **Image-text alignment scoring** — Embedding-based CLIP-like similarity using text-embedding-3-small
- **Domain-specific evaluation** — Cosine similarity, ranking accuracy, per-class metrics for manufacturing context

## 🛠️ Tech Stack

| Tool | Version | Purpose |
|---|---|---|
| Python | 3.12+ | Core language |
| OpenAI API | 1.30+ | GPT-4o-mini vision + text-embedding-3-small |
| Matplotlib | 3.x | Synthetic image generation + evaluation plots |
| Seaborn | 0.13+ | Heatmap visualizations |
| NumPy | 1.26+ | Numerical computation |
| Plotly.js | 2.27 | Interactive web dashboard |
| Playwright | 1.x | HTML → PDF report generation |

## 🚀 Getting Started

```bash
git clone https://github.com/AIML-Engineering-Lab/034_multimodal_vision_language.git
cd 034_multimodal_vision_language
pip install -r requirements.txt

# Generate synthetic images
python src/data_generator.py

# Run evaluation pipeline (requires OPENAI_API_KEY)
python src/train.py

# Open dashboard
open web/dashboard.html
```

## 🏗️ Architecture

```mermaid
graph TB
    subgraph Data["Data Generation"]
        A[Matplotlib Synthetic Engine] --> B[40 Wafer Maps<br/>8 defect types]
        A --> C[12 PCB Images<br/>6 defect types]
        B --> D[dataset.json<br/>Ground truth captions]
        C --> D
        D --> E[vqa_pairs.json<br/>87 questions]
    end

    subgraph Pipeline["Multimodal Pipeline"]
        F[Image Captioning<br/>GPT-4o-mini Vision] --> G[Caption Similarity<br/>text-embedding-3-small]
        H[Visual QA<br/>GPT-4o-mini Vision] --> I[QA Similarity Scoring]
        J[Defect Classification<br/>GPT-4o-mini Vision] --> K[Per-Class Accuracy]
        L[Image-Text Alignment<br/>Embedding Comparison] --> M[Ranking Accuracy]
    end

    subgraph Eval["Evaluation"]
        N[9 Analysis Plots]
        O[Unseen Data Test<br/>14 held-out images]
        P[results.json]
    end

    D --> F
    D --> H
    D --> J
    D --> L
    G --> N
    I --> N
    K --> N
    M --> N
    O --> P

    style A fill:#1D4ED8,color:#fff
    style F fill:#059669,color:#fff
    style H fill:#059669,color:#fff
    style J fill:#059669,color:#fff
    style L fill:#F59E0B,color:#000
    style O fill:#059669,color:#fff
```

## 📄 License

MIT
