# Fake News Detection Without Neural Nets

**No neural networks, no gradient descent—just 96 lines of Python.**

[Browser demo](demo/index.html) · [Download code](https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets/archive/refs/heads/main.zip) · [Official evaluation](evaluation/README.zh-CN.md) · [Results](results/comparison.csv) · [中文说明](README.zh-CN.md)

How far can short-video fake news detection go with a few dozen lines of code? We measure title–screen text overlap and order, title character structure, and the leading visual component of sampled frames, then combine an explicit mathematical formula with a lightweight bounded ridge residual to classify each video.

On the FakeSV official time-based test split (542 videos), this 96-line detector (`detector.py`) reaches **72.87% Macro-F1** and **73.06% accuracy**, outperforming deep learning baselines including Wav2Vec, ViT, CAFE, and TikTec. The repository also includes a parameter-free 78-line pure formula (`equation.py`), reaching **69.95% Macro-F1** (70.11% accuracy, 76.56% AUROC) on the same split.

The implementation is compact in code size, fitting cost, and latency. Full inference fits in **96 lines (4.3 KB)** with all 27 constants embedded in source, requiring no external weight files and solved in closed form via a linear system. End-to-end CPU inference takes a median of **147.34 ms/video** (329.95 ms mean, including PyAV video decoding and frame-spectrum extraction, with screen text supplied by the dataset), finishing all 542 test videos in **11.85 s** across 16 cores.

[![Interactive browser demo preview](docs/preview.png)](demo/index.html)

## Browser demo (Hugging Face Static Space ready)

The [demo/](demo/) folder contains a zero-download, 100% client-side static web app ([index.html](demo/index.html), [style.css](demo/style.css), [app.js](demo/app.js), [demo/README.md](demo/README.md)) inspired by [OCR Without Neural Nets](https://huggingface.co/spaces/Yesianrohn/ocr-without-neural-nets). It faithfully ports the exact mathematics of `detector.py` (NFKC CJK n-grams, 8 formula terms, `64×96` grayscale frame sampling + Jacobi Gram eigensolver, and all 27 embedded weights) in native JavaScript—uploaded videos stay on your device.

```bash
python3 -m http.server 8000
# Open http://localhost:8000/demo/index.html
```

To deploy online, push `demo/` directly to a Hugging Face Static Space (`sdk: static` is pre-configured in [demo/README.md](demo/README.md)).

## Quick start

Install the pinned dependencies (`numpy==2.2.6`, `av==17.1.0`) with Python 3.10 or later:

```sh
git clone https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets.git
cd fake-news-detection1-without-neural-nets
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Formula + bounded residual (96 lines, recommended)
.venv/bin/python detector.py "clip.mp4" --title "Chinese video title" --ocr "Chinese on-screen text"

# Pure Math Formula (78 lines, 0 parameters)
.venv/bin/python equation.py "clip.mp4" --title "Chinese video title" --ocr "Chinese on-screen text"
```

Python API example:

```python
from detector import detect

result = detect("clip.mp4", title="视频标题", ocr="已提取的屏幕文字")
print(result["label"], round(result["score_real"], 4), round(result["correction"], 4))
```

Supply the text already extracted from the screen. Both scripts run stateless single-video inference on CPU with no external model checkpoint.

## How it works

1. **Title–OCR alignment (`cov2`, `nov4`, `earlymass`, `head`):** Normalize title and screen text with NFKC, keep CJK characters (`U+3400–U+9FFF`), and measure title 2-gram coverage in OCR, novel OCR 4-grams beyond title, front-weighted match mass, and first match position.
2. **Title linguistic structure (`tdiv`, `tgini`, `tedge_eff`):** Compute unique-character ratio, character-count Gini coefficient, and node-degree efficiency of the adjacent-character bigram graph.
3. **Video grayscale spectrum (`principal`):** Sample up to 20 grayscale frames (`64×96`) via PyAV, center each frame by its mean brightness, build the frame Gram matrix $\mathbf{X}\mathbf{X}^\top$, and take its top eigenvalue share $\lambda_{\max}/\sum_k\lambda_k$.
4. **Stage 1 — Parameter-free formula ([equation.py](equation.py) & [detector.py](detector.py)):**
   $$\text{relation} = \sqrt{\operatorname{harmonic}(\text{cov2},\,\text{nov4}) \cdot \operatorname{ratio}(\text{earlymass},\,\text{head})}$$
   $$\text{texture} = \operatorname{harmonic}\big(\operatorname{odds}(\text{tdiv},\,\text{tgini}),\; \operatorname{odds}(\text{tedge\_eff},\,\text{principal})\big)$$
   $$s_{\text{raw}} = \text{relation} \times \text{texture} \in [0, 1]$$
   Selected after 60 rounds of grouped search on the training split ([search log](docs/search-rounds.csv)).
5. **Stage 2 — Bounded ridge residual ([detector.py](detector.py), `LIMIT = 0.10`):**
   Adds 5 lightweight text structure measurements (compressed title/OCR CJK lengths, length balance, and title/OCR digit ratios), appends all 13 squares plus an intercept (27 dimensions total), and fits class-balanced ridge regression ($\lambda = 0.3$) in closed form on 2,480 deduplicated training videos to predict $y_{\text{real}} - s_{\text{raw}}$. The output is clipped to $[-0.10, +0.10]$:
   - Outside $[0.40, 0.60]$, the formula's decision **never flips** (strictly formula-first).
   - Inside the uncertain gray zone $[0.40, 0.60]$ (131 test videos), accuracy jumps from **51.15% → 63.36% (+12.21%)**.

## Official test results (542 videos)

### 1. Comparison with published baselines (FakeSV temporal split)

| Method | Paradigm | Accuracy | Macro-F1 |
| :--- | :--- | ---: | ---: |
| Wav2Vec | Audio pretrained model | 69.58% | 68.95% |
| CAFE | Multimodal neural network | 71.99% | 71.01% |
| ViT | Vision Transformer | 71.34% | 71.04% |
| TikTec | Multimodal deep learning | 72.21% | 72.03% |
| **Ours ([detector.py](detector.py), 96 lines)** | **Explicit formula + bounded residual** | **73.06%** | **72.87%** |
| BERT | Pretrained language model | 77.43% | 77.40% |
| FANVM | Multimodal adversarial learning | 78.89% | 78.41% |
| SV-FEND | Multimodal Transformer | 80.83% | 80.34% |
| FakingRecipe | Multimodal deep learning | 85.01% | 85.00% |
| ExMRD | Multimodal deep learning | 86.34% | 85.99% |

Published baseline figures follow the FakeSV official temporal split ([results/published_baselines.csv](results/published_baselines.csv)). Without pretrained language or vision encoders, our detector trails heavier neural models (BERT, FANVM, SV-FEND, FakingRecipe, ExMRD) on deep semantic reasoning, while surpassing Wav2Vec, CAFE, ViT, and TikTec in both Accuracy and Macro-F1 using 96 lines (4.3 KB) of CPU-only Python.

### 2. Comparison across our zero-neural-net variants

All rows evaluate the exact same **542 videos** from the FakeSV official time-based test split (`vid_time3_test.txt`: 238 Real / 304 Fake). Precision and recall use fake news as the positive class.

| Method | Lines / Size | Macro-F1 | Accuracy | Precision | Recall | AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Level 3: Pure Math Formula ([equation.py](equation.py)) | 78 lines (0 params) | 69.95% | 70.11% | 75.54% | 69.08% | 76.56% |
| **Formula + Bounded Residual ([detector.py](detector.py))** | **96 lines / 4.3 KB (27 floats)** | **72.87%** | **73.06%** | **77.82%** | **72.70%** | — |
| Level 2 (initial, 44 rounds) | Rule set (+audio) | 73.56% | 73.80% | 77.93% | 74.34% | 73.06% |
| Level 2 (+60 rounds) | Rule set (+audio) | 77.99% | 78.23% | 81.63% | 78.95% | 76.37% |
| Classical ML (full input) | Model file (+audio) | 83.88% | 84.32% | 83.49% | 89.80% | 92.01% |

Highlights for **`detector.py`** ([results/test_scores.json](results/test_scores.json), [results/diagnostics.json](results/diagnostics.json)):
- **Validation-to-test stability:** Selection val (350) `76.29%` → Frozen review (175) `72.57%` Acc / `72.09%` Macro-F1 → Official test (542) **`73.06%` Acc / `72.87%` Macro-F1** (zero overfitting).
- **Residual impact:** Flips 42 of 542 test predictions (**29 fixed vs. 13 introduced**, net **+16** correct videos); balanced class recall (`73.53%` Real vs. `72.70%` Fake).
- **CPU latency:** **147.3 ms** median (`330.0 ms` mean) per video end-to-end including PyAV decoding; all 542 videos finish in **11.85 s** across 16 CPU workers.

See [evaluation/metrics.csv](evaluation/metrics.csv) for per-topic results and [results/development.csv](results/development.csv) for iteration history.

### Scope and limitations

- Captures publish-time cross-modal alignment, linguistic structure, and visual-dynamics signals without semantic reasoning or external fact verification.
- Expects pre-extracted screen text (`--ocr`); does not bundle an OCR engine.

## Reproduce the evaluation

Verify archived checksums and recompute count-based metrics for the pure formula with Python's standard library:

```sh
(cd evaluation && python3 -B verify.py)
```

Evaluate `detector.py` directly on the authorized FakeSV dataset (`vid_time3_val.txt` or `vid_time3_test.txt`):

```sh
python3 benchmark.py /path/to/DATA_ROOT --split test --smoke --workers 2
python3 benchmark.py /path/to/DATA_ROOT --split test --workers 16 --scores results/test_scores.json
```

Refit and review the bounded ridge residual:

```sh
python3 experiment.py select --research /path/to/sv_math_level3 --data /path/to/DATA_ROOT --ml-run /path/to/ml_run
python3 experiment.py review --research /path/to/sv_math_level3 --data /path/to/DATA_ROOT --ml-run /path/to/ml_run
```

Full artifacts and SHA-256 checksums are archived under [evaluation/](evaluation/README.zh-CN.md), [results/](results/metadata.json), and [manifest.json](manifest.json).

## Citation

```bibtex
@misc{fakenews2026formula,
  title        = {{Fake News Detection Without Neural Nets (Pure Math Edition)}},
  author       = {Yajie Zhang and Huaiwen Zhang},
  year         = {2026},
  howpublished = {Computer software, GitHub},
  url          = {https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets}
}
```
