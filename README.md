# Fake News Detection Without Neural Nets

**No neural networks, no gradient descent—just 97 lines of Python.**

[Try it in your browser](https://huggingface.co/spaces/yajie227/fake-news-detection-without-neural-nets) · [Download code](https://github.com/yajiezhang881/fake-news-detection-without-neural-nets/archive/refs/heads/main.zip) · [Official evaluation](evaluation/README.zh-CN.md) · [中文说明](README.zh-CN.md)

How far can short-video fake news detection go with a few dozen lines of code? We measure title–screen text overlap and order, title character structure, and the leading visual component of sampled frames, then combine an explicit mathematical formula with a lightweight bounded ridge residual to classify each video.

On the FakeSV official time-based test split, this 97-line detector reaches **73.22% Macro-F1**, **73.43% accuracy**, and **77.78% AUROC**, outperforming deep learning baselines including Wav2Vec, ViT, CAFE, and TikTec.

The implementation is compact in code size, fitting cost, and latency. Full inference fits in **97 lines and 4.4 KB** with all 27 constants embedded directly in source, requiring no external weight files and solved in closed form via a linear system. End-to-end CPU inference takes a median of **142.83 ms/video** and a mean of **334.98 ms/video**, including PyAV video decoding and frame-spectrum extraction with screen text supplied by the dataset; all 542 official test videos finish in **11.99 s** across 16 cores.

[![Interactive browser demo preview](docs/preview.png)](https://huggingface.co/spaces/yajie227/fake-news-detection-without-neural-nets)

## Quick start

Install the pinned dependencies (`numpy==2.2.6`, `av==17.1.0`) with Python 3.10 or later:

```sh
git clone https://github.com/yajiezhang881/fake-news-detection-without-neural-nets.git
cd fake-news-detection-without-neural-nets
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Uses formula + bounded residual by default (pass --no-residual for pure formula without residual)
.venv/bin/python detector.py "clip.mp4" --title "Chinese video title" --ocr "Chinese on-screen text"
```

Python API example:

```python
from detector import detect

result = detect("clip.mp4", title="视频标题", ocr="已提取的屏幕文字")
print(result["label"], round(result["score_real"], 4), round(result["correction"], 4))
```

Supply the text already extracted from the screen. The script runs stateless single-video inference on CPU with no external model checkpoint.

## How it works

1. **Align title and screen text.** `tokens()` and `terms()` apply NFKC normalization, retain `U+3400–U+9FFF` characters, and compute title 2-gram coverage in screen text (`cov2`), novel screen-text 4-grams (`nov4`), and where shared bigrams first appear (`earlymass`, `head`).
2. **Measure title structure.** `terms()` computes unique-character ratio (`tdiv`), character-count Gini coefficient (`tgini`), and node-degree efficiency of the adjacent-character bigram graph (`tedge_eff`) to capture linguistic regularity.
3. **Extract video spectrum.** `spectrum()` decodes up to 20 grayscale frames (`64×96`) via PyAV, centers each frame by mean brightness, builds the frame Gram matrix, and takes its leading eigenvalue share (`principal`) to quantify static/low-rank visual dominance.
4. **Score with the base formula.** `value()` combines those 8 terms via ratios, harmonic means, and odds into a relation factor and a texture factor, multiplying them into the base realness score $s_{\mathrm{raw}} \in [0, 1]$.
5. **Fit and apply the bounded residual.** [experiment.py](experiment.py) solves 27 class-balanced ridge-regression constants (intercept, 13 measurements, and their squares; λ = 0.3) in closed form on 2,482 deduplicated training videos and embeds them into the inference script. At inference time, `classify()` clips the residual to `[-0.10, +0.10]` and adds it to $s_{\mathrm{raw}}$ (scores `> 0.5` are labeled real; pass `--no-residual` or `use_residual=False` to run the pure formula without residual).

$$
\begin{aligned}
\mathrm{relation} &= \sqrt{\mathrm{harmonic}(\mathrm{cov2}, \mathrm{nov4}) \cdot \mathrm{ratio}(\mathrm{earlymass}, \mathrm{head})} \\
\mathrm{texture} &= \mathrm{harmonic}\bigl(\mathrm{odds}(\mathrm{tdiv}, \mathrm{tgini}),\ \mathrm{odds}(\mathrm{tedge\_eff}, \mathrm{principal})\bigr) \\
s_{\mathrm{raw}} &= \mathrm{relation} \times \mathrm{texture} \in [0, 1]
\end{aligned}
$$

All inference steps above live in the **97-line** [detector.py](detector.py), covering the CLI, video-frame feature extraction, base formula, and all 27 embedded constants. Offline fitting ([experiment.py](experiment.py)) and official split evaluation ([benchmark.py](benchmark.py)) are kept separate.

## Official test results

| Method | Paradigm | Accuracy | Macro-F1 |
| :--- | :--- | ---: | ---: |
| Wav2Vec | Audio pretrained model | 69.58% | 68.95% |
| CAFE | Multimodal neural network | 71.99% | 71.01% |
| ViT | Vision Transformer | 71.34% | 71.04% |
| TikTec | Multimodal deep learning | 72.21% | 72.03% |
| **Ours ([detector.py](detector.py), 97 lines)** | **Explicit formula + bounded residual** | **73.43%** | **73.22%** |
| BERT | Pretrained language model | 77.43% | 77.40% |
| FANVM | Multimodal adversarial learning | 78.89% | 78.41% |
| SV-FEND | Multimodal Transformer | 80.83% | 80.34% |
| FakingRecipe | Multimodal deep learning | 85.01% | 85.00% |
| ExMRD | Multimodal deep learning | 86.34% | 85.99% |

Other baseline scores are taken from published results on the FakeSV official temporal split (archived in [results/published_baselines.csv](results/published_baselines.csv)). Following standard binary fake-news evaluation on the [FakeSV official temporal split](https://github.com/ICTMCG/FakeSV/tree/main/dataset/data-split/temporal), videos labeled "辟谣" (debunking) are excluded and only "真"/"假" (real/fake) videos are retained—2,536 train, 546 val, and 542 test (removing 178 debunking videos from the 720-video public test list). Without pretrained language or vision encoders, our detector trails heavier neural models (BERT, FANVM, SV-FEND, FakingRecipe, ExMRD) on deep semantic reasoning, while surpassing Wav2Vec, CAFE, ViT, and TikTec in both Accuracy and Macro-F1 using 97 lines (4.4 KB) of CPU-only Python.

### Scope and limitations

- **Best fit:** Chinese short news videos at publish time, where fast, CPU-only, zero-dependency initial screening is needed.
- **Key limitations:** Because it relies solely on statistical patterns of title, on-screen text, and visual dynamics without external fact retrieval, subtle fabrications written in standard news style (e.g., altered dates, figures, or identities) remain hard to catch. The formula is also tailored to Chinese title–OCR structure and degrades noticeably when applied directly to English or non-OCR platforms (such as TikTok).
- **Screen text input:** Expects pre-extracted screen text (`--ocr`); does not bundle an OCR engine.

## Reproduce the evaluation

Evaluate `detector.py` directly on the authorized FakeSV dataset (`vid_time3_val.txt` or `vid_time3_test.txt`; both `benchmark.py` and `experiment.py` automatically filter out "辟谣" / debunking entries from the [public FakeSV temporal split](https://github.com/ICTMCG/FakeSV/tree/main/dataset/data-split/temporal), retaining the exact 2,536 train / 546 val / 542 test real-vs-fake videos):

```sh
python3 benchmark.py /path/to/DATA_ROOT --split test --smoke --workers 2
python3 benchmark.py /path/to/DATA_ROOT --split test --workers 16 --scores results/test_scores.json
```

Refit the 27 bounded ridge residual constants directly from the official FakeSV `DATA_ROOT` (standalone, no private cache required; optionally pass `--grid` to run the full 225-candidate validation search):

```sh
python3 experiment.py /path/to/DATA_ROOT --workers 16 --output results/refit.json
# Optional: add --grid to run the full hyperparameter grid search on val
python3 experiment.py /path/to/DATA_ROOT --workers 16 --grid --output results/refit_grid.json
```

Detailed evaluation notes, frozen metrics, and SHA-256 checksums are archived in [evaluation/README.zh-CN.md](evaluation/README.zh-CN.md), [results/metadata.json](results/metadata.json), and [manifest.json](manifest.json).

## Citation

```bibtex
@misc{fakenews2026formula,
  title        = {{Fake News Detection Without Neural Nets}},
  author       = {Yajie Zhang and Huaiwen Zhang},
  year         = {2026},
  howpublished = {Computer software, GitHub},
  url          = {https://github.com/yajiezhang881/fake-news-detection-without-neural-nets}
}
```
