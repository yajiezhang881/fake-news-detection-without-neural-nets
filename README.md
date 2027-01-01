# Fake News Detection Without Neural Nets

**Can a single formula detect fake news in short videos?**

[Download code](https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets/archive/refs/heads/main.zip) · [Official evaluation](evaluation/README.zh-CN.md) · [中文说明](README.zh-CN.md)

How far can a mathematical formula go on FakeSV? We measure how a video's Chinese title overlaps with its on-screen text, where the shared expressions first appear, and how much of the variation in sampled frames is captured by one component. A single formula combines these measurements into a score.

On the **542 videos** in the FakeSV official time-based test split, the frozen formula reaches **69.95% Macro-F1** and **76.56% AUROC**. Inference fits in **78 lines of Python** and runs offline without training or a model file.

## Usage

Install the pinned dependencies with Python 3.10 or later. Replace the video path and the two quoted placeholders with your own inputs.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python equation.py "clip.mp4" --title "Chinese video title" --ocr "Chinese on-screen text"
```

Supply the text already extracted from the screen. The script reads video frames, and OCR is a separate step. The JSON output includes `label` (`真` for real, `假` for fake), `score_real`, an uncalibrated `confidence`, and the two factors under `reason`.

## How it works

1. Normalize the title and supplied screen text with NFKC, and keep characters in U+3400–U+9FFF. Measure title bigram coverage in the screen text, new screen-text four-character sequences, and the first positions of shared bigrams.
2. Measure the title's ratio of unique characters, the Gini coefficient of character counts, and the concentration of degrees in the graph built from adjacent characters.
3. Sample up to 20 grayscale frames and center each by its mean brightness. Compute the Gram matrix of the flattened frames, then divide its largest eigenvalue by the sum of its eigenvalues.
4. Combine the text alignment and structure terms using ratios and harmonic means. The formula labels a video real when its score exceeds 0.5. The implementation and fallback values are in [equation.py](equation.py).

The expression was selected after 60 rounds of search on grouped subsets of the training split. It reached 72.03% Macro-F1 on the official validation split and was kept frozen for the test. [Search log](docs/search-rounds.csv)

## Official test results

| Method | Macro-F1 | Accuracy | Precision | Recall | AUROC |
|---|---:|---:|---:|---:|---:|
| Level 3 | **69.95%** | 70.11% | 75.54% | 69.08% | 76.56% |
| Level 2 (initial, 44 rounds) | 73.56% | 73.80% | 77.93% | 74.34% | 73.06% |
| Level 2 (+60 rounds) | 77.99% | 78.23% | 81.63% | 78.95% | 76.37% |
| Classical machine learning (full input) | 83.88% | 84.32% | 83.49% | 89.80% | 92.01% |

Precision and recall use fake news as the positive class. All rows cover the same 542 videos. Level 3 uses frames, title and supplied on-screen text. The comparison systems also use audio. The classical result was recomputed from its archived predictions. [Per-topic results and metrics](evaluation/metrics.csv)

## Reproduce the evaluation

Run the following command to verify the archived checksums and recompute count-based metrics from the published confusion matrices with the Python standard library.

```sh
(cd evaluation && python3 -B verify.py)
```

The independent evaluation scripts, official split checksum and instructions for using the authorized dataset and frozen artifacts are under [evaluation](evaluation/README.zh-CN.md).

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
