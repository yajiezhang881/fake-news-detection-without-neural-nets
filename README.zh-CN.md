# 不用神经网络的虚假新闻检测

**不用神经网络，不用梯度下降，仅靠 97 行 Python 代码。**

[在线体验 Demo](https://huggingface.co/spaces/yajie227/fake-news-detection-without-neural-nets) · [下载代码](https://github.com/yajiezhang881/fake-news-detection-without-neural-nets/archive/refs/heads/main.zip) · [评测与核验](evaluation/README.zh-CN.md) · [English](README.md)

只靠几十行代码，虚假短视频检测能做到什么程度？我们测量标题与屏幕文字的重合和先后位置、标题字符结构以及采样帧的画面主成分，用一条显式数学公式叠加轻量的有界岭回归残差判断新闻真假。

在 FakeSV 官方时间划分测试集上，这套 97 行代码的 Macro-F1 达到 **73.22%**，准确率达到 **73.43%**，AUROC 达到 **77.78%**，超过了 Wav2Vec、ViT、CAFE 和 TikTec 等深度学习基线。

整套方案在代码体量、求解成本与推理延迟上都足够轻量。完整推理仅 **97 行、4.4 KB**，全部 27 个常数内置于源码中，无需外部权重文件，通过线性方程组一步解析求解即可得到。纯 CPU 端到端推理中位数耗时 **142.83 ms/条**，平均 **334.98 ms/条**，包含 PyAV 视频解码与帧谱提取，屏幕文字由数据集提供；16 核跑完 542 条官方测试视频共耗时 **11.99 秒**。

[![交互 Demo 预览](docs/preview-zh.png)](https://huggingface.co/spaces/yajie227/fake-news-detection-without-neural-nets)

## 快速开始

在 Python 3.10 及以上版本中安装锁定依赖（`numpy==2.2.6`、`av==17.1.0`）：

```sh
git clone https://github.com/yajiezhang881/fake-news-detection-without-neural-nets.git
cd fake-news-detection-without-neural-nets
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 默认使用公式 + 有界残差（加 --no-residual 可切换为无残差纯公式）
.venv/bin/python detector.py "clip.mp4" --title "视频标题" --ocr "已提取的屏幕文字"
```

Python 接口调用示例：

```python
from detector import detect

result = detect("clip.mp4", title="视频标题", ocr="已提取的屏幕文字")
print(result["label"], round(result["score_real"], 4), round(result["correction"], 4))
```

脚本采用无状态单视频纯 CPU 推理，无需任何外部模型权重文件。

## 工作原理

1. **对齐标题与屏幕文字。** `tokens()` 与 `terms()` 对输入做 NFKC 归一化并保留 `U+3400–U+9FFF` 汉字，计算标题 2-gram 在屏幕文字中的覆盖率（`cov2`）、屏幕文字相对标题的新颖 4-gram 比例（`nov4`），以及共享词首次出现的位置（`earlymass`、`head`）。
2. **度量标题结构。** `terms()` 统计标题去重汉字占比（`tdiv`）与字频基尼系数（`tgini`），并将相邻字符 2-gram 构图计算节点度数有效度（`tedge_eff`），刻画标题表述的自然度。
3. **提取视频画面谱。** `spectrum()` 通过 PyAV 采样最多 20 帧 `64×96` 灰度图，逐帧去均值后构建帧间格拉姆矩阵，取最大特征值占比（`principal`）度量画面的静态与低秩程度。
4. **纯公式初判。** `value()` 使用比值、调和平均与优势比将上述 8 个量组合成图文关系项与质感项，相乘得到基础真实度分数 $s_{\mathrm{raw}} \in [0, 1]$。
5. **拟合与叠加有界残差。** [experiment.py](experiment.py) 在 2,482 条去重官方训练样本上，用类别平衡岭回归（λ = 0.3）一步解析求解 27 个残差常数（截距 + 13 个测量量及其平方）并内置到推理源码中。推理时 `classify()` 将残差限幅在 `[-0.10, +0.10]` 叠加回 $s_{\mathrm{raw}}$，大于 `0.5` 判真，否则判假；传入 `--no-residual`（或 `use_residual=False`）可切换为无残差纯公式。

$$
\begin{aligned}
\mathrm{relation} &= \sqrt{\mathrm{harmonic}(\mathrm{cov2}, \mathrm{nov4}) \cdot \mathrm{ratio}(\mathrm{earlymass}, \mathrm{head})} \\
\mathrm{texture} &= \mathrm{harmonic}\bigl(\mathrm{odds}(\mathrm{tdiv}, \mathrm{tgini}),\ \mathrm{odds}(\mathrm{tedge\_eff}, \mathrm{principal})\bigr) \\
s_{\mathrm{raw}} &= \mathrm{relation} \times \mathrm{texture} \in [0, 1]
\end{aligned}
$$

上述推理步骤全部封装在 **97 行**的 [detector.py](detector.py) 中，包含命令行入口、视频帧特征提取、数学公式与全部 27 个内置常数。离线拟合（[experiment.py](experiment.py)）与官方划分评测（[benchmark.py](benchmark.py)）单独存放。

## 官方测试集结果

| 方法 | 技术路线 | Accuracy | Macro-F1 |
| :--- | :--- | ---: | ---: |
| Wav2Vec | 音频预训练模型 | 69.58% | 68.95% |
| CAFE | 多模态神经网络 | 71.99% | 71.01% |
| ViT | 视觉 Transformer | 71.34% | 71.04% |
| TikTec | 多模态深度学习 | 72.21% | 72.03% |
| **本方案（[detector.py](detector.py)，97 行）** | **显式数学公式＋有界残差** | **73.43%** | **73.22%** |
| BERT | 预训练语言模型 | 77.43% | 77.40% |
| FANVM | 多模态对抗学习 | 78.89% | 78.41% |
| SV-FEND | 多模态 Transformer | 80.83% | 80.34% |
| FakingRecipe | 多模态深度学习 | 85.01% | 85.00% |
| ExMRD | 多模态深度学习 | 86.34% | 85.99% |

其余基线成绩引自 FakeSV 及相关论文在官方时间划分上公布的结果（归档于 [results/published_baselines.csv](results/published_baselines.csv)）。与 FakeSV 二分类评测协议一致，使用 [FakeSV 官方时间划分](https://github.com/ICTMCG/FakeSV/tree/main/dataset/data-split/temporal) 时需剔除「辟谣」类样本，仅保留「真」「假」两类（训练 2,536 条、验证 546 条、测试 542 条；官方公开测试列表共 720 条，其中 178 条为「辟谣」）。本方案不依赖预训练语言或视觉模型，在深度语义理解上仍落后于 BERT、FANVM、SV-FEND、FakingRecipe、ExMRD 等重型深度学习方法，但仅用 97 行 / 4.4 KB 纯 CPU 代码就在双指标上超过了 Wav2Vec、CAFE、ViT 和 TikTec。

### 适用范围与局限性

- **适用场景**：面向中文新闻短视频，适合在视频发布初期做低成本、纯 CPU 的快速初筛，不依赖 GPU 或外部权重文件。
- **主要局限**：模型只依赖标题、屏幕文字与画面变化的统计规律，不做外部事实检索，遇到“文风正规、画面正常，但时间、数据或人物细节被篡改”的假新闻容易漏判；同时公式针对中文标题与屏幕字幕设计，直接迁移到英文或无屏幕字幕的平台（如 TikTok）时效果会明显下降。
- **屏幕文字输入**：`--ocr` 需传入已提取的屏幕文字，脚本本身不含 OCR 识别引擎。

## 复现评测与拟合

在授权 FakeSV 数据集上直接评测 `detector.py`（支持 `val` 与 `test`；脚本会自动跳过 [FakeSV 官方时间划分](https://github.com/ICTMCG/FakeSV/tree/main/dataset/data-split/temporal) 中的「辟谣」标签，保留训练 2,536 / 验证 546 / 测试 542 条「真」「假」样本，可直接传入公开划分列表）：

```sh
python3 benchmark.py /path/to/DATA_ROOT --split test --smoke --workers 2
python3 benchmark.py /path/to/DATA_ROOT --split test --workers 16 --scores results/test_scores.json
```

仅凭官方 FakeSV 数据集目录直接复现 27 个残差常数的离线拟合与验证（无需额外私有缓存，可选加 `--grid` 运行全部 225 组超参数搜索）：

```sh
python3 experiment.py /path/to/DATA_ROOT --workers 16 --output results/refit.json
# 可选：加入 --grid 在验证集上复现完整超参数网格搜索
python3 experiment.py /path/to/DATA_ROOT --workers 16 --grid --output results/refit_grid.json
```

详细评测报告、冻结指标与全仓库 SHA-256 校验清单分别归档在 [evaluation/README.zh-CN.md](evaluation/README.zh-CN.md)、[results/metadata.json](results/metadata.json) 与 [manifest.json](manifest.json)。

## 引用

```bibtex
@misc{fakenews2026formula,
  title        = {{Fake News Detection Without Neural Nets}},
  author       = {Yajie Zhang and Huaiwen Zhang},
  year         = {2026},
  howpublished = {Computer software, GitHub},
  url          = {https://github.com/yajiezhang881/fake-news-detection-without-neural-nets}
}
```
