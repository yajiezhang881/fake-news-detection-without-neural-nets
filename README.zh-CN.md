# 无神经网络虚假短视频检测（Fake News Detection Without Neural Nets）

**78–96 行 Python 代码，零神经网络，能检测虚假新闻短视频吗？**

[浏览器交互 Demo](demo/index.html) · [下载代码](https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets/archive/refs/heads/main.zip) · [官方独立评测](evaluation/README.zh-CN.md) · [结果与灰区诊断](results/comparison.csv) · [English README](README.md)

不使用神经网络、梯度下降、预训练编码器或事后社交元数据，仅凭视频发布时刻的原始内容（视频画面、中文标题与已提取屏幕文字），虚假短视频检测在 **FakeSV** 上能做到什么程度？本仓库提供两套冻结的单文件、零神经网络检测程序：

- **纯数学公式版（[equation.py](equation.py)，78 行，0 个学习参数）：** 在 FakeSV 官方时间划分 542 条测试视频上取得 **69.95% Macro-F1**、**70.11% 准确率**与 **76.56% AUROC**。
- **公式主导轻量版 v2（[detector.py](detector.py)，96 行 / 4,335 字节，内置 27 个常数）：** 在原公式后叠加经去重训练集一步解析求解的**有界岭回归残差（`LIMIT = ±0.10`）**，无需外部权重文件，将官方 542 条测试集成绩提升至 **72.87% Macro-F1** 与 **73.06% 准确率**（**准确率 +2.95%，Macro-F1 +2.92%**），纯 CPU 端到端中位数延迟仅 **147 ms**。

[![浏览器交互 Demo 截图：展示灰区有界岭回归残差将原公式误判翻转为假新闻](docs/preview-zh.png)](demo/index.html)

## 浏览器交互 Demo（可直接部署至 Hugging Face Static Space）

[demo/](demo/) 目录提供了一套**零模型下载、100% 本地浏览器运行**的纯静态交互网页（[index.html](demo/index.html)、[style.css](demo/style.css)、[app.js](demo/app.js)、[demo/README.md](demo/README.md)），参考 [OCR Without Neural Nets](https://huggingface.co/spaces/Yesianrohn/ocr-without-neural-nets) 设计。原生 JavaScript 逐位复刻了 `detector.py` 的全部数学计算（NFKC 汉字 n-gram、8 项公式量、`64×96` 灰度抽帧 + Jacobi 特征值谱求解与 27 个内置常数），支持本地上传 MP4/WebM 视频、内置 4 组示例、中英文一键切换以及拖动 `LIMIT (0.00–0.10)` 滑块实时观察灰区翻转，视频全程不离本机。

```bash
python3 -m http.server 8000
# 浏览器打开 http://localhost:8000/demo/index.html?lang=zh
```

如需发布到 Hugging Face Spaces，直接将 `demo/` 目录推送至 Static Space 即可（[demo/README.md](demo/README.md) 已预置 `sdk: static` 元数据）。

## 快速开始

在 Python 3.10 及以上版本中安装锁定依赖（`numpy==2.2.6`、`av==17.1.0`）：

```sh
git clone https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets.git
cd fake-news-detection1-without-neural-nets
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 公式主导轻量版 v2（96 行，推荐）
.venv/bin/python detector.py "clip.mp4" --title "视频标题" --ocr "已提取的屏幕文字"

# 纯数学公式版（78 行，零参数）
.venv/bin/python equation.py "clip.mp4" --title "视频标题" --ocr "已提取的屏幕文字"
```

Python 接口调用示例：

```python
from detector import detect

result = detect("clip.mp4", title="视频标题", ocr="已提取的屏幕文字")
print(result["label"], round(result["score_real"], 4), round(result["correction"], 4))
```

两份脚本均做无状态单视频纯 CPU 推理，无需任何外部模型权重文件。

## 工作原理

1. **标题–OCR 跨模态对齐（`cov2`, `nov4`, `earlymass`, `head`）：** 对标题和屏幕文字做 NFKC 归一化并保留 `U+3400–U+9FFF` 汉字，度量标题 2-gram 在 OCR 中的覆盖率、OCR 相对标题的新颖 4-gram 比例、标题信息在 OCR 前段出现的加权质量以及首次命中位置。
2. **标题语言拓扑结构（`tdiv`, `tgini`, `tedge_eff`）：** 计算标题汉字多样性、字频基尼系数与相邻字符 2-gram 构图的度数有效度。
3. **视频画面谱特征（`principal`）：** 通过 PyAV 采样最多 20 帧 `64×96` 灰度图，逐帧去均值后构建帧间格拉姆矩阵 $\mathbf{X}\mathbf{X}^\top$，取最大特征值占比 $\lambda_{\max}/\sum_k\lambda_k$ 刻画画面静态/低秩程度。
4. **第一阶段——无参纯数学公式（[equation.py](equation.py) 与 [detector.py](detector.py)）：**
   $$\text{relation} = \sqrt{\operatorname{harmonic}(\text{cov2},\,\text{nov4}) \cdot \operatorname{ratio}(\text{earlymass},\,\text{head})}$$
   $$\text{texture} = \operatorname{harmonic}\big(\operatorname{odds}(\text{tdiv},\,\text{tgini}),\; \operatorname{odds}(\text{tedge\_eff},\,\text{principal})\big)$$
   $$s_{\text{raw}} = \text{relation} \times \text{texture} \in [0, 1]$$
   经 60 轮分组训练搜索选定并冻结（[搜索日志](docs/search-rounds.csv)）。
5. **第二阶段——有界岭回归残差（[detector.py](detector.py)，`LIMIT = 0.10`）：**
   补充 5 个轻量文本长度与数字密度量，连同全部 13 项的平方及截距构成 27 维向量，在 2,480 条去重官方训练样本上用类别平衡岭回归（$\lambda = 0.3$）一步解析求解残差 $y_{\text{real}} - s_{\text{raw}}$，并将修正量强制限幅在 $[-0.10, +0.10]$：
   - 原公式分数在 $[0.40, 0.60]$ 之外时，**绝对不会翻转原公式判定**；
   - 在 $[0.40, 0.60]$ 灰区（131 条测试视频）内，准确率从 **51.15% 跃升至 63.36%（+12.21%）**。

## 官方测试集结果（542 条）

下表全部行均覆盖 FakeSV 官方时间划分测试集 `vid_time3_test.txt` 相同的 **542 条视频**（真 238 / 假 304），精确率与召回率以假新闻为正类。

| 方法 | 代码 / 形态 | Macro-F1 | 准确率 | 假新闻精确率 | 假新闻召回率 | AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Level 3：纯数学公式（[equation.py](equation.py)） | 78 行（0 参数） | 69.95% | 70.11% | 75.54% | 69.08% | 76.56% |
| **公式主导轻量版 v2（[detector.py](detector.py)）** | **96 行 / 4.3 KB（27 常数）** | **72.87%** | **73.06%** | **77.82%** | **72.70%** | — |
| Level 2（初版，44 轮） | 规则集（含音频） | 73.56% | 73.80% | 77.93% | 74.34% | 73.06% |
| Level 2（+60 轮） | 规则集（含音频） | 77.99% | 78.23% | 81.63% | 78.95% | 76.37% |
| 传统机器学习（完整输入） | 外部模型（含音频） | 83.88% | 84.32% | 83.49% | 89.80% | 92.01% |

**公式主导轻量版 v2 关键诊断**（详见 [results/test_scores.json](results/test_scores.json) 与 [results/diagnostics.json](results/diagnostics.json)）：
- **无验证集过拟合**：选模集（350 条）`76.29%` → 冻结复核集（175 条）`72.57%` Acc / `72.09%` Macro-F1 → 官方测试集（542 条）**`73.06%` Acc / `72.87%` Macro-F1**。
- **残差净收益**：共翻转 42 条预测，**改对 29 条、改错 13 条（净增 +16 条）**；真/假两类召回均衡（`73.53%` vs. `72.70%`）。
- **CPU 推理速度**：端到端（含 PyAV 视频解码）单视频中位数 **147.3 ms**（均值 `330.0 ms`）；16 进程跑完 542 条视频共 **11.85 秒**。

分主题评测与指标明细见 [evaluation/metrics.csv](evaluation/metrics.csv)，版本演进见 [results/development.csv](results/development.csv)。

### 适用范围与局限性

- 捕捉的是发布期的跨模态对齐、语言结构与视频动态信号，不具备深度语义推理或外部事实核查能力。
- 屏幕文字（`--ocr`）默认使用已提取文本，脚本本身不含 OCR 引擎。

## 复现评测与拟合

使用 Python 标准库核验归档校验和并重算纯公式的计数指标：

```sh
(cd evaluation && python3 -B verify.py)
```

在授权 FakeSV 数据集上直接评测 `detector.py`（支持 `val` 与 `test`）：

```sh
python3 benchmark.py /path/to/DATA_ROOT --split test --smoke --workers 2
python3 benchmark.py /path/to/DATA_ROOT --split test --workers 16 --scores results/test_scores.json
```

复现离线残差拟合与冻结复核：

```sh
python3 experiment.py select --research /path/to/sv_math_level3 --data /path/to/DATA_ROOT --ml-run /path/to/ml_run
python3 experiment.py review --research /path/to/sv_math_level3 --data /path/to/DATA_ROOT --ml-run /path/to/ml_run
```

所有冻结产物与 SHA-256 校验清单分别归档在 [evaluation/](evaluation/README.zh-CN.md)、[results/](results/metadata.json) 与 [manifest.json](manifest.json)。

## 引用

```bibtex
@misc{fakenews2026formula,
  title        = {{Fake News Detection Without Neural Nets (Pure Math Edition)}},
  author       = {Yajie Zhang and Huaiwen Zhang},
  year         = {2026},
  howpublished = {Computer software, GitHub},
  url          = {https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets}
}
```
