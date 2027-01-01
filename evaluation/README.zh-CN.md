# FakeSV 官方测试集独立评测与核验

本页记录 **公式 + 有界残差（`detector.py`，96 行）** 与 **纯数学公式（`equation.py`，78 行）** 在 FakeSV 官方时间划分测试集 `vid_time3_test.txt`（共 **542 条视频**，真新闻 238 条、假新闻 304 条）上的完整评测与核验结果。

## 整体表现

以假新闻为正类，Macro-F1 为真假两类 F1 的算术平均，AUROC 使用假类分数 `1 - score_real` 计算（同分按半分计）。

| 方案 | 代码 / 形态 | Macro-F1 | 准确率 | 假类精确率 | 假类召回率 | 真类 F1 | 假类 F1 | AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **公式 + 有界残差（[detector.py](../detector.py)）** | **96 行 / 4,335 字节（27 常数）** | **72.87%** | **73.06%** | **77.82%** | **72.70%** | **70.56%** | **75.17%** | **77.80%** |
| 纯数学公式（[equation.py](../equation.py)） | 78 行 / 3,506 字节（0 参数） | 69.95% | 70.11% | 75.54% | 69.08% | 67.73% | 72.16% | 76.56% |

### 混淆矩阵

| 方案 | 真判真 (TN) | 误报 (FP) | 漏判 (FN) | 假判假 (TP) | 正确数 / 总数 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **公式 + 有界残差（`detector.py`）** | **175** | **63** | **83** | **221** | **396 / 542** |
| 纯数学公式（`equation.py`） | 170 | 68 | 94 | 210 | 380 / 542 |

* 相比纯数学公式，有界残差（`LIMIT = ±0.10`）在官方测试集上共翻转 42 条预测：**改对 29 条、改错 13 条（净多判对 16 条）**，Macro-F1 提升 `2.92` 个百分点，AUROC 提升 `1.24` 个百分点。
* 在公式分数位于 `[0.40, 0.60]` 的 131 条边界视频上，纯公式准确率为 `51.15%`，加入有界残差后为 `63.36%`。

## 推理开销与体量

两套脚本均只读取视频帧、标题与数据集提供的屏幕文字（不读取音轨、评论或账号信息），无需任何外部权重文件，单条视频独立推理。

| 方案 | 源码行数 | 源码体积 | 外部权重文件 | CPU 中位数耗时 | CPU 平均耗时 | 542 条总耗时 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **公式 + 有界残差（`detector.py`）** | 96 行 | 4,335 字节 | 0 | 147.34 ms/条 | 329.95 ms/条 | 11.85 s（16 进程） |
| 纯数学公式（`equation.py`） | 78 行 | 3,506 字节 | 0 | 148.97 ms/条 | 339.16 ms/条 | 12.15 s（16 进程） |

542 条测试视频中 0 条缺失，24 条因原始文件部分截断触发 `partial_decode` 容错回退，全部保留计分，未剔除任何样本。

## 复现与核验

### 1. 复现 `detector.py` 官方测试集评测

在拥有授权 FakeSV 数据的机器上运行（`DATA_ROOT` 包含 `fakesv/fake_sv.json`、`fakesv/video/*.mp4` 与 `data/FakeSV/data-split/vid_time3_test.txt`）：

```sh
python3 benchmark.py /path/to/DATA_ROOT --split test --workers 16 --scores results/test_scores.json
```

### 2. 核验仓库文件 SHA-256 校验清单

在仓库根目录用 Python 标准库校验所有受控文件未被篡改：

```sh
python3 -c "import hashlib,json,pathlib; m=json.loads(pathlib.Path('manifest.json').read_text()); assert all(hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()==v for k,v in m.items()); print(f'OK: {len(m)} files verified')"
```

详细指标文件：[test_scores.json](../results/test_scores.json) · [diagnostics.json](../results/diagnostics.json) · [comparison.csv](../results/comparison.csv) · [manifest.json](../manifest.json)
