# FakeSV 官方测试集独立评测与核验

本页记录 **[detector.py](../detector.py)（97 行 / 4,483 字节）** 在 [FakeSV 官方时间划分](https://github.com/ICTMCG/FakeSV/tree/main/dataset/data-split/temporal)测试集 `vid_time3_test.txt` 剔除「辟谣」标签后（公开列表共 720 条，剔除 178 条「辟谣」，保留 **542 条**「真」「假」二分类视频：真新闻 238 条、假新闻 304 条；同口径下训练 / 验证集分别为 2,536 / 546 条）的默认模式（公式 + 有界残差）与 `--no-residual`（无残差纯公式）完整评测结果。`benchmark.py` 与 `experiment.py` 均内置自动跳过「辟谣」标签逻辑，可直接传入官方公开划分列表。

## 整体表现

以假新闻为正类，Macro-F1 为真假两类 F1 的算术平均，AUROC 使用假类分数 `1 - score_real` 计算（同分按半分计）。

| 运行模式 | 参数形态 | Macro-F1 | 准确率 | 假类精确率 | 假类召回率 | 真类 F1 | 假类 F1 | AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **默认：公式 + 有界残差（`detector.py`）** | **内置 27 常数（`LIMIT = ±0.10`）** | **73.22%** | **73.43%** | **77.97%** | **73.36%** | **70.85%** | **75.59%** | **77.78%** |
| 无残差纯公式（`detector.py --no-residual`） | 0 参数 | 69.95% | 70.11% | 75.54% | 69.08% | 67.73% | 72.16% | 76.56% |

### 混淆矩阵

| 运行模式 | 真判真 (TN) | 误报 (FP) | 漏判 (FN) | 假判假 (TP) | 正确数 / 总数 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **默认：公式 + 有界残差** | **175** | **63** | **81** | **223** | **398 / 542** |
| 无残差纯公式（`--no-residual`） | 170 | 68 | 94 | 210 | 380 / 542 |

* 相比纯公式模式，默认有界残差在官方测试集上共翻转 42 条预测：**改对 30 条、改错 12 条（净多判对 18 条）**，Macro-F1 提升 `3.27` 个百分点，AUROC 提升 `1.22` 个百分点。
* 在纯公式分数位于 `[0.40, 0.60]` 的 131 条边界视频上，纯公式准确率为 `51.15%`，默认模式为 `64.89%`。

## 推理开销与体量

仅读取视频帧、标题与数据集提供的屏幕文字（不读取音轨、评论或账号信息），无需任何外部权重文件，单条视频独立推理。

| 运行模式 | 源码行数 | 源码体积 | 外部权重文件 | CPU 中位数耗时 | CPU 平均耗时 | 542 条总耗时 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **默认：公式 + 有界残差** | 97 行 | 4,483 字节 | 0 | 142.83 ms/条 | 334.98 ms/条 | 11.99 s（16 进程） |
| 无残差纯公式（`--no-residual`） | 97 行 | 4,483 字节 | 0 | 148.97 ms/条 | 339.16 ms/条 | 12.15 s（16 进程） |

542 条测试视频中 0 条缺失，24 条因原始文件部分截断触发 `partial_decode` 容错回退，全部保留计分，未剔除任何样本。

## 复现与核验

### 1. 复现官方测试集评测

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
