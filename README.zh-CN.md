# 不用神经网络的虚假新闻检测

**一条数学公式，能识别短视频中的虚假新闻吗？**

[下载代码](https://github.com/yajiezhang881/fake-news-detection1-without-neural-nets/archive/refs/heads/main.zip) · [官方评测报告](evaluation/README.zh-CN.md) · [English](README.md)

只用数学公式，短视频虚假新闻检测能做到什么程度？我们计算视频标题与屏幕文字的重合程度、共有片段首次出现的位置，以及抽取帧的主特征值占比，再用一条公式把这些量合成分数。

在 FakeSV 官方时间测试集的 **542 条视频**上，冻结公式的 Macro-F1 为 **69.95%**，AUROC 为 **76.56%**。推理程序共 **78 行 Python**，安装依赖后即可离线运行，无需训练或下载模型文件。

## 使用

使用 Python 3.10 或更高版本。将视频路径和引号中的占位文字换成待检测内容。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python equation.py "clip.mp4" --title "视频标题" --ocr "已提取的屏幕文字"
```

`--ocr` 接收已提取的屏幕文字。程序读取视频画面，文字识别需另行完成。输出 JSON 中，`label` 为“真”或“假”，`score_real` 为真实支持度，`confidence` 为未经概率校准的置信度，`reason` 给出公式相乘的两项。

## 实现

1. **文字对应。** 对标题和屏幕文字做 NFKC 规范化，保留 U+3400–U+9FFF 范围内的字符。计算标题双字片段在屏幕文字中的覆盖率、屏幕文字新增的四字片段比例，以及共有双字片段首次出现的位置。
2. **标题结构。** 计算不同字符占比、字符出现次数的基尼系数，以及由不同相邻字对构成的图中节点度数的集中程度。
3. **视频画面。** 最多抽取 20 张灰度帧。每帧减去自身平均亮度后展平，以各帧向量的内积构成 Gram 矩阵，再求最大特征值占所有特征值之和的比例。
4. **公式判定。** 用比值与调和平均组合文字和画面测量值。真实支持度大于 0.5 判真。公式和边界处理见 [equation.py](equation.py)。

公式由训练集分组上的 60 轮表达式搜索选出。冻结后，官方验证集上的 Macro-F1 为 72.03%，官方测试也使用同一版本。[逐轮搜索记录](docs/search-rounds.csv)

## 官方测试结果

| 方法 | Macro-F1 | 准确率 | 假类精确率 | 假类召回率 | AUROC |
|---|---:|---:|---:|---:|---:|
| Level 3 | **69.95%** | 70.11% | 75.54% | 69.08% | 76.56% |
| Level 2 初始 44 轮 | 73.56% | 73.80% | 77.93% | 74.34% | 73.06% |
| Level 2 追加 60 轮 | 77.99% | 78.23% | 81.63% | 78.95% | 76.37% |
| 传统机器学习完整模式 | 83.88% | 84.32% | 83.49% | 89.80% | 92.01% |

所有结果均基于同一批 542 条视频。Level 3 使用画面、标题和屏幕文字，两版 Level 2 与传统机器学习完整模式还使用音轨。传统机器学习成绩通过已保存的逐条预测重新计分。[分主题与完整指标](evaluation/metrics.csv)

## 复现评测

在仓库根目录执行以下命令，即可用 Python 标准库核验存档摘要，并根据公开的混淆矩阵复算分类指标。

```sh
(cd evaluation && python3 -B verify.py)
```

授权数据、冻结文件和独立评测脚本的使用方式见[复现说明](evaluation/README.zh-CN.md)。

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
