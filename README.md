# Transformer-based Review Analysis

本项目使用 Transformer 模型对亚马逊乐器评论进行评分预测与摘要生成，旨在探索深度学习在自然语言处理任务中的应用。

## 项目概述

- **任务1：评分预测**（1-model-overall.py, 2-model-transformerOptimized.py）
  - Input：reviewText
  - Output：overall, 1-5 pionts
  - model：Only Encoder structure

- **任务2：摘要生成**（3-model-summary.py）
  - Input：reviewText
  - Output：review summary
  - model：Encoder-Decoder Transformer structure

## 数据集

使用 Kaggle 上的 [Amazon Musical Instruments Reviews](https://www.kaggle.com/datasets/eswarchandt/amazon-music-reviews) 数据集。

- 文件：`Musical_instruments_reviews.csv`
- 包含字段：`reviewText`, `overall`, `summary` 等

## 环境依赖

安装所需依赖：

```bash
pip install -r requirements.txt

