# weather-lstm

気象庁オープンデータ（東京）を使い、PyTorch の LSTM で気温の時系列予測を行うMLプロジェクト。

VSCode + Claude Code + Google Colab（GPU）を組み合わせたワークフロー。

## 概要

- **データ**: [気象庁 過去の気象データ・ダウンロード](https://www.data.jma.go.jp/risk/obsdl/)（東京 日別気温）
- **目的**: 過去 N 日間の気温から翌 M 日間の気温を予測（多ステップ予測）
- **技術**: PyTorch LSTM / scikit-learn（前処理） / pandas / matplotlib
- **実行環境**: Google Colab（GPU: T4 / A100）

## ノートブック構成

| ファイル | 内容 |
|---------|------|
| `01_eda.ipynb` | データ読み込み・時系列可視化・季節性・欠損確認 |
| `02_preprocess.ipynb` | スケーリング・スライディングウィンドウ・train/val/test 分割 |
| `03_model.ipynb` | PyTorch LSTM の構造を丁寧に確認しながら実装・学習 |
| `04_predict.ipynb` | 推論・多ステップ予測・評価（MAE/RMSE） |

## フォルダ構成

```
weather-lstm-project/
├── data/
│   ├── raw/          ← 気象庁からDLしたCSV（gitignore）
│   └── processed/    ← 前処理済みデータ（gitignore）
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocess.ipynb
│   ├── 03_model.ipynb
│   └── 04_predict.ipynb
├── src/
│   ├── data/         ← データ読み込み・前処理ユーティリティ
│   ├── models/       ← LSTMモデル定義
│   └── visualization/
├── reports/          ← グラフ出力
└── README.md
```

## データの準備

1. [気象庁 過去の気象データ・ダウンロード](https://www.data.jma.go.jp/risk/obsdl/) を開く
2. 地点: **東京**、期間: **2014-01-01〜2023-12-31**（10年分）、項目: **日平均気温**
3. ダウンロードした CSV を Google Drive の `project/weather-lstm/raw/` に配置

## 実行環境

Google Colab で実行。Drive マウントしてデータ読み込み。

```python
from google.colab import drive
drive.mount('/content/drive')
DATA_RAW = Path('/content/drive/MyDrive/project/weather-lstm/raw')
```

GPU 確認:

```python
import torch
print(torch.cuda.is_available())       # True なら GPU 使用可
print(torch.cuda.get_device_name(0))   # 例: Tesla T4
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

## 作者

niikun — 他のプロジェクトは [niikun.net](https://niikun.net) にまとめています。
