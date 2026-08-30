# Exploring Audio Representations Across Popular Music Eras

> A small-scale exploratory analysis using traditional audio features
> and MERT.

## Motivation

這個 side project 起源於一次很單純的聆聽經驗。我在聽 The Weeknd 的 **Out
of Time** 時，覺得其中的旋律與聲音質感非常熟悉；後來確認歌曲取樣自
Tomoko Aran 的 **Midnight
Pretenders**。這讓我開始注意現代流行音樂中的復古元素，並產生一個問題：**不同年代與不同熱門程度的歌曲，在聲音表徵上是否存在可以被量化的相似結構？**

這不是「預測歌曲會不會爆紅」的專案。歌曲的熱門程度還會受到歌手知名度、宣傳、發行策略、社群文化等許多非聲音因素影響。本專案只把音訊本身當成探索對象。

## Research Question

> Do songs from different eras and popularity levels exhibit meaningful
> similarity structure in their audio representations?

## Dataset

目前資料集包含 **30 首人工挑選的歌曲**：

-   9 首 Classic City Pop
-   13 首 Mainstream hits
-   8 首 Low-view indie tracks

每首歌曲皆由歌曲開頭人工裁切至約第一次副歌附近。相較於使用固定秒數的音訊片段，我希望以大致相近的歌曲結構區間進行比較，因此不同歌曲的實際片段長度並不一致。

這是一個研究設計假設：本專案本身並沒有證明「歌曲開頭至第一次副歌」一定是最具代表性的區間，而是將它作為這次探索中相對一致的比較範圍。

歌曲清單與 metadata 位於
[`data/metadata.csv`](data/metadata.csv)。音訊檔案因版權因素不放入公開
repository。

## Method

本專案比較兩種 representation。

### 1. Traditional audio-feature baseline

每首歌曲以人工設計的音訊特徵表示，包括：

-   BPM
-   RMS Energy
-   Spectral Centroid
-   Spectral Contrast
-   Zero Crossing Rate
-   13 MFCC means

音訊特徵由人工裁切後的完整片段計算。最後每首歌曲以 18 維 feature vector
表示，先使用 `StandardScaler` 標準化，再以 UMAP 壓縮到 2D
進行探索式視覺化。

### 2. MERT representation

使用預訓練音樂 representation model **MERT-v1-95M** 作為 feature
extractor。音訊先轉為 mono 並重採樣至 24 kHz，再以 10
秒為單位分段；若最後剩餘片段短於 1 秒則略過。

``` text
Manually clipped audio
        ↓
mono + 24 kHz
        ↓
10-second chunks
        ↓
MERT
        ↓
mean over time for each chunk
        ↓
one 768-D vector per chunk
        ↓
mean over chunks
        ↓
one 768-D embedding per song
        ↓
StandardScaler
        ↓
UMAP (2D visualization)
```

這裡的 MERT **不是分類器**，因此沒有 classification
accuracy。它的用途是把每首歌轉成 learned
representation，再觀察歌曲之間的鄰近結構。

另外，由於每個 chunk 的時間軸以及不同 chunks 最後都會被平均，這個
representation
比較接近整段音訊的整體聲音表徵，而不是保留歌曲從開頭到副歌的完整時間發展。

## Results

### Traditional features

![Baseline UMAP](results/baseline_umap.png)

在這 30 首歌曲、這組人工音訊特徵與目前 UMAP
設定下，不同群組大致混合，沒有觀察到非常明確的群組分離。以觀看數重新上色後，也沒有出現清楚的熱門程度分界。

這並不代表傳統音訊特徵「沒有用」，而只是表示在目前的資料集、特徵選擇與視覺化設定下，沒有看到明確的
group / popularity separation。

### MERT

![MERT UMAP](results/mert_umap.png)

MERT representation 中，部分 Classic City Pop
歌曲呈現較明顯的局部聚集；但並非所有 City Pop
都集中在同一區域。Mainstream hits 與 Low-view indie tracks
的分布則相對分散，也沒有形成單一清楚的「熱門歌曲群集」。

因此，目前結果**不支持「熱門歌曲具有一個單一共同聲音表徵」這種簡單假設**。圖中出現的局部結構也可能同時受到
genre、年代、製作風格、artist identity 等因素影響。

## Interpretation Notes

UMAP 是視覺化工具，不是原始 representation。本專案真正的 MERT
資料是每首歌的 768 維 embedding；768D 壓縮成 2D
一定會遺失資訊，因此不應把二維圖上的距離視為精確的音樂距離，也不應替
UMAP 的 X/Y 軸賦予「復古程度」「熱門程度」等語意。

比較適合的解讀方式，是觀察哪些歌曲在投影後形成局部鄰近關係，而不是替座標本身賦予意義。

另外，**Out of Time** 與 **Midnight Pretenders**
的鄰近關係不能被當成跨年代普遍關係的證據，因為前者直接 sample 後者。

## Limitations

這是一個 exploratory side project，而非正式的大規模 MIR
study。主要限制包括：資料量只有 30 首且由人工選歌；群組可能同時混入
genre、年代、artist、製作風格等 confounding
factors；歌曲片段是依結構人工裁切，因此實際長度並不一致；MERT pipeline
將時間軸與不同 chunks 做平均，因此會犧牲歌曲隨時間發展的資訊；UMAP
是降維後的探索式視覺化，也不能單靠 2D 圖做因果或普遍性結論。

## What I Learned

這個專案一開始來自「熱門歌曲之間會不會存在某種共同聲音規律？」的直覺，但實驗結果沒有支持如此簡單的結論。

過程中我更重要的收穫是：**分析的目的不是想辦法證明原本的猜想，而是用資料檢查猜想站不站得住腳，並理解
representation、視覺化與資料選擇各自帶來的限制。**

同時，從 traditional features 到 MERT，我也更具體地理解了「人工設計的
feature」與「pretrained model learned
representation」之間的差異，以及高維 representation
在降維視覺化後應該如何更謹慎地解讀。

## Repository Structure

``` text
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── metadata.csv
│   └── metadata_with_baseline.csv
├── src/
│   ├── prepare_metadata.py
│   ├── extract_baseline_features.py
│   ├── visualize_baseline_umap.py
│   ├── extract_mert_embeddings.py
│   └── visualize_mert_umap.py
├── outputs/
│   └── generated MERT embeddings (not committed)
├── results/
│   ├── baseline_umap.png
│   └── mert_umap.png
└── music/
    └── local MP3 files (not committed)
```

## Reproducing the Analysis

Create an environment and install dependencies:

``` bash
pip install -r requirements.txt
```

Place the manually clipped audio files in `music/`, with filenames
matching `data/metadata.csv`.

The core analysis can then be reproduced with:

``` bash
python src/extract_baseline_features.py
python src/visualize_baseline_umap.py
python src/extract_mert_embeddings.py
python src/visualize_mert_umap.py
```

`data/metadata_with_baseline.csv` and the figures in `results/` preserve the completed experiment outputs. MERT embeddings are generated locally and are not committed to the repository.
Re-running feature extraction may produce small numerical differences
across library or model versions.
