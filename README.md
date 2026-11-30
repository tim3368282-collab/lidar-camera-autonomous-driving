# lidar-camera-autonomous-driving
RGB and LiDAR sensor fusion for autonomous driving control prediction using PyTorch.
RGB-LiDAR 多模態融合之自動駕駛控制預測

使用 PyTorch 實作 RGB 影像與 LiDAR 資訊融合，探索多模態深度學習於自動駕駛控制預測的應用。

一、專案簡介

本專案旨在探索如何整合 RGB 相機影像與 LiDAR 衍生表示，透過深度學習模型進行自動駕駛控制訊號預測。

本專案實作兩種不同的多模態特徵融合架構：

模型一：特徵串接模型（Feature Concatenation）：分別擷取 RGB 與 LiDAR 特徵，再透過特徵串接進行融合。

模型二：跨模態注意力模型（Cross-Modal Attention）：利用雙向多頭注意力機制，讓 RGB 與 LiDAR 特徵彼此交換資訊。

本專案希望透過不同的特徵融合方式，探索視覺資訊與空間感測資訊整合於自動駕駛控制預測的可行性。

二、模型架構

模型一：CNN 特徵串接融合

此模型使用兩個獨立的 CNN Encoder，分別處理 RGB 影像與 LiDAR 輸入，取得各自的特徵表示，再透過串接與全連接層進行融合，最後輸出三個控制相關預測值。

模型流程：
```text
RGB 影像
   ↓
CNN Encoder
   ↓
RGB 特徵 ─────────┐
                  ├→ 特徵串接 → 全連接層 → 控制預測
LiDAR 輸入 ───────┤
   ↓              │
CNN Encoder       │
   ↓              │
LiDAR 特徵 ────────┘
```

此架構作為基準模型，用於建立多模態特徵融合的初步實作。

模型二：跨模態注意力融合（Cross-Modal Attention）

第二種架構進一步導入 Multi-Head Attention，讓 RGB 與 LiDAR 特徵透過雙向注意力機制進行資訊交互。

主要處理流程：

使用獨立的 CNN Encoder 擷取 RGB 與 LiDAR 特徵。

將特徵圖轉換為 Token 序列。

執行 RGB-to-LiDAR Cross-Attention。

執行 LiDAR-to-RGB Cross-Attention。

聚合融合後的特徵，並透過預測頭輸出控制相關數值。

模型流程：
```text
RGB 影像                         LiDAR 輸入
   |                                 |
   v                                 v
CNN Encoder                     CNN Encoder
   |                                 |
   v                                 v
RGB Tokens                      LiDAR Tokens
   |                                 |
   +----------+     +----------------+
              |     |
              v     v
       雙向 Cross-Attention
       - RGB-to-LiDAR
       - LiDAR-to-RGB
              |
              v
           特徵聚合
              |
              v
         Control Head
              |
              v
           控制預測
```




本架構為跨模態融合的實驗性實作，目的在於探索注意力機制於不同感測器特徵整合上的應用。

三、使用技術
```text
程式語言： Python
深度學習框架： PyTorch
特徵擷取： Convolutional Neural Network（CNN）
特徵融合： Feature Concatenation
注意力機制： Multi-Head Attention、Cross-Modal Attention
應用領域： 自動駕駛、多模態深度學習、感測器融合
```
四、模型訓練結果與比較

本次重新實驗，使用一致的實驗條件，比較兩種不同的多模態特徵融合架構：

模型一：Feature Concatenation（特徵串接模型）
模型二：Cross-Modal Attention（跨模態注意力模型）

兩種模型皆使用 RGB 影像與 LiDAR 資訊作為輸入，並透過相同的資料集與訓練、驗證流程進行實驗，以觀察不同融合架構對控制預測結果的影響。

4.1 模型一：Feature Concatenation

模型一使用兩個獨立的 CNN Encoder，分別擷取 RGB 與 LiDAR 特徵，再透過 Feature Concatenation 整合兩種模態的特徵，最後輸入全連接層進行控制訊號預測。

訓練結果：
```text
Epoch	Training Loss	Validation Loss
1	0.085627	0.130104
2	0.060805	0.102852
3	0.043140	0.130055
4	0.031556	0.101129
5	0.023097	0.174322
6	0.016951	0.161266
7	0.012557	0.136816
8	0.011081	0.137946
9	0.010528	0.158867
10	0.008822	0.151994
11	0.009114	0.121720
```
最佳訓練結果：
```text
Best Epoch：4
Best Train Loss：0.031556
Best Validation Loss：0.101129
```
4.2 模型二：Cross-Modal Attention

模型二使用雙向 Multi-Head Cross-Attention，讓 RGB 與 LiDAR 特徵透過注意力機制交換資訊，再將融合後的特徵輸入 Control Head 進行預測。

訓練結果：
```text
Epoch	Training Loss	Validation Loss
1	0.069651	0.107584
2	0.033506	0.119831
3	0.020536	0.108252
4	0.012632	0.108745
5	0.007779	0.116199
6	0.006047	0.084591
7	0.005392	0.144328
8	0.004949	0.106338
9	0.004010	0.099948
```
最佳訓練結果：
```text
Best Epoch：6
Train Loss: 0.006047
Best Validation Loss：0.084591
```
4.3 兩種模型比較

以兩種模型訓練期間取得的最低 Validation Loss 作為比較依據：
```text
Feature Concatenation：0.101129
Cross-Modal Attention：0.084591
```
跨模態注意力模型的最低 Validation Loss 為 0.084591，低於特徵串接模型的 0.101129。

以特徵串接模型作為基準，Validation Loss 約降低 16.36%。

4.4 實驗結果分析

從目前的實驗結果可以觀察到：

 1.兩種模型皆能有效降低 Training Loss

隨著訓練進行，兩種模型的 Training Loss 均呈現下降趨勢，表示模型逐漸學習訓練資料中的特徵與控制訊號之間的關係。

 2.Cross-Modal Attention 取得較低的 Validation Loss

跨模態注意力模型的最低 Validation Loss 為 0.084591，相較於特徵串接模型的 0.101129 約降低 16.36%。

 3.兩種模型皆出現訓練與驗證誤差差距

兩種模型的 Training Loss 持續下降，但 Validation Loss 並未同步下降，顯示模型可能存在過度擬合（Overfitting）的情況。

 4.跨模態注意力具有進一步研究價值

雙向 Cross-Attention 能夠讓 RGB 與 LiDAR 特徵進行資訊交互。在本次實驗中，該架構取得較低的最佳 Validation Loss，顯示跨模態注意力是一種值得進一步探索的融合方法。

目前實驗結論：

在本次實驗設定下，Cross-Modal Attention 的最佳 Validation Loss 優於 Feature Concatenation。不過，單次實驗的最佳 Validation Loss 尚不足以證明注意力架構具有穩定且普遍的效能優勢，後續仍需要透過多次實驗及獨立測試集進一步驗證。

五、後續研究方向
```text
完整模型評估： 建立 Training、Validation 與 Testing 三階段的完整評估流程。
模型效能比較： 在一致的實驗條件下，進一步比較 Feature Concatenation 與 Cross-Modal Attention。
預測誤差分析： 使用 MAE、RMSE 等指標評估不同控制訊號的預測誤差。
過度擬合改善： 探討 Dropout、Weight Decay、Data Augmentation 等方法對模型泛化能力的影響。
注意力機制分析： 探討不同 Attention Head 數量、Token 數量與位置編碼對模型效能的影響。
計算成本比較： 分析不同融合架構的訓練時間、推論速度與模型參數量。
結果視覺化： 將預測控制訊號與 Ground Truth 進行比較，分析不同駕駛情境下的預測誤差。
```

六、專案檔案

模型一：autonomous_driving_feature_concatenation.ipynb

模型二：autonomous_driving_cross-attention.ipynb

包含以下內容：
```text
RGB 與 LiDAR 資料處理。
CNN Encoder 模型實作。
Feature Concatenation 融合架構。
Bidirectional Cross-Modal Attention 融合架構。
模型訓練與 Validation 流程。
Early Stopping 與最佳模型儲存。
兩種融合架構的實驗結果比較。
```

七、目前限制

本專案目前仍屬於多模態深度學習模型的實驗性研究，現階段成果具有以下限制：
```text
泛化能力仍待驗證： 目前主要使用 Validation Loss 比較模型，尚需透過獨立 Testing Dataset 評估模型在未見資料上的表現。
可能存在過度擬合： 兩種模型皆出現 Training Loss 持續下降，但 Validation Loss 波動的現象。
實驗穩定性： 目前尚未透過多個 Random Seeds 重複實驗，確認模型表現的穩定性。
真實道路應用限制： 目前的控制預測結果並不代表模型已具備真實道路環境中的安全駕駛能力。
```
因此，本專案的實驗結果主要用於研究不同多模態融合架構的學習表現，而非直接作為實際自動駕駛控制系統使用。

八、專案目標與成果

本專案透過 PyTorch 實作 RGB 與 LiDAR 多模態感測器融合，並建立兩種不同的深度學習架構：
```text
Feature Concatenation：透過特徵串接完成多模態資訊融合。
Cross-Modal Attention：透過雙向多頭注意力機制進行跨模態特徵交互。
```
透過一致的實驗條件進行模型訓練與驗證，初步比較兩種融合方法在控制預測任務上的表現。

本次實驗中，Cross-Modal Attention 取得較低的最佳 Validation Loss（0.084591），相較於 Feature Concatenation（0.101129）約降低 16.36%。

透過本專案，深入探索 CNN 特徵擷取、多模態特徵融合、Cross-Attention 與模型訓練評估流程，並累積多模態深度學習模型設計與實驗分析的實作經驗，作為後續人工智慧與自動駕駛相關研究的基礎。
