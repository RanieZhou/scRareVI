# scRareVI 方法设计方案

## 基于 scVI latent space 与 LoRAS-style oversampling 的稀有细胞识别框架

---

## 1. 方法定位

本方法面向的不是全数据集的通用细胞类型注释，而是：

> **给定一个已经由专家、文献或已有单细胞分析确认的稀有细胞类型/状态，在新的 scRNA-seq/snRNA-seq 数据集中识别相同或相似的稀有细胞。**

因此，本方法属于：

```text
targeted rare-cell annotation / retrieval
```

而不是：

```text
global cell-type annotation
```

也就是说，模型每次默认针对一种目标稀有细胞建立一个 one-vs-rest 识别器：

```text
target rare cell = 1
all other cells  = 0
```

原文 sc-SynO 的逻辑也是类似的：
先指定一个 expert-annotated rare-cell population，然后把该任务转化为极端类别不平衡下的监督分类问题，使用 LoRAS 生成 synthetic minority samples，再训练 KNN 或 logistic regression 分类器在新数据集中识别该目标稀有细胞。

---

## 2. 核心研究假设

本方法的核心假设是：

> 相比于在 marker gene expression space 中进行过采样，在 scVI 学到的 batch-aware probabilistic latent space 中进行 rare-cell oversampling，可以更稳定地扩展稀有细胞的局部流形，从而提高跨数据集 rare-cell detection 的 recall，同时通过 calibration 和 reject option 控制 false positives。

简化后：

```text
scVI 提供更稳健的细胞表征空间；
LoRAS-style oversampling 扩展 rare-cell minority class；
分类器完成 rare-vs-other 识别；
calibration / rejection 控制误报。
```

---

## 3. 方法名称建议

更推荐的方法名称：

```text
scRareVI
```

或更概念化的名称：

```text
Probabilistic latent oversampling for rare-cell annotation
```

论文标题可考虑：

> **A probabilistic latent oversampling framework for rare-cell annotation across single-cell datasets**

方法内部可以描述为：

```text
We implement the framework using scVI as the latent backbone and LoRAS-inspired rare-cell oversampling.
```

---

## 4. 输入与输出

### 4.1 输入

本方法需要两个层面的输入。

#### Reference dataset

```text
1. scRNA-seq / snRNA-seq count matrix
2. 已有 cell-type annotation / cluster annotation / expert label
3. 目标 rare-cell type 或 rare-cell state 的定义
```

例如：

```text
target rare cell = proliferative cardiomyocyte
```

或：

```text
target rare cluster = 119_Pvalb Vipr2
```

#### Query dataset

```text
1. 新的 scRNA-seq / snRNA-seq count matrix
2. 可选：batch、donor、platform、disease condition 等 covariates
```

Query dataset 中不需要预先知道哪些细胞是目标稀有细胞。
模型的目标就是在 query dataset 中寻找 candidate rare cells。

---

### 4.2 输出

模型输出不是单纯的 hard label，而是：

```text
cell_id
rare-cell probability
confidence score
prototype distance
local density score
rejection / OOD status
```

最终只报告真实 query cells 中的 candidate rare cells。
Synthetic rare cells 只用于训练分类器，不参与最终生物学解释。

---

## 5. 标签定义：0/1 标签如何产生

### 5.1 scVI 训练阶段不用 0/1 标签

scVI 是无监督表征学习模型。
训练 scVI 时使用：

```text
count matrix
batch / donor / platform covariates
```

不使用：

```text
rare_label = 1 / 0
```

因此：

```text
稀有细胞参与 scVI 训练；
但 scVI 不知道哪些细胞是稀有细胞。
```

---

### 5.2 0/1 标签用于后续 LoRAS 与分类器

scVI 训练完成后，会给每个真实细胞输出一个 latent embedding：

```text
cell_i → z_i
```

然后根据 reference dataset 中已有的专家注释或 cluster 注释生成二分类标签：

```text
if cell_type == target_rare_cell_type:
    rare_label = 1
else:
    rare_label = 0
```

例如：

| cell_id  | 原始注释                    | rare_label |
| -------- | --------------------------- | ---------: |
| cell_001 | cardiomyocyte               |          0 |
| cell_002 | endothelial                 |          0 |
| cell_003 | proliferative cardiomyocyte |          1 |
| cell_004 | fibroblast                  |          0 |
| cell_005 | proliferative cardiomyocyte |          1 |

如果目标是 cluster：

```text
if cluster_id in target_rare_clusters:
    rare_label = 1
else:
    rare_label = 0
```

例如：

```python
target = "proliferative cardiomyocyte"

adata.obs["rare_label"] = (
    adata.obs["cell_type"] == target
).astype(int)
```

或：

```python
target_clusters = ["119_Pvalb Vipr2"]

adata.obs["rare_label"] = (
    adata.obs["cluster_annotation"].isin(target_clusters)
).astype(int)
```

---

## 6. 整体方法流程

### Step 1：训练 scVI latent space

使用 reference dataset 中的所有真实细胞训练 scVI：

```text
X_reference_counts
        ↓
scVI
        ↓
Z_reference
```

其中：

```text
Z_reference = 每个真实细胞的 latent representation
```

注意：

```text
rare cells 参与 scVI 训练；
但 rare/other 标签不参与 scVI 训练。
```

scVI 的作用是学习一个比 raw expression / marker expression 更稳定的 latent space，以缓解 dropout、library size、batch effect、platform difference 等技术因素的影响。

---

### Step 2：映射 query cells

将 query dataset 映射到同一个 scVI latent space：

```text
X_query_counts
        ↓
trained scVI / reference mapping
        ↓
Z_query
```

主实验建议采用：

```text
reference-only training + query mapping
```

不建议主实验一开始就采用：

```text
reference + query joint training
```

因为 joint training 容易被质疑存在 transductive setting 或 query information leakage。
可以把 joint training 放到 supplementary analysis。

---

### Step 3：根据已有注释生成 binary label

在 reference latent space 中，将已有 cell annotation 转换为 one-vs-rest 标签：

```text
target rare cell = 1
all other cells  = 0
```

得到：

```text
Z_rare  = rare_label = 1 的 latent embeddings
Z_other = rare_label = 0 的 latent embeddings
```

---

### Step 4：在 scVI latent space 中做 LoRAS-style oversampling

原文 LoRAS 的基本思想：

```text
minority class local neighborhood
        ↓
Gaussian noise 生成 shadowsamples
        ↓
convex combination
        ↓
synthetic minority samples
```

我们的基础版：

```text
Z_rare
        ↓
LoRAS in scVI latent space
        ↓
Z_rare_synthetic
```

增强版：

```text
scVI posterior q(z|x)
        ↓
posterior sampling
        ↓
local convex combination
        ↓
posterior-aware synthetic rare latent samples
```

这里合成的是：

```text
synthetic latent samples
```

不是合成真实 count matrix。

这些 synthetic samples 只用于训练分类器，不能用于：

```text
differential expression analysis
marker gene discovery
trajectory inference
cell-cell communication analysis
biological interpretation
```

---

### Step 5：构建增强后的分类器训练集

增强训练集：

```text
Z_train_augmented =
    real rare-cell latent vectors
  + synthetic rare-cell latent vectors
  + real other-cell latent vectors
```

对应标签：

```text
real rare cells        → 1
synthetic rare cells   → 1
real other cells       → 0
```

然后训练 rare-vs-other classifier。

---

### Step 6：训练 rare-cell classifier

#### 基础分类器

用于对齐原文 sc-SynO：

```text
logistic regression
KNN
```

#### 强 baseline

```text
random forest
XGBoost / LightGBM
class-weighted logistic regression
focal-loss MLP
```

#### 主模型建议

```text
calibrated one-vs-rest classifier
```

输出：

```text
P(rare cell | z)
```

也就是每个 query cell 属于目标 rare-cell population 的概率。

---

### Step 7：Calibration 与 rejection

这一步是我们相对原文的重要升级。

原文主要关注：

```text
precision
recall
F1-score
```

我们进一步加入：

```text
probability calibration
prototype-distance threshold
local-density threshold
OOD / target-absent rejection
```

最终判定逻辑：

```text
if P(rare) ≥ probability_threshold
and distance_to_rare_prototype ≤ distance_threshold
and local_density_score ≥ density_threshold:
    call as candidate rare cell
else:
    reject / non-rare
```

这样模型不仅能“找得多”，还要能“误报可控”。

---

## 7. 最终 pipeline

```text
Input:
    reference count matrix
    expert rare-cell labels / cell annotations
    query count matrix

Step 1:
    Train scVI on real reference cells

Step 2:
    Map reference and query cells into scVI latent space

Step 3:
    Generate binary label from existing annotation:
        target rare cell = 1
        all other cells  = 0

Step 4:
    Extract rare-cell latent vectors from reference

Step 5:
    Generate synthetic rare latent samples using:
        LoRAS
        or posterior-aware LoRAS

Step 6:
    Train rare-vs-other classifier on:
        real rare cells
        synthetic rare cells
        real other cells

Step 7:
    Calibrate classifier using real held-out cells

Step 8:
    Select threshold using validation data

Step 9:
    Apply model to query cells

Output:
    candidate rare cells
    rare-cell probability
    confidence score
    rejection / OOD status
```

---

## 8. 与原文 sc-SynO 的区别

| 模块       | 原文 sc-SynO                                           | 本方法                                                                          |
| ---------- | ------------------------------------------------------ | ------------------------------------------------------------------------------- |
| 问题定义   | targeted rare-cell annotation                          | targeted rare-cell annotation / retrieval                                       |
| 表征空间   | marker gene expression space                           | scVI probabilistic latent space                                                 |
| 过采样方法 | LoRAS                                                  | LoRAS / posterior-aware LoRAS                                                   |
| 合成样本   | selected feature space 中的 synthetic minority samples | scVI latent space 中的 synthetic rare latent samples                            |
| 分类器     | KNN / logistic regression                              | calibrated classifier / prototype classifier                                    |
| 输出       | rare / non-rare prediction                             | probability + confidence + rejection                                            |
| 主要评价   | precision / recall / F1                                | AUPRC、FDR、calibration、target-absent false positives                          |
| 主要创新   | oversampling 用于 rare-cell detection                  | probabilistic latent oversampling + false-positive-controlled rare-cell calling |

---

## 9. 实验设计

### 9.1 原文复现实验

目的：证明本方法在原文任务上至少不弱于 sc-SynO。

建议使用：

```text
1. proliferative cardiomyocytes
2. Allen Brain Atlas 119_Pvalb Vipr2
3. cardiac glial cells 作为 sanity check
```

其中：

```text
proliferative cardiomyocytes
```

比 cardiac glial cells 更适合作为核心实验，因为它属于边界更模糊的 transient cell state。

---

### 9.2 外部 benchmark 数据集

推荐优先级：

| 优先级 | 数据集方向                        | 目标 rare population                                |
| -----: | --------------------------------- | --------------------------------------------------- |
|      1 | 原文 proliferative cardiomyocytes | transient proliferative cardiomyocytes              |
|      2 | 原文 Allen Brain Atlas            | 119_Pvalb Vipr2 或其他低频 cluster                  |
|      3 | Human pancreas datasets           | epsilon cells                                       |
|      4 | Human Lung Cell Atlas             | ionocytes / tuft cells / neuroendocrine cells       |
|      5 | Heart Cell Atlas                  | conduction-system-like cells / pacemaker-like cells |
|      6 | TISCH2 / tumor datasets           | rare immune or tumor-associated states              |

第一版不建议直接以癌症数据为主。
癌症数据 patient heterogeneity 大，malignant annotation 复杂，容易把方法学问题和生物学问题混在一起。

---

### 9.3 Ablation study

必须做 ablation，否则容易被认为只是 scVI 和 LoRAS 的简单组合。

| 实验组                              | 目的                        |
| ----------------------------------- | --------------------------- |
| sc-SynO 原文方法                    | 原始 baseline               |
| marker expression + LR/KNN          | 原文 feature-space baseline |
| PCA + LoRAS                         | 简单低维 baseline           |
| scVI latent + no oversampling       | 判断 scVI latent 本身的效果 |
| scVI latent + random oversampling   | 判断是否只是样本数增加      |
| scVI latent + SMOTE                 | 经典 oversampling baseline  |
| scVI latent + LoRAS                 | 基础主方法                  |
| scVI latent + posterior-aware LoRAS | 增强主方法                  |
| scANVI direct prediction            | 强 annotation baseline      |
| scANVI latent + LoRAS               | 半监督 latent baseline      |

---

### 9.4 Negative control

必须加入：

```text
target-absent query dataset
```

即 query dataset 中理论上不存在目标 rare-cell type。

评估模型是否会硬判出 rare cells：

```text
false positive calls
false discovery rate
OOD score distribution
rejection rate
```

这是本方法相对原文的重要升级之一。

---

## 10. 评价指标

### 10.1 主指标

```text
AUPRC
precision
recall
F1-score
recall at fixed FDR
precision at fixed recall
```

### 10.2 误报控制指标

```text
false positive count in target-absent datasets
false discovery rate
prototype-distance distribution
OOD rejection rate
```

### 10.3 校准指标

```text
ECE / expected calibration error
Brier score
reliability curve
```

### 10.4 泛化指标

```text
cross-dataset transfer performance
cross-donor performance
cross-platform performance
```

### 10.5 工程指标

```text
runtime
memory usage
scalability with cell number
```

---

## 11. 生物学验证

最终不能只报告机器学习指标。
每个 candidate rare-cell population 最好补充：

```text
marker gene expression
latent visualization
UMAP visualization
cluster neighborhood
differential expression against local neighbors
known marker enrichment
manual annotation consistency
```

注意：

```text
synthetic rare cells 不参与生物学验证；
只验证真实 query cells 中被预测出的 candidate rare cells。
```

---

## 12. 预期结果

希望证明：

```text
1. scVI latent + LoRAS 比 marker expression + LoRAS 更稳
2. posterior-aware LoRAS 比普通 LoRAS 更少误报
3. 在 rare cells 极少时，recall 明显高于 no-oversampling baseline
4. 在 target-absent query 中，reject option 能显著降低 false positives
5. 在跨数据集任务中，AUPRC / recall at fixed FDR 优于原文 sc-SynO
```

核心目标不是单纯提高 recall，而是：

```text
在提高 rare-cell 检出率的同时控制 false positives。
```

---

## 13. 建议的论文图表结构

### Figure 1：方法总览

```text
reference rare cells
        ↓
scVI latent space
        ↓
posterior-aware LoRAS
        ↓
calibrated classifier
        ↓
query rare-cell calling
```

### Figure 2：原文数据复现

展示本方法在 sc-SynO 原始 use cases 上的表现。

### Figure 3：输入空间比较

比较：

```text
marker expression
PCA
scVI
scANVI
foundation model embedding
```

### Figure 4：过采样策略比较

比较：

```text
no oversampling
random oversampling
SMOTE
LoRAS
posterior-aware LoRAS
```

### Figure 5：target-absent 与 false positive control

展示 rejection mechanism 的必要性。

### Figure 6：外部 atlas benchmark

展示 HLCA、pancreas、Allen / ABC、Heart Cell Atlas 等数据上的泛化能力。

### Figure 7：生物学 case study

展示一个疾病相关或生物学意义强的 rare-cell population。

---

## 14. 潜在风险与应对策略

### 风险 1：scVI latent space 可能抹平 rare-cell signal

应对：

```text
比较 marker expression、PCA、scVI、scANVI latent；
计算 rare-cell kNN purity、silhouette、local density ratio；
检查 rare-cell separability。
```

### 风险 2：LoRAS 可能生成不合理 synthetic rare samples

应对：

```text
加入 local-density filtering；
加入 prototype-distance filtering；
限制合成样本只在 rare-cell local neighborhood 内生成。
```

### 风险 3：模型 recall 高但 precision 低

应对：

```text
calibration；
threshold selection；
conformal prediction；
target-absent negative control；
FDR-controlled rare-cell calling。
```

### 风险 4：创新性被认为只是工具拼接

应对：

```text
强调 posterior-aware LoRAS；
强调 probabilistic latent oversampling；
强调 false-positive-controlled rare-cell calling；
做充分 ablation 和跨数据集 benchmark。
```

---

## 15. 最终一句话方案

> 我们将 rare-cell annotation 建模为极端类别不平衡下的跨数据集少样本识别问题。不同于 sc-SynO 在手工 marker gene 表达空间中进行 LoRAS 过采样，我们首先利用 scVI 学习 batch-aware probabilistic latent representation，再在该 latent space 中对 expert-annotated rare cells 进行 LoRAS-inspired local manifold oversampling，扩展 rare-cell decision boundary。随后训练 calibrated rare-vs-other classifier，并结合 probability calibration、prototype distance 和 target-absent rejection，在 query 数据集中实现误报可控的 rare-cell calling。

---

## 16. 推荐第一阶段执行顺序

```text
1. 复现原文 proliferative cardiomyocytes use case
2. 复现原文 Allen Brain Atlas 119_Pvalb Vipr2 use case
3. 实现 scVI latent extraction
4. 在 scVI latent space 上实现 LoRAS
5. 训练 LR / KNN / calibrated classifier
6. 做 marker expression vs PCA vs scVI latent 对比
7. 加入 target-absent negative control
8. 扩展到 pancreas epsilon cells 或 HLCA ionocytes
9. 加入 scANVI 和 foundation model embedding 作为扩展 benchmark
10. 最后选择一个疾病相关 rare-cell case 增强文章故事性
```

---

## 17. 关键结论

本方法的真正创新点不应被表述为：

```text
把 sc-SynO 中的输入换成 scVI embedding
```

而应表述为：

```text
在 probabilistic latent space 中进行 rare-cell local manifold oversampling，
并通过 calibrated rare-cell calling 控制跨数据集识别中的 false positives。
```

也就是说，核心贡献包括：

```text
1. 从 marker expression space 转向 scVI latent space
2. 从普通 LoRAS 扩展到 posterior-aware LoRAS
3. 从 hard classification 转向 calibrated rare-cell calling
4. 从单纯提高 recall 转向 recall 与 false positive control 的平衡
5. 从单数据集分类扩展到跨数据集 rare-cell retrieval
```
