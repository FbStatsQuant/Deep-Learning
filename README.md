# Deep Learning — 50-Week ML & DL Mastery Curriculum

**From mathematical foundations to independent, research-grade ML & DL execution**—spanning Feedforward Networks, Classical Tabular ML, Vision & Sequences, Modern Generative Models (VAE, Diffusion, Flow Matching), NLP & Modern Transformers, Graph Neural Networks (GCN, GraphSAGE, GIN, GATv2), and ML/DL Systems.

> **Companion Repository:** [`Classical-Machine-Learning`](https://github.com/FbStatsQuant/Classical-Machine-Learning) owns **Phase 2 (Weeks 5–13)** and the Classical ML half of **Mastery Capstone A (Weeks 12, 46–47)**. Both repositories mirror the exact same canonical 50-week roadmap so prerequisites, shared datasets, and progress stay synchronized from either repo.

---

## Repository Scope & Planned Layout (`Deep-Learning`)

This repository owns **Phases 1, 3, 4, 5, and 6** (**Weeks 1–4** and **14–50**):

```text
Deep-Learning/
├── README.md                  # Canonical 50-week ML & DL roadmap (this file)
├── California_Housing/        # Week 1 warm-up (in progress) -> folds into 01_fnn/
├── 01_fnn/                    # Weeks 1–4: FNNs, PyTorch + TF/Keras core & parity port
├── 02_cnn/                    # Weeks 14–16: CNNs, ResNet, ConvNeXt, Transfer Learning, U-Net
├── 03_sequences/              # Weeks 17–20: NLP primer, RNN/BPTT, LSTM/GRU, Seq2Seq + Attention
├── 04_generative/             # Weeks 21–27: AE, VAE, VQ-VAE, SimCLR, DDPM, Flow Matching
├── 05_nlp_transformers/       # Weeks 28–37: BPE, LMs, Mini-GPT, RoPE, LoRA, KV-cache, ViT/CLIP, DPO
├── 06_gnn/                    # Weeks 38–42: GCN, GraphSAGE, GIN/1-WL, GATv2, ogbn-arxiv benchmark
├── 07_systems_capstones/      # Weeks 43–50: DDP, Conformal/UQ, Inference/ONNX, Capstones A & B
└── notes/                     # 1-page theory derivations, bug post-mortems & cheat sheets
```

---

## How This Curriculum Works (Built to Actually Finish)

### 1. Realistic Weekly Pacing: `Core` vs. `Stretch`
Designed for **~45–90 min/day, 5–6 days/week** (~**270–320 active hours** across the year alongside PhD work). Every instructional week separates mandatory mastery work from optional depth so no week snowballs into a 15-hour trap:
- **`Core` (4.5–6.25 hrs/week — mandatory):** 1 theoretical pillar (60–90 min) + 1 verified from-scratch implementation (90–120 min) + 1 focused applied experiment (90–120 min) + 1 crisp synthesis note (30–45 min).
- **`Stretch` (optional, when you have spare energy):** Additional architectures, secondary datasets, deeper proofs, or larger sweeps.
- **Protected Gate & Buffer Weeks (Weeks 13, 20, 27, 37, 50):** Mandatory audit is strictly capped at **60–90 minutes** (2 sampled closed-notes derivations + 1 closed-notes code-repair/debugging challenge + 1 experimental-design question). The rest of the week is **genuine catch-up and consolidation**.

### 2. Calibrated for Mathematical Maturity
Routine derivations already familiar from graduate statistics (basic OLS/GLM, standard MLE-to-loss algebra, routine Jensen/ELBO manipulation) are compressed into **5-minute closed-notes warm-ups**. The reclaimed time goes into what actually separates practitioners from textbook readers: numerical conditioning, implicit regularization, gradient-estimator variance, decision theory under asymmetric costs, calibration shift, and debugging real failure modes.

### 3. Scientific & Experimental Charter (Applies to Every Week)
- **No "must beat baseline" p-hacking:** A properly executed **negative result passes**. Every experiment specifies its hypothesis, split protocol, baseline, metric, and equal tuning budget *before* training—and reports performance deltas, uncertainty, compute cost, and failure slices honestly.
- **Separate seed variance from generalization uncertainty:** Repeating training across random seeds on one split measures *optimization variance*, not generalization uncertainty. Use paired comparisons across folds/test items (with appropriate bootstrap units) when judging model differences.
- **Test-driven implementations:** Verify code with mathematical invariants (e.g., `float64` finite-difference gradchecks away from ReLU kinks, zero future-token gradient leaks for causal masks, subspace/reconstruction parity for PCA, monotonic log-likelihood for EM)—never arbitrary line-count targets.
- **Incremental Capstones:** Both Capstone A (Weeks 12 → 46–47) and Capstone B (Weeks 48–49) extend mature earlier codebases rather than starting cold at the finish line.

### 4. Reproducible Engineering Ladder (Built From Week 1, Not Week 43)
| Introduced | Engineering Habit Locked In |
| :---: | :--- |
| **Wk 1** | Saved splits, deterministic seeds, `train`/`eval` discipline, tiny-batch overfit sanity test, checkpoint reload parity |
| **Wk 2** | Separate PyTorch & TensorFlow environments on Owls, serialized preprocessing, dataset schema checks |
| **Wk 3–4** | Per-layer gradient/activation norm diagnostics, config-driven run logs, metric/calibration tracking |
| **Wk 6** | Reusable leak-proof CV & paired statistical evaluation harness (`tabular_harness`) |
| **Wk 14** | GPU memory measurement, FP16 AMP + `GradScaler`, throughput & DataLoader profiling |
| **Wk 17** | Masking & temporal-leakage unit tests |
| **Wk 25** | Reproducible sampling seeds & checkpoint preemption/resume |
| **Wk 31–32** | Automated causality/shape test suites, token-budget tracking, first NOTS Slurm job |
| **Wk 43** | 2-GPU `torchrun` DDP scaling, Profiler bottleneck traces, distributed debugging |

### 5. Hardware, Precision & Dual-Framework Policy
| Machine | Path | Hardware & Precision Guardrails |
| :--- | :--- | :--- |
| **Laptop (`Felipe_Bedoya`)** | `C:\Users\felip\Deep-Learning` | Quick edits, notes, NumPy/sklearn *(note: native Windows TensorFlow GPU ended after TF 2.10; run GPU TF on Owls)* |
| **Owls (`owls.stat.rice.edu`)** | `/home/fb31/Deep-Learning` | **Primary interactive GPU box:** 80 CPU cores, 92 GiB RAM, **2× RTX 2080 Ti (11 GB VRAM each, Turing `sm_75`)**. Supports **FP32 & FP16 AMP + `GradScaler`**; **no native BF16 Tensor Cores** and **no FlashAttention-2 CUDA kernels**. Standard DDP replicates the model on each 11 GB card (not one 22 GB pool). Use **separate `torch` and `tensorflow` venvs**. |
| **NOTS (`loginx2.nots.rice.edu`)** | `/home/fb31/Deep-Learning` | **Slurm GPU cluster (Lovelace GPUs):** Supports **FP32, FP16, native BF16, and FlashAttention-2**. Use for multi-seed sweeps, larger Mini-GPT runs, and memory-heavy GNN/Capstone B jobs. |

---

## 50-Week Master Overview

| Phase | Weeks | Repo | Arc & Focus | Milestone / Gate |
| :--- | :---: | :--- | :--- | :--- |
| **[Phase 1](#phase-1--foundations-feedforward-networks--dual-framework-core-weeks-14)** | 1–4 | `Deep-Learning` | Matrix backprop, PyTorch + TF/Keras parity, deep-MLP stability, AdamW, imbalance & calibration | 4 core projects + PyTorch/TF parity port + Wk 4 FNN check |
| **[Phase 2](#phase-2--classical-machine-learning-mastery-weeks-513)** | 5–13 | `Classical-Machine-Learning` | Linear/Lasso/GLMs, leakage & CV, Trees/RF, GBDTs + SHAP, SVMs/kernels, PCA/manifolds, GMM-EM, stacking | **Gate 1 (Wk 13):** Capstone A v1 + 60–90m audit |
| **[Phase 3](#phase-3--spatial--sequential-neural-architectures-weeks-1420)** | 14–20 | `Deep-Learning` | CNNs, ResNet, ConvNeXt, U-Net, NLP primer, RNN/BPTT, LSTM/GRU, Seq2Seq + Attention | **Gate 2 (Wk 20):** Protected buffer + 60–90m audit |
| **[Phase 4](#phase-4--representation--generative-modeling-weeks-2127)** | 21–27 | `Deep-Learning` | AE, VAE, VQ-VAE, GAN post-mortem, SimCLR, DDPM, Score/Tweedie, Flow Matching & CFG | **Gate 3 (Wk 27):** Generative map + 60–90m audit |
| **[Phase 5](#phase-5--nlp-foundations--transformer-mastery-weeks-2837)** | 28–37 | `Deep-Learning` | BPE, LMs/BPB, TF-IDF vs BiGRU, Mini-GPT (RoPE/SwiGLU), Pretrained/LoRA/Retrieval, KV-cache, ViT/CLIP, DPO | **Gate 4 (Wk 37):** Mini-GPT + systems 60–90m audit |
| **[Phase 6](#phase-6--gnn-mastery-systems--capstones-weeks-3850)** | 38–50 | `Deep-Learning` + `Both` | GCN, GraphSAGE, GIN/1-WL, GATv2, `ogbn-arxiv`, DDP, Conformal UQ, ONNX/Compile, Capstones A & B | **Final Gate (Wk 50):** Two capstones + v1.0 release |

---

## Phase 1 · Foundations: Feedforward Networks & Dual-Framework Core (Weeks 1–4)

*Repo: `Deep-Learning` · Frameworks: **PyTorch** + **TensorFlow/Keras (Linux GPU on Owls)** · Goal: Build rock-solid optimization, debugging, and calibration instincts across regression, binary, multi-class, and imbalanced binary tasks.*

### [ ] Week 1 — Matrix Backprop, Autograd & PyTorch Fluency
- **Theory & Math:** Reverse-mode AD as Vector-Jacobian Products (VJPs); batched affine backprop ($dW = \delta h^\top$, $db = \sum \delta$, $dh = W^\top \delta$); graph memory vs. compute tradeoff; central finite-difference gradchecking ($\mathcal{O}(\epsilon^2)$) in `float64` at smooth non-kink points.
- **Core Implementation:** NumPy 2-layer MLP forward + backward pass verified in `float64` against `torch.autograd` (avoiding ReLU kinks and tiny-denominator relative-error traps).
- **Core Project (P1 · Regression · PyTorch):** **California Housing** (`California_Housing/Cali_Housing_Reg.ipynb` — *in progress*). Clean `Dataset`/`DataLoader`, `nn.Module`, train-only `StandardScaler`, Ridge baseline, plus a **geographic split sensitivity check** introducing spatial dependence.
- **Engineering Added:** Saved splits, deterministic seeds, tiny-batch memorization test, checkpoint save/reload prediction parity.
- **Stretch:** Compact Keras port of California Housing on the exact saved splits.

### [ ] Week 2 — Numerical Stability, Proper Scoring Rules & TensorFlow/Keras Core
- **Theory & Math:** Compress routine MLE-to-loss review → focus on **proper scoring rules**, numerical stability via Log-Sum-Exp (`BCEWithLogitsLoss` / `from_logits=True`), and activation geometry (Sigmoid/Tanh saturation vs. ReLU, LeakyReLU, GELU, SiLU).
- **Core Implementation:** Numerically stable log-softmax and logits-based BCE in NumPy/TF verified at extreme logits ($|z| = 100$); single explicit `tf.GradientTape` update step verified against Keras `model.fit`.
- **Core Project (P2 · Binary Classification · TensorFlow/Keras):** **Adult Census** (mixed numerical + moderate-cardinality categorical features). Leakage-free preprocessing, `tf.data` pipeline, Keras Functional API, benchmarked against a Logistic Regression baseline.
- **Engineering Added:** Separate PyTorch and TensorFlow virtualenvs on Owls, serialized preprocessing pipeline, schema/dtype validation.
- **Stretch:** Learned categorical embeddings and Keras Subclass API variant.

### [ ] Week 3 — Deep Optimization Pathology, Normalization & Cross-Framework Parity
- **Theory & Math:** Forward activation and backward gradient variance across $L$ layers; Jacobian singular values and vanishing/exploding gradients; **Xavier/Glorot** vs. **He/Kaiming** variance derivations; **BatchNorm** (train/eval running-stats shift, batch-size dependence) vs. **LayerNorm** vs. **RMSNorm**; why **Pre-LN residual skips** create an identity gradient path.
- **Core Implementation:** Implement **one** normalization layer (`LayerNorm` or `BatchNorm1d` with running stats) from scratch in PyTorch and verify parity against `nn.*`.
- **Core Project (P3 · Multi-Class · PyTorch + Keras Parity Port):** **Fashion-MNIST (10 classes)** — **15-Layer Deep-MLP Break-It/Fix-It Lab**. Deliberately break a naive 15-layer MLP, plot per-layer activation std & gradient norms, then rescue it step-by-step (He init → Norm → Pre-LN skips). Follow with a **compact Keras parity port** on the identical saved split & preprocessing so you compare frameworks cleanly without dataset confounding.
- **Engineering Added:** Per-layer gradient & activation norm logging.
- **Stretch:** Implement the second normalization layer from scratch.

### [ ] Week 4 — Modern Optimizers, Class Imbalance, Decision Theory & Calibration
- **Theory & Math:** Ill-conditioned quadratic dynamics; Polyak/Nesterov momentum, RMSProp, **Adam** (bias correction $1-\beta^t$); why **$L_2$ regularization $\neq$ Weight Decay** under adaptive preconditioning (**AdamW**); inverted Dropout and its variance clash with BatchNorm; cosine decay + linear warmup; **exact weighted-BCE shift derivation**: for positive weight $w$, minimizing weighted BCE yields $q^*(x) = \frac{w p(x)}{1-p(x)+w p(x)}$, i.e., $\operatorname{logit} q^*(x) = \operatorname{logit} p(x) + \log w$—proving **temperature scaling alone cannot undo an additive logit intercept shift**; decision-theoretic thresholding under asymmetric costs & prevalence shift.
- **Core Implementation:** Implement `AdamW` from scratch in PyTorch and verify exact step-by-step trajectory parity with `torch.optim.AdamW`.
- **Core Project (P4 · Imbalanced Binary · PyTorch):** **Credit Card Fraud**. Leakage-free split, `BCEWithLogitsLoss` (unweighted vs. `pos_weight` + intercept correction), log-odds bias init, **Average Precision** (reported separately from trapezoidal PR-AUC) & Recall@Fixed-FPR under explicit cost ratios, reliability curves + Platt (intercept + slope) vs. temperature-only calibration, benchmarked against Logistic Regression and `HistGradientBoosting`.
- **Mini-Checkpoint (20 min):** Close notes—derive AdamW vs. Adam+$L_2$ and the weighted-BCE logit shift, and diagnose 2 synthetic broken training curves.
- **Stretch:** Focal Loss comparison; **Forest Covertype (7 classes, 54 features)** TF/Keras custom `GradientTape` ResMLP.

---

## Phase 2 · Classical Machine Learning Mastery (Weeks 5–13)

*Repo: `Classical-Machine-Learning` · Frameworks: **NumPy/SciPy (from scratch)** + **scikit-learn, XGBoost, LightGBM, CatBoost, SHAP** · Goal: Build airtight statistical evaluation habits and competitive tabular engineering, revisiting Phase 1 datasets head-to-head.*

### [ ] Week 5 — Statistical Learning Foundations & Regularized Linear Models
- **Theory & Math:** Compress routine OLS/GLM/MAP review → focus on **numerical conditioning** (normal equations vs. SVD/QR), **Ridge ($L_2$)** vs. **Lasso ($L_1$)** vs. **ElasticNet** geometry, proximal soft-thresholding, coordinate descent, **implicit regularization**, objective-scaling conventions across libraries, and complete separation in Logistic/Softmax regression.
- **Core Implementation:** Ridge (via SVD) and Lasso (coordinate descent with soft-thresholding) from scratch in NumPy verified against `sklearn` within strict numerical tolerances.
- **Core Deliverable:** Clean `sklearn` `Pipeline` + `ColumnTransformer` regularization-path and shrinkage-diagnostic notebook across OLS, Ridge, Lasso, ElasticNet, and Logistic Regression (including correlated-feature stress test).
- **Stretch:** From-scratch Newton/IRLS Logistic Regression solver.

### [ ] Week 6 — Resampling, Leakage Discipline, Data Quality & Statistical Comparison
- **Theory & Math:** Compress basic $K$-fold definitions → focus on **hyperparameter selection bias (Nested CV)**, **GroupKFold** and **purged walk-forward temporal splits**, subtle leakage vectors (scaling, imputation, target encoding, joins, duplicates/near-duplicates, label noise), **out-of-fold smoothed target encoding**, Platt vs. isotonic calibration, decision thresholds under asymmetric costs, and **paired statistical comparison of models** (bootstrap units & uncertainty of performance differences).
- **Core Implementation:** Out-of-fold smoothed target encoder + reusable `tabular_harness` (splits, preprocessing serialization, paired metrics, reliability curves, threshold optimizer).
- **Core Deliverable:** Controlled **leakage-injection audit** on a messy mixed-type dataset quantifying exact optimism from preprocessing/target/group leakage versus the fixed pipeline.
- **Stretch:** Yeo-Johnson, Quantile, and B-spline nonlinear feature transform ablation.

### [ ] Week 7 — Decision Trees, Bagging & Random Forests
- **Theory & Math:** CART recursive partitioning (Gini, entropy, MSE), cost-complexity pruning ($R_\alpha(T) = R(T) + \alpha|T|$); **Bagging** variance formula $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$ (**noting per Probst & Boulesteix that increasing $B$ monotonically reduces prediction variance, *not* strictly 0–1 classification error**); Random Forest feature subsampling ($m \approx \sqrt{p}$ or $p/3$) to reduce $\rho$; Extra-Trees; OOB error; **MDI high-cardinality bias** vs. **Permutation Importance** (and its correlated-feature pitfall).
- **Core Implementation:** Working CART tree (for one task: regression or classification) from scratch in NumPy (`max_depth`, `min_samples_leaf`), verified against `sklearn.tree`.
- **Core Deliverable:** Random Forest & Extra-Trees diagnostic notebook: OOB vs. CV curves, tree-count/depth sweeps, and a controlled synthetic experiment demonstrating MDI bias on high-cardinality noise features vs. permutation importance.
- **Stretch:** Bagged Random Forest wrapper around your scratch CART tree.

### [ ] Week 8 — Gradient Boosting Mastery: GBDT, XGBoost, LightGBM, CatBoost & SHAP
- **Theory & Math:** **Friedman's functional gradient descent** (pseudo-residuals); AdaBoost vs. general GBDT; **XGBoost** 2nd-order Taylor expansion, exact optimal leaf weight $w_j^* = -\frac{G_j}{H_j+\lambda}$, split gain, and $L_1/L_2$ leaf regularization; **LightGBM** histogram binning, leaf-wise growth (`num_leaves`), GOSS & EFB; **CatBoost** symmetric/oblivious trees & ordered target statistics; **TreeSHAP** (Shapley axioms—strictly treated as **predictive attribution, not causal effects**).
- **Core Implementation:** Single-loss NumPy gradient booster (squared error or log-loss) + numerical verification of XGBoost's leaf-weight & gain formulas on a toy split.
- **Core Deliverable:** Controlled **GBDT vs. Phase 1 FNN comparison** on **1–2 Phase 1 datasets** (e.g., California Housing + Adult or Fraud): deep XGBoost tuning under a fixed compute budget, LightGBM and CatBoost evaluated through the same shared `tabular_harness` interface, and TreeSHAP global/local error diagnostics.
- **Stretch:** Expand the bake-off to all four Phase 1 datasets (including Forest Covertype).

### [ ] Week 9 — Margin, Kernel, Distance & Generative Classifiers
- **Theory & Math:** Hard- and soft-margin **SVM** primal QP; Lagrangian dual & **KKT complementary slackness** (support vectors: $\alpha_i = 0$, $0 < \alpha_i < C$, $\alpha_i = C$); hinge loss + $L_2$ view; **Mercer's theorem** & RKHS (linear, polynomial, RBF kernels, $C$ and $\gamma$); **$k$-NN** & high-dimensional distance concentration; **Naive Bayes** calibration vs. ranking; **LDA vs. QDA** & Ledoit-Wolf covariance shrinkage.
- **Core Implementation:** Dual RBF kernel similarity & margin geometry lab + high-$d$ nearest-vs-farthest distance collapse simulation in NumPy.
- **Core Deliverable:** Controlled comparison of Linear/RBF SVM, LDA/QDA, Naive Bayes, and $k$-NN via `sklearn`—measuring feature-scaling sensitivity, decision boundaries, dimensionality degradation, and $O(n^2)$–$O(n^3)$ runtime limits *(explicitly keeping quadratic kernels on moderate-$n$ benchmarks, not 284k Fraud rows)*.
- **Stretch:** From-scratch LDA/QDA with Ledoit-Wolf shrinkage.

### [ ] Week 10 — Unsupervised Learning I: Dimensionality Reduction & Manifold Geometry
- **Theory & Math:** Compress routine PCA proofs → focus on **subspace identifiability** (components are identifiable only up to sign, with rotational freedom on repeated singular values), whitening, **Probabilistic PCA**, **Kernel PCA**, and **NMF**; **t-SNE** (Gaussian vs. Student-$t$ crowding fix, asymmetric KL, perplexity & global-distance illusions) and **UMAP** (local manifold connectivity intuition).
- **Core Implementation:** PCA via `np.linalg.svd` (projection, reconstruction, whitening) verified against `sklearn.decomposition.PCA` via **projection-matrix and reconstruction parity within tolerances** (not raw eigenvector equality).
- **Core Deliverable:** One disciplined **manifold-visualization pitfall study** (Fashion-MNIST or tabular embeddings): PCA reconstruction curve vs. $k$ + t-SNE/UMAP sensitivity to perplexity, scaling, and random seed showing how easily fake clusters appear.
- **Stretch:** NMF parts-based components and Kernel PCA on concentric manifolds.

### [ ] Week 11 — Unsupervised Learning II: Clustering, Mixture Models & Anomaly Detection
- **Theory & Math:** Compress routine Jensen/EM algebra → focus on **covariance singularity collapse, log-sum-exp numerical stability, initialization sensitivity**, and how $k$-means arises as the hard-assignment isotropic limit of GMM ($\sigma^2 \to 0$); **$k$-means / $k$-means++**, hierarchical linkages, density clustering (**DBSCAN / HDBSCAN**), and anomaly detection (**Isolation Forest**, LOF).
- **Core Implementation:** Full-covariance **GMM-EM** from scratch in NumPy (using log-sum-exp, covariance regularization, and automated test confirming monotonic observed-data log-likelihood).
- **Core Deliverable:** Synthetic clustering-geometry benchmark (anisotropic, concentric, varying-density clusters) comparing your GMM-EM against `sklearn` $k$-means++ and HDBSCAN/DBSCAN.
- **Stretch:** From-scratch $k$-means++ + unsupervised Fraud anomaly benchmark (Isolation Forest vs. GMM log-likelihood vs. LOF).

### [ ] Week 12 — Ensembling, Stacking & Capstone A (v1 Foundation)
- **Theory & Math:** Bias-variance mechanics of diverse ensembles; simple averaging vs. rank averaging vs. **Out-of-Fold (OOF) Stacking** (regularized level-1 meta-learner with zero leakage); hyperparameter search budgets (random vs. Optuna TPE); structured error slicing.
- **Core Implementation:** Leak-proof OOF stacking wrapper built on `tabular_harness`.
- **Core Deliverable (Capstone A — Part 1 of 2):** Select one messy, real-world tabular dataset with **temporal or grouped structure**. Lock an **untouched final test set** (not opened until Week 47!). Complete data-quality audit (duplicates, missingness, joins), leak-proof CV, linear baseline, one strong tuned GBDT, and an OOF stacking experiment—reporting paired CV performance differences and uncertainty honestly (whether stacking wins or ties!).
- **Stretch:** Multi-library GBDT diversity sweep inside the OOF stack.

### [ ] Week 13 — Gate 1 (Protected Buffer & Mastery Audit: FNN + Classical ML)
- **Mandatory Gate Audit (60–90 min max):**
  1. **2 randomly sampled closed-notes derivations** (from: batched VJP, He init, weighted-BCE logit shift, Lasso soft-thresholding, XGBoost leaf weight, SVM KKT dual, GMM-EM monotonicity).
  2. **1 closed-notes code-repair / debugging exercise** (spot & fix a broken training loop or leaky CV pipeline without AI).
  3. **1 experimental-design question** (split choice, metric, and uncertainty protocol for an unseen tabular problem).
- **Protected Buffer:** Use the rest of the week to finish any lagging notebooks and distill `notes/` cheat sheets cleanly.

---

## Phase 3 · Spatial & Sequential Neural Architectures (Weeks 14–20)

*Repo: `Deep-Learning` · Frameworks: **PyTorch (primary)** + **targeted TF/Keras exercises** · Hardware: **Owls RTX 2080 Ti (`FP16 AMP`)**.*

### [ ] Week 14 — Convolutional Neural Networks I: Convolutions, Receptive Fields & GPU Profiling
- **Theory & Math:** 2D cross-correlation vs. convolution; spatial output formula $\lfloor\frac{H + 2p - d(k-1) - 1}{s} + 1\rfloor$; effective receptive field growth; parameter sharing & **translation equivariance** vs. pooling invariance; FLOP/parameter efficiency vs. MLPs; global average pooling.
- **Core Implementation:** NumPy 2D convolution forward pass (plus `im2col` view) verified numerically against `F.conv2d`.
- **Core Project (PyTorch · Owls GPU):** Train a compact CNN from scratch on **CIFAR-10** (standard crop/flip augmentations) vs. parameter-matched MLP; inspect first-layer filters & feature maps.
- **Engineering Added:** Peak VRAM measurement, **FP16 AMP + `GradScaler`** on Owls 2080 Ti, DataLoader throughput profiling.

### [ ] Week 15 — Convolutional Neural Networks II: Modern Backbones & Transfer Learning
- **Theory & Math:** VGG ($3\times 3$ stacking) → **ResNet** (degradation problem vs. overfitting, skip gradient highway, bottlenecks) → **Depthwise-Separable Convs** (MobileNet) → **ConvNeXt** ($7\times 7$ depthwise, LayerNorm, GELU); **Mixup**, **CutMix**, label smoothing; transfer-learning mechanics (frozen features, discriminative LRs, BatchNorm stats during fine-tuning).
- **Core Implementation:** Clean **Mini-ResNet** from scratch in PyTorch with automated shape assertions.
- **Core Projects (PyTorch + Compact Keras Transfer · Owls GPU):**
  - CIFAR-10 controlled ablation: Mini-ResNet vs. plain deep CNN (equal budget, cosine schedule, Mixup/CutMix).
  - **Compact TF/Keras Transfer Exercise:** Frozen-backbone linear probe → short staged unfreezing of a pretrained vision backbone on **Oxford-IIIT Pets**.
- **Stretch:** Pre-Act vs. Post-Act ResNet block comparison.

### [ ] Week 16 — Dense Prediction: Semantic Segmentation (Detection Conceptual)
- **Theory & Math:** Pixel-wise prediction; $1\times 1$ channel mixers; transposed-conv checkerboard artifacts vs. bilinear/nearest + conv; **U-Net** multi-scale skip concatenation; Pixel Cross-Entropy vs. **Soft Dice / IoU** under foreground imbalance; conceptual map of object detection (Faster R-CNN → YOLO → anchor-free → DETR).
- **Core Implementation:** Modular **PyTorch U-Net** (designed cleanly so its encoder/decoder blocks can be reused in Week 26!).
- **Core Project (PyTorch · Owls GPU):** Train your compact U-Net on **Oxford-IIIT Pet segmentation masks** (moderate resolution, small batches). Compare CE vs. CE + Dice on per-class mIoU and visualize predicted masks + error overlays.
- **Stretch:** Focal + Dice loss ablation.

### [ ] Week 17 — Char-Level NLP Primer, Vanilla RNNs & BPTT
- **Theory & Math:**
  - **45–60 min NLP Primer (Zero-to-One Bridge):** Vocabulary construction, integer token IDs, embedding lookup, shifted input-target sequences, padding & boundaries, vocabulary cross-entropy, autoregressive sampling.
  - **Recurrent Dynamics & BPTT:** $h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b)$, truncated BPTT, Jacobian product $\prod \text{diag}(1-h_k^2) W_{hh}$ (**explicitly noting per Pascanu et al. that $\sigma_{\max}(W_{hh}) > 1$ is a *necessary* condition permitting explosion, not sufficient, because activation Jacobians and changing directions matter**); global gradient-norm clipping; teacher forcing vs. exposure bias.
- **Core Implementation:** Vanilla `RNNCell` + manual BPTT gradient check on short sequences.
- **Core Project (PyTorch · Owls GPU):** Character-level vanilla RNN LM + **gradient-norm-vs-lag experiment** plotting $\left\|\frac{\partial \mathcal{L}_T}{\partial h_t}\right\|$ against $T - t$.
- **Engineering Added:** Automated padding-mask and temporal-leakage unit tests.

### [ ] Week 18 — Gated Recurrence: LSTM, GRU & Shared Sequence Benchmark
- **Theory & Math:** **LSTM** cell-state update $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ (**clarifying that the forget-gate product governs the *direct* cell-state gradient path, while the total derivative includes additional paths through gates and hidden states**); forget-gate bias init ($+1$); **GRU** reset/update simplification; bidirectional RNNs; packing/masking variable-length sequences.
- **Core Implementation:** `LSTMCell` from scratch in PyTorch verified for long-lag gradient flow vs. Week 17's vanilla RNN.
- **Core Project (PyTorch + Short Keras Masking Exercise · Owls GPU):** Controlled comparison of **LSTM vs. GRU vs. vanilla RNN** (plus seasonal-naive & linear baselines!) on **one shared multivariate sequence dataset** with rolling temporal split—reporting honest differences even if linear/naive ties. Plus a **20-minute TF/Keras `Masking` exercise** contrasting properly masked vs. unmasked padded sequences.
- **Stretch:** From-scratch `GRUCell` and bidirectional sequence classification.

### [ ] Week 19 — Seq2Seq Bottleneck & Classic Attention Mechanisms
- **Theory & Math:** Encoder-decoder fixed-vector bottleneck; **Bahdanau (additive)** vs. **Luong (multiplicative/dot-product)** attention; softmax alignment matrices & context vectors; decoding tradeoffs (greedy vs. beam search with length normalization vs. temperature/top-$k$/nucleus sampling).
- **Core Implementation:** Bahdanau attention module from scratch in PyTorch.
- **Core Project (PyTorch · Owls GPU):** Seq2Seq + Bahdanau attention on a **clean deterministic symbolic task** (date normalization—zero messy translation-corpus overhead!). Visualize input-output alignment heatmaps and compare greedy vs. beam decoding.
- **Stretch:** Luong multiplicative attention comparison.

### [ ] Week 20 — Gate 2 (Protected Buffer & Mastery Audit: Vision & Sequences)
- **Mandatory Gate Audit (60–90 min max):** 2 sampled closed-notes derivations (receptive fields, ResNet skips, BPTT conditions, LSTM direct gradient path, Bahdanau attention) + 1 closed-notes debugging/repair task + 1 sequence experimental-design question.
- **Protected Buffer:** Catch up, polish `notes/` cheat sheets.
- **Stretch:** Add a dilated 1D-CNN (TCN) to the existing Week 18 sequence benchmark.

---

## Phase 4 · Representation & Generative Modeling (Weeks 21–27)

*Repo: `Deep-Learning` · Framework: **PyTorch** · Hardware: **Owls RTX 2080 Ti** · Goal: Master latent-variable geometry, self-supervision, and modern score/flow generative modeling.*

### [ ] Week 21 — Autoencoders & Manifold Geometry
- **Theory & Math:** Undercomplete, Denoising (connection to score $\nabla_x \log p(x)$), Sparse, and Contractive AEs; **Linear AE $\leftrightarrow$ PCA subspace** (**exact conditions:** centering/bias handling, rank bottleneck, global optimum—the learned weights span the PCA subspace, though learned coordinates need not equal the orthogonal PCA basis); why vanilla AEs fail as unconditional generators.
- **Core Implementation:** Shared PyTorch convolutional encoder-decoder backbone (reused across Weeks 21–23!) + Linear AE subspace-parity check against Week 10's SVD PCA.
- **Core Project (PyTorch · Owls GPU):** Conv-AE & Denoising AE on Fashion-MNIST: latent interpolations, Gaussian/masking denoising, and OOD reconstruction-error diagnostics.

### [ ] Week 22 — Variational Autoencoders I: Amortized VI & Reparameterization
- **Theory & Math:** Compress routine ELBO & diagonal-Gaussian KL algebra → focus on the **amortization gap**, **pathwise reparameterization variance vs. REINFORCE/score-function estimators**, decoder likelihood misspecification (Gaussian MSE $\to$ blurry samples), and latent geometry.
- **Core Implementation:** Exact ELBO loss + reparameterization layer added onto Week 21's encoder-decoder backbone.
- **Core Project (PyTorch · Owls GPU):** Conv-VAE on Fashion-MNIST—plot separate reconstruction and KL curves, 2D latent manifold grids, smooth interpolations, and unconditional prior samples $z \sim \mathcal{N}(0, I)$.
- **Stretch:** CelebA 64×64 subset VAE.

### [ ] Week 23 — Variational Autoencoders II, Discrete Latents & GAN Post-Mortem
- **Theory & Math:** **Posterior collapse** ($D_{\mathrm{KL}} \to 0$), KL annealing & free bits; **$\beta$-VAE** rate-distortion tradeoff; **VQ-VAE** (codebook + commitment loss, **straight-through estimator** $z_q = z_e + \text{sg}[z_q - z_e]$, why a second-stage prior over discrete codes is needed); **concise GAN post-mortem** (minimax game, Jensen-Shannon / Wasserstein-1 intuition, mode collapse & saddle instability—why Diffusion/Flow won).
- **Core Implementation:** Build and unit-test a **VQ-VAE VectorQuantizer** module (verifying straight-through gradient flow & codebook perplexity).
- **Core Project (PyTorch · Owls GPU):** Controlled **$\beta$-VAE rate-distortion study** ($\beta \in \{0.5, 1, 4\}$) + KL-annealing ablation on Week 22's Conv-VAE.
- **Stretch:** Full VQ-VAE training + EMA codebook updates on Fashion-MNIST/CIFAR-10.

### [ ] Week 24 — Self-Supervised & Contrastive Representation Learning
- **Theory & Math:** Self-supervised transfer without labels; **InfoNCE / NT-Xent** loss, temperature $\tau$, augmentation invariance & collapse avoidance; **SimCLR** (projection head as an *empirical* design choice—test it rather than assuming it!); non-contrastive **BYOL / DINO** intuition; conceptual preview of **Masked Autoencoders (MAE)** *(implementation lives in Week 35 Stretch after ViT)*.
- **Core Implementation:** Vectorized NT-Xent / InfoNCE loss in pure PyTorch with positive-pair and self-masking unit tests.
- **Core Project (PyTorch · Owls GPU):** Compact **SimCLR** pretraining on CIFAR-10 (calibrated to realistic single-GPU batch sizes, not 4096-batch published numbers) → frozen linear probe & $k$-NN evaluation vs. 10%-label supervised baseline, including a **controlled ablation with vs. without the projection head**.
- **Stretch:** Augmentation-removal ablation (e.g., dropping color jitter vs. random resized crop).

### [ ] Week 25 — Diffusion Models I: DDPM, Score Matching & Tweedie's Identity
- **Theory & Math:** Forward Gaussian Markov schedule $q(x_t|x_0) = \mathcal{N}(\sqrt{\bar\alpha_t} x_0, (1-\bar\alpha_t)I)$; exact posterior $q(x_{t-1}|x_t, x_0)$; variational bound $\to$ **simplified $\epsilon$-prediction MSE (explicitly distinguishing Ho et al.'s unweighted MSE from the exact timestep-weighted ELBO!)**; **Tweedie's identity** connecting denoising $\hat{x}_0$, noise $\epsilon_\theta$, and **Stein score** $\nabla_x \log p_t(x)$; score matching, Langevin dynamics, and continuous SDE view.
- **Core Implementation:** Complete **DDPM** (schedule, sinusoidal timestep embedding, training, reverse ancestral sampler) in pure PyTorch.
- **Core Project (PyTorch · Owls GPU):** Train DDPM on **1–2 2D toy distributions** (Swiss Roll / Two Moons). Plot forward noising, learned score vector fields $\nabla_x \log p_t(x)$, and reverse denoising paths.
- **Engineering Added:** Reproducible sampling seeds & checkpoint resume.

### [ ] Week 26 — Diffusion Models II & Conditional Flow Matching
- **Theory & Math:** Deterministic **DDIM** & **Probability-Flow ODE**; **Classifier-Free Guidance (CFG)** fidelity-vs-diversity tradeoff; **Latent Diffusion / DiT** conceptual preview; **Conditional Flow Matching (CFM) / Rectified Flow**—linear interpolation $x_t = (1-t)x_0 + t x_1$, conditional velocity target $u_t = x_1 - x_0$ (**explicitly noting per Liu et al. that straight *conditional* interpolation paths do not guarantee straight *marginal* ODE trajectories without rectification**).
- **Core Implementation:** Conditional Flow Matching loss + Euler/Heun ODE sampler in pure PyTorch.
- **Core Project (PyTorch · Owls GPU):**
  1. Train Flow Matching on the **exact Week 25 2D distributions** and directly compare sampling steps & trajectory curvature vs. DDPM.
  2. Reuse **Week 16's U-Net** (adding time/class FiLM conditioning) for a tiny class-conditional Fashion-MNIST Flow Matching run with a CFG scale ($w \in \{1, 3, 7\}$) & step-count (10 vs. 25 vs. 100) comparison.
- **Stretch:** 1-step rectification pass (Reflow) on the 2D benchmark.

### [ ] Week 27 — Gate 3 (Protected Buffer & Mastery Audit: Generative Modeling)
- **Mandatory Gate Audit (60–90 min max):** 2 sampled derivations (ELBO/reparameterization, InfoNCE, DDPM $q(x_t|x_0)$ & Tweedie score link, CFM velocity objective) + 1 closed-notes generative bug repair + 1 experimental-design prompt.
- **Protected Buffer:** Catch up and write a 1-page generative comparison matrix (AE, VAE, VQ-VAE, GAN, DDPM, Flow Matching).

---

## Phase 5 · NLP Foundations & Transformer Mastery (Weeks 28–37)

*Repo: `Deep-Learning` · Frameworks: **PyTorch + HuggingFace (`tokenizers`, `datasets`, `transformers`)** · Hardware: **Owls RTX 2080 Ti (`FP16`) & NOTS (`BF16`)** · Goal: Go from zero NLP to building, fine-tuning, retrieving, profiling, and aligning modern Transformers.*

### [ ] Week 28 — NLP I: Text Mechanics & Byte-Level BPE Tokenization
- **Theory & Math:** UTF-8/Unicode normalization & whitespace pitfalls; Zipf's law and vocab-size vs. sequence-length tradeoffs; **BPE**, WordPiece, and Unigram/SentencePiece (and why tokenization causes spelling/arithmetic quirks); concise survey of static embeddings (Word2Vec/SGNS as implicit shifted-PMI factorization, GloVe).
- **Core Implementation:** Clean **byte-level BPE tokenizer** (`train`, `encode`, `decode`, merge table) in Python with automated lossless round-trip tests on messy Unicode, emojis, and whitespace.
- **Core Deliverable:** Train your BPE tokenizer on a real text corpus and measure compression ratio (bytes/token) vs. vocab size.
- **Stretch:** Pretrained static-embedding neighborhood & frequency-bias probe.

### [ ] Week 29 — NLP II: Language Modeling, Perplexity & Reusable Corpus Pipeline
- **Theory & Math:** Autoregressive chain rule $P(x_{1:T}) = \prod_t P(x_t \mid x_{<t})$; count-based $n$-gram smoothing; cross-entropy, **Perplexity**, and why **Bits-Per-Byte (BPB)** is mandatory when comparing models across *different tokenizers*; Bengio (2003) neural $n$-gram LM; HuggingFace `datasets` & `tokenizers` ergonomics.
- **Core Implementation:** Reusable **corpus, split, and BPB evaluation pipeline** (kept **identical** in Week 32 for an exact apples-to-apples comparison!) + Bengio-style neural $n$-gram/MLP LM in PyTorch.
- **Core Deliverable:** Benchmark smoothed count $n$-gram vs. neural $n$-gram LM on exact held-out BPB (e.g., WikiText-2 or TinyStories subset) and inspect sample generations.

### [ ] Week 30 — NLP III: Classical NLP Baselines vs. Neural Text Models
- **Theory & Math:** Bag-of-words & **TF-IDF** (sublinear TF, IDF smoothing, char/word $n$-grams) + Linear/Logistic/SVM baselines; text data quality (**near-duplicate & train/test contamination checks**); core task framing (document classification, retrieval, token-level NER).
- **Core Implementation:** Sparse NumPy/SciPy TF-IDF check verified against `TfidfVectorizer`.
- **Core Project (PyTorch + sklearn):** Controlled benchmark on **one shared text classification dataset** (e.g., AG News—reused in Week 33!) comparing **TF-IDF + Linear/Logistic** vs. **BiGRU**, reporting macro-F1, calibration, latency, and honest error slices (including cases where TF-IDF holds its own!).
- **Stretch:** Token-level NER (BIO tagging & entity-level F1).

### [ ] Week 31 — Transformers I: Attention Fundamentals & Verified Blocks
- **Theory & Math:** **Scaled Dot-Product Attention** $\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$ (**stating the explicit zero-mean, unit-variance, independence assumptions behind $\frac{1}{\sqrt{d_k}}$**); Multi-Head Attention geometry; causal vs. padding masking; Pre-LN vs. Post-LN stability.
- **Core Implementation:** Clean, conventional `CausalMultiHeadAttention` and `TransformerBlock` from scratch in PyTorch with an **automated verification suite**: zero gradient from future tokens (causality check), padding-mask invariance, exact shape traces, and a tiny-batch memorization test.
- **Engineering Added:** Automated attention & causality unit-test suite.

### [ ] Week 32 — Transformers II: Modern Mini-GPT From Scratch (RoPE, RMSNorm, SwiGLU)
- **Theory & Math:** **RoPE** complex-plane derivation ($q_m^\top k_n = g(x_m, x_n, m-n)$); **RMSNorm**; **SwiGLU** gated FFN; weight tying & residual scaling $\frac{1}{\sqrt{2L}}$; **AdamW** parameter groups (no decay on 1D norms/biases); warmup + cosine schedule; gradient accumulation; scaling heuristics (Chinchilla ~20 tok/param noted as an empirical rule of thumb, not a rigid requirement).
- **Core Implementation:** Upgrade Week 31's blocks into a modern **~10M-parameter Mini-GPT** (context length 128–256, fixed token budget) with RoPE relative-shift unit tests and temperature/top-$k$/top-$p$ generation.
- **Core Project (PyTorch · Owls `FP16` / NOTS `BF16`):** Train Mini-GPT on the **exact Week 29 corpus & split**, tracking train/val BPB, LR schedule, gradient norms, and tokens/sec—comparing cleanly against Week 29's baselines.
- **Engineering Added:** First reproducible **NOTS Slurm** training script, token-budget logging, experiment tracking.
- **Stretch:** Scale Mini-GPT to 25–30M params with native BF16 on NOTS.

### [ ] Week 33 — Transformers III: Pretrained Encoders, Retrieval & LoRA
- **Theory & Math:** Bidirectional encoders (DistilBERT/DeBERTa) vs. causal decoders; HF tokenizer compatibility, padding & truncation bugs; full fine-tuning optimizer memory (~16 bytes/param in FP32); **LoRA** ($W' = W_0 + \frac{\alpha}{r}BA$, $A \sim \mathcal{N}(0, \sigma^2)$, $B=0$ zero-init, merging at inference); **QLoRA** NF4 & double-quantization concepts *(7B full-vs-LoRA memory stays a hand calculation)*.
- **Core Implementation:** `LoRALinear(nn.Module)` (with `merge()` parity test & frozen-base gradient verification) from scratch in PyTorch.
- **Core Projects (PyTorch + HuggingFace · Owls GPU):**
  1. Fine-tune a pretrained encoder (e.g., DistilBERT) on **Week 30's exact text dataset**—comparing **full fine-tuning vs. your custom `LoRALinear`** (and vs. Week 30's TF-IDF & BiGRU) on macro-F1, VRAM, and wall-clock time.
  2. **Compact Retrieval Exercise:** Pretrained text embeddings vs. TF-IDF/BM25 sparse retrieval on a small query-document benchmark evaluated with **Recall@K and MRR**.

### [ ] Week 34 — Transformers IV: Inference Mechanics, KV-Cache & SDPA Profiling
- **Theory & Math:** **Prefill** (compute-bound) vs. **Decode** (memory-bandwidth-bound); exact **KV-cache memory** ($2 L n_{\text{kv}} d_{\text{head}} T \cdot \text{bytes}$) and distinguishing attention-only complexity from total-model compute; **MQA / GQA**; **FlashAttention** SRAM-tiling & online softmax mechanics; `FP32`/`FP16`/`BF16`/`INT8`/`INT4` formats; RoPE long-context scaling intuition.
- **Core Implementation:** Add a working **KV-Cache** (with exact RoPE position offsets) to Week 32's Mini-GPT and test **numerical agreement within stated tolerances** against uncached forward passes.
- **Core Deliverable (Owls GPU — and optional NOTS comparison):** Benchmark decode latency (ms/token), tokens/sec, and peak VRAM across sequence lengths for **Naive Decode vs. KV-Cache vs. `F.scaled_dot_product_attention`**—**explicitly logging which SDPA backend executes** (remembering Owls 2080 Ti `sm_75` does not run FlashAttention-2 CUDA kernels).

### [ ] Week 35 — Vision & Multimodal Transformers: ViT & CLIP
- **Theory & Math:** **ViT** patchification, `[CLS]` vs. global average pooling, positional embeddings, and CNN vs. ViT inductive bias across data regimes; **CLIP** symmetric InfoNCE image-text alignment, zero-shot classification, retrieval, and modality/prompt sensitivity.
- **Core Implementation:** Clean **Mini-ViT** from scratch in PyTorch.
- **Core Projects (PyTorch · Owls GPU):**
  - CIFAR-10 controlled comparison: Mini-ViT vs. Week 15's Mini-ResNet under equal compute/augmentation budgets.
  - Compact **pretrained CLIP** zero-shot classification & image-text retrieval evaluation (testing prompt-phrasing sensitivity and fine-grained failure cases).
- **Stretch:** Masked Autoencoder (MAE) patch pretraining built on your ViT blocks.

### [ ] Week 36 — LLM Post-Training & Alignment: SFT, RLHF & DPO
- **Theory & Math:** Pretraining → SFT (response-only loss masking) → Preference Optimization; Bradley-Terry preference model & KL-regularized RLHF; **exact closed-form DPO derivation**—focusing beyond algebra on **identifiability, preference noise, reference-model dependence, reward hacking, and length bias**.
- **Core Implementation:** Exact **DPO loss** (response-masked log-prob sums, implicit reward margins, accuracy) from scratch with unit tests.
- **Core Project (PyTorch · Owls GPU):** Compact live **DPO experiment on GPT-2-small** using **precomputed frozen-reference log-probabilities** on a small curated preference dataset (fast, fits easily in 11 GB VRAM)—evaluating chosen-vs-rejected margins, KL drift from $\pi_{\text{ref}}$, length shift, and blinded/quantitative output checks beyond cherry-picked samples.
- **Stretch:** LoRA-DPO on a 0.5B base model on NOTS.

### [ ] Week 37 — Gate 4 (Protected Buffer & Mastery Audit: NLP & Transformers)
- **Mandatory Gate Audit (60–90 min max):** 2 sampled derivations (attention variance assumptions, RoPE shift, LoRA memory math, KV-cache footprint, DPO objective) + 1 closed-notes Transformer bug repair (causal leak or RoPE cache offset) + 1 NLP evaluation design prompt.
- **Protected Buffer:** Catch up and finalize 1-page Transformer architecture & inference cheat sheets.

---

## Phase 6 · GNN Mastery, Systems & Capstones (Weeks 38–50)

*Repos: `Deep-Learning` (Weeks 38–45, 48–49) + `Both` (Capstones & Final Gate: Weeks 46–47, 50) · Hardware: **Owls (2× RTX 2080 Ti)** + **NOTS**.*

### [ ] Week 38 — Graph Neural Networks I: Laplacians, Spectral Convs & GCN
- **Theory & Math:** Graph representations (sparse COO edge lists), symmetric normalized **Graph Laplacian** $L_{\text{sym}} = I - D^{-1/2}AD^{-1/2}$, Dirichlet energy, Chebyshev approximation → **Kipf & Welling GCN**; transductive vs. inductive regimes; homophily vs. heterophily.
- **Core Implementation:** Sparse pure-PyTorch `GCNLayer` verified numerically against `PyG`'s `GCNConv`—starting a **shared graph benchmarking harness** reused through Week 42.
- **Core Project (PyTorch + PyG · Owls GPU):** Node classification on **Cora / CiteSeer** comparing GCN against a **feature-only MLP baseline (no edges)** under matched splits & tuning budgets.

### [ ] Week 39 — Graph Neural Networks II: MPNN, GraphSAGE & 1-WL Expressivity
- **Theory & Math:** Unified **MPNN** framework; **GraphSAGE** (neighborhood sampling for scalability, self-concatenation for inductive/heterophilous graphs); **GIN & 1-WL expressivity ceiling** (**stating the exact countable/bounded-multiset and injective-representation assumptions**—raw sum alone isn't universally injective over arbitrary uncountable multisets).
- **Core Implementation:** Pure-PyTorch **GraphSAGE** layer + **synthetic 1-WL indistinguishability lab** demonstrating identical MPNN embeddings on non-isomorphic regular graphs ($C_6$ vs. $2\times K_3$).
- **Core Deliverable:** Inductive GraphSAGE node-classification experiment + neighborhood-sampling fanout tradeoff analysis.
- **Stretch:** Pure-PyTorch `GINConv` implementation.

### [ ] Week 40 — Graph Neural Networks III: GAT, GATv2 & Graph Transformers
- **Theory & Math:** Anisotropic edge-wise multi-head attention; exact 4-line proof of original **GAT's static-attention collapse** and **GATv2's** dynamic fix $e(h_i, h_j) = a^\top \text{LeakyReLU}(W[h_i \| h_j])$; **conceptual relationship to Transformers** (both belong to message-passing attention over graphs, though dot-product Transformers and additive GATv2 are not literally identical on complete graphs); **Graph Transformers** (GPS/Graphormer, LapPE/RWSE positional encodings).
- **Core Implementation:** Sparse multi-head **GATv2** in pure PyTorch using edge-index segment softmax (zero dense $N\times N$ allocation!) verified against `PyG`'s `GATv2Conv`.
- **Core Deliverable:** Node classification + synthetic dynamic-attention diagnostic where static GAT fails and GATv2 succeeds.

### [ ] Week 41 — Deep GNN Pathologies & Link-Prediction Leakage
- **Theory & Math:** **Over-smoothing** (Dirichlet energy collapse across depth) vs. **over-squashing** (graph bottlenecks / curvature); mitigations (residual skips, JK-Net, PairNorm, DropEdge); link-prediction evaluation (Hits@K, ROC-AUC, negative sampling, temporal splits) and graph-level readout pooling.
- **Core Implementation:** Layer-wise Dirichlet energy tracker + leak-free link-prediction split helper (strictly excluding test supervision edges from message-passing adjacency!).
- **Core Deliverable (PyTorch + PyG · Owls GPU):**
  1. Controlled **depth ablation (2, 4, 8, 16 layers)** plotting Dirichlet energy & test accuracy with vs. without residual/PairNorm/DropEdge.
  2. Compact **link-prediction leakage demonstration** quantifying false metric inflation when test edges leak into message passing.
- **Stretch:** Molecular graph classification on `ogbg-molhiv` (scaffold split, ROC-AUC).

### [ ] Week 42 — GNN Comparative Benchmark (`ogbn-arxiv`)
- **Core Deliverable (PyTorch + PyG · Owls / NOTS GPU):** Rigorous, single-task comparative benchmark locked to **`ogbn-arxiv`** (official temporal split; Cora/CiteSeer fallback if resource-constrained) comparing under **equal tuning budgets, explicit edge-direction treatment, and multiple seeds**:
  1. **Feature-only MLP** (no graph edges)
  2. **GCN**
  3. **GraphSAGE** (with neighborhood sampling)
  4. **GATv2** (using neighborhood sampling or NOTS to respect Owls' 11 GB VRAM)
  Report accuracy + seed/degree-slice analysis and the strongest conclusion supported by the evidence.

### [ ] Week 43 — Multi-GPU Engineering & Distributed Debugging (DDP)
- **Theory & Math:** Since configs, logging, AMP, and Slurm are already habits from earlier weeks, focus directly on **DataParallel vs. DistributedDataParallel (DDP)**—ring-allreduce mechanics, `DistributedSampler` (why forgetting `set_epoch()` breaks shuffling), `no_sync()` (**communication efficiency during gradient accumulation, not gradient correctness**), LR/effective-batch scaling, and clarifying that **2× 11 GB GPUs replicate the model rather than pooling to 22 GB**.
- **Core Deliverable (Owls 2× RTX 2080 Ti):** Convert one mature trainer to clean **2-GPU `torchrun` DDP**, measure 1-GPU vs. 2-GPU scaling efficiency, and inspect a **PyTorch Profiler** trace to diagnose CPU/data vs. GPU/communication bottlenecks.
- **Stretch:** Multi-seed NOTS Slurm job array with preemption/resume test.

### [ ] Week 44 — Uncertainty Quantification, Distribution Shift & Conformal Prediction
- **Theory & Math:** Compress basic aleatoric/epistemic taxonomy → focus on why softmax confidence fails OOD, **Deep Ensembles**, **marginal vs. conditional coverage**, **Split & Adaptive Conformal Prediction** ($P(Y_{n+1} \in \hat{C}(X_{n+1})) \ge 1-\alpha$ under exchangeability), and **exchangeability violations under temporal/covariate shift (Barber et al.)**; SHAP & Integrated Gradients strictly as predictive attributions.
- **Core Implementation:** **Split Conformal Prediction** (regression intervals + Adaptive Prediction Sets [APS]) in NumPy/PyTorch with coverage verification tests.
- **Core Deliverable:** Add Deep Ensembles + Split Conformal Prediction to a prior tabular or vision model, empirically verify in-distribution coverage $\approx 1-\alpha$, and demonstrate coverage degradation under injected covariate shift.

### [ ] Week 45 — End-to-End Inference, Compression & Deployment Hygiene
- **Theory & Math:** **`torch.compile`** (TorchDynamo/Inductor), **ONNX** export & runtime parity, Post-Training Quantization (PTQ) vs. QAT, pruning & Knowledge Distillation concepts; accurate GPU benchmarking (CUDA warmup + `torch.cuda.synchronize()`).
- **Core Deliverable (Owls GPU & CPU):** Package **one trained model end-to-end with its serialized preprocessing and schema validation**, verifying offline-vs-exported prediction parity and benchmarking **FP32 eager → FP16 AMP + `torch.compile` → one export/quantization path (ONNX or INT8 PTQ)** on accuracy delta, artifact size (MB), peak VRAM, and p50/p95 latency.
- **Stretch:** Temperature-softened knowledge distillation onto a smaller student network.

### [ ] Weeks 46–47 — Mastery Capstone A: Classical ML + Tabular Deep Learning *(Incremental Extension of Week 12)*
- **Repos:** `Classical-Machine-Learning` + `Deep-Learning`
- **Week 46 (Modeling & Fair Comparison):** Resume Week 12's messy temporal/grouped tabular project (keeping the test set locked!). Add a modern **tabular Deep Learning challenger** (Pre-LN ResMLP with categorical embeddings, AdamW, cosine schedule) under matched preprocessing, features, and tuning discipline alongside your GBDT suite and OOF stack.
- **Week 47 (Uncertainty, Final Unlock & Report):** Add calibration, asymmetric-cost decision thresholds, **Conformal Prediction (explicitly auditing exchangeability & temporal-shift coverage!)**, and SHAP predictive error analysis. Perform **one final untouched evaluation** on the locked test set, report paired statistical uncertainty, and write a crisp technical report on what worked, what didn't, and why.

### [ ] Weeks 48–49 — Mastery Capstone B: Modern Deep Learning GPU Project *(Deepening a Mature Codebase)*
- **Repo:** `Deep-Learning` · **Compute:** Owls (2× 2080 Ti) + NOTS (Lovelace GPUs)
- **Week 48 (Pre-Registered Research Question & Setup):** Select one mature codebase you already built—**Generative (Weeks 25–26)**, **Transformers/Alignment (Weeks 32–36)**, or **GNNs (Weeks 38–42)**. Pre-register a clear hypothesis, baselines, single-factor ablation matrix, and compute budget.
- **Week 49 (Ablations, Profiling & Report):** Run controlled multi-seed ablations (using DDP or NOTS sweeps), profile latency/memory, conduct an honest failure-mode audit, and write a publication-grade technical report.

### [ ] Week 50 — Final Mastery Gate & Portfolio Consolidation *(Protected Buffer)*
- **Mandatory Final Audit (90 min max):**
  1. **2 sampled cross-domain derivations** spanning statistical learning, generative modeling, Transformers, GNNs, or Conformal coverage.
  2. **1 closed-notes implementation/debugging challenge** (reconstruct or fix a core component without AI).
  3. **1 unseen end-to-end system-design scenario** (data quality, split, baseline, architecture, calibration/cost decision, compute & deployment).
- **Portfolio Finish:** Polish `notes/` cheat sheets, verify reproducible environment files, and tag `v1.0` releases on both `Deep-Learning` and `Classical-Machine-Learning`.

---

## Core Reference Shelf (High-Signal Only)

- **Classical ML & Statistical Foundations:** Hastie, Tibshirani & Friedman (*ESL*); Murphy (*Probabilistic Machine Learning: An Introduction & Advanced Topics*).
- **Deep Learning Theory & Visual Intuition:** Simon J.D. Prince (*Understanding Deep Learning* — free PDF, crisp modern coverage including Transformers & Diffusion); Goodfellow et al. (*Deep Learning*, select chapters).
- **Transformers & Alignment:** Karpathy (*Zero to Hero* / `nanoGPT`), Sebastian Raschka (*Build a Large Language Model from Scratch*), FlashAttention, LoRA, and DPO original papers.
- **Graph Neural Networks:** William L. Hamilton (*Graph Representation Learning* — concise, rigorous, free PDF), GATv2 paper, and PyTorch Geometric / OGB documentation.
- **Key Calibration & Theoretical Papers Cited:** Pascanu et al. (RNN gradients), Probst & Boulesteix (RF tree-count convergence), Ho et al. (DDPM), Liu et al. (Rectified Flow), Barber et al. (Conformal Prediction beyond exchangeability).
