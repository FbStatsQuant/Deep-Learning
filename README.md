# Deep Learning — 50-Week ML & DL Mastery Curriculum

Theory derivations, from-scratch implementations, and applied GPU benchmarks spanning **Feedforward Networks, CNNs, Sequences, Generative Models (VAE/Diffusion/Flow), NLP & Transformers, Graph Neural Networks, and ML/DL Systems**.

> **Companion Repository:** [`Classical-Machine-Learning`](https://github.com/FbStatsQuant/Classical-Machine-Learning) — houses **Phase 2 (Weeks 5–13)** and the Classical ML half of **Mastery Capstone A (Weeks 46–47)**. Both repositories share the unified 50-week roadmap below so progress and prerequisites stay aligned from one place.

---

## Repository Scope & Planned Layout (`Deep-Learning`)

This repo owns **Phases 1, 3, 4, 5, 6** (Weeks **1–4** and **14–50**):

```text
Deep-Learning/
├── README.md                  # Unified 50-week ML & DL roadmap (this file)
├── California_Housing/        # Week 1 warm-up (in progress) -> folds into 01_fnn/
├── 01_fnn/                    # Weeks 1–4: FNNs, PyTorch & TF/Keras core (5 projects)
├── 02_cnn/                    # Weeks 14–16: CNNs, ResNet, ConvNeXt, U-Net
├── 03_sequences/              # Weeks 17–20: RNN, LSTM/GRU, Seq2Seq + Attention
├── 04_generative/             # Weeks 21–27: AE, VAE, VQ-VAE, SimCLR/MAE, DDPM, Flow Matching
├── 05_nlp_transformers/       # Weeks 28–37: BPE, LMs, GPT from scratch, LoRA, KV-cache, ViT, DPO
├── 06_gnn/                    # Weeks 38–42: GCN, GraphSAGE, GIN, GATv2, OGB capstone
├── 07_systems_capstones/      # Weeks 43–50: DDP, Conformal/Uncertainty, ONNX/Compile, Capstones
└── notes/                     # 1-page theory derivations & debugging cheat sheets
```

---

## Curriculum Design & Operating Rules

### Why This Ordering
1. **FNNs First (Weeks 1–4):** Builds the shared engine used everywhere—splits, leakage control, MLE/MAP losses, matrix backprop, optimization, regularization, and dual-framework fluency (**PyTorch** + **TensorFlow/Keras**).
2. **Classical ML Immediately After FNN (Weeks 5–13):** Tabular ML overlaps heavily with FNNs and barely at all with CNNs, Transformers, or GNNs. Putting Classical ML right here lets you benchmark trees/GBDTs directly against your Phase 1 FNNs before shifting to specialized neural inductive biases.
3. **Inductive Biases in Dependency Order (Weeks 14–42):** Spatial grids (**CNN**) → sequences (**RNN/LSTM/GRU + classic attention**) → latent variables & generative modeling (**AE/VAE/Contrastive/Diffusion/Flow**) → language & **Transformers** → **GNNs** (after Transformers, GATv2 is just masked multi-head attention on edges).
4. **Systems, Uncertainty & Capstones Last (Weeks 43–50):** Multi-GPU training, distribution-free uncertainty (**Conformal Prediction**), inference optimization, and two portfolio-grade capstones.

### Weekly Rhythm (~45–90 min/day, 5–6 days/week)
- **Days 1–2 — Theory & Math:** Derive the core update, loss, variance calculation, or gradient flow by hand; catalog assumptions and failure modes.
- **Days 3–4 — From-Scratch Core:** Build a compact NumPy or pure-PyTorch implementation of the core mechanism to eliminate black-box intuition.
- **Days 4–5 — Applied Benchmark:** Train on a real dataset with proper baselines, ablations, and diagnostic plots.
- **Day 6 — Synthesis (30 min):** Distill a 1-page cheat sheet (key equations, hyperparameters, failure modes, *why X beat Y*).
- **Gate & Buffer Weeks (Weeks 13, 20, 27, 37, 50):** Catch-up margin for busy PhD weeks + a 30-minute closed-notes derivation & debugging audit before advancing.

### Compute & Fleet Split
| Machine | Path | Primary Role |
| :--- | :--- | :--- |
| **Laptop (`Felipe_Bedoya`)** | `C:\Users\felip\Deep-Learning` | Quick edits, theory notes, small NumPy/tabular experiments |
| **Owls (`owls.stat.rice.edu`)** | `/home/fb31/Deep-Learning` | **Primary interactive GPU workstation** (2× RTX 2080 Ti, 80 CPU cores, zero queue wait) |
| **NOTS (`loginx2.nots.rice.edu`)** | `/home/fb31/Deep-Learning` | Multi-seed Slurm sweeps and larger Transformer / Diffusion / GNN GPU jobs |

---

## 50-Week Master Overview

| Phase | Weeks | Repo | Core Focus | Milestone / Gate |
| :--- | :---: | :--- | :--- | :--- |
| **[Phase 1](#phase-1--foundations-feedforward-neural-networks--dual-framework-core-weeks-14)** | 1–4 | `Deep-Learning` | FNN theory, PyTorch + TF/Keras fluency, 5 tabular/image MLP projects | 5 projects + 15-layer break/fix lab |
| **[Phase 2](#phase-2--classical-machine-learning-mastery-weeks-513)** | 5–13 | `Classical-Machine-Learning` | Linear/GLMs, CV/leakage, Trees/GBDTs, SVMs, PCA/t-SNE/UMAP, EM/Clustering | **Gate 1 (Wk 13):** Tabular capstone + ML/FNN self-test |
| **[Phase 3](#phase-3--spatial--sequential-neural-architectures-weeks-1420)** | 14–20 | `Deep-Learning` | CNNs, ResNet, ConvNeXt, U-Net, RNN/BPTT, LSTM/GRU, Seq2Seq + Attention | **Gate 2 (Wk 20):** Sequence bake-off + GPU profiling |
| **[Phase 4](#phase-4--representation--generative-modeling-weeks-2127)** | 21–27 | `Deep-Learning` | AE, VAE, VQ-VAE, GAN context, SimCLR/MAE, DDPM, Score/Flow Matching | **Gate 3 (Wk 27):** Cold generative derivations & audit |
| **[Phase 5](#phase-5--nlp-foundations--transformer-mastery-weeks-2837)** | 28–37 | `Deep-Learning` | BPE, LMs, TF-IDF vs neural NLP, Mini-GPT, RoPE, LoRA, KV-cache, ViT, CLIP, DPO | **Gate 4 (Wk 37):** Mini-GPT + Transformer systems test |
| **[Phase 6](#phase-6--gnn-mastery-production-engineering--capstones-weeks-3850)** | 38–50 | `Deep-Learning` + `Both` | GCN, GraphSAGE, GIN/WL, GATv2, DDP, Conformal/UQ, ONNX/Compile, Capstones A & B | **Final Gate (Wk 50):** Two capstones + full synthesis |

---

## Phase 1 · Foundations: Feedforward Neural Networks & Dual-Framework Core (Weeks 1–4)

*Repo: `Deep-Learning` · Frameworks: **PyTorch (3 projects)** + **TensorFlow/Keras (2 projects)** · Goal: Turn core deep learning mechanics into second nature across regression, binary, imbalanced binary, and multi-class problems.*

### [ ] Week 1 — Matrix-Calculus Backprop, Autograd & PyTorch Fluency
- **Theory & Math:** Reverse-mode automatic differentiation as Vector-Jacobian Products (VJPs); matrix-form backprop for affine layers ($dW = \delta h^\top$, $db = \sum \delta$, $dh = W^\top \delta$); computational graph memory vs. compute tradeoff; central finite-difference gradient checking ($\mathcal{O}(\epsilon^2)$ error).
- **From-Scratch Core:** Write a 25-line NumPy 2-layer MLP forward + backward pass and verify analytic gradients against `torch.autograd` to $<10^{-6}$ relative error.
- **Applied Project (P1 · Regression · PyTorch):** **California Housing** (`California_Housing/Cali_Housing_Reg.ipynb` — *in progress*). Clean `Dataset`/`DataLoader`, `nn.Module`, train/val/test split with train-only `StandardScaler`, `model.train()`/`model.eval()`, `torch.no_grad()`, checkpointing best validation RMSE/MAE against a Ridge baseline.
- **Readiness Check:** Derive VJP shapes for a batched linear layer $(B, d_{\text{in}}) \to (B, d_{\text{out}})$ without notes and pass the finite-difference gradcheck.

### [ ] Week 2 — Probabilistic Losses, Activations & TensorFlow/Keras Fluency
- **Theory & Math:** Losses from MLE/MAP—Gaussian $\to$ MSE, Laplace $\to$ MAE, Huber robustness, Bernoulli $\to$ BCE, Categorical $\to$ Cross-Entropy; numerical stability via the Log-Sum-Exp trick (`BCEWithLogitsLoss` / `from_logits=True`); activation geometry & dead neurons (Sigmoid/Tanh saturation vs. ReLU, LeakyReLU, GELU, SiLU/Swish).
- **From-Scratch Core:** Implement numerically stable log-softmax and binary cross-entropy from logits in pure NumPy/TF and verify stability at $|z| = 100$.
- **Applied Project (P2 · Binary Classification · TensorFlow/Keras):** **Adult Census Income** (mixed numerical + high-cardinality categorical features). Build leakage-free preprocessing + learned categorical embeddings, `tf.data` input pipeline, Keras Functional/Subclass API, plus a mini custom `tf.GradientTape` step so Keras isn't a black box. Compare vs. Logistic Regression baseline.
- **Readiness Check:** Explain why `Sigmoid + BCELoss` overflows/underflows while logits-based BCE stays well-conditioned, and trace `tf.GradientTape` weight updates end-to-end.

### [ ] Week 3 — Deep Optimization Pathology: Initialization, Normalization & Residual MLPs
- **Theory & Math:** Forward activation variance and backward gradient variance across $L$ layers; Jacobian singular-value spectrum and vanishing/exploding gradients; exact variance derivations for **Xavier/Glorot** ($\text{Var}(W)=\frac{2}{n_{\text{in}}+n_{\text{out}}}$) and **He/Kaiming** ($\text{Var}(W)=\frac{2}{n_{\text{in}}}$ for ReLU); internal dynamics of **BatchNorm** (train vs. eval running stats, batch-size dependence) vs. **LayerNorm** vs. **RMSNorm**; why **Pre-LN Residual skips** create an identity gradient highway.
- **From-Scratch Core:** Implement BatchNorm1d (with running mean/var) and LayerNorm from scratch in PyTorch and verify parity with `nn.BatchNorm1d` / `nn.LayerNorm`.
- **Applied Project (P3 · Multi-Class Classification · PyTorch):** **Fashion-MNIST (10 classes)** + **15-Layer Deep-MLP Break-It/Fix-It Lab**. Deliberately train a naive 15-layer MLP that collapses, plot per-layer activation std and gradient norms, then rescue it step-by-step: He init $\to$ LayerNorm/BatchNorm $\to$ Pre-LN residual skips. Track accuracy, macro-F1, and confusion matrix.
- **Readiness Check:** Given per-layer gradient norm plots across depth, diagnose whether initialization, activation saturation, or missing normalization/skips caused collapse.

### [ ] Week 4 — Modern Optimizers, Regularization, Imbalance & Calibration
- **Theory & Math:** SGD dynamics on ill-conditioned quadratics (condition number $\kappa$); Polyak/Nesterov momentum; RMSProp; **Adam** (1st/2nd moment moving averages + exact bias correction $1-\beta^t$); why **$L_2$ regularization $\neq$ Weight Decay** under adaptive preconditioning (**AdamW**); **Inverted Dropout** scaling and its variance-shift clash with BatchNorm; cosine annealing + linear warmup; class imbalance (**log-odds bias initialization** $b_0 = \log\frac{p}{1-p}$, `pos_weight`, **Focal Loss**); probability calibration (reliability diagrams, Brier score, ECE, temperature scaling).
- **From-Scratch Core:** Implement `AdamW` from scratch in ~30 lines of PyTorch and match `torch.optim.AdamW` trajectories to machine precision.
- **Applied Projects (P4 & P5):**
  - **P4 (Imbalanced Binary · PyTorch):** **Credit Card Fraud** (or **Give Me Some Credit**). Stratified/temporal split, `BCEWithLogitsLoss` with `pos_weight` vs. Focal Loss, log-odds bias init, PR-AUC & Recall@Fixed-FPR, temperature-scaled calibration, benchmarked directly against Logistic Regression and `HistGradientBoosting`.
  - **P5 (Multi-Class Tabular Capstone · TensorFlow/Keras):** **Forest Covertype (7 classes, 54 features)** on Owls GPU. Full custom `tf.GradientTape` training loop + cosine LR schedule + Pre-LN ResMLP with dropout/weight decay vs. GBDT baseline, plus a preview of how SwiGLU FNN blocks live inside Transformers.
- **Readiness Check:** Derive AdamW vs. Adam+$L_2$ in 5 lines, diagnose 4 synthetic broken loss curves, and state clearly when tabular FNNs lose to GBDTs.

---

## Phase 2 · Classical Machine Learning Mastery (Weeks 5–13)

*Repo: `Classical-Machine-Learning` · Frameworks: **NumPy/SciPy (from scratch)** + **scikit-learn, XGBoost, LightGBM, CatBoost, SHAP** · Goal: Build airtight statistical learning instincts and competitive tabular engineering.*

### [ ] Week 5 — Statistical Learning Foundations & Regularized Linear Models
- **Theory & Math:** Empirical Risk Minimization (ERM), Structural Risk Minimization (SRM), exact bias-variance-noise decomposition; OLS normal equations vs. SVD/QR numerical stability and collinearity; **Ridge ($L_2$)**, **Lasso ($L_1$)**, and **ElasticNet**—geometric view, soft-thresholding operator, coordinate descent, and exact Bayesian MAP equivalence (Gaussian vs. Laplace priors); Logistic/Softmax regression (convexity, IRLS/Newton-Raphson, complete separation); Generalized Linear Models (exponential family, canonical links).
- **From-Scratch Core:** Implement Ridge (SVD) and Lasso (coordinate descent with soft-thresholding) + Logistic Regression (L-BFGS/Newton) in NumPy; verify against `sklearn`.
- **Applied Deliverable:** Clean `sklearn` `Pipeline` + `ColumnTransformer` benchmark comparing OLS, Ridge, Lasso, ElasticNet, and Logistic Regression with regularization paths and coefficient shrinkage diagnostics.
- **Readiness Check:** Derive the closed-form 1D Lasso soft-thresholding update and explain why Ridge shrinks correlated features together while Lasso selects arbitrarily among them.

### [ ] Week 6 — Resampling, Leakage Discipline, Feature Engineering & Calibration
- **Theory & Math:** Cross-validation variance vs. bias ($K$-fold, repeated CV, LOO); **Nested CV** to prevent hyperparameter selection optimism; **GroupKFold** and **TimeSeriesSplit / purged walk-forward CV**; every subtle form of data leakage (scaling, imputation, target encoding, feature selection outside folds); out-of-fold regularized target encoding; missingness mechanisms (MCAR/MAR/MNAR) and missingness indicators; monotonic & nonlinear feature transforms (Box-Cox, Yeo-Johnson, Quantile, B-splines); post-hoc calibration (**Platt scaling** vs. **Isotonic regression**).
- **From-Scratch Core:** Implement out-of-fold smoothed target encoding and a leak-proof nested CV runner from scratch.
- **Applied Deliverable:** Reusable `tabular_harness` module (CV splitter, preprocessing pipelines, multi-metric evaluator, reliability curves) tested on a mixed-type dataset with missing values and grouped/temporal structure—demonstrating measurably inflated scores when leakage is injected vs. fixed.
- **Readiness Check:** Audit an unfamiliar tabular pipeline and catch all leakage paths (target, temporal, group, preprocessing).

### [ ] Week 7 — Decision Trees, Bagging & Random Forests
- **Theory & Math:** CART recursive binary partitioning; split impurity criteria (Gini index, Shannon entropy/information gain, variance reduction); greedy optimality vs. global suboptimality; minimal cost-complexity pruning ($R_\alpha(T) = R(T) + \alpha|T|$); bootstrap aggregation (**Bagging**) variance reduction formula $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$; why **Random Forests** subsample features ($m \approx \sqrt{p}$ or $p/3$) to shrink $\rho$; **Extra-Trees**; Out-of-Bag (OOB) error estimation; **Mean Decrease in Impurity (MDI)** cardinality bias vs. **Permutation Importance** (and its correlated-feature pitfall).
- **From-Scratch Core:** Implement a working CART regression & classification tree in ~80–100 lines of NumPy (`max_depth`, `min_samples_leaf`), then wrap it in a simple bagged Random Forest.
- **Applied Deliverable:** Random Forest & Extra-Trees diagnostic notebook: OOB vs. CV curves, depth/feature-subsampling sweeps, and a controlled synthetic experiment demonstrating MDI bias on high-cardinality noise features vs. permutation importance.
- **Readiness Check:** Derive the variance of an average of $B$ correlated identically distributed trees and explain why increasing $B$ never overfits a Random Forest (but saturates at $\rho\sigma^2$).

### [ ] Week 8 — Gradient Boosting Mastery: GBDT, XGBoost, LightGBM & CatBoost
- **Theory & Math:** **Friedman's Functional Gradient Descent** in function space (fitting trees to negative pseudo-residuals $r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]$); **AdaBoost** (exponential loss & sample reweighting) vs. general GBDT; **XGBoost** 2nd-order Taylor objective, exact optimal leaf weight $w_j^* = -\frac{G_j}{H_j+\lambda}$, split gain formula, and $L_1/L_2$ leaf regularization; **LightGBM** histogram binning, leaf-wise growth (`num_leaves`), GOSS, and EFB; **CatBoost** oblivious/symmetric trees and ordered target statistics to prevent prediction shift; **SHAP** (Shapley axioms & TreeSHAP).
- **From-Scratch Core:** Implement a ~70-line NumPy gradient booster (squared error & log-loss) + verify XGBoost's exact leaf-weight formula on a toy example.
- **Applied Deliverable:** **Head-to-Head Bake-Off vs. Phase 1 FNNs** on California Housing, Adult Census, Credit Fraud, and Forest Covertype—tuning XGBoost, LightGBM, and CatBoost with early stopping and explaining predictions with TreeSHAP (global summary + local waterfall + dependence plots).
- **Readiness Check:** Derive XGBoost's optimal leaf weight $w_j^*$ and split gain from the 2nd-order Taylor expansion without notes.

### [ ] Week 9 — Margin, Kernel, Distance & Generative Classifiers
- **Theory & Math:** Hard-margin and soft-margin **SVM** primal quadratic program; Lagrangian dual, **KKT complementary slackness** (why only support vectors have $\alpha_i > 0$), hinge loss + $L_2$ equivalence; **Mercer's theorem** and Reproducing Kernel Hilbert Spaces (linear, polynomial, RBF/Gaussian kernels, role of $C$ and $\gamma$); **$k$-NN** and **curse of dimensionality** (concentration of pairwise distances, volume of hyperspheres); **Naive Bayes** (Gaussian/Multinomial/Bernoulli) conditional independence vs. decision-boundary calibration; **LDA vs. QDA** (shared vs. class-specific covariances, Bayes optimal quadratic boundary, Ledoit-Wolf shrinkage).
- **From-Scratch Core:** Implement LDA/QDA and kernel ridge/dual RBF similarity visualization in NumPy; simulate nearest-vs-farthest distance collapse as $d \to 1000$.
- **Applied Deliverable:** Decision-boundary, scaling, and high-$d$ regime lab comparing Linear/RBF SVM, LDA/QDA, Naive Bayes, and $k$-NN—measuring feature-scaling sensitivity, runtime scaling $O(n^2)$–$O(n^3)$, and accuracy vs. dimensionality.
- **Readiness Check:** Derive the SVM dual from the primal Lagrangian and explain from KKT conditions which training points satisfy $\alpha_i = 0$, $0 < \alpha_i < C$, and $\alpha_i = C$.

### [ ] Week 10 — Unsupervised Learning I: Dimensionality Reduction & Manifold Geometry
- **Theory & Math:** **PCA via SVD**—both proofs (maximum projected variance via Rayleigh quotient & minimum Frobenius reconstruction error via Eckart-Young-Mirsky theorem); centering, scaling, explained variance ratio, whitening; **Probabilistic PCA** (latent Gaussian model); **Kernel PCA**; **Non-negative Matrix Factorization (NMF)** parts-based representations; **t-SNE** (Gaussian high-$d$ affinities, Student-$t$ low-$d$ crowding-problem fix, asymmetric KL objective, perplexity & global-distance misinterpretation traps); **UMAP** (local manifold connectivity & cross-entropy intuition).
- **From-Scratch Core:** Implement PCA via `np.linalg.svd` (projection, reconstruction, scree plot, whitening) and verify exact numerical match with `sklearn.decomposition.PCA`.
- **Applied Deliverable:** High-dimensional visualization & pitfall lab (Fashion-MNIST + tabular embeddings): PCA reconstruction error vs. $k$, NMF interpretable components, and a t-SNE/UMAP sensitivity study showing how perplexity, random seed, and scaling can manufacture fake clusters.
- **Readiness Check:** Prove that the top-$k$ principal directions maximize projected variance and explain two ways people routinely misread t-SNE plots.

### [ ] Week 11 — Unsupervised Learning II: Clustering, Mixture Models & Anomaly Detection
- **Theory & Math:** **$k$-means** (coordinate descent / Lloyd's algorithm, Voronoi cells, spherical equal-variance assumption, **$k$-means++** probabilistic seeding, silhouette vs. elbow vs. gap diagnostics); **Gaussian Mixture Models (GMM) & Expectation-Maximization (EM)**—exact derivation of E-step responsibilities and M-step closed-form updates via Jensen's inequality / ELBO lower bound (directly foreshadowing VAEs in Week 22), covariance types & singularity collapse; **Hierarchical Agglomerative Clustering** (single, complete, average, Ward linkage & dendrograms); density clustering (**DBSCAN / HDBSCAN**); anomaly detection (**Isolation Forest** path length intuition, Local Outlier Factor, One-Class SVM).
- **From-Scratch Core:** Implement **$k$-means++** and **full-covariance GMM-EM** (using log-sum-exp for numerical stability + tracking monotonic log-likelihood) from scratch in NumPy.
- **Applied Deliverable:** Clustering geometry benchmark (anisotropic, concentric, varying-density synthetic datasets) + unsupervised anomaly detection benchmark on Credit Card Fraud comparing Isolation Forest, GMM log-likelihood, and LOF against supervised PR-AUC.
- **Readiness Check:** Prove that each EM iteration monotonically increases the observed-data log-likelihood $\log p(X \mid \theta)$ and explain how $k$-means arises as the hard-assignment limit of isotropic GMM as $\sigma^2 \to 0$.

### [ ] Week 12 — Model Selection, Ensembling, Stacking & Classical ML Capstone
- **Theory & Math:** Why diverse ensembles reduce variance and bias; simple averaging vs. rank averaging vs. **Out-of-Fold Stacking** (level-0 base learners + regularized level-1 meta-learner, preventing leakage); hyperparameter optimization tradeoffs (grid vs. random vs. Bayesian/TPE with Optuna); structured error analysis (slice performance, worst residuals, feature-drift sensitivity).
- **From-Scratch Core:** Build a clean out-of-fold stacking meta-learner wrapper that combines linear, tree, and neural base models strictly on OOF predictions.
- **Applied Deliverable (Classical ML Capstone):** Take one messy, realistic tabular dataset with temporal or group structure (e.g., credit default, Ames/house-price time split, or IEEE-CIS subset). Execute end-to-end: EDA $\to$ leak-proof CV $\to$ feature engineering $\to$ Linear + RF + XGBoost/LightGBM/CatBoost + Stacking $\to$ calibration $\to$ SHAP + worst-error slice audit.
- **Readiness Check:** Demonstrate that your stacked ensemble beats every individual base learner on held-out test data *and* remains well-calibrated.

### [ ] Week 13 — Gate 1 & Catch-Up Buffer (FNN + Classical ML)
- **Buffer:** Finish any lagging notebooks, polish 1-page cheat sheets in `notes/`, and clean repo structure across both repos.
- **Closed-Notes Self-Test (30–45 min):**
  1. Derive matrix backprop for an MLP layer, He initialization variance, AdamW vs. $L_2$, Lasso soft-thresholding, XGBoost optimal leaf weight, and GMM-EM E/M steps.
  2. Diagnose 4 broken training/CV scenarios (data leakage, dead ReLUs, overfit GBDT, miscalibrated imbalanced classifier).
- **Exit Criterion:** Pass Gate 1 cleanly before opening Phase 3.

---

## Phase 3 · Spatial & Sequential Neural Architectures (Weeks 14–20)

*Repo: `Deep-Learning` · Frameworks: **PyTorch (primary)** + **TensorFlow/Keras (transfer learning & sequence contrast)** · Hardware: **Owls RTX 2080 Ti**.*

### [ ] Week 14 — Convolutional Neural Networks I: Convolutions, Receptive Fields & Inductive Bias
- **Theory & Math:** Discrete 2D cross-correlation vs. convolution; output spatial dimension formula $\lfloor\frac{H + 2p - d(k-1) - 1}{s} + 1\rfloor$; effective receptive field growth across depth; parameter sharing & **translation equivariance** (conv) vs. approximate **translation invariance** (pooling); parameter & FLOP count comparisons vs. MLPs; global average pooling vs. dense flattening.
- **From-Scratch Core:** Implement a 2D convolution forward pass in NumPy (and `im2col` matrix-multiplication view) and verify exact agreement with `F.conv2d`.
- **Applied Project (PyTorch · Owls GPU):** Train a clean CNN from scratch on **CIFAR-10** with standard augmentations (random crop + horizontal flip), comparing parameter count and test accuracy against a similarly sized MLP. Visualize learned first-layer filters and intermediate feature maps.
- **Readiness Check:** Compute output shapes, parameter counts, and exact receptive field size of a 5-layer CNN by hand.

### [ ] Week 15 — Convolutional Neural Networks II: Modern Vision Backbones & Transfer Learning
- **Theory & Math:** Architectural evolution: **VGG** (stacked $3\times 3$ receptive fields) $\to$ **ResNet** (residual blocks $y = x + F(x)$, degradation problem vs. overfitting, backward gradient identity highway, bottleneck $1\times 1$–$3\times 3$–$1\times 1$ blocks) $\to$ **Depthwise-Separable Convolutions** (MobileNet FLOP reduction) $\to$ **ConvNeXt** (modernizing CNNs with $7\times 7$ depthwise convs, LayerNorm, GELU, inverted bottlenecks); modern regularization & augmentation (**Mixup**, **CutMix**, **RandAugment**, label smoothing, stochastic depth).
- **From-Scratch Core:** Implement a clean **Mini-ResNet** (Pre-Act vs. Post-Act blocks) from scratch in PyTorch with exact shape assertions.
- **Applied Projects (PyTorch + TF/Keras · Owls GPU):**
  - Train your Mini-ResNet on CIFAR-10 (with Mixup/CutMix + cosine schedule) and compare against a plain deep CNN without skip connections.
  - **TF/Keras Transfer Learning:** Fine-tune a pretrained vision backbone (e.g., `ConvNeXt` or `ResNet50V2`) on **Oxford-IIIT Pets**—staged linear probe (frozen backbone) $\to$ discriminative low-LR unfreezing.
- **Readiness Check:** Explain why a 34-layer plain CNN has higher *training* error than an 18-layer plain CNN and how residual connections fix it mathematically.

### [ ] Week 16 — Dense Prediction: Semantic Segmentation & Object Detection Foundations
- **Theory & Math:** Pixel-wise dense prediction; **$1\times 1$ convolutions** as channel mixers; upsampling methods (**transposed convolution** and checkerboard artifacts vs. bilinear/nearest + conv); **U-Net** encoder-decoder architecture & multi-scale skip concatenation (combining coarse semantics with fine localization); segmentation losses (**Pixel Cross-Entropy**, **Soft Dice Loss**, **IoU/Jaccard**, Focal Loss for foreground imbalance); conceptual map of object detection (**Faster R-CNN** two-stage $\to$ **YOLO** single-stage $\to$ **FCOS** anchor-free $\to$ **DETR** set prediction & Hungarian matching).
- **From-Scratch Core:** Build a compact **U-Net** (encoder blocks, bottleneck, skip-connected decoder) from scratch in PyTorch.
- **Applied Project (PyTorch · Owls GPU):** Train your compact U-Net on **Oxford-IIIT Pet segmentation masks** (3 classes: pet, border, background). Compare CE vs. CE + Dice loss; visualize predicted masks, error overlays, and per-class mIoU.
- **Readiness Check:** Explain why transposed convolutions produce checkerboard artifacts and why Dice loss behaves differently from pixel cross-entropy under severe foreground/background imbalance.

### [ ] Week 17 — Vanilla RNNs & Backpropagation Through Time (BPTT)
- **Theory & Math:** Recurrent hidden state dynamics $h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b)$; **Backpropagation Through Time (BPTT)** and truncated BPTT; exact gradient product $\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \text{diag}(1-h_k^2) W_{hh}$ showing why $\sigma_{\max}(W_{hh}) < 1$ causes exponential vanishing and $\sigma_{\max}(W_{hh}) > 1$ causes explosion; **global gradient norm clipping** (preserving direction while bounding step size); **teacher forcing** vs. free-running **exposure bias**.
- **From-Scratch Core:** Implement a single-layer vanilla RNN cell + manual BPTT check in PyTorch on short sequences.
- **Applied Project (PyTorch · Owls GPU):** Character-level vanilla RNN language model on a small text corpus (e.g., Shakespeare or names) + **gradient-norm-vs-lag experiment**: plot $\left\|\frac{\partial \mathcal{L}_T}{\partial h_t}\right\|$ as a function of $T - t$ to observe vanishing gradients empirically.
- **Readiness Check:** Derive the BPTT Jacobian product and show why gradient clipping fixes exploding gradients but *cannot* fix vanishing gradients.

### [ ] Week 18 — Gated Recurrence: LSTM, GRU & Practical Sequence Modeling
- **Theory & Math:** **LSTM** additive cell-state highway $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ and how the forget gate $f_t \approx 1$ keeps $\frac{\partial c_t}{\partial c_{t-1}}$ near $1$ (plus forget-gate bias init to $+1$); **GRU** (update $z_t$ & reset $r_t$ gates, fewer parameters, empirical tradeoffs); **Bidirectional RNNs** (non-causal vs. causal use cases); handling variable-length sequences cleanly (**padding**, **masking**, `pack_padded_sequence` / `Masking` layer).
- **From-Scratch Core:** Implement an `LSTMCell` and `GRUCell` from scratch in PyTorch and verify gradient propagation across lag $T - t = 100$ against Week 17's vanilla RNN.
- **Applied Projects (PyTorch + TF/Keras · Owls GPU):**
  - **PyTorch:** Multivariate time-series forecasting (rolling temporal split, beating seasonal-naive & linear baselines!).
  - **TF/Keras:** Masked variable-length sequence classification (comparing `Masking` + BiGRU vs. unmasked bug).
- **Readiness Check:** Show algebraically how the LSTM cell state creates an uninterrupted additive gradient path across time steps.

### [ ] Week 19 — Seq2Seq Bottleneck & Classic Attention Mechanisms
- **Theory & Math:** Encoder-decoder fixed-length context bottleneck; **Bahdanau (additive)** attention $e_{ij} = v^\top \tanh(W_s s_{i-1} + W_h h_j)$ vs. **Luong (multiplicative/dot-product)** attention; softmax alignment weights $\alpha_{ij}$ and context vector $c_i = \sum_j \alpha_{ij} h_j$; inference decoding strategies (**greedy**, **beam search** with length normalization, **temperature**, **top-$k$**, **top-$p$/nucleus**).
- **From-Scratch Core:** Implement Bahdanau and Luong attention modules from scratch in PyTorch.
- **Applied Project (PyTorch · Owls GPU):** Train a Seq2Seq + Bahdanau attention model on a compact translation or symbolic task (e.g., date normalization, arithmetic, or English–Spanish short sentences). Plot input-output **attention alignment heatmaps** and compare greedy vs. beam decoding.
- **Readiness Check:** Explain how Bahdanau attention removes the fixed-vector bottleneck and why it leads directly to Transformer self-attention.

### [ ] Week 20 — Gate 2 & Catch-Up Buffer (Spatial & Sequential Models)
- **Applied Benchmark:** Controlled head-to-head on the exact same multivariate sequence dataset: **1D-CNN (dilated/TCN) vs. GRU vs. LSTM** (accuracy, training speed, memory).
- **GPU Profiling Practice (Owls):** Profile your DataLoader + training loop with `torch.amp` mixed precision (`fp16` + `GradScaler`) and measure throughput speedup.
- **Closed-Notes Self-Test:** Receptive fields, ResNet skip gradients, BPTT vanishing proof, LSTM cell highway, Bahdanau vs. Luong attention.

---

## Phase 4 · Representation & Generative Modeling (Weeks 21–27)

*Repo: `Deep-Learning` · Framework: **PyTorch** · Hardware: **Owls RTX 2080 Ti** (and NOTS if running larger sweeps) · Goal: Master latent-variable models, self-supervision, and modern score/flow generative modeling.*

### [ ] Week 21 — Autoencoders & Representation Geometry
- **Theory & Math:** Undercomplete autoencoders and the **manifold hypothesis**; proof that a linear autoencoder with MSE loss spans the exact **PCA subspace**; regularized autoencoders—**Denoising AE** (connection to score matching $\nabla_x \log p(x)$!), **Sparse AE** (KL/$L_1$ sparsity penalty), **Contractive AE** (Jacobian Frobenius norm penalty); why standard AEs have "holes" in latent space and fail as unconditional generative models.
- **From-Scratch Core:** Build a PyTorch Linear AE and verify its reconstruction subspace matches Week 10's SVD PCA.
- **Applied Project (PyTorch · Owls GPU):** Convolutional Autoencoder & Denoising AE on Fashion-MNIST/CIFAR-10. Compare latent interpolations, denoising under Gaussian/masking noise, and reconstruction-error anomaly detection (testing out-of-distribution images).
- **Readiness Check:** Explain clearly why a vanilla autoencoder reconstructs well yet generates garbage when sampling $z \sim \mathcal{N}(0, I)$.

### [ ] Week 22 — Variational Autoencoders I: ELBO, Amortized VI & Reparameterization
- **Theory & Math:** Exact derivation of the **Evidence Lower Bound (ELBO)** in two equivalent forms: $\log p_\theta(x) \ge \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - D_{\mathrm{KL}}(q_\phi(z|x) \| p(z))$ (with gap equal to $D_{\mathrm{KL}}(q_\phi(z|x) \| p_\theta(z|x))$); amortized inference network $q_\phi(z|x)$; closed-form KL divergence between diagonal Gaussian and $\mathcal{N}(0, I)$; why sampling breaks pathwise backprop and how the **Reparameterization Trick** ($z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \; \epsilon \sim \mathcal{N}(0, I)$) yields low-variance gradients compared to REINFORCE / score-function estimators; Gaussian vs. Bernoulli decoder likelihoods and blurry reconstructions.
- **From-Scratch Core:** Implement the exact ELBO loss (reconstruction + analytic Gaussian KL) and reparameterization layer from scratch.
- **Applied Project (PyTorch · Owls GPU):** Convolutional VAE on Fashion-MNIST (and optionally a CelebA 64×64 subset). Inspect 2D latent manifold grids, smooth latent interpolations, prior samples $z \sim \mathcal{N}(0, I)$, and separate reconstruction vs. KL curves.
- **Readiness Check:** Derive the ELBO and closed-form Gaussian KL from scratch without notes, and explain why VAEs tend to produce slightly blurry images.

### [ ] Week 23 — Variational Autoencoders II, Discrete Latents & GAN Context
- **Theory & Math:** **Posterior collapse** ($q_\phi(z|x) \approx p(z)$, $D_{\mathrm{KL}} \to 0$) and mitigations (**KL annealing / warmup**, **free bits**); **$\beta$-VAE** rate-distortion & disentanglement tradeoff; **VQ-VAE** (discrete codebook quantization $z_q = e_k$, codebook loss + commitment loss, **straight-through gradient estimator** $z_q = z_e + \text{sg}[z_q - z_e]$, why a learned prior is needed over discrete codes); **Concise GAN Theory** (minimax objective $\min_G \max_D$, optimal discriminator $\to$ Jensen-Shannon divergence, Wasserstein-1 / WGAN-GP intuition, mode collapse & non-convergent saddle dynamics—why Diffusion/Flow replaced GANs).
- **From-Scratch Core:** Implement the VQ-VAE vector quantizer (with straight-through estimator + EMA codebook update option) in PyTorch.
- **Applied Project (PyTorch · Owls GPU):** Train a $\beta$-VAE (sweeping $\beta \in \{0.5, 1, 4\}$ to plot the rate-distortion curve) and a compact **VQ-VAE** on Fashion-MNIST/CIFAR-10; compare sharpness and codebook utilization (perplexity).
- **Readiness Check:** Write the VQ-VAE 3-term loss from memory and explain how the straight-through estimator routes gradients past $\arg\min$.

### [ ] Week 24 — Self-Supervised & Contrastive Representation Learning
- **Theory & Math:** Why self-supervised pretraining learns transferable representations without labels; **InfoNCE / NT-Xent loss** and its mutual-information lower bound; role of temperature $\tau$ and batch size / hard negatives; **SimCLR** (augmentation invariance, nonlinear projection head thrown away after pretraining, representation collapse); non-contrastive intuition (**BYOL / DINO** stop-gradient & momentum encoder); **Masked Autoencoders (MAE)** (high-ratio patch masking, asymmetric encoder-decoder).
- **From-Scratch Core:** Implement vectorized NT-Xent / InfoNCE loss in pure PyTorch (handling positive pairs and self-masking cleanly).
- **Applied Project (PyTorch · Owls GPU):** Pretrain a compact **SimCLR** (or **MAE**) encoder on CIFAR-10 without labels, then evaluate representation quality with a **frozen linear probe** (and $k$-NN in embedding space) compared against a supervised baseline trained with 10% labeled data.
- **Readiness Check:** Explain why dropping the projection head after SimCLR pretraining consistently improves downstream linear-probe accuracy.

### [ ] Week 25 — Diffusion Models I: DDPM, Score Matching & SDE Foundations
- **Theory & Math:** Forward Gaussian Markov noising process $q(x_t | x_{t-1})$ and closed-form marginal $q(x_t | x_0) = \mathcal{N}(\sqrt{\bar\alpha_t} x_0, (1-\bar\alpha_t) I)$; exact posterior $q(x_{t-1} | x_t, x_0)$; variational lower bound simplification (Ho et al. 2020) to **$\epsilon$-prediction** MSE $\mathbb{E}_{t, x_0, \epsilon}\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$; **Tweedie's formula** linking noise prediction $\epsilon_\theta$, denoised mean $\hat{x}_0$, and **Stein score** $\nabla_x \log p_t(x) \approx -\frac{\epsilon_\theta(x_t, t)}{\sqrt{1-\bar\alpha_t}}$; score matching & annealed Langevin dynamics; continuous-time **SDE** view (Song et al.).
- **From-Scratch Core:** Implement a complete **DDPM** (forward schedule, sinusoidal timestep embedding, training loop, reverse ancestral sampling) in ~120 lines of PyTorch.
- **Applied Project (PyTorch · Owls GPU):** Train your DDPM from scratch on **2D toy distributions** (Swiss Roll, Two Moons, 8-Gaussians). Animate/plot the forward noising trajectory, learned score vector field $\nabla_x \log p_t(x)$, and reverse denoising trajectory so every equation is visually transparent.
- **Readiness Check:** Derive $q(x_t | x_0)$ in closed form and connect $\epsilon_\theta(x_t, t)$ directly to the score function $\nabla_x \log p_t(x)$.

### [ ] Week 26 — Diffusion Models II & Flow Matching
- **Theory & Math:** Fast deterministic sampling via **DDIM** and the **Probability-Flow ODE**; **Classifier-Free Guidance (CFG)** ($\tilde{\epsilon}_\theta = \epsilon_\theta(x_t, \varnothing) + w(\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing))$ and fidelity-vs-diversity tradeoff); **Latent Diffusion** architecture (VAE latent space + U-Net/DiT + cross-attention conditioning); **Conditional Flow Matching (CFM) / Rectified Flow**—linear interpolation path $x_t = (1-t)x_0 + t x_1$, exact conditional velocity target $u_t = x_1 - x_0$, and ODE sampling with far fewer steps.
- **From-Scratch Core:** Implement a **Conditional Flow Matching** training & Euler/Heun ODE sampling loop alongside a tiny time-conditioned U-Net (sinusoidal embeddings + FiLM/AdaGN).
- **Applied Project (PyTorch · Owls GPU):** Train a class-conditional **DDPM or Flow Matching** tiny U-Net on **MNIST / Fashion-MNIST** with Classifier-Free Guidance. Compare sample grids across CFG scales $w \in \{1, 3, 7\}$ and across sampling step budgets (10 vs. 25 vs. 100 steps).
- **Readiness Check:** Contrast DDPM's curved stochastic reverse path with Rectified Flow's straight ODE transport path and explain why CFG improves perceptual sharpness at the cost of mode diversity.

### [ ] Week 27 — Gate 3 & Catch-Up Buffer (Representation & Generative Modeling)
- **Buffer:** Wrap up latent/generative visualizations and write 1-page comparison notes (AE vs. VAE vs. VQ-VAE vs. GAN vs. DDPM vs. Flow Matching).
- **Closed-Notes Self-Test:** Derive ELBO + reparameterization, InfoNCE, DDPM closed-form $q(x_t|x_0)$ + score equivalence, and Conditional Flow Matching velocity objective.

---

## Phase 5 · NLP Foundations & Transformer Mastery (Weeks 28–37)

*Repo: `Deep-Learning` · Framework: **PyTorch + HuggingFace (`tokenizers`, `datasets`, `transformers` for comparison/fine-tuning)** · Hardware: **Owls RTX 2080 Ti & NOTS GPUs** · Goal: Go from zero NLP background to building, fine-tuning, aligning, and profiling modern Transformers.*

### [ ] Week 28 — NLP I: Text Mechanics, Subword Tokenization & Static Embeddings
- **Theory & Math:** Text as bytes/Unicode (UTF-8, normalization, whitespace/punctuation pitfalls); **Zipf's law** and the vocabulary-size vs. sequence-length tradeoff; subword tokenization algorithms—**Byte-Pair Encoding (BPE)**, **WordPiece**, and **Unigram/SentencePiece** (and why tokenization bugs break arithmetic/spelling); distributional hypothesis; **Word2Vec** (Skip-gram with Negative Sampling as implicit shifted-PMI matrix factorization) and **GloVe**; embedding cosine geometry and anisotropy.
- **From-Scratch Core:** Build a clean byte-level **BPE tokenizer** (`train`, `encode`, `decode`, merge table) from scratch in Python and verify lossless round-trip encoding on messy Unicode text.
- **Applied Deliverable:** Train your BPE tokenizer on a real text corpus, analyze compression ratio vs. vocab size, and inspect static embedding neighborhoods/analogies (plus failure modes like frequency bias).
- **Readiness Check:** Trace BPE merge rules by hand on a toy string and explain why byte-level BPE eliminates `<UNK>` tokens completely.

### [ ] Week 29 — NLP II: Autoregressive Language Modeling & Evaluation Metrics
- **Theory & Math:** Autoregressive chain-rule factorization $P(x_{1:T}) = \prod_{t=1}^T P(x_t \mid x_{<t})$; $n$-gram Markov models and smoothing intuition; token-level cross-entropy loss, **Perplexity** ($\text{PPL} = \exp(\mathcal{L})$), and why **Bits-Per-Byte (BPB)** is required to compare models with *different tokenizers*; Bengio (2003) neural probabilistic language model; HuggingFace `datasets` & `tokenizers` workflow.
- **From-Scratch Core:** Implement a clean Bengio-style neural $n$-gram/MLP language model in PyTorch (lookup embedding table $\to$ concat context $\to$ MLP $\to$ vocab logits) with exact BPB & perplexity evaluation.
- **Applied Deliverable:** Train the neural $n$-gram LM on a real text dataset (e.g., WikiText-2 or TinyStories subset), benchmark against a smoothed count-based $n$-gram baseline, and inspect learned token embeddings & sample generations.
- **Readiness Check:** Prove why comparing raw perplexity across a 10k-vocab tokenizer and a 50k-vocab tokenizer is invalid, and show how bits-per-byte fixes it.

### [ ] Week 30 — NLP III: Classical NLP Baselines vs. Neural Text Models
- **Theory & Math:** Bag-of-words and **TF-IDF** weighting (sublinear TF, IDF smoothing, character vs. word $n$-grams); why **TF-IDF + Linear SVM / Logistic Regression / Ridge** remains a brutally strong baseline on document classification; framing core NLP tasks—text classification, pairwise NLI/retrieval, and token-level **Named Entity Recognition (NER)** (BIO tagging & entity-level F1).
- **From-Scratch Core:** Implement TF-IDF vectorization in NumPy/SciPy sparse matrices and verify against `TfidfVectorizer`.
- **Applied Project (PyTorch + sklearn):** Real multi-class text classification benchmark (e.g., AG News or 20 Newsgroups) comparing **TF-IDF + Linear/Logistic** vs. **BiGRU (with learned/pretrained embeddings)**—evaluating macro-F1, latency, calibration, and concrete error slices where word order actually matters.
- **Readiness Check:** Identify three specific linguistic patterns (negation, word order, long-range coreference) where TF-IDF fails and sequence/attention models win.

### [ ] Week 31 — Transformers I: Anatomy, Attention Variance & Modern Architectural Blocks
- **Theory & Math:** **Scaled Dot-Product Attention** $\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$ and exact variance proof for the $\frac{1}{\sqrt{d_k}}$ factor (preventing softmax saturation); **Multi-Head Attention (MHA)** projection geometry & computational complexity $O(T^2 d + T d^2)$; **causal masking** vs. padding masking; positional encodings—Sinusoidal vs. learned vs. **RoPE (Rotary Position Embeddings)** complex-plane rotation proof showing relative-position inner product $q_m^\top k_n = g(x_m, x_n, m-n)$; **Pre-LN vs. Post-LN** gradient stability; **RMSNorm**; **SwiGLU** gated FFN.
- **From-Scratch Core:** Implement every modern Transformer primitive (`RMSNorm`, `RoPE`, `CausalMultiHeadAttention`, `SwiGLU`, `TransformerBlock`) from scratch in pure PyTorch with unit tests verifying causality (zero gradient from future tokens!), RoPE relative-shift invariance, and exact tensor shapes.
- **Readiness Check:** Derive the $\frac{1}{\sqrt{d_k}}$ variance scaling and RoPE's relative-position property cleanly without notes.

### [ ] Week 32 — Transformers II: Training a Decoder-Only Mini-GPT From Scratch
- **Theory & Math:** Weight tying between token embedding and LM head; residual output projection initialization scaling $\frac{1}{\sqrt{2L}}$; **AdamW** parameter groups (excluding 1D norms/biases from weight decay); linear warmup + cosine decay schedule; **gradient accumulation** for large effective batch sizes; `bfloat16`/`fp16` mixed precision; sampling mechanics (temperature, top-$k$, top-$p$/nucleus, repetition tradeoffs); scaling laws intuition (Chinchilla compute-optimal tokens $\approx 20\times$ parameters).
- **From-Scratch Core:** Assemble your Week 31 blocks into a full modern decoder-only **Mini-GPT** (~10M–30M params) with clean training, checkpointing, validation BPB tracking, and text generation scripts.
- **Applied Project (PyTorch · Owls / NOTS GPU):** Train your Mini-GPT from scratch on **TinyStories** or **OpenWebText/WikiText** subset. Log train/val loss curves, learning rate schedule, gradient norms, tokens/sec, and qualitative generations across checkpoints.
- **Readiness Check:** Verify your model beats Week 29's neural $n$-gram LM cleanly on bits-per-byte and debug any loss spike using gradient norm & LR logs.

### [ ] Week 33 — Transformers III: Encoders, Fine-Tuning & Parameter-Efficient Fine-Tuning (LoRA)
- **Theory & Math:** Bidirectional **Encoder** pretraining (BERT/DeBERTa Masked LM) vs. causal **Decoder** pretraining vs. Encoder-Decoder (T5); full fine-tuning tradeoffs (memory footprint: weights + gradients + Adam 2× states = ~16 bytes/param in FP32); **LoRA** low-rank decomposition $W' = W_0 + \frac{\alpha}{r} B A$ ($A \sim \mathcal{N}(0, \sigma^2)$, $B = 0$ so initial $\Delta W = 0$); rank $r$ & target-module selection ($q, k, v, o$ vs. FFN); **QLoRA** (NF4 4-bit base weights + double quantization + paged optimizers).
- **From-Scratch Core:** Implement a clean `LoRALinear(nn.Module)` wrapper (supporting weight merging `merge()` for zero inference overhead) from scratch in PyTorch and verify only $A, B$ receive gradients.
- **Applied Project (PyTorch + HuggingFace · Owls GPU):** Fine-tune a pretrained encoder (e.g., DeBERTa/DistilBERT) or small decoder using your **from-scratch `LoRALinear`** on a real NLP task (e.g., sentiment/NLI/classification), comparing trainable parameter count, VRAM, speed, and test F1 against full fine-tuning and Week 30's TF-IDF baseline.
- **Readiness Check:** Calculate exact optimizer memory for full fine-tuning vs. rank-8 LoRA on a 7B model and explain why $B$ is initialized to zero while $A$ is random.

### [ ] Week 34 — Transformers IV: Inference Mechanics & Systems Intuition
- **Theory & Math:** **Prefill** (compute-bound, parallel over prompt tokens) vs. **Decode** (memory-bandwidth-bound, 1 token/step); **KV-Cache** math (exact memory formula $2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot T \cdot \text{bytes}$ and why compute drops from $O(T^3)$ to $O(T^2)$ across generation); **MQA** & **GQA** KV-cache compression; **FlashAttention** IO-awareness (SRAM vs. HBM tiling + online numerically stable softmax without materializing $T\times T$ matrices); numerical formats (`FP32` vs. `FP16` vs. `BF16` vs. `INT8`/`INT4`); long-context RoPE scaling intuition (NTK/YaRN).
- **From-Scratch Core:** Add a working **KV-Cache** from scratch to your Week 32 Mini-GPT (`past_key_values` with exact RoPE position offsets) and verify bit-for-bit (within floating tolerance) identical logits vs. uncached forward pass.
- **Applied Deliverable (Owls GPU):** Benchmark decode latency (ms/token & tokens/sec) and peak VRAM vs. sequence length for Naive Decode vs. your KV-Cache vs. `F.scaled_dot_product_attention` (Flash/Memory-Efficient backend).
- **Readiness Check:** Compute the KV-cache memory footprint of a 7B GQA model at context length 32k in BF16 by hand.

### [ ] Week 35 — Vision & Multimodal Transformers: ViT & CLIP
- **Theory & Math:** **Vision Transformer (ViT)**—image patchification as a strided conv, `[CLS]` token vs. global average pooling, positional embeddings, and why ViTs have weaker spatial inductive bias than CNNs (needing more data/augmentation/pretraining, winning at scale); **CLIP** dual-encoder architecture (image encoder + text encoder trained with symmetric InfoNCE contrastive loss across image-text pairs), zero-shot classification via text prompt embeddings, and modality-gap intuition.
- **From-Scratch Core:** Implement a clean **Mini-ViT** (PatchEmbed + Transformer blocks + classification head) from scratch in PyTorch.
- **Applied Project (PyTorch · Owls GPU):**
  - Train/fine-tune a compact ViT on CIFAR-10 and compare data efficiency against Week 15's Mini-ResNet.
  - Run **zero-shot CLIP** classification & image-text retrieval probing (testing prompt phrasing sensitivity and failure modes on fine-grained or out-of-distribution classes).
- **Readiness Check:** Contrast the inductive biases of ResNet vs. ViT across small-data vs. large-pretraining regimes.

### [ ] Week 36 — LLM Post-Training & Alignment: SFT, RLHF & DPO
- **Theory & Math:** Three-stage modern LLM pipeline (Pretraining $\to$ SFT $\to$ Preference Optimization); **SFT** loss masking (computing cross-entropy on assistant response tokens only); **Bradley-Terry** pairwise preference model $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$; KL-regularized RLHF objective $\max_\pi \mathbb{E}[r(x,y)] - \beta D_{\mathrm{KL}}(\pi \| \pi_{\text{ref}})$ and PPO intuition; **exact closed-form derivation of DPO** (solving for optimal policy $\pi^*$, substituting implicit reward $r(x,y) = \beta \log \frac{\pi(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$ so $Z(x)$ cancels cleanly); reward hacking & length bias failure modes.
- **From-Scratch Core:** Implement the exact **DPO loss** (log-prob sums over response tokens for policy and frozen reference model, implicit reward margins, accuracy) from scratch in PyTorch.
- **Applied Project (PyTorch · Owls GPU):** Run a compact SFT + DPO experiment (with your `LoRALinear` on a small open base LM, e.g., GPT-2 / Qwen-0.5B) on a tiny preference dataset, tracking chosen-vs-rejected reward margins, KL divergence from $\pi_{\text{ref}}$, and generation quality before vs. after alignment.
- **Readiness Check:** Derive the DPO objective from the KL-constrained RLHF objective and Bradley-Terry model without notes.

### [ ] Week 37 — Gate 4 & Catch-Up Buffer (NLP & Transformers)
- **Buffer:** Clean up Mini-GPT, LoRA, KV-cache, and DPO code + write 1-page Transformer systems cheat sheet.
- **Closed-Notes Self-Test:** Derive scaled attention variance, RoPE relative shift, LoRA initialization & memory math, KV-cache size formula, and the DPO loss; diagnose 3 Transformer failure modes (causal mask leak, missing warmup divergence, RoPE offset bug in KV-cache).

---

## Phase 6 · GNN Mastery, Production Engineering & Capstones (Weeks 38–50)

*Repos: `Deep-Learning` (Weeks 38–45, 48–49) + `Both` (Capstones & Final Gate, Weeks 46–47, 50) · Hardware: **Owls (2× RTX 2080 Ti)** + **NOTS**.*

### [ ] Week 38 — Graph Neural Networks I: Graph Laplacians, Spectral Convs & GCN
- **Theory & Math:** Graph representations (adjacency $A$, degree $D$, sparse COO edge lists); unnormalized & symmetric normalized **Graph Laplacian** $L_{\text{sym}} = I - D^{-1/2} A D^{-1/2}$ and its eigendecomposition (Dirichlet energy $\sum_{(i,j)} (x_i - x_j)^2$ as smoothness); spectral graph convolutions $\to$ Chebyshev polynomial approximation $\to$ **Kipf & Welling GCN** layer $H^{(l+1)} = \sigma(\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2} H^{(l)} W^{(l)})$ (self-loops + symmetric normalization); **transductive** vs. **inductive** graph learning; homophily vs. heterophily.
- **From-Scratch Core:** Implement a sparse **GCNLayer** from scratch in pure PyTorch (no `PyG` layers) using normalized sparse adjacency multiplication.
- **Applied Project (PyTorch + PyTorch Geometric · Owls GPU):** Reproduce node classification on **Cora / CiteSeer** with both your pure-PyTorch GCN and `PyG`'s `GCNConv`, always benchmarking against a **feature-only MLP baseline (ignoring edges)** so you quantify the true value of graph structure.
- **Readiness Check:** Explain why symmetric normalization $D^{-1/2} A D^{-1/2}$ prevents high-degree hub nodes from exploding feature scales compared to raw $A H W$.

### [ ] Week 39 — Graph Neural Networks II: Unified MPNN, GraphSAGE & Expressivity Limits
- **Theory & Math:** Unified **Message Passing Neural Network (MPNN)** formalism (Message $\to$ Permutation-Invariant Aggregation $\to$ Update); **GraphSAGE** (fixed-size neighborhood sampling for scalability, mean/pool/LSTM aggregators, concatenating self-embedding with neighbor summary for inductive & heterophilous graphs); **Graph Isomorphism Network (GIN)**—why sum aggregation is strictly more expressive than mean/max over multisets, and the **1-Weisfeiler-Lehman (1-WL)** graph isomorphism expressivity ceiling.
- **From-Scratch Core:** Implement **GraphSAGE** (concat self + neighbor mean) and **GIN** ($\text{MLP}((1+\epsilon)h_v + \sum_{u\in \mathcal{N}(v)} h_u)$) in pure PyTorch.
- **Applied Deliverable:** Inductive node-classification benchmark with GraphSAGE + a **synthetic 1-WL failure experiment** (e.g., two non-isomorphic regular graphs like $C_6$ vs. $2\times K_3$ where standard MPNNs produce identical graph embeddings).
- **Readiness Check:** Give an explicit counterexample showing why mean and max pooling fail to distinguish multisets that sum pooling separates.

### [ ] Week 40 — Graph Neural Networks III: Attention on Graphs (GAT, GATv2 & Graph Transformers)
- **Theory & Math:** Anisotropic edge-wise **Graph Attention Networks (GAT)**—multi-head attention over 1-hop neighborhoods $\mathcal{N}(i)$; exact algebraic proof of why original GAT suffers from **static attention** (the ranking of neighbor keys is independent of the query node!) and how **GATv2** fixes it with dynamic attention $e(h_i, h_j) = a^\top \text{LeakyReLU}(W[h_i \| h_j])$; unification insight (**a Transformer is GAT on a complete graph**); **Graph Transformers** (GPS / Graphormer) and structural/positional encodings (**LapPE** Laplacian eigenvectors, **RWSE** random-walk landing probabilities).
- **From-Scratch Core:** Implement multi-head **GATv2** from scratch in pure PyTorch using sparse edge-index scatter-softmax (`index_add_` / segment softmax—zero dense $N\times N$ allocation!).
- **Applied Project (PyTorch + PyG · Owls GPU):** Compare your pure-PyTorch GATv2 vs. `PyG`'s `GATv2Conv` and `GATConv` on node classification + synthetic dynamic-attention task where static GAT provably fails while GATv2 succeeds.
- **Readiness Check:** Prove in 4 lines why original GAT's attention ranking does not depend on the query node $i$, and show how GATv2 breaks that collapse.

### [ ] Week 41 — Deep GNN Pathologies & Multi-Scale Graph Tasks
- **Theory & Math:** **Over-smoothing** (repeated Laplacian smoothing driving Dirichlet energy $\to 0$ and node features to a low-rank stationary subspace); **over-squashing** (exponential neighborhood growth squeezed through narrow graph bottlenecks / negative Ricci curvature); mitigations (**residual connections**, **Jumping Knowledge [JK-Net]**, **PairNorm**, **DropEdge**); three task regimes—node-level, **link prediction** (dot-product/MLP edge decoders, negative sampling traps & temporal edge leakage, Hits@K / ROC-AUC), and **graph-level prediction** (global sum/mean/attention readout pooling).
- **From-Scratch Core:** Implement Dirichlet energy tracking across layers + a leak-free link-prediction train/val/test edge split (ensuring message-passing edges exclude supervision test edges!).
- **Applied Project (PyTorch + PyG · Owls GPU):**
  - **Depth ablation** (2, 4, 8, 16 layers) measuring Dirichlet energy and test accuracy with vs. without residual/PairNorm/DropEdge.
  - **Link prediction** and **molecular graph-level prediction** (e.g., `ogbg-molhiv` or ZINC).
- **Readiness Check:** Explain the difference between over-smoothing and over-squashing, and diagnose the classic link-prediction message-passing leakage bug.

### [ ] Week 42 — GNN Comparative Capstone
- **Applied Deliverable (PyTorch + PyG · Owls/NOTS GPU):** Run a rigorous controlled benchmark on a nontrivial OGB or real relational dataset (e.g., `ogbn-arxiv`, `ogbl-collab`, or `ogbg-molhiv`) comparing:
  1. **Feature-only MLP** (no graph edges)
  2. **GCN**
  3. **GraphSAGE**
  4. **GATv2**
  Include multi-seed mean $\pm$ std, depth/residual ablations, runtime/memory profile, and an error analysis of where graph topology actually helps vs. hurts.
- **Readiness Check:** Produce a reproducible multi-seed table and explain structurally *why* the winning architecture beat the others on that graph's homophily and degree distribution.

### [ ] Week 43 — Deep Learning Engineering at Scale & Multi-GPU Training
- **Theory & Math:** Reproducible experiment architecture (config-driven runs, deterministic seeding caveats on CUDA, clean separation of data/model/trainer/eval); **PyTorch Profiler** diagnosis (CPU data starvation vs. kernel launch overhead vs. HBM bandwidth); **DataParallel vs. DistributedDataParallel (DDP)**—ring-allreduce gradient synchronization, `DistributedSampler`, gradient accumulation with `no_sync()`, effective batch size & LR scaling; Slurm job arrays & checkpoint preemption/resume on NOTS.
- **From-Scratch Core:** Refactor an earlier PyTorch trainer into a clean, modular, config-driven package with TensorBoard/W&B logging and automatic checkpoint resume.
- **Applied Deliverable (Owls 2× 2080 Ti + NOTS):**
  - Convert training to clean **2-GPU `torchrun` DDP** on Owls and measure scaling efficiency (1 GPU vs. 2 GPUs) with Profiler traces.
  - Launch a reproducible multi-seed Slurm sweep on **NOTS**.
- **Readiness Check:** Explain what goes wrong if you forget `sampler.set_epoch(epoch)` in DDP or forget `no_sync()` during gradient accumulation.

### [ ] Week 44 — Uncertainty Quantification, Interpretability & Robustness
- **Theory & Math:** Aleatoric vs. epistemic uncertainty; why softmax confidence lies out-of-distribution; **Deep Ensembles** (Lakshminarayanan et al.—why they remain the practical gold standard); **MC Dropout** and Bayesian Neural Network limitations; **Split & Adaptive Conformal Prediction**—exact finite-sample distribution-free coverage guarantee $P(Y_{n+1} \in \hat{C}(X_{n+1})) \ge 1 - \alpha$ under exchangeability (natural match for your Bayesian/stats background!); interpretability (**SHAP** vs. **Integrated Gradients** completeness axiom); covariate & label shift detection.
- **From-Scratch Core:** Implement **Split Conformal Prediction** (regression intervals + Adaptive Prediction Sets [APS] for multi-class classification) in ~40 lines of NumPy/PyTorch.
- **Applied Deliverable:** Add Deep Ensembles + Split Conformal Prediction to a tabular or vision model, empirically verify marginal coverage $\approx 1-\alpha$ across held-out splits, and demonstrate coverage degradation under injected covariate shift.
- **Readiness Check:** Prove the split conformal finite-sample coverage guarantee from exchangeability in 5 lines.

### [ ] Week 45 — Inference Optimization, Compression & Deployment Packaging
- **Theory & Math:** Operator fusion & graph capture via **`torch.compile`** (TorchDynamo + Inductor); **ONNX** export & ONNX Runtime execution; **Post-Training Quantization (PTQ)** (symmetric/asymmetric affine quantization, calibration scales, outlier channels) vs. **Quantization-Aware Training (QAT)** (straight-through estimator); structured vs. unstructured **pruning**; **Knowledge Distillation** (Hinton temperature-softened teacher logits + KL loss); latency (p50/p95) vs. throughput benchmarking hygiene (CUDA warmup + `torch.cuda.synchronize()`).
- **From-Scratch Core:** Implement knowledge distillation loss + a proper CUDA latency/throughput microbenchmark harness.
- **Applied Deliverable (Owls GPU & CPU):** Take one trained vision or Transformer model and benchmark **FP32 eager $\to$ AMP (`fp16`/`bf16`) + `torch.compile` $\to$ ONNX / INT8 PTQ**, reporting exact accuracy delta, model size (MB), peak VRAM, and p50/p95 latency.
- **Readiness Check:** Explain why naive `time.time()` around a PyTorch GPU forward pass gives bogus timings without `torch.cuda.synchronize()`.

### [ ] Weeks 46–47 — Mastery Capstone A: End-to-End Classical ML + Tabular Deep Learning
- **Repos:** `Classical-Machine-Learning` + `Deep-Learning`
- **Scope:** Select one genuinely messy, non-toy real-world tabular dataset with temporal or grouped structure, missingness, mixed types, and realistic cost asymmetry.
- **Required Deliverables:**
  1. Disciplined EDA & leakage-proof validation design.
  2. Feature engineering pipeline + clean baselines (Linear/Logistic).
  3. Tuned GBDT suite (XGBoost, LightGBM, CatBoost) + out-of-fold stacked ensemble.
  4. Modern tabular Deep Learning challenger (Pre-LN ResMLP with categorical embeddings, AdamW, cosine schedule, calibrated logits).
  5. **Conformal prediction intervals / sets** + calibration curves + **SHAP** global/local error analysis.
  6. Crisp technical write-up explaining *what won, by how much, at what cost, and where both models still fail*.

### [ ] Weeks 48–49 — Mastery Capstone B: Modern Deep Learning GPU Project
- **Repo:** `Deep-Learning` · **Compute:** Owls (2× 2080 Ti) + NOTS (Lovelace GPUs)
- **Scope:** Build one end-to-end modern Deep Learning project of your choice at full engineering & scientific rigor:
  - **Option 1 (NLP/LLM):** Custom-trained or LoRA-adapted Transformer with KV-cache, DPO alignment, and quantitative evaluation suite.
  - **Option 2 (Generative):** Conditional Flow Matching / Latent Diffusion model with CFG ablations and sample/likelihood diagnostics.
  - **Option 3 (Graph):** Relational/molecular GATv2 or Graph Transformer system beating strong feature-only and GNN baselines on an OGB benchmark.
- **Required Deliverables:** Config-driven modular codebase (with DDP or clean multi-seed runs), systematic ablations, Profiler/inference benchmark, uncertainty/failure-mode audit, and polished technical report.

### [ ] Week 50 — Final Mastery Gate & Portfolio Consolidation
- **Closed-Notes Cross-Domain Synthesis Exam:**
  - *Theory:* Statistical learning & regularization, GBDT 2nd-order splits, EM/ELBO/Diffusion/Flow connections, Transformer attention/RoPE/DPO, GNN Laplacian/WL/GATv2, Conformal coverage.
  - *Practitioner System Design:* End-to-end architecture, metric, split, baseline, debugging, and compute choices for 3 unseen real-world problems (tabular, NLP/multimodal, relational/graph).
- **Portfolio Polish:** Clean README indexes, finalized `notes/` cheat sheets, reproducible environment specs, and tagged v1.0 releases on both `Deep-Learning` and `Classical-Machine-Learning`.

---

## Core Reference Shelf (High-Signal Only)

- **Classical ML & Statistical Foundations:** Hastie, Tibshirani & Friedman (*ESL*); Murphy (*Probabilistic Machine Learning: An Introduction & Advanced Topics*).
- **Deep Learning Theory & Visual Intuition:** Simon J.D. Prince (*Understanding Deep Learning* — free PDF, crisp modern coverage including Transformers & Diffusion); Goodfellow et al. (*Deep Learning*, select chapters).
- **Transformers & Systems:** Karpathy (*Zero to Hero* / `nanoGPT`), Sebastian Raschka (*Build a Large Language Model from Scratch*), FlashAttention & LoRA/DPO original papers.
- **Graph Neural Networks:** William L. Hamilton (*Graph Representation Learning* — concise, rigorous, free PDF) + PyTorch Geometric documentation.
- **Frameworks:** Official PyTorch, TensorFlow/Keras, scikit-learn, LightGBM/XGBoost/CatBoost, and HuggingFace docs.
