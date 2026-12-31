# Year 2 Outlook (Post-Week-50): RL, Frontier AI & Bayesian AI

High-level sketch of the phase following the 50-week ML & DL Mastery Curriculum—bridging foundational deep learning into **Reinforcement Learning**, **how modern frontier AI systems are built**, and a **Bayesian AI research agenda** for an academic career in Statistics.

---

## 1. Reinforcement Learning: Foundations to Modern Reasoning AI

- **Core RL Mechanics:** MDPs, Bellman optimality equations, temporal-difference learning (Q-learning / DQN), Policy Gradients, Actor-Critic, and **PPO** (trust regions, clipping, advantage estimation).
- **Bridge to Modern LLMs:** Why RL became central to frontier AI again—**RLHF** vs. **RL with Verifiable Rewards (RLVR)** and **GRPO** (how reasoning models learn to search, verify, backtrack, and self-correct against math/code verifiers).

---

## 2. How Frontier AI Is Actually Made (End-to-End Pipeline)

Moving from training compact models from scratch to understanding how frontier labs build and serve modern AI systems:

- **Data & Scaling:** Web-scale data curation and deduplication, synthetic data flywheels, and empirical scaling laws (predicting large-run loss from small-run sweeps).
- **Large-Scale Training Mechanics:** Multi-node parallelism (**FSDP**, Tensor/Pipeline Parallelism), **Mixture-of-Experts (MoE)** routing, and large-scale training-stability engineering.
- **Inference-Time Compute & Agents:** Tool use, verifier-guided search / best-of-$N$, evaluation harnesses, and why frontier capability depends heavily on **test-time compute** alongside pretraining scale.

---

## 3. Bayesian AI — Research Territory for a Statistics Professor

Where a Bayesian statistician has a distinct advantage over pure CS/engineering labs—high-leverage, publishable intersections of modern statistical inference and foundation models:

- **Scalable Uncertainty in Foundation Models:** Last-layer & K-FAC **Laplace approximations**, **SWAG**, and **Bayesian LoRA**—obtaining calibrated epistemic uncertainty on LLMs and vision backbones without prohibitive VRAM or compute overhead.
- **Amortized Bayesian Inference with Transformers:** **Prior-Data Fitted Networks (PFNs / TabPFN)** and **In-Context Learning as implicit Bayesian inference** (training neural networks to approximate posterior predictive distributions in a single forward pass).
- **Diffusion & Flow Matching as Posterior Samplers:** Score- and flow-based models for **Bayesian inverse problems** and **Simulation-Based Inference (SBI)**—directly connecting MCMC/SMC methodology to modern generative transport.
- **Bayesian Decision Theory, Active Learning & RL:** **Thompson Sampling**, **Bayesian Experimental Design (BED)**, and epistemic-uncertainty-driven exploration & **safe/offline RL** (knowing when an AI agent should abstain, verify, or query new data).
- **Reliability & Uncertainty in LLMs:** Hallucination detection, selective abstention, and combining Bayesian posterior uncertainty with **distribution-free conformal guarantees** under distribution shift.

---

## Connection to the 50-Week Curriculum

Everything in Block 3 builds directly on core machinery already mastered during Weeks 1–50:

- **Weeks 22–26 (VAEs, Diffusion & Flow Matching)** $\rightarrow$ Amortized posterior sampling & SBI.
- **Weeks 31–36 (Transformers, LoRA, KV-cache & DPO)** $\rightarrow$ RLVR/GRPO, PFNs, Bayesian LoRA, and LLM reliability.
- **Week 44 (Deep Ensembles, Shift & Conformal Prediction)** $\rightarrow$ Combining Bayesian epistemic uncertainty with finite-sample conformal coverage.
