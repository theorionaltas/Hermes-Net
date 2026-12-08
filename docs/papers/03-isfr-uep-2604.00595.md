# 03. ISFR + SI-UEP: Proactive Importance-Ordered Semantic Feature Restructuring

- **Title**: *Toward Robust Semantic Communications: Proactive Importance-Ordered Restructuring for Enhanced Unequal Error Protection*
- **Authors**: Xunyang Zhan, Jie Cao, Xu Zhu (HIT Shenzhen), Nikolaos Pappas (Linköping Univ.), Zhijin Qin (Tsinghua Univ.), Shaohan Feng (Zhejiang Gongshang Univ.)
- **Source**: [arXiv:2604.00595v1](https://arxiv.org/abs/2604.00595) (`eess.SP`, Apr 2026)
- **Tags**: `Unequal Error Protection (UEP)`, `Nested Dropout`, `Feature Importance`, `Digital SemCom`, `Resource Allocation`

---

## 1. Problem & Motivation

Semantic features extracted by standard neural encoders exhibit relatively **uniform importance (UI)** across channels unless constrained during training. Prior Semantic Importance-Aware UEP (SI-UEP) works evaluate feature importance **passively post-training** (via Grad-CAM, gradients, or masking). Because importance is spread evenly across channels, even optimal UEP cannot concentrate scarce protection resources on a compact core—so harsh channels corrupt critical information indiscriminately.

The authors ask: *What if we proactively reshape the encoder during training to concentrate semantic utility into front-end channels, creating a steep descending importance hierarchy?*

---

## 2. Core Methodology

### Phase A — Offline Training: Importance-Ordered Semantic Feature Restructuring (ISFR)
Operates over a **digital SemCom** pipeline (CNN encoder → learnable soft-to-hard scalar quantizer $g_{\mathrm{q}}$ with $N_{\mathrm{b}}$ bits → bitstream $\mathbf{B}$ → channel → decoder):
1. **BSC with BER Matching Module**: Samples $N$ random bit-error rates from $\mathrm{Uniform}(0, \mathrm{BER}_{\max})$, sorts them in **ascending order**, and applies lower BER to front-end feature channels and higher BER to tail-end channels.
2. **Nested Dropout Module**: Uniformly samples truncation cutoff $n_{\mathrm{nd}} \sim \mathrm{Uniform}(\{1,\dots,N\})$ and zeroes all channels $> n_{\mathrm{nd}}$. Channel $i$ is retained with probability $(N+1-i)/N$, forcing leading channels to carry standalone core semantics and trailing channels to provide incremental refinement.
3. **Two-Stage Training**:
   - *Stage 1*: Analog transmission + Nested Dropout (establishes progressive coarse-to-fine feature ordering).
   - *Stage 2*: Adds learnable scalar quantization ($T = \min\{3\cdot\text{epoch}+1, 300\}$) + BER Matching Module.
4. **Static Offline Importance Priors**: Post-training, channel weights $w_j$ are computed once on the validation set via feature-wise masking ($w_1 > w_2 > \dots > w_N$, spanning **two orders of magnitude**!) and stored at the transmitter—requiring **zero real-time task-performance feedback** during inference.

### Phase B — Online Inference: OPHD Algorithm for Joint SI-UEP
Formulates a non-convex MINLP (P1) minimizing importance-weighted total semantic distortion (retained feature BER distortion + discarded tail truncation penalty $D_{\mathrm{T}}$):
$$J = \sum_{j=1}^{k} w_j \mu_j\!\left(p_j, m_j, \sum_{l=1}^{N}\beta_{j,l}\gamma_l\right) + \sum_{j=k+1}^{N} w_j D_{\mathrm{T}}$$
over truncation cutoff $k$, channel matching $\bm{\beta}$, QAM modulation order $\mathbf{m}\in\{2,4,6\}^k$, and power $\mathbf{p}$.

The **Ordered Prior-Assisted Hierarchical Decoupling (OPHD)** algorithm exploits $w_1 > \dots > w_N$ to cut complexity from exponential $\mathcal{O}(N(N_m+1)^N)$ to polynomial $\mathcal{O}(N^{N_m})$:
1. **Greedy Channel Matching** ($\mathcal{O}(N\log N)$): Map $j$-th most important feature to $j$-th highest-SNR subchannel.
2. **Ordered Truncation with Early Stopping**: Walk $k$ downward from $N$; stop immediately when $J_k$ begins rising (unimodal trade-off between truncation loss and resource concentration gain).
3. **Monotonicity-Driven Modulation Pruning**: Enforce $m_1 \le m_2 \le \dots \le m_k$ (stronger protection / lower QAM order on front-end features) near the rate lower bound.
4. **Convex Power Allocation**: Proves $\partial^2 \mathrm{erfc}(u\sqrt{vp})/\partial p^2 > 0$; solved via KKT + Newton + bisection in $\mathcal{O}(k)$.

---

## 3. Experimental Setup & Quantitative Findings

- **Datasets**: CIFAR-10 ($N=8$, $N_{\mathrm{b}}=2$, $\mathrm{BER}_{\max}=0.2$) and high-resolution DIV2K (2K test images).
- **Key Findings**:
  - **Superposition**: Channel #1 alone captures **> 80%** of full reconstruction performance.
  - **Importance Differentiation**: Spans **two orders of magnitude** across channels (vs. nearly flat weights across UI-M, UI-G, UI-GC, UI-EA, UI-EEP baselines).
  - **Adverse Channel Gains (CIFAR-10 at $\gamma_{\text{avg}} = -6\text{ dB}$)**:
    - PSNR improves by **24.7%–46.4%** across the 5 UI baselines;
    - SSIM improves by **> 32.7%**; LPIPS distortion drops by **> 22.7%**.
  - **Across 6 Adverse Regimes (low SNR, low power, high rate)**: Consistently **> 23%–25% PSNR gain** over the best baseline. At $\gamma_{\text{avg}}=-10\text{ dB}$, feature truncation needs only **41%** of subcarriers.
  - **DIV2K Generalization**: **> 20% robustness gain** at low SNR.
  - **Strategic Trade-off**: Sacrifices only **1.3% peak PSNR** under ideal high-SNR conditions in exchange for **> 23% robustness** under harsh channels.

---

## 4. Critical Assessment & Limitations

- **Physical-layer QAM/power coupling**: The online solver directly controls QAM orders and transmit power over orthogonal subchannels—assuming PHY access not directly available over generic IP/UDP links.
- **Static channel-order prior**: Importance weights are fixed per model rather than per-sample; highly dynamic multi-modal or MARL inputs could benefit from sample-adaptive gating on top of the ordered prefix.
- **Image reconstruction focus**: Evaluated on MSE/PSNR/SSIM/LPIPS; downstream discriminative or RL control tasks require plugging task-specific loss into $g_{\mathrm{t}}(\cdot)$ during offline importance calibration.

---

## 5. Systems & Protocol Takeaways (Directly Applicable to Overlay Networks!)

1. **Prefix-Ordered Tensors Make Overlay UEP Trivial**: Even over standard IP/UDP (without touching PHY QAM/power), if an agent trains its latent encoder with **Nested Dropout**, the first $k$ channels carry >80% of semantic value!
2. **Packet-Level FEC & Truncation Without Per-Packet Metadata Bloat**: A transport overlay can protect leading slices with stronger FEC (Reed-Solomon / RaptorQ) or retransmission while sending trailing slices best-effort—or cleanly **truncate trailing dimensions** when congestion hits—using a single monotonic cutoff index $k$.
3. **Minimal Peak Penalty for Massive Packet-Loss Resilience**: Trading ~1% ideal-case fidelity for >20% harsh-channel resilience is an ideal systems trade-off for real-world edge and wireless multi-agent links.
