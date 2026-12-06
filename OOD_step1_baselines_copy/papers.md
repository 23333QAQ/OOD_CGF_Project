# OOD Detection — Phase 1 Reading List

These are **10 research papers/benchmark references** to begin the Survey (target: at least 20 papers overall). Read in the suggested order. Each entry has a stable paper or official venue link.

| Order | Year | Paper | Section / use | Link |
|---|---|---|---|---|
| 1 | 2017 | Hendrycks & Gimpel, *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks* | MSP: original confidence baseline | https://arxiv.org/abs/1610.02136 |
| 2 | 2020 | Liu et al., *Energy-based Out-of-distribution Detection* | Energy scoring; mathematical intuition | https://papers.neurips.cc/paper/2020/hash/f5496252609c43eb8a3d147ab9b9c006-Abstract.html |
| 3 | 2022 | Sun et al., *Out-of-Distribution Detection with Deep Nearest Neighbors* | kNN feature distance; project baseline | https://proceedings.mlr.press/v162/sun22d.html |
| 4 | 2018 | Liang et al., *Enhancing the Reliability of Out-of-distribution Image Detection in Neural Networks* | ODIN: confidence / input perturbation | https://arxiv.org/abs/1706.02690 |
| 5 | 2018 | Lee et al., *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks* | Feature-based Mahalanobis detector | https://papers.neurips.cc/paper_files/paper/2018/hash/abdeb6f575ac5c6676b747bca8d09cc2-Abstract.html |
| 6 | 2021 | Sun et al., *ReAct: Out-of-distribution Detection With Rectified Activations* | Activation handling; model-dependent confidence | https://proceedings.neurips.cc/paper/2021/hash/01894d6f048493d2cacde3c579c315a3-Abstract.html |
| 7 | 2022 | Wang et al., *ViM: Out-Of-Distribution with Virtual-logit Matching* | Prior art for feature-and-logit fusion | https://openaccess.thecvf.com/content/CVPR2022/html/Wang_ViM_Out-of-Distribution_With_Virtual-Logit_Matching_CVPR_2022_paper.html |
| 8 | 2024 | Zhang et al., *OpenOOD v1.5: Enhanced Benchmark for Out-of-Distribution Detection* | Dataset protocol, near/far OOD | https://arxiv.org/abs/2306.09301 |
| 9 | 2024 | *What If the Input Is Expanded in OOD Detection?* (CoVer) | Prior art for augmentation-based OOD scoring | https://proceedings.nips.cc/paper_files/paper/2024/hash/25cc3adf8c85f7c70989cb8a97a691a7-Abstract-Conference.html |
| 10 | 2024 | *Expecting the Unexpected: Towards Broad Out-Of-Distribution Detection* | Benchmark limitations: several kinds of shifts | https://proceedings.neurips.cc/paper_files/paper/2024/hash/ec80d18205e39d42a27192d5f3ddd688-Abstract-Datasets_and_Benchmarks_Track.html |

## Reading notes template for each paper

- Problem and assumptions (post-hoc detector? extra OOD training data?).
- Input representation and score equation.
- Whether a pretrained ID classifier is kept frozen.
- Datasets and split choices; Near-OOD vs Far-OOD.
- AUROC, FPR95, ID accuracy, test-time overhead.
- The paper's strongest result and a stated limitation.
- How it informs our Project; which baseline comparison is needed.

## Planned Survey narrative

1. Introduction and problem setting
2. Confidence- and logit-based scoring (MSP, ODIN, Energy)
3. Feature-space scoring (Mahalanobis, deep kNN)
4. Joint scores and test-time augmentation (ViM, CoVer)
5. Benchmarks, metrics and protocol pitfalls (OpenOOD)
6. Open challenges and future directions

This is an initial curated set, **not yet the required 20+ completed references**.
