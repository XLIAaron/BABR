# BABR: Boundary-Adaptive Bellman Routing
[![Read the Paper on arXiv](https://img.shields.io/badge/Read_the_Paper-arXiv-007EC6?style=plastic)](https://arxiv.org/pdf/2612.02027)

Official implementation of **Trajectory-Cost Optimization for Multi-Stage LLM Routing with Finite-Sample Deployment Guarantees**, accepted to the Main Technical Track of **AAAI 2027**.

Xueyang Li, Naihao Xu, Gelei Xu, Ching-Hao Chiu, Kun Huang, Danny Z. Chen, and Yiyu Shi

## Overview

Boundary-Adaptive Bellman Routing (BABR) is a framework for minimizing expected trajectory cost in multi-stage large language model (LLM) routing, subject to explicit selective-risk and minimum-automation-coverage constraints.

After each model call, BABR decides whether to commit the current answer, invoke another model, or defer to a human. Rather than relying solely on the confidence of the current answer, it also considers whether a legal continuation is worth its expected downstream cost.

BABR combines:

- **Continuation-aware Bellman control** for cost-sensitive routing over fixed chains and skip-connected directed acyclic graphs (DAGs).
- **Boundary-adaptive policy generation** to construct a finite class of candidate routing policies.
- **Certificate-aware policy selection** to select the lowest-cost admissible candidate within the generated class.
- **Independent finite-sample certification** of selective risk and automation coverage under the sampling assumptions in the paper.

We evaluate BABR on MMLU and HotpotQA across both routing topologies and a range of deployment requirements.

## Release Status

This is the initial release of the core BABR implementation, based on the code supplement submitted with our AAAI-27 paper. It includes the routing algorithm, independent certification, dataset-specific backends, and preprocessing and cost-measurement scripts.

The full reproducibility package is forthcoming. It will include cached model outputs, prepared evaluation data (subject to applicable data and model terms), baseline implementations, additional experimental scripts, result aggregation, and detailed reproduction instructions. The current release is not yet a complete end-to-end reproduction package for all results in the paper.

## Repository Structure

```text
BABR/
├── babr/
│   ├── run_babr.py          # Experiment entry point
│   ├── dual_guided_core.py  # Boundary-adaptive generation and policy selection
│   ├── certify.py           # Clopper–Pearson certification
│   ├── rules.py             # Certificate-aware admission rules
│   ├── topo_split.py        # Fit, optimization, certification, and test splits
│   └── evaluate.py          # Evaluation utilities
├── backends/               # MMLU and HotpotQA feature, risk, DP, and topology modules
├── preprocess/
│   ├── mmlu/                # MMLU inference and cache preparation
│   ├── hotpotqa/            # HotpotQA inference and cache preparation
│   └── cost_ledger/         # Local-model and API cost measurement
└── README.md
```

## Running BABR

The core routing experiments operate on cached model outputs. The main Python dependencies can be installed with:

```bash
pip install numpy pandas scipy scikit-learn pyarrow
```

The preprocessing scripts require additional dependencies, including PyTorch, Transformers, and the OpenAI Python SDK, as well as access to the relevant models and datasets.

The experiment runner expects `canonical_mmlu.parquet` and/or `canonical_hotpotqa.parquet` in the directory specified by `BABR_DATA` (by default, `data/` at the repository root). These prepared files are not included in this initial release.

Once the corresponding data files are available, run the following commands from the repository root. Replace `/path/to/data` with the directory containing the prepared files.

**MMLU — skip-connected DAG**

```bash
BABR_DATA=/path/to/data OMP_NUM_THREADS=1 \
python babr/run_babr.py --dataset mmlu --topo T5_full_skip_DAG \
    --seeds $(seq 0 19)
```

**HotpotQA — skip-connected DAG**

```bash
BABR_DATA=/path/to/data HOTPOT_USE_LEVEL=0 OMP_NUM_THREADS=1 \
python babr/run_babr.py --dataset hpqa --topo T5_full_skip_DAG \
    --seeds $(seq 0 19)
```

**Important:** Set `HOTPOT_USE_LEVEL=0` to exclude the annotator-provided difficulty label, as in the experiments reported in the paper. The submission-version code enables this feature by default.

To evaluate the full fixed-chain topology, replace `T5_full_skip_DAG` with `T3_3B_14B_70B_GPT` in either command. The runner supports custom risk targets, coverage targets, human-deferral cost multipliers, and seeds; use `python babr/run_babr.py --help` for the available options.

The runner writes CSV results to `babr/`, including policy-selection and certification outcomes, trajectory cost, selective risk, and automation coverage on the held-out test split (when a candidate is selected). The examples above use the 20 split seeds in the paper; the current runner defaults to 10 if seeds are not specified.

## Citation

If you find BABR useful in your research, please cite our paper:

```bibtex
@misc{li2026trajectorycostoptimizationmultistagellm,
      title={Trajectory-Cost Optimization for Multi-Stage LLM Routing with Finite-Sample Deployment Guarantees}, 
      author={Xueyang Li and Naihao Xu and Gelei Xu and Ching-Hao Chiu and Kun Huang and Danny Z. Chen and Yiyu Shi},
      year={2026},
      eprint={2612.02027},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.02027}, 
}
```

## Contact

For questions or feedback, please open an issue in this repository.
