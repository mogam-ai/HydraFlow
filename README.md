# HydraFlow

Code for **“HydraFlow: A Controlled Comparison of Guidance Mechanisms for
5′UTR Design,”** presented at the NeurIPS 2026 workshop *AI for Drug Discovery:
Bridging the Translation Gap*.

📄 **Paper:** [arXiv:2612.03343](https://arxiv.org/abs/2612.03343)


## Repository layout

```text
.
├── src/hydraflow/       Shared library for flow matching, denoisers, guidance,
│                        predictors, and training configuration
└── experiments/
    ├── toy_moons/       Discrete two-moons benchmark with a tractable oracle
    └── MPRA/            Conditional generation and evaluation on 50 nt UTRs
```

The figure and table scripts live alongside the experiment code they use:
`experiments/MPRA/plot_*.py`, `experiments/toy_moons/draw_*.py`, and
`experiments/toy_moons/plot_training_curves.py`.

## Installation

The setup below was tested with Python 3.10, CUDA 12.1, PyTorch 2.5.1, and
Linux x86_64.

```bash
conda create -n hydraflow python=3.10 -y
conda activate hydraflow
bash install.sh
```

`install.sh` installs the dependencies in this order:

1. PyTorch 2.5.1 with CUDA 12.1 and Transformers 4.57.6.
2. The `mamba_ssm` and `causal_conv1d` wheels.
3. HydraRNA's bundled [fairseq fork](https://github.com/GuipengLi/HydraRNA),
   which provides the `masked_lm_span` task missing from upstream fairseq.
4. `flash-attn` and `fused_dense_lib`.
5. This package in editable mode (`pip install -e .`).

The install order matters because the CUDA extensions must be built or installed
against the pinned PyTorch version. HydraRNA and FlashAttention are cloned into
`./build`; set `BUILD_DIR` to use another location. On other CUDA, PyTorch, or
Python versions, update the wheel URLs in `install.sh` to match the versions you
intend to use.

## Environment variables

The scripts in `experiments/MPRA/` use environment variables for data paths,
outputs, and execution settings:

| Variable | Purpose | Default |
| --- | --- | --- |
| `HYDRAFLOW_DATA_ROOT` | Directory containing the training CSV and HydraRNA weights and dictionary. The expected HydraRNA paths are `HydraRNA/weights/...` and `HydraRNA/dict/`. | `./data` |
| `HYDRAFLOW_OUTPUT_ROOT` | Root directory for run outputs, checkpoints, and logs. | `./runs` |
| `HYDRAFLOW_SRC_DIR` | Path to this repository's `src/`, used by the `train_*.sh` scripts so Python can import `hydraflow`. | Required by `train_*.sh` |
| `HYDRAFLOW_EXPERIMENT_DIR` | Path to `experiments/MPRA/`, used by `run_generate.sh`, `score_pools_5fold.sh`, and `train_predictor_5fold.sh`. | Required by these scripts |
| `PYTHON_BIN` | Python interpreter used by `run_generate.sh`. | `python` |
| `HYDRAFLOW_GPUS` | Space-separated GPU indices used by `run_generate.sh`. | `0` |

The dataclasses in `src/hydraflow/config.py` and
`src/hydraflow/guidance_config.py` also read their default data and output paths
from `HYDRAFLOW_DATA_ROOT` and `HYDRAFLOW_OUTPUT_ROOT`. Explicit command-line
paths override those defaults.

## Reproducing the toy experiment

### Fetch the upstream modules

The toy benchmark reuses three modules from
[Discrete-Guidance-Matching](https://github.com/WanZhengyan/Discrete-Guidance-Matching)
(Wan et al.). They are not redistributed here because they are partly
CC BY-NC 4.0 upstream. Fetch them before running scripts in
`experiments/toy_moons/`:

```bash
cd experiments/toy_moons
./fetch_upstream.sh
```

The script downloads `discrete_solver.py`, `model_toy.py`, and `utils.py` from a
pinned commit, verifies their checksums, and saves upstream's LICENSE alongside
as `UPSTREAM_LICENSE`.

### Train and analyze

Use `run_train.py` and `sweep_toy.py` to train the base model and guidance
heads, then sweep guidance strength. The training scripts are
`train_base.py`, `train_cond.py`, `train_posterior.py`, and `train_rate.py`.
Use `draw_toy.py` and `oracle_posterior_analysis.py` to generate the comparison
figures and oracle analysis. `draw_data.py` creates the dataset figure, while
`plot_training_curves.py` combines the loss histories written to `figs/` by the
training scripts.

## Reproducing the MPRA experiment

### Download the model weights and data

Training the flow-matching backbones requires the pretrained
`HydraRNA_model.pt` checkpoint. Download it from the official
[HydraRNA model release on Zenodo](https://zenodo.org/records/20481998) and
place it at:

```text
$HYDRAFLOW_DATA_ROOT/HydraRNA/weights/HydraRNA_model.pt
```

The training and generation scripts also need HydraRNA's token dictionary.
Use the `dict/` directory from the
[HydraRNA repository](https://github.com/GuipengLi/HydraRNA) and place it at
`$HYDRAFLOW_DATA_ROOT/HydraRNA/dict/`. The model checkpoint and dictionary are
separate files; both are required.

The MPRA sequences and measured MRL values are available through NCBI GEO's
[GSE114002 series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE114002).
For the paper's 50 nt library, use the processed
[GSM3130435 sample](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3130435)
(`egfp_unmod_1`). The GEO sample page links to its processed CSV. Following the
original [paper's preprocessing](https://pmc.ncbi.nlm.nih.gov/articles/PMC7100133/),
select the 280,000 sequences with the highest total read counts before annotation.
From `experiments/MPRA/`, run:

```bash
mkdir -p "${HYDRAFLOW_OUTPUT_ROOT:-./runs}/MPRA/data"
python annotate.py \
  --in-tsv /path/to/prepared_50nt.tsv \
  --out-csv "${HYDRAFLOW_OUTPUT_ROOT:-./runs}/MPRA/data/annotated.csv"
```

The annotation script computes MFE and the joint target.

The external five-fold predictor uses a separate variable-length library. Its
processed data are available as the
[GSM4084997 sample](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4084997)
in the same GEO series. Place the prepared file at
`$HYDRAFLOW_DATA_ROOT/polysome/polysome_vl.csv` with sequence and MRL columns
named `utr` and `rl`, respectively.

### Run the experiment

Run the steps below from `experiments/MPRA/`:

1. Run `annotate.py` to add ViennaRNA minimum-free-energy (MFE) values and the
   joint binary target to the raw MPRA sequences. This produces
   `annotated.csv`.
2. Train the unconditional flow-matching backbone with `train_uncond.sh`.
3. Train the classifier-free-guidance-conditioned backbone with
   `train_cond.sh`.
4. Train guidance heads on the unconditional backbone with
   `train_rate_guidance.sh` and `train_posterior_guidance_finetune.sh`.
5. Train the BiGRU oracle predictor with `train_gru_predictor.sh`.
6. Generate sequences for each method with `generate.py`, usually through
   `run_generate.sh`. For example, `HYDRAFLOW_GPUS="0 1 2" ./run_generate.sh`
   runs all 17 pools and skips pools that are already complete.
7. Compute the evaluation metrics with `compute_nw1_sweep.py`,
   `compute_pass_yield.py`, `compute_diversity.py`, `compute_uaug.py`,
   `compute_swd_pairs.py`, and `kozak_experiment.py`.
8. Run the relevant `plot_*.py` scripts to produce the paper figures.

`train_predictor_5fold.py` trains internal and external five-fold BiGRU
ensembles. The external ensemble uses a separate polysome library.
`score_pools_5fold.py` re-scores every pool with these ensembles. Together,
these scripts support the held-out predictor figure and the five-fold yield
table in the paper.

## Citation

```bibtex
@misc{hydraflow2026,
  title         = {HydraFlow: A Controlled Comparison of Guidance Mechanisms for 5'UTR Design},
  author        = {Lee, Jae-Won and Lee, Sang-Heon and Choi, Seungjin and Shin, Hyunjin},
  year          = {2026},
  eprint        = {2612.03343},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.QM},
  url           = {https://arxiv.org/abs/2612.03343},
  note          = {NeurIPS 2026 Workshop on AI for Drug Discovery: Bridging the Translation Gap}
}
```

## License

This code is released under the MIT License; see `LICENSE`.

`src/hydraflow/hydraRNA/` contains a modified, vendored copy of
[HydraRNA](https://github.com/GuipengLi/HydraRNA), also released under the MIT
License (Copyright © 2025 GPL). See `src/hydraflow/hydraRNA/LICENSE` and the
modification list at the top of `src/hydraflow/hydraRNA/__init__.py`. The
pretrained weights are distributed separately; the
[Zenodo model record](https://zenodo.org/records/20481998) lists the MIT
License for the release. Follow the record's terms when using the weights.

The toy experiment also uses code from
[Discrete-Guidance-Matching](https://github.com/WanZhengyan/Discrete-Guidance-Matching),
mostly MIT but partly CC BY-NC 4.0; those modules are fetched at setup time
rather than redistributed. The required Meta
[flow_matching](https://github.com/facebookresearch/flow_matching) dependency is
CC BY-NC 4.0.

`install.sh` clones mamba-ssm, FlashAttention, and the HydraRNA fairseq fork at
install time. These projects remain under their respective licenses and are
not redistributed here.
