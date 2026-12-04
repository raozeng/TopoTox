# TopoTox: Topology-Aware 3D Geometric Modeling for Peptide Toxicity Prediction

Official PyTorch implementation, curated datasets, homology-deconfounded splits, pretrained checkpoints (`.pth`), benchmark results, and analysis/figure scripts for:

> **TopoTox: Topology-Aware 3D Geometric Modeling for Peptide Toxicity Prediction**  
> Rongjie Liu<sup>1</sup>, Xinyi Ding<sup>1</sup>, Junyao Wu<sup>1</sup>, Fang Fang<sup>2</sup>, Yu Zhou<sup>1,*</sup>, Rao Zeng<sup>1,3,*</sup>  
> <sup>1</sup>School of Artificial Intelligence, Hainan Normal University, Haikou 571158, China  
> <sup>2</sup>School of Information Engineering, Hainan Vocational University of Science and Technology, Haikou 571126, China  
> <sup>3</sup>Key Laboratory of Data Science and Smart Education, Ministry of Education, Hainan Normal University, Haikou 571158, China  
> <sup>*</sup>Corresponding authors: `zhouyu@hainnu.edu.cn`, `rao.zeng@hainnu.edu.cn`

<p align="center">
  <img src="figures/fig1_model_architecture.png" alt="TopoTox Model Architecture" width="96%"/>
</p>

---

## Highlights

- **Linear $\mathcal{O}(L)$ Neural 3D Geometric Backbone (`2,091,197` trainable parameters)**: Pairs local evolutionary (`ESM2-650M`) and 5-atom $SE(3)$-invariant (`ESMFold` `[N, Cα, C, O, R]`) geometric encoders with residue-wise cross-modal SwiGLU gating, mitigating both dense $15\,\text{\AA}$ radius-graph oversmoothing and 1D shortcut leakage.
- **Four-Way Bijective 3D Functional-Surface Trajectories**: Serializes each peptide into bidirectional covalent ($\text{N}\to\text{C}$, $\text{C}\to\text{N}$) and greedy outward/inward 3D functional-surface anchor ($\text{Core}\to\text{Surface}$, $\text{Surface}\to\text{Core}$) trajectories with 16-D $SE(3)$-invariant step-transition descriptors.
- **Short-Peptide Horizon Calibration & $SO(3)$-Equivariant Side-Chain Moment Scan**: Calibrates zero-order hold (ZOH) discretization horizons to $\Delta_{\text{init}} \in [0.03, 0.35]$ with 3D jump-distance modulation while scanning 4-channel $SO(3)$-equivariant directional side-chain moment (learned amphipathic dipole) vectors to separate membrane-lytic amphipathic helices from benign poly-cationic analogues.
- **Exact Geometric Symmetries & Causal Interpretability**: Achieves FP32 $SE(3)$ rototranslation invariance ($|\Delta\ell_{\text{tox}}| = 1.49 \times 10^{-5}$), exact padding invariance ($4.77 \times 10^{-7}$), active D/L stereochemical chirality sensitivity ($0.1211$, unlike reflection-blind contact GNNs), $2.55\times$ higher batched throughput with $45.2\%$ lower peak VRAM than PeptiTox (`14.05 ms` / `139.3 MB`), and causally validated toxicophore attributions via ESMFold refolded in silico mutagenesis.

---

## Key Benchmark Summary

All reported metrics are 3-seed (`{42, 123, 2026}`) $\times$ 5-fold cross-validation means (or 15-model zero-retraining external ensembles) over identical peptides, features, and split indices, verified in [`results/locked_final_unified_facts.json`](results/locked_final_unified_facts.json) and [`results/tables/`](results/tables/).

| Benchmark | Split / Regime | TopoTox (`+Rank+Platt`) | TopoTox (`BCE-Only`) | PeptiTox | ToxMamba |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Benchmark I** | Stratified 5-Fold (`N = 3,864`) — MCC / AUROC | `0.8537` / **`0.9768`** | **`0.8556`** / `0.9767` | `0.8396` / `0.9724` | `0.8416` / `0.9758` |
| **Benchmark II** | Sequence-Identity-Deconfounded `<80%` ID — MCC / `0-Cys` MCC | **`0.8368`** / **`0.4894`** | `0.8354` / `0.4496` | `0.8237` / `0.4117` | `0.8291` / `0.4486` |
| **Benchmark III** | Strict Low-Identity `<50%` ID — MCC / AUROC / Poly-Cat MCC | `0.7508` / `0.9365` / `0.4361` | **`0.7607`** / **`0.9388`** / **`0.4757`** | `0.7451` / `0.9283` / `0.4361` | `0.7508` / `0.9329` / `0.3885` |
| **External Test Set A** | ToxinPred 3.0 External (`N = 1,557`) — AUROC / `<40%` AUROC | `0.7842` / `0.6790` | `0.8016` / `0.7004` | `0.7980` / `0.7091` | `0.7973` / `0.6944` |
| **External Test Set B** | UniProt 2021–2026 Temporal (`N = 303`) — AUROC / `<40%` AUROC / `≥3-Cys` MCC | `0.8436` / `0.6802` / `0.5871` | **`0.8518`** / **`0.7042`** / **`0.6394`** | `0.8499` / `0.6880` / `0.5887` | `0.8511` / `0.6905` / `0.5427` |

> **Operational Deployment Rule:** Use **`TopoTox (BCE-Only)`** as the default general-purpose and out-of-distribution configuration (strict `<50%` low-identity and external/temporal screening where class prevalence may shift); use **`TopoTox (+Rank+Platt)`** as an optional in-distribution extension prioritizing tight probability calibration (`ECE = 0.0268–0.0326`) and enhanced cysteine-free linear sensitivity. Complete 12-model comparisons (including canonical `GCN`, `GAT`, `GraphSAGE`, `ChebConv`, `StrucToxNet`, `ToxinPred 3.0 ET`, `ToxIBTL`, `ToxMSRC`, and `CAPTP`) are provided in [`results/tables/`](results/tables/).

---

## Repository Structure

```text
TopoTox/
├── model.py                       # TopoTox (2,091,197 parameters), 11 ablations, and 10 neural baselines
├── prepare_data.py                # Sequence/physicochemical featurizer & ESM2-650M + ESMFold 5-atom hydration
├── dataset.py                     # Variable-length peptide PyTorch Dataset and batch collation
├── train.py                       # Training engine (BCE, cysteine/length-matched margin ranking, inner-val L2-Platt, ToxinPred3_ET)
├── test.py                        # Paired t/Wilcoxon tests, ROC/PR/ECE curves, strata, SE(3)/chirality & efficiency profiling
├── run.py                         # End-to-end benchmark, ablation, external evaluation, and mutagenesis runner
├── run_all.sh                     # Helper script for background training, status checks, packaging, and dry-run tests
├── predict.py                     # Standalone inference & per-residue toxicophore attribution CLI using pretrained `.pth`
├── scripts/
│   ├── curate_supplement_data.py  # Low-identity (<50% ID) clustering and external test set curation
│   ├── generate_all_figures.py    # Generate Figures 1–7, TOC graphic, and LaTeX tables
│   ├── generate_supplement_figures.py # Generate Figures 8–9
│   ├── plot_style.py              # Shared Matplotlib palette and styling utilities
│   └── render_pymol_cases.py      # Headless PyMOL 3D ribbon, surface & disulfide toxicophore renderer
├── data/
│   ├── raw/                       # Raw CSVs, AAindex1, <80% & <50% split JSONs, external test sets, and feature hashes
│   └── processed/                 # Preprocessed tensors (`peptitox_3864.pt`, `splits_peptitox.json`, `dataset_manifest.json`)
├── checkpoints/                   # Verified strict=True pretrained TopoTox `.pth` checkpoints (all files <= 40.1 MB)
│   ├── CHECKPOINTS_MANIFEST.json  # SHA-256 hashes, seeds, fold counts & CV MCC for every checkpoint
│   ├── best_peptitox_5fold.pth    # 5-fold ensemble (Stratified 5-Fold, seed 42, CV MCC = 0.8578)
│   ├── best_peptitox_edit80.pth   # 5-fold ensemble (Sequence-Identity-Deconfounded <80%, seed 2026, CV MCC = 0.8431)
│   ├── best_peptitox_edit50.pth   # 5-fold ensemble (Strict Low-Identity <50%, seed 123, CV MCC = 0.7581)
│   └── per_seed/                  # All 9 per-seed best-fold checkpoints (3 benchmarks x 3 seeds {42, 123, 2026})
├── results/
│   ├── locked_final_unified_facts.json # Aggregated benchmark results JSON backing manuscript tables and figures
│   ├── locked_supplement_facts.json    # Low-identity, external test set, and mutagenesis results JSON
│   ├── metrics/                   # Curves, efficiency, mechanistic diagnostics, refolded mutagenesis & external summaries
│   ├── tables/                    # Manuscript CSV tables (Tables 1–5)
│   └── pymol_sessions/            # 40 3D PDB structures (case studies + 37 ESMFold refolded mutants) & 4 PyMOL `.pse` sessions
└── figures/                       # Model architecture diagram (`fig1_model_architecture.png`)
```

---

## Installation

Python 3.10+ and PyTorch 2.0+ (CUDA recommended for full training and on-the-fly ESMFold structure prediction) are required:

```bash
git clone https://github.com/raozeng/TopoTox.git
cd TopoTox
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## Quick Start

### 1. Predict Peptide Toxicity & Toxicophore Attributions with Pretrained Checkpoints

Run immediate inference using the bundled 5-fold ensemble `.pth` checkpoints (`checkpoints/best_peptitox_5fold.pth`, `best_peptitox_edit80.pth`, or `best_peptitox_edit50.pth`):

```bash
# End-to-end ESM2-650M + ESMFold 5-atom extraction + 5-fold TopoTox ensemble prediction (GPU recommended)
python3 predict.py \
  --sequence KIKWLKAMKSIAKFIAKKQMKKHLGGE MRAKWRKKRVRRLKRKRRKVRARSK AACKAACKKGAKLILKAAAPLASQVCGPACNAALA \
  --checkpoint checkpoints/best_peptitox_5fold.pth

# Fast offline CPU/MPS verification (uses ideal L-peptide coordinates without downloading HF weights)
python3 predict.py \
  --sequence KIKWLKAMKSIAKFIAKKQMKKHLGGE \
  --checkpoint checkpoints/best_peptitox_5fold.pth \
  --demo-synthetic
```

### 2. Local Dry-Run Verification (No GPU Required)

Verify the entire end-to-end preprocessing, training, ablation, evaluation, and packaging pipeline in an isolated temporary directory (`./data_dry_run` and `./results_dry_run`; never modifies `./data/processed` or `./results`):

```bash
bash run_all.sh dry-run
```

### 3. Full End-to-End GPU Reproduction

> **Note on ESM2-650M & ESMFold Feature Hydration:** To keep every file in this GitHub repository below 50 MB without requiring Git LFS, `data/processed/peptitox_3864.pt` (`42.4 MB`) stores all untruncated sequence, physicochemical, BLOSUM62, AAindex1, FEGS tensors, and exact 5-fold Stratified / `<80%` / `<50%` splits. On first `--mode full` run on a GPU machine, `prepare_data.py` automatically extracts `facebook/esm2_t33_650M_UR50D` (layer 33) embeddings and `facebook/esmfold_v1` 5-atom coordinates (or reuses an existing feature folder via `PEPTI_DATA_ROOT=/path/to/Data`) and validates hashes against `data/raw/feature_hashes.json`.

```bash
# 1. Hydrate ESM2-650M + ESMFold features (runs once and caches to data/processed/peptitox_esm_3d_hydrated.pt)
python3 prepare_data.py --mode full

# 2. Launch complete 6-stage benchmark suite in background (100 epochs, 3 seeds x 5 folds, all 12 models,
#    11 ablations, symmetric training-protocol controls, dual external blind evaluation & ESMFold refolded mutagenesis)
bash run_all.sh start

# 3. Monitor progress or live logs
bash run_all.sh status
bash run_all.sh logs
```

### 4. Reproduce Manuscript Figures

```bash
python3 scripts/generate_all_figures.py
python3 scripts/generate_supplement_figures.py
```

---

## Pretrained Checkpoints (`.pth`)

Every checkpoint in [`checkpoints/`](checkpoints/) is verified to load with `strict=True` into `build_model("TopoTox", "full_model")` (`2,091,197` trainable parameters). See [`checkpoints/CHECKPOINTS_MANIFEST.json`](checkpoints/CHECKPOINTS_MANIFEST.json) for complete SHA-256 digests.

| Checkpoint File | Benchmark Split | Seed | Stored Weights | CV Mean MCC | Size |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `checkpoints/best_peptitox_5fold.pth` | Stratified 5-Fold (`peptitox_5fold`) | 42 | All 5 outer folds + best fold | `0.8578` | 40.1 MB |
| `checkpoints/best_peptitox_edit80.pth` | Sequence-Identity-Deconfounded `<80%` ID (`peptitox_edit80`) | 2026 | All 5 outer folds + best fold | `0.8431` | 40.1 MB |
| `checkpoints/best_peptitox_edit50.pth` | Strict Low-Identity `<50%` ID (`peptitox_edit50`) | 123 | All 5 outer folds + best fold | `0.7581` | 40.1 MB |
| `checkpoints/per_seed/best_<split>__full_model__seed{42,123,2026}.pth` | All 3 CV benchmarks (9 files) | 42 / 123 / 2026 | Best fold per seed | Matches Table 1–2 | 8.0 MB each |

---

## Contact

For questions, bug reports, or collaboration inquiries, please contact the corresponding authors:

- **Yu Zhou**: `zhouyu@hainnu.edu.cn` (School of Artificial Intelligence, Hainan Normal University)
- **Rao Zeng**: `rao.zeng@hainnu.edu.cn` (School of Artificial Intelligence & Key Laboratory of Data Science and Smart Education, Ministry of Education, Hainan Normal University)

## License

This project is released under the [MIT License](LICENSE).
