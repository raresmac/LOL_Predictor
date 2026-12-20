# League of Legends Match Predictor

[![CI](https://github.com/raresmac/LOL_Predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/raresmac/LOL_Predictor/actions/workflows/ci.yml)

An object-oriented machine learning pipeline for predicting League of Legends competitive match outcomes from 5v5 champion drafts and strictly pre-match team/player strength signals, built on **Oracle's Elixir (2014–2026)** with **Glicko uncertainty ratings**, **league-tier priors**, **champion rework-era versioning**, **time-decayed counters/synergy**, **Factorization Machines**, and **leak-free chronological evaluation**.

---

## Installation

Requires **Python 3.10+**.

### Core dependencies only

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

*(Or install runtime dependencies directly with `pip install -r requirements.txt`.)*

### Full setup (all optional model backends + dev tools)

```powershell
pip install -e ".[all,dev]"
```

Optional extras can also be installed individually: `.[sklearn]`, `.[xgboost]`, `.[tensorflow]`, `.[dev]`.

### Obtaining Oracle's Elixir Data

1. Download the annual competitive match CSV files (2014–2026) from [Oracle's Elixir](https://oracleselixir.com/tools/downloads).
2. Place the downloaded `.csv` files directly inside `data/` (already gitignored).
3. `OraclesElixirLoader` streams all CSVs in `data/` automatically—no manual merging or conversion is required.

---

## Architecture

```text
LOL_Predictor/
├── lol_predictor/
│   ├── config.py          # Immutable dataclass configs (Fetch, Split, Training)
│   ├── domain.py          # Role, Side, MatchRecord, MatchDataset, DataQualityReport, metrics
│   ├── elo.py             # Leak-free PreMatchEloTracker (18 Glicko/objective/mastery/synergy features)
│   ├── encoding.py        # ChampionEncoder (strict vocab, HTML unescape) & FeatureExtractor (CSR)
│   ├── reworks.py         # ChampionReworkTracker (27 major VGUs/reworks), time weights & matchup shifts
│   ├── oracles_elixir.py  # Streaming OraclesElixirLoader (2014–2026 CSVs -> v2 MatchDataset)
│   ├── data_sources.py    # MatchDataSource ABC & LeaguepediaCargoClient (optional/fallback)
│   ├── storage.py         # DatasetRepository ABC, v2 JSON repo & validated LegacyTextDatasetLoader
│   ├── preprocessing.py   # DatasetPreprocessor (dedup, validation) & DatasetSplitter (stratified/temporal)
│   ├── evaluation.py      # Accuracy, Log-Loss, Brier Score, ROC-AUC, ECE & comparison tables
│   ├── pipeline.py        # TrainingPipeline & DatasetBuilderPipeline (DI orchestration)
│   ├── cli.py             # argparse CLI (`train`, `predict`, `analyze`, `inspect`, `build-dataset`)
│   └── models/
│       ├── base.py        # BaseMatchPredictor ABC (fit, predict_proba, predict_match, save/load)
│       ├── baselines.py   # MajorityClassPredictor & separately-regularized weighted L-BFGS-B LR
│       ├── fm_model.py    # Pure NumPy/SciPy FactorizationMachinePredictor (synergy & counters)
│       ├── sklearn_models.py # Optional MLPChampionPredictor (standardized pre-match + draft)
│       ├── xgboost_model.py  # Optional XGBoostPredictor (pre-match, draft, or combined + early stopping)
│       ├── ensemble.py       # Validation-tuned convex log-loss EnsemblePredictor
│       └── siamese_nn.py     # Optional SiameseEmbeddingPredictor (TensorFlow/Keras)
├── data/                  # Oracle's Elixir CSVs (gitignored)
├── tests/                 # unittest suite (29 tests)
├── main.py                # Thin CLI wrapper -> lol_predictor.cli.train_main()
├── build_dataset.py       # Thin CLI wrapper -> lol_predictor.cli.build_dataset_main()
├── pyproject.toml         # Package metadata, optional extras, ruff & pytest config
└── requirements.txt       # Core runtime dependencies
```

---

## 18 Strictly Pre-Match Features (`lol_predictor/elo.py`)

Every feature is emitted **chronologically before** updating any rating or counter (zero target leakage):

- **Team Glicko**: `team_glicko_diff`, `team_glicko_prob_logit`, `team_rd_diff` (with inactivity RD growth, soft season reset, and static league-tier initial priors for LCK/LPL/LEC/LCS/LCP/ERLs)
- **Player Glicko**: `player_glicko_mean_diff`, `player_glicko_min_diff` (weakest link), `player_glicko_max_diff` (star player)
- **Rolling Form & Early-Game / Objective Strength**: `team_recent_wr_diff`, `team_recent_gd15_diff`, `team_recent_xpd15_diff`, `team_recent_csd15_diff`, `team_recent_dpm_diff`, `team_recent_ft_diff`, `team_recent_fd_diff`
- **Context & History**: `team_exp_diff` (`log1p` games), `h2h_wr_diff`
- **Time-Decayed & Rework-Aware Draft Context**: `player_champ_wr_diff`, `lane_counter_diff`, `duo_synergy_diff` (`Top+Jng`, `Mid+Jng`, `Bot+Sup`)

---

## Usage

### Train, benchmark & save live prediction state

```powershell
python main.py train data/ --temporal --half-life-days 1095 --save-model models/best.pkl
```

Saves both `models/best.pkl` and `models/best.pkl.state.pkl` (latest Glicko ratings, player mastery, decayed counters, and champion encoder).

### Predict an upcoming 5v5 match

```powershell
python main.py predict --model models/best.pkl `
  --blue-team "T1" --red-team "Gen.G" `
  --blue-picks "Aatrox,Lee Sin,Azir,Varus,Nautilus" `
  --red-picks "K'Sante,Vi,Orianna,Jinx,Thresh" `
  --league LCK --date 2026-12-20
```

### Analyze champion reworks, matchup shifts & strongest picks

```powershell
python main.py analyze data/
```

### Inspect any dataset

```powershell
python main.py inspect data/
python main.py inspect withRole.txt
```

---

## Verified Benchmark (`data/`, 2014–2026, `--temporal --half-life-days 1095`)
`109,890` valid matches (`train=76,922` | `val=16,484` | `test=16,484`, 199 rework-era tokens, 18 pre-match features)

| Model | Accuracy | LogLoss | Brier | ROC-AUC | ECE | Δ LogLoss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ensemble (Val-Tuned Blend)** | 64.86% | **0.6179** | **0.2150** | **0.7110** | 0.0102 | **-0.0731** |
| **XGBoost (role_aware) + Pre-Match** | **65.06%** | 0.6184 | 0.2152 | 0.7106 | 0.0134 | -0.0726 |
| Logistic Regression (Role-Aware) + Pre-Match | 64.91% | 0.6186 | 0.2153 | 0.7103 | 0.0103 | -0.0724 |
| XGBoost (Pre-Match Only) | 64.64% | 0.6193 | 0.2157 | 0.7084 | 0.0111 | -0.0717 |
| Factorization Machine (role_aware) + Pre-Match | 64.75% | 0.6219 | 0.2166 | 0.7072 | 0.0198 | -0.0691 |
| Sklearn MLP (role_aware) + Pre-Match | 64.64% | 0.6268 | 0.2185 | 0.7032 | 0.0267 | -0.0642 |
| Logistic Regression (Role-Aware) | 54.04% | 0.6900 | 0.2484 | 0.5411 | 0.0144 | -0.0010 |
| Logistic Regression (Composition) | 53.51% | 0.6901 | 0.2485 | 0.5387 | 0.0180 | -0.0009 |
| Majority / Blue-Side Baseline | 53.33% | 0.6910 | 0.2489 | 0.5000 | **0.0035** | +0.0000 |

Ensemble weights (optimized strictly on `val`): `Factorization Machine + Pre-Match: 0.369`, `Logistic Regression + Pre-Match: 0.336`, `XGBoost (Pre-Match Only): 0.267`, `XGBoost (role_aware) + Pre-Match: 0.028`.

---

## Visualizations

Generated directly from the held-out chronological test split (`n=16,484`) and saved model (`models/best.pkl`):

### Reliability / Calibration Curve
![Reliability / Calibration Curve](docs/calibration_curve.png)

### Test-Set Log-Loss Comparison
![Model Log-Loss Comparison](docs/model_logloss_comparison.png)

### Pre-Match Feature Importance
![Pre-Match Feature Importance](docs/feature_importance.png)

---

## Running Tests

With dev extras installed (`pip install -e ".[dev]"`), matching `pyproject.toml`:

```powershell
pytest
ruff check .
```

Zero-dependency fallback (stdlib `unittest`):

```powershell
python -m unittest discover -s tests -v
```

---

## License

This project is licensed under the [MIT License](LICENSE).
