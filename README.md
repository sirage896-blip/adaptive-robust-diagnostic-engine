# Adaptive Robust Diagnostic Engine

**Closing the Finite-Sample Robustness Gap: An Adaptive Diagnostic Engine for Simultaneous Leverage and Heteroscedasticity in Linear Regression**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

> **Thesis:** Master of Science in Statistics and Data Science  
> **Author:** Muhammed Kandeh (Matriculation: 22613547)  
> **Supervisor:** Dr. I. A. Baba  
> **Institution:** University of The Gambia, School of Arts and Science, Department of Mathematics  
> **Year:** 2027

---

## Abstract

Classical estimators exhibit severe failure modes under the simultaneous occurrence of high-leverage outliers and nonconstant error variance in linear regression. While existing high-breakdown methods achieve a 50% asymptotic breakdown point, they suffer from a critical **"finite-sample gap"** wherein practical robustness collapses under heavy contamination (>15%) due to fixed numerical floors in the weighting scheme.

This repository implements the **Adaptive Robust Diagnostic Engine**, a unified four-stage pipeline that resolves this tension through a theoretically grounded, data-adaptive weight-floor selector. The engine extends practical robustness from 15% to over 35% contamination without sacrificing computational stability, and demonstrates superior performance over MM-estimation under combined heteroscedasticity and leverage contamination.

---

## Features

The engine operates through four sequential stages:

### Stage 1: Robust Leverage Detection (Fast-MCD)
- **Fast Minimum Covariance Determinant (Fast-MCD)** algorithm with Concentration Steps (C-steps)
- **Adaptive weight-floor selector** `δ*(X, n, p)` that optimizes the finite-sample bias-variance trade-off
- Closed-form selector based on the eigenstructure of the robust scatter matrix:
  ```
  δ* = clip( (p/n) · (λ_min / λ_max), [10⁻⁴, 0.10] )
  ```
- Derivation of the exact finite-sample breakdown function `ε*_n(δ)`

### Stage 2: Robust Estimation (WLAD)
- **Weighted Least Absolute Deviation (WLAD)** estimation via interior-point Linear Programming
- Simultaneous resistance to horizontal (leverage) and vertical outliers
- Theoretical breakdown point up to ~50% with adaptive weighting
- Robust scale standardization using Median Absolute Deviation (MAD)

### Stage 3: LOWESS-Optimized Bootstrap Envelope Plot (LBEP)
- Novel diagnostic visualization framework for L1 regression residuals
- Bootstrap percentile envelopes with **LOWESS smoothing** (`frac = 0.3`) to neutralize the "sparsity-induced sawtooth phenomenon"
- Data-driven outlier delineation without subjective thresholds

### Stage 4: BCa Residual Bootstrap Inference
- **Bias-Corrected and Accelerated (BCa)** bootstrap confidence intervals
- Valid inference under L1 sparsity where HCCM (HC4/HC5) estimators fail
- Near-nominal coverage (89%–96%) under combined contamination and heteroscedasticity

---

## Installation

### Requirements
- Python 3.10+
- NumPy
- SciPy
- scikit-learn
- statsmodels
- matplotlib
- pandas

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd adaptive-robust-diagnostic-engine

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Repository Structure

```
adaptive-robust-diagnostic-engine/
├── README.md                 # This file
├── requirements.txt          # Exact package versions for reproducibility
├── LICENSE                   # License file
│
├── mcd_core.py               # Fast-MCD and deterministic MCD implementations
│   ├── FastMCD class with C-step optimization
│   ├── Deterministic MCD with six initialization strategies
│   └── Tikhonov regularization for near-singular matrices
│
├── adaptive_weights.py       # Adaptive weight-floor selection
│   ├── MCD eigenratio computation
│   └── Closed-form δ* selector (Equation 3.12)
│
├── wlad_solver.py            # WLAD estimation via interior-point LP
│   ├── Warm-starting with OLS estimates
│   └── Convergence diagnostics and non-uniqueness handling
│
├── diagnostics.py            # LBEP visualization and outlier diagnostics
│   ├── Bootstrap percentile envelope computation
│   ├── LOWESS smoothing via statsmodels
│   └── LBEP rendering with matplotlib
│
├── bca_bootstrap.py          # BCa confidence interval construction
│   ├── Residual bootstrap with centered residuals
│   └── Jackknife acceleration factor computation
│
├── engine.py                 # Unified pipeline orchestration
│   ├── Sequential execution of Stages 1-4
│   ├── Progress logging and error handling
│   └── Export of results (estimates, diagnostics, intervals)
│
├── notebooks/                # Jupyter notebooks
│   ├── reproduce_figures.ipynb   # Reproduce all figures from the thesis
│   ├── reproduce_tables.ipynb    # Reproduce all simulation tables
│   ├── chapter5_validation.ipynb # Simulation studies (Chapter 5)
│   └── chapter6_application.ipynb # Gambian educational data (Chapter 6)
│
├── data/
│   ├── gambia_education/     # Anonymized Gambian educational dataset
│   │   └── student_performance_2019_2020.csv
│   ├── benchmarks/
│   │   ├── hbk_data.csv      # Hawkins-Bradu-Kass dataset
│   │   └── brownlee_data.csv # Brownlee Stack Loss dataset
│   └── preprocessing/        # Data preprocessing scripts
│
└── tests/                    # Unit tests and validation scripts
    ├── test_mcd.py
    ├── test_wlad.py
    └── test_bca.py
```

---

## Quick Start

### Basic Usage

```python
from engine import AdaptiveRobustDiagnosticEngine
import pandas as pd
import numpy as np

# Load your data
data = pd.read_csv('data/gambia_education/student_performance_2019_2020.csv')
X = data[['STR', 'PQT', 'SII', 'PSM']].values
y = data['performance_index'].values

# Initialize and run the engine
engine = AdaptiveRobustDiagnosticEngine(
    coverage=0.5,           # Fast-MCD coverage parameter (h ≈ 0.5n)
    alpha=0.05,             # Significance level
    n_bootstrap=1000,       # BCa bootstrap replications
    lowess_frac=0.3,        # LOWESS span parameter
    random_state=42         # For reproducibility
)

# Fit the complete pipeline
results = engine.fit(X, y)

# Access results
print("WLAD Coefficients:", results['coefficients'])
print("BCa 95% CI:", results['confidence_intervals'])
print("Outlier Flags:", results['outlier_indices'])
print("Adaptive δ*:", results['adaptive_delta'])

# Generate LBEP diagnostic plot
engine.plot_lbep(save_path='lbep_diagnostic.png')
```

### Running Benchmark Validation

```python
# Hawkins-Bradu-Kass (HBK) validation
from benchmarks import load_hbk, validate_hbk

X_hbk, y_hbk, true_outliers = load_hbk()
results = validate_hbk(X_hbk, y_hbk)
print(f"True Positive Rate: {results['tpr']:.3f}")
print(f"False Positive Rate: {results['fpr']:.3f}")
```

---

## Datasets

### Gambian Educational Data (Primary Application)
- **Source:** Ministry of Basic and Secondary Education (MoBSE), The Gambia
- **Academic Year:** 2019–2020
- **Sample Size:** n = 482 schools across 6 regions (Banjul, Kanifing, Brikama, Mansakonko, Kerewan, Basse)
- **Response:** Average school performance index (standardized composite score, 0–100)
- **Predictors:**
  - Student-Teacher Ratio (STR)
  - Percentage of Qualified Teachers (PQT)
  - School Infrastructure Index (SII)
  - Percentage of Students receiving Free Meals (PSM)
  - Regional dummy variables (5 categories, Basse as reference)

### Benchmark Datasets
1. **Hawkins-Bradu-Kass (HBK):** 75 observations, 3 predictors, 10 known high-leverage outliers
2. **Brownlee Stack Loss:** 21 observations, 3 predictors, 4 known outliers

---

## Reproducibility

All Monte Carlo experiments use **fixed random seeds** to ensure exact reproducibility of results.

### Reproducing Thesis Results

```bash
# Reproduce all figures and tables
jupyter notebook notebooks/reproduce_figures.ipynb
jupyter notebook notebooks/reproduce_tables.ipynb

# Run simulation studies (Chapter 5)
python -m scripts.run_simulations --design all --replications 1000

# Run benchmark validation (Chapter 6)
python -m scripts.run_benchmarks --dataset hbk
python -m scripts.run_benchmarks --dataset brownlee
python -m scripts.run_benchmarks --dataset gambia
```

### Computational Requirements
- **Standard laptop:** ~45 minutes for full pipeline (n=500, p=8, B=1000)
- **6-core processor with parallelization:** ~8 minutes
- **Memory:** Bootstrap matrices stored as 32-bit floats; chunked processing supported for n > 2000

---

## Key Results

| Metric | OLS-Classical | HC4-OLS | WLAD-Adaptive-BCa |
|--------|--------------|---------|-------------------|
| Coverage (Clean, Homoscedastic) | 0.949 | 0.948 | 0.942 |
| Coverage (Combined Contamination) | 0.298 | 1.000 | 0.925 |
| Type I Error (Combined) | 0.782 | 0.781 | 0.056 |
| Practical Breakdown Point | ~0% | ~0% | **~35%** |

*See Chapter 5 (Simulation Studies) and Chapter 6 (Applications) for full details.*

---

## Citation

If you use this code in your research, please cite:

```bibtex
@mastersthesis{kandeh2027adaptive,
  title={Closing the Finite-Sample Robustness Gap: An Adaptive Diagnostic Engine for Simultaneous Leverage and Heteroscedasticity in Linear Regression},
  author={Kandeh, Muhammed},
  school={University of The Gambia, Department of Mathematics},
  year={2027},
  type={Master of Science in Statistics and Data Science},
  supervisor={Dr. I. A. Baba}
}
```

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## Acknowledgements

- **Supervisor:** Dr. I. A. Baba for guidance, expertise, and patience
- **Institution:** University of The Gambia, Department of Mathematics
- **Data Providers:** Ministry of Basic and Secondary Education (MoBSE) of The Gambia
- **Funding/Resources:** World Bank and UNESCO comprehensive international education datasets

---

## Contact

For questions about the methodology or implementation:

- **Author:** Muhammed Kandeh
- **Institution:** University of The Gambia, School of Arts and Science, Department of Mathematics
- **Matriculation:** 22613547

For issues with the code, please open a GitHub issue in this repository.

---

## Future Work

- Extension to generalized linear models (logistic, Poisson)
- High-dimensional settings via Penalized WLAD (PWLAD) for p > n
- Spatial robustness via geographically weighted regression
- Automated LOWESS bandwidth selection via cross-validation
- Integration with multiple imputation for missing covariates
- Wild bootstrap and pairs bootstrap extensions
