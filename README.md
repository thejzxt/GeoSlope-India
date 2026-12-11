# GeoSlope India — National Landslide Susceptibility Assessment Using Machine Learning

**GeoSlope India** is a machine learning and geospatial analytics project for national-scale landslide susceptibility assessment across India at **1 km spatial resolution** (`EPSG:3857`). It combines a historical landslide inventory from the **Geological Survey of India (GSI)**, sampled background locations, **14 environmental predictor variables**, **50 km spatial block** partitioning and cross-validation, three supervised machine learning classifiers (**Decision Tree**, **Random Forest**, and **Support Vector Machine**), and an interactive **Streamlit** dashboard (`app.py`).

> [!IMPORTANT]
> **Interpretation & Disclaimer**
> - **Class 1** represents locations recorded in the selected **GSI historical landslide inventory**.
> - **Class 0** represents **sampled background locations** without a nearby inventory record; it does **not** represent confirmed or verified landslide-free locations.
> - Susceptibility values (`0` to `1`) and derived classes (`Very Low` to `Very High`) are **relative model outputs**, **not** calibrated probabilities of future landslides, official hazard classifications, or real-time early warnings.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Dataset Description and Data Sources](#dataset-description-and-data-sources)
- [Environmental Input Features (14 Predictors)](#environmental-input-features-14-predictors)
- [Data Preprocessing Workflow](#data-preprocessing-workflow)
- [Spatial Validation Methodology](#spatial-validation-methodology)
- [Machine Learning Algorithms](#machine-learning-algorithms)
- [Model Evaluation Metrics & Experimental Results](#model-evaluation-metrics--experimental-results)
- [Why Random Forest Was Selected](#why-random-forest-was-selected)
- [Dashboard Features](#dashboard-features)
- [Project Directory Structure](#project-directory-structure)
- [Installation & Running the Application](#installation--running-the-application)
- [Handling Large GeoTIFF Rasters](#handling-large-geotiff-rasters)
- [Limitations and Future Scope](#limitations-and-future-scope)

---

## Problem Statement

Landslides pose recurring hazards across India's mountainous and hilly terrain, yet national-scale susceptibility modeling faces two major methodological challenges:

1. **Spatial autocorrelation leakage**: Standard random train/test splits place neighboring pixels into both training and test sets, artificially inflating evaluation metrics.
2. **Presence-background inventory semantics**: Historical inventories record observed landslide events, while unrecorded areas cannot automatically be assumed to be hazard-free. Additionally, spatial patterns in historical records may correlate with road accessibility and reporting coverage.

GeoSlope India addresses these challenges using a **50 km spatial block** train/test split, **five-fold spatial cross-validation**, class-balanced classifiers, and transparent communication of relative susceptibility outputs.

---

## Project Objectives

- Combine **28,374** GSI historical landslide inventory locations (Class 1) and **6,998** sampled background locations (Class 0) across India (**35,372** total samples).
- Represent terrain, climate, soil, proximity, and land-cover conditions using **14 environmental predictors** aligned on a **1 km (`EPSG:3857`)** national grid.
- Train and evaluate **Decision Tree**, **Random Forest**, and **Support Vector Machine (SVM)** pipelines under **50 km spatial block** holdout testing and **5-fold spatial cross-validation**.
- Generate a national 1 km relative susceptibility map (`GeoSlope_India_RandomForest_Susceptibility_1km.tif`) using the selected Random Forest model.
- Deliver an interactive **Streamlit** application (`app.py`) for exploring the national map, reviewing evaluation metrics and feature importances, and running single-location Class 0 / Class 1 predictions.

---

## Dataset Description and Data Sources

### Target Classes

| Label | Meaning in Project Metadata (`india_models/model_metadata.json`) | Sample Count |
| :--- | :--- | ---: |
| **Class 1** | GSI landslide inventory location (positive inventory sample) | 28,374 |
| **Class 0** | Background sample without a nearby GSI record (not verified absence) | 6,998 |
| **Total** | Combined modeling dataset | **35,372** |

### Spatial Data Sources

- **Landslide Inventory (Class 1)**: Selected historical landslide inventory from the **Geological Survey of India (GSI)**.
- **Background Samples (Class 0)**: Background locations sampled across the India study extent where no nearby GSI inventory record is present.
- **Environmental Predictor Stack**: Multi-band 1 km GeoTIFF exported from **Google Earth Engine** (`GeoSlope_India_Predictor_Stack_1km.tif`, 12 bands, `EPSG:3857`, `3,228 × 3,166` pixels, `float32`, LZW compression).
- **River Proximity Raster**: 1 km GeoTIFF (`India_River_Distance_1km.tif`, 1 band in metres, `EPSG:3857`, `3,228 × 3,166` pixels, `float32`, nodata `-9999.0`, LZW compression).
- **Land Cover Encoding**: Integer **ESA WorldCover** class codes (`10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100`).

---

## Environmental Input Features (14 Predictors)

All models consume the exact **14** environmental features listed in `india_models/model_metadata.json`, grouped into five categories:

### 1. Terrain (4 features)
| Feature Name | Description | Units / Encoding |
| :--- | :--- | :--- |
| `elevation` | Ground elevation | Metres (m) |
| `slope` | Terrain slope angle | Degrees |
| `aspect_sin` | Sine of terrain aspect ($\sin(\text{aspect})$) | Dimensionless (`-1` to `1`) |
| `aspect_cos` | Cosine of terrain aspect ($\cos(\text{aspect})$) | Dimensionless (`-1` to `1`) |

### 2. Climate (1 feature)
| Feature Name | Description | Units / Encoding |
| :--- | :--- | :--- |
| `mean_annual_rainfall` | Mean annual precipitation | mm/year |

### 3. Soil (6 features)
| Feature Name | Description | Units / Encoding |
| :--- | :--- | :--- |
| `clay_pct` | Soil clay content | % |
| `sand_pct` | Soil sand content | % |
| `silt_pct` | Soil silt content | % |
| `bulk_density_kg_dm3` | Soil bulk density | kg/dm³ |
| `organic_carbon_g_kg` | Soil organic carbon | g/kg |
| `soil_ph_actual` | Soil pH | pH scale (`0`–`14`) |

### 4. Proximity (2 features)
| Feature Name | Description | Units / Encoding |
| :--- | :--- | :--- |
| `distance_to_river_km` | Distance to river (converted from metres in `India_River_Distance_1km.tif`) | Kilometres (km) |
| `distance_to_mapped_road_km` | Distance to mapped road | Kilometres (km) |

### 5. Land Cover (1 feature)
| Feature Name | Description | Units / Encoding |
| :--- | :--- | :--- |
| `landcover_class` | ESA WorldCover land-cover class | Integer code (`10`: Tree cover, `20`: Shrubland, `30`: Grassland, `40`: Cropland, `50`: Built-up, `60`: Bare/sparse vegetation, `70`: Snow and ice, `80`: Permanent water bodies, `90`: Herbaceous wetland, `95`: Mangroves, `100`: Moss and lichen) |

---

## Data Preprocessing Workflow

Each saved model in `india_models/*.pkl` is a `scikit-learn` `Pipeline` (`ColumnTransformer` + classifier) that performs identical preprocessing:

1. **Feature Derivation & Unit Harmonization (at raster sampling time in `app.py`)**:
   - Coordinates entered in WGS 84 (`EPSG:4326`) are reprojected to `EPSG:3857`.
   - Raw aspect (degrees, band 3 of the predictor stack) is transformed into cyclical components `aspect_sin` and `aspect_cos`.
   - River distance values (stored in metres in `India_River_Distance_1km.tif`) are divided by `1000.0` to obtain `distance_to_river_km`.
   - Missing/nodata raster cells are represented as `NaN` for pipeline imputation.
2. **Numeric Feature Pipeline** (13 numeric features):
   - `SimpleImputer(strategy="median")`
   - `StandardScaler()` (fitted on **28,214** training samples)
3. **Categorical Feature Pipeline** (`landcover_class`):
   - `SimpleImputer(strategy="most_frequent")`
   - `OneHotEncoder(handle_unknown="ignore")` across the 11 ESA WorldCover categories.

---

## Spatial Validation Methodology

### 50 km Spatial Block Train-Test Split
- Rather than splitting samples randomly, the dataset is partitioned using **50 km spatial blocks** (`"spatial_block_size_m": 50000`, `"random_state": 42` in `india_models/model_metadata.json`).
- This ensures geographically neighboring samples stay in the same partition, preventing spatial leakage between training and holdout evaluation sets.
- The fitted training partition contains **28,214** samples, leaving the remaining spatial blocks as a separate holdout test set.

### Five-Fold Spatial Cross-Validation
- Five-fold spatial cross-validation was conducted exclusively within the **training partition**, keeping the spatial holdout test set strictly separate (`app.py`).
- Performance is reported as **mean ± standard deviation** across the five spatial folds.

---

## Machine Learning Algorithms

All three models were trained with `class_weight="balanced"` and `random_state=42` inside `scikit-learn` (`1.6.1`) pipelines saved in `india_models/`:

1. **Decision Tree** (`india_models/decision_tree.pkl`):
   - `DecisionTreeClassifier(criterion="gini", class_weight="balanced", random_state=42)`
   - Interpretable single-tree baseline classifier.
2. **Random Forest** (`india_models/random_forest.pkl`):
   - `RandomForestClassifier(n_estimators=200, max_features="sqrt", criterion="gini", class_weight="balanced", n_jobs=-1, random_state=42)`
   - Bagged ensemble of 200 decision trees; selected to generate the national susceptibility raster and serve interactive predictions in the dashboard.
3. **Support Vector Machine (SVM)** (`india_models/svm.pkl`):
   - `SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=42)`
   - Radial Basis Function (RBF) kernel classifier capturing nonlinear decision boundaries in scaled feature space.

---

## Model Evaluation Metrics & Experimental Results

Models are evaluated using **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**.

### Spatial Holdout Test Results (`india_models/Model_Evaluation_Results.csv`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree | 0.8277 | 0.9051 | 0.8729 | 0.8887 | 0.7664 |
| **Random Forest** | **0.8972** | 0.9091 | **0.9661** | **0.9367** | **0.9142** |
| SVM | 0.8353 | **0.9476** | 0.8373 | 0.8890 | 0.9081 |

### Five-Fold Spatial Cross-Validation Results (`india_models/Spatial_Cross_Validation_Results.csv`)

| Model | Accuracy (Mean ± SD) | Precision (Mean ± SD) | Recall (Mean ± SD) | F1-Score (Mean ± SD) | ROC-AUC (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree | 0.8371 ± 0.0116 | 0.9058 ± 0.0221 | 0.8836 ± 0.0111 | 0.8944 ± 0.0140 | 0.7679 ± 0.0188 |
| **Random Forest** | **0.9012 ± 0.0144** | 0.9076 ± 0.0214 | **0.9718 ± 0.0051** | **0.9386 ± 0.0134** | **0.9134 ± 0.0141** |
| SVM | 0.8644 ± 0.0183 | **0.9432 ± 0.0075** | 0.8781 ± 0.0308 | 0.9094 ± 0.0197 | 0.9072 ± 0.0136 |

### Random Forest Feature & Permutation Importance

Top predictors from `india_models/Random_Forest_Feature_Importance.csv` (Gini importance across transformed columns) and `india_models/Random_Forest_Permutation_Importance.csv` (permutation importance across the 14 input features):

| Feature | Model Importance (Gini) | Permutation Importance (Mean ± SD) |
| :--- | :---: | :---: |
| `slope` | 0.2039 | 0.1086 ± 0.0014 |
| `elevation` | 0.1234 | 0.0239 ± 0.0013 |
| `organic_carbon_g_kg` | 0.1037 | 0.0093 ± 0.0006 |
| `distance_to_mapped_road_km` | 0.0797 | 0.0239 ± 0.0017 |
| `bulk_density_kg_dm3` | 0.0750 | 0.0095 ± 0.0008 |
| `soil_ph_actual` | 0.0598 | 0.0078 ± 0.0012 |
| `mean_annual_rainfall` | 0.0582 | 0.0058 ± 0.0006 |
| `clay_pct` | 0.0506 | 0.0049 ± 0.0008 |
| `sand_pct` | 0.0468 | 0.0029 ± 0.0009 |
| `silt_pct` | 0.0439 | 0.0026 ± 0.0008 |
| `distance_to_river_km` | 0.0436 | 0.0046 ± 0.0006 |
| `aspect_cos` | 0.0359 | 0.0013 ± 0.0005 |
| `aspect_sin` | 0.0335 | 0.0011 ± 0.0005 |
| `landcover_class` *(11 one-hot categories summed / feature permutation)* | 0.0417 *(sum across 11 classes)* | 0.0079 ± 0.0008 |

> [!NOTE]
> Feature importance reflects how the trained Random Forest relies on input predictors—it does **not** establish physical causation. In particular, the importance of `distance_to_mapped_road_km` may partly reflect road accessibility and reporting bias in the historical GSI landslide inventory.

---

## Why Random Forest Was Selected

**Random Forest** was selected as the final operational model for generating `GeoSlope_India_RandomForest_Susceptibility_1km.tif` and powering `app.py` for the following reasons:

1. **Strongest overall generalization**: On the 50 km spatial holdout test set, Random Forest achieved the highest **Accuracy (`0.8972`)**, **Recall (`0.9661`)**, **F1-Score (`0.9367`)**, and **ROC-AUC (`0.9142`)**, and also led on all four of those metrics in 5-fold spatial cross-validation (**Accuracy `0.9012`**, **Recall `0.9718`**, **F1-Score `0.9386`**, **ROC-AUC `0.9134`**).
2. **Superior recall for inventory locations**: Compared to SVM (which achieved higher Precision at `0.9476` vs. `0.9091`, but substantially lower Recall at `0.8373` vs. `0.9661`), Random Forest identifies a much higher fraction of inventory-like terrain while maintaining strong precision and the top F1-score.
3. **Ensemble stability over a single Decision Tree**: Averaging 200 trees substantially reduced overfitting and improved spatial holdout ROC-AUC from `0.7664` (Decision Tree) to `0.9142` (Random Forest).
4. **Scalability to national raster inference**: Random Forest supports fast parallel prediction (`n_jobs=-1`) across the **3,522,380** valid land pixels of the `3,228 × 3,166` national 1 km grid.

---

## Dashboard Features

The Streamlit application (`app.py`) provides six navigation pages:

1. **Dashboard**: Project overview metrics (`28,374` GSI inventory locations, `6,998` background samples, `14` predictors, `3` algorithms), holdout summary cards, evaluation table and grouped bar chart, workflow overview, and methodological disclaimers.
2. **National Susceptibility Map**: Downsampled interactive preview of `GeoSlope_India_RandomForest_Susceptibility_1km.tif` (`0` to `1` relative susceptibility scale; valid pixels `3,522,380`, mean `0.1314`) alongside the five project-defined relative susceptibility classes:
   - **Very Low**: `0.000–0.015`
   - **Low**: `>0.015–0.045`
   - **Moderate**: `>0.045–0.160`
   - **High**: `>0.160–0.400`
   - **Very High**: `>0.400–1.000`
3. **Location Assessment**: Runs inference using the pre-trained `india_models/random_forest.pkl` (without retraining) via two modes:
   - **Coordinate-based prediction**: Samples `GeoSlope_India_Predictor_Stack_1km.tif` and `India_River_Distance_1km.tif` at user-supplied latitude/longitude (`EPSG:4326` → `EPSG:3857`) and returns Class 0 / Class 1 along with the 14 sampled feature values.
   - **Manual feature-based prediction**: Accepts manual inputs for all 14 environmental predictors (including an ESA WorldCover selector) and returns Class 0 / Class 1.
4. **Model Comparison**: Side-by-side spatial holdout metrics and 5-fold spatial cross-validation results across Decision Tree, Random Forest, and SVM.
5. **Model Evaluation**: Displays saved spatial holdout and cross-validation summaries (confusion matrices are not generated in the dashboard because held-out prediction arrays are not bundled).
6. **Feature Analysis**: Interactive horizontal bar charts and tables for both Random Forest model feature importance and permutation importance, grouped by predictor category.

---

## Project Directory Structure

```text
GeoSlope-India/
├── app.py                                              # Streamlit dashboard application
├── requirements.txt                                    # Python package dependencies
├── .gitignore                                          # Excludes virtual envs, secrets, and large input rasters
├── README.md                                           # Project documentation
├── GeoSlope_India_RandomForest_Susceptibility_1km.tif  # 1 km national Random Forest output raster (3.73 MB)
└── india_models/
    ├── decision_tree.pkl                               # Trained Decision Tree pipeline
    ├── random_forest.pkl                               # Trained Random Forest pipeline (used by app.py)
    ├── svm.pkl                                         # Trained SVM (RBF) pipeline
    ├── model_metadata.json                             # Feature definitions, class labels, 50 km block metadata
    ├── Model_Evaluation_Results.csv                    # Spatial holdout evaluation metrics
    ├── Spatial_Cross_Validation_Results.csv            # 5-fold spatial CV summary (mean & std)
    ├── Random_Forest_Feature_Importance.csv            # Gini feature importances (one-hot expanded)
    └── Random_Forest_Permutation_Importance.csv        # Permutation importances (14 input features)
```

*(Note: `GeoSlope_India_Predictor_Stack_1km.tif` [~95.3 MB] and `India_River_Distance_1km.tif` [~45.4 MB] are excluded from Git tracking via `.gitignore`; see [Handling Large GeoTIFF Rasters](#handling-large-geotiff-rasters) below.)*

---

## Installation & Running the Application

### Prerequisites
- **Python 3.12** (recommended to match the `scikit-learn==1.6.1` serialized pipelines)
- `pip`

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/thejzxt/GeoSlope-India.git
   cd GeoSlope-India
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # Linux / macOS
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Launch the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```

All dashboard pages (**Dashboard**, **National Susceptibility Map**, **Location Assessment — Manual Feature Prediction**, **Model Comparison**, **Model Evaluation**, and **Feature Analysis**) work immediately after cloning. To enable **Coordinate-based prediction** on the **Location Assessment** page, place the two input rasters described below in the project root directory alongside `app.py`.

---

## Handling Large GeoTIFF Rasters

Two input GeoTIFF rasters used only by the **Coordinate-based prediction** tab in `app.py` are excluded from the repository due to their file sizes:

| File | Size | Specification | Purpose in `app.py` |
| :--- | ---: | :--- | :--- |
| `GeoSlope_India_Predictor_Stack_1km.tif` | ~95.3 MB | `EPSG:3857`, `3,228 × 3,166` px, `float32`, 12 bands (1: elevation, 2: slope, 3: aspect, 4: rainfall, 5: land cover, 6: clay, 7: sand, 8: silt, 9: bulk density, 10: organic carbon, 11: soil pH, 12: distance to mapped road) | Sampled during coordinate-based prediction |
| `India_River_Distance_1km.tif` | ~45.4 MB | `EPSG:3857`, `3,228 × 3,166` px, `float32`, 1 band (distance in metres, nodata `-9999.0`) | Sampled during coordinate-based prediction and divided by `1000.0` |

### How to Distribute or Regenerate Them
- **GitHub Releases / External Cloud Storage (Recommended)**: Upload `GeoSlope_India_Predictor_Stack_1km.tif` and `India_River_Distance_1km.tif` as GitHub Release assets (or host on Zenodo / Google Drive / S3) and download them into the repository root when coordinate-based raster lookup is needed.
- **Git LFS**: Alternatively, remove those filenames from `.gitignore` and track `*.tif` with `git lfs track "*.tif"` before committing to a LFS-enabled repository.
- **Regeneration**: Export the 12-band predictor stack from Google Earth Engine in `EPSG:3857` at 1 km resolution matching the band order above, together with the 1 km `EPSG:3857` river-distance raster in metres.

---

## Limitations and Future Scope

### Limitations
- **Presence-background design**: Class 0 denotes background locations without a nearby GSI inventory record—not confirmed landslide-free terrain.
- **Relative susceptibility, not calibrated probability**: Output scores (`0`–`1`) and threshold classes (`Very Low` to `Very High`) are relative rankings specific to this dataset and class weighting, not calibrated event probabilities or official hazard zones.
- **Reporting and accessibility bias**: Historical landslide records and the strong importance of `distance_to_mapped_road_km` may partly reflect road accessibility and observation bias rather than purely physical causation.
- **Static 1 km predictors**: The 1 km grid (`EPSG:3857`) smooths local hillslope micro-topography and excludes dynamic triggers such as short-duration rainfall extremes, antecedent soil moisture, or seismic events.
- **No bundled holdout arrays**: Held-out test prediction arrays are not stored in `india_models/`, so the dashboard displays saved summary metrics rather than generating interactive confusion matrices or ROC curves.

### Future Scope
- Integrate dynamic rainfall/triggering layers and temporal validation alongside static terrain and soil predictors.
- Apply probability calibration and uncertainty quantification for susceptibility outputs.
- Bundle held-out spatial block predictions to support confusion-matrix, calibration-curve, and regional error diagnostics inside the dashboard.
- Host the two large 1 km input rasters via GitHub Releases or cloud-optimized GeoTIFF (COG) endpoints for seamless coordinate-based inference.
