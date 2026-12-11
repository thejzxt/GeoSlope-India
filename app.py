import json
from pathlib import Path

import joblib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from rasterio.enums import Resampling
from rasterio.warp import transform as transform_coordinates

st.set_page_config(page_title="GeoSlope India", page_icon="⛰️", layout="wide")

BASE = Path(__file__).resolve().parent
MODELS = BASE / "india_models"
RASTER = BASE / "GeoSlope_India_RandomForest_Susceptibility_1km.tif"
PREDICTOR_STACK = BASE / "GeoSlope_India_Predictor_Stack_1km.tif"
RIVER_RASTER = BASE / "India_River_Distance_1km.tif"
RF_MODEL = MODELS / "random_forest.pkl"

def csv_file(name):
    path = MODELS / name
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception as e:
            st.warning(f"Unable to read {name}: {e}")
    return pd.DataFrame()

metrics = csv_file("Model_Evaluation_Results.csv")
cv = csv_file("Spatial_Cross_Validation_Results.csv")
importance = csv_file("Random_Forest_Feature_Importance.csv")
permutation = csv_file("Random_Forest_Permutation_Importance.csv")

def norm(x):
    return str(x).strip().lower().replace(" ", "_").replace("-", "_")

def col(df, choices):
    names = {norm(c): c for c in df.columns}
    for choice in choices:
        if norm(choice) in names:
            return names[norm(choice)]
    return None

def card(label, value, note=""):
    st.markdown(f"""
    <div class="metric">
      <div class="mlabel">{label}</div>
      <div class="mvalue">{value}</div>
      <div class="mnote">{note}</div>
    </div>""", unsafe_allow_html=True)

def metric_table(df):
    if df.empty:
        st.info("Evaluation results are not available. Check the india_models folder.")
        return
    st.dataframe(df, use_container_width=True, hide_index=True)
    model = col(df, ["model", "algorithm", "classifier", "model_name"])
    metric_map = {
        "Accuracy": ["accuracy", "acc"],
        "Precision": ["precision"],
        "Recall": ["recall"],
        "F1-score": ["f1", "f1_score", "f1-score"],
        "ROC-AUC": ["roc_auc", "auc", "roc-auc"],
    }
    found = {label: col(df, names) for label, names in metric_map.items()}
    found = {k: v for k, v in found.items() if v}
    if model and found:
        chart = df.set_index(model)[list(found.values())].apply(pd.to_numeric, errors="coerce")
        chart.columns = list(found.keys())
        st.bar_chart(chart)

def importance_chart(df):
    if df.empty:
        st.info("This feature-importance file is not available.")
        return
    feature = col(df, ["feature", "features", "feature_name", "variable", "name"])
    value = col(df, ["importance", "mean_importance", "permutation_importance",
                     "importance_mean", "mean", "score"])
    if not feature or not value:
        st.dataframe(df, use_container_width=True, hide_index=True)
        return
    chart = df[[feature, value]].copy()
    chart[value] = pd.to_numeric(chart[value], errors="coerce")
    chart = chart.dropna().sort_values(value).tail(15).set_index(feature)
    st.bar_chart(chart, horizontal=True)
    with st.expander("View data table"):
        st.dataframe(df, use_container_width=True, hide_index=True)

@st.cache_data
def raster_preview(path):
    with rasterio.open(path) as src:
        scale = min(1000 / src.width, 1000 / src.height, 1)
        image = src.read(
            1,
            out_shape=(max(1, int(src.height * scale)), max(1, int(src.width * scale))),
            resampling=Resampling.nearest,
            masked=True,
        )
        return image, src.crs, src.width, src.height, src.bounds

def sample_band(src, x, y, band):
    """Sample one raster band; represent missing cells as NaN for sklearn imputers."""
    value = float(next(src.sample([(x, y)], indexes=band))[0])
    if src.nodata is not None and np.isclose(value, src.nodata):
        return np.nan
    return value if np.isfinite(value) else np.nan


def predict_location_class(lon, lat):
    required = [PREDICTOR_STACK, RIVER_RASTER, RF_MODEL]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required file(s): " + ", ".join(missing))

    # Predictor stack band order exported from Google Earth Engine:
    # 1 elevation, 2 slope, 3 aspect, 4 rainfall, 5 land cover,
    # 6 clay, 7 sand, 8 silt, 9 bulk density, 10 organic carbon,
    # 11 soil pH, 12 distance to mapped road.
    with rasterio.open(PREDICTOR_STACK) as predictors, rasterio.open(RIVER_RASTER) as rivers:
        xs, ys = transform_coordinates("EPSG:4326", predictors.crs, [lon], [lat])
        x, y = xs[0], ys[0]
        vals = [sample_band(predictors, x, y, band) for band in range(1, 13)]
        river_xs, river_ys = transform_coordinates("EPSG:4326", rivers.crs, [lon], [lat])
        river_distance_m = sample_band(rivers, river_xs[0], river_ys[0], 1)
        if not np.isfinite(river_distance_m):
            raise ValueError("River-distance raster has no valid value at this coordinate.")
        # The river-distance raster is in EPSG:3857. Its distance values are metres;
        # the model was trained with distance_to_river_km, so convert to kilometres.
        river_km = river_distance_m / 1000.0

    (elevation, slope, aspect, rainfall, landcover, clay, sand, silt,
     bulk_density, organic_carbon, soil_ph, road_km) = vals
    angle = np.deg2rad(aspect)
    row = pd.DataFrame([{
        "elevation": elevation,
        "slope": slope,
        "mean_annual_rainfall": rainfall,
        "clay_pct": clay,
        "sand_pct": sand,
        "silt_pct": silt,
        "bulk_density_kg_dm3": bulk_density,
        "organic_carbon_g_kg": organic_carbon,
        "soil_ph_actual": soil_ph,
        "distance_to_river_km": river_km,
        "distance_to_mapped_road_km": road_km,
        "aspect_sin": float(np.sin(angle)),
        "aspect_cos": float(np.cos(angle)),
        "landcover_class": int(round(landcover)) if np.isfinite(landcover) else np.nan,
    }])

    model = joblib.load(RF_MODEL)
    # Preserve the exact feature order used during training.
    if hasattr(model, "feature_names_in_"):
        row = row[list(model.feature_names_in_)]
    prediction = int(model.predict(row)[0])
    return prediction, row

def score_class(value):
    if value <= 0.015:
        return "Very Low"
    if value <= 0.045:
        return "Low"
    if value <= 0.16:
        return "Moderate"
    if value <= 0.40:
        return "High"
    return "Very High"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
.stApp {background:#0b1220;color:#e5eaf3;font-family:'DM Sans',sans-serif}
[data-testid="stSidebar"] {background:#101a2b;border-right:1px solid #263752}
h1,h2,h3 {font-family:'Manrope',sans-serif;color:#f4f7fb}
.hero {padding:1.4rem 1.6rem;border:1px solid #263752;border-radius:18px;
background:linear-gradient(120deg,#14243a,#102b35);margin-bottom:1.2rem}
.kicker {color:#6ee7c2;font-size:.78rem;font-weight:700;letter-spacing:.13em}
.herotitle {font-family:'Manrope';font-size:2rem;font-weight:800;color:#fff;margin:.25rem 0}
.subtitle {color:#b8c7d9}
.metric {background:#121f32;border:1px solid #263752;border-radius:14px;padding:1rem;min-height:105px}
.mlabel {color:#9fb0c5;font-size:.82rem;font-weight:600}
.mvalue {color:#f8fafc;font-family:'Manrope';font-size:1.6rem;font-weight:800;margin-top:.25rem}
.mnote {color:#91a4bb;font-size:.75rem;margin-top:.2rem}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown("## ⛰️ GeoSlope India")
st.sidebar.caption("National landslide susceptibility assessment")
page = st.sidebar.radio("NAVIGATION", [
    "Dashboard", "National Susceptibility Map", "Location Assessment",
    "Model Comparison", "Model Evaluation", "Feature Analysis"
])
st.sidebar.markdown("---")
st.sidebar.caption("Study Area: India")
st.sidebar.caption("Selected Model: Random Forest")
st.sidebar.caption("Spatial Resolution: 1 km")

st.markdown("""
<div class="hero">
 <div class="herotitle">GeoSlope India</div>
 <div class="subtitle">National Landslide Susceptibility Assessment Using Machine Learning</div>
</div>
""", unsafe_allow_html=True)
if page == "Dashboard":
    st.subheader("Project Overview")
    st.write("GeoSlope India studies the spatial susceptibility of locations across India using terrain, rainfall, land-cover, soil and proximity variables.")
    a, b, c, d = st.columns(4)
    with a: card("GSI inventory locations", "28,374", "Positive inventory samples")
    with b: card("Background samples", "6,998", "Not verified non-landslide locations")
    with c: card("Model input features", "14", "Environmental predictors")
    with d: card("Algorithms", "3", "Decision Tree · Random Forest · SVM")

    st.markdown("### Model performance")
    if not metrics.empty:
        model_col = col(metrics, ["model", "algorithm", "classifier", "model_name"])
        auc_col = col(metrics, ["roc_auc", "auc", "roc-auc"])
        f1_col = col(metrics, ["f1", "f1_score", "f1-score"])
        if model_col and auc_col:
            temp = metrics.copy()
            temp[auc_col] = pd.to_numeric(temp[auc_col], errors="coerce")
            best = temp.loc[temp[auc_col].idxmax()]
            x, y, z = st.columns(3)
            with x: card("Top model by ROC-AUC", str(best[model_col]), "Spatial holdout test")
            with y: card("ROC-AUC", f"{best[auc_col]:.3f}", "Spatial holdout test")
            with z:
                f1 = f"{float(best[f1_col]):.3f}" if f1_col and pd.notna(best[f1_col]) else "N/A"
                card("F1-score", f1, "Spatial holdout test")
        metric_table(metrics)
    else:
        st.info("Place Model_Evaluation_Results.csv inside india_models.")

    st.markdown("### Algorithms used")
    x, y, z = st.columns(3)
    with x:
        st.markdown("**Decision Tree**")
        st.caption("Interpretable tree-based baseline classifier.")
    with y:
        st.markdown("**Random Forest**")
        st.caption("Tree ensemble used to generate the national raster.")
    with z:
        st.markdown("**Support Vector Machine**")
        st.caption("RBF-kernel classifier for nonlinear decision boundaries.")
    st.markdown("### Workflow")
    st.write("GSI inventory preparation → environmental feature extraction → background sampling → spatial train/test split → model training and evaluation → national raster prediction.")
    st.warning("Class 1 represents a GSI inventory location. Class 0 represents a sampled background location without a GSI record; it is not a verified landslide-free location. The national raster shows relative susceptibility, not calibrated future-event probability.")

elif page == "National Susceptibility Map":
    st.subheader("India — National Susceptibility Map")
    st.write("Random Forest relative susceptibility scores, displayed from 0 to 1.")
    if not RASTER.exists():
        st.error(f"Raster not found: {RASTER.name}. Keep it in the same folder as app.py.")
    else:
        with st.spinner("Loading national raster preview..."):
            data, crs, width, height, bounds = raster_preview(str(RASTER))
        fig, ax = plt.subplots(figsize=(9, 9))
        fig.patch.set_facecolor("#0b1220")
        ax.set_facecolor("#0b1220")
        arr = np.ma.masked_invalid(np.asarray(data.filled(np.nan), dtype=float))
        im = ax.imshow(arr, cmap="RdYlGn_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title("Random Forest Relative Susceptibility", color="white", pad=12)
        ax.set_xlabel("Raster column (preview)", color="white")
        ax.set_ylabel("Raster row (preview)", color="white")
        ax.tick_params(colors="#cbd5e1")
        cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.03)
        cb.set_label("Relative susceptibility score", color="white")
        cb.ax.tick_params(colors="white")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption(f"Raster: {width:,} × {height:,} pixels · CRS: {crs} · extent: {bounds}")
        st.markdown("#### Susceptibility classes")
        st.dataframe(pd.DataFrame({
            "Class": ["Very Low", "Low", "Moderate", "High", "Very High"],
            "Score range": ["0.000–0.015", ">0.015–0.045", ">0.045–0.160", ">0.160–0.400", ">0.400–1.000"]
        }), use_container_width=True, hide_index=True)
        st.info("Class boundaries are project-specific thresholds. They represent relative model output, not absolute event probability.")

elif page == "Location Assessment":
    st.subheader("New Location — Class 0 / Class 1 Prediction")
    st.write("Choose either automatic extraction from a coordinate or manual entry of the 14 model features. Both methods use the same already-trained India Random Forest model; the model is not retrained for each prediction.")

    if not RF_MODEL.exists():
        st.error(f"Trained Random Forest model not found: {RF_MODEL}")
    else:
        auto_tab, manual_tab = st.tabs(["1. Coordinate-based prediction", "2. Manual feature-based prediction"])

        with auto_tab:
            st.write("Enter a location. The app samples the environmental rasters and builds the model inputs automatically.")
            if not PREDICTOR_STACK.exists() or not RIVER_RASTER.exists():
                st.error("Coordinate prediction needs both GeoSlope_India_Predictor_Stack_1km.tif and India_River_Distance_1km.tif in the project folder.")
            else:
                with st.form("location_assessment"):
                    x, y = st.columns(2)
                    with x:
                        lat = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=10.5276, format="%.5f", key="auto_lat")
                    with y:
                        lon = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=76.2144, format="%.5f", key="auto_lon")
                    submitted = st.form_submit_button("Predict class from location", use_container_width=True)
                if submitted:
                    try:
                        prediction, input_row = predict_location_class(lon, lat)
                        if prediction is None:
                            st.warning("One or more environmental raster values are unavailable at this coordinate. Try another location within valid raster coverage.")
                        else:
                            if prediction == 1:
                                st.success("MODEL PREDICTION: CLASS 1 — GSI INVENTORY-LIKE")
                            else:
                                st.info("MODEL PREDICTION: CLASS 0 — BACKGROUND-LIKE")
                            with st.expander("View the 14 environmental input features used"):
                                st.dataframe(input_row.T.rename(columns={0: "Sampled value"}), use_container_width=True)
                    except Exception as e:
                        st.error(f"Prediction failed: {e}")

        with manual_tab:
            st.write("Enter all 14 features yourself. Use the units shown below. Aspect sine and cosine are the transformed aspect inputs used during training.")
            with st.form("manual_feature_prediction"):
                st.markdown("**Terrain and climate**")
                c1, c2, c3 = st.columns(3)
                with c1:
                    elevation = st.number_input("Elevation (m)", value=500.0, step=10.0, key="m_elevation")
                with c2:
                    slope = st.number_input("Slope (degrees)", min_value=0.0, max_value=90.0, value=20.0, step=1.0, key="m_slope")
                with c3:
                    rainfall = st.number_input("Mean annual rainfall (mm/year)", min_value=0.0, value=1500.0, step=50.0, key="m_rain")

                st.markdown("**Soil properties**")
                c1, c2, c3 = st.columns(3)
                with c1:
                    clay = st.number_input("Clay (%)", min_value=0.0, max_value=100.0, value=25.0, key="m_clay")
                    bulk = st.number_input("Bulk density (kg/dm³)", min_value=0.0, value=1.3, step=0.05, key="m_bulk")
                with c2:
                    sand = st.number_input("Sand (%)", min_value=0.0, max_value=100.0, value=40.0, key="m_sand")
                    organic = st.number_input("Organic carbon (g/kg)", min_value=0.0, value=20.0, step=1.0, key="m_organic")
                with c3:
                    silt = st.number_input("Silt (%)", min_value=0.0, max_value=100.0, value=35.0, key="m_silt")
                    ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1, key="m_ph")

                st.markdown("**Proximity, aspect and land cover**")
                c1, c2, c3 = st.columns(3)
                with c1:
                    river = st.number_input("Distance to river (km)", min_value=0.0, value=1.0, step=0.1, key="m_river")
                    aspect_sin = st.number_input("Aspect sine", min_value=-1.0, max_value=1.0, value=0.0, step=0.05, key="m_asin")
                with c2:
                    road = st.number_input("Distance to mapped road (km)", min_value=0.0, value=2.0, step=0.1, key="m_road")
                    aspect_cos = st.number_input("Aspect cosine", min_value=-1.0, max_value=1.0, value=1.0, step=0.05, key="m_acos")
                with c3:
                    landcover = st.selectbox("Land-cover class (ESA WorldCover code)", [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], format_func=lambda v: {10:"Tree cover (10)",20:"Shrubland (20)",30:"Grassland (30)",40:"Cropland (40)",50:"Built-up (50)",60:"Bare / sparse vegetation (60)",70:"Snow and ice (70)",80:"Permanent water bodies (80)",90:"Herbaceous wetland (90)",95:"Mangroves (95)",100:"Moss and lichen (100)"}[v], key="m_landcover")
                    st.caption("Select the original land-cover code, not a text category.")

                manual_submit = st.form_submit_button("Predict class from 14 features", use_container_width=True)

            if manual_submit:
                # Keep the exact feature names and order used by the trained pipeline.
                manual_row = pd.DataFrame([{
                    "elevation": elevation,
                    "slope": slope,
                    "mean_annual_rainfall": rainfall,
                    "clay_pct": clay,
                    "sand_pct": sand,
                    "silt_pct": silt,
                    "bulk_density_kg_dm3": bulk,
                    "organic_carbon_g_kg": organic,
                    "soil_ph_actual": ph,
                    "distance_to_river_km": river,
                    "distance_to_mapped_road_km": road,
                    "aspect_sin": aspect_sin,
                    "aspect_cos": aspect_cos,
                    "landcover_class": int(landcover),
                }])
                try:
                    trained_model = joblib.load(RF_MODEL)
                    if hasattr(trained_model, "feature_names_in_"):
                        manual_row = manual_row[list(trained_model.feature_names_in_)]
                    manual_prediction = int(trained_model.predict(manual_row)[0])
                    if manual_prediction == 1:
                        st.success("MODEL PREDICTION: CLASS 1 — GSI INVENTORY-LIKE")
                    else:
                        st.info("MODEL PREDICTION: CLASS 0 — BACKGROUND-LIKE")
                    with st.expander("Review the 14 values submitted"):
                        st.dataframe(manual_row.T.rename(columns={0: "Entered value"}), use_container_width=True)
                except Exception as e:
                    st.error(f"Manual prediction failed: {e}")

            st.caption("Manual values must be realistic and use the stated units. This predicts from the existing trained model; it does not train a new model. Class 0 means background-like under the study's sampling design, not confirmed absence of landslides.")

        st.warning("Both prediction methods are research tools. Their Class 0 / Class 1 output is not an operational warning or a calibrated probability of a future landslide.")

elif page == "Model Comparison":
    st.subheader("Algorithm Comparison")
    st.write("Saved spatial holdout metrics for the three trained algorithms.")
    metric_table(metrics)
    st.markdown("### Five-fold spatial cross-validation")
    if cv.empty:
        st.info("Spatial_Cross_Validation_Results.csv was not found.")
    else:
        st.dataframe(cv, use_container_width=True, hide_index=True)
        st.caption("Cross-validation was performed on the training partition; the spatial holdout test set remained separate.")

elif page == "Model Evaluation":
    st.subheader("Model Evaluation")
    st.markdown("### Spatial holdout test results")
    metric_table(metrics)
    st.markdown("### Spatial cross-validation summary")
    if cv.empty:
        st.info("Cross-validation summary is unavailable.")
    else:
        st.dataframe(cv, use_container_width=True, hide_index=True)
    st.info("This page displays saved metric summaries. It does not generate confusion matrices because the held-out prediction arrays are not included in this dashboard folder.")

elif page == "Feature Analysis":
    st.subheader("Random Forest Feature Analysis")
    st.write("Feature importance describes how the trained model uses predictors; it does not establish causation.")
    tab1, tab2 = st.tabs(["Model feature importance", "Permutation importance"])
    with tab1:
        importance_chart(importance)
    with tab2:
        importance_chart(permutation)
    st.markdown("### Input feature groups")
    groups = {
        "Terrain": "Elevation · Slope · Aspect (sin/cos)",
        "Climate": "Mean annual rainfall",
        "Soil": "Clay · Sand · Silt · Bulk density · Organic carbon · Soil pH",
        "Proximity": "Distance to river · Distance to mapped road",
        "Land cover": "Land-cover class",
    }
    for title, items in groups.items():
        st.markdown(f"**{title}**")
        st.caption(items)
    st.caption("Road-distance importance may partly reflect accessibility and reporting bias in the historical inventory. Importance is not causation.")
