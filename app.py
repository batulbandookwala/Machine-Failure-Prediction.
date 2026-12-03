
from pathlib import Path
import io
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, average_precision_score
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "ai4i2020(1).csv"
ARTIFACT_PATH = BASE_DIR / "machine_failure_model_bundle.joblib"

st.set_page_config(
    page_title="Machine Failure Prediction Using Naive Bayes",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
.stApp { background: radial-gradient(circle at 85% 0%, #14283b 0, #0a1220 35%, #08101b 75%); color: #e8f0f8; }
.block-container { padding-top: 1.6rem; max-width: 1500px; }
[data-testid="stSidebar"] { background: #0d1a29; border-right: 1px solid #20364b; }
.hero { padding: 26px 30px; border: 1px solid #25445c; border-radius: 22px;
        background: linear-gradient(115deg, rgba(19,48,69,.96), rgba(13,27,44,.92));
        box-shadow: 0 18px 50px rgba(0,0,0,.22); margin-bottom: 22px; }
.eyebrow { color: #62e0c0; font-size: 11px; letter-spacing: 2.4px; font-weight: 800; }
.hero h1 { margin: 8px 0 5px; color: #f3f8fc; font-size: 35px; letter-spacing: -1.4px; }
.hero p { color: #a9bdce; margin: 0; font-size: 14px; }
.metric-card { background: linear-gradient(145deg,#14283a,#102131); border: 1px solid #28465d;
               border-radius: 16px; padding: 17px 19px; min-height: 110px; }
.metric-label { color: #91a9bc; font-size: 11px; text-transform: uppercase; letter-spacing: 1.4px; }
.metric-value { color: #f4f8fb; font-size: 27px; font-weight: 800; margin-top: 8px; }
.metric-note { color: #62e0c0; font-size: 11px; margin-top: 2px; }
.section-title { color: #edf5fa; font-weight: 800; font-size: 20px; margin: 8px 0 12px; }
.small-note { color: #91a9bc; font-size: 12px; }
div[data-testid="stTabs"] button { color: #a9bdce; font-weight: 700; }
div[data-testid="stTabs"] button[aria-selected="true"] { color: #62e0c0; }
.stButton button[kind="primary"] { background: #14b89a; border: 0; color: #06131c; font-weight: 800; border-radius: 10px; }
.stDownloadButton button { border-radius: 10px; }

/* ---------- Readability and contrast improvements ---------- */
:root {
    color-scheme: dark;
}
.stApp {
    --text-color: #eaf2f8;
    --secondary-text-color: #b8c8d8;
    --background-color: #08101b;
    --secondary-background-color: #102131;
    --primary-color: #20c9a6;
    color: #eaf2f8;
}
[data-testid="stHeader"],
[data-testid="stToolbar"] {
    background: rgba(8, 16, 27, 0.98) !important;
}
[data-testid="stHeader"] *,
[data-testid="stToolbar"] * {
    color: #eaf2f8 !important;
}
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div {
    background: #0d1a29 !important;
    color: #eaf2f8 !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * {
    color: #dce8f2 !important;
    opacity: 1 !important;
}
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stMarkdownContainer"] span,
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] *,
.stApp label,
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stHelp"],
.stApp [data-testid="stAlert"] * {
    color: #dce8f2;
    opacity: 1;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp [data-testid="stHeadingWithActionElements"] * {
    color: #f3f8fc !important;
    opacity: 1 !important;
}
.stApp .stCaption,
.stApp small,
.stApp [data-testid="stCaptionContainer"] {
    color: #b8c8d8 !important;
}
.stApp input,
.stApp textarea,
.stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="input"] > div {
    color: #eaf2f8 !important;
}
.stApp [data-testid="stTabs"] button {
    color: #c6d5e2 !important;
    opacity: 1 !important;
}
.stApp [data-testid="stTabs"] button[aria-selected="true"] {
    color: #62e0c0 !important;
}
.stApp [data-testid="stDataFrame"],
.stApp [data-testid="stTable"] {
    color: #17212b;
}
.stApp a {
    color: #62e0c0 !important;
}

</style>
""", unsafe_allow_html=True)

def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True
    )

def read_uploaded(file):
    try:
        return pd.read_csv(file)
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, encoding="latin-1")

def get_default_data():
    if DEFAULT_CSV.exists():
        return pd.read_csv(DEFAULT_CSV)
    return None

def make_ohe():
    # Compatible with both newer and older scikit-learn releases.
    import inspect
    if "sparse_output" in inspect.signature(OneHotEncoder).parameters:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return OneHotEncoder(handle_unknown="ignore", sparse=False)

def build_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encode", make_ohe())
        ]), categorical))
    return ColumnTransformer(transformers, remainder="drop"), numeric, categorical

def clean_training_data(df, target, features):
    work = df[features + [target]].copy()
    work = work.replace([np.inf, -np.inf], np.nan)
    work = work.drop_duplicates()
    work = work.dropna(subset=[target])
    # Drop all-empty feature columns; remaining missing values are imputed in pipeline.
    features = [c for c in features if not work[c].isna().all()]
    return work[features], work[target], features

def make_models(preprocessor):
    return {
        "Gaussian Naive Bayes": Pipeline([
            ("prep", preprocessor),
            ("model", GaussianNB(var_smoothing=1e-9))
        ]),
        "Random Forest (balanced)": Pipeline([
            ("prep", preprocessor),
            ("model", RandomForestClassifier(
                n_estimators=350, max_depth=None, min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=42,
                n_jobs=-1
            ))
        ]),
        "Extra Trees (balanced)": Pipeline([
            ("prep", preprocessor),
            ("model", ExtraTreesClassifier(
                n_estimators=350, min_samples_leaf=2,
                class_weight="balanced", random_state=42, n_jobs=-1
            ))
        ])
    }

def positive_probability(model, X):
    probs = model.predict_proba(X)
    return probs[:, 1] if probs.shape[1] == 2 else probs.max(axis=1)

def evaluate(model, X_test, y_test, threshold):
    probs = positive_probability(model, X_test)
    pred = (probs >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "average_precision": average_precision_score(y_test, probs),
        "probabilities": probs,
        "predictions": pred,
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1])
    }

# ---------- Sidebar and data source ----------
with st.sidebar:
    st.markdown("## ⚙️ MACHINE FAILURE PREDICTION")
    st.caption("PREDICTIVE MAINTENANCE INTELLIGENCE")
    st.markdown("---")
    st.markdown("**DATA SOURCE**")
    source = st.radio("Choose dataset", ["Bundled AI4I dataset", "Upload a CSV"], label_visibility="collapsed")
    uploaded = None
    if source == "Upload a CSV":
        uploaded = st.file_uploader("Upload engineering CSV", type=["csv"])
    st.markdown("---")
    st.markdown("**APPLICATION**")
    st.caption("Predictive maintenance analytics")
    st.caption("Train, evaluate and monitor machine conditions.")

if source == "Upload a CSV":
    if uploaded is not None:
        try:
            df = read_uploaded(uploaded)
            st.session_state["active_filename"] = uploaded.name
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            st.stop()
    else:
        st.info("Upload a CSV from the sidebar to begin. You can also switch to the bundled AI4I dataset.")
        st.stop()
else:
    df = get_default_data()
    st.session_state["active_filename"] = DEFAULT_CSV.name
    if df is None:
        st.error("Bundled dataset is missing. Place ai4i2020(1).csv beside app.py or upload a CSV.")
        st.stop()

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <div class="eyebrow">INDUSTRIAL AI / CONDITION MONITORING</div>
  <h1>Machine Failure Prediction <span style="color:#62e0c0">Using Naive Bayes</span></h1>
  <p>Machine health analytics, failure-risk classification and batch condition scoring — in one integrated application.</p>
</div>
""", unsafe_allow_html=True)

# Dataset metadata
rows, cols = df.shape
missing = int(df.isna().sum().sum())
duplicates = int(df.duplicated().sum())
numeric_count = len(df.select_dtypes(include=np.number).columns)
categorical_count = cols - numeric_count

tab_overview, tab_data, tab_train, tab_predict, tab_batch = st.tabs([
    "◈ Command Center", "▤ Dataset Explorer", "⟡ Model Lab", "⌁ Live Prediction", "⇧ Batch Scoring"
])

with tab_overview:
    st.markdown('<div class="section-title">System overview</div>', unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    with a: metric_card("Observations", f"{rows:,}", "Rows loaded")
    with b: metric_card("Input variables", f"{cols:,}", f"{numeric_count} numeric · {categorical_count} categorical")
    with c: metric_card("Missing cells", f"{missing:,}", "Requires review" if missing else "No missing values")
    with d: metric_card("Duplicate rows", f"{duplicates:,}", "Detected in source")
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("#### Dataset preview")
        st.dataframe(df.head(8), use_container_width=True, height=300)
    with right:
        st.markdown("#### Data quality profile")
        quality = pd.DataFrame({
            "Status": ["Non-missing", "Missing"],
            "Cells": [int(df.notna().sum().sum()), missing]
        })
        fig = px.pie(quality, names="Status", values="Cells", hole=.68,
                     color_discrete_sequence=["#20c9a6", "#f5a65b"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=15,b=10,l=5,r=5))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Quality summary is calculated from the currently selected CSV.")
    st.markdown("#### Dataset profile")
    st.write(f"**Source:** {st.session_state.get('active_filename','CSV')}  ·  **Shape:** {rows:,} rows × {cols} columns")
    if "Machine failure" in df.columns:
        counts = df["Machine failure"].value_counts(dropna=False).rename_axis("Class").reset_index(name="Records")
        fig = px.bar(counts, x="Class", y="Records", color="Class",
                     title="Machine failure class distribution",
                     color_discrete_sequence=["#20c9a6", "#f5a65b"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

with tab_data:
    st.markdown('<div class="section-title">Dataset explorer</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, height=390)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Column diagnostics")
        diag = pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "unique": df.nunique(dropna=True)
        }).reset_index(names="column")
        st.dataframe(diag, use_container_width=True, height=300)
    with col2:
        st.markdown("#### Numeric distribution")
        numeric_cols_all = df.select_dtypes(include=np.number).columns.tolist()
        if numeric_cols_all:
            selected_num = st.selectbox("Select numeric variable", numeric_cols_all, key="hist_col")
            fig = px.histogram(df, x=selected_num, nbins=40, marginal="box",
                               color_discrete_sequence=["#20c9a6"])
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No numeric columns found.")

with tab_train:
    st.markdown('<div class="section-title">Model laboratory</div>', unsafe_allow_html=True)
    st.caption("Train and compare models on the selected CSV. Use a binary target column with two classes.")
    possible_targets = [c for c in df.columns if df[c].nunique(dropna=True) == 2]
    default_target = "Machine failure" if "Machine failure" in possible_targets else (possible_targets[0] if possible_targets else None)
    if default_target is None:
        st.warning("No binary target column detected. Your training CSV must contain a target column with exactly two classes.")
    else:
        target = st.selectbox("Target / label column", df.columns.tolist(),
                              index=df.columns.get_loc(default_target), key="target_col")
        feature_candidates = [c for c in df.columns if c != target]
        # Exclude identifiers and AI4I component failure-mode fields to reduce leakage.
        auto_drop = [c for c in feature_candidates if c.lower() in {
            "udi", "product id", "twf", "hdf", "pwf", "osf", "rnf"
        } or c.lower().endswith("_id")]
        default_features = [c for c in feature_candidates if c not in auto_drop]
        features = st.multiselect("Model input features", feature_candidates,
                                  default=default_features, key="feature_cols")
        c1,c2,c3 = st.columns(3)
        with c1: test_size = st.slider("Test split (%)", 10, 40, 20, 5) / 100
        with c2: threshold = st.slider("Failure alert threshold", 0.10, 0.90, 0.50, 0.01)
        with c3: selection_metric = st.selectbox("Champion selection", ["F1-score", "Average precision", "Balanced accuracy"])
        st.info("For AI4I, identifier columns and failure-mode columns (TWF/HDF/PWF/OSF/RNF) are excluded by default to reduce target leakage.")
        if st.button("⚡ Train and compare models", type="primary", use_container_width=True):
            if target not in df.columns or target in features or len(features) == 0:
                st.error("Choose a valid target and at least one input feature.")
            else:
                X, y_raw, features = clean_training_data(df, target, features)
                if y_raw.nunique() != 2:
                    st.error("Selected target must contain exactly two non-null classes.")
                elif len(X) < 30:
                    st.error("Not enough usable rows. Provide at least 30 observations.")
                elif y_raw.value_counts().min() < 2:
                    st.error("Each class needs at least two observations for stratified splitting.")
                else:
                    encoder = LabelEncoder()
                    y = encoder.fit_transform(y_raw.astype(str))
                    try:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=test_size, random_state=42, stratify=y
                        )
                        prep, num_cols, cat_cols = build_preprocessor(X_train)
                        models = make_models(prep)
                        results = {}
                        fitted = {}
                        progress = st.progress(0)
                        status = st.empty()
                        for i, (name, model) in enumerate(models.items()):
                            status.write(f"Training {name} …")
                            model.fit(X_train, y_train)
                            results[name] = evaluate(model, X_test, y_test, threshold)
                            fitted[name] = model
                            progress.progress((i + 1) / len(models))
                        metric_key = {"F1-score":"f1", "Average precision":"average_precision",
                                      "Balanced accuracy":"balanced_accuracy"}[selection_metric]
                        champion = max(results, key=lambda k: results[k][metric_key])
                        bundle = {
                            "model": fitted[champion],
                            "models": fitted,
                            "champion": champion,
                            "target": target,
                            "features": features,
                            "label_encoder": encoder,
                            "threshold": threshold,
                            "class_names": list(encoder.classes_),
                            "metrics": {k:{m:v for m,v in val.items() if m not in ["probabilities","predictions","confusion"]} for k,val in results.items()}
                        }
                        st.session_state["model_bundle"] = bundle
                        st.session_state["evaluation"] = results
                        st.session_state["test_truth"] = y_test
                        st.session_state["test_frame"] = X_test
                        st.session_state["training_target"] = target
                        st.session_state["training_features"] = features
                        status.success(f"Training complete. Champion: {champion}")
                    except Exception as e:
                        st.error(f"Training failed: {e}")

        if "evaluation" in st.session_state:
            results = st.session_state["evaluation"]
            st.markdown("#### Model comparison")
            metric_rows = []
            for name, r in results.items():
                metric_rows.append({
                    "Model": name, "Accuracy": r["accuracy"], "Precision": r["precision"],
                    "Recall": r["recall"], "F1-score": r["f1"],
                    "Balanced accuracy": r["balanced_accuracy"],
                    "Average precision": r["average_precision"]
                })
            comp = pd.DataFrame(metric_rows).set_index("Model")
            st.dataframe(comp.style.format("{:.3f}"), use_container_width=True)
            champion = st.session_state["model_bundle"]["champion"]
            st.success(f"Selected model: **{champion}** — selected using {selection_metric}.")
            rr = results[champion]
            m1,m2,m3,m4 = st.columns(4)
            with m1: metric_card("Test accuracy", f"{rr['accuracy']:.1%}", "Held-out test data")
            with m2: metric_card("Failure precision", f"{rr['precision']:.1%}", "Positive class")
            with m3: metric_card("Failure recall", f"{rr['recall']:.1%}", "Positive class")
            with m4: metric_card("Failure F1", f"{rr['f1']:.1%}", "Precision/recall balance")
            cm = rr["confusion"]
            cm_df = pd.DataFrame(cm, index=["Actual: class 0","Actual: class 1"],
                                 columns=["Predicted: class 0","Predicted: class 1"])
            st.markdown("#### Confusion matrix")
            fig = px.imshow(cm_df, text_auto=True, aspect="auto", color_continuous_scale="Teal",
                            title="Held-out test confusion matrix")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("#### Classification report")
            y_test = st.session_state["test_truth"]
            pred = rr["predictions"]
            report = classification_report(y_test, pred, target_names=["Class 0","Class 1"],
                                           output_dict=True, zero_division=0)
            st.dataframe(pd.DataFrame(report).T, use_container_width=True)
            if champion in ["Random Forest (balanced)", "Extra Trees (balanced)"]:
                fitted_model = st.session_state["model_bundle"]["model"]
                try:
                    feature_names = fitted_model.named_steps["prep"].get_feature_names_out()
                    importances = fitted_model.named_steps["model"].feature_importances_
                    imp = pd.DataFrame({"Feature":feature_names, "Importance":importances}).sort_values("Importance", ascending=False).head(15)
                    fig = px.bar(imp.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                                 title="Top model feature importances", color="Importance",
                                 color_continuous_scale="Teal")
                    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig, use_container_width=True)
                except Exception:
                    pass
            if st.button("💾 Save trained model bundle", use_container_width=True):
                joblib.dump(st.session_state["model_bundle"], ARTIFACT_PATH)
                st.success(f"Saved: {ARTIFACT_PATH.name}")

with tab_predict:
    st.markdown('<div class="section-title">Live machine assessment</div>', unsafe_allow_html=True)
    bundle = st.session_state.get("model_bundle")
    if bundle is None and ARTIFACT_PATH.exists():
        try:
            bundle = joblib.load(ARTIFACT_PATH)
            st.session_state["model_bundle"] = bundle
        except Exception:
            bundle = None
    if bundle is None:
        st.info("Train a model in the Model Lab tab first, then return here for live predictions.")
    else:
        st.caption(f"Active model: {bundle['champion']} · Target: {bundle['target']}")
        model = bundle["model"]
        features = bundle["features"]
        # Derive reasonable input defaults from the currently loaded data.
        with st.form("live_prediction_form"):
            inputs = {}
            columns = st.columns(2)
            for i, col in enumerate(features):
                series = df[col] if col in df.columns else pd.Series(dtype="object")
                with columns[i % 2]:
                    if pd.api.types.is_numeric_dtype(series):
                        med = float(series.median()) if series.notna().any() else 0.0
                        lo = float(series.min()) if series.notna().any() else med - 1
                        hi = float(series.max()) if series.notna().any() else med + 1
                        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
                            lo, hi = med - 1, med + 1
                        inputs[col] = st.number_input(col, value=med, min_value=lo, max_value=hi)
                    else:
                        opts = sorted(series.dropna().astype(str).unique().tolist()) if col in df.columns else []
                        if opts:
                            inputs[col] = st.selectbox(col, opts)
                        else:
                            inputs[col] = st.text_input(col)
            submitted = st.form_submit_button("Analyse machine condition", type="primary", use_container_width=True)
        if submitted:
            sample = pd.DataFrame([inputs], columns=features)
            proba = positive_probability(model, sample)[0]
            threshold_now = float(bundle["threshold"])
            pred_idx = int(proba >= threshold_now)
            labels = bundle["class_names"]
            pred_label = labels[pred_idx] if pred_idx < len(labels) else str(pred_idx)
            st.markdown("### Prediction result")
            x1,x2,x3 = st.columns(3)
            with x1: metric_card("Predicted class", str(pred_label), "Class label from training data")
            with x2: metric_card("Positive-class score", f"{proba:.1%}", "Model probability estimate")
            with x3: metric_card("Decision threshold", f"{threshold_now:.2f}", "Alert boundary")
            if pred_idx == 1:
                st.error("⚠️ Positive / failure class flagged. Inspect the machine and verify with operational procedures.")
            else:
                st.success("✓ Negative / no-failure class predicted. Continue normal monitoring.")
            st.caption("Probability is a model estimate, not a calibrated guarantee or a substitute for safety inspection.")

with tab_batch:
    st.markdown('<div class="section-title">Batch scoring</div>', unsafe_allow_html=True)
    bundle = st.session_state.get("model_bundle")
    if bundle is None and ARTIFACT_PATH.exists():
        try:
            bundle = joblib.load(ARTIFACT_PATH)
            st.session_state["model_bundle"] = bundle
        except Exception:
            bundle = None
    if bundle is None:
        st.info("Train and save a model in Model Lab before batch scoring.")
    else:
        batch_file = st.file_uploader("Upload a CSV containing the model input columns", type=["csv"], key="batch_csv")
        if batch_file is not None:
            batch_df = read_uploaded(batch_file)
            required = bundle["features"]
            missing_cols = [c for c in required if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Missing required feature columns: {missing_cols}")
            else:
                if st.button("Score uploaded records", type="primary"):
                    X_batch = batch_df[required].copy()
                    probs = positive_probability(bundle["model"], X_batch)
                    pred = (probs >= float(bundle["threshold"])).astype(int)
                    labels = bundle["class_names"]
                    output = batch_df.copy()
                    output["Predicted class"] = [labels[i] for i in pred]
                    output["Positive class probability"] = probs
                    output["Alert"] = np.where(pred == 1, "REVIEW", "NORMAL")
                    st.session_state["batch_output"] = output
                if "batch_output" in st.session_state:
                    scored = st.session_state["batch_output"]
                    n_alert = int((scored["Alert"] == "REVIEW").sum())
                    b1,b2,b3 = st.columns(3)
                    with b1: metric_card("Records scored", f"{len(scored):,}")
                    with b2: metric_card("Flagged records", f"{n_alert:,}", "Requires review")
                    with b3: metric_card("Flag rate", f"{n_alert/max(len(scored),1):.1%}")
                    st.dataframe(scored.head(100), use_container_width=True)
                    st.download_button("Download scored CSV", scored.to_csv(index=False).encode("utf-8"),
                                       "machine_failure_batch_predictions.csv", "text/csv")
