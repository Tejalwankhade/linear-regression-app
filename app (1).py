import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# sklearn imports
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plt

st.set_page_config(page_title="Linear Regression Studio", page_icon="📈", layout="wide")

st.title("📈 Linear Regression Studio")
st.caption("Train, evaluate, and deploy a Linear Regression model—in your browser.")

# ----------------------- Helpers -----------------------
def _make_onehot():
    \"\"\"Create OneHotEncoder that works on both old/new sklearn versions.\"\"\"
    try:
        # sklearn >= 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        # sklearn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def build_preprocess_pipeline(num_cols, cat_cols):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", _make_onehot()),
    ])
    pre = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
    return pre

def train_model(df, target, test_size=0.2, random_state=42):
    X = df.drop(columns=[target])
    y = df[target]

    num_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    pre = build_preprocess_pipeline(num_cols, cat_cols)
    model = Pipeline([
        ("preprocess", pre),
        ("linreg", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = {
        "R2": r2_score(y_test, preds),
        "MAE": mean_absolute_error(y_test, preds),
        "MSE": mean_squared_error(y_test, preds),
        "RMSE": mean_squared_error(y_test, preds, squared=False),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "num_features": len(num_cols),
        "cat_features": len(cat_cols),
    }
    return model, (X_test, y_test, preds), metrics, num_cols, cat_cols

def residual_plot(y_true, y_pred):
    residuals = y_true - y_pred
    fig, ax = plt.subplots()
    ax.scatter(y_pred, residuals, alpha=0.6)
    ax.axhline(0, linestyle="--")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residuals (y - ŷ)")
    ax.set_title("Residuals vs Predicted")
    st.pyplot(fig)

def download_pickle_button(obj, filename):
    data = pickle.dumps(obj)
    st.download_button("💾 Download trained model", data=data, file_name=filename)

# ----------------------- Sidebar -----------------------
with st.sidebar:
    st.header("Project")
    st.markdown("Upload a CSV, pick your **target column**, train, evaluate, and then **download** the model.")
    st.divider()
    st.markdown("**Optional:** Load an existing model `.pkl` to predict on new data.")
    uploaded_model = st.file_uploader("Load pre-trained model (.pkl)", type=["pkl"], key="model")

# ----------------------- Data Upload -----------------------
st.subheader("1) Upload dataset (.csv)")
data_file = st.file_uploader("Choose a CSV file", type=["csv"], key="data")
df = None

if data_file is not None:
    try:
        df = pd.read_csv(data_file)
        st.success(f"Loaded dataset with shape {df.shape}")
        st.dataframe(df.head(), use_container_width=True)
    except Exception as e:
        st.error("Could not read the CSV. Make sure it is a valid comma-separated file.")
        st.exception(e)

# ----------------------- Training -----------------------
st.subheader("2) Configure & Train")
if df is not None:
    cols = df.columns.tolist()
    target = st.selectbox("Select target column (the value to predict)", options=cols, index=len(cols)-1 if cols else 0)
    test_size = st.slider("Test size (for train/test split)", 0.05, 0.5, 0.2, 0.05)
    random_state = st.number_input("Random state", min_value=0, max_value=9999, value=42, step=1)

    if st.button("🚀 Train model", type="primary"):
        with st.spinner("Training..."):
            model, test_bundle, metrics, num_cols, cat_cols = train_model(df, target, test_size, random_state)
            X_test, y_test, preds = test_bundle

        st.success("Model trained!")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R²", f"{metrics['R2']:.4f}")
        c2.metric("MAE", f"{metrics['MAE']:.4f}")
        c3.metric("RMSE", f"{metrics['RMSE']:.4f}")
        c4.metric("Test rows", f"{metrics['n_test']}")

        st.markdown("**Feature summary**")
        st.write(f"- Numeric features: {num_cols}")
        st.write(f"- Categorical features: {cat_cols}")

        st.markdown("**Residual plot**")
        residual_plot(y_test, preds)

        # Persist model to session
        st.session_state["trained_model"] = model
        st.session_state["target_name"] = target

# ----------------------- Download / Save -----------------------
st.subheader("3) Save or Load model")
if "trained_model" in st.session_state:
    download_pickle_button(st.session_state["trained_model"], "linear_regression_model.pkl")
    st.info("Keep this `.pkl` along with `requirements.txt` when deploying.")

elif uploaded_model is not None:
    try:
        model = pickle.loads(uploaded_model.read())
        st.session_state["trained_model"] = model
        st.success("Loaded pre-trained model from sidebar.")
    except Exception as e:
        st.error("Could not load the uploaded model.")
        st.exception(e)

# ----------------------- Predict -----------------------
st.subheader("4) Predict")
if "trained_model" in st.session_state:
    st.markdown("Upload **new data** (CSV) with the same feature columns used for training (without the target).")
    pred_file = st.file_uploader("New data for prediction (.csv)", type=["csv"], key="pred")
    if pred_file is not None:
        try:
            new_df = pd.read_csv(pred_file)
            preds = st.session_state["trained_model"].predict(new_df)
            out = new_df.copy()
            out["prediction"] = preds
            st.success("Predictions generated! Preview below:")
            st.dataframe(out.head(), use_container_width=True)

            # Download predictions
            csv_bytes = out.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download predictions CSV", data=csv_bytes, file_name="predictions.csv")
        except Exception as e:
            st.error("Prediction failed. Ensure columns match those used during training.")
            st.exception(e)
else:
    st.info("Train a model above or load a `.pkl` in the sidebar to enable prediction.")
