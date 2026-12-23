import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

TARGET = "GDP"
MIN_ROWS = 10
MAX_YEARS_AHEAD = 10

# ========== PAGE SETUP ==========
st.set_page_config(page_title="GDP Predictor", layout="wide")
st.title("📊 GDP Analysis & Prediction Tool")
st.markdown("---")

# ========== SIDEBAR ==========
with st.sidebar:
    st.header("📁 Load Data")
    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])

    st.markdown("---")
    st.header("🔮 Predict GDP")
    year = st.number_input("Enter Year", min_value=1970, max_value=2100,
                           value=2025, step=1)
    predict_clicked = st.button("🎯 Predict GDP", type="primary")

    st.markdown("---")
    train_clicked = st.button("🔄 Train Model")

if uploaded_file is None:
    st.info("📂 Please upload a CSV file to begin")
    st.stop()

# Forget the old model and results when a new file is uploaded
if st.session_state.get("file_id") != uploaded_file.file_id:
    for key in ["model", "scaler", "features", "results", "predict_year"]:
        st.session_state.pop(key, None)
    st.session_state["file_id"] = uploaded_file.file_id

if predict_clicked:
    st.session_state["predict_year"] = int(year)


# ========== LOAD & CLEAN DATA ==========
def to_number(column):
    """Convert text such as '1,234' to numbers; invalid values become NaN."""
    text = column.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(text, errors="coerce")


try:
    raw_df = pd.read_csv(uploaded_file)
except Exception as error:
    st.error(f"Could not read the CSV file: {error}")
    st.stop()

raw_df.columns = raw_df.columns.str.strip()

if not {"Year", TARGET}.issubset(raw_df.columns):
    st.error("CSV must contain 'Year' and 'GDP' columns.")
    st.stop()

df = raw_df.copy()
df["Year"] = to_number(df["Year"])
df[TARGET] = to_number(df[TARGET])

# Convert other columns only if all their filled values are numbers
for col in df.columns.drop(["Year", TARGET]):
    converted = to_number(df[col])
    if converted.notna().sum() == df[col].notna().sum():
        df[col] = converted

df = df.dropna(axis=1, how="all")
numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                if c != "Year"]

# Columns with "GDP" in the name are likely derived from GDP (data leakage)
leaky = [c for c in numeric_cols if c != TARGET and "gdp" in c.lower()]
features = [c for c in numeric_cols if c != TARGET and c not in leaky]

if not features or TARGET not in numeric_cols:
    st.error("CSV needs a numeric GDP column and at least one numeric feature.")
    st.stop()

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["Year", TARGET] + features)
df = df.sort_values("Year").reset_index(drop=True)
df["Year"] = df["Year"].astype(int)

if df["Year"].duplicated().any():
    st.error("Each year must appear only once in the CSV.")
    st.stop()

if len(df) < MIN_ROWS:
    st.error(f"At least {MIN_ROWS} complete rows are needed.")
    st.stop()


# ========== HELPERS ==========
def train_model():
    X, y = df[features], df[TARGET]

    # Time-based split: train on earlier years, test on later years
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    st.session_state["model"] = model
    st.session_state["scaler"] = scaler
    st.session_state["features"] = features
    st.session_state["results"] = {
        "train_r2": model.score(X_train_scaled, y_train),
        "test_r2": r2_score(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "last_train_year": int(df.loc[X_train.index, "Year"].max()),
    }


def estimate_features(target_year):
    """Extend each feature from the first and latest year in the data."""
    first, last = df.iloc[0], df.iloc[-1]
    span = last["Year"] - first["Year"]
    years_ahead = target_year - last["Year"]
    future = {}

    for feature in features:
        start, end = first[feature], last[feature]
        if (df[feature] > 0).all():
            # Compound annual growth rate
            rate = (end / start) ** (1 / span) - 1
            future[feature] = end * (1 + rate) ** years_ahead
        else:
            # Average yearly change, safe for zero or negative values
            future[feature] = end + (end - start) / span * years_ahead

    return pd.DataFrame([future])


def predict(X):
    scaled = st.session_state["scaler"].transform(X)
    return st.session_state["model"].predict(scaled)[0]


if train_clicked:
    with st.spinner("Training model..."):
        train_model()
    st.sidebar.success("✅ Model trained!")

# ========== MAIN CONTENT ==========
tab1, tab2, tab3, tab4 = st.tabs(
    ["📋 Data", "📊 Statistics", "🎯 Predictions", "📈 Model"]
)

with tab1:
    st.subheader("Data Preview")
    st.write(f"**Rows:** {len(df)} | **Columns:** {len(df.columns)}")
    removed = len(raw_df) - len(df)
    if removed:
        st.warning(f"{removed} incomplete or invalid rows were removed.")
    st.dataframe(df)

with tab2:
    st.subheader("Descriptive Statistics")
    stats_df = df[numeric_cols].describe().T
    stats_df["variance"] = df[numeric_cols].var()
    stats_df["mode"] = df[numeric_cols].mode().iloc[0]
    st.dataframe(stats_df.style.format("{:.2f}"))
    st.caption("If all values in a column are unique, its mode is not meaningful.")

with tab3:
    st.subheader("GDP Prediction")
    chosen = st.session_state.get("predict_year")

    if chosen is None:
        st.info("Enter a year and click Predict GDP.")
    elif "model" not in st.session_state:
        st.warning("⚠️ Please train the model first!")
    elif chosen in df["Year"].values:
        row = df[df["Year"] == chosen]
        actual = row[TARGET].iloc[0]
        predicted = predict(row[features])

        col1, col2, col3 = st.columns(3)
        col1.metric(f"Actual GDP ({chosen})", f"₹{actual:,.2f}")
        col2.metric("Predicted GDP", f"₹{predicted:,.2f}")
        if actual != 0:
            error_pct = abs(actual - predicted) / abs(actual) * 100
            col3.metric("Percentage Error", f"{error_pct:.2f}%")

        if chosen <= st.session_state["results"]["last_train_year"]:
            st.caption("This year was used for training, so the error may look "
                       "better than it would for unseen data.")
    elif chosen < df["Year"].max():
        st.warning(f"{chosen} is not in the dataset.")
    elif chosen - df["Year"].max() > MAX_YEARS_AHEAD:
        st.warning(f"Please choose a year up to "
                   f"{df['Year'].max() + MAX_YEARS_AHEAD}.")
    else:
        predicted = predict(estimate_features(chosen))
        st.success(f"💰 Estimated GDP for {chosen}: ₹{predicted:,.2f}")
        st.info(f"Rough estimate assuming past trends continue for "
                f"{chosen - df['Year'].max()} year(s) after {df['Year'].max()}.")

with tab4:
    st.subheader("Model Training")
    if leaky:
        st.info(f"Excluded to avoid data leakage: {', '.join(leaky)}")

    if "results" not in st.session_state:
        st.info("Click Train Model in the sidebar.")
    else:
        results = st.session_state["results"]
        col1, col2, col3 = st.columns(3)
        col1.metric("Training R²", f"{results['train_r2']:.4f}")
        col2.metric("Testing R²", f"{results['test_r2']:.4f}")
        col3.metric("Testing RMSE", f"{results['rmse']:,.0f}")

        st.subheader("Model Coefficients (standardized)")
        coefficients = pd.DataFrame({
            "Feature": st.session_state["features"],
            "Coefficient": st.session_state["model"].coef_,
        }).sort_values("Coefficient", key=abs, ascending=False)
        st.dataframe(coefficients)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(coefficients["Feature"], coefficients["Coefficient"])
        ax.invert_yaxis()
        ax.set_xlabel("Coefficient")
        ax.set_title("Model Coefficients")
        st.pyplot(fig)
        plt.close(fig)
