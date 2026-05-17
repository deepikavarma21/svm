import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# ─────────────────────────────────────────────────────
# PAGE SETTINGS
# ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="SVR Predictor",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 SVR Regression Predictor")
st.markdown("Upload your dataset, train the model, and predict values instantly.")

# ─────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────
if "trained" not in st.session_state:
    st.session_state.trained = False

# ─────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────
st.sidebar.header("📂 Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is None:
    st.info("👈 Please upload a CSV file from the sidebar.")
    st.stop()

# Read dataset
raw_data = pd.read_csv(uploaded_file)

# Numeric columns only
numeric_data = raw_data.select_dtypes(include=[np.number])

if numeric_data.shape[1] == 0:
    st.error("No numeric columns found in the uploaded CSV.")
    st.stop()

if len(raw_data) < 5:
    st.warning("Dataset has very few rows; model quality may be poor.")

st.sidebar.header("⚙️ Model Settings")

all_cols = numeric_data.columns.tolist()

target = st.sidebar.selectbox(
    "Select Target Column",
    all_cols,
    index=len(all_cols)-1
)

features = st.sidebar.multiselect(
    "Select Feature Columns",
    [c for c in all_cols if c != target],
    default=[c for c in all_cols if c != target]
)

if len(features) == 0:
    st.error("Select at least one feature column.")
    st.stop()

model_choice = st.sidebar.selectbox(
    "Choose Model",
    ["SVR", "Linear Regression"]
)

if model_choice == "SVR":
    kernel = st.sidebar.selectbox(
        "Kernel",
        ["rbf", "linear", "poly", "sigmoid"]
    )

    C = st.sidebar.slider(
        "C Value",
        0.1,
        100.0,
        1.0
    )

    epsilon = st.sidebar.slider(
        "Epsilon",
        0.01,
        1.0,
        0.1
    )

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.4,
    0.2
)

scale_data = st.sidebar.checkbox(
    "Scale Data",
    value=True
)

# ─────────────────────────────────────────────────────
# OUTLIER REMOVAL
# ─────────────────────────────────────────────────────
Q1 = numeric_data.quantile(0.25)
Q3 = numeric_data.quantile(0.75)

IQR = Q3 - Q1

mask = ~(
    (numeric_data < (Q1 - 1.5 * IQR)) |
    (numeric_data > (Q3 + 1.5 * IQR))
).any(axis=1)

clean_data = numeric_data[mask]

if len(clean_data) < 5:
    st.error(
        "After outlier removal there are too few rows to train. "
        "Try a different dataset or disable cleaning by adjusting the file."
    )
    st.stop()

# Ensure there are enough samples for train/test split
if len(clean_data) * test_size < 2:
    st.error("Test set too small after cleaning. Increase dataset size or adjust Test Size.")
    st.stop()

# ─────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "📊 Dataset",
    "🏋️ Train Model",
    "🎯 Predict"
])

# ─────────────────────────────────────────────────────
# TAB 1 — DATASET
# ─────────────────────────────────────────────────────
with tab1:

    st.subheader("Dataset Preview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", len(raw_data))
    col2.metric("After Cleaning", len(clean_data))
    col3.metric("Features", len(features))

    st.dataframe(clean_data.head(20), use_container_width=True)

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(8,5))

    corr = clean_data.corr()

    cax = ax.imshow(
        corr.values,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    fig.colorbar(cax)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45)

    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)

    st.pyplot(fig)

# ─────────────────────────────────────────────────────
# TAB 2 — TRAIN MODEL
# ─────────────────────────────────────────────────────
with tab2:

    st.subheader("Train Model")

    if st.button("🚀 Train"):

        X = clean_data[features].values
        y = clean_data[target].values

        if X.shape[0] < 5:
            st.error("Not enough rows to train after preprocessing.")
            st.stop()

        if X.shape[1] == 0:
            st.error("No feature columns selected.")
            st.stop()

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42
        )

        scaler = None

        if scale_data:
            scaler = StandardScaler()

            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        # Model
        if model_choice == "SVR":
            model = SVR(
                kernel=kernel,
                C=C,
                epsilon=epsilon
            )
        else:
            model = LinearRegression()

        # Train
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)

        # Metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        # Save
        st.session_state.model = model
        st.session_state.scaler = scaler
        st.session_state.features = features
        st.session_state.target = target
        st.session_state.trained = True
        st.session_state.y_test = y_test
        st.session_state.y_pred = y_pred

        st.success("✅ Model Trained Successfully!")

        c1, c2, c3 = st.columns(3)

        c1.metric("MSE", f"{mse:.4f}")
        c2.metric("RMSE", f"{rmse:.4f}")
        c3.metric("R² Score", f"{r2:.4f}")

    if st.session_state.trained:

        st.subheader("Actual vs Predicted")

        fig2, ax2 = plt.subplots(figsize=(7,4))

        ax2.scatter(
            st.session_state.y_test,
            st.session_state.y_pred,
            alpha=0.6
        )

        min_val = min(
            st.session_state.y_test.min(),
            st.session_state.y_pred.min()
        )

        max_val = max(
            st.session_state.y_test.max(),
            st.session_state.y_pred.max()
        )

        ax2.plot(
            [min_val, max_val],
            [min_val, max_val],
            "r--"
        )

        ax2.set_xlabel("Actual")
        ax2.set_ylabel("Predicted")

        st.pyplot(fig2)

# ─────────────────────────────────────────────────────
# TAB 3 — PREDICT
# ─────────────────────────────────────────────────────
with tab3:

    if not st.session_state.trained:

        st.warning("⚠️ Train the model first.")

    else:

        st.subheader("Enter Input Values")

        input_values = {}

        cols = st.columns(3)

        for i, feat in enumerate(st.session_state.features):

            mean_val = float(clean_data[feat].mean())

            with cols[i % 3]:

                input_values[feat] = st.number_input(
                    feat,
                    value=round(mean_val, 2)
                )

        if st.button("🎯 Predict Value"):

            input_array = np.array([
                [input_values[f] for f in st.session_state.features]
            ])

            if st.session_state.scaler is not None:
                input_array = st.session_state.scaler.transform(input_array)

            prediction = st.session_state.model.predict(input_array)[0]

            st.success(
                f"### Predicted {st.session_state.target} = {prediction:.4f}"
            )

            st.dataframe(
                pd.DataFrame([input_values]),
                use_container_width=True
            )