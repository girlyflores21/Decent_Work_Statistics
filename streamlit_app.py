import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# Color palette constants shared across banner, cards, and charts
BG_COLOR = "#F5F4FB"
SURFACE_COLOR = "#FFFFFF"
INDIGO_DARK = "#1E1B4B"
INDIGO_ACCENT = "#4F46E5"
CORAL_ACCENT = "#F97316"
CORAL_LIGHT = "#FDBA74"
TEXT_DARK = "#1E1B4B"
TEXT_MUTED = "#4C4978"

st.set_page_config(page_title="Decent Work Statistics Analytics", layout="wide")

st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: {BG_COLOR};
            color: {TEXT_DARK};
        }}
        [data-testid="stSidebar"] {{
            background-color: {INDIGO_DARK};
        }}
        [data-testid="stSidebar"] * {{
            color: #F8FAFC;
        }}
        .dashboard-header {{
            background: linear-gradient(120deg, {INDIGO_DARK} 0%, {INDIGO_ACCENT} 62%, {CORAL_ACCENT} 100%);
            padding: 24px 28px;
            border-radius: 14px;
            border-left: 6px solid {CORAL_LIGHT};
            box-shadow: 0 4px 14px rgba(30, 27, 75, 0.14);
            margin-bottom: 18px;
        }}
        .dashboard-header h1 {{
            margin: 0;
            font-size: 1.95rem;
            font-weight: 700;
            color: #FFFFFF;
        }}
        .dashboard-header .subtitle {{
            margin: 6px 0 14px 0;
            font-size: 0.98rem;
            color: #E0E7FF;
        }}
        .dataset-name-box {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background-color: rgba(249, 115, 22, 0.22);
            border: 1px solid {CORAL_LIGHT};
            color: #FFF7ED;
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.9rem;
            font-weight: 600;
        }}
        div[data-testid="stMetric"] {{
            background-color: {SURFACE_COLOR};
            padding: 14px 18px;
            border-radius: 12px;
            border-top: 3px solid {INDIGO_ACCENT};
            box-shadow: 0 2px 8px rgba(30, 27, 75, 0.06);
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: {SURFACE_COLOR};
            border-radius: 8px 8px 0 0;
            padding: 8px 16px;
            color: {TEXT_MUTED};
            font-weight: 600;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {INDIGO_ACCENT} !important;
            color: #FFFFFF !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    rng = np.random.default_rng(42)
    rows = []
    for region in range(1, 6):
        base_wage = 18000 + region * 2400
        base_emp = 88.0 + region * 1.1
        for year in range(1, 32):
            hours = round(41.5 - region * 0.4 + rng.normal(0, 1.4), 1)
            emp_rate = round(min(98.5, base_emp + year * 0.12 + rng.normal(0, 1.2)), 2)
            unemp_rate = round(max(1.5, 100.0 - emp_rate), 2)
            wage = round(base_wage + year * 480 + (hours - 40) * 320 + rng.normal(0, 950), 2)
            informal = round(max(5.0, 48.0 - region * 3.5 - year * 0.45 + rng.normal(0, 2.1)), 2)
            social_sec = round(min(96.0, 42.0 + region * 4.2 + year * 0.65 + rng.normal(0, 2.3)), 2)
            rows.append({
                "Region": region,
                "Year": year,
                "Employment_Rate": emp_rate,
                "Unemployment_Rate": unemp_rate,
                "Avg_Weekly_Hours": hours,
                "Avg_Monthly_Wage": wage,
                "Informal_Employment_Pct": informal,
                "Social_Security_Coverage": social_sec,
            })
    return pd.DataFrame(rows)


def run_classification_benchmark(dataframe, threshold):
    y_cls = (dataframe["Avg_Monthly_Wage"] >= threshold).astype(int)
    feature_cols = [
        "Region",
        "Year",
        "Employment_Rate",
        "Avg_Weekly_Hours",
        "Informal_Employment_Pct",
        "Social_Security_Coverage",
    ]
    X_cls = dataframe[feature_cols]

    can_stratify = y_cls.nunique() > 1 and y_cls.value_counts().min() >= 2
    X_train, X_test, y_train, y_test = train_test_split(
        X_cls,
        y_cls,
        test_size=0.25,
        random_state=42,
        stratify=y_cls if can_stratify else None,
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "SVM (RBF)": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier(),
    }

    results = []
    roc_data = {}
    predictions_store = {}
    has_two_classes = y_test.nunique() > 1

    for name, m in models.items():
        m.fit(X_train_s, y_train)
        preds = m.predict(X_test_s)
        probs = m.predict_proba(X_test_s)[:, 1]

        auc_val = round(roc_auc_score(y_test, probs), 4) if has_two_classes else None
        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
            "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
            "F1-Score": round(f1_score(y_test, preds, zero_division=0), 4),
            "ROC-AUC": auc_val if auc_val is not None else "N/A",
        })

        if has_two_classes:
            fpr, tpr, _ = roc_curve(y_test, probs)
            roc_data[name] = (fpr, tpr, auc_val)

        predictions_store[name] = preds

    return pd.DataFrame(results), roc_data, predictions_store, y_test, has_two_classes


uploaded = st.sidebar.file_uploader("Upload Custom CSV (optional)", type=["csv"])
df = pd.read_csv(uploaded) if uploaded else load_data()
dataset_label = uploaded.name if uploaded else "Decent Work Statistics Dataset (Built-in)"

st.markdown(
    f"""
    <div class="dashboard-header">
        <h1>📊 Decent Work Statistics Analytics Suite</h1>
        <div class="subtitle">Interactive Descriptive, Predictive &amp; Classification Modeling Dashboard</div>
        <div class="dataset-name-box">🗂️ Dataset: {dataset_label}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Descriptive Analytics",
    "🔮 Predictive Regression",
    "🤖 Model Comparison",
    "📉 ROC Curve",
])

# ---------------------------------------------------------
# TAB 1: DESCRIPTIVE ANALYTICS
# ---------------------------------------------------------
with tab1:
    regions = st.multiselect(
        "Filter Regions",
        sorted(df["Region"].unique()),
        default=sorted(df["Region"].unique()),
    )
    filtered = df[df["Region"].isin(regions)] if regions else df.iloc[0:0]

    if filtered.empty:
        st.warning("Please select at least one region to display analytics.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean Monthly Wage", f"₱{filtered['Avg_Monthly_Wage'].mean():,.2f}")
        c2.metric("Mean Employment Rate", f"{filtered['Employment_Rate'].mean():.2f}%")
        c3.metric("Mean Weekly Hours", f"{filtered['Avg_Weekly_Hours'].mean():.1f} hrs")
        c4.metric("Social Security Coverage", f"{filtered['Social_Security_Coverage'].mean():.1f}%")

        st.subheader("Regional Trends Over Time")
        metric_choice = st.selectbox(
            "Select Indicator",
            [c for c in df.columns if c not in ["Region", "Year"]],
        )
        pivot_df = filtered.pivot_table(index="Year", columns="Region", values=metric_choice, aggfunc="mean")
        st.line_chart(pivot_df)
        st.dataframe(filtered, use_container_width=True)

# ---------------------------------------------------------
# TAB 2: PREDICTIVE REGRESSION
# ---------------------------------------------------------
with tab2:
    st.subheader("Linear Regression Forecast (Monthly Wage)")
    features = ["Region", "Year", "Employment_Rate", "Avg_Weekly_Hours", "Social_Security_Coverage"]
    X = df[features]
    y = df["Avg_Monthly_Wage"]

    if len(df) >= 5:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
        eval_model = LinearRegression().fit(X_tr, y_tr)
        y_te_pred = eval_model.predict(X_te)
        r2_val = r2_score(y_te, y_te_pred)
        mae_val = mean_absolute_error(y_te, y_te_pred)
        rmse_val = float(np.sqrt(mean_squared_error(y_te, y_te_pred)))
    else:
        r2_val, mae_val, rmse_val = 0.0, 0.0, 0.0

    # Fit on full dataset for forecasting
    reg = LinearRegression().fit(X, y)

    m1, m2, m3 = st.columns(3)
    m1.metric("Test R² Score", f"{r2_val:.4f}")
    m2.metric("Test MAE", f"₱{mae_val:,.2f}")
    m3.metric("Test RMSE", f"₱{rmse_val:,.2f}")

    min_reg = int(df["Region"].min())
    max_reg = int(df["Region"].max())
    default_reg = min(max(3, min_reg), max_reg)

    min_yr = int(df["Year"].min())
    max_yr = max(int(df["Year"].max()), 40)
    default_yr = min(max(32, min_yr), max_yr)

    col_a, col_b, col_c = st.columns(3)
    if min_reg < max_reg:
        in_reg = col_a.slider("Region", min_reg, max_reg, default_reg)
    else:
        in_reg = min_reg
        col_a.info(f"Region: {in_reg}")

    in_yr = col_b.slider("Year", min_yr, max_yr, default_yr)
    in_hrs = col_c.slider("Weekly Hours", 30.0, 55.0, 40.0)

    input_row = pd.DataFrame([{
        "Region": in_reg,
        "Year": in_yr,
        "Employment_Rate": df["Employment_Rate"].mean(),
        "Avg_Weekly_Hours": in_hrs,
        "Social_Security_Coverage": df["Social_Security_Coverage"].mean(),
    }])
    pred_wage = float(reg.predict(input_row)[0])
    st.success(f"Predicted Average Monthly Wage: **₱{pred_wage:,.2f}**")

    st.subheader("Wage Trajectory Forecast Across Years")
    traj_years = list(range(min_yr, max_yr + 1))
    traj_df = pd.DataFrame({
        "Region": [in_reg] * len(traj_years),
        "Year": traj_years,
        "Employment_Rate": [df["Employment_Rate"].mean()] * len(traj_years),
        "Avg_Weekly_Hours": [in_hrs] * len(traj_years),
        "Social_Security_Coverage": [df["Social_Security_Coverage"].mean()] * len(traj_years),
    })
    traj_df["Predicted_Wage"] = reg.predict(traj_df)

    fig_reg, ax_reg = plt.subplots(figsize=(8, 3.8))
    fig_reg.patch.set_facecolor(SURFACE_COLOR)
    ax_reg.set_facecolor("#FAF9FF")
    ax_reg.plot(
        traj_df["Year"],
        traj_df["Predicted_Wage"],
        lw=2,
        color=INDIGO_ACCENT,
        label=f"Predicted Wage (Region {in_reg}, {in_hrs:.1f} hrs/wk)",
    )
    ax_reg.scatter([in_yr], [pred_wage], zorder=5, color=CORAL_ACCENT, label=f"Selected Year {in_yr}: ₱{pred_wage:,.0f}")
    ax_reg.set_xlabel("Year")
    ax_reg.set_ylabel("Monthly Wage (₱)")
    ax_reg.set_title("Linear Regression Wage Forecast")
    ax_reg.legend(fontsize="small")
    ax_reg.grid(alpha=0.3)
    st.pyplot(fig_reg)

# ---------------------------------------------------------
# TAB 3: MODEL COMPARISON
# ---------------------------------------------------------
with tab3:
    st.subheader("High Decent-Work Classification Benchmark")
    min_w = int(df["Avg_Monthly_Wage"].min())
    max_w = int(df["Avg_Monthly_Wage"].max())
    default_t = min(max(29000, min_w), max_w)

    if min_w < max_w:
        threshold = st.slider("High-Wage Classification Threshold (₱)", min_w, max_w, default_t, step=500)
    else:
        threshold = min_w
        st.info(f"Wage Threshold: ₱{threshold:,}")

    results_df, _, predictions_store, y_test_cls, _ = run_classification_benchmark(df, threshold)
    st.dataframe(results_df, use_container_width=True)

    st.divider()
    st.subheader("Confusion Matrix")
    selected_model = st.selectbox("Select Model for Confusion Matrix", list(predictions_store.keys()), key="cm_model")
    cm = confusion_matrix(y_test_cls, predictions_store[selected_model], labels=[0, 1])
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4))
    fig_cm.patch.set_facecolor(SURFACE_COLOR)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Standard Wage (0)", "High Wage (1)"])
    disp.plot(ax=ax_cm, cmap="Purples", colorbar=False)
    ax_cm.set_title(f"Confusion Matrix — {selected_model}")
    st.pyplot(fig_cm)

# ---------------------------------------------------------
# TAB 4: SEPARATE ROC CURVE VIEW
# ---------------------------------------------------------
with tab4:
    st.subheader("ROC Curve Comparison")
    st.markdown("Dedicated ROC Curve view for the high-wage classification models.")

    if min_w < max_w:
        roc_threshold = st.slider(
            "Classification Threshold for ROC Curve (₱)",
            min_w,
            max_w,
            default_t,
            step=500,
            key="roc_threshold_slider",
        )
    else:
        roc_threshold = min_w

    _, roc_data, _, _, has_two_classes = run_classification_benchmark(df, roc_threshold)

    if not has_two_classes or not roc_data:
        st.warning("Both classes (0 and 1) must be present in the test split to compute ROC curves. Try adjusting the wage threshold.")
    else:
        selected_roc_models = st.multiselect(
            "Select Models to Plot on ROC Curve",
            list(roc_data.keys()),
            default=list(roc_data.keys()),
            key="roc_models_select",
        )

        if not selected_roc_models:
            st.info("Select at least one model above to view its ROC curve.")
        else:
            fig_roc, ax_roc = plt.subplots(figsize=(7.5, 4.8))
            fig_roc.patch.set_facecolor(SURFACE_COLOR)
            ax_roc.set_facecolor("#FAF9FF")
            roc_colors = [INDIGO_ACCENT, CORAL_ACCENT, "#0EA5E9", "#10B981", "#E11D48"]
            for idx, name in enumerate(selected_roc_models):
                fpr, tpr, auc_val = roc_data[name]
                ax_roc.plot(
                    fpr,
                    tpr,
                    lw=2,
                    color=roc_colors[idx % len(roc_colors)],
                    label=f"{name} (AUC = {auc_val:.3f})",
                )
            ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Random Guess (AUC = 0.500)")
            ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
            ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
            ax_roc.set_title("Receiver Operating Characteristic (ROC) Curve")
            ax_roc.legend(loc="lower right", fontsize="small")
            ax_roc.grid(alpha=0.3)
            st.pyplot(fig_roc)
