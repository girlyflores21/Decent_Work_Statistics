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
    ConfusionMatrixDisplay
)

st.set_page_config(page_title="Decent Work Statistics Analytics", layout="wide")
st.title("📊 Decent Work Statistics Analytics Suite")
st.markdown("Interactive Descriptive, Predictive & Classification Modeling Dashboard")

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
                "Social_Security_Coverage": social_sec
            })
    return pd.DataFrame(rows)

uploaded = st.sidebar.file_uploader("Upload Custom CSV (optional)", type=["csv"])
df = pd.read_csv(uploaded) if uploaded else load_data()

tab1, tab2, tab3 = st.tabs(["📈 Descriptive Analytics", "🔮 Predictive Regression", "🤖 Model Comparison"])

with tab1:
    regions = st.multiselect("Filter Regions", sorted(df["Region"].unique()), default=sorted(df["Region"].unique()))
    filtered = df[df["Region"].isin(regions)]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean Monthly Wage", f"₱{filtered['Avg_Monthly_Wage'].mean():,.2f}")
    c2.metric("Mean Employment Rate", f"{filtered['Employment_Rate'].mean():.2f}%")
    c3.metric("Mean Weekly Hours", f"{filtered['Avg_Weekly_Hours'].mean():.1f} hrs")
    c4.metric("Social Security Coverage", f"{filtered['Social_Security_Coverage'].mean():.1f}%")

    st.subheader("Regional Trends Over Time")
    metric_choice = st.selectbox("Select Indicator", [c for c in df.columns if c not in ["Region", "Year"]])
    pivot_df = filtered.pivot(index="Year", columns="Region", values=metric_choice)
    st.line_chart(pivot_df)
    st.dataframe(filtered, use_container_width=True)

with tab2:
    st.subheader("Linear Regression Forecast (Monthly Wage)")
    features = ["Region", "Year", "Employment_Rate", "Avg_Weekly_Hours", "Social_Security_Coverage"]
    X = df[features]
    y = df["Avg_Monthly_Wage"]
    reg = LinearRegression().fit(X, y)
    st.write(f"**Model R² Score:** `{reg.score(X, y):.4f}`")

    col_a, col_b, col_c = st.columns(3)
    in_reg = col_a.slider("Region", 1, 5, 3)
    in_yr = col_b.slider("Year", 1, 40, 32)
    in_hrs = col_c.slider("Weekly Hours", 30.0, 55.0, 40.0)
    pred_wage = reg.predict([[in_reg, in_yr, df["Employment_Rate"].mean(), in_hrs, df["Social_Security_Coverage"].mean()]])[0]
    st.success(f"Predicted Average Monthly Wage: **₱{pred_wage:,.2f}**")

with tab3:
    st.subheader("High Decent-Work Classification Benchmark")
    threshold = st.slider("High-Wage Classification Threshold (₱)", 20000, 38000, 29000, step=500)
    y_cls = (df["Avg_Monthly_Wage"] >= threshold).astype(int)
    X_cls = df[["Region", "Year", "Employment_Rate", "Avg_Weekly_Hours", "Informal_Employment_Pct", "Social_Security_Coverage"]]

    X_train, X_test, y_train, y_test = train_test_split(X_cls, y_cls, test_size=0.25, random_state=42, stratify=y_cls)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "SVM (RBF)": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier()
    }

    results = []
    roc_data = {}
    predictions_store = {}

    for name, m in models.items():
        m.fit(X_train_s, y_train)
        preds = m.predict(X_test_s)
        probs = m.predict_proba(X_test_s)[:, 1]
        auc = roc_auc_score(y_test, probs)

        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
            "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
            "F1-Score": round(f1_score(y_test, preds, zero_division=0), 4),
            "ROC-AUC": round(auc, 4)
        })

        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_data[name] = (fpr, tpr, auc)
        predictions_store[name] = preds

    st.dataframe(pd.DataFrame(results), use_container_width=True)

    st.divider()
    col_roc, col_cm = st.columns(2)

    with col_roc:
        st.subheader("ROC Curve Comparison")
        fig_roc, ax_roc = plt.subplots(figsize=(6, 4.5))
        for name, (fpr, tpr, auc) in roc_data.items():
            ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Random Guess (AUC = 0.500)")
        ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
        ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
        ax_roc.set_title("Receiver Operating Characteristic (ROC)")
        ax_roc.legend(loc="lower right", fontsize="small")
        ax_roc.grid(alpha=0.3)
        st.pyplot(fig_roc)

    with col_cm:
        st.subheader("Confusion Matrix")
        selected_model = st.selectbox("Select Model for Matrix", list(models.keys()))
        cm = confusion_matrix(y_test, predictions_store[selected_model])
        fig_cm, ax_cm = plt.subplots(figsize=(6, 4.5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Standard Wage (0)", "High Wage (1)"])
        disp.plot(ax=ax_cm, cmap="Blues", colorbar=False)
        ax_cm.set_title(f"Confusion Matrix — {selected_model}")
        st.pyplot(fig_cm)
