"""
Loan Approval Prediction App
Decision Tree Classifier · scikit-learn pipeline
Features: Age, Income, Credit_Score, Loan_Amount, Employment_Type, Dependents
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Approval · ML Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

html, body, [class*="css"]        { font-family: 'DM Mono', monospace; }
h1, h2, h3, h4                    { font-family: 'Syne', sans-serif !important; }

.stApp                            { background: #0d0f14; color: #e8e6e0; }

[data-testid="stSidebar"]         { background: #12151c !important; border-right: 1px solid #1e2330; }
[data-testid="stSidebar"] *       { color: #c8c6c0 !important; }

div[data-testid="metric-container"] {
    background: #161a24; border: 1px solid #1e2330;
    border-radius: 10px; padding: 16px 20px;
}
div[data-testid="metric-container"] label {
    color: #7a8099 !important; font-size: 0.72rem;
    letter-spacing: 0.1em; text-transform: uppercase;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #e8e6e0 !important; font-family: 'Syne', sans-serif; font-size: 1.9rem;
}

.stButton > button {
    background: #2563eb; color: #fff; border: none;
    border-radius: 8px; font-family: 'Syne', sans-serif;
    font-weight: 700; letter-spacing: 0.04em;
    padding: 0.55rem 1.6rem; transition: background 0.2s;
}
.stButton > button:hover { background: #1d4ed8; color: #fff; }

.stTabs [data-baseweb="tab-list"] {
    background: #161a24; border-radius: 8px; padding: 4px; gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent; border-radius: 6px; color: #7a8099;
    font-family: 'Syne', sans-serif; font-size: 0.82rem;
    letter-spacing: 0.06em; text-transform: uppercase;
}
.stTabs [aria-selected="true"] { background: #2563eb !important; color: #fff !important; }

hr { border-color: #1e2330; }

.approved {
    background: linear-gradient(135deg, #052e16 0%, #14532d 100%);
    border: 1px solid #166534; border-left: 4px solid #22c55e;
    border-radius: 10px; padding: 20px 24px; margin: 12px 0;
}
.rejected {
    background: linear-gradient(135deg, #1c0505 0%, #450a0a 100%);
    border: 1px solid #7f1d1d; border-left: 4px solid #ef4444;
    border-radius: 10px; padding: 20px 24px; margin: 12px 0;
}
.result-label { font-family: 'Syne', sans-serif; font-size: 1.4rem; font-weight: 800; margin-bottom: 4px; }
.result-sub   { font-size: 0.78rem; color: #9ca3af; letter-spacing: 0.05em; }

.info-box {
    background: #161a24; border: 1px solid #1e2330; border-radius: 10px;
    padding: 16px 20px; margin: 8px 0; font-size: 0.82rem; color: #9ca3af;
}
.section-tag {
    display: inline-block; background: #1e2330; color: #2563eb;
    font-family: 'Syne', sans-serif; font-size: 0.7rem; font-weight: 700;
    letter-spacing: 0.15em; text-transform: uppercase;
    padding: 4px 10px; border-radius: 4px; margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

# ── Load artefacts ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_artefacts():
    model  = joblib.load("decision_tree_model.pkl")
    scaler = joblib.load("scaler.pkl")
    pca    = joblib.load("pca.pkl")
    le     = joblib.load("label_encoder.pkl")
    return model, scaler, pca, le

try:
    model, scaler, pca, le = load_artefacts()
    artefacts_ok = True
except FileNotFoundError as e:
    artefacts_ok = False
    missing = str(e)

# ── Constants — matched exactly to dataset ─────────────────────────────────────
# Training column order (must match what scaler.fit saw):
FEATURE_ORDER    = ["Age", "Income", "Credit_Score", "Loan_Amount", "Employment_Type", "Dependents"]
EMPLOYMENT_TYPES = ["Salaried", "Self-Employed", "Business"]
LABEL_MAP        = {0: "Rejected", 1: "Approved"}

# ── Helpers ────────────────────────────────────────────────────────────────────
def encode_and_scale(df_raw: pd.DataFrame) -> np.ndarray:
    df = df_raw.copy()
    df["Employment_Type"] = le.transform(df["Employment_Type"])
    X_scaled = scaler.transform(df[FEATURE_ORDER])
    return pca.transform(X_scaled)

def dark_fig(w=7, h=5):
    fig, ax = plt.subplots(figsize=(w, h), facecolor="#0d0f14")
    ax.set_facecolor("#0d0f14")
    for spine in ax.spines.values(): spine.set_edgecolor("#1e2330")
    ax.tick_params(colors="#7a8099")
    ax.xaxis.label.set_color("#9ca3af")
    ax.yaxis.label.set_color("#9ca3af")
    ax.title.set_color("#e8e6e0")
    return fig, ax

# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='padding:16px 0 8px 0'>
        <div style='font-family:Syne,sans-serif;font-size:1.35rem;font-weight:800;color:#e8e6e0'>
            🏦 LoanIQ
        </div>
        <div style='font-size:0.7rem;color:#7a8099;letter-spacing:0.1em;
                    text-transform:uppercase;margin-top:2px'>
            Decision Tree · ML Dashboard
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    if artefacts_ok:
        st.markdown('<div class="section-tag">Model Info</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class='info-box'>
            <b style='color:#e8e6e0'>Algorithm</b><br>Decision Tree Classifier<br><br>
            <b style='color:#e8e6e0'>Input Features (6)</b><br>
            Age · Income · Credit Score<br>Loan Amount · Employment Type · Dependents<br><br>
            <b style='color:#e8e6e0'>Pipeline</b><br>
            LabelEncoder → StandardScaler → PCA(2) → DT<br><br>
            <b style='color:#e8e6e0'>Tree Depth</b><br>{model.get_depth()}<br><br>
            <b style='color:#e8e6e0'>Leaves</b><br>{model.get_n_leaves()}
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="section-tag">Navigation</div>', unsafe_allow_html=True)
    page = st.radio("", ["🎯  Predict", "📂  Batch CSV", "📊  Model Insights"],
                    label_visibility="collapsed")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='padding:8px 0 24px 0'>
    <h1 style='font-family:Syne,sans-serif;font-size:2.2rem;font-weight:800;
               color:#e8e6e0;margin:0;line-height:1.1'>
        Loan Approval Prediction
    </h1>
    <p style='color:#7a8099;font-size:0.82rem;letter-spacing:0.06em;margin-top:6px'>
        SKLEARN DECISION TREE · LABELENCODER → SCALER → PCA(2) → CLASSIFIER
    </p>
</div>
""", unsafe_allow_html=True)

if not artefacts_ok:
    st.error(
        f"⚠️ Could not load model files. Place these in the same folder as `app.py`:\n\n"
        f"- `decision_tree_model.pkl`\n- `scaler.pkl`\n- `pca.pkl`\n- `label_encoder.pkl`\n\n"
        f"Error: `{missing}`"
    )
    st.stop()

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🎯  Predict":
    st.markdown('<div class="section-tag">Applicant Details</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        age          = st.number_input("Age",               min_value=18,  max_value=80,         value=30)
        income       = st.number_input("Annual Income",     min_value=0,   max_value=10_000_000,  value=50_000,  step=1_000)
        credit_score = st.number_input("Credit Score",      min_value=300, max_value=900,         value=680)
    with col2:
        loan_amount  = st.number_input("Loan Amount",       min_value=0,   max_value=50_000_000,  value=300_000, step=10_000)
        emp_type     = st.selectbox("Employment Type",      EMPLOYMENT_TYPES)
        dependents   = st.number_input("Dependents",        min_value=0,   max_value=20,          value=1)

    st.markdown("")
    predict_btn = st.button("🔍  Run Prediction")

    if predict_btn:
        row = pd.DataFrame([{
            "Age": age, "Income": income, "Credit_Score": credit_score,
            "Loan_Amount": loan_amount, "Employment_Type": emp_type,
            "Dependents": dependents,
        }])
        X_pca = encode_and_scale(row)
        pred  = model.predict(X_pca)[0]
        proba = model.predict_proba(X_pca)[0]

        st.divider()
        col_res, col_proba = st.columns([1.2, 1])

        with col_res:
            if pred == 1:
                st.markdown("""
                <div class='approved'>
                    <div class='result-label' style='color:#22c55e'>✓ &nbsp;LOAN APPROVED</div>
                    <div class='result-sub'>The applicant meets the model's approval criteria.</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class='rejected'>
                    <div class='result-label' style='color:#ef4444'>✗ &nbsp;LOAN REJECTED</div>
                    <div class='result-sub'>The applicant does not meet the model's approval criteria.</div>
                </div>""", unsafe_allow_html=True)

            st.markdown(f"""
            <div class='info-box' style='margin-top:14px'>
                <b style='color:#e8e6e0'>PCA Coordinates</b><br>
                PC1 = <span style='color:#2563eb'>{X_pca[0,0]:.4f}</span> &nbsp;|&nbsp;
                PC2 = <span style='color:#2563eb'>{X_pca[0,1]:.4f}</span>
            </div>""", unsafe_allow_html=True)

        with col_proba:
            fig, ax = dark_fig(6, 4)
            labels = ["Rejected", "Approved"]
            colors = ["#ef4444", "#22c55e"]
            bars   = ax.barh(labels, proba, color=colors, height=0.45)
            for bar, p in zip(bars, proba):
                ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                        f"{p:.1%}", va="center", color="#e8e6e0", fontsize=11)
            ax.set_xlim(0, 1.18)
            ax.set_title("Class Probabilities", fontsize=11, pad=10)
            ax.set_xlabel("Probability", fontsize=9)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — BATCH CSV
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📂  Batch CSV":
    st.markdown('<div class="section-tag">Batch Predictions</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class='info-box'>
        Upload a CSV with these columns (column names must match exactly):<br><br>
        <b style='color:#e8e6e0'>Age · Income · Credit_Score · Loan_Amount · Employment_Type · Dependents</b><br><br>
        <b>Loan_Status</b> is optional — if included, accuracy will be computed automatically.
        Employment_Type must be one of: <b>Salaried</b>, <b>Self-Employed</b>, <b>Business</b>.
    </div>""", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df_batch = pd.read_csv(uploaded)
        st.markdown(f"**{len(df_batch)} rows loaded.** Preview:")
        st.dataframe(df_batch.head(), use_container_width=True)

        required = ["Age", "Income", "Credit_Score", "Loan_Amount", "Employment_Type", "Dependents"]
        missing_cols = [c for c in required if c not in df_batch.columns]

        if missing_cols:
            st.error(f"Missing columns: {missing_cols}")
        else:
            X_pca  = encode_and_scale(df_batch)
            preds  = model.predict(X_pca)
            probas = model.predict_proba(X_pca)

            df_out = df_batch.copy()
            df_out["Prediction"]       = preds
            df_out["Prediction_Label"] = [LABEL_MAP[p] for p in preds]
            df_out["P_Rejected"]       = probas[:, 0].round(4)
            df_out["P_Approved"]       = probas[:, 1].round(4)

            approved = int(preds.sum())
            rejected = len(preds) - approved
            rate     = approved / len(preds)

            st.divider()
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Applicants", len(preds))
            m2.metric("Approved", f"{approved} ({rate:.0%})")
            m3.metric("Rejected", f"{rejected} ({1-rate:.0%})")

            if "Loan_Status" in df_batch.columns:
                acc = accuracy_score(df_batch["Loan_Status"], preds)
                st.markdown(f"""
                <div class='info-box' style='margin-top:8px'>
                    ✅ <b style='color:#22c55e'>Accuracy on uploaded data:</b>
                    <span style='color:#e8e6e0;font-size:1.1rem'> {acc:.2%}</span>
                </div>""", unsafe_allow_html=True)

            st.markdown("")
            st.dataframe(df_out, use_container_width=True)

            csv_bytes = df_out.to_csv(index=False).encode()
            st.download_button("⬇️  Download Results CSV", csv_bytes,
                               "loan_predictions.csv", "text/csv")

            st.markdown("")
            if approved > 0 and rejected > 0:
                fig, ax = dark_fig(5, 5)
                wedges, texts, autotexts = ax.pie(
                    [approved, rejected],
                    labels=["Approved", "Rejected"],
                    colors=["#22c55e", "#ef4444"],
                    autopct="%1.1f%%", startangle=90, pctdistance=0.75,
                    wedgeprops=dict(width=0.52, edgecolor="#0d0f14", linewidth=2),
                )
                for t in texts:     t.set_color("#9ca3af")
                for a in autotexts: a.set_color("#e8e6e0"); a.set_fontweight("bold")
                ax.set_title("Approval Distribution", fontsize=11)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — MODEL INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊  Model Insights":
    st.markdown('<div class="section-tag">Model Insights</div>', unsafe_allow_html=True)

    tab_tree, tab_pca, tab_feat, tab_eval = st.tabs(
        ["🌳  Decision Tree", "🔵  PCA Variance", "📊  Feature Loadings", "📋  Evaluate"]
    )

    # ── Decision tree ─────────────────────────────────────────────────────────
    with tab_tree:
        tree_depth = model.get_depth()
        if tree_depth > 1:
            max_d = st.slider("Max depth to display", 1, min(6, tree_depth), min(3, tree_depth))
        else:
            max_d = 1
            st.info("Tree depth is 1 — showing full tree.")
        fig, ax = plt.subplots(figsize=(16, 7), facecolor="#0d0f14")
        ax.set_facecolor("#0d0f14")
        plot_tree(
            model, max_depth=max_d, filled=True,
            feature_names=["PC1", "PC2"],
            class_names=["Rejected", "Approved"],
            ax=ax, fontsize=8, impurity=True,
        )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ── PCA variance ──────────────────────────────────────────────────────────
    with tab_pca:
        ev = pca.explained_variance_ratio_
        fig, ax = dark_fig(6, 4)
        bars = ax.bar(["PC 1", "PC 2"], ev * 100, color=["#2563eb", "#3b82f6"], width=0.45)
        for bar, v in zip(bars, ev):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                    f"{v:.1%}", ha="center", color="#e8e6e0", fontsize=11)
        ax.set_ylabel("Explained Variance (%)")
        ax.set_title("PCA — Explained Variance per Component")
        ax.set_ylim(0, max(ev * 100) * 1.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown(f"""
        <div class='info-box'>
            <b style='color:#e8e6e0'>Total variance retained:</b> {sum(ev):.1%}<br>
            PC1 captures <b style='color:#2563eb'>{ev[0]:.1%}</b> ·
            PC2 captures <b style='color:#2563eb'>{ev[1]:.1%}</b> of the original 6-feature variance.
        </div>""", unsafe_allow_html=True)

    # ── Feature loadings ──────────────────────────────────────────────────────
    with tab_feat:
        loadings = pd.DataFrame(
            pca.components_.T,
            index=FEATURE_ORDER,
            columns=["PC1", "PC2"],
        )
        loadings["Magnitude"] = np.sqrt(loadings["PC1"]**2 + loadings["PC2"]**2)
        loadings_sorted = loadings.sort_values("Magnitude", ascending=True)

        col_l, col_r = st.columns(2)
        with col_l:
            fig, ax = dark_fig(5, 4)
            colors = ["#2563eb" if v >= 0 else "#ef4444" for v in loadings_sorted["PC1"]]
            ax.barh(loadings_sorted.index, loadings_sorted["PC1"], color=colors, height=0.55)
            ax.axvline(0, color="#1e2330", linewidth=1)
            ax.set_title("PC1 — Feature Loadings", fontsize=11)
            ax.set_xlabel("Loading")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_r:
            fig, ax = dark_fig(5, 4)
            colors = ["#22c55e" if v >= 0 else "#f59e0b" for v in loadings_sorted["PC2"]]
            ax.barh(loadings_sorted.index, loadings_sorted["PC2"], color=colors, height=0.55)
            ax.axvline(0, color="#1e2330", linewidth=1)
            ax.set_title("PC2 — Feature Loadings", fontsize=11)
            ax.set_xlabel("Loading")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("**Raw loadings table**")
        st.dataframe(
            loadings.style.format("{:.4f}").background_gradient(cmap="Blues"),
            use_container_width=True,
        )

    # ── Evaluate on labelled CSV ───────────────────────────────────────────────
    with tab_eval:
        st.markdown("""
        <div class='info-box'>
            Upload a CSV that includes <b>Loan_Status</b> (0 = Rejected, 1 = Approved)
            to see accuracy, confusion matrix, and classification report.
        </div>""", unsafe_allow_html=True)

        eval_file = st.file_uploader("Upload labelled CSV", type=["csv"], key="eval")

        if eval_file:
            df_eval = pd.read_csv(eval_file)

            if "Loan_Status" not in df_eval.columns:
                st.error("CSV must contain a `Loan_Status` column.")
            else:
                X_pca_e = encode_and_scale(df_eval)
                y_true  = df_eval["Loan_Status"]
                y_pred  = model.predict(X_pca_e)

                acc = accuracy_score(y_true, y_pred)
                cm  = confusion_matrix(y_true, y_pred)
                cr  = classification_report(
                    y_true, y_pred,
                    target_names=["Rejected", "Approved"],
                    output_dict=True,
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Accuracy",             f"{acc:.2%}")
                m2.metric("Precision (Approved)", f"{cr['Approved']['precision']:.2%}")
                m3.metric("Recall (Approved)",    f"{cr['Approved']['recall']:.2%}")
                m4.metric("F1 (Approved)",        f"{cr['Approved']['f1-score']:.2%}")

                st.divider()
                c_left, c_right = st.columns(2)

                with c_left:
                    st.markdown("**Confusion Matrix**")
                    fig, ax = dark_fig(4.5, 3.8)
                    disp = ConfusionMatrixDisplay(cm, display_labels=["Rejected", "Approved"])
                    disp.plot(ax=ax, colorbar=False, cmap=plt.cm.Blues)
                    ax.set_title("Confusion Matrix")
                    ax.xaxis.label.set_color("#9ca3af")
                    ax.yaxis.label.set_color("#9ca3af")
                    for text in ax.texts: text.set_color("#e8e6e0")
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                with c_right:
                    st.markdown("**Classification Report**")
                    cr_df = pd.DataFrame(cr).T.drop("accuracy", errors="ignore")
                    st.dataframe(
                        cr_df.style.format("{:.3f}").background_gradient(cmap="Blues"),
                        use_container_width=True,
                    )

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center;color:#2a2f3d;font-size:0.7rem;
            margin-top:60px;font-family:DM Mono,monospace;letter-spacing:0.08em'>
    LOANIQ · DECISION TREE CLASSIFIER · SKLEARN PIPELINE
</div>""", unsafe_allow_html=True)
