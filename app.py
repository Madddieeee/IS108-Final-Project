import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io, warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EduPredict – Student Performance BI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #00d4aa, #7c3aed);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
}
.hero-sub { font-family:'DM Sans',sans-serif; font-size:1rem; color:#888; margin-top:0.5rem; }

.metric-card {
    background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
    border: 1px solid #333;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}
.metric-val { font-family:'Syne',sans-serif; font-size:2rem; font-weight:700; color:#00d4aa; }
.metric-lbl { font-size:0.75rem; color:#888; text-transform:uppercase; letter-spacing:0.1em; }

.section-tag {
    display:inline-block; background:#7c3aed22; color:#a78bfa;
    border:1px solid #7c3aed55; border-radius:20px;
    padding:0.2rem 0.8rem; font-size:0.75rem;
    letter-spacing:0.08em; text-transform:uppercase; margin-bottom:0.5rem;
}

.algo-badge-knn  { background:#0ea5e922;color:#38bdf8;border:1px solid #0ea5e955;border-radius:8px;padding:0.15rem 0.6rem;font-size:0.75rem; }
.algo-badge-svm  { background:#f59e0b22;color:#fbbf24;border:1px solid #f59e0b55;border-radius:8px;padding:0.15rem 0.6rem;font-size:0.75rem; }
.algo-badge-ann  { background:#ec489922;color:#f472b6;border:1px solid #ec489955;border-radius:8px;padding:0.15rem 0.6rem;font-size:0.75rem; }
.algo-badge-best { background:#00d4aa22;color:#00d4aa;border:1px solid #00d4aa55;border-radius:8px;padding:0.15rem 0.6rem;font-size:0.75rem; }

.pred-box {
    background:linear-gradient(135deg,#1a2a1a,#1e2e1e);
    border:1px solid #00d4aa44; border-radius:16px;
    padding:2rem; text-align:center;
}
.pred-result { font-family:'Syne',sans-serif; font-size:2.5rem; font-weight:800; }

.stButton > button {
    background:linear-gradient(135deg,#00d4aa,#7c3aed) !important;
    color:white !important; border:none !important;
    border-radius:8px !important; font-family:'Syne',sans-serif !important;
    font-weight:600 !important; padding:0.6rem 2rem !important; width:100% !important;
}
.stTabs [data-baseweb="tab"] { font-family:'Syne',sans-serif; font-weight:600; }

.insight-box {
    background:#1e1e2e; border:1px solid #333;
    border-radius:10px; padding:1rem 1.2rem; margin-top:0.5rem;
    font-size:0.85rem; color:#aaa; line-height:1.7;
}
</style>
""", unsafe_allow_html=True)

# ─── SIDEBAR ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:1rem 0;'>
        <div style='font-family:Syne,sans-serif;font-size:1.4rem;font-weight:800;
                    background:linear-gradient(135deg,#00d4aa,#7c3aed);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                    background-clip:text;'>🎓 EduPredict</div>
        <div style='color:#666;font-size:0.75rem;margin-top:0.25rem;'>IS 108 – Intelligence Systems</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**⚙️ Model Settings**")
    k_neighbors = st.slider("KNN – Number of Neighbors (k)", 1, 15, 5)
    test_size   = st.slider("Test Set Size (%)", 10, 40, 20) / 100
    random_seed = st.number_input("Random Seed", value=42, step=1)
    st.markdown("---")
    st.markdown("**ℹ️ About**")
    st.markdown("<div style='color:#666;font-size:0.8rem;line-height:1.6;'>Predictive modeling app using<br><b>KNN · SVM · ANN</b><br><br>Supports CSV &amp; Excel datasets.<br>Built for IS 108 Final Project.</div>", unsafe_allow_html=True)

# ─── HEADER ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style='padding:1.5rem 0 1rem;'>
    <div class='hero-title'>Student Performance<br>Prediction System</div>
    <div class='hero-sub'>Business Intelligence · Predictive Modeling · KNN · SVM · ANN</div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📂  Dataset", "🔧  Preprocessing", "🤖  Train Models",
    "📊  Evaluation", "🔮  Predict"
])

# ═══════════════════════════════════════════════════════════════════════════
#  TAB 1 — DATASET
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("<div class='section-tag'>Step 1 — Data Collection</div>", unsafe_allow_html=True)
    st.markdown("### Upload Your Dataset")

    col_up, col_demo = st.columns([2,1])
    with col_up:
        uploaded = st.file_uploader("Upload a CSV or Excel file", type=["csv","xlsx","xls"])
    with col_demo:
        st.markdown("<br>", unsafe_allow_html=True)
        use_demo = st.button("🎲  Use Sample Dataset")

    if use_demo:
        # FIXED: balanced grades A/B/C/F all appear
        np.random.seed(42)
        n = 400
        study_time   = np.random.choice([1,2,3,4], n, p=[0.2,0.3,0.3,0.2])
        absences     = np.random.randint(0, 25, n)
        prev_grade   = np.random.randint(45, 100, n)
        parental_edu = np.random.choice(["none","primary","secondary","higher"], n)
        internet     = np.random.choice(["yes","no"], n, p=[0.7,0.3])
        extra_act    = np.random.choice(["yes","no"], n)
        failures     = np.random.choice([0,1,2,3], n, p=[0.55,0.25,0.12,0.08])

        # Composite score formula simulating realistic academic performance:
        # - Higher study time and previous grade positively contribute to score
        # - More absences and past failures significantly reduce the score
        # - Having higher-educated parents or internet access gives a small boost
        # - Random noise (mean=0, std=7) is added to simulate real-world variation
        score = (
            study_time * 10          # more study time = higher score
            + prev_grade * 0.5       # previous grade carries significant weight
            - absences * 1.8         # absences negatively impact performance
            - failures * 12          # past failures are a strong negative indicator
            + (np.array(parental_edu)=="higher").astype(int) * 7     # higher parental edu boost
            + (np.array(parental_edu)=="secondary").astype(int) * 3  # secondary edu smaller boost
            + (np.array(internet)=="yes").astype(int) * 4            # internet access slight boost
            + np.random.normal(0, 7, n)  # random noise for realistic variation
        )
        # Convert numeric score into letter grade bins: F(<45), C(45-62), B(62-78), A(>78)
        grade = pd.cut(score, bins=[-np.inf,45,62,78,np.inf], labels=["F","C","B","A"])
        df = pd.DataFrame({
            "study_time": study_time, "absences": absences,
            "prev_grade": prev_grade, "parental_edu": parental_edu,
            "internet": internet, "extra_activities": extra_act,
            "failures": failures, "grade": grade
        })
        st.session_state["df"]     = df
        st.session_state["target"] = "grade"
        counts = df["grade"].value_counts().to_dict()
        st.success(f"✅ Sample dataset loaded — 400 students | A={counts.get('A',0)}  B={counts.get('B',0)}  C={counts.get('C',0)}  F={counts.get('F',0)}")

    if uploaded:
        try:
            df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
            st.session_state["df"] = df
            st.session_state.pop("target", None)
            st.success(f"✅ Loaded **{uploaded.name}** — {df.shape[0]} rows, {df.shape[1]} columns.")
        except Exception as e:
            st.error(f"❌ Could not read file: {e}")

    if "df" in st.session_state:
        df = st.session_state["df"]
        c1,c2,c3,c4 = st.columns(4)
        for col, val, lbl in zip([c1,c2,c3,c4],
            [df.shape[0], df.shape[1], df.isnull().sum().sum(), df.select_dtypes("object").shape[1]],
            ["Rows","Columns","Missing Values","Categorical Cols"]):
            col.markdown(f"<div class='metric-card'><div class='metric-val'>{val}</div><div class='metric-lbl'>{lbl}</div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Preview**")
        st.dataframe(df.head(20), use_container_width=True)

        with st.expander("📋 Column Info"):
            st.dataframe(pd.DataFrame({"Column":df.columns,"Type":df.dtypes.values,
                                       "Missing":df.isnull().sum().values,"Unique":df.nunique().values}),
                         use_container_width=True)

        st.markdown("---")
        st.markdown("**🎯 Select Target Column**")
        default_idx = list(df.columns).index(st.session_state["target"]) if "target" in st.session_state else len(df.columns)-1
        target = st.selectbox("Target column", df.columns, index=default_idx)
        st.session_state["target"] = target

        fig, ax = plt.subplots(figsize=(7,3), facecolor="#0f1117")
        ax.set_facecolor("#0f1117")
        counts = df[target].value_counts().sort_index()
        palette = ["#00d4aa","#38bdf8","#f59e0b","#ef4444","#ec4899"]
        bars = ax.bar(counts.index.astype(str), counts.values, color=palette[:len(counts)], edgecolor="none", width=0.55)
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                    str(int(bar.get_height())), ha="center", va="bottom", color="white", fontsize=10, fontweight="bold")
        ax.set_title("Target Variable Distribution", color="white", fontsize=13, fontweight="bold", pad=10)
        ax.tick_params(colors="white"); ax.spines[:].set_visible(False); ax.yaxis.set_visible(False)
        st.pyplot(fig, use_container_width=True); plt.close()

# ═══════════════════════════════════════════════════════════════════════════
#  TAB 2 — PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-tag'>Step 2 — Data Preprocessing</div>", unsafe_allow_html=True)
    st.markdown("### Prepare Your Data")

    if "df" not in st.session_state:
        st.info("📂 Please upload or load a dataset in the **Dataset** tab first.")
    else:
        df     = st.session_state["df"].copy()
        target = st.session_state.get("target", df.columns[-1])
        steps_done = []

        missing_total = df.isnull().sum().sum()
        with st.expander(f"1️⃣  Handle Missing Values  ({missing_total} found)", expanded=True):
            strategy = st.radio("Strategy", ["Drop rows with missing values","Fill with mean/mode"], horizontal=True)
            if missing_total > 0:
                if strategy == "Drop rows with missing values":
                    df = df.dropna()
                else:
                    for col in df.columns:
                        if df[col].isnull().any():
                            df[col].fillna(df[col].mode()[0] if df[col].dtype=="object" else df[col].mean(), inplace=True)
                steps_done.append(f"✅ Missing values handled")
            else:
                st.success("No missing values found — nothing to do.")

        cat_cols = [c for c in df.select_dtypes("object").columns if c != target]
        with st.expander(f"2️⃣  Encode Categorical Features  ({len(cat_cols)} columns)", expanded=True):
            if cat_cols:
                st.write("Columns to encode:", ", ".join(f"`{c}`" for c in cat_cols))
                le = LabelEncoder()
                for col in cat_cols:
                    df[col] = le.fit_transform(df[col].astype(str))
                steps_done.append(f"✅ Label-encoded: {', '.join(cat_cols)}")
                st.success(f"Encoded {len(cat_cols)} categorical column(s).")
            else:
                st.success("No categorical feature columns to encode.")

        with st.expander("3️⃣  Encode Target Variable", expanded=True):
            if df[target].dtype == "object" or str(df[target].dtype) == "category":
                le_target = LabelEncoder()
                df[target] = le_target.fit_transform(df[target].astype(str))
                classes = le_target.classes_
                st.session_state["target_classes"] = classes
                st.success(f"Target encoded. Classes: **{list(classes)}**")
                steps_done.append(f"✅ Target encoded → {list(classes)}")
            else:
                classes = sorted(df[target].unique())
                st.session_state["target_classes"] = [str(c) for c in classes]
                st.success(f"Target is already numeric. Classes: **{classes}**")

        with st.expander("4️⃣  Feature Selection", expanded=True):
            all_features = [c for c in df.columns if c != target]
            selected = st.multiselect("Select features to use", all_features, default=all_features)
            steps_done.append(f"✅ {len(selected)} features selected")

        with st.expander("5️⃣  Feature Scaling", expanded=True):
            scale = st.checkbox("Apply StandardScaler (recommended for SVM & ANN)", value=True)
            if scale: steps_done.append("✅ StandardScaler applied")

        st.markdown("---")
        if st.button("⚡  Apply All Preprocessing Steps"):
            if len(selected) < 1:
                st.error("Please select at least one feature.")
            else:
                X = df[selected].values; y = df[target].values
                if scale:
                    # StandardScaler normalizes features to mean=0, std=1
                    # Necessary for SVM and ANN which are sensitive to feature magnitude
                    scaler = StandardScaler()
                    X = scaler.fit_transform(X)
                    st.session_state["scaler"] = scaler
                else:
                    st.session_state.pop("scaler", None)

                # Split data into training and testing sets
                # stratify=y ensures each class is proportionally represented in both sets
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=int(random_seed), stratify=y)
                st.session_state.update({
                    "X_train":X_train,"X_test":X_test,"y_train":y_train,"y_test":y_test,
                    "selected_features":selected,"preprocessed":True
                })
                st.success("✅ Preprocessing complete! Data is ready for training.")
                for s in steps_done: st.markdown(f"- {s}")
                c1,c2 = st.columns(2)
                c1.metric("Training Samples", X_train.shape[0])
                c2.metric("Testing Samples",  X_test.shape[0])

# ═══════════════════════════════════════════════════════════════════════════
#  TAB 3 — TRAIN MODELS
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-tag'>Step 3 — Model Training</div>", unsafe_allow_html=True)
    st.markdown("### Train All Three Models")

    if not st.session_state.get("preprocessed"):
        st.info("🔧 Please complete **Preprocessing** first.")
    else:
        X_train = st.session_state["X_train"]; X_test  = st.session_state["X_test"]
        y_train = st.session_state["y_train"]; y_test  = st.session_state["y_test"]

        for algo, badge, icon, desc in [
            ("KNN","algo-badge-knn","🔵","Classifies by majority vote of k nearest training samples."),
            ("SVM","algo-badge-svm","🟡","Finds the optimal hyperplane that maximally separates classes."),
            ("ANN","algo-badge-ann","🟣","Multi-layer perceptron that learns non-linear patterns.")]:
            c1,c2 = st.columns([1,3])
            c1.markdown(f"<span class='{badge}'>{icon} {algo}</span>", unsafe_allow_html=True)
            c2.caption(desc)

        st.markdown("---")
        if st.button("🚀  Train All Models"):
            results = {}
            progress = st.progress(0, text="Starting training…")

            progress.progress(10, "Training KNN…")
            # KNN: classify based on the majority vote of k nearest neighbors
            # k_neighbors is set by the user via the sidebar slider
            knn = KNeighborsClassifier(n_neighbors=k_neighbors)
            knn.fit(X_train, y_train); y_pred = knn.predict(X_test)
            results["KNN"] = {"model":knn,"y_pred":y_pred,
                "acc":accuracy_score(y_test,y_pred),
                "prec":precision_score(y_test,y_pred,average="weighted",zero_division=0),
                "rec":recall_score(y_test,y_pred,average="weighted",zero_division=0),
                "f1":f1_score(y_test,y_pred,average="weighted",zero_division=0),
                "cm":confusion_matrix(y_test,y_pred)}

            progress.progress(35, "Training SVM…")
            # SVM with RBF kernel: finds the optimal hyperplane separating classes
            # probability=True enables confidence scores for each prediction
            svm = SVC(kernel="rbf", random_state=int(random_seed), probability=True)
            svm.fit(X_train, y_train); y_pred = svm.predict(X_test)
            results["SVM"] = {"model":svm,"y_pred":y_pred,
                "acc":accuracy_score(y_test,y_pred),
                "prec":precision_score(y_test,y_pred,average="weighted",zero_division=0),
                "rec":recall_score(y_test,y_pred,average="weighted",zero_division=0),
                "f1":f1_score(y_test,y_pred,average="weighted",zero_division=0),
                "cm":confusion_matrix(y_test,y_pred)}

            progress.progress(60, "Training ANN…")
            # ANN (MLP): two hidden layers (100 and 64 neurons) with ReLU activation
            # early_stopping=True halts training when validation loss stops improving
            # This prevents overfitting on the training data
            ann = MLPClassifier(hidden_layer_sizes=(100,64), max_iter=500,
                                random_state=int(random_seed), early_stopping=True)
            ann.fit(X_train, y_train); y_pred = ann.predict(X_test)
            results["ANN"] = {"model":ann,"y_pred":y_pred,
                "acc":accuracy_score(y_test,y_pred),
                "prec":precision_score(y_test,y_pred,average="weighted",zero_division=0),
                "rec":recall_score(y_test,y_pred,average="weighted",zero_division=0),
                "f1":f1_score(y_test,y_pred,average="weighted",zero_division=0),
                "cm":confusion_matrix(y_test,y_pred)}

            progress.progress(80, "Computing feature importance…")
            fi_data = {}
            # Permutation importance: measures how much accuracy drops when a feature is shuffled
            # Higher importance = feature has more influence on predictions
            for algo, r in results.items():
                pi = permutation_importance(r["model"], X_test, y_test,
                                            n_repeats=10, random_state=int(random_seed))
                fi_data[algo] = pi.importances_mean  # average importance over 10 repeats
            st.session_state["fi_data"] = fi_data

            progress.progress(100, "Done!"); progress.empty()

            best = max(results, key=lambda a: results[a]["f1"])
            st.session_state["results"] = results
            st.session_state["best_model"] = best
            st.success(f"✅ All models trained! Best performer: **{best}** (F1 = {results[best]['f1']:.3f})")

            rows = [{"Algorithm":a,"Accuracy":f"{r['acc']:.3f}","Precision":f"{r['prec']:.3f}",
                     "Recall":f"{r['rec']:.3f}","F1-Score":f"{r['f1']:.3f}"} for a,r in results.items()]
            st.dataframe(pd.DataFrame(rows).set_index("Algorithm"), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
#  TAB 4 — EVALUATION
# ═══════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-tag'>Step 4 — Model Evaluation & Comparison</div>", unsafe_allow_html=True)
    st.markdown("### Performance Analysis")

    if "results" not in st.session_state:
        st.info("🤖 Please **Train Models** first.")
    else:
        results  = st.session_state["results"]
        y_test   = st.session_state["y_test"]
        classes  = st.session_state.get("target_classes", [])
        best     = st.session_state["best_model"]
        features = st.session_state["selected_features"]
        fi_data  = st.session_state.get("fi_data", {})
        colors   = {"KNN":"#38bdf8","SVM":"#fbbf24","ANN":"#f472b6"}

        st.markdown(f"""
        <div style='background:linear-gradient(135deg,#00d4aa22,#7c3aed22);
                    border:1px solid #00d4aa44;border-radius:12px;
                    padding:1rem 1.5rem;margin-bottom:1.5rem;'>
            <span style='font-family:Syne,sans-serif;font-size:1.2rem;font-weight:700;color:#00d4aa;'>
                🏆 Best Model: {best}
            </span>&nbsp;&nbsp;
            <span style='color:#888;font-size:0.85rem;'>
                Accuracy: {results[best]['acc']:.1%} &nbsp;|&nbsp; F1-Score: {results[best]['f1']:.3f}
            </span>
        </div>""", unsafe_allow_html=True)

        metrics = ["acc","prec","rec","f1"]; labels = ["Accuracy","Precision","Recall","F1-Score"]
        for col, algo in zip(st.columns(3), ["KNN","SVM","ANN"]):
            r = results[algo]
            badge = "algo-badge-best" if algo==best else f"algo-badge-{algo.lower()}"
            col.markdown(f"<span class='{badge}'>{'🏆 ' if algo==best else ''}{algo}</span>", unsafe_allow_html=True)
            for m, l in zip(metrics, labels): col.metric(l, f"{r[m]:.3f}")

        st.markdown("---")
        st.markdown("**📊 Algorithm Comparison**")
        fig, ax = plt.subplots(figsize=(10,4), facecolor="#0f1117"); ax.set_facecolor("#0f1117")
        x = np.arange(len(metrics)); w = 0.25
        for i, algo in enumerate(["KNN","SVM","ANN"]):
            ax.bar(x+i*w-w, [results[algo][m] for m in metrics], width=w,
                   color=colors[algo], alpha=0.85, label=algo, edgecolor="none")
        ax.set_xticks(x); ax.set_xticklabels(labels, color="white", fontsize=11)
        ax.set_ylim(0,1.15); ax.tick_params(colors="white"); ax.spines[:].set_visible(False)
        ax.yaxis.grid(True, color="#333", linestyle="--", alpha=0.5); ax.set_axisbelow(True)
        ax.legend(facecolor="#1e1e2e", edgecolor="#333", labelcolor="white", fontsize=10)
        ax.set_title("Model Performance Comparison", color="white", fontsize=13, fontweight="bold", pad=12)
        st.pyplot(fig, use_container_width=True); plt.close()

        st.markdown("---")

        # ── FEATURE IMPORTANCE ───────────────────────────────────────────────
        st.markdown("**🔍 Feature Importance (Permutation-Based)**")
        fi_algo = st.selectbox("Select model", ["KNN","SVM","ANN"])
        if fi_data:
            imp = fi_data[fi_algo]
            fi_df = pd.DataFrame({"Feature":features,"Importance":imp}).sort_values("Importance", ascending=True)
            fig2, ax2 = plt.subplots(figsize=(8, max(3, len(features)*0.55)), facecolor="#0f1117")
            ax2.set_facecolor("#0f1117")
            bar_colors = [colors[fi_algo] if v >= 0 else "#ef4444" for v in fi_df["Importance"]]
            bars = ax2.barh(fi_df["Feature"], fi_df["Importance"], color=bar_colors, edgecolor="none")
            for bar, val in zip(bars, fi_df["Importance"]):
                ax2.text(bar.get_width()+0.001, bar.get_y()+bar.get_height()/2,
                         f"{val:.3f}", va="center", color="white", fontsize=9)
            ax2.set_title(f"Feature Importance — {fi_algo}", color="white", fontsize=12, fontweight="bold")
            ax2.tick_params(colors="white"); ax2.spines[:].set_visible(False); ax2.xaxis.set_visible(False)
            st.pyplot(fig2, use_container_width=True); plt.close()
            top_feat = fi_df.iloc[-1]["Feature"]
            st.markdown(f"<div class='insight-box'>💡 <b>Insight:</b> The most influential feature for <b>{fi_algo}</b> is <b>{top_feat}</b>. Features with higher scores have greater impact on predictions.</div>", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("**🔲 Confusion Matrices**")
        fig3, axes = plt.subplots(1,3, figsize=(15,4.5), facecolor="#0f1117")
        for ax, algo in zip(axes, ["KNN","SVM","ANN"]):
            cm = results[algo]["cm"]
            sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                        cmap=sns.light_palette(colors[algo], as_cmap=True), cbar=False,
                        xticklabels=classes[:cm.shape[1]], yticklabels=classes[:cm.shape[0]])
            ax.set_title(f"{algo}  (Acc: {results[algo]['acc']:.2%})", color="white", fontweight="bold")
            ax.set_xlabel("Predicted",color="#888"); ax.set_ylabel("Actual",color="#888")
            ax.tick_params(colors="white"); ax.set_facecolor("#0f1117")
            fig3.patch.set_facecolor("#0f1117")
        plt.tight_layout(pad=2); st.pyplot(fig3, use_container_width=True); plt.close()

        st.markdown("---")

        # ── EXPORT CSV ───────────────────────────────────────────────────────
        st.markdown("**📥 Export Results**")
        export_df = pd.DataFrame([{
            "Algorithm":a, "Accuracy":round(r["acc"],4), "Precision":round(r["prec"],4),
            "Recall":round(r["rec"],4), "F1-Score":round(r["f1"],4),
            "Best Model":"Yes" if a==best else "No"
        } for a,r in results.items()])
        buf = io.StringIO(); export_df.to_csv(buf, index=False)
        st.download_button("⬇️  Download Evaluation Results (CSV)",
                           data=buf.getvalue(), file_name="edupredict_results.csv", mime="text/csv")

        with st.expander("📄 Full Classification Reports"):
            for algo in ["KNN","SVM","ANN"]:
                st.markdown(f"**{algo}**")
                st.code(classification_report(y_test, results[algo]["y_pred"],
                                              target_names=[str(c) for c in classes]))

# ═══════════════════════════════════════════════════════════════════════════
#  TAB 5 — PREDICT
# ═══════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("<div class='section-tag'>Step 5 — Prediction Output</div>", unsafe_allow_html=True)
    st.markdown("### Predict on New Student Data")

    if "results" not in st.session_state:
        st.info("🤖 Please complete **Training** first.")
    else:
        results  = st.session_state["results"]
        features = st.session_state["selected_features"]
        classes  = st.session_state.get("target_classes", [])
        scaler   = st.session_state.get("scaler")
        df_orig  = st.session_state["df"]
        best     = st.session_state["best_model"]

        col_sel, col_acc = st.columns([2,1])
        with col_sel:
            algo_choice = st.selectbox("Choose model for prediction",
                                       ["KNN","SVM","ANN",f"🏆 Best ({best})"])
            if "Best" in algo_choice: algo_choice = best
        with col_acc:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"<div class='insight-box' style='text-align:center;'>Model Accuracy<br><b style='font-size:1.4rem;color:#00d4aa;'>{results[algo_choice]['acc']:.1%}</b></div>", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("**Enter Student Details**")
        user_input = {}
        cols = st.columns(min(len(features),3))
        for i, feat in enumerate(features):
            col = cols[i % len(cols)]
            col_data = df_orig[feat]
            if col_data.dtype == "object" or col_data.nunique() <= 6:
                opts = sorted(col_data.dropna().unique().tolist())
                user_input[feat] = col.selectbox(feat.replace("_"," ").title(), opts)
            else:
                mn,mx,md = float(col_data.min()),float(col_data.max()),float(col_data.median())
                user_input[feat] = col.number_input(feat.replace("_"," ").title(), min_value=mn, max_value=mx, value=md)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔮  Run Prediction"):
            raw_df = pd.DataFrame([user_input])
            le = LabelEncoder()
            for col in df_orig[features].select_dtypes("object").columns.tolist():
                le.fit(df_orig[col].astype(str))
                raw_df[col] = le.transform(raw_df[col].astype(str))

            X_new = raw_df[features].values.astype(float)
            if scaler: X_new = scaler.transform(X_new)

            model = results[algo_choice]["model"]
            pred  = model.predict(X_new)[0]
            label = classes[pred] if pred < len(classes) else str(pred)

            grade_info = {
                "A":{"color":"#00d4aa","emoji":"🏆","msg":"Excellent! This student is predicted to excel."},
                "B":{"color":"#38bdf8","emoji":"✅","msg":"Good performance. This student is on the right track."},
                "C":{"color":"#f59e0b","emoji":"⚠️","msg":"Average performance. Some areas may need improvement."},
                "F":{"color":"#ef4444","emoji":"🚨","msg":"At risk of failing. Immediate intervention recommended."},
            }
            info = grade_info.get(str(label), {"color":"#a78bfa","emoji":"🎓","msg":"Prediction complete."})

            prob_html = ""
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_new)[0]
                bars_html = "".join([
                    f"<div style='margin:0.3rem 0;'>"
                    f"<span style='color:#aaa;font-size:0.8rem;width:20px;display:inline-block;'>{classes[i]}</span>"
                    f"<div style='display:inline-block;background:{info['color']};opacity:{max(0.2,p)};width:{int(p*200)}px;height:10px;border-radius:5px;margin:0 8px;vertical-align:middle;'></div>"
                    f"<span style='color:white;font-size:0.8rem;'>{p:.1%}</span></div>"
                    for i,p in enumerate(probs)
                ])
                prob_html = f"<div style='margin-top:1rem;text-align:left;'><div style='color:#666;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.4rem;'>Class Probabilities</div>{bars_html}</div>"

            st.markdown(f"""
            <div class='pred-box' style='border-color:{info["color"]}44;'>
                <div style='font-size:2.5rem;margin-bottom:0.5rem;'>{info["emoji"]}</div>
                <div style='color:#888;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.1em;'>
                    Predicted Grade — {algo_choice}
                </div>
                <div class='pred-result' style='color:{info["color"]};font-size:3.5rem;'>{label}</div>
                <div style='color:#aaa;font-size:0.9rem;margin-top:0.5rem;'>{info["msg"]}</div>
                {prob_html}
            </div>""", unsafe_allow_html=True)

            st.markdown("<br>**🔁 Compare All Models on This Student**", unsafe_allow_html=True)
            for col, algo in zip(st.columns(3), ["KNN","SVM","ANN"]):
                p   = results[algo]["model"].predict(X_new)[0]
                lbl = classes[p] if p < len(classes) else str(p)
                g   = grade_info.get(str(lbl), {"color":"#a78bfa","emoji":"🎓"})
                col.markdown(f"""
                <div style='background:#1e1e2e;border:1px solid #333;border-radius:10px;
                            padding:1rem;text-align:center;'>
                    <div style='font-size:0.75rem;color:#666;text-transform:uppercase;'>{algo}</div>
                    <div style='font-size:1.8rem;font-family:Syne,sans-serif;font-weight:700;color:{g["color"]};'>{g["emoji"]} {lbl}</div>
                    <div style='font-size:0.75rem;color:#555;'>Acc: {results[algo]["acc"]:.1%}</div>
                </div>""", unsafe_allow_html=True)

            with st.expander("📋 Input Summary"):
                st.dataframe(pd.DataFrame([user_input]).T.rename(columns={0:"Value"}), use_container_width=True)
