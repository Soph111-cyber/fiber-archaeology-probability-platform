
import streamlit as st
import pandas as pd
import numpy as np

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

st.set_page_config(
    page_title="Bast Fiber Experimental Archaeology Model",
    page_icon="🌿",
    layout="wide"
)

ACTIVITY_CLASSES = ["Textile-prep", "Cordage-prep", "General plant processing"]

NUMERIC_FEATURES = [
    "repetitions",
    "processing_minutes",
    "stem_diameter_mm",
    "moisture_level_0_5",
    "polish_intensity_0_5",
    "striation_density_0_5",
    "edge_rounding_0_5",
    "micro_pitting_0_5",
    "fiber_count",
    "fiber_bundle_count",
    "epidermis_presence_0_1",
    "crystal_presence_0_1",
    "hair_cell_presence_0_1",
    "dyed_fiber_presence_0_1",
    "starch_count",
    "linearity_score_0_5",
    "crushing_score_0_5",
    "fiber_separation_score_0_5",
    "residue_concentration_0_5",
    "distance_to_hearth_m",
    "near_beads_needle_hematite_0_1"
]

CATEGORICAL_FEATURES = [
    "plant_name",
    "plant_part",
    "tool_material",
    "action",
    "sample_context",
    "phase"
]

REQUIRED_COLUMNS = [
    "sample_id",
    "plant_name",
    "plant_part",
    "tool_material",
    "action",
    "sample_context",
    "phase",
] + NUMERIC_FEATURES + ["activity_label"]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            if col in NUMERIC_FEATURES:
                df[col] = 0
            else:
                df[col] = ""
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["activity_label"] = df["activity_label"].replace({"Unknown": "", "unknown": ""}).fillna("")
    return df[REQUIRED_COLUMNS]


def load_default_data() -> pd.DataFrame:
    return pd.read_csv("sample_yellow_river_fiber_data.csv")


def expert_bayesian_score(row: pd.Series) -> dict:
    """
    A transparent expert-prior scoring model.
    It is not a final archaeological claim. It converts coded evidence into posterior-like probabilities.
    """
    eps = 1e-9

    # Priors: intentionally conservative.
    scores = {
        "Textile-prep": np.log(0.33),
        "Cordage-prep": np.log(0.34),
        "General plant processing": np.log(0.33)
    }

    # Numeric evidence
    fiber = float(row.get("fiber_count", 0) or 0)
    bundle = float(row.get("fiber_bundle_count", 0) or 0)
    epidermis = float(row.get("epidermis_presence_0_1", 0) or 0)
    crystal = float(row.get("crystal_presence_0_1", 0) or 0)
    dyed = float(row.get("dyed_fiber_presence_0_1", 0) or 0)
    hair = float(row.get("hair_cell_presence_0_1", 0) or 0)
    starch = float(row.get("starch_count", 0) or 0)

    polish = float(row.get("polish_intensity_0_5", 0) or 0)
    striation = float(row.get("striation_density_0_5", 0) or 0)
    edge = float(row.get("edge_rounding_0_5", 0) or 0)
    pitting = float(row.get("micro_pitting_0_5", 0) or 0)
    linearity = float(row.get("linearity_score_0_5", 0) or 0)
    crushing = float(row.get("crushing_score_0_5", 0) or 0)
    separation = float(row.get("fiber_separation_score_0_5", 0) or 0)
    residue = float(row.get("residue_concentration_0_5", 0) or 0)

    near_symbolic = float(row.get("near_beads_needle_hematite_0_1", 0) or 0)
    distance = float(row.get("distance_to_hearth_m", 99) if pd.notna(row.get("distance_to_hearth_m", 99)) else 99)

    action = str(row.get("action", "")).lower()
    tool = str(row.get("tool_material", "")).lower()

    # Scale counts gently so one very high count does not dominate.
    fiber_scaled = np.log1p(fiber)
    bundle_scaled = np.log1p(bundle)
    starch_scaled = np.log1p(starch)

    # Textile-prep: refined fiber traces, scraping/pounding, strong linearity, fiber separation, associated symbolic/sewing evidence.
    scores["Textile-prep"] += (
        0.35 * fiber_scaled +
        0.50 * bundle_scaled +
        0.38 * epidermis +
        0.32 * crystal +
        0.45 * dyed +
        0.20 * hair +
        0.22 * polish +
        0.24 * striation +
        0.18 * edge +
        0.28 * linearity +
        0.30 * separation +
        0.15 * residue +
        0.35 * near_symbolic -
        0.22 * starch_scaled
    )

    # Cordage-prep: fiber present, less need for extremely refined scraping/pounding; twisting/long fiber can matter.
    scores["Cordage-prep"] += (
        0.30 * fiber_scaled +
        0.28 * bundle_scaled +
        0.20 * epidermis +
        0.15 * crystal +
        0.12 * polish +
        0.14 * striation +
        0.15 * linearity +
        0.18 * separation +
        0.08 * residue -
        0.18 * starch_scaled
    )

    # General plant processing: starch, crushing, moderate polish/pitting, weaker fiber package.
    scores["General plant processing"] += (
        0.45 * starch_scaled +
        0.25 * crushing +
        0.16 * pitting +
        0.08 * polish +
        0.08 * residue -
        0.20 * fiber_scaled -
        0.18 * bundle_scaled -
        0.15 * epidermis -
        0.15 * crystal
    )

    # Action cues from experimental design.
    if "scrap" in action or "刮" in action:
        scores["Textile-prep"] += 0.55
        scores["Cordage-prep"] += 0.20
    if "pound" in action or "捶" in action:
        scores["Textile-prep"] += 0.35
        scores["General plant processing"] += 0.12
    if "cord" in action or "twist" in action or "splice" in action:
        scores["Cordage-prep"] += 0.75
    if "food" in action or "grind" in action or "cutting food" in action:
        scores["General plant processing"] += 0.75

    # Spatial cue: close to hearth is not diagnostic alone, but can add weak context.
    if distance <= 1.5:
        scores["Textile-prep"] += 0.12
        scores["General plant processing"] += 0.08

    # Softmax
    max_score = max(scores.values())
    exp_scores = {k: np.exp(v - max_score) for k, v in scores.items()}
    total = sum(exp_scores.values()) + eps
    return {k: exp_scores[k] / total for k in ACTIVITY_CLASSES}


def run_expert_model(df: pd.DataFrame) -> pd.DataFrame:
    probs = df.apply(expert_bayesian_score, axis=1, result_type="expand")
    out = pd.concat([df[["sample_id", "plant_name", "action", "activity_label"]], probs], axis=1)
    out["predicted_class"] = probs.idxmax(axis=1)
    out["uncertainty"] = 1 - probs.max(axis=1)
    return out


def train_logistic_model(df: pd.DataFrame):
    if not SKLEARN_AVAILABLE:
        return None, "scikit-learn is not available in this environment."

    labeled = df[df["activity_label"].isin(ACTIVITY_CLASSES)].copy()
    if len(labeled) < 9 or labeled["activity_label"].nunique() < 3:
        return None, "Need at least 9 labeled rows and all 3 classes to train logistic regression."

    X = labeled[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = labeled["activity_label"]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES)
    ])

    model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("clf", LogisticRegression(max_iter=2000, multi_class="multinomial"))
    ])

    model.fit(X, y)
    return model, "Model trained successfully."


def predict_logistic(model, df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    probs = model.predict_proba(X)
    classes = list(model.named_steps["clf"].classes_)
    prob_df = pd.DataFrame(probs, columns=classes, index=df.index)

    for cls in ACTIVITY_CLASSES:
        if cls not in prob_df.columns:
            prob_df[cls] = 0.0
    prob_df = prob_df[ACTIVITY_CLASSES]

    out = pd.concat([df[["sample_id", "plant_name", "action", "activity_label"]], prob_df], axis=1)
    out["predicted_class"] = prob_df.idxmax(axis=1)
    out["uncertainty"] = 1 - prob_df.max(axis=1)
    return out


def show_probability_bar(row, key_prefix=""):
    data = pd.DataFrame({
        "Activity": ACTIVITY_CLASSES,
        "Probability": [row[c] for c in ACTIVITY_CLASSES]
    })
    st.bar_chart(data.set_index("Activity"))


st.title("🌿 Bast Fiber Experimental Archaeology Platform")
st.caption("A pilot platform for converting usewear + residue + context evidence into posterior probability estimates.")

with st.expander("What this platform does", expanded=True):
    st.markdown(
        """
        This platform helps you test a research idea:

        **Instead of assigning each tool to one fixed interpretation, each sample receives a probability distribution across possible activities.**

        The three current hypotheses are:
        - **Textile-prep**: refined bast-fiber preparation, potentially linked with softer, cleaner, more spinnable fibers.
        - **Cordage-prep**: coarser fiber processing for string/rope/bundling.
        - **General plant processing**: plant processing not necessarily related to fiber technology.

        You can upload your own CSV, edit values, and run either:
        - a transparent **expert-prior Bayesian scoring model**, or
        - a trainable **multinomial logistic regression model** if you have enough labeled experimental data.
        """
    )

st.sidebar.header("1. Load data")
uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    df = load_default_data()

df = normalize_columns(df)

st.sidebar.header("2. Choose model")
model_choice = st.sidebar.radio(
    "Model",
    ["Expert-prior Bayesian scoring", "Multinomial logistic regression"],
    index=0
)

st.sidebar.header("3. Output")
download_name = st.sidebar.text_input("Prediction file name", "fiber_predictions.csv")

tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Data Editor",
    "🧠 Model Results",
    "🔍 Single-Sample Explanation",
    "📘 Data Dictionary"
])

with tab1:
    st.subheader("Editable dataset")
    st.write("Rows with known `activity_label` can be used as experimental calibration data. Rows with blank labels can be treated as unknown samples.")
    edited_df = st.data_editor(
        df,
        num_rows="dynamic",
        use_container_width=True,
        height=520,
        column_config={
            "activity_label": st.column_config.SelectboxColumn(
                "activity_label",
                options=["", "Textile-prep", "Cordage-prep", "General plant processing"],
            ),
            "action": st.column_config.SelectboxColumn(
                "action",
                options=[
                    "pounding", "scraping", "cutting", "retting", "twisting/cordage",
                    "food grinding", "unknown"
                ],
            ),
            "sample_context": st.column_config.SelectboxColumn(
                "sample_context",
                options=["modern experiment", "archaeological artifact", "control sample"],
            )
        }
    )

with tab2:
    st.subheader("Posterior probability output")
    working_df = normalize_columns(edited_df)

    if model_choice == "Expert-prior Bayesian scoring":
        results = run_expert_model(working_df)
        st.info("Using expert-prior Bayesian scoring. This is transparent and suitable for small pilot datasets.")
    else:
        model, msg = train_logistic_model(working_df)
        if model is None:
            st.warning(msg)
            st.info("Falling back to expert-prior Bayesian scoring.")
            results = run_expert_model(working_df)
        else:
            st.success(msg)
            results = predict_logistic(model, working_df)

    metric_cols = st.columns(4)
    metric_cols[0].metric("Samples", len(results))
    metric_cols[1].metric("Predicted Textile-prep", int((results["predicted_class"] == "Textile-prep").sum()))
    metric_cols[2].metric("Predicted Cordage-prep", int((results["predicted_class"] == "Cordage-prep").sum()))
    metric_cols[3].metric("Predicted General", int((results["predicted_class"] == "General plant processing").sum()))

    st.dataframe(
        results.style.format({
            "Textile-prep": "{:.2%}",
            "Cordage-prep": "{:.2%}",
            "General plant processing": "{:.2%}",
            "uncertainty": "{:.2%}"
        }),
        use_container_width=True
    )

    st.subheader("Probability overview")
    chart_df = results.set_index("sample_id")[ACTIVITY_CLASSES]
    st.bar_chart(chart_df)

    csv = results.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Download predictions as CSV",
        data=csv,
        file_name=download_name,
        mime="text/csv"
    )

with tab3:
    st.subheader("Explain one sample")
    working_df = normalize_columns(edited_df)
    results = run_expert_model(working_df)

    sample_ids = list(working_df["sample_id"].astype(str))
    selected_id = st.selectbox("Choose sample_id", sample_ids)
    idx = working_df.index[working_df["sample_id"].astype(str) == selected_id][0]
    sample = working_df.loc[idx]
    pred = results.loc[idx]

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown(f"### Sample: `{selected_id}`")
        st.write(sample[[
            "plant_name", "plant_part", "tool_material", "action", "activity_label",
            "fiber_count", "fiber_bundle_count", "epidermis_presence_0_1",
            "crystal_presence_0_1", "starch_count", "linearity_score_0_5",
            "crushing_score_0_5", "fiber_separation_score_0_5"
        ]])
    with c2:
        st.markdown("### Posterior-like probabilities")
        show_probability_bar(pred)

    st.markdown("### Interpretation template")
    top_class = pred["predicted_class"]
    uncertainty = pred["uncertainty"]
    st.write(
        f"""
        This sample is currently most compatible with **{top_class}**, but the uncertainty score is **{uncertainty:.1%}**.
        A lower uncertainty means one hypothesis dominates; a higher uncertainty means the evidence is mixed.
        """
    )

    st.markdown("### Evidence signals")
    signals = []
    if sample["fiber_count"] >= 30:
        signals.append("High microfiber count supports fiber-related processing.")
    if sample["fiber_bundle_count"] >= 3:
        signals.append("Fiber bundles support stronger fiber-processing interpretation.")
    if sample["epidermis_presence_0_1"] == 1:
        signals.append("Epidermis suggests plant stem/fiber tissue residues.")
    if sample["crystal_presence_0_1"] == 1:
        signals.append("Crystals may support bast-fiber plant residues depending on plant taxonomy.")
    if sample["starch_count"] >= 20:
        signals.append("High starch count pushes interpretation toward general plant/food processing.")
    if sample["linearity_score_0_5"] >= 4:
        signals.append("Strong linearity supports scraping/stripping-like action.")
    if sample["crushing_score_0_5"] >= 4:
        signals.append("Strong crushing supports pounding or general plant crushing.")
    if sample["near_beads_needle_hematite_0_1"] == 1:
        signals.append("Nearby beads/needle/hematite adds weak contextual support for textile/clothing-related activity.")

    if signals:
        for s in signals:
            st.write("- " + s)
    else:
        st.write("No strong individual signal detected; the model relies on combined weak evidence.")

with tab4:
    st.subheader("Data dictionary")
    dictionary = pd.DataFrame({
        "Column": REQUIRED_COLUMNS,
        "Meaning": [
            "Unique sample identifier",
            "Plant name or artifact-associated plant interpretation",
            "Stem, bark, leaf, unknown, etc.",
            "Stone, sandstone, chert, bone, wooden board, etc.",
            "Processing action: pounding, scraping, twisting, food grinding, unknown",
            "modern experiment / archaeological artifact / control sample",
            "Experimental phase or archaeological phase",
        ] + [
            "Number of repeated actions",
            "Approximate processing duration",
            "Measured or estimated stem diameter",
            "0=dry, 5=very wet/fresh",
            "Usewear polish intensity, 0–5",
            "Usewear striation density, 0–5",
            "Edge rounding, 0–5",
            "Micropitting intensity, 0–5",
            "Observed microfibers or visible fiber-like residues",
            "Observed fiber bundles",
            "Epidermis/tissue presence, 0/1",
            "Crystal presence, 0/1",
            "Hair cell presence, 0/1",
            "Dyed fiber presence, 0/1",
            "Starch count",
            "How linear/parallel the residues or striations are, 0–5",
            "How crushed/fragmented the residue appears, 0–5",
            "Visible fiber separation, 0–5",
            "Amount/concentration of residue, 0–5",
            "Distance to hearth or activity center",
            "Whether beads/needle/hematite are nearby, 0/1",
        ] + [
            "Known experimental label or blank for unknown sample"
        ]
    })
    st.dataframe(dictionary, use_container_width=True)

    st.markdown(
        """
        **Recommended workflow**

        1. Use modern experiments to create labeled rows.
        2. Keep variables standardized: same repetitions, similar stem thickness, same tool material when possible.
        3. Train or calibrate the model on experimental rows.
        4. Apply the model to archaeological tools as unknown rows.
        5. Report the result as a probability distribution, not an absolute conclusion.
        """
    )
