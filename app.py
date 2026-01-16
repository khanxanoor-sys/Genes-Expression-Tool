import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

# -------------------------------------------------------------------------
# 1. PAGE CONFIGURATION
# -------------------------------------------------------------------------
st.set_page_config(
    page_title="Gene Expression Analyzer",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------------------------
# 2. SIDEBAR - CONTROL PANEL
# -------------------------------------------------------------------------
st.sidebar.title("🧬 Gene Analyzer")
st.sidebar.info("Upload your gene expression dataset to begin analysis.")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV/TSV File", type=["csv", "tsv", "txt"]
)

# -------------------------------------------------------------------------
# 3. HELPER FUNCTIONS
# -------------------------------------------------------------------------
@st.cache_data
def load_data(file):
    try:
        if file.name.endswith('.csv'):
            return pd.read_csv(file)
        else:
            return pd.read_csv(file, sep='\t')
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

def perform_ttest(df, group1_cols, group2_cols):
    results = []

    for i in df.index:
        g1_data = df.loc[i, group1_cols].astype(float)
        g2_data = df.loc[i, group2_cols].astype(float)

        stat, p_val = stats.ttest_ind(g1_data, g2_data, nan_policy='omit')

        mean_g1 = g1_data.mean()
        mean_g2 = g2_data.mean()

        if mean_g1 == 0:
            mean_g1 = 1e-9

        log2fc = np.log2(mean_g2 / mean_g1)

        results.append({
            "Gene": i,
            "log2FC": log2fc,
            "p_value": p_val,
            "-log10_p": -np.log10(p_val + 1e-300)
        })

    return pd.DataFrame(results)

# -------------------------------------------------------------------------
# 4. MAIN APPLICATION INTERFACE
# -------------------------------------------------------------------------
st.title("🧬 DNA Gene Expression Analysis Tool")
st.markdown("""
**Web-based Analytical Tool for Gene Expression**  
This application allows data cleaning, statistical testing, and biological visualization.
""")
st.divider()

if uploaded_file is not None:
    df = load_data(uploaded_file)

    if df is not None:
        tab1, tab2, tab3 = st.tabs(
            ["📄 Data Preview", "📊 Differential Analysis", "📈 Visualizations"]
        )

        # --- TAB 1: DATA PREVIEW ---
        with tab1:
            st.subheader("Dataset Overview")
            st.dataframe(df.head())

            col1, col2, col3 = st.columns(3)
            col1.metric("Genes (Rows)", df.shape[0])
            col2.metric("Samples (Columns)", df.shape[1])
            col3.metric("Missing Values", df.isnull().sum().sum())

            if df.isnull().sum().sum() > 0:
                if st.button("Clean Missing Values"):
                    df = df.dropna()
                    st.success("Missing values removed!")

        # --- TAB 2: ANALYSIS ---
        with tab2:
            st.subheader("Differential Expression")

            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

            if len(num_cols) > 1:
                c1, c2 = st.columns(2)
                group1 = c1.multiselect("Control Group", num_cols)
                group2 = c2.multiselect("Treatment Group", num_cols)

                if st.button("Run Analysis"):
                    if group1 and group2:
                        with st.spinner("Running T-test..."):
                            results_df = perform_ttest(df, group1, group2)
                            st.session_state['results'] = results_df
                            st.success("Analysis Completed!")
                            st.dataframe(results_df.head(10))
                    else:
                        st.error("Select columns for both groups.")
            else:
                st.warning("Not enough numeric columns.")

        # --- TAB 3: VISUALS ---
        with tab3:
            st.subheader("Biological Visualizations")

            viz_type = st.selectbox("Select Plot", ["Heatmap", "Volcano Plot"])

            if viz_type == "Heatmap":
                st.write("#### Z-score Heatmap (Top 50 Genes)")
                subset = df.select_dtypes(include=[np.number]).iloc[:50]
                zscore = (subset - subset.mean()) / subset.std()

                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(zscore, cmap="vlag", ax=ax)
                st.pyplot(fig)

            elif viz_type == "Volcano Plot":
                if 'results' in st.session_state:
                    res = st.session_state['results']
                    res["Significant"] = (
                        (res["p_value"] < 0.05) & (abs(res["log2FC"]) > 1)
                    )

                    fig, ax = plt.subplots(figsize=(10, 7))

                    ax.scatter(
                        res.loc[~res["Significant"], "log2FC"],
                        res.loc[~res["Significant"], "-log10_p"],
                        color="lightgray",
                        s=20,
                        alpha=0.6,
                        label="Not Significant"
                    )

                    ax.scatter(
                        res.loc[res["Significant"], "log2FC"],
                        res.loc[res["Significant"], "-log10_p"],
                        color="crimson",
                        s=30,
                        alpha=0.9,
                        label="Significant"
                    )

                    ax.axhline(-np.log10(0.05), linestyle="--", color="black")
                    ax.axvline(1, linestyle="--", color="black")
                    ax.axvline(-1, linestyle="--", color="black")

                    ax.set_title("Volcano Plot")
                    ax.set_xlabel("Log2 Fold Change")
                    ax.set_ylabel("-Log10 P-value")
                    ax.legend()
                    ax.grid(alpha=0.3)

                    st.pyplot(fig)
                else:
                    st.info("Run analysis first in 'Differential Analysis' tab.")

else:
    st.info("Waiting for file upload...")
