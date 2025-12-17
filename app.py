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
st.sidebar.title("Configuration")
st.sidebar.info("Upload your gene expression dataset to begin analysis.")

# File Uploader
uploaded_file = st.sidebar.file_uploader("Upload CSV/TSV File", type=["csv", "tsv", "txt"])

# -------------------------------------------------------------------------
# 3. HELPER FUNCTIONS
# -------------------------------------------------------------------------
@st.cache_data
def load_data(file):
    """
    Loads CSV or TSV data efficiently.
    """
    try:
        if file.name.endswith('.csv'):
            return pd.read_csv(file)
        else:
            return pd.read_csv(file, sep='\t')
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

def perform_ttest(df, group1_cols, group2_cols):
    """
    Performs T-test between two groups and calculates Log2 Fold Change.
    """
    results = []
    # Ensure we are working with numeric data only
    data_numeric = df.select_dtypes(include=[np.number])
    
    for gene in data_numeric.index:
        g1_data = data_numeric.loc[gene, group1_cols]
        g2_data = data_numeric.loc[gene, group2_cols]
        
        # Perform T-test
        stat, p_val = stats.ttest_ind(g1_data, g2_data)
        
        # Calculate Log2 Fold Change
        mean_g1 = np.mean(g1_data)
        mean_g2 = np.mean(g2_data)
        
        if mean_g1 == 0: 
            mean_g1 = 1e-9 
            
        log2fc = np.log2(mean_g2 / mean_g1)
        
        results.append({
            'Gene_Index': gene,
            'p_value': p_val,
            'log2_fold_change': log2fc,
            '-log10_p': -np.log10(p_val) if p_val > 0 else 0
        })
    
    return pd.DataFrame(results)

# -------------------------------------------------------------------------
# 4. MAIN APPLICATION INTERFACE
# -------------------------------------------------------------------------
st.title("🧬 DNA Gene Expression Analysis Tool")
st.markdown("""
**Project:** Web-based Analytical Tool for Gene Expression  
**Status:** Prototype Version 1.0  
This application allows for data cleaning, statistical testing, and visualization using Python (Matplotlib/Seaborn).
""")
st.divider()

if uploaded_file is not None:
    # --- LOAD DATA ---
    df = load_data(uploaded_file)
    
    if df is not None:
        tab1, tab2, tab3 = st.tabs(["📄 Data Preview & QC", "📊 Statistical Analysis", "📈 Visualization"])

        # --- TAB 1: DATA PREVIEW ---
        with tab1:
            st.subheader("Raw Data Preview")
            st.dataframe(df.head())
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Genes (Rows)", df.shape[0])
                st.metric("Total Samples (Columns)", df.shape[1])
            with col2:
                missing_values = df.isnull().sum().sum()
                st.metric("Missing Values", missing_values)
                
                if missing_values > 0:
                    st.warning("Dataset contains missing values.")
                    if st.button("Clean Data (Remove Rows with Nulls)"):
                        df = df.dropna()
                        st.success("Data cleaned successfully!")

        # --- TAB 2: STATISTICAL ANALYSIS ---
        with tab2:
            st.subheader("Differential Expression Analysis")
            
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            
            if len(num_cols) > 1:
                c1, c2 = st.columns(2)
                group1 = c1.multiselect("Select Group 1 (Control)", num_cols)
                group2 = c2.multiselect("Select Group 2 (Treatment)", num_cols)
                
                if st.button("Run Statistical Analysis"):
                    if group1 and group2:
                        with st.spinner("Calculating..."):
                            results_df = perform_ttest(df, group1, group2)
                            st.session_state['results'] = results_df 
                            st.success("Analysis Complete!")
                            st.write("### Analysis Results Table")
                            st.dataframe(results_df.head())
                    else:
                        st.error("Please select columns for both groups.")
            else:
                st.warning("Not enough numeric columns.")

        # --- TAB 3: VISUALIZATIONS ---
        with tab3:
            st.subheader("Visualizations")
            
            viz_type = st.selectbox("Select Plot Type", ["Heatmap", "Volcano Plot"])
            
            if viz_type == "Heatmap":
                st.write("#### Correlation Heatmap")
                fig, ax = plt.subplots(figsize=(10, 8))
                subset_df = df.select_dtypes(include=[np.number]).iloc[:50] 
                sns.heatmap(subset_df.corr(), cmap="coolwarm", annot=True, ax=ax)
                st.pyplot(fig)
                
            elif viz_type == "Volcano Plot":
                if 'results' in st.session_state:
                    res = st.session_state['results']
                    
                    st.write("#### Volcano Plot")
                    
                    # Create Volcano Plot using Seaborn/Matplotlib
                    fig, ax = plt.subplots(figsize=(10, 6))
                    
                    # Scatter plot points
                    sns.scatterplot(
                        data=res, 
                        x="log2_fold_change", 
                        y="-log10_p", 
                        hue="-log10_p", 
                        palette="viridis", 
                        ax=ax,
                        legend=False
                    )
                    
                    # Add threshold lines
                    ax.axhline(y=-np.log10(0.05), color='red', linestyle='--', label='p=0.05')
                    ax.axvline(x=1, color='blue', linestyle='--', label='FC > 2')
                    ax.axvline(x=-1, color='blue', linestyle='--')
                    
                    # Labels
                    ax.set_title("Volcano Plot: Log2 Fold Change vs -Log10 P-value")
                    ax.set_xlabel("Log2 Fold Change")
                    ax.set_ylabel("-Log10 P-value")
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    
                    st.pyplot(fig)
                else:
                    st.info("⚠️ Please run analysis in 'Statistical Analysis' tab first.")

else:
    # --- NO FILE UPLOADED STATE ---
    st.info("Waiting for file upload...")
    
    st.markdown("---")
    st.markdown("### Development Mode")
    if st.button("Create Demo CSV"):
        data = np.random.rand(100, 6)
        cols = ['Control_1', 'Control_2', 'Control_3', 'Treat_1', 'Treat_2', 'Treat_3']
        df_demo = pd.DataFrame(data, columns=cols)
        df_demo.to_csv("demo_data.csv", index=False)
        st.success(" 'demo_data.csv' created. Upload it from the sidebar!")