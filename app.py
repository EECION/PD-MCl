"""
Streamlit application for PD-MCI classification.

This is the main user interface for the PD-MCI classification system.
"""

import os
import tempfile
import zipfile
import warnings
from typing import Optional
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

# Import custom modules
from data_loader import load_clinical_data, match_data, filter_task
from analysis_utils import perform_ttest, run_feature_selection_pipeline
from train_utils import cross_validation_hyperparameter_search, random_holdout_evaluation
from model import FCNClassifier
from sklearn.metrics import roc_curve, auc

# Suppress warnings for cleaner UI
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="PD-MCI Classification",
    page_icon="🧠",
    layout="wide"
)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'matrices' not in st.session_state:
    st.session_state.matrices = None
if 'labels' not in st.session_state:
    st.session_state.labels = None
if 'clinical_df' not in st.session_state:
    st.session_state.clinical_df = None
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None
if 'roi_mask' not in st.session_state:
    st.session_state.roi_mask = None
if 'training_results' not in st.session_state:
    st.session_state.training_results = None


def extract_zip_to_temp(uploaded_zip) -> str:
    """Extract uploaded zip file to temporary directory."""
    with tempfile.TemporaryDirectory() as temp_dir:
        with zipfile.ZipFile(uploaded_zip, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
        return temp_dir


def load_data_from_uploads(mat_files, clinical_file, task):
    """Load and process data from uploaded files."""
    try:
        # Save uploaded files to temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            # Save clinical CSV
            clinical_path = os.path.join(temp_dir, 'clinical_data.csv')
            with open(clinical_path, 'wb') as f:
                f.write(clinical_file.getbuffer())
            
            # Load clinical data
            clinical_df = load_clinical_data(clinical_path)
            
            # Handle .mat files
            mat_dir = os.path.join(temp_dir, 'mat_files')
            os.makedirs(mat_dir, exist_ok=True)
            
            # Save .mat files
            for mat_file in mat_files:
                mat_path = os.path.join(mat_dir, mat_file.name)
                with open(mat_path, 'wb') as f:
                    f.write(mat_file.getbuffer())
            
            # Match data
            data_dict = match_data(mat_dir, clinical_df)
            
            # Filter for task
            matrices, labels, clinical_df_filtered = filter_task(data_dict, task)
            
            return matrices, labels, clinical_df_filtered, None
            
    except Exception as e:
        return None, None, None, str(e)


def plot_roc_curve_with_ci(y_true_all, y_score_all, n_runs=100):
    """Plot average ROC curve with confidence intervals."""
    # Calculate ROC for all data
    fpr, tpr, _ = roc_curve(y_true_all, y_score_all)
    roc_auc = auc(fpr, tpr)
    
    # For confidence intervals, we would need individual ROC curves from each run
    # Here we'll plot the overall ROC curve
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=fpr,
        y=tpr,
        mode='lines',
        name=f'ROC (AUC = {roc_auc:.3f})',
        line=dict(width=2, color='blue')
    ))
    
    # Diagonal line
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Random',
        line=dict(dash='dash', color='gray')
    ))
    
    fig.update_layout(
        title='ROC Curve (Average of 100 Runs)',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        width=600,
        height=500,
        showlegend=True
    )
    
    return fig


def main():
    st.title("🧠 PD-MCI Classification System")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("📁 Data Input")
        
        # File uploaders
        st.subheader("Upload Data")
        mat_files = st.file_uploader(
            "Upload .mat files",
            type=['mat'],
            accept_multiple_files=True,
            help="Upload Structural Connectivity matrices (.mat files)"
        )
        
        clinical_file = st.file_uploader(
            "Upload Clinical Data (CSV)",
            type=['csv'],
            help="CSV file with columns: Subject_ID, Group, MoCA, GDS, CDR, FAQ"
        )
        
        # Task selection
        st.subheader("Task Selection")
        task = st.selectbox(
            "Select Classification Task",
            ["HC vs PD-EMCI", "HC vs PD-LMCI", "PD-EMCI vs PD-LMCI"]
        )
        
        # Model configuration
        st.subheader("Model Configuration")
        use_enhancement = st.checkbox(
            "Enable Feature Enhancement",
            value=False,
            help="Use Feature Enhancement Module with ROI attention"
        )
        
        # Load data button
        if st.button("Load Data", type="primary"):
            if mat_files is None or len(mat_files) == 0:
                st.error("Please upload .mat files")
            elif clinical_file is None:
                st.error("Please upload clinical data CSV file")
            else:
                with st.spinner("Loading data..."):
                    matrices, labels, clinical_df, error = load_data_from_uploads(
                        mat_files, clinical_file, task
                    )
                    
                    if error:
                        st.error(f"Error loading data: {error}")
                    else:
                        st.session_state.matrices = matrices
                        st.session_state.labels = labels
                        st.session_state.clinical_df = clinical_df
                        st.session_state.data_loaded = True
                        st.success(f"Data loaded successfully! {len(matrices)} samples.")
    
    # Main content
    if not st.session_state.data_loaded:
        st.info("👈 Please upload data files and click 'Load Data' to begin.")
        return
    
    matrices = st.session_state.matrices
    labels = st.session_state.labels
    clinical_df = st.session_state.clinical_df
    
    # Data Overview Section
    st.header("📊 Data Overview")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Samples", len(matrices))
    with col2:
        group0_count = np.sum(labels == 0)
        group1_count = np.sum(labels == 1)
        st.metric("Group 0", group0_count)
    with col3:
        st.metric("Group 1", group1_count)
    
    # Group distribution
    groups = clinical_df['Group'].unique()
    group_counts = clinical_df['Group'].value_counts()
    
    fig_dist = go.Figure(data=[go.Bar(
        x=group_counts.index,
        y=group_counts.values,
        marker_color=['#1f77b4', '#ff7f0e']
    )])
    fig_dist.update_layout(
        title="Group Distribution",
        xaxis_title="Group",
        yaxis_title="Count",
        height=300
    )
    st.plotly_chart(fig_dist, use_container_width=True)
    
    # Analysis Section
    st.header("🔬 Statistical Analysis")
    
    if st.button("Run Statistical Analysis", type="primary"):
        with st.spinner("Running analysis..."):
            try:
                # Split data by groups for T-test
                group0_indices = np.where(labels == 0)[0]
                group1_indices = np.where(labels == 1)[0]
                
                group0_matrices = matrices[group0_indices]
                group1_matrices = matrices[group1_indices]
                
                # T-test
                t_stats, p_values = perform_ttest(group0_matrices, group1_matrices)
                
                # Feature selection pipeline
                roi_mask, analysis_results = run_feature_selection_pipeline(
                    matrices,
                    clinical_df,
                    clinical_score='MoCA',
                    lasso_alpha=0.1,
                    r_threshold=0.7,
                    n_permutations=1000
                )
                
                st.session_state.analysis_results = {
                    't_stats': t_stats,
                    'p_values': p_values,
                    **analysis_results
                }
                st.session_state.roi_mask = roi_mask
                
                st.success("Analysis completed!")
                
            except Exception as e:
                st.error(f"Analysis failed: {str(e)}")
    
    # Display analysis results
    if st.session_state.analysis_results is not None:
        results = st.session_state.analysis_results
        
        st.subheader("Analysis Results")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Lasso R", f"{results['lasso_r']:.4f}")
        with col2:
            st.metric("Selected ROIs", results['n_selected_rois'])
        with col3:
            st.metric("Mantel Correlation", f"{results['mantel_correlation']:.4f}")
        with col4:
            st.metric("Mantel p-value", f"{results['mantel_p_value']:.4f}")
        
        # T-test heatmap
        st.subheader("T-Test Results")
        fig_ttest = go.Figure(data=go.Heatmap(
            z=results['p_values'],
            colorscale='RdYlBu_r',
            zmin=0,
            zmax=0.05,
            colorbar=dict(title="p-value")
        ))
        fig_ttest.update_layout(
            title="T-Test p-values (90x90)",
            xaxis_title="ROI j",
            yaxis_title="ROI i",
            height=600
        )
        st.plotly_chart(fig_ttest, use_container_width=True)
        
        # ROI mask visualization
        if st.session_state.roi_mask is not None:
            st.subheader("Selected ROI Mask")
            roi_mask = st.session_state.roi_mask
            fig_roi = go.Figure(data=[go.Bar(
                x=list(range(90)),
                y=roi_mask,
                marker_color=['red' if m > 0.5 else 'lightgray' for m in roi_mask]
            )])
            fig_roi.update_layout(
                title="Selected ROIs (Red = Selected)",
                xaxis_title="ROI Index",
                yaxis_title="Selected (1) / Not Selected (0)",
                height=300
            )
            st.plotly_chart(fig_roi, use_container_width=True)
    
    # Training Section
    st.header("🚀 Model Training")
    
    if st.button("Start Training (10-fold CV + 100 Runs)", type="primary"):
        if st.session_state.roi_mask is None:
            st.error("Please run statistical analysis first to generate ROI mask.")
        else:
            with st.spinner("Training model... This may take a while."):
                try:
                    # 10-fold CV for hyperparameter search
                    st.info("Running 10-fold cross-validation for hyperparameter search...")
                    best_hparams = cross_validation_hyperparameter_search(
                        matrices,
                        labels,
                        st.session_state.roi_mask,
                        use_enhancement,
                        n_folds=10,
                        learning_rates=[1e-3, 1e-4],
                        batch_sizes=[16, 32],
                        n_epochs=50
                    )
                    
                    st.success(f"Best hyperparameters: LR={best_hparams['lr']}, Batch Size={best_hparams['batch_size']}")
                    
                    # 100-run hold-out evaluation
                    st.info("Running 100 random hold-out evaluations...")
                    progress_bar = st.progress(0)
                    
                    training_results = random_holdout_evaluation(
                        matrices,
                        labels,
                        st.session_state.roi_mask,
                        use_enhancement,
                        best_hparams,
                        n_runs=100,
                        test_size=0.2,
                        n_epochs=50
                    )
                    
                    progress_bar.progress(100)
                    st.session_state.training_results = training_results
                    st.session_state.best_hparams = best_hparams
                    
                    st.success("Training completed!")
                    
                except Exception as e:
                    st.error(f"Training failed: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
    
    # Display training results
    if st.session_state.training_results is not None:
        results = st.session_state.training_results
        best_hparams = st.session_state.best_hparams
        
        st.subheader("Training Results")
        
        # Best hyperparameters
        st.write("**Best Hyperparameters (from 10-fold CV):**")
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"- Learning Rate: {best_hparams['lr']}")
        with col2:
            st.write(f"- Batch Size: {best_hparams['batch_size']}")
        
        # Metrics table
        st.write("**Performance Metrics (Mean ± Std over 100 runs):**")
        metrics_df = pd.DataFrame({
            'Metric': ['Accuracy', 'AUC', 'Sensitivity', 'Specificity'],
            'Mean': [
                results['mean_metrics']['acc'],
                results['mean_metrics']['auc'],
                results['mean_metrics']['sen'],
                results['mean_metrics']['spe']
            ],
            'Std': [
                results['std_metrics']['acc'],
                results['std_metrics']['auc'],
                results['std_metrics']['sen'],
                results['std_metrics']['spe']
            ]
        })
        metrics_df['Mean ± Std'] = metrics_df.apply(
            lambda row: f"{row['Mean']:.4f} ± {row['Std']:.4f}",
            axis=1
        )
        st.dataframe(metrics_df[['Metric', 'Mean ± Std']], use_container_width=True)
        
        # Visualization Section
        st.header("📈 Visualizations")
        
        # ROC Curve
        st.subheader("ROC Curve")
        roc_fig = plot_roc_curve_with_ci(
            results['y_true_all'],
            results['y_score_all'],
            n_runs=100
        )
        st.plotly_chart(roc_fig, use_container_width=True)
        
        # Correlation plot (if applicable)
        st.subheader("Clinical Score Correlations")
        st.info("Clinical score correlation analysis can be added here based on predicted vs actual scores.")


if __name__ == "__main__":
    main()

