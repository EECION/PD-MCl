"""
Statistical analysis utilities for feature selection.

This module implements T-tests, Lasso regression, and Mantel test
for ROI selection in Structural Connectivity analysis.
"""

import warnings
from typing import Tuple, Optional
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, pearsonr
from sklearn.linear_model import Lasso
from skbio.stats.distance import mantel
from skbio import DistanceMatrix


def compute_node_strength(sc_matrices: np.ndarray) -> np.ndarray:
    """
    Compute node strength (row sums) for each SC matrix.
    
    Args:
        sc_matrices: Array of shape (N, 90, 90) containing SC matrices
        
    Returns:
        np.ndarray: Node strength matrix of shape (N, 90)
    """
    if sc_matrices.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {sc_matrices.shape}")
    
    if sc_matrices.shape[1] != 90 or sc_matrices.shape[2] != 90:
        raise ValueError(f"Expected matrices of shape (N, 90, 90), got {sc_matrices.shape}")
    
    # Compute row sums for each matrix
    # sc_matrices: (N, 90, 90) -> node_strength: (N, 90)
    node_strength = np.sum(sc_matrices, axis=2)  # Sum along columns (connections)
    
    return node_strength


def perform_ttest(
    group1: np.ndarray, 
    group2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform independent sample T-test on edges between two groups.
    
    Args:
        group1: SC matrices for group 1, shape (N1, 90, 90)
        group2: SC matrices for group 2, shape (N2, 90, 90)
        
    Returns:
        Tuple of (t_statistics, p_values), each of shape (90, 90)
    """
    if group1.ndim != 3 or group2.ndim != 3:
        raise ValueError("Both groups must be 3D arrays")
    
    if group1.shape[1:] != (90, 90) or group2.shape[1:] != (90, 90):
        raise ValueError("Both groups must contain 90x90 matrices")
    
    # Perform T-test for each edge (i, j)
    t_stats = np.zeros((90, 90))
    p_values = np.ones((90, 90))
    
    for i in range(90):
        for j in range(90):
            # Extract edge values for both groups
            group1_edges = group1[:, i, j]
            group2_edges = group2[:, i, j]
            
            # Perform T-test
            t_stat, p_val = ttest_ind(group1_edges, group2_edges)
            t_stats[i, j] = t_stat
            p_values[i, j] = p_val
    
    return t_stats, p_values


def lasso_feature_selection(
    node_strength: np.ndarray,
    clinical_scores: np.ndarray,
    alpha: float = 0.1,
    r_threshold: float = 0.7
) -> Tuple[np.ndarray, float]:
    """
    Perform Lasso regression on node strength to predict clinical scores.
    Select ROIs where model R > threshold and coefficient != 0.
    
    Args:
        node_strength: Node strength matrix of shape (N, 90)
        clinical_scores: Clinical scores of shape (N,)
        alpha: Lasso regularization parameter (default: 0.1)
        r_threshold: Minimum Pearson R threshold for ROI selection (default: 0.7)
        
    Returns:
        Tuple of (binary_mask, pearson_r):
            - binary_mask: Binary array of shape (90,) indicating selected ROIs
            - pearson_r: Pearson correlation coefficient
    """
    if node_strength.shape[0] != len(clinical_scores):
        raise ValueError(
            f"Number of samples mismatch: node_strength has {node_strength.shape[0]} samples, "
            f"clinical_scores has {len(clinical_scores)} samples"
        )
    
    if node_strength.shape[1] != 90:
        raise ValueError(f"Expected 90 ROIs, got {node_strength.shape[1]}")
    
    # Train Lasso model
    lasso = Lasso(alpha=alpha, max_iter=10000, random_state=42)
    lasso.fit(node_strength, clinical_scores)
    
    # Predict clinical scores
    y_pred = lasso.predict(node_strength)
    
    # Calculate Pearson R
    pearson_r, _ = pearsonr(clinical_scores, y_pred)
    
    # Select ROIs where: R > threshold AND coefficient != 0
    coefficients = lasso.coef_
    binary_mask = np.zeros(90, dtype=bool)
    
    if pearson_r > r_threshold:
        # Only select if R is above threshold
        binary_mask = (np.abs(coefficients) > 1e-6)  # Non-zero coefficients
    else:
        warnings.warn(
            f"Pearson R ({pearson_r:.4f}) is below threshold ({r_threshold}). "
            f"No ROIs selected."
        )
    
    n_selected = np.sum(binary_mask)
    if n_selected == 0:
        warnings.warn(
            f"No ROIs selected. R={pearson_r:.4f}, threshold={r_threshold}. "
            f"Consider adjusting alpha or threshold."
        )
    
    return binary_mask.astype(np.float32), pearson_r


def mantel_test_validation(
    sc_matrices: np.ndarray,
    clinical_scores: np.ndarray,
    roi_mask: np.ndarray,
    n_permutations: int = 1000
) -> Tuple[float, float]:
    """
    Perform Mantel test to validate correlation between SC similarity and clinical score similarity.
    
    Args:
        sc_matrices: SC matrices of shape (N, 90, 90)
        clinical_scores: Clinical scores of shape (N,)
        roi_mask: Binary mask of shape (90,) indicating selected ROIs
        n_permutations: Number of permutations for Mantel test (default: 1000)
        
    Returns:
        Tuple of (correlation_coefficient, p_value)
    """
    if sc_matrices.shape[0] != len(clinical_scores):
        raise ValueError("Number of samples mismatch")
    
    if roi_mask.shape != (90,):
        raise ValueError(f"Expected roi_mask of shape (90,), got {roi_mask.shape}")
    
    # Apply ROI mask: extract only selected ROIs from each matrix
    # For each matrix, we'll compute the mean connectivity of selected ROIs
    # Alternative: extract submatrix of selected ROIs
    selected_rois = np.where(roi_mask > 0.5)[0]
    
    if len(selected_rois) == 0:
        raise ValueError("No ROIs selected in roi_mask")
    
    # Extract submatrices for selected ROIs
    # sc_matrices: (N, 90, 90) -> extract (N, n_selected, n_selected)
    n_samples = sc_matrices.shape[0]
    n_selected = len(selected_rois)
    
    # Extract connectivity submatrices
    submatrices = sc_matrices[:, selected_rois[:, None], selected_rois]  # (N, n_selected, n_selected)
    
    # Compute distance matrices
    # SC distance: 1 - correlation between matrices
    # Clinical distance: absolute difference
    
    sc_distances = np.zeros((n_samples, n_samples))
    clinical_distances = np.zeros((n_samples, n_samples))
    
    for i in range(n_samples):
        for j in range(n_samples):
            # SC distance: 1 - Pearson correlation between connectivity patterns
            # Flatten the submatrices and compute correlation
            vec_i = submatrices[i].flatten()
            vec_j = submatrices[j].flatten()
            
            if np.std(vec_i) == 0 or np.std(vec_j) == 0:
                corr = 0.0
            else:
                corr, _ = pearsonr(vec_i, vec_j)
                if np.isnan(corr):
                    corr = 0.0
            
            sc_distances[i, j] = 1.0 - corr
            
            # Clinical distance: absolute difference
            clinical_distances[i, j] = abs(clinical_scores[i] - clinical_scores[j])
    
    # Convert to DistanceMatrix objects for skbio
    sc_dm = DistanceMatrix(sc_distances)
    clinical_dm = DistanceMatrix(clinical_distances)
    
    # Perform Mantel test
    try:
        correlation, p_value, n = mantel(
            sc_dm,
            clinical_dm,
            method='pearson',
            permutations=n_permutations,
            alternative='two-sided'
        )
    except Exception as e:
        warnings.warn(f"Mantel test failed: {str(e)}. Returning NaN values.")
        return np.nan, np.nan
    
    return float(correlation), float(p_value)


def run_feature_selection_pipeline(
    sc_matrices: np.ndarray,
    clinical_df: pd.DataFrame,
    clinical_score: str = 'MoCA',
    lasso_alpha: float = 0.1,
    r_threshold: float = 0.7,
    n_permutations: int = 1000
) -> Tuple[np.ndarray, dict]:
    """
    Run complete feature selection pipeline: Node Strength → Lasso → Mantel Test.
    
    Args:
        sc_matrices: SC matrices of shape (N, 90, 90)
        clinical_df: DataFrame with clinical scores
        clinical_score: Name of clinical score column to use (default: 'MoCA')
        lasso_alpha: Lasso regularization parameter (default: 0.1)
        r_threshold: Minimum Pearson R threshold (default: 0.7)
        n_permutations: Number of permutations for Mantel test (default: 1000)
        
    Returns:
        Tuple of (roi_mask, results_dict):
            - roi_mask: Binary mask of shape (90,) indicating selected ROIs
            - results_dict: Dictionary with analysis results:
                - 'node_strength': (N, 90) array
                - 'lasso_r': Pearson R from Lasso
                - 'n_selected_rois': Number of selected ROIs
                - 'mantel_correlation': Mantel test correlation
                - 'mantel_p_value': Mantel test p-value
    """
    if clinical_score not in clinical_df.columns:
        raise ValueError(
            f"Clinical score '{clinical_score}' not found in DataFrame. "
            f"Available columns: {list(clinical_df.columns)}"
        )
    
    # Step 1: Compute node strength
    node_strength = compute_node_strength(sc_matrices)
    
    # Step 2: Lasso feature selection
    clinical_scores = clinical_df[clinical_score].values
    roi_mask, lasso_r = lasso_feature_selection(
        node_strength,
        clinical_scores,
        alpha=lasso_alpha,
        r_threshold=r_threshold
    )
    
    n_selected_rois = int(np.sum(roi_mask))
    
    # Step 3: Mantel test validation (only if ROIs were selected)
    mantel_corr = np.nan
    mantel_p = np.nan
    
    if n_selected_rois > 0:
        try:
            mantel_corr, mantel_p = mantel_test_validation(
                sc_matrices,
                clinical_scores,
                roi_mask,
                n_permutations=n_permutations
            )
        except Exception as e:
            warnings.warn(f"Mantel test failed: {str(e)}")
    
    results_dict = {
        'node_strength': node_strength,
        'lasso_r': lasso_r,
        'n_selected_rois': n_selected_rois,
        'mantel_correlation': mantel_corr,
        'mantel_p_value': mantel_p,
        'clinical_score': clinical_score
    }
    
    return roi_mask, results_dict

