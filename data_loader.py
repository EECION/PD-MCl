"""
Data loading utilities for PD-MCI classification application.

This module handles loading and preprocessing of Structural Connectivity matrices
from .mat files and clinical data from CSV files.
"""

import os
import re
import warnings
from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd
from scipy.io import loadmat


def load_mat_file(filepath: str) -> np.ndarray:
    """
    Load a .mat file and extract the 90x90 connectivity matrix.
    
    Args:
        filepath: Path to the .mat file
        
    Returns:
        np.ndarray: Connectivity matrix of shape (90, 90)
        
    Raises:
        ValueError: If no 90x90 matrix is found in the file
        FileNotFoundError: If the file doesn't exist
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    # Load .mat file
    mat_data = loadmat(filepath, squeeze_me=False)
    
    # Remove MATLAB metadata keys
    mat_keys = [k for k in mat_data.keys() if not k.startswith('__')]
    
    # Try common key names first
    preferred_keys = ['connectivity', 'data', 'SC', 'matrix', 'conn']
    for key in preferred_keys:
        if key in mat_keys:
            data = mat_data[key]
            if isinstance(data, np.ndarray) and data.shape == (90, 90):
                return data.astype(np.float32)
    
    # Auto-detect: find first variable with shape (90, 90)
    for key in mat_keys:
        data = mat_data[key]
        if isinstance(data, np.ndarray) and data.shape == (90, 90):
            warnings.warn(f"Using key '{key}' for matrix in {filepath}")
            return data.astype(np.float32)
    
    raise ValueError(
        f"No 90x90 matrix found in {filepath}. "
        f"Available keys: {mat_keys}. "
        f"Shapes found: {[mat_data[k].shape if isinstance(mat_data[k], np.ndarray) else 'non-array' for k in mat_keys]}"
    )


def load_clinical_data(csv_path: str) -> pd.DataFrame:
    """
    Load and clean clinical data from CSV file.
    
    Args:
        csv_path: Path to the CSV file containing clinical data
        
    Returns:
        pd.DataFrame: Cleaned DataFrame with columns: Subject_ID, Group, MoCA, GDS, CDR, FAQ
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If required columns are missing or invalid group labels found
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File not found: {csv_path}")
    
    # Load CSV
    df = pd.read_csv(csv_path)
    
    # Required columns
    required_columns = ['Subject_ID', 'Group', 'MoCA', 'GDS', 'CDR', 'FAQ']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    # Drop rows with missing values in required columns
    initial_count = len(df)
    df = df.dropna(subset=required_columns)
    dropped_count = initial_count - len(df)
    if dropped_count > 0:
        warnings.warn(f"Dropped {dropped_count} rows with missing values")
    
    # Validate Group labels
    valid_groups = {'HC', 'PD-EMCI', 'PD-LMCI'}
    invalid_groups = set(df['Group'].unique()) - valid_groups
    if invalid_groups:
        raise ValueError(
            f"Invalid group labels found: {invalid_groups}. "
            f"Valid labels are: {valid_groups}"
        )
    
    # Ensure Subject_ID is string
    df['Subject_ID'] = df['Subject_ID'].astype(str)
    
    return df.reset_index(drop=True)


def extract_subject_id(filename: str) -> Optional[str]:
    """
    Extract subject ID from filename.
    
    Handles formats like:
    - '3001.mat' -> '3001'
    - 'sub-3001.mat' -> '3001'
    - 'subject_3001.mat' -> '3001'
    
    Args:
        filename: Name of the file (with or without path)
        
    Returns:
        str: Extracted subject ID, or None if not found
    """
    # Get just the filename without path
    basename = os.path.basename(filename)
    
    # Remove extension
    name_without_ext = os.path.splitext(basename)[0]
    
    # Try to extract ID patterns
    # Pattern 1: sub-XXXX or sub_XXXX
    match = re.search(r'(?:sub[-_]?)?(\d+)', name_without_ext, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # Pattern 2: Just numbers
    match = re.search(r'^(\d+)$', name_without_ext)
    if match:
        return match.group(1)
    
    return None


def match_data(mat_dir: str, clinical_df: pd.DataFrame) -> Dict[str, Tuple[np.ndarray, pd.Series]]:
    """
    Match .mat files to clinical data by Subject_ID.
    
    Args:
        mat_dir: Directory containing .mat files
        clinical_df: DataFrame with clinical data (must have 'Subject_ID' column)
        
    Returns:
        Dict[str, Tuple]: Dictionary mapping subject_id to (matrix, clinical_row)
        Format: {subject_id: (matrix [90, 90], clinical_data [Series])}
        
    Raises:
        FileNotFoundError: If mat_dir doesn't exist
        ValueError: If clinical_df doesn't have 'Subject_ID' column
    """
    if not os.path.isdir(mat_dir):
        raise FileNotFoundError(f"Directory not found: {mat_dir}")
    
    if 'Subject_ID' not in clinical_df.columns:
        raise ValueError("clinical_df must have 'Subject_ID' column")
    
    # Create mapping from Subject_ID to clinical data row
    clinical_dict = {}
    for idx, row in clinical_df.iterrows():
        subject_id = str(row['Subject_ID'])
        clinical_dict[subject_id] = row
    
    # Find all .mat files
    mat_files = [f for f in os.listdir(mat_dir) if f.endswith('.mat')]
    
    if not mat_files:
        raise ValueError(f"No .mat files found in {mat_dir}")
    
    # Match files to clinical data
    matched_data = {}
    unmatched_files = []
    unmatched_subjects = set(clinical_dict.keys())
    
    for mat_file in mat_files:
        filepath = os.path.join(mat_dir, mat_file)
        subject_id = extract_subject_id(mat_file)
        
        if subject_id is None:
            warnings.warn(f"Could not extract subject ID from filename: {mat_file}")
            unmatched_files.append(mat_file)
            continue
        
        if subject_id not in clinical_dict:
            warnings.warn(
                f"Subject ID '{subject_id}' from file '{mat_file}' not found in clinical data"
            )
            unmatched_files.append(mat_file)
            continue
        
        try:
            matrix = load_mat_file(filepath)
            matched_data[subject_id] = (matrix, clinical_dict[subject_id])
            unmatched_subjects.discard(subject_id)
        except Exception as e:
            warnings.warn(f"Error loading {mat_file}: {str(e)}")
            unmatched_files.append(mat_file)
    
    if unmatched_subjects:
        warnings.warn(
            f"{len(unmatched_subjects)} subjects in clinical data have no matching .mat files: "
            f"{list(unmatched_subjects)[:10]}{'...' if len(unmatched_subjects) > 10 else ''}"
        )
    
    if not matched_data:
        raise ValueError(
            "No successful matches found. Please check that:\n"
            "1. .mat files are in the specified directory\n"
            "2. Filenames contain subject IDs that match Subject_ID in clinical data\n"
            "3. .mat files contain 90x90 matrices"
        )
    
    return matched_data


def filter_task(
    data_dict: Dict[str, Tuple[np.ndarray, pd.Series]], 
    task: str
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Filter data for a specific binary classification task.
    
    Args:
        data_dict: Dictionary from match_data() function
        task: Task name, one of:
            - "HC vs PD-EMCI"
            - "HC vs PD-LMCI"
            - "PD-EMCI vs PD-LMCI"
            
    Returns:
        Tuple containing:
            - matrices: np.ndarray of shape (N, 90, 90)
            - labels: np.ndarray of shape (N,) with values 0 or 1
            - clinical_df: pd.DataFrame with filtered clinical data
            
    Raises:
        ValueError: If task name is invalid or insufficient data for groups
    """
    valid_tasks = {
        "HC vs PD-EMCI": ["HC", "PD-EMCI"],
        "HC vs PD-LMCI": ["HC", "PD-LMCI"],
        "PD-EMCI vs PD-LMCI": ["PD-EMCI", "PD-LMCI"]
    }
    
    if task not in valid_tasks:
        raise ValueError(
            f"Invalid task: {task}. Valid tasks are: {list(valid_tasks.keys())}"
        )
    
    groups = valid_tasks[task]
    group0, group1 = groups[0], groups[1]
    
    # Filter data by groups
    matrices_list = []
    labels_list = []
    clinical_rows = []
    
    for subject_id, (matrix, clinical_row) in data_dict.items():
        group = clinical_row['Group']
        if group == group0:
            matrices_list.append(matrix)
            labels_list.append(0)
            clinical_rows.append(clinical_row)
        elif group == group1:
            matrices_list.append(matrix)
            labels_list.append(1)
            clinical_rows.append(clinical_row)
    
    if not matrices_list:
        raise ValueError(f"No data found for task: {task}")
    
    # Count samples per group
    group0_count = labels_list.count(0)
    group1_count = labels_list.count(1)
    
    if group0_count == 0:
        raise ValueError(f"No samples found for group: {group0}")
    if group1_count == 0:
        raise ValueError(f"No samples found for group: {group1}")
    
    # Convert to numpy arrays
    matrices = np.stack(matrices_list, axis=0)  # (N, 90, 90)
    labels = np.array(labels_list, dtype=np.int64)  # (N,)
    clinical_df = pd.DataFrame(clinical_rows).reset_index(drop=True)
    
    return matrices, labels, clinical_df

