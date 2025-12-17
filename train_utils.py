"""
Training utilities for model training and evaluation.

This module implements training loops, cross-validation, and evaluation protocols.
"""

from typing import Dict, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import warnings


class SCDataSet(Dataset):
    """Dataset class for Structural Connectivity matrices."""
    
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        Args:
            X: SC matrices of shape (N, 90, 90)
            y: Labels of shape (N,)
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        
        # Add channel dimension: (N, 90, 90) -> (N, 1, 90, 90)
        if self.X.ndim == 3:
            self.X = self.X.unsqueeze(1)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device
) -> float:
    """
    Train model for one epoch.
    
    Args:
        model: PyTorch model
        dataloader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device (CPU or CUDA)
        
    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    for batch_X, batch_y in dataloader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(batch_X)
        loss = criterion(logits, batch_y)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches if n_batches > 0 else 0.0


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate model on a dataset.
    
    Args:
        model: PyTorch model
        dataloader: Data loader
        criterion: Loss function
        device: Device (CPU or CUDA)
        
    Returns:
        Tuple of (loss, y_true, y_pred_probs):
            - loss: Average loss
            - y_true: True labels
            - y_pred_probs: Prediction probabilities for class 1
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    
    y_true_list = []
    y_pred_probs_list = []
    
    with torch.no_grad():
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            # Forward pass
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            
            # Get predictions
            probs = torch.softmax(logits, dim=1)
            y_pred_probs_list.append(probs[:, 1].cpu().numpy())
            y_true_list.append(batch_y.cpu().numpy())
            
            total_loss += loss.item()
            n_batches += 1
    
    y_true = np.concatenate(y_true_list)
    y_pred_probs = np.concatenate(y_pred_probs_list)
    avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
    
    return avg_loss, y_true, y_pred_probs


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray
) -> Dict[str, float]:
    """
    Calculate classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_score: Prediction scores/probabilities for positive class
        
    Returns:
        Dictionary with metrics: 'acc', 'auc', 'sen', 'spe'
    """
    acc = accuracy_score(y_true, y_pred)
    
    # AUC
    try:
        auc = roc_auc_score(y_true, y_score)
    except ValueError:
        # Handle case where only one class is present
        auc = np.nan
    
    # Sensitivity (Recall) and Specificity from confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        # Edge case: only one class predicted
        sen = np.nan
        spe = np.nan
    
    return {
        'acc': float(acc),
        'auc': float(auc) if not np.isnan(auc) else np.nan,
        'sen': float(sen) if not np.isnan(sen) else np.nan,
        'spe': float(spe) if not np.isnan(spe) else np.nan
    }


def cross_validation_hyperparameter_search(
    X: np.ndarray,
    y: np.ndarray,
    roi_mask: Optional[np.ndarray],
    use_enhancement: bool,
    n_folds: int = 10,
    learning_rates: list = [1e-3, 1e-4],
    batch_sizes: list = [16, 32],
    n_epochs: int = 50,
    random_state: int = 42
) -> Dict:
    """
    Perform 10-fold cross-validation with hyperparameter grid search.
    
    Args:
        X: SC matrices of shape (N, 90, 90)
        y: Labels of shape (N,)
        roi_mask: Binary ROI mask of shape (90,) for enhancement module
        use_enhancement: Whether to use enhancement module
        n_folds: Number of CV folds (default: 10)
        learning_rates: List of learning rates to search (default: [1e-3, 1e-4])
        batch_sizes: List of batch sizes to search (default: [16, 32])
        n_epochs: Number of epochs per fold (default: 50)
        random_state: Random seed (default: 42)
        
    Returns:
        Dictionary with best hyperparameters: {'lr': float, 'batch_size': int, 'cv_scores': dict}
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Setup
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    criterion = nn.CrossEntropyLoss()
    
    best_score = -np.inf
    best_params = None
    all_cv_scores = []
    
    # Grid search
    for lr in learning_rates:
        for batch_size in batch_sizes:
            fold_scores = []
            
            for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X)):
                # Split data
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                # Create data loaders
                train_dataset = SCDataSet(X_train, y_train)
                val_dataset = SCDataSet(X_val, y_val)
                train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
                
                # Initialize model
                from model import FCNClassifier
                model = FCNClassifier(use_enhancement=use_enhancement, roi_mask=roi_mask)
                model = model.to(device)
                optimizer = optim.Adam(model.parameters(), lr=lr)
                
                # Train
                for epoch in range(n_epochs):
                    train_epoch(model, train_loader, criterion, optimizer, device)
                
                # Evaluate
                _, y_true, y_score = evaluate_model(model, val_loader, criterion, device)
                y_pred = (y_score > 0.5).astype(int)
                metrics = calculate_metrics(y_true, y_pred, y_score)
                
                fold_scores.append(metrics['acc'])
                
                # Clean up
                del model
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            # Average score across folds
            avg_score = np.mean(fold_scores)
            all_cv_scores.append({
                'lr': lr,
                'batch_size': batch_size,
                'mean_acc': avg_score,
                'std_acc': np.std(fold_scores),
                'fold_scores': fold_scores
            })
            
            # Update best
            if avg_score > best_score:
                best_score = avg_score
                best_params = {'lr': lr, 'batch_size': batch_size}
    
    return {
        'lr': best_params['lr'],
        'batch_size': best_params['batch_size'],
        'best_cv_score': best_score,
        'cv_scores': all_cv_scores
    }


def random_holdout_evaluation(
    X: np.ndarray,
    y: np.ndarray,
    roi_mask: Optional[np.ndarray],
    use_enhancement: bool,
    best_hparams: Dict,
    n_runs: int = 100,
    test_size: float = 0.2,
    n_epochs: int = 50,
    random_state: int = 42
) -> Dict:
    """
    Perform random hold-out evaluation with 100 iterations.
    
    Args:
        X: SC matrices of shape (N, 90, 90)
        y: Labels of shape (N,)
        roi_mask: Binary ROI mask of shape (90,) for enhancement module
        use_enhancement: Whether to use enhancement module
        best_hparams: Best hyperparameters from CV: {'lr': float, 'batch_size': int}
        n_runs: Number of random splits (default: 100)
        test_size: Test set proportion (default: 0.2)
        n_epochs: Number of training epochs (default: 50)
        random_state: Random seed (default: 42)
        
    Returns:
        Dictionary with results:
            - 'metrics': List of metric dicts for each run
            - 'y_true_all': Concatenated true labels
            - 'y_score_all': Concatenated prediction probabilities
            - 'mean_metrics': Average metrics
            - 'std_metrics': Standard deviations
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = nn.CrossEntropyLoss()
    
    all_metrics = []
    y_true_all = []
    y_score_all = []
    
    lr = best_hparams['lr']
    batch_size = best_hparams['batch_size']
    
    for run_idx in range(n_runs):
        # Random split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state + run_idx, stratify=y
        )
        
        # Create data loaders
        train_dataset = SCDataSet(X_train, y_train)
        test_dataset = SCDataSet(X_test, y_test)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # Initialize model
        from model import FCNClassifier
        model = FCNClassifier(use_enhancement=use_enhancement, roi_mask=roi_mask)
        model = model.to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        
        # Train
        for epoch in range(n_epochs):
            train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Evaluate
        _, y_true, y_score = evaluate_model(model, test_loader, criterion, device)
        y_pred = (y_score > 0.5).astype(int)
        metrics = calculate_metrics(y_true, y_pred, y_score)
        
        all_metrics.append(metrics)
        y_true_all.append(y_true)
        y_score_all.append(y_score)
        
        # Clean up
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # Concatenate all results
    y_true_all = np.concatenate(y_true_all)
    y_score_all = np.concatenate(y_score_all)
    
    # Calculate mean and std
    mean_metrics = {
        'acc': np.nanmean([m['acc'] for m in all_metrics]),
        'auc': np.nanmean([m['auc'] for m in all_metrics if not np.isnan(m['auc'])]),
        'sen': np.nanmean([m['sen'] for m in all_metrics if not np.isnan(m['sen'])]),
        'spe': np.nanmean([m['spe'] for m in all_metrics if not np.isnan(m['spe'])])
    }
    
    std_metrics = {
        'acc': np.nanstd([m['acc'] for m in all_metrics]),
        'auc': np.nanstd([m['auc'] for m in all_metrics if not np.isnan(m['auc'])]),
        'sen': np.nanstd([m['sen'] for m in all_metrics if not np.isnan(m['sen'])]),
        'spe': np.nanstd([m['spe'] for m in all_metrics if not np.isnan(m['spe'])])
    }
    
    return {
        'metrics': all_metrics,
        'y_true_all': y_true_all,
        'y_score_all': y_score_all,
        'mean_metrics': mean_metrics,
        'std_metrics': std_metrics
    }

