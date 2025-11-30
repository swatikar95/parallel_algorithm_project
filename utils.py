"""
Utility functions for Diabetes Readmission Prediction (PyTorch)
Parallel Algorithms Course - Performance Tracking Focus
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, f1_score, accuracy_score
)
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from typing import Tuple, Dict, List, Any
import json
import os
import time
from datetime import datetime

plt.style.use('seaborn-v0_8-darkgrid')


# ============================================================
# PERFORMANCE TRACKING CLASS (KEY FOR PARALLEL ALGORITHMS)
# ============================================================

class PerformanceTracker:
    """Track parallel performance metrics for course analysis"""
    
    def __init__(self, world_size: int = 1, rank: int = 0):
        self.world_size = world_size
        self.rank = rank
        self.is_master = (rank == 0)
        
        # Time tracking
        self.times = {
            'total': 0.0,
            'data_loading': 0.0,
            'computation': 0.0,
            'communication': 0.0,
            'epoch_times': [],
            'batch_times': []
        }
        
        # Performance metrics
        self.metrics = {
            'speedup': 0.0,
            'efficiency': 0.0,
            'throughput': 0.0,  # samples/second
            'scalability': 0.0
        }
        
        # Load balance
        self.load_info = {
            'samples_per_rank': [],
            'time_per_rank': [],
            'load_imbalance': 0.0
        }
    
    def start_timer(self, name: str):
        """Start a named timer"""
        setattr(self, f'_start_{name}', time.time())
    
    def stop_timer(self, name: str):
        """Stop a named timer and accumulate time"""
        start_time = getattr(self, f'_start_{name}', None)
        if start_time:
            elapsed = time.time() - start_time
            if name in self.times:
                self.times[name] += elapsed
            return elapsed
        return 0.0
    
    def calculate_speedup(self, sequential_time: float):
        """Calculate speedup: T_sequential / T_parallel"""
        if self.times['total'] > 0:
            self.metrics['speedup'] = sequential_time / self.times['total']
        return self.metrics['speedup']
    
    def calculate_efficiency(self):
        """Calculate efficiency: Speedup / Number_of_processors"""
        if self.world_size > 0:
            self.metrics['efficiency'] = self.metrics['speedup'] / self.world_size
        return self.metrics['efficiency']
    
    def calculate_throughput(self, num_samples: int):
        """Calculate throughput: samples per second"""
        if self.times['total'] > 0:
            self.metrics['throughput'] = num_samples / self.times['total']
        return self.metrics['throughput']
    
    def get_summary(self) -> Dict[str, Any]:
        """Get performance summary"""
        return {
            'world_size': self.world_size,
            'rank': self.rank,
            'times': self.times,
            'metrics': self.metrics,
            'load_info': self.load_info
        }


# ============================================================
# DATA LOADING
# ============================================================

def load_preprocessed_data(file_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load preprocessed data from .npz file"""
    try:
        data = np.load(file_path)
        X = data['X']
        y = data['y']
        print(f"Data loaded: X shape: {X.shape}, y shape: {y.shape}")
        print(f"Positive ratio: {np.mean(y):.4f}")
        return X, y
    except Exception as e:
        raise FileNotFoundError(f"Error loading data: {str(e)}")


def load_feature_names(file_path: str) -> List[str]:
    """Load feature names from text file"""
    feature_names = []
    try:
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('FEATURE') and not line.startswith('='):
                    if '. ' in line:
                        feature_names.append(line.split('. ', 1)[1])
        print(f"Loaded {len(feature_names)} features")
        return feature_names
    except Exception as e:
        print(f"Warning: Could not load features: {e}")
        return [f"feature_{i}" for i in range(48)]


def split_data(X: np.ndarray, y: np.ndarray, test_size: float = 0.15, 
               random_state: int = 42) -> Tuple:
    """Split data into train and test sets"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"\nData split:")
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"  Train pos: {np.mean(y_train):.4f}, Test pos: {np.mean(y_test):.4f}")
    
    return X_train, X_test, y_train, y_test


def compute_class_weights_dict(y: np.ndarray) -> Dict[int, float]:
    """Compute class weights for imbalanced dataset"""
    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    class_weights = {int(c): w for c, w in zip(classes, weights)}
    
    print(f"\nClass weights: {class_weights}")
    return class_weights


# ============================================================
# PYTORCH MODEL
# ============================================================

class DiabetesReadmissionNet(nn.Module):
    """PyTorch neural network for readmission prediction"""
    
    def __init__(self, input_dim: int, hidden_layers: List[int], 
                 dropout_rate: float = 0.3):
        super(DiabetesReadmissionNet, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


def build_model(input_dim: int, hidden_layers: List[int], 
                dropout_rate: float = 0.3, device: str = 'cpu') -> nn.Module:
    """Build and initialize model"""
    model = DiabetesReadmissionNet(input_dim, hidden_layers, dropout_rate)
    model = model.to(device)
    
    print(f"\nModel built on device: {device}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model


# ============================================================
# TRAINING UTILITIES
# ============================================================

def train_epoch(model: nn.Module, train_loader: DataLoader, 
                optimizer: torch.optim.Optimizer, criterion: nn.Module,
                device: str, tracker: PerformanceTracker = None) -> float:
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    
    if tracker:
        tracker.start_timer('computation')
    
    for batch_idx, (data, target) in enumerate(train_loader):
        batch_start = time.time()
        
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target.unsqueeze(1).float())
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if tracker:
            tracker.times['batch_times'].append(time.time() - batch_start)
    
    if tracker:
        tracker.stop_timer('computation')
    
    return total_loss / len(train_loader)


def validate(model: nn.Module, val_loader: DataLoader, 
             criterion: nn.Module, device: str) -> Tuple[float, float]:
    """Validate model"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target.unsqueeze(1).float())
            total_loss += loss.item()
            
            predicted = (output >= 0.5).float()
            total += target.size(0)
            correct += (predicted.squeeze() == target).sum().item()
    
    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total
    
    return avg_loss, accuracy


def evaluate_model(model: nn.Module, X_test: np.ndarray, y_test: np.ndarray,
                   device: str, threshold: float = 0.45) -> Dict[str, Any]:
    """Evaluate model performance"""
    model.eval()
    
    X_tensor = torch.FloatTensor(X_test).to(device)
    
    with torch.no_grad():
        y_pred_proba = model(X_tensor).cpu().numpy()
    
    y_pred = (y_pred_proba > threshold).astype(int).flatten()
    y_pred_proba = y_pred_proba.flatten()
    
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    
    precision = report.get('1', {}).get('precision', 0.0)
    recall = report.get('1', {}).get('recall', 0.0)
    f1 = report.get('1', {}).get('f1-score', 0.0)
    
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'fpr': fpr,
        'tpr': tpr
    }
    
    print(f"\nEvaluation: Acc={accuracy:.4f}, AUC={roc_auc:.4f}, F1={f1:.4f}")
    
    return results


# ============================================================
# VISUALIZATION
# ============================================================

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         save_path: str = None, normalize: bool = True):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='.3f' if normalize else 'd', 
                cmap='Blues', xticklabels=['Not Readmit', 'Readmit'],
                yticklabels=['Not Readmit', 'Readmit'])
    plt.title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved: {save_path}")
    plt.close()


def plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray, roc_auc: float,
                   save_path: str = None):
    """Plot ROC curve"""
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved: {save_path}")
    plt.close()


def plot_training_history(history: Dict[str, List], save_path: str = None):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[1].plot(history['val_acc'], label='Val Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history saved: {save_path}")
    plt.close()


def save_results(results: Dict[str, Any], save_path: str):
    """Save results to JSON"""
    serializable = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            serializable[key] = value.tolist()
        elif isinstance(value, (np.float32, np.float64)):
            serializable[key] = float(value)
        elif key not in ['y_pred', 'y_pred_proba', 'fpr', 'tpr']:
            serializable[key] = value
    
    with open(save_path, 'w') as f:
        json.dump(serializable, f, indent=4)
    print(f"Results saved: {save_path}")


def get_timestamp() -> str:
    """Get timestamp string"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


if __name__ == "__main__":
    print("PyTorch utilities loaded successfully!")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"PyTorch version: {torch.__version__}")