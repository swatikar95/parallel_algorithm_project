"""
Configuration file for Diabetes Readmission Prediction (PyTorch)
Parallel Algorithms Course - Performance Analysis Focus
"""

import os
import torch
from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class ModelConfig:
    """Model architecture and hyperparameters"""
    # Input/Output dimensions
    input_dim: int = 48
    hidden_layers: List[int] = None
    output_dim: int = 1
    
    # Training hyperparameters
    learning_rate: float = 0.001
    batch_size: int = 1024
    epochs: int = 70
    validation_split: float = 0.2
    
    # Regularization
    dropout_rate: float = 0.2
    weight_decay: float = 0.0001
    
    # Early stopping
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.001
    
    # Device configuration
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_class_weights: bool = True
    
    def __post_init__(self):
        if self.hidden_layers is None:
            self.hidden_layers = [512, 256, 128, 64]


@dataclass
class DataConfig:
    """Data paths and preprocessing settings"""
    data_dir: str = "."
    preprocessed_data_file: str = "preprocessed_data_binary.npz"
    feature_names_file: str = "feature_names.txt"
    label_mapping_file: str = "label_encoder_mapping.txt"
    
    output_dir: str = "outputs"
    models_dir: str = "outputs/models"
    plots_dir: str = "outputs/plots"
    logs_dir: str = "outputs/logs"
    
    test_size: float = 0.15
    random_state: int = 42
    
    def __post_init__(self):
        for directory in [self.output_dir, self.models_dir, self.plots_dir, self.logs_dir]:
            os.makedirs(directory, exist_ok=True)
    
    @property
    def preprocessed_data_path(self) -> str:
        return os.path.join(self.data_dir, self.preprocessed_data_file)
    
    @property
    def feature_names_path(self) -> str:
        return os.path.join(self.data_dir, self.feature_names_file)


@dataclass
class ParallelConfig:
    """Parallel performance tracking - KEY FOR COURSE"""
    use_mpi: bool = True
    strategy: str = "data_parallel"
    sync_frequency: int = 1
    
    # PERFORMANCE TRACKING (FOCUS FOR PARALLEL ALGORITHMS)
    track_speedup: bool = True
    track_efficiency: bool = True
    track_scalability: bool = True
    track_communication_overhead: bool = True
    measure_load_balance: bool = True
    enable_profiling: bool = True
    
    def get_world_size(self) -> int:
        if not self.use_mpi:
            return 1
        try:
            from mpi4py import MPI
            return MPI.COMM_WORLD.Get_size()
        except ImportError:
            return 1
    
    def get_rank(self) -> int:
        if not self.use_mpi:
            return 0
        try:
            from mpi4py import MPI
            return MPI.COMM_WORLD.Get_rank()
        except ImportError:
            return 0


@dataclass
class SequentialConfig:
    """Sequential training configuration"""
    num_workers: int = 4
    verbose: int = 1
    save_best_only: bool = True
    save_frequency: int = 5


@dataclass
class AnalysisConfig:
    """Analysis with PARALLEL PERFORMANCE FOCUS"""
    figure_dpi: int = 300
    figure_format: str = "png"
    plot_style: str = "seaborn-v0_8-darkgrid"
    
    # Standard ML plots
    show_confusion_matrix: bool = True
    normalize_cm: bool = True
    plot_roc_curve: bool = True
    plot_learning_curves: bool = True
    compute_feature_importance: bool = True
    top_n_features: int = 20
    
    # PARALLEL PERFORMANCE PLOTS (KEY ADDITIONS)
    plot_speedup_curve: bool = True
    plot_efficiency_curve: bool = True
    plot_scalability: bool = True
    plot_strong_scaling: bool = True
    plot_weak_scaling: bool = True
    plot_communication_overhead: bool = True
    plot_load_balance: bool = True
    plot_throughput: bool = True
    plot_training_time_breakdown: bool = True
    
    # Theoretical bounds
    show_ideal_speedup: bool = True
    show_amdahl_law: bool = True
    
    compare_models: bool = True


class Config:
    """Master configuration class"""
    
    def __init__(self):
        self.model = ModelConfig()
        self.data = DataConfig()
        self.parallel = ParallelConfig()
        self.sequential = SequentialConfig()
        self.analysis = AnalysisConfig()
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            'model': vars(self.model),
            'data': vars(self.data),
            'parallel': vars(self.parallel),
            'sequential': vars(self.sequential),
            'analysis': vars(self.analysis)
        }
    
    def print_config(self):
        print("=" * 70)
        print("PARALLEL ALGORITHMS COURSE - DIABETES READMISSION")
        print("=" * 70)
        print(f"\n[MODEL] Layers: {self.model.hidden_layers}, Device: {self.model.device}")
        print(f"[PARALLEL] Procs: {self.parallel.get_world_size()}, Track Perf: {self.parallel.track_speedup}")
        print(f"[ANALYSIS] Speedup: {self.analysis.plot_speedup_curve}, Efficiency: {self.analysis.plot_efficiency_curve}")
        print("=" * 70)


default_config = Config()

if __name__ == "__main__":
    config = Config()
    config.print_config()