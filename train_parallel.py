"""
GPU Parallel Training - Uses GPU acceleration
For parallel algorithms course comparison
Enhanced with SMOTE for class imbalance
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os, time, json
from datetime import datetime
from sklearn.model_selection import train_test_split as sklearn_split
from imblearn.over_sampling import SMOTE

from config import Config
from utils import *

def train_gpu_parallel(config: Config, use_smote: bool = True):
    """
    Train on GPU - this is your parallel version
    
    Args:
        config: Configuration object
        use_smote: Whether to apply SMOTE for class balancing (default: True)
    """
    
    # Check CUDA
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available! Cannot run GPU version.")
        return None
    
    device = 'cuda'
    num_gpus = torch.cuda.device_count()
    
    print("\n" + "="*70)
    print("GPU PARALLEL TRAINING")
    if use_smote:
        print("WITH SMOTE FOR CLASS BALANCING")
    print("="*70)
    print(f"Device: GPU (CUDA)")
    print(f"GPU Count: {num_gpus}")
    for i in range(num_gpus):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    print("This is your T_parallel for speedup calculations")
    print("="*70)
    
    timestamp = get_timestamp()
    run_dir = os.path.join(config.data.output_dir, f"gpu_parallel_{num_gpus}gpu_{timestamp}")
    os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    
    tracker = PerformanceTracker(num_gpus, 0)
    tracker.start_timer('total')
    
    # Load data
    print("\n[1/5] Loading data...")
    tracker.start_timer('data_loading')
    X, y = load_preprocessed_data(config.data.preprocessed_data_path)
    X_train, X_test, y_train, y_test = split_data(X, y, config.data.test_size, 
                                                   config.data.random_state)
    
    # Create validation split from training data
    X_train_split, X_val, y_train_split, y_val = sklearn_split(
        X_train, y_train, test_size=0.15, random_state=config.data.random_state
    )
    
    # Apply SMOTE to training data only
    if use_smote:
        print("\nApplying SMOTE to balance training data...")
        print(f"Before SMOTE - Class distribution:")
        unique, counts = np.unique(y_train_split, return_counts=True)
        for cls, count in zip(unique, counts):
            print(f"  Class {int(cls)}: {count} samples ({count/len(y_train_split)*100:.2f}%)")
        
        smote = SMOTE(random_state=config.data.random_state)
        X_train_split, y_train_split = smote.fit_resample(X_train_split, y_train_split)
        
        print(f"After SMOTE - Class distribution:")
        unique, counts = np.unique(y_train_split, return_counts=True)
        for cls, count in zip(unique, counts):
            print(f"  Class {int(cls)}: {count} samples ({count/len(y_train_split)*100:.2f}%)")
    
    tracker.stop_timer('data_loading')
    
    # Create DataLoader - SAME batch size as CPU for fair comparison!
    train_dataset = TensorDataset(torch.FloatTensor(X_train_split), 
                                  torch.FloatTensor(y_train_split))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), 
                                torch.FloatTensor(y_val))
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.model.batch_size,  # SAME as CPU!
        shuffle=True,
        pin_memory=True  # Optimize GPU transfer
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.model.batch_size,
        shuffle=False,
        pin_memory=True
    )
    
    print(f"\nBatch size: {config.model.batch_size} (same as CPU)")
    
    # Build model ON GPU
    print("\n[2/5] Building model...")
    model = build_model(config.model.input_dim, config.model.hidden_layers,
                       config.model.dropout_rate, device='cuda')  # FORCE GPU!
    
    # Multi-GPU if available
    if num_gpus > 1:
        print(f"Using DataParallel across {num_gpus} GPUs")
        model = nn.DataParallel(model)
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.model.learning_rate,
                          weight_decay=config.model.weight_decay)
    
    # Training
    print(f"\n[3/5] Training on GPU...")
    history = {
        'train_loss': [], 
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],
        'epoch_times': []
    }
    best_loss = float('inf')
    patience = 0
    
    train_start = time.time()
    
    for epoch in range(config.model.epochs):
        epoch_start = time.time()
        model.train()
        total_loss = 0.0
        
        tracker.start_timer('computation')
        
        for batch_idx, (data, target) in enumerate(train_loader):
            # Track data transfer time
            if batch_idx == 0:
                transfer_start = time.time()
            
            data, target = data.to(device), target.to(device)
            
            if batch_idx == 0:
                tracker.start_timer('communication')
                tracker.times['communication'] += time.time() - transfer_start
                tracker.stop_timer('communication')
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target.unsqueeze(1).float())
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        tracker.stop_timer('computation')
        
        avg_loss = total_loss / len(train_loader)
        
        # Evaluate on training and validation sets
        model.eval()
        
        # Training accuracy
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                predicted = (output >= 0.5).float()
                total += target.size(0)
                correct += (predicted.squeeze() == target).sum().item()
        
        train_accuracy = correct / total
        
        # Validation loss and accuracy
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target.unsqueeze(1).float())
                val_loss += loss.item()
                
                predicted = (output >= 0.5).float()
                total += target.size(0)
                correct += (predicted.squeeze() == target).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_accuracy = correct / total
        
        epoch_time = time.time() - epoch_start
        
        history['train_loss'].append(avg_loss)
        history['train_accuracy'].append(train_accuracy)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        history['epoch_times'].append(epoch_time)
        tracker.times['epoch_times'].append(epoch_time)
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch+1}/{config.model.epochs} - "
                  f"Loss: {avg_loss:.4f}, Acc: {train_accuracy:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}, "
                  f"Time: {epoch_time:.2f}s")
        
        # Early stopping based on validation loss
        if val_loss < best_loss - config.model.early_stopping_min_delta:
            best_loss = val_loss
            patience = 0
            # Save model (handle DataParallel)
            model_to_save = model.module if hasattr(model, 'module') else model
            torch.save(model_to_save.state_dict(), 
                      os.path.join(run_dir, "models", "best_model.pth"))
        else:
            patience += 1
            if patience >= config.model.early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    training_time = time.time() - train_start
    tracker.times['total'] = time.time() - tracker._start_total
    
    print(f"\nGPU Training completed in {training_time:.2f}s")
    print("This is your T_parallel")
    
    # Evaluate
    print("\n[4/5] Evaluating...")
    model.eval()
    eval_model = model.module if hasattr(model, 'module') else model
    results = evaluate_model(eval_model, X_test, y_test, device)
    
    # Add metadata
    results['training_time'] = training_time
    results['total_time'] = tracker.times['total']
    results['computation_time'] = tracker.times['computation']
    results['communication_time'] = tracker.times['communication']
    results['num_epochs'] = len(history['train_loss'])
    results['num_train_samples'] = len(X_train_split)
    results['num_val_samples'] = len(X_val)
    results['world_size'] = num_gpus
    results['device_type'] = f'GPU_{num_gpus}'
    results['data_loading_time'] = tracker.times['data_loading']
    results['batch_size'] = config.model.batch_size
    results['final_train_accuracy'] = history['train_accuracy'][-1]
    results['final_val_accuracy'] = history['val_accuracy'][-1]
    results['best_val_loss'] = best_loss
    results['used_smote'] = use_smote
    
    tracker.calculate_throughput(len(X_train_split) * results['num_epochs'])
    results['throughput'] = tracker.metrics['throughput']
    
    if tracker.times['total'] > 0:
        results['communication_overhead_pct'] = (tracker.times['communication'] / tracker.times['total']) * 100
    
    # GPU memory
    results['gpu_memory_allocated_mb'] = torch.cuda.memory_allocated() / 1024**2
    results['gpu_memory_reserved_mb'] = torch.cuda.memory_reserved() / 1024**2
    
    # Visualize
    print("\n[5/5] Generating plots...")
    plot_confusion_matrix(y_test, results['y_pred'],
                         os.path.join(run_dir, "plots", "confusion_matrix.png"))
    plot_roc_curve(results['fpr'], results['tpr'], results['roc_auc'],
                  os.path.join(run_dir, "plots", "roc_curve.png"))
    
    # Calculate and save confusion matrix metrics
    from sklearn.metrics import confusion_matrix, classification_report
    cm = confusion_matrix(y_test, results['y_pred'])
    
    # Save confusion matrix as text
    with open(os.path.join(run_dir, "confusion_matrix.txt"), 'w') as f:
        f.write("Confusion Matrix:\n")
        f.write("="*50 + "\n")
        f.write(f"{'':>15} Predicted 0  Predicted 1\n")
        f.write(f"{'Actual 0':>15} {cm[0][0]:>11} {cm[0][1]:>12}\n")
        f.write(f"{'Actual 1':>15} {cm[1][0]:>11} {cm[1][1]:>12}\n")
        f.write("\n")
        f.write(f"True Negatives:  {cm[0][0]}\n")
        f.write(f"False Positives: {cm[0][1]}\n")
        f.write(f"False Negatives: {cm[1][0]}\n")
        f.write(f"True Positives:  {cm[1][1]}\n")
        f.write("\n")
        f.write("Classification Report:\n")
        f.write("="*50 + "\n")
        f.write(classification_report(y_test, results['y_pred']))
    
    # Add confusion matrix to results
    results['confusion_matrix'] = {
        'tn': int(cm[0][0]),
        'fp': int(cm[0][1]),
        'fn': int(cm[1][0]),
        'tp': int(cm[1][1])
    }
    
    # Save results
    save_results(results, os.path.join(run_dir, "results.json"))
    
    # Save training history
    with open(os.path.join(run_dir, "history.json"), 'w') as f:
        json.dump(history, f, indent=4)
    
    with open(os.path.join(run_dir, "performance.json"), 'w') as f:
        json.dump(tracker.get_summary(), f, indent=4)
    
    print(f"\n{'='*70}")
    print(f"GPU PARALLEL COMPLETE")
    print(f"Results: {run_dir}")
    print(f"Test Accuracy: {results['accuracy']:.4f}, AUC: {results['roc_auc']:.4f}")
    print(f"Final Train Acc: {history['train_accuracy'][-1]:.4f}, Val Acc: {history['val_accuracy'][-1]:.4f}")
    print(f"Training Time: {training_time:.2f}s  ← T_parallel")
    print(f"Throughput: {results['throughput']:.2f} samples/sec")
    print(f"GPU Memory: {results['gpu_memory_allocated_mb']:.1f} MB")
    print(f"\nConfusion Matrix:")
    print(f"  TN: {results['confusion_matrix']['tn']}, FP: {results['confusion_matrix']['fp']}")
    print(f"  FN: {results['confusion_matrix']['fn']}, TP: {results['confusion_matrix']['tp']}")
    print(f"{'='*70}\n")
    
    return model, history, results, tracker

if __name__ == "__main__":
    config = Config()
    train_gpu_parallel(config, use_smote=True)