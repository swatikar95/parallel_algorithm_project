"""
Parallel Performance Analysis for CPU vs GPU
Clean, understandable bar plots and loss curves
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json, os, glob

plt.style.use('seaborn-v0_8-darkgrid')

class ParallelPerformanceAnalyzer:

    def __init__(self, output_dir="outputs"):
        self.output_dir = output_dir
        self.results = {}
        self.comparison_dir = None

    # ----------------------------------------------------------
    #  LOAD RESULTS
    # ----------------------------------------------------------
    def load_results(self):
        print("="*70)
        print("LOADING CPU & GPU RESULTS")
        print("="*70)

        result_dirs = [
            d for d in glob.glob(os.path.join(self.output_dir, "*"))
            if os.path.isdir(d) and os.path.exists(os.path.join(d, "results.json"))
        ]

        for d in result_dirs:
            name = os.path.basename(d)

            # Determine type
            if "cpu" in name.lower():
                key = "CPU"
            elif "gpu" in name.lower():
                key = "GPU"
            else:
                continue

            with open(os.path.join(d, "results.json")) as f:
                results = json.load(f)

            # Load history
            hist_file = os.path.join(d, "history.json")
            if os.path.exists(hist_file):
                with open(hist_file) as f:
                    results["history"] = json.load(f)

            self.results[key] = results
            print(f"Loaded {key} run: time={results['training_time']:.2f}s")

        if len(self.results) < 2:
            print("ERROR: Need at least CPU and GPU runs.")
            return False

        return True

    # ----------------------------------------------------------
    #  CREATE OUTPUT FOLDER
    # ----------------------------------------------------------
    def create_comparison_dir(self):
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.comparison_dir = os.path.join(self.output_dir, f"analysis_{ts}")
        os.makedirs(self.comparison_dir, exist_ok=True)
        print(f"Saving comparison outputs to {self.comparison_dir}\n")

    # ----------------------------------------------------------
    #  PLOT CPU vs GPU TRAINING & VALIDATION LOSS
    # ----------------------------------------------------------
    def plot_loss(self, device_type):
        hist = self.results[device_type]["history"]

        train = hist["train_loss"]
        val = hist["val_loss"]

        plt.figure(figsize=(10, 6))
        plt.plot(train, label=f"{device_type} Train", linewidth=2)
        plt.plot(val, label=f"{device_type} Validation", linewidth=2)

        plt.title(f"{device_type} Training & Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)

        path = os.path.join(self.comparison_dir, f"{device_type.lower()}_loss.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {path}")

    # ----------------------------------------------------------
#  PLOT CPU vs GPU TRAINING & VALIDATION ACCURACY
# ----------------------------------------------------------
    def plot_accuracy(self, device_type):
        hist = self.results[device_type]["history"]

        train = hist["train_accuracy"]
        val = hist["val_accuracy"]

        plt.figure(figsize=(10, 6))
        plt.plot(train, label=f"{device_type} Train Accuracy", linewidth=2)
        plt.plot(val, label=f"{device_type} Validation Accuracy", linewidth=2)

        plt.title(f"{device_type} Training & Validation Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)

        path = os.path.join(self.comparison_dir, f"{device_type.lower()}_accuracy.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {path}")


    # ----------------------------------------------------------
    #  BAR PLOT: CPU vs GPU (generic)
    # ----------------------------------------------------------
    def bar_plot(self, metric_key, title, ylabel, file_name, fmt="{:.2f}"):
        cpu_val = self.results["CPU"][metric_key]
        gpu_val = self.results["GPU"][metric_key]

        labels = ["CPU", "GPU"]
        values = [cpu_val, gpu_val]

        plt.figure(figsize=(8, 6))
        bars = plt.bar(labels, values, color=["#ff9999", "#66b3ff"], edgecolor="black")

        # Annotate bars
        for bar, val in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     fmt.format(val), ha="center", va="bottom", fontsize=12)

        plt.title(title)
        plt.ylabel(ylabel)
        plt.grid(axis="y", alpha=0.3)

        path = os.path.join(self.comparison_dir, file_name)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {path}")

    # ----------------------------------------------------------
    #  RUN ALL ANALYSIS
    # ----------------------------------------------------------
    def run_analysis(self):
        if not self.load_results():
            return

        self.create_comparison_dir()

        # -----------------------
        # LOSS COMPARISON
        # -----------------------
        self.plot_loss("CPU")
        self.plot_loss("GPU")

        self.plot_accuracy("CPU")
        self.plot_accuracy("GPU")

        # -----------------------
        # BAR PLOTS
        # -----------------------
        cpu_t = self.results["CPU"]["training_time"]
        gpu_t = self.results["GPU"]["training_time"]
        speedup = cpu_t / gpu_t
        efficiency = speedup / 1  # single GPU

        # Add derived metrics
        self.results["GPU"]["speedup"] = speedup
        self.results["GPU"]["efficiency"] = efficiency
        self.results["CPU"]["speedup"] = 1.0
        self.results["CPU"]["efficiency"] = 1.0

        # Training time
        self.bar_plot(
            "training_time",
            "Training Time Comparison (CPU vs GPU)",
            "Training Time (s)",
            "training_time_bar.png"
        )

        # Speedup
        self.bar_plot(
            "speedup",
            "Speedup Comparison (CPU vs GPU)",
            "Speedup",
            "speedup_bar.png",
            fmt="{:.2f}x"
        )

        # Efficiency
        self.bar_plot(
            "efficiency",
            "Efficiency Comparison (CPU vs GPU)",
            "Efficiency",
            "efficiency_bar.png",
            fmt="{:.1%}"
        )

        # Throughput
        self.bar_plot(
            "throughput",
            "Throughput Comparison (CPU vs GPU)",
            "Samples/sec",
            "throughput_bar.png"
        )

        print("\nAnalysis completed successfully.")


def main():
    analyzer = ParallelPerformanceAnalyzer()
    analyzer.run_analysis()


if __name__ == "__main__":
    main()
