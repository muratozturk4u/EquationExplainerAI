"""Comprehensive benchmarking system for mathematical reasoning models"""

import time
import json
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from ..core import EquationSolver
from ..agents.math_agent import MathAgent

@dataclass
class BenchmarkResult:
    """Container for benchmark results"""
    model_name: str
    dataset: str
    accuracy: float
    avg_latency: float
    p95_latency: float
    memory_usage: float
    correct_answers: int
    total_problems: int
    errors: List[Dict]
    model_size_mb: Optional[float] = None
    
class MathBenchmark:
    """Benchmark mathematical reasoning models"""
    
    # Standard benchmark datasets
    DATASETS = {
        "gsm8k_sample": {
            "problems": [
                {
                    "question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
                    "answer": "72"
                },
                {
                    "question": "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?",
                    "answer": "5"
                }
            ]
        },
        "math_algebra": {
            "problems": [
                {"question": "Solve for x: 3x + 7 = 22", "answer": "5"},
                {"question": "Solve for x: x^2 - 5x + 6 = 0", "answer": "2, 3"},
                {"question": "Solve for x: 2(x - 3) = 4x + 8", "answer": "-7"}
            ]
        },
        "math_geometry": {
            "problems": [
                {"question": "Find the area of a circle with radius 5", "answer": "25π"},
                {"question": "Find the perimeter of a rectangle with length 8 and width 5", "answer": "26"}
            ]
        }
    }
    
    def __init__(self, output_dir: str = "benchmark_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def benchmark_model(self, model_name: str, dataset_name: str = "all", 
                       num_runs: int = 1) -> BenchmarkResult:
        """Benchmark a single model on a dataset"""
        
        print(f"Benchmarking {model_name} on {dataset_name}...")
        
        # Initialize solver
        solver = EquationSolver(model_name=model_name)
        
        # Get dataset
        if dataset_name == "all":
            problems = []
            for ds in self.DATASETS.values():
                problems.extend(ds["problems"])
        else:
            problems = self.DATASETS[dataset_name]["problems"]
        
        # Run benchmark
        correct = 0
        latencies = []
        errors = []
        
        for problem_data in problems:
            problem = problem_data["question"]
            expected = problem_data["answer"]
            
            # Measure solving time
            start_time = time.time()
            try:
                solution = solver.solve(problem, detail_level="basic")
                end_time = time.time()
                
                latencies.append(end_time - start_time)
                
                # Check answer
                if self._check_answer(solution.final_answer, expected):
                    correct += 1
                else:
                    errors.append({
                        "problem": problem,
                        "expected": expected,
                        "got": solution.final_answer
                    })
                    
            except Exception as e:
                errors.append({
                    "problem": problem,
                    "error": str(e)
                })
                latencies.append(30.0)  # Timeout value
        
        # Calculate metrics
        accuracy = correct / len(problems)
        avg_latency = np.mean(latencies)
        p95_latency = np.percentile(latencies, 95)
        
        # Estimate memory usage (simplified)
        import psutil
        process = psutil.Process()
        memory_usage = process.memory_info().rss / 1024 / 1024  # MB
        
        return BenchmarkResult(
            model_name=model_name,
            dataset=dataset_name,
            accuracy=accuracy,
            avg_latency=avg_latency,
            p95_latency=p95_latency,
            memory_usage=memory_usage,
            correct_answers=correct,
            total_problems=len(problems),
            errors=errors
        )
    
    def _check_answer(self, predicted: str, expected: str) -> bool:
        """Check if predicted answer matches expected"""
        # Normalize answers
        pred_normalized = str(predicted).lower().strip()
        exp_normalized = str(expected).lower().strip()
        
        # Direct match
        if pred_normalized == exp_normalized:
            return True
        
        # Try numeric comparison
        try:
            # Handle comma-separated values (e.g., "2, 3")
            if "," in exp_normalized:
                exp_values = sorted([float(x.strip()) for x in exp_normalized.split(",")])
                pred_values = sorted([float(x.strip()) for x in pred_normalized.split(",")])
                return exp_values == pred_values
            else:
                # Single value comparison
                pred_num = self._extract_number(pred_normalized)
                exp_num = self._extract_number(exp_normalized)
                if pred_num is not None and exp_num is not None:
                    return abs(pred_num - exp_num) < 0.001
        except:
            pass
        
        # Check if answer is contained
        return exp_normalized in pred_normalized
    
    def _extract_number(self, text: str) -> Optional[float]:
        """Extract number from text"""
        import re
        
        # Remove pi symbol and treat as variable
        text = text.replace("π", "*3.14159")
        
        # Find numbers
        numbers = re.findall(r'-?\d+\.?\d*', text)
        if numbers:
            return float(numbers[0])
        return None
    
    def compare_models(self, model_names: List[str], datasets: List[str] = None) -> pd.DataFrame:
        """Compare multiple models across datasets"""
        
        if datasets is None:
            datasets = list(self.DATASETS.keys())
        
        results = []
        
        for model_name in model_names:
            for dataset in datasets:
                try:
                    result = self.benchmark_model(model_name, dataset)
                    results.append(asdict(result))
                except Exception as e:
                    print(f"Error benchmarking {model_name} on {dataset}: {e}")
        
        # Create DataFrame
        df = pd.DataFrame(results)
        
        # Save results
        df.to_csv(self.output_dir / "benchmark_results.csv", index=False)
        
        return df
    
    def visualize_results(self, df: pd.DataFrame):
        """Create visualizations of benchmark results"""
        
        # Set style
        sns.set_style("whitegrid")
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Accuracy comparison
        ax = axes[0, 0]
        sns.barplot(data=df, x="model_name", y="accuracy", hue="dataset", ax=ax)
        ax.set_title("Model Accuracy by Dataset")
        ax.set_ylim(0, 1)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        
        # 2. Latency comparison
        ax = axes[0, 1]
        sns.boxplot(data=df, x="model_name", y="avg_latency", ax=ax)
        ax.set_title("Average Latency (seconds)")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        
        # 3. Efficiency plot (accuracy vs latency)
        ax = axes[1, 0]
        for model in df['model_name'].unique():
            model_data = df[df['model_name'] == model]
            ax.scatter(model_data['avg_latency'], model_data['accuracy'], 
                      label=model.split('/')[-1], s=100)
        ax.set_xlabel("Average Latency (s)")
        ax.set_ylabel("Accuracy")
        ax.set_title("Efficiency: Accuracy vs Latency")
        ax.legend()
        
        # 4. Memory usage
        ax = axes[1, 1]
        model_memory = df.groupby('model_name')['memory_usage'].mean()
        ax.bar(range(len(model_memory)), model_memory.values)
        ax.set_xticks(range(len(model_memory)))
        ax.set_xticklabels([m.split('/')[-1] for m in model_memory.index], 
                          rotation=45, ha='right')
        ax.set_ylabel("Memory Usage (MB)")
        ax.set_title("Average Memory Usage")
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "benchmark_visualization.png", dpi=300)
        plt.close()
    
    def generate_report(self, df: pd.DataFrame) -> str:
        """Generate comprehensive benchmark report"""
        
        report = "# Mathematical Reasoning Model Benchmark Report\n\n"
        
        # Summary statistics
        report += "## Summary\n\n"
        report += f"- Models tested: {df['model_name'].nunique()}\n"
        report += f"- Datasets used: {df['dataset'].unique().tolist()}\n"
        report += f"- Total problems solved: {df['total_problems'].sum()}\n\n"
        
        # Best performers
        report += "## Best Performers\n\n"
        
        # By accuracy
        best_accuracy = df.loc[df.groupby('dataset')['accuracy'].idxmax()]
        report += "### Highest Accuracy by Dataset\n"
        for _, row in best_accuracy.iterrows():
            report += f"- {row['dataset']}: {row['model_name']} ({row['accuracy']:.2%})\n"
        
        # By speed
        report += "\n### Fastest Models (Average)\n"
        fastest = df.groupby('model_name')['avg_latency'].mean().sort_values().head(3)
        for model, latency in fastest.items():
            report += f"- {model}: {latency:.3f}s\n"
        
        # Detailed results
        report += "\n## Detailed Results\n\n"
        
        for model in df['model_name'].unique():
            model_data = df[df['model_name'] == model]
            report += f"### {model}\n\n"
            
            # Create summary table
            summary = model_data[['dataset', 'accuracy', 'avg_latency', 'memory_usage']].to_markdown(index=False)
            report += summary + "\n\n"
            
            # Common errors
            all_errors = []
            for _, row in model_data.iterrows():
                all_errors.extend(row['errors'])
            
            if all_errors:
                report += "**Common Errors:**\n"
                for i, error in enumerate(all_errors[:3]):  # Show first 3
                    report += f"{i+1}. Problem: {error.get('problem', 'N/A')}\n"
                    if 'expected' in error:
                        report += f"   Expected: {error['expected']}, Got: {error.get('got', 'N/A')}\n"
                    else:
                        report += f"   Error: {error.get('error', 'N/A')}\n"
            
            report += "\n"
        
        # Save report
        with open(self.output_dir / "benchmark_report.md", "w") as f:
            f.write(report)
        
        return report

def run_full_benchmark():
    """Run complete benchmark suite"""
    
    benchmark = MathBenchmark()
    
    # Models to test
    models = [
        "deepseek-ai/deepseek-math-7b-instruct",
        "meta-math/MetaMath-7B-V1.0",
        "TIGER-Lab/MAmmoTH-7B"
    ]
    
    # Run comparison
    print("Starting benchmark...")
    df = benchmark.compare_models(models)
    
    # Generate visualizations
    print("Creating visualizations...")
    benchmark.visualize_results(df)
    
    # Generate report
    print("Generating report...")
    report = benchmark.generate_report(df)
    print(report)
    
    print(f"\nBenchmark complete! Results saved to {benchmark.output_dir}")

if __name__ == "__main__":
    run_full_benchmark()