#!/usr/bin/env python3
"""
Download and prepare mathematical datasets for EquationExplainerAI
"""

import os
import json
import requests
import zipfile
import tarfile
from pathlib import Path
from typing import Dict, List
import argparse
from tqdm import tqdm

DATASET_URLS = {
    "gsm8k": {
        "train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
        "test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    },
    "math": {
        "url": "https://people.eecs.berkeley.edu/~hendrycks/MATH.tar",
        "type": "tar"
    }
}

class DatasetDownloader:
    def __init__(self, data_dir: str = "dataset/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def download_file(self, url: str, filename: str) -> Path:
        """Download a file with progress bar"""
        filepath = self.data_dir / filename
        
        if filepath.exists():
            print(f"File {filename} already exists, skipping download")
            return filepath
            
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filepath, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc=filename) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))
                    
        return filepath
        
    def download_gsm8k(self):
        """Download GSM8K dataset"""
        print("Downloading GSM8K dataset...")
        gsm8k_dir = self.data_dir / "gsm8k"
        gsm8k_dir.mkdir(exist_ok=True)
        
        for split, url in DATASET_URLS["gsm8k"].items():
            filename = f"gsm8k_{split}.jsonl"
            self.download_file(url, f"gsm8k/{filename}")
            
        print("GSM8K dataset downloaded successfully!")
        
    def download_math_dataset(self):
        """Download MATH dataset"""
        print("Downloading MATH dataset...")
        math_dir = self.data_dir / "math"
        
        if math_dir.exists() and any(math_dir.iterdir()):
            print("MATH dataset already exists, skipping download")
            return
            
        # Download tar file
        tar_path = self.download_file(DATASET_URLS["math"]["url"], "MATH.tar")
        
        # Extract
        print("Extracting MATH dataset...")
        with tarfile.open(tar_path, 'r') as tar:
            tar.extractall(self.data_dir)
            
        # Clean up
        tar_path.unlink()
        print("MATH dataset extracted successfully!")
        
    def create_sample_problems(self):
        """Create sample mathematical problems for quick testing"""
        samples = {
            "algebra": [
                {
                    "id": "alg_001",
                    "problem": "Solve for x: 2x + 5 = 13",
                    "solution": "Step 1: Subtract 5 from both sides\n2x + 5 - 5 = 13 - 5\n2x = 8\n\nStep 2: Divide both sides by 2\n2x/2 = 8/2\nx = 4\n\nAnswer: x = 4",
                    "answer": "4",
                    "difficulty": "easy",
                    "topic": "linear_equation"
                },
                {
                    "id": "alg_002",
                    "problem": "Solve the quadratic equation: x² - 5x + 6 = 0",
                    "solution": "Step 1: Factor the quadratic\nx² - 5x + 6 = (x - 2)(x - 3) = 0\n\nStep 2: Set each factor to zero\nx - 2 = 0 or x - 3 = 0\n\nStep 3: Solve for x\nx = 2 or x = 3\n\nAnswer: x = 2 or x = 3",
                    "answer": "2, 3",
                    "difficulty": "medium",
                    "topic": "quadratic_equation"
                }
            ],
            "geometry": [
                {
                    "id": "geo_001",
                    "problem": "Find the area of a circle with radius 5 cm.",
                    "solution": "Step 1: Recall the formula for area of a circle\nA = πr²\n\nStep 2: Substitute r = 5\nA = π × 5²\nA = π × 25\nA = 25π\n\nStep 3: Calculate the numerical value\nA ≈ 25 × 3.14159\nA ≈ 78.54 cm²\n\nAnswer: 25π cm² or approximately 78.54 cm²",
                    "answer": "25π",
                    "difficulty": "easy",
                    "topic": "circle_area"
                }
            ],
            "word_problems": [
                {
                    "id": "word_001",
                    "problem": "Sarah has 3 times as many apples as Tom. If Tom has x apples and together they have 24 apples, how many apples does Tom have?",
                    "solution": "Step 1: Set up the equation\nTom has x apples\nSarah has 3x apples\nTotal: x + 3x = 24\n\nStep 2: Combine like terms\n4x = 24\n\nStep 3: Solve for x\nx = 24/4\nx = 6\n\nAnswer: Tom has 6 apples",
                    "answer": "6",
                    "difficulty": "medium",
                    "topic": "algebraic_word_problem"
                }
            ]
        }
        
        # Save samples
        samples_dir = self.data_dir / "samples"
        samples_dir.mkdir(exist_ok=True)
        
        with open(samples_dir / "sample_problems.json", 'w', encoding='utf-8') as f:
            json.dump(samples, f, indent=2, ensure_ascii=False)
            
        print(f"Created {sum(len(probs) for probs in samples.values())} sample problems")
        
    def download_all(self):
        """Download all available datasets"""
        try:
            self.download_gsm8k()
        except Exception as e:
            print(f"Error downloading GSM8K: {e}")
            
        try:
            self.download_math_dataset()
        except Exception as e:
            print(f"Error downloading MATH dataset: {e}")
            
        self.create_sample_problems()
        
        print("\nDataset download complete!")
        print(f"Datasets saved to: {self.data_dir.absolute()}")

def main():
    parser = argparse.ArgumentParser(description="Download mathematical datasets")
    parser.add_argument("--data-dir", default="dataset/raw", help="Directory to save datasets")
    parser.add_argument("--dataset", choices=["all", "gsm8k", "math", "samples"], 
                       default="all", help="Which dataset to download")
    
    args = parser.parse_args()
    
    downloader = DatasetDownloader(args.data_dir)
    
    if args.dataset == "all":
        downloader.download_all()
    elif args.dataset == "gsm8k":
        downloader.download_gsm8k()
    elif args.dataset == "math":
        downloader.download_math_dataset()
    elif args.dataset == "samples":
        downloader.create_sample_problems()

if __name__ == "__main__":
    main()