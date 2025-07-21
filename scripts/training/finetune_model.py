#!/usr/bin/env python3
"""
Fine-tune mathematical reasoning models on custom datasets
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset, load_dataset
import json
from pathlib import Path
from typing import Dict, List
import argparse

class MathModelTrainer:
    """Fine-tune models for mathematical reasoning"""
    
    def __init__(self, base_model: str, output_dir: str):
        self.base_model = base_model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
    def prepare_dataset(self, data_path: str) -> Dataset:
        """Prepare dataset for training"""
        
        # Load data
        with open(data_path, 'r') as f:
            data = json.load(f)
        
        # Format for training
        formatted_data = []
        for item in data:
            # Create instruction-following format
            instruction = f"Problem: {item['problem']}\n\nSolution:"
            
            # Format solution with steps
            solution = ""
            for i, step in enumerate(item.get('steps', []), 1):
                solution += f"\nStep {i}: {step['explanation']}"
                if 'expression' in step:
                    solution += f"\n{step['expression']}"
            
            solution += f"\n\nAnswer: {item['answer']}"
            
            formatted_data.append({
                "text": instruction + solution,
                "instruction": instruction,
                "output": solution
            })
        
        # Create dataset
        dataset = Dataset.from_list(formatted_data)
        return dataset
    
    def train(self, train_data_path: str, val_data_path: str = None, 
              num_epochs: int = 3, batch_size: int = 4):
        """Fine-tune the model"""
        
        print(f"Loading base model: {self.base_model}")
        
        # Load model and tokenizer
        model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        tokenizer.pad_token = tokenizer.eos_token
        
        # Prepare datasets
        train_dataset = self.prepare_dataset(train_data_path)
        val_dataset = self.prepare_dataset(val_data_path) if val_data_path else None
        
        # Tokenize datasets
        def tokenize_function(examples):
            return tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=512
            )
        
        train_dataset = train_dataset.map(tokenize_function, batched=True)
        if val_dataset:
            val_dataset = val_dataset.map(tokenize_function, batched=True)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=100,
            logging_steps=10,
            save_strategy="epoch",
            evaluation_strategy="epoch" if val_dataset else "no",
            learning_rate=2e-5,
            fp16=True,
            gradient_checkpointing=True,
            gradient_accumulation_steps=4,
            load_best_model_at_end=True if val_dataset else False,
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        )
        
        # Create trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=tokenizer,
            data_collator=data_collator,
        )
        
        # Train
        print("Starting training...")
        trainer.train()
        
        # Save model
        print(f"Saving model to {self.output_dir}")
        trainer.save_model()
        tokenizer.save_pretrained(self.output_dir)
        
        print("Training complete!")
    
    def create_training_data_from_datasets(self, output_path: str):
        """Create training data from standard datasets"""
        
        training_data = []
        
        # Add GSM8K samples
        gsm8k_samples = [
            {
                "problem": "John has 5 apples. He gives 2 to Mary. How many apples does John have left?",
                "steps": [
                    {"explanation": "John starts with 5 apples"},
                    {"explanation": "He gives away 2 apples", "expression": "5 - 2 = 3"}
                ],
                "answer": "3"
            },
            {
                "problem": "A rectangle has length 8 cm and width 5 cm. What is its area?",
                "steps": [
                    {"explanation": "Area of rectangle = length × width"},
                    {"explanation": "Calculate the area", "expression": "8 × 5 = 40"}
                ],
                "answer": "40 cm²"
            }
        ]
        training_data.extend(gsm8k_samples)
        
        # Add MATH samples
        math_samples = [
            {
                "problem": "Solve for x: 2x + 7 = 15",
                "steps": [
                    {"explanation": "Subtract 7 from both sides", "expression": "2x + 7 - 7 = 15 - 7"},
                    {"explanation": "Simplify", "expression": "2x = 8"},
                    {"explanation": "Divide both sides by 2", "expression": "x = 4"}
                ],
                "answer": "4"
            },
            {
                "problem": "Find the derivative of f(x) = x² + 3x",
                "steps": [
                    {"explanation": "Apply power rule to x²", "expression": "d/dx(x²) = 2x"},
                    {"explanation": "Apply power rule to 3x", "expression": "d/dx(3x) = 3"},
                    {"explanation": "Combine results", "expression": "f'(x) = 2x + 3"}
                ],
                "answer": "2x + 3"
            }
        ]
        training_data.extend(math_samples)
        
        # Save training data
        with open(output_path, 'w') as f:
            json.dump(training_data, f, indent=2)
        
        print(f"Created training data with {len(training_data)} examples at {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Fine-tune mathematical reasoning models")
    parser.add_argument("--base-model", default="meta-math/MetaMath-7B-V1.0", 
                       help="Base model to fine-tune")
    parser.add_argument("--train-data", default="dataset/processed/train.json",
                       help="Training data path")
    parser.add_argument("--val-data", default=None,
                       help="Validation data path")
    parser.add_argument("--output-dir", default="models/finetuned",
                       help="Output directory for fine-tuned model")
    parser.add_argument("--epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4,
                       help="Batch size for training")
    parser.add_argument("--create-sample-data", action="store_true",
                       help="Create sample training data")
    
    args = parser.parse_args()
    
    trainer = MathModelTrainer(args.base_model, args.output_dir)
    
    if args.create_sample_data:
        # Create sample data
        trainer.create_training_data_from_datasets("dataset/processed/sample_train.json")
    else:
        # Train model
        trainer.train(
            args.train_data,
            args.val_data,
            args.epochs,
            args.batch_size
        )

if __name__ == "__main__":
    main()