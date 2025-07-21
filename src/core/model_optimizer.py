"""Model optimization and quantization for efficient inference"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Optional, Dict, Any
import onnx
import onnxruntime as ort
from pathlib import Path
import json
import time
import numpy as np

class ModelOptimizer:
    """Optimize mathematical reasoning models for production deployment"""
    
    def __init__(self, model_path: str, optimization_level: str = "O2"):
        """
        Initialize optimizer
        
        Args:
            model_path: Path to the model
            optimization_level: O1 (fast), O2 (balanced), O3 (aggressive)
        """
        self.model_path = model_path
        self.optimization_level = optimization_level
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def quantize_model(self, model: nn.Module, quantization_type: str = "dynamic") -> nn.Module:
        """
        Quantize model for faster inference
        
        Args:
            model: PyTorch model
            quantization_type: 'dynamic', 'static', or 'qat' (quantization-aware training)
        """
        if quantization_type == "dynamic":
            # Dynamic quantization - good balance of speed and accuracy
            quantized_model = torch.quantization.quantize_dynamic(
                model,
                {nn.Linear, nn.LSTM, nn.GRU},
                dtype=torch.qint8
            )
            return quantized_model
            
        elif quantization_type == "static":
            # Static quantization - faster but needs calibration
            model.eval()
            model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
            torch.quantization.prepare(model, inplace=True)
            # Note: Calibration with representative data needed here
            torch.quantization.convert(model, inplace=True)
            return model
            
        else:
            raise ValueError(f"Unknown quantization type: {quantization_type}")
    
    def optimize_for_onnx(self, model_path: str, output_path: str, 
                         sample_input: Optional[torch.Tensor] = None) -> str:
        """Convert model to ONNX format for cross-platform deployment"""
        
        # Load model
        model = AutoModelForCausalLM.from_pretrained(model_path)
        model.eval()
        
        # Create sample input if not provided
        if sample_input is None:
            sample_input = torch.randint(0, 1000, (1, 128))
        
        # Export to ONNX
        output_file = Path(output_path) / "model_optimized.onnx"
        torch.onnx.export(
            model,
            sample_input,
            output_file,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['input_ids'],
            output_names=['output'],
            dynamic_axes={
                'input_ids': {0: 'batch_size', 1: 'sequence'},
                'output': {0: 'batch_size', 1: 'sequence'}
            }
        )
        
        # Optimize ONNX model
        optimized_path = self._optimize_onnx_model(output_file)
        
        return str(optimized_path)
    
    def _optimize_onnx_model(self, model_path: Path) -> Path:
        """Apply ONNX-specific optimizations"""
        import onnx
        from onnx import optimizer
        
        # Load model
        model = onnx.load(str(model_path))
        
        # Apply optimizations
        passes = [
            'eliminate_identity',
            'eliminate_nop_dropout',
            'eliminate_nop_pad',
            'eliminate_unused_initializer',
            'fuse_bn_into_conv',
            'fuse_consecutive_squeezes',
            'fuse_consecutive_transposes',
            'fuse_matmul_add_bias_into_gemm'
        ]
        
        optimized_model = optimizer.optimize(model, passes)
        
        # Save optimized model
        optimized_path = model_path.parent / f"{model_path.stem}_optimized.onnx"
        onnx.save(optimized_model, str(optimized_path))
        
        return optimized_path
    
    def create_tflite_model(self, model_path: str, output_path: str) -> str:
        """Convert to TensorFlow Lite for mobile deployment"""
        try:
            import tensorflow as tf
            
            # Convert PyTorch to TF first (simplified - actual implementation would be more complex)
            converter = tf.lite.TFLiteConverter.from_saved_model(model_path)
            
            # Optimizations
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
            
            # Convert
            tflite_model = converter.convert()
            
            # Save
            output_file = Path(output_path) / "model.tflite"
            with open(output_file, 'wb') as f:
                f.write(tflite_model)
                
            return str(output_file)
            
        except ImportError:
            print("TensorFlow not installed. Skipping TFLite conversion.")
            return None
    
    def benchmark_model(self, model: nn.Module, tokenizer: Any, 
                       test_problems: list, num_runs: int = 100) -> Dict:
        """Benchmark model performance"""
        
        results = {
            "avg_latency": 0,
            "p95_latency": 0,
            "p99_latency": 0,
            "throughput": 0,
            "memory_usage": 0,
            "accuracy_metrics": {}
        }
        
        latencies = []
        model.eval()
        
        with torch.no_grad():
            for _ in range(num_runs):
                problem = np.random.choice(test_problems)
                
                # Tokenize
                inputs = tokenizer(problem, return_tensors="pt", max_length=512, truncation=True)
                
                # Time inference
                start_time = time.time()
                outputs = model.generate(**inputs, max_new_tokens=256)
                end_time = time.time()
                
                latencies.append(end_time - start_time)
        
        # Calculate metrics
        latencies = np.array(latencies)
        results["avg_latency"] = np.mean(latencies)
        results["p95_latency"] = np.percentile(latencies, 95)
        results["p99_latency"] = np.percentile(latencies, 99)
        results["throughput"] = 1.0 / results["avg_latency"]
        
        # Memory usage (simplified)
        if torch.cuda.is_available():
            results["memory_usage"] = torch.cuda.max_memory_allocated() / 1024**3  # GB
        
        return results
    
    def apply_pruning(self, model: nn.Module, sparsity: float = 0.5) -> nn.Module:
        """Apply magnitude-based pruning to reduce model size"""
        import torch.nn.utils.prune as prune
        
        parameters_to_prune = []
        for module in model.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                parameters_to_prune.append((module, 'weight'))
        
        # Apply global unstructured pruning
        prune.global_unstructured(
            parameters_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=sparsity,
        )
        
        # Make pruning permanent
        for module, param_name in parameters_to_prune:
            prune.remove(module, param_name)
        
        return model
    
    def optimize_for_mobile(self, model_path: str, output_dir: str) -> Dict:
        """Complete optimization pipeline for mobile deployment"""
        
        results = {}
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # Load model
        model = AutoModelForCausalLM.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Step 1: Quantization
        print("Applying quantization...")
        quantized_model = self.quantize_model(model, "dynamic")
        
        # Step 2: Pruning (optional)
        if self.optimization_level in ["O2", "O3"]:
            print("Applying pruning...")
            sparsity = 0.3 if self.optimization_level == "O2" else 0.5
            quantized_model = self.apply_pruning(quantized_model, sparsity)
        
        # Step 3: Save optimized PyTorch model
        torch.save(quantized_model.state_dict(), output_dir / "model_optimized.pt")
        
        # Step 4: ONNX conversion
        if self.optimization_level in ["O2", "O3"]:
            print("Converting to ONNX...")
            onnx_path = self.optimize_for_onnx(model_path, str(output_dir))
            results["onnx_model"] = onnx_path
        
        # Step 5: Benchmark
        print("Benchmarking...")
        test_problems = [
            "Solve for x: 2x + 5 = 13",
            "Find the area of a circle with radius 7",
            "What is the derivative of x^2 + 3x?"
        ]
        
        benchmark_results = self.benchmark_model(
            quantized_model, tokenizer, test_problems
        )
        results["benchmark"] = benchmark_results
        
        # Save optimization report
        with open(output_dir / "optimization_report.json", "w") as f:
            json.dump(results, f, indent=2)
        
        return results

class InferenceOptimizer:
    """Runtime optimization for mathematical reasoning inference"""
    
    def __init__(self, model_path: str, use_onnx: bool = False):
        self.model_path = model_path
        self.use_onnx = use_onnx
        self.cache = {}  # Simple cache for repeated queries
        
        if use_onnx:
            self.session = ort.InferenceSession(
                model_path,
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
        else:
            # Load PyTorch model
            self.model = torch.jit.load(model_path)
            self.model.eval()
    
    def cached_inference(self, input_text: str, cache_key: Optional[str] = None) -> str:
        """Perform inference with caching"""
        
        # Use input as cache key if not provided
        if cache_key is None:
            cache_key = hash(input_text)
        
        # Check cache
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # Perform inference
        result = self._run_inference(input_text)
        
        # Cache result
        self.cache[cache_key] = result
        
        # Limit cache size
        if len(self.cache) > 1000:
            # Remove oldest entries
            self.cache = dict(list(self.cache.items())[-500:])
        
        return result
    
    def _run_inference(self, input_text: str) -> str:
        """Run actual inference"""
        if self.use_onnx:
            # ONNX inference
            # This is simplified - actual implementation would need proper tokenization
            inputs = {"input_ids": [[1, 2, 3]]}  # Placeholder
            outputs = self.session.run(None, inputs)
            return str(outputs[0])
        else:
            # PyTorch inference
            with torch.no_grad():
                # Simplified - actual implementation would need tokenization
                output = self.model(torch.tensor([[1, 2, 3]]))
                return str(output)
    
    def batch_inference(self, inputs: list, batch_size: int = 8) -> list:
        """Efficient batch inference"""
        results = []
        
        for i in range(0, len(inputs), batch_size):
            batch = inputs[i:i + batch_size]
            # Process batch
            batch_results = [self._run_inference(text) for text in batch]
            results.extend(batch_results)
        
        return results