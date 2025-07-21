#!/usr/bin/env python3
"""
Usage examples for EquationExplainerAI
"""

import sys
sys.path.append('..')

from src.core import EquationSolver, ExplanationGenerator
import json

def example_basic_usage():
    """Basic usage example"""
    print("=== Basic Usage Example ===\n")
    
    # Initialize solver
    solver = EquationSolver()
    
    # Solve a simple equation
    problem = "2x + 5 = 13"
    solution = solver.solve(problem)
    
    print(f"Problem: {problem}")
    print(f"Answer: {solution.final_answer}")
    print(f"Confidence: {solution.confidence:.1%}")
    print()

def example_with_steps():
    """Example showing detailed steps"""
    print("=== Detailed Steps Example ===\n")
    
    solver = EquationSolver()
    problem = "x^2 - 5x + 6 = 0"
    solution = solver.solve(problem, detail_level="detailed")
    
    print(f"Problem: {problem}")
    print(f"Type: {solution.problem_type.value}\n")
    
    print("Solution Steps:")
    for i, step in enumerate(solution.steps, 1):
        print(f"\nStep {i}: {step['step']}")
        if 'expression' in step:
            print(f"  Expression: {step['expression']}")
        print(f"  Explanation: {step['explanation']}")
    
    print(f"\nFinal Answer: {solution.final_answer}")
    print()

def example_multiple_languages():
    """Example with multiple language explanations"""
    print("=== Multi-Language Example ===\n")
    
    solver = EquationSolver()
    explainer = ExplanationGenerator()
    
    problem = "3x + 7 = 22"
    solution = solver.solve(problem)
    
    # Generate explanations in different languages
    languages = ["en", "tr"]
    
    for lang in languages:
        explanation = explainer.generate_explanation(
            solution.__dict__, 
            language=lang
        )
        
        print(f"\n--- {lang.upper()} ---")
        print(f"Introduction: {explanation.introduction}")
        print(f"Conclusion: {explanation.conclusion}")
        
        if explanation.tips:
            print(f"Tips: {explanation.tips[0]}")
    print()

def example_geometry_problem():
    """Example with geometry problem"""
    print("=== Geometry Example ===\n")
    
    solver = EquationSolver()
    problem = "Find the area of a circle with radius 5"
    solution = solver.solve(problem)
    
    print(f"Problem: {problem}")
    print(f"Type: {solution.problem_type.value}")
    
    for step in solution.steps:
        print(f"\n{step['step']}:")
        if 'expression' in step:
            print(f"  {step['expression']}")
        print(f"  {step['explanation']}")
    
    print(f"\nAnswer: {solution.final_answer}")
    print()

def example_batch_processing():
    """Example of batch processing"""
    print("=== Batch Processing Example ===\n")
    
    solver = EquationSolver()
    
    problems = [
        "2x + 3 = 11",
        "x^2 - 9 = 0",
        "5x - 15 = 0",
        "Find the area of a circle with radius 3"
    ]
    
    results = []
    for problem in problems:
        try:
            solution = solver.solve(problem)
            results.append({
                "problem": problem,
                "answer": solution.final_answer,
                "type": solution.problem_type.value,
                "success": True
            })
        except Exception as e:
            results.append({
                "problem": problem,
                "error": str(e),
                "success": False
            })
    
    # Display results
    print("Batch Results:")
    for result in results:
        status = "✓" if result["success"] else "✗"
        if result["success"]:
            print(f"{status} {result['problem']} → {result['answer']} ({result['type']})")
        else:
            print(f"{status} {result['problem']} → Error: {result['error']}")
    print()

def example_practice_generation():
    """Example of generating practice problems"""
    print("=== Practice Problem Generation ===\n")
    
    solver = EquationSolver()
    explainer = ExplanationGenerator()
    
    # Solve original problem
    problem = "x^2 - 7x + 12 = 0"
    solution = solver.solve(problem)
    
    print(f"Original Problem: {problem}")
    print(f"Solution: {solution.final_answer}\n")
    
    # Generate practice problems
    practice_problems = explainer.generate_practice_problems(solution.__dict__, num_problems=3)
    
    print("Generated Practice Problems:")
    for i, prob in enumerate(practice_problems, 1):
        print(f"\n{i}. {prob['problem']}")
        print(f"   Hint: {prob['hint']}")
        print(f"   Answer: {prob['answer']}")
    print()

def example_api_usage():
    """Example of using the API programmatically"""
    print("=== API Usage Example ===\n")
    
    import requests
    
    # Note: This assumes the API server is running
    api_url = "http://localhost:8000"
    
    print("Example API request:")
    request_data = {
        "equation": "2x + 5 = 13",
        "language": "en",
        "detail_level": "detailed",
        "include_practice": True
    }
    
    print(f"POST {api_url}/solve")
    print(f"Body: {json.dumps(request_data, indent=2)}")
    
    print("\nTo start the API server, run:")
    print("  python -m src.api.server")
    print("  # or")
    print("  equation-solver serve")
    print()

def main():
    """Run all examples"""
    examples = [
        example_basic_usage,
        example_with_steps,
        example_multiple_languages,
        example_geometry_problem,
        example_batch_processing,
        example_practice_generation,
        example_api_usage
    ]
    
    for example in examples:
        example()
        print("-" * 50 + "\n")

if __name__ == "__main__":
    main()