"""Main equation solver using transformer models and symbolic math"""

import sympy as sp
from typing import Dict, List, Optional, Union, Tuple
from dataclasses import dataclass
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import re
from enum import Enum

class ProblemType(Enum):
    LINEAR_EQUATION = "linear_equation"
    QUADRATIC_EQUATION = "quadratic_equation"
    SYSTEM_OF_EQUATIONS = "system_of_equations"
    POLYNOMIAL = "polynomial"
    CALCULUS = "calculus"
    GEOMETRY = "geometry"
    WORD_PROBLEM = "word_problem"
    UNKNOWN = "unknown"

@dataclass
class Solution:
    """Container for equation solution with steps"""
    problem: str
    problem_type: ProblemType
    steps: List[Dict[str, str]]
    final_answer: Union[str, float, List]
    symbolic_solution: Optional[str] = None
    numerical_solution: Optional[Union[float, List[float]]] = None
    confidence: float = 1.0
    alternative_methods: Optional[List[Dict]] = None
    visualizations: Optional[List[str]] = None

class EquationSolver:
    """Main solver that combines symbolic math with neural models"""
    
    def __init__(self, model_name: str = "google/flan-t5-large"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_model()
        
    def _load_model(self):
        """Load the transformer model for solution generation"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
        except Exception as e:
            print(f"Warning: Could not load model {self.model_name}. Using symbolic solver only.")
            self.model = None
            self.tokenizer = None
    
    def identify_problem_type(self, problem: str) -> ProblemType:
        """Identify the type of mathematical problem"""
        problem_lower = problem.lower()
        
        # Check for word problems
        if any(word in problem_lower for word in ["has", "have", "total", "altogether", "how many"]):
            return ProblemType.WORD_PROBLEM
            
        # Check for geometry
        if any(word in problem_lower for word in ["area", "perimeter", "volume", "circle", "triangle", "rectangle"]):
            return ProblemType.GEOMETRY
            
        # Check for calculus
        if any(word in problem_lower for word in ["derivative", "integral", "limit", "d/dx", "∫"]):
            return ProblemType.CALCULUS
            
        # Parse for equation types
        equation_pattern = r'([^=]+)=([^=]+)'
        if re.search(equation_pattern, problem):
            # Check for quadratic
            if re.search(r'[a-z]\^2|[a-z]²', problem_lower):
                return ProblemType.QUADRATIC_EQUATION
            # Check for linear
            elif re.search(r'[a-z]', problem_lower):
                return ProblemType.LINEAR_EQUATION
                
        return ProblemType.UNKNOWN
    
    def solve(self, problem: str, detail_level: str = "detailed", language: str = "en") -> Solution:
        """Main solving method that routes to appropriate solver"""
        problem_type = self.identify_problem_type(problem)
        
        # Try symbolic solving first
        symbolic_result = self._solve_symbolically(problem, problem_type)
        
        # Enhance with neural model if available
        if self.model and self.tokenizer:
            neural_steps = self._generate_neural_explanation(problem, symbolic_result)
        else:
            neural_steps = None
            
        # Combine results
        solution = self._combine_solutions(
            problem, problem_type, symbolic_result, neural_steps, detail_level
        )
        
        return solution
    
    def _solve_symbolically(self, problem: str, problem_type: ProblemType) -> Dict:
        """Use SymPy for symbolic math solving"""
        try:
            if problem_type == ProblemType.LINEAR_EQUATION:
                return self._solve_linear_equation(problem)
            elif problem_type == ProblemType.QUADRATIC_EQUATION:
                return self._solve_quadratic_equation(problem)
            elif problem_type == ProblemType.GEOMETRY:
                return self._solve_geometry_problem(problem)
            else:
                return self._solve_general_equation(problem)
        except Exception as e:
            return {"error": str(e), "steps": []}
    
    def _solve_linear_equation(self, equation: str) -> Dict:
        """Solve linear equations like 2x + 5 = 13"""
        steps = []
        
        try:
            # Parse equation
            left, right = equation.split('=')
            x = sp.Symbol('x')
            
            # Convert to SymPy expression
            left_expr = sp.sympify(left.strip())
            right_expr = sp.sympify(right.strip())
            
            # Create equation
            eq = sp.Eq(left_expr, right_expr)
            steps.append({
                "step": "Set up equation",
                "expression": str(eq),
                "explanation": f"Original equation: {equation}"
            })
            
            # Solve
            solution = sp.solve(eq, x)
            
            # Generate steps (simplified for this example)
            steps.append({
                "step": "Isolate variable",
                "expression": f"x = {solution[0]}",
                "explanation": "Solve for x by isolating it on one side"
            })
            
            return {
                "solution": solution,
                "steps": steps,
                "answer": float(solution[0]) if solution else None
            }
            
        except Exception as e:
            return {"error": str(e), "steps": steps}
    
    def _solve_quadratic_equation(self, equation: str) -> Dict:
        """Solve quadratic equations"""
        steps = []
        
        try:
            # Parse equation
            left, right = equation.split('=')
            x = sp.Symbol('x')
            
            # Convert to SymPy
            left_expr = sp.sympify(left.strip())
            right_expr = sp.sympify(right.strip())
            
            # Standard form
            expr = left_expr - right_expr
            steps.append({
                "step": "Convert to standard form",
                "expression": f"{expr} = 0",
                "explanation": "Rearrange equation to ax² + bx + c = 0"
            })
            
            # Get coefficients
            poly = sp.Poly(expr, x)
            coeffs = poly.all_coeffs()
            
            if len(coeffs) >= 3:
                a, b, c = coeffs[0], coeffs[1], coeffs[2]
                steps.append({
                    "step": "Identify coefficients",
                    "expression": f"a = {a}, b = {b}, c = {c}",
                    "explanation": "Extract coefficients for quadratic formula"
                })
            
            # Solve
            solutions = sp.solve(expr, x)
            
            # Show factored form if possible
            factored = sp.factor(expr)
            if factored != expr:
                steps.append({
                    "step": "Factor the expression",
                    "expression": f"{factored} = 0",
                    "explanation": "Factor the quadratic expression"
                })
            
            steps.append({
                "step": "Find solutions",
                "expression": f"x = {', '.join(str(s) for s in solutions)}",
                "explanation": "Set each factor to zero and solve"
            })
            
            return {
                "solution": solutions,
                "steps": steps,
                "answer": [float(s) for s in solutions if s.is_real]
            }
            
        except Exception as e:
            return {"error": str(e), "steps": steps}
    
    def _solve_geometry_problem(self, problem: str) -> Dict:
        """Solve geometry problems"""
        steps = []
        problem_lower = problem.lower()
        
        try:
            # Circle area problem
            if "circle" in problem_lower and "area" in problem_lower:
                # Extract radius
                radius_match = re.search(r'radius\s*(?:of\s*)?(\d+(?:\.\d+)?)', problem_lower)
                if radius_match:
                    radius = float(radius_match.group(1))
                    steps.append({
                        "step": "Identify given information",
                        "expression": f"r = {radius}",
                        "explanation": f"Radius of the circle is {radius}"
                    })
                    
                    steps.append({
                        "step": "Apply area formula",
                        "expression": "A = πr²",
                        "explanation": "Formula for area of a circle"
                    })
                    
                    area_symbolic = sp.pi * radius**2
                    area_numeric = float(sp.pi * radius**2)
                    
                    steps.append({
                        "step": "Calculate area",
                        "expression": f"A = π × {radius}² = {radius**2}π ≈ {area_numeric:.2f}",
                        "explanation": "Substitute radius and calculate"
                    })
                    
                    return {
                        "solution": area_symbolic,
                        "steps": steps,
                        "answer": f"{radius**2}π"
                    }
            
            # Add more geometry problem types here
            
        except Exception as e:
            return {"error": str(e), "steps": steps}
        
        return {"error": "Geometry problem type not recognized", "steps": steps}
    
    def _solve_general_equation(self, equation: str) -> Dict:
        """Fallback solver for general equations"""
        try:
            # Try to parse and solve with SymPy
            expr = sp.sympify(equation.replace('=', '-(') + ')')
            variables = list(expr.free_symbols)
            
            if variables:
                solutions = sp.solve(expr, variables[0])
                return {
                    "solution": solutions,
                    "steps": [{
                        "step": "Solve equation",
                        "expression": f"{variables[0]} = {solutions}",
                        "explanation": "Direct solution using algebraic methods"
                    }],
                    "answer": solutions
                }
        except:
            pass
            
        return {"error": "Could not parse equation", "steps": []}
    
    def _generate_neural_explanation(self, problem: str, symbolic_result: Dict) -> List[Dict]:
        """Use neural model to generate natural language explanations"""
        if not self.model or not self.tokenizer:
            return []
            
        prompt = f"Explain step by step how to solve: {problem}"
        
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=512,
                num_beams=4,
                temperature=0.7,
                do_sample=True
            )
            
        explanation = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Parse explanation into steps
        steps = []
        for i, line in enumerate(explanation.split('\n')):
            if line.strip():
                steps.append({
                    "step": f"Step {i+1}",
                    "explanation": line.strip()
                })
                
        return steps
    
    def _combine_solutions(self, problem: str, problem_type: ProblemType, 
                          symbolic_result: Dict, neural_steps: List[Dict],
                          detail_level: str) -> Solution:
        """Combine symbolic and neural results into final solution"""
        steps = symbolic_result.get("steps", [])
        
        # Add neural explanations if available
        if neural_steps and detail_level == "detailed":
            for step in steps:
                # Find matching neural explanation
                for neural_step in neural_steps:
                    if any(keyword in neural_step["explanation"].lower() 
                          for keyword in step["step"].lower().split()):
                        step["detailed_explanation"] = neural_step["explanation"]
                        break
        
        # Extract answer
        answer = symbolic_result.get("answer")
        if isinstance(answer, list) and len(answer) == 1:
            answer = answer[0]
            
        return Solution(
            problem=problem,
            problem_type=problem_type,
            steps=steps,
            final_answer=str(answer) if answer is not None else "No solution found",
            symbolic_solution=str(symbolic_result.get("solution", "")),
            numerical_solution=answer if isinstance(answer, (int, float, list)) else None,
            confidence=0.95 if "error" not in symbolic_result else 0.3
        )