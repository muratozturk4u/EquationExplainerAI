"""Main equation solver using specialized mathematical reasoning models"""

import sympy as sp
from typing import Dict, List, Optional, Union, Tuple
from dataclasses import dataclass
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import re
from enum import Enum
import json
import time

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
    model_used: Optional[str] = None
    solving_time: Optional[float] = None
    verified: bool = False

class EquationSolver:
    """High-performance mathematical reasoning solver using specialized models"""
    
    # Model priority list for best performance
    MODEL_PRIORITY = [
        "deepseek-ai/deepseek-math-7b-instruct",
        "meta-math/MetaMath-7B-V1.0", 
        "TIGER-Lab/MAmmoTH-7B",
        "WizardLM/WizardMath-7B-V1.0",
        "EleutherAI/llemma_7b"
    ]
    
    def __init__(self, model_name: Optional[str] = None, use_quantization: bool = True):
        self.model_name = model_name or self.MODEL_PRIORITY[0]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_quantization = use_quantization and torch.cuda.is_available()
        self._load_model()
        self._setup_prompts()
        
    def _load_model(self):
        """Load specialized mathematical reasoning model with optimization"""
        model_loaded = False
        
        # Try loading preferred model first, then fallback to others
        models_to_try = [self.model_name] if self.model_name in self.MODEL_PRIORITY else self.MODEL_PRIORITY
        
        for model_name in models_to_try:
            try:
                print(f"Loading mathematical reasoning model: {model_name}")
                
                # Configure quantization for efficiency
                if self.use_quantization:
                    bnb_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16
                    )
                    
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        quantization_config=bnb_config,
                        device_map="auto",
                        trust_remote_code=True
                    )
                else:
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                        device_map="auto" if torch.cuda.is_available() else None,
                        trust_remote_code=True
                    )
                
                self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                    
                self.model.eval()
                self.current_model = model_name
                model_loaded = True
                print(f"Successfully loaded: {model_name}")
                break
                
            except Exception as e:
                print(f"Could not load {model_name}: {str(e)}")
                continue
        
        if not model_loaded:
            print("Warning: No mathematical model could be loaded. Using symbolic solver only.")
            self.model = None
            self.tokenizer = None
            self.current_model = None
    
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
    
    def solve(self, problem: str, detail_level: str = "detailed", language: str = "en", 
              use_tools: bool = True, max_retries: int = 2) -> Solution:
        """High-performance solving with specialized mathematical models"""
        start_time = time.time()
        problem_type = self.identify_problem_type(problem)
        
        # Use neural model for complex problems, symbolic for simple ones
        if self.model and self.tokenizer and problem_type not in [ProblemType.LINEAR_EQUATION]:
            # Generate solution using specialized model
            neural_result = self._solve_with_neural_model(problem, problem_type, use_tools)
            
            # Verify with symbolic solver if possible
            if problem_type in [ProblemType.LINEAR_EQUATION, ProblemType.QUADRATIC_EQUATION]:
                symbolic_result = self._solve_symbolically(problem, problem_type)
                solution = self._verify_and_combine(neural_result, symbolic_result, problem, problem_type)
            else:
                solution = neural_result
        else:
            # Fallback to symbolic solver
            symbolic_result = self._solve_symbolically(problem, problem_type)
            solution = self._create_solution_from_symbolic(symbolic_result, problem, problem_type)
        
        # Add performance metrics
        solution.solving_time = time.time() - start_time
        solution.model_used = self.current_model or "symbolic_solver"
        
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
    
    def _setup_prompts(self):
        """Setup model-specific prompts for mathematical reasoning"""
        self.prompts = {
            "deepseek-math": {
                "system": "You are a mathematical problem solver. Solve step-by-step.",
                "format": "Problem: {problem}\n\nLet me solve this step-by-step:\n"
            },
            "metamath": {
                "system": "Solve the following mathematical problem with detailed steps.",
                "format": "Question: {problem}\n\nSolution:\n"
            },
            "mammoth": {
                "system": "You are MAmmoTH, a mathematical reasoning model.",
                "format": "Problem: {problem}\n\nI'll solve this using a {approach} approach:\n"
            },
            "wizardmath": {
                "system": "Below is a math problem. Solve it step by step.",
                "format": "Problem: {problem}\n\nSolution:\n"
            },
            "llemma": {
                "system": "Prove or solve the following mathematical statement.",
                "format": "Statement: {problem}\n\nProof/Solution:\n"
            }
        }
    
    def _solve_with_neural_model(self, problem: str, problem_type: ProblemType, 
                                use_tools: bool = True) -> Solution:
        """Solve using specialized mathematical reasoning model"""
        if not self.model or not self.tokenizer:
            return None
            
        # Select appropriate prompt based on model
        model_key = None
        for key in self.prompts:
            if key in self.current_model.lower():
                model_key = key
                break
        
        if not model_key:
            model_key = "metamath"  # Default prompt
            
        # Prepare prompt
        prompt_config = self.prompts[model_key]
        
        # For MAmmoTH, decide between CoT and PoT
        if model_key == "mammoth":
            approach = "program-of-thought" if problem_type in [ProblemType.CALCULUS, ProblemType.GEOMETRY] else "chain-of-thought"
            prompt = prompt_config["format"].format(problem=problem, approach=approach)
        else:
            prompt = prompt_config["format"].format(problem=problem)
            
        # Add tool use instruction if enabled
        if use_tools and "deepseek" in self.current_model.lower():
            prompt += "\nYou can use Python code to help solve this problem if needed.\n"
        
        # Tokenize and generate
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.1,  # Low temperature for accuracy
                do_sample=True,
                top_p=0.95,
                pad_token_id=self.tokenizer.pad_token_id
            )
            
        response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
        # Parse response into solution
        return self._parse_model_response(response, problem, problem_type)
    
    def _parse_model_response(self, response: str, problem: str, problem_type: ProblemType) -> Solution:
        """Parse specialized model response into structured solution"""
        steps = []
        lines = response.strip().split('\n')
        current_step = {}
        step_number = 1
        final_answer = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Detect step markers
            if any(marker in line.lower() for marker in ['step', '1.', '2.', '3.', 'first', 'second', 'then', 'finally']):
                if current_step:
                    steps.append(current_step)
                current_step = {
                    "step": f"Step {step_number}",
                    "explanation": line
                }
                step_number += 1
            
            # Detect mathematical expressions
            elif any(op in line for op in ['=', '+', '-', '*', '/', '^', '√']):
                if current_step:
                    current_step["expression"] = line
                else:
                    current_step = {
                        "step": f"Step {step_number}",
                        "expression": line,
                        "explanation": "Mathematical operation"
                    }
                    step_number += 1
            
            # Detect answer
            elif any(marker in line.lower() for marker in ['answer:', 'therefore', 'solution:', 'result:', '∴']):
                if current_step:
                    steps.append(current_step)
                # Extract numerical answer
                import re
                numbers = re.findall(r'-?\d+\.?\d*', line)
                if numbers:
                    final_answer = numbers[-1]
                else:
                    final_answer = line.split(':')[-1].strip() if ':' in line else line
            
            # Add to current step explanation
            elif current_step:
                current_step["explanation"] = current_step.get("explanation", "") + " " + line
        
        # Add final step if exists
        if current_step:
            steps.append(current_step)
        
        # Extract answer if not found
        if not final_answer and steps:
            last_step = steps[-1]
            if "expression" in last_step:
                # Try to extract from expression
                expr = last_step["expression"]
                if "=" in expr:
                    final_answer = expr.split("=")[-1].strip()
        
        return Solution(
            problem=problem,
            problem_type=problem_type,
            steps=steps,
            final_answer=final_answer or "See solution steps",
            confidence=0.9,  # High confidence for specialized models
            model_used=self.current_model
        )
    
    def _verify_and_combine(self, neural_solution: Solution, symbolic_result: Dict, 
                           problem: str, problem_type: ProblemType) -> Solution:
        """Verify neural solution with symbolic solver and combine results"""
        if not neural_solution:
            return self._create_solution_from_symbolic(symbolic_result, problem, problem_type)
            
        # Check if answers match
        symbolic_answer = symbolic_result.get("answer")
        if symbolic_answer is not None:
            # Convert to comparable format
            try:
                neural_val = float(neural_solution.final_answer) if neural_solution.final_answer.replace('.','').replace('-','').isdigit() else None
                symbolic_val = float(symbolic_answer) if isinstance(symbolic_answer, (int, float)) else None
                
                if neural_val and symbolic_val:
                    if abs(neural_val - symbolic_val) < 0.001:
                        neural_solution.confidence = 0.99  # Very high confidence
                        neural_solution.verified = True
                    else:
                        # Answers don't match, prefer symbolic for simple problems
                        if problem_type in [ProblemType.LINEAR_EQUATION, ProblemType.QUADRATIC_EQUATION]:
                            return self._create_solution_from_symbolic(symbolic_result, problem, problem_type)
            except:
                pass
                
        return neural_solution
    
    def _create_solution_from_symbolic(self, symbolic_result: Dict, problem: str, 
                                      problem_type: ProblemType) -> Solution:
        """Create solution from symbolic solver result"""
        steps = symbolic_result.get("steps", [])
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
            confidence=0.95 if "error" not in symbolic_result else 0.3,
            model_used="symbolic_solver"
        )