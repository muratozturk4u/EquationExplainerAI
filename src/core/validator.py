"""Solution validation and verification for mathematical equations"""

import re
import sympy as sp
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass

from .solver import ProblemType, Solution


@dataclass
class VerificationResult:
    """Container for solution verification outcome"""
    is_valid: bool
    method: str
    expected: Optional[str] = None
    actual: Optional[str] = None
    difference: Optional[float] = None
    message: str = ""


class SolutionValidator:
    """Validates mathematical solutions by substitution and numerical comparison.

    Supports verification of solutions for linear, quadratic, polynomial,
    and general equations by substituting answers back into the original
    equation and checking equality within a configurable tolerance.
    """

    def __init__(self, tolerance: float = 1e-9) -> None:
        """Initialize the validator.

        Args:
            tolerance: Acceptable numerical difference for floating-point
                       comparisons. Defaults to 1e-9.
        """
        self.tolerance = tolerance

    def verify_by_substitution(
        self,
        equation: str,
        answer: Union[float, int, str],
        variable: str = 'x',
    ) -> VerificationResult:
        """Verify a solution by substituting it back into the original equation.

        Parses the equation, substitutes the answer for the variable,
        and checks whether left side equals right side.

        Args:
            equation: The original equation string (e.g. "2*x + 5 = 13").
            answer: The proposed solution value.
            variable: The variable name to substitute for.

        Returns:
            VerificationResult indicating whether the answer is correct.
        """
        if '=' not in equation:
            return VerificationResult(
                is_valid=False,
                method="substitution",
                message="No '=' found in equation; cannot verify by substitution",
            )

        parts = equation.split('=')
        if len(parts) != 2:
            return VerificationResult(
                is_valid=False,
                method="substitution",
                message=f"Expected one '=' sign, found {len(parts) - 1}",
            )

        sym = sp.Symbol(variable)

        try:
            answer_val = sp.sympify(str(answer))
        except (sp.SympifyError, SyntaxError, TypeError):
            return VerificationResult(
                is_valid=False,
                method="substitution",
                message=f"Could not interpret answer '{answer}' as a number",
            )

        try:
            left_str = self._normalize_for_sympy(parts[0].strip())
            right_str = self._normalize_for_sympy(parts[1].strip())
            left_expr = sp.sympify(left_str)
            right_expr = sp.sympify(right_str)
        except (sp.SympifyError, SyntaxError, TypeError) as exc:
            return VerificationResult(
                is_valid=False,
                method="substitution",
                message=f"Could not parse equation: {exc}",
            )

        left_val = left_expr.subs(sym, answer_val)
        right_val = right_expr.subs(sym, answer_val)
        diff = sp.simplify(left_val - right_val)

        # Try exact symbolic check first
        if diff == 0:
            return VerificationResult(
                is_valid=True,
                method="substitution",
                expected=str(right_val),
                actual=str(left_val),
                difference=0.0,
                message="Solution verified: exact match",
            )

        # Fall back to numerical comparison
        try:
            numeric_diff = abs(float(diff))
            is_valid = numeric_diff <= self.tolerance
            return VerificationResult(
                is_valid=is_valid,
                method="substitution",
                expected=str(float(right_val)),
                actual=str(float(left_val)),
                difference=numeric_diff,
                message="Solution verified" if is_valid else f"Mismatch: difference = {numeric_diff}",
            )
        except (TypeError, ValueError):
            return VerificationResult(
                is_valid=False,
                method="substitution",
                message=f"Could not evaluate difference numerically: {diff}",
            )

    def verify_numerically(
        self,
        value1: Union[float, int, List],
        value2: Union[float, int, List],
    ) -> bool:
        """Compare two values (or lists of values) within tolerance.

        Args:
            value1: First value or list of values.
            value2: Second value or list of values.

        Returns:
            True if all values match within tolerance.
        """
        if isinstance(value1, (list, tuple)) and isinstance(value2, (list, tuple)):
            if len(value1) != len(value2):
                return False
            v1_sorted = sorted(float(v) for v in value1)
            v2_sorted = sorted(float(v) for v in value2)
            return all(
                abs(a - b) <= self.tolerance
                for a, b in zip(v1_sorted, v2_sorted)
            )

        try:
            return abs(float(value1) - float(value2)) <= self.tolerance
        except (TypeError, ValueError):
            return False

    def verify_solution(self, solution: Solution) -> Solution:
        """Run full verification on a Solution object and update its fields.

        Attempts substitution verification using the solution's problem
        and final_answer. Updates ``solution.verified`` and adjusts
        ``solution.confidence`` based on the result.

        Args:
            solution: A Solution object to verify.

        Returns:
            The same Solution object with updated verified/confidence fields.
        """
        equation = solution.problem

        if solution.problem_type in (ProblemType.GEOMETRY, ProblemType.WORD_PROBLEM):
            # Geometry and word problems can't be verified by simple substitution
            return solution

        # Try to extract a numeric answer
        answer = self._extract_numeric_answer(solution.final_answer)
        if answer is None:
            return solution

        # Detect variable from equation
        variables = self._detect_variables(equation)
        variable = variables[0] if variables else 'x'

        result = self.verify_by_substitution(equation, answer, variable)

        if result.is_valid:
            solution.verified = True
            solution.confidence = max(solution.confidence, 0.95)
        else:
            # Don't decrease confidence below what it already is if verification
            # simply couldn't be performed (e.g. geometry problems)
            if result.difference is not None and result.difference > self.tolerance:
                solution.confidence = min(solution.confidence, 0.5)

        return solution

    def compare_solutions(
        self,
        neural_answer: Union[float, List],
        symbolic_answer: Union[float, List],
    ) -> Tuple[bool, float]:
        """Compare neural and symbolic solver answers.

        Args:
            neural_answer: Answer from the neural model.
            symbolic_answer: Answer from the symbolic solver.

        Returns:
            Tuple of (answers_match: bool, confidence: float).
        """
        match = self.verify_numerically(neural_answer, symbolic_answer)
        confidence = 0.99 if match else 0.5
        return match, confidence

    def generate_report(self, solution: Solution) -> Dict[str, Union[str, bool, float]]:
        """Generate a human-readable verification report for a solution.

        Args:
            solution: The Solution object to report on.

        Returns:
            Dictionary with verification details.
        """
        report: Dict[str, Union[str, bool, float]] = {
            "problem": solution.problem,
            "problem_type": solution.problem_type.value,
            "answer": str(solution.final_answer),
            "verified": solution.verified,
            "confidence": solution.confidence,
            "model_used": solution.model_used or "unknown",
        }

        if solution.verified:
            report["status"] = "Verified correct"
        elif solution.confidence >= 0.9:
            report["status"] = "High confidence (not independently verified)"
        elif solution.confidence >= 0.5:
            report["status"] = "Moderate confidence"
        else:
            report["status"] = "Low confidence — review recommended"

        return report

    def _normalize_for_sympy(self, expression: str) -> str:
        """Normalize an expression string for SymPy parsing."""
        result = expression
        result = result.replace('^', '**')
        result = result.replace('²', '**2')
        result = result.replace('³', '**3')
        # Implicit multiplication: 2x → 2*x
        result = re.sub(r'(\d)([a-zA-Z])', r'\1*\2', result)
        result = re.sub(r'(\d)\s*\(', r'\1*(', result)
        return result

    def _extract_numeric_answer(self, answer: Union[str, float, int, List]) -> Optional[float]:
        """Try to extract a single numeric value from a solution answer."""
        if isinstance(answer, (int, float)):
            return float(answer)

        if isinstance(answer, list):
            if len(answer) == 1:
                return self._extract_numeric_answer(answer[0])
            return None

        if isinstance(answer, str):
            cleaned = answer.strip()
            try:
                return float(cleaned)
            except ValueError:
                pass
            # Try to extract a number from the string
            numbers = re.findall(r'-?\d+\.?\d*', cleaned)
            if len(numbers) == 1:
                return float(numbers[0])

        return None

    def _detect_variables(self, equation: str) -> List[str]:
        """Detect variable names in an equation string."""
        excluded = {
            'sin', 'cos', 'tan', 'log', 'ln', 'exp', 'sqrt', 'abs',
            'pi', 'e', 'and', 'or', 'not',
        }
        candidates = re.findall(r'[a-zA-Z_]\w*', equation)
        return sorted(set(c for c in candidates if c.lower() not in excluded and len(c) <= 2))
