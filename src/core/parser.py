"""Mathematical expression parser for equation analysis and preprocessing"""

import re
import sympy as sp
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass

from .solver import ProblemType


@dataclass
class ParsedEquation:
    """Container for a parsed mathematical equation"""
    original: str
    left_side: str
    right_side: str
    left_expr: Optional[sp.Expr]
    right_expr: Optional[sp.Expr]
    variables: List[str]
    problem_type: ProblemType
    is_valid: bool
    error: Optional[str] = None


class MathParser:
    """Parser for mathematical expressions with SymPy integration.

    Handles equation string parsing, variable extraction, expression
    normalization, and problem type detection.
    """

    # Regex patterns for problem type detection
    WORD_PROBLEM_KEYWORDS = [
        "has", "have", "total", "altogether", "how many",
        "find", "calculate", "determine", "compute",
    ]
    GEOMETRY_KEYWORDS = [
        "area", "perimeter", "volume", "circle", "triangle",
        "rectangle", "sphere", "cylinder", "radius", "diameter",
    ]
    CALCULUS_KEYWORDS = [
        "derivative", "integral", "limit", "d/dx", "∫",
        "differentiate", "integrate",
    ]
    SYSTEM_KEYWORDS = [
        "system", "simultaneous", "and",
    ]

    EQUATION_PATTERN = re.compile(r'([^=]+)=([^=]+)')
    QUADRATIC_PATTERN = re.compile(r'[a-zA-Z]\s*\^?\s*2|[a-zA-Z]²|[a-zA-Z]\*\*2')
    VARIABLE_PATTERN = re.compile(r'[a-zA-Z]')

    # Function names that should NOT get implicit multiplication before '('
    _KNOWN_FUNCTIONS = {
        'sin', 'cos', 'tan', 'cot', 'sec', 'csc',
        'asin', 'acos', 'atan', 'acot',
        'sinh', 'cosh', 'tanh',
        'log', 'ln', 'exp', 'sqrt', 'abs',
        'min', 'max', 'sum', 'lim',
    }

    def __init__(self) -> None:
        self._implicit_mult_patterns = [
            (re.compile(r'(\d)([a-zA-Z])'), r'\1*\2'),       # 2x → 2*x
            (re.compile(r'(\d)\s*\('), r'\1*('),              # 2(3) → 2*(3)
            (re.compile(r'\)\s*\('), ')*('),                  # )(  → )*(
        ]
        self._notation_replacements = [
            ('×', '*'), ('·', '*'), ('∗', '*'),
            ('÷', '/'),
            ('^', '**'),
            ('²', '**2'), ('³', '**3'),
        ]

    def parse(self, equation: str) -> ParsedEquation:
        """Parse an equation string into a structured representation.

        Args:
            equation: A string like "2x + 5 = 13" or "x^2 - 4 = 0".

        Returns:
            ParsedEquation with parsed components and detected type.
        """
        equation = equation.strip()
        problem_type = self.detect_problem_type(equation)

        if '=' not in equation:
            return ParsedEquation(
                original=equation,
                left_side=equation,
                right_side="0",
                left_expr=self.sympify_safe(equation),
                right_expr=sp.Integer(0),
                variables=self.extract_variables(equation),
                problem_type=problem_type,
                is_valid='=' not in equation,
                error="Expression provided without '='; treated as expression = 0",
            )

        parts = equation.split('=')
        if len(parts) != 2:
            return ParsedEquation(
                original=equation,
                left_side=equation,
                right_side="",
                left_expr=None,
                right_expr=None,
                variables=[],
                problem_type=ProblemType.UNKNOWN,
                is_valid=False,
                error=f"Expected exactly one '=' sign, found {len(parts) - 1}",
            )

        left_str = parts[0].strip()
        right_str = parts[1].strip()
        left_expr = self.sympify_safe(left_str)
        right_expr = self.sympify_safe(right_str)
        variables = self.extract_variables(equation)
        is_valid = left_expr is not None and right_expr is not None

        return ParsedEquation(
            original=equation,
            left_side=left_str,
            right_side=right_str,
            left_expr=left_expr,
            right_expr=right_expr,
            variables=variables,
            problem_type=problem_type,
            is_valid=is_valid,
            error=None if is_valid else "Failed to convert expression to SymPy",
        )

    def detect_problem_type(self, problem: str) -> ProblemType:
        """Detect the type of mathematical problem from its text.

        Args:
            problem: The problem string (equation or word problem).

        Returns:
            A ProblemType enum value.
        """
        problem_lower = problem.lower()

        if any(kw in problem_lower for kw in self.WORD_PROBLEM_KEYWORDS):
            # Word problems can also contain equations, but the keywords dominate
            if not self.EQUATION_PATTERN.search(problem):
                return ProblemType.WORD_PROBLEM

        if any(kw in problem_lower for kw in self.GEOMETRY_KEYWORDS):
            return ProblemType.GEOMETRY

        if any(kw in problem_lower for kw in self.CALCULUS_KEYWORDS):
            return ProblemType.CALCULUS

        if self.EQUATION_PATTERN.search(problem):
            if self.QUADRATIC_PATTERN.search(problem_lower):
                return ProblemType.QUADRATIC_EQUATION

            # Check for higher-degree polynomials
            degree_match = re.search(r'[a-zA-Z]\s*\^?\s*(\d+)|[a-zA-Z]\*\*(\d+)', problem)
            if degree_match:
                deg = int(degree_match.group(1) or degree_match.group(2))
                if deg > 2:
                    return ProblemType.POLYNOMIAL

            if self.VARIABLE_PATTERN.search(problem_lower):
                return ProblemType.LINEAR_EQUATION

        return ProblemType.UNKNOWN

    def extract_variables(self, expression: str) -> List[str]:
        """Extract variable names from a mathematical expression.

        Common mathematical functions and constants (sin, cos, pi, etc.)
        are excluded.

        Args:
            expression: The mathematical expression string.

        Returns:
            Sorted list of unique variable names.
        """
        normalized = self.normalize(expression)
        try:
            # Remove '=' to handle equations
            expr_str = normalized.replace('=', '+')
            expr = sp.sympify(expr_str)
            return sorted(str(s) for s in expr.free_symbols)
        except (sp.SympifyError, SyntaxError, TypeError):
            pass

        # Fallback: regex-based extraction
        excluded = {
            'sin', 'cos', 'tan', 'log', 'ln', 'exp', 'sqrt', 'abs',
            'pi', 'e', 'inf', 'nan', 'and', 'or', 'not',
            'min', 'max', 'sum', 'lim',
        }
        candidates = re.findall(r'[a-zA-Z_]\w*', expression)
        variables = sorted(set(c for c in candidates if c.lower() not in excluded and len(c) <= 2))
        return variables

    def normalize(self, expression: str) -> str:
        """Normalize a mathematical expression for SymPy compatibility.

        Converts common notations to Python/SymPy format:
        - 2x → 2*x
        - x^2 → x**2
        - × → *
        - ÷ → /

        Args:
            expression: Raw mathematical expression.

        Returns:
            Normalized expression string.
        """
        result = expression.strip()

        for old, new in self._notation_replacements:
            result = result.replace(old, new)

        for pattern, replacement in self._implicit_mult_patterns:
            result = pattern.sub(replacement, result)

        # Add implicit multiplication for single letter followed by '('
        # but NOT for known function names like sin, cos, log, etc.
        def _letter_paren_replace(match: re.Match) -> str:
            # Look back to find the full word before '('
            start = match.start()
            word_start = start
            while word_start > 0 and result[word_start - 1].isalpha():
                word_start -= 1
            word = result[word_start:match.end() - 1].rstrip()
            if word.lower() in self._KNOWN_FUNCTIONS:
                return match.group(0)  # keep as-is
            return match.group(1) + '*('

        result = re.sub(r'([a-zA-Z])\s*\(', _letter_paren_replace, result)

        return result

    def sympify_safe(self, expression: str) -> Optional[sp.Expr]:
        """Safely convert a string to a SymPy expression.

        Normalizes the input first, then attempts SymPy conversion.
        Returns None on failure instead of raising an exception.

        Args:
            expression: Mathematical expression string.

        Returns:
            SymPy expression or None if conversion fails.
        """
        normalized = self.normalize(expression)
        try:
            return sp.sympify(normalized)
        except (sp.SympifyError, SyntaxError, TypeError):
            return None

    def to_sympy_equation(self, equation: str) -> Optional[sp.Eq]:
        """Convert an equation string to a SymPy Eq object.

        Args:
            equation: Equation string like "2*x + 5 = 13".

        Returns:
            SymPy Eq object or None if parsing fails.
        """
        parsed = self.parse(equation)
        if not parsed.is_valid or parsed.left_expr is None or parsed.right_expr is None:
            return None
        return sp.Eq(parsed.left_expr, parsed.right_expr)

    def extract_coefficients(self, expression: str, variable: str = 'x') -> Optional[List]:
        """Extract polynomial coefficients from an expression.

        Args:
            expression: Expression string (should be in standard form, e.g. "x^2 - 5x + 6").
            variable: The variable symbol name.

        Returns:
            List of coefficients [highest_degree, ..., constant] or None on failure.
        """
        expr = self.sympify_safe(expression)
        if expr is None:
            return None

        sym = sp.Symbol(variable)
        try:
            poly = sp.Poly(expr, sym)
            return poly.all_coeffs()
        except (sp.PolynomialError, sp.GeneratorsNeeded):
            return None

    def extract_numeric_values(self, text: str) -> List[float]:
        """Extract all numeric values from text.

        Args:
            text: Any text potentially containing numbers.

        Returns:
            List of extracted float values.
        """
        matches = re.findall(r'-?\d+\.?\d*', text)
        values = []
        for m in matches:
            try:
                values.append(float(m))
            except ValueError:
                continue
        return values
