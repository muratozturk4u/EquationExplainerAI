"""Specialized tokenizer for mathematical expressions and reasoning"""

import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import json

@dataclass
class MathToken:
    """Represents a mathematical token"""
    text: str
    token_type: str
    position: int
    metadata: Optional[Dict] = None

class MathTokenizer:
    """Efficient tokenizer optimized for mathematical expressions"""
    
    def __init__(self):
        self._setup_patterns()
        self._setup_special_tokens()
        
    def _setup_patterns(self):
        """Setup regex patterns for mathematical elements"""
        self.patterns = {
            # Numbers
            'number': r'-?\d+\.?\d*',
            'fraction': r'\d+/\d+',
            
            # Variables
            'variable': r'[a-zA-Z](?![\w\(])',
            'greek': r'(?:alpha|beta|gamma|delta|epsilon|theta|lambda|mu|pi|sigma|omega)',
            
            # Operators
            'operator': r'[+\-*/^]',
            'comparison': r'(?:<=|>=|<|>|=|≤|≥|≠)',
            
            # Functions
            'function': r'(?:sin|cos|tan|log|ln|exp|sqrt|abs|min|max)\s*(?=\()',
            'special_func': r'(?:lim|∫|∑|∏|d/dx)',
            
            # Grouping
            'parenthesis': r'[()]',
            'bracket': r'[\[\]]',
            'brace': r'[{}]',
            
            # Special symbols
            'special': r'[∞π∑∫∂√±∓]',
            
            # Text patterns for word problems
            'keyword': r'(?:find|solve|calculate|determine|what|how many|if|when|given that)',
            'unit': r'(?:cm|m|km|kg|g|l|ml|s|min|h|°C|°F|\$|€|£)'
        }
        
        # Compile patterns
        self.compiled_patterns = {
            name: re.compile(pattern, re.IGNORECASE) 
            for name, pattern in self.patterns.items()
        }
        
    def _setup_special_tokens(self):
        """Setup special tokens for mathematical reasoning"""
        self.special_tokens = {
            '[STEP]': 'Begin new solution step',
            '[CALC]': 'Perform calculation',
            '[RESULT]': 'Final result',
            '[VERIFY]': 'Verification step',
            '[EQUATION]': 'Mathematical equation',
            '[PROBLEM]': 'Problem statement',
            '[SOLUTION]': 'Solution process',
            '[TOOL]': 'Use computational tool',
            '[DIAGRAM]': 'Reference to diagram',
            '[PROOF]': 'Mathematical proof'
        }
        
    def tokenize(self, text: str, mode: str = 'hybrid') -> List[MathToken]:
        """
        Tokenize mathematical text
        
        Args:
            text: Input text containing math
            mode: 'math' for pure math, 'text' for word problems, 'hybrid' for both
            
        Returns:
            List of MathToken objects
        """
        tokens = []
        position = 0
        
        if mode == 'math':
            tokens = self._tokenize_math(text)
        elif mode == 'text':
            tokens = self._tokenize_text(text)
        else:  # hybrid
            tokens = self._tokenize_hybrid(text)
            
        return tokens
    
    def _tokenize_math(self, expr: str) -> List[MathToken]:
        """Tokenize pure mathematical expressions"""
        tokens = []
        expr = expr.strip()
        position = 0
        
        while position < len(expr):
            # Skip whitespace
            if expr[position].isspace():
                position += 1
                continue
                
            # Try each pattern
            matched = False
            for token_type, pattern in self.compiled_patterns.items():
                match = pattern.match(expr, position)
                if match:
                    token_text = match.group(0)
                    tokens.append(MathToken(
                        text=token_text,
                        token_type=token_type,
                        position=position
                    ))
                    position = match.end()
                    matched = True
                    break
                    
            if not matched:
                # Unknown character
                tokens.append(MathToken(
                    text=expr[position],
                    token_type='unknown',
                    position=position
                ))
                position += 1
                
        return tokens
    
    def _tokenize_text(self, text: str) -> List[MathToken]:
        """Tokenize word problems"""
        tokens = []
        sentences = re.split(r'[.!?]', text)
        
        for sent_idx, sentence in enumerate(sentences):
            if not sentence.strip():
                continue
                
            # Look for mathematical elements in text
            words = sentence.split()
            for word_idx, word in enumerate(words):
                # Check if word contains numbers
                if re.search(r'\d', word):
                    tokens.append(MathToken(
                        text=word,
                        token_type='numeric_word',
                        position=word_idx,
                        metadata={'sentence': sent_idx}
                    ))
                # Check for keywords
                elif any(kw in word.lower() for kw in ['find', 'solve', 'calculate']):
                    tokens.append(MathToken(
                        text=word,
                        token_type='action_word',
                        position=word_idx,
                        metadata={'sentence': sent_idx}
                    ))
                # Check for units
                elif self.compiled_patterns['unit'].search(word):
                    tokens.append(MathToken(
                        text=word,
                        token_type='unit',
                        position=word_idx,
                        metadata={'sentence': sent_idx}
                    ))
                    
        return tokens
    
    def _tokenize_hybrid(self, text: str) -> List[MathToken]:
        """Tokenize mixed text and mathematical content"""
        tokens = []
        
        # Split by common mathematical delimiters
        parts = re.split(r'(\$.*?\$|\\[.*?\\]|\\(.*?\\))', text)
        
        for part_idx, part in enumerate(parts):
            if not part:
                continue
                
            # Check if this is a math block
            if part.startswith(('$', '\\[', '\\(')):
                # Remove delimiters and tokenize as math
                math_content = part.strip('$\\[]()').strip()
                math_tokens = self._tokenize_math(math_content)
                for token in math_tokens:
                    token.metadata = {'block': 'math', 'part': part_idx}
                tokens.extend(math_tokens)
            else:
                # Tokenize as text
                text_tokens = self._tokenize_text(part)
                for token in text_tokens:
                    if not token.metadata:
                        token.metadata = {}
                    token.metadata['block'] = 'text'
                    token.metadata['part'] = part_idx
                tokens.extend(text_tokens)
                
        return tokens
    
    def extract_equations(self, text: str) -> List[str]:
        """Extract mathematical equations from text"""
        equations = []
        
        # Pattern for equations (anything with = sign)
        eq_pattern = r'[^=]+=+[^=]+'
        matches = re.findall(eq_pattern, text)
        
        for match in matches:
            # Clean up the equation
            equation = match.strip()
            # Remove any trailing punctuation
            equation = re.sub(r'[,;.]$', '', equation)
            equations.append(equation)
            
        return equations
    
    def normalize_expression(self, expr: str) -> str:
        """Normalize mathematical expression for consistency"""
        # Replace various multiplication symbols
        expr = re.sub(r'×|·|∗', '*', expr)
        
        # Replace division symbols
        expr = re.sub(r'÷', '/', expr)
        
        # Normalize powers
        expr = re.sub(r'\^', '**', expr)
        
        # Add multiplication signs where implicit
        # Between number and variable: 2x -> 2*x
        expr = re.sub(r'(\d)([a-zA-Z])', r'\1*\2', expr)
        
        # Between parentheses: (2)(3) -> (2)*(3)
        expr = re.sub(r'\)\s*\(', ')*(', expr)
        
        # Between number and parenthesis: 2(3) -> 2*(3)
        expr = re.sub(r'(\d)\s*\(', r'\1*(', expr)
        
        return expr
    
    def prepare_for_model(self, text: str, model_type: str = 'deepseek') -> str:
        """Prepare text for specific model input format"""
        
        if model_type == 'deepseek':
            # DeepSeekMath prefers clean mathematical notation
            text = self.normalize_expression(text)
            # Add problem markers
            if not text.startswith(('Problem:', 'Question:')):
                text = f"Problem: {text}"
                
        elif model_type == 'metamath':
            # MetaMath works well with rewritten questions
            # Add question markers
            if '?' not in text:
                text = f"Question: {text}. What is the answer?"
                
        elif model_type == 'mammoth':
            # MAmmoTH can use both CoT and PoT
            # Detect if code would be helpful
            if any(word in text.lower() for word in ['calculate', 'compute', 'graph']):
                text = f"[Use Python if helpful] {text}"
                
        elif model_type == 'wizardmath':
            # WizardMath uses reinforced instruction format
            text = f"Below is a math problem. Solve it step by step.\n\nProblem: {text}\n\nSolution:"
            
        return text
    
    def encode_for_training(self, problem: str, solution: str, steps: List[str]) -> Dict:
        """Encode problem-solution pair for model training"""
        
        # Tokenize problem
        problem_tokens = self.tokenize(problem, mode='hybrid')
        
        # Format solution with steps
        formatted_solution = ""
        for i, step in enumerate(steps):
            formatted_solution += f"[STEP] Step {i+1}: {step}\n"
        formatted_solution += f"[RESULT] {solution}"
        
        # Create training format
        training_data = {
            "input": problem,
            "target": formatted_solution,
            "metadata": {
                "problem_tokens": len(problem_tokens),
                "num_steps": len(steps),
                "contains_equation": bool(self.extract_equations(problem))
            }
        }
        
        return training_data
    
    def batch_encode(self, texts: List[str], max_length: int = 512) -> Dict:
        """Batch encode multiple texts efficiently"""
        encoded_batch = []
        
        for text in texts:
            tokens = self.tokenize(text)
            
            # Truncate if necessary
            if len(tokens) > max_length:
                tokens = tokens[:max_length]
                
            encoded_batch.append({
                "text": text,
                "tokens": [t.text for t in tokens],
                "token_types": [t.token_type for t in tokens],
                "length": len(tokens)
            })
            
        return {
            "batch": encoded_batch,
            "batch_size": len(texts),
            "max_length": max([e["length"] for e in encoded_batch])
        }