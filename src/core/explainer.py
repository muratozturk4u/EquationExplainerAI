"""Natural language explanation generator for mathematical solutions"""

from typing import Dict, List, Optional
from dataclasses import dataclass
import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import json

@dataclass
class Explanation:
    """Container for multi-language explanations"""
    language: str
    introduction: str
    steps: List[str]
    conclusion: str
    tips: Optional[List[str]] = None
    common_mistakes: Optional[List[str]] = None

class ExplanationGenerator:
    """Generate natural language explanations in multiple languages"""
    
    def __init__(self, model_name: str = "microsoft/Phi-3-mini-4k-instruct"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.languages = {
            "en": "English",
            "tr": "Turkish",
            "es": "Spanish",
            "fr": "French",
            "de": "German"
        }
        self._load_model()
        
    def _load_model(self):
        """Load language model for explanation generation"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto"
            )
            self.pipe = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device
            )
        except Exception as e:
            print(f"Warning: Could not load model {self.model_name}. Using template-based explanations.")
            self.pipe = None
    
    def generate_explanation(self, solution: Dict, language: str = "en", 
                           student_level: str = "high_school") -> Explanation:
        """Generate explanation for a solution in specified language"""
        
        if self.pipe:
            return self._generate_neural_explanation(solution, language, student_level)
        else:
            return self._generate_template_explanation(solution, language, student_level)
    
    def _generate_neural_explanation(self, solution: Dict, language: str, level: str) -> Explanation:
        """Use neural model to generate explanations"""
        
        # Prepare prompt
        prompt = self._create_prompt(solution, language, level)
        
        # Generate explanation
        response = self.pipe(
            prompt,
            max_length=1000,
            num_return_sequences=1,
            temperature=0.7,
            do_sample=True
        )[0]['generated_text']
        
        # Parse response
        explanation_text = response.split(prompt)[-1].strip()
        
        # Structure the explanation
        return self._parse_explanation(explanation_text, language)
    
    def _create_prompt(self, solution: Dict, language: str, level: str) -> str:
        """Create prompt for explanation generation"""
        
        lang_name = self.languages.get(language, "English")
        
        prompt = f"""You are a math teacher explaining a solution to a {level} student.
Problem: {solution.get('problem', '')}
Solution steps: {json.dumps(solution.get('steps', []), indent=2)}
Final answer: {solution.get('final_answer', '')}

Please explain this solution in {lang_name} with:
1. A brief introduction
2. Clear step-by-step explanation
3. A conclusion
4. Common mistakes to avoid
5. Helpful tips

Make it educational and encouraging. Use simple language appropriate for {level} level.

Explanation in {lang_name}:
"""
        return prompt
    
    def _parse_explanation(self, text: str, language: str) -> Explanation:
        """Parse generated text into structured explanation"""
        
        lines = text.strip().split('\n')
        
        # Simple parsing - can be improved
        introduction = ""
        steps = []
        conclusion = ""
        tips = []
        mistakes = []
        
        current_section = "intro"
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            if any(marker in line.lower() for marker in ["step", "adım", "paso", "étape", "schritt"]):
                current_section = "steps"
                steps.append(line)
            elif any(marker in line.lower() for marker in ["conclusion", "sonuç", "conclusión"]):
                current_section = "conclusion"
            elif any(marker in line.lower() for marker in ["tip", "ipucu", "consejo"]):
                current_section = "tips"
                tips.append(line)
            elif any(marker in line.lower() for marker in ["mistake", "hata", "error"]):
                current_section = "mistakes"
                mistakes.append(line)
            else:
                if current_section == "intro" and not introduction:
                    introduction = line
                elif current_section == "steps":
                    steps.append(line)
                elif current_section == "conclusion":
                    conclusion += line + " "
                elif current_section == "tips":
                    tips.append(line)
                elif current_section == "mistakes":
                    mistakes.append(line)
        
        return Explanation(
            language=language,
            introduction=introduction or "Let's solve this step by step.",
            steps=steps or ["Solution provided above."],
            conclusion=conclusion.strip() or "The solution is complete.",
            tips=tips if tips else None,
            common_mistakes=mistakes if mistakes else None
        )
    
    def _generate_template_explanation(self, solution: Dict, language: str, level: str) -> Explanation:
        """Fallback template-based explanation generation"""
        
        templates = {
            "en": {
                "introduction": "Let's solve this {problem_type} problem step by step.",
                "step_prefix": "Step {n}: ",
                "conclusion": "Therefore, the answer is {answer}.",
                "tips": [
                    "Always check your answer by substituting back into the original equation.",
                    "Show all your work clearly.",
                    "Identify what type of problem you're solving first."
                ],
                "mistakes": [
                    "Don't forget to apply operations to both sides of the equation.",
                    "Be careful with negative signs.",
                    "Check your arithmetic at each step."
                ]
            },
            "tr": {
                "introduction": "Bu {problem_type} problemini adım adım çözelim.",
                "step_prefix": "Adım {n}: ",
                "conclusion": "Sonuç olarak, cevap {answer}.",
                "tips": [
                    "Cevabınızı her zaman orijinal denkleme yerleştirerek kontrol edin.",
                    "Tüm işlemlerinizi açık bir şekilde gösterin.",
                    "Önce ne tür bir problem çözdüğünüzü belirleyin."
                ],
                "mistakes": [
                    "İşlemleri denklemin her iki tarafına da uygulamayı unutmayın.",
                    "Negatif işaretlere dikkat edin.",
                    "Her adımda aritmetiğinizi kontrol edin."
                ]
            }
        }
        
        # Get template for language
        template = templates.get(language, templates["en"])
        
        # Build explanation
        problem_type = solution.get('problem_type', 'mathematical').replace('_', ' ')
        
        steps = []
        for i, step in enumerate(solution.get('steps', []), 1):
            step_text = template["step_prefix"].format(n=i)
            step_text += step.get('explanation', step.get('step', ''))
            if 'expression' in step:
                step_text += f"\n   {step['expression']}"
            steps.append(step_text)
        
        return Explanation(
            language=language,
            introduction=template["introduction"].format(problem_type=problem_type),
            steps=steps,
            conclusion=template["conclusion"].format(answer=solution.get('final_answer', '')),
            tips=template.get("tips"),
            common_mistakes=template.get("mistakes")
        )
    
    def generate_visual_explanation(self, solution: Dict) -> List[str]:
        """Generate visual aids for explanation (returns matplotlib code)"""
        
        visuals = []
        problem_type = solution.get('problem_type', '')
        
        if 'quadratic' in str(problem_type).lower():
            # Generate parabola visualization
            visual_code = """
import matplotlib.pyplot as plt
import numpy as np

# Extract coefficients from solution
x = np.linspace(-10, 10, 100)
# Example: y = x^2 - 5x + 6
y = x**2 - 5*x + 6

plt.figure(figsize=(8, 6))
plt.plot(x, y, 'b-', linewidth=2)
plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
plt.axvline(x=0, color='k', linestyle='-', alpha=0.3)
plt.grid(True, alpha=0.3)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Quadratic Function Graph')

# Mark roots
roots = [2, 3]  # From solution
for root in roots:
    plt.plot(root, 0, 'ro', markersize=10)
    plt.annotate(f'x = {root}', (root, 0), xytext=(root, -5), 
                fontsize=12, ha='center')

plt.tight_layout()
plt.show()
"""
            visuals.append(visual_code)
        
        elif 'geometry' in str(problem_type).lower() and 'circle' in solution.get('problem', '').lower():
            # Generate circle visualization
            visual_code = """
import matplotlib.pyplot as plt
import numpy as np

# Circle parameters
radius = 5  # From problem
center = (0, 0)

# Create circle
theta = np.linspace(0, 2*np.pi, 100)
x = center[0] + radius * np.cos(theta)
y = center[1] + radius * np.sin(theta)

plt.figure(figsize=(8, 8))
plt.plot(x, y, 'b-', linewidth=2)
plt.plot(center[0], center[1], 'ko', markersize=8)

# Add radius line
plt.plot([center[0], center[0] + radius], [center[1], center[1]], 'r--', linewidth=2)
plt.text(center[0] + radius/2, center[1] + 0.5, f'r = {radius}', fontsize=12)

# Add area annotation
plt.text(center[0], center[1] - radius - 1, f'Area = {radius**2}π ≈ {3.14159*radius**2:.2f}', 
         fontsize=14, ha='center', bbox=dict(boxstyle='round', facecolor='wheat'))

plt.axis('equal')
plt.grid(True, alpha=0.3)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Circle Visualization')
plt.tight_layout()
plt.show()
"""
            visuals.append(visual_code)
        
        return visuals
    
    def generate_practice_problems(self, solution: Dict, num_problems: int = 3) -> List[Dict]:
        """Generate similar practice problems"""
        
        problem_type = solution.get('problem_type', '')
        practice_problems = []
        
        if 'linear_equation' in str(problem_type):
            templates = [
                {"problem": "3x + 7 = 22", "answer": "5"},
                {"problem": "5x - 3 = 17", "answer": "4"},
                {"problem": "2x + 9 = 3x - 1", "answer": "10"},
                {"problem": "4(x - 2) = 20", "answer": "7"},
                {"problem": "x/3 + 5 = 8", "answer": "9"}
            ]
        elif 'quadratic_equation' in str(problem_type):
            templates = [
                {"problem": "x² - 7x + 12 = 0", "answer": "3, 4"},
                {"problem": "x² + 2x - 8 = 0", "answer": "-4, 2"},
                {"problem": "2x² - 8x + 6 = 0", "answer": "1, 3"},
                {"problem": "x² - 9 = 0", "answer": "-3, 3"},
                {"problem": "x² + 6x + 9 = 0", "answer": "-3"}
            ]
        else:
            templates = [
                {"problem": "2 + 2 = ?", "answer": "4"},
                {"problem": "5 × 6 = ?", "answer": "30"},
                {"problem": "15 ÷ 3 = ?", "answer": "5"}
            ]
        
        # Select random problems
        import random
        selected = random.sample(templates, min(num_problems, len(templates)))
        
        for i, template in enumerate(selected, 1):
            practice_problems.append({
                "id": f"practice_{i}",
                "problem": template["problem"],
                "hint": "Try to identify the type of equation first, then apply the appropriate method.",
                "answer": template["answer"]
            })
        
        return practice_problems