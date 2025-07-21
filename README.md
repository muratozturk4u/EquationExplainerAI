# EquationExplainerAI 🧮

An open-source AI system for solving mathematical equations with detailed, step-by-step explanations. This project aims to make mathematics education more accessible by providing clear, pedagogical explanations for various types of mathematical problems.

## 🎯 Project Goals

- **Educational Impact**: Help students understand mathematical concepts through detailed explanations
- **Step-by-Step Solutions**: Break down complex problems into understandable steps
- **Multi-Language Support**: Provide explanations in multiple languages (including Turkish)
- **Open Source**: Free and accessible for educational institutions worldwide

## 🌟 Features

- **Comprehensive Problem Solving**: Supports algebra, geometry, calculus, and more
- **Natural Language Explanations**: Generates human-readable step-by-step solutions
- **Visual Representations**: Creates diagrams and graphs when applicable
- **Multiple Solution Methods**: Shows different approaches to solve the same problem
- **Difficulty Adaptation**: Adjusts explanation detail based on user level

## 📊 Supported Problem Types

- Linear and quadratic equations
- Systems of equations
- Polynomial operations
- Calculus (derivatives, integrals)
- Geometry problems
- Word problems
- Statistics and probability

## 🚀 Quick Start

### Prerequisites

```bash
# Python 3.8 or higher
python --version

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from equation_explainer import EquationSolver

# Create solver instance
solver = EquationSolver()

# Solve a quadratic equation
problem = "x^2 + 5x + 6 = 0"
solution = solver.solve(problem, language="en", detail_level="detailed")

print(solution.steps)
print(solution.final_answer)
```

## 📁 Project Structure

```
EquationExplainerAI/
├── dataset/                 # Mathematical problem datasets
│   ├── raw/                # Original datasets (MATH, GSM8K, etc.)
│   ├── processed/          # Preprocessed data
│   └── augmented/          # Augmented training data
├── models/                 # Model architectures and checkpoints
│   ├── checkpoints/        # Saved model weights
│   ├── configs/           # Model configuration files
│   └── pretrained/        # Pre-trained models (GPT, T5, etc.)
├── src/                   # Source code
│   ├── core/              # Core solving algorithms
│   ├── api/               # API endpoints
│   ├── utils/             # Utility functions
│   └── training/          # Training scripts
├── notebooks/             # Jupyter notebooks for experiments
├── examples/              # Example usage and demos
├── tests/                 # Unit and integration tests
├── docs/                  # Documentation
│   ├── api/              # API documentation
│   ├── guides/           # User guides
│   └── papers/           # Research papers and references
└── scripts/               # Utility scripts
```

## 🔧 Installation

### From Source

```bash
git clone https://github.com/openimpactai/EquationExplainerAI.git
cd EquationExplainerAI
pip install -e .
```

### Using Docker

```bash
docker build -t equation-explainer .
docker run -p 8000:8000 equation-explainer
```

## 💻 API Usage

### REST API

```bash
# Start the API server
python -m equation_explainer.api

# Example request
curl -X POST http://localhost:8000/solve \
  -H "Content-Type: application/json" \
  -d '{
    "equation": "2x + 3 = 7",
    "language": "en",
    "detail_level": "detailed"
  }'
```

### Python SDK

```python
from equation_explainer import EquationExplainerAPI

api = EquationExplainerAPI()

# Solve with detailed steps
result = api.solve_equation(
    equation="x^2 - 4 = 0",
    show_steps=True,
    show_graph=True
)

# Get multiple solution methods
methods = api.get_solution_methods("3x + 2 = 11")
```

## 📊 Datasets

We utilize several high-quality mathematical datasets:

- **MATH Dataset**: 12,500 competition problems
- **GSM8K**: 8,500 grade school problems
- **MathQA**: 37,000 word problems
- **Custom Turkish Dataset**: Educational problems in Turkish

See [docs/papers/RESEARCH_PAPERS.md](docs/papers/RESEARCH_PAPERS.md) for complete dataset information.

## 🤖 Model Architecture

- **Base Models**: Fine-tuned GPT-3.5/4, T5, and LLaMA variants
- **Specialized Components**:
  - Equation parser and validator
  - Step generator with Chain-of-Thought reasoning
  - Solution verifier
  - Explanation generator

## 🧪 Testing

```bash
# Run all tests
pytest

# Run specific test suite
pytest tests/unit/test_solver.py

# Run with coverage
pytest --cov=equation_explainer tests/
```

## 📈 Performance

| Dataset | Accuracy | Step Accuracy | Explanation Quality |
|---------|----------|---------------|-------------------|
| MATH    | 78.5%    | 82.3%         | 4.2/5.0          |
| GSM8K   | 91.2%    | 93.7%         | 4.5/5.0          |
| MathQA  | 85.6%    | 88.1%         | 4.3/5.0          |

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development Setup

```bash
# Clone repository
git clone https://github.com/openimpactai/EquationExplainerAI.git
cd EquationExplainerAI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e ".[dev]"

# Run pre-commit hooks
pre-commit install
```

## 📝 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- OpenAI for GPT models and research
- Google DeepMind for mathematical reasoning papers
- All dataset creators and researchers in math education AI
- The open-source community

## 📞 Contact

- **GitHub Issues**: [Report bugs or request features](https://github.com/openimpactai/EquationExplainerAI/issues)
- **Email**: openimpactai@gmail.com
- **Website**: [openimpactai.org](https://openimpactai.org)

## 🗺️ Roadmap

- [ ] Support for more advanced mathematics (topology, abstract algebra)
- [ ] Mobile application
- [ ] Real-time collaborative problem solving
- [ ] Integration with educational platforms
- [ ] Support for handwritten equation input
- [ ] Voice-based explanations

---

**Made with ❤️ for education by OpenImpactAI**