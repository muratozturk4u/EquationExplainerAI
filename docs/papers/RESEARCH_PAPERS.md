# Mathematical Problem Solving and Equation Explanation - Research Papers & Datasets

## Datasets

### 1. **MATH Dataset**
- **Link**: https://github.com/hendrycks/math
- **Description**: 12,500 challenging competition mathematics problems with step-by-step solutions
- **Paper**: "Measuring Mathematical Problem Solving With the MATH Dataset" (NeurIPS 2021)
- **Coverage**: Algebra, Counting & Probability, Geometry, Intermediate Algebra, Number Theory, Prealgebra, and Precalculus

### 2. **GSM8K (Grade School Math 8K)**
- **Link**: https://github.com/openai/grade-school-math
- **Description**: 8,500 grade school math word problems with natural language solutions
- **Paper**: "Training Verifiers to Solve Math Word Problems" (2021)

### 3. **MathQA**
- **Link**: https://math-qa.github.io/
- **Description**: 37,000 math word problems with operation programs
- **Paper**: "MathQA: Towards Interpretable Math Word Problem Solving with Operation-Based Formalisms" (NAACL 2019)

### 4. **ASDiv (Academia Sinica Diverse MWP Dataset)**
- **Link**: https://github.com/chaochun/nlu-asdiv-dataset
- **Description**: 2,305 diverse math word problems for elementary school students

### 5. **SVAMP**
- **Link**: https://github.com/arkilpatel/SVAMP
- **Description**: 1,000 challenging elementary math word problems
- **Paper**: "Are NLP Models really able to Solve Simple Math Word Problems?" (NAACL 2021)

### 6. **Geometry3K**
- **Link**: https://github.com/lupantech/InterGPS
- **Description**: 3,002 geometry problems with formal representations

### 7. **MathVista**
- **Link**: https://mathvista.github.io/
- **Description**: Visual mathematical reasoning benchmark with 6,141 examples
- **Paper**: "MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts" (2024)

## Key Research Papers

### Mathematical Reasoning & Problem Solving

1. **"Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"** (NeurIPS 2022)
   - Authors: Wei et al.
   - Link: https://arxiv.org/abs/2201.11903
   - Key contribution: CoT prompting for step-by-step reasoning

2. **"Solving Quantitative Reasoning Problems with Language Models"** (NeurIPS 2022)
   - Authors: Lewkowycz et al. (Google)
   - Model: Minerva
   - Link: https://arxiv.org/abs/2206.14858

3. **"Program of Thoughts Prompting"** (2023)
   - Authors: Chen et al.
   - Link: https://arxiv.org/abs/2211.12588
   - Key: Combines LLMs with Python programs for numerical reasoning

4. **"WizardMath: Empowering Mathematical Reasoning for Large Language Models"** (2023)
   - Link: https://arxiv.org/abs/2308.09583
   - Introduces Reinforcement Learning from Evol-Instruct Feedback (RLEIF)

5. **"MathPrompter: Mathematical Reasoning using Large Language Models"** (2023)
   - Link: https://arxiv.org/abs/2303.05398
   - Zero-shot chain-of-thought prompting for math

### Step-by-Step Solution Generation

6. **"Learning to Solve Math Problems with Step-by-Step Reasoning"** (2023)
   - Focus on generating detailed explanations
   - Link: https://arxiv.org/abs/2309.03409

7. **"Lila: A Unified Benchmark for Mathematical Reasoning"** (EMNLP 2022)
   - Link: https://arxiv.org/abs/2210.17517
   - Comprehensive benchmark across 23 mathematical datasets

8. **"MathCoder: Seamless Code Integration in LLMs for Enhanced Mathematical Reasoning"** (2023)
   - Link: https://arxiv.org/abs/2310.03731

### Turkish Language Resources

9. **"Turkish Academic Corpus for NLP"**
   - Relevant for creating Turkish explanations
   - Link: https://github.com/turkish-nlp-suite

## Pretrained Models to Consider

1. **OpenAI GPT-4** - Strong mathematical reasoning
2. **Google's Minerva** - Specialized for quantitative reasoning
3. **Microsoft's WizardMath** - Fine-tuned for math problems
4. **LLaMA-based Math Models** - Open source alternatives
5. **MathGPT variants** - Specialized mathematical models

## Tools & Frameworks

1. **SymPy** - Symbolic mathematics in Python
2. **Lean** - Theorem prover for formal mathematics
3. **Wolfram Alpha API** - Mathematical computation engine
4. **Microsoft MathSolver** - Step-by-step solution generation

## Evaluation Metrics

- **Accuracy**: Final answer correctness
- **Step-wise accuracy**: Correctness of intermediate steps
- **Explanation quality**: Clarity and educational value
- **BLEU/ROUGE scores**: For explanation generation
- **Human evaluation**: Educational effectiveness

## Related GitHub Repositories

1. https://github.com/google-research/google-research/tree/master/math_dataset
2. https://github.com/lupantech/MathVista
3. https://github.com/TIGER-AI-Lab/MAmmoTH
4. https://github.com/AGI-Edgerunners/LLM-Adapters