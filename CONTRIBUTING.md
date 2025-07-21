# Contributing to EquationExplainerAI

We love your input! We want to make contributing to EquationExplainerAI as easy and transparent as possible, whether it's:

- Reporting a bug
- Discussing the current state of the code
- Submitting a fix
- Proposing new features
- Becoming a maintainer

## We Develop with Github

We use GitHub to host code, to track issues and feature requests, as well as accept pull requests.

## We Use [Github Flow](https://guides.github.com/introduction/flow/index.html)

Pull requests are the best way to propose changes to the codebase:

1. Fork the repo and create your branch from `main`.
2. If you've added code that should be tested, add tests.
3. If you've changed APIs, update the documentation.
4. Ensure the test suite passes.
5. Make sure your code lints.
6. Issue that pull request!

## Any contributions you make will be under the MIT Software License

In short, when you submit code changes, your submissions are understood to be under the same [MIT License](LICENSE) that covers the project.

## Report bugs using Github's [issues](https://github.com/openimpactai/EquationExplainerAI/issues)

We use GitHub issues to track public bugs. Report a bug by [opening a new issue](https://github.com/openimpactai/EquationExplainerAI/issues/new).

## Write bug reports with detail, background, and sample code

**Great Bug Reports** tend to have:

- A quick summary and/or background
- Steps to reproduce
  - Be specific!
  - Give sample code if you can
- What you expected would happen
- What actually happens
- Notes (possibly including why you think this might be happening, or stuff you tried that didn't work)

## Development Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/openimpactai/EquationExplainerAI.git
   cd EquationExplainerAI
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install in development mode**
   ```bash
   pip install -e ".[dev]"
   ```

4. **Install pre-commit hooks**
   ```bash
   pre-commit install
   ```

## Code Style

- We use [Black](https://github.com/psf/black) for Python code formatting
- We use [flake8](https://flake8.pycqa.org/) for linting
- We use [mypy](http://mypy-lang.org/) for type checking

Run formatting and linting:
```bash
black src tests
flake8 src tests
mypy src
```

## Testing

- Write tests for new functionality
- Ensure all tests pass before submitting PR
- Aim for high test coverage

Run tests:
```bash
pytest
pytest --cov=equation_explainer  # With coverage
```

## Documentation

- Update docstrings for new functions/classes
- Update README.md if needed
- Add examples for new features

## Pull Request Process

1. Update the README.md with details of changes to the interface
2. Update the docs with any new functionality
3. The PR will be merged once you have the sign-off of at least one maintainer

## Adding New Problem Types

To add support for new mathematical problem types:

1. Add the type to `ProblemType` enum in `src/core/solver.py`
2. Implement the solver method (e.g., `_solve_new_type()`)
3. Update `identify_problem_type()` to detect the new type
4. Add test cases in `tests/test_solver.py`
5. Add examples to documentation

## Adding New Languages

To add support for a new language:

1. Update `languages` dict in `src/core/explainer.py`
2. Add language templates in `_generate_template_explanation()`
3. Add sample translations
4. Test with various problem types

## Community

- Join our [Discord server](https://discord.gg/openimpactai) for discussions
- Follow us on [Twitter](https://twitter.com/openimpactai) for updates
- Check our [blog](https://openimpactai.org/blog) for technical articles

## License

By contributing, you agree that your contributions will be licensed under its MIT License.