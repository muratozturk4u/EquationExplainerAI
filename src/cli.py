"""Command-line interface for EquationExplainerAI"""

import click
import json
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.syntax import Syntax
from rich.markdown import Markdown

from .core import EquationSolver, ExplanationGenerator

console = Console()

@click.group()
def cli():
    """EquationExplainerAI - Mathematical problem solver with explanations"""
    pass

@cli.command()
@click.argument('equation')
@click.option('--language', '-l', default='en', help='Language for explanation')
@click.option('--detail', '-d', default='detailed', 
              type=click.Choice(['basic', 'detailed', 'expert']))
@click.option('--show-visuals', is_flag=True, help='Generate visualization code')
@click.option('--practice', '-p', is_flag=True, help='Generate practice problems')
@click.option('--output', '-o', help='Save output to file')
def solve(equation, language, detail, show_visuals, practice, output):
    """Solve a mathematical equation with step-by-step explanation"""
    
    console.print(f"\n[bold blue]Solving:[/bold blue] {equation}\n")
    
    # Initialize solver
    with console.status("[bold green]Loading solver..."):
        solver = EquationSolver()
        explainer = ExplanationGenerator()
    
    # Solve equation
    with console.status("[bold green]Solving equation..."):
        solution = solver.solve(equation, detail_level=detail, language=language)
    
    # Display problem type
    console.print(f"[yellow]Problem Type:[/yellow] {solution.problem_type.value}")
    console.print(f"[yellow]Confidence:[/yellow] {solution.confidence:.1%}\n")
    
    # Display steps
    console.print("[bold]Solution Steps:[/bold]")
    for i, step in enumerate(solution.steps, 1):
        console.print(f"\n[cyan]Step {i}:[/cyan] {step['step']}")
        if 'expression' in step:
            console.print(f"  [green]{step['expression']}[/green]")
        console.print(f"  {step['explanation']}")
    
    # Display answer
    console.print(f"\n[bold green]Answer:[/bold green] {solution.final_answer}\n")
    
    # Generate explanation if not English
    if language != 'en':
        with console.status(f"[bold green]Generating {language} explanation..."):
            explanation = explainer.generate_explanation(
                solution.__dict__, 
                language=language
            )
        
        console.print(f"\n[bold]{explanation.language} Explanation:[/bold]")
        console.print(explanation.introduction)
        for step in explanation.steps:
            console.print(f"  • {step}")
        console.print(explanation.conclusion)
    
    # Show practice problems
    if practice:
        practice_probs = explainer.generate_practice_problems(solution.__dict__)
        
        table = Table(title="Practice Problems")
        table.add_column("Problem", style="cyan")
        table.add_column("Hint", style="yellow")
        table.add_column("Answer", style="green")
        
        for prob in practice_probs:
            table.add_row(prob['problem'], prob['hint'], prob['answer'])
        
        console.print("\n")
        console.print(table)
    
    # Save output if requested
    if output:
        output_data = {
            "equation": equation,
            "solution": {
                "problem_type": solution.problem_type.value,
                "steps": solution.steps,
                "answer": solution.final_answer,
                "confidence": solution.confidence
            }
        }
        
        if practice:
            output_data["practice_problems"] = practice_probs
            
        with open(output, 'w') as f:
            json.dump(output_data, f, indent=2)
        console.print(f"\n[green]Output saved to {output}[/green]")

@cli.command()
@click.argument('input_file', type=click.File('r'))
@click.option('--output', '-o', default='results.json', help='Output file')
@click.option('--language', '-l', default='en', help='Language for explanations')
def batch(input_file, output, language):
    """Solve multiple equations from a file"""
    
    equations = [line.strip() for line in input_file if line.strip()]
    console.print(f"\n[bold]Processing {len(equations)} equations...[/bold]\n")
    
    solver = EquationSolver()
    results = []
    
    with console.status("[bold green]Solving equations...") as status:
        for i, equation in enumerate(equations, 1):
            status.update(f"[bold green]Solving equation {i}/{len(equations)}...")
            
            try:
                solution = solver.solve(equation, language=language)
                results.append({
                    "equation": equation,
                    "success": True,
                    "type": solution.problem_type.value,
                    "answer": solution.final_answer,
                    "confidence": solution.confidence
                })
                console.print(f"[green]✓[/green] {equation} → {solution.final_answer}")
            except Exception as e:
                results.append({
                    "equation": equation,
                    "success": False,
                    "error": str(e)
                })
                console.print(f"[red]✗[/red] {equation} → Error: {str(e)}")
    
    # Save results
    with open(output, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Summary
    success_count = sum(1 for r in results if r['success'])
    console.print(f"\n[bold]Summary:[/bold]")
    console.print(f"  Total: {len(equations)}")
    console.print(f"  [green]Success: {success_count}[/green]")
    console.print(f"  [red]Failed: {len(equations) - success_count}[/red]")
    console.print(f"\nResults saved to {output}")

@cli.command()
def types():
    """List supported problem types with examples"""
    from .core.solver import ProblemType
    
    console.print("\n[bold]Supported Problem Types:[/bold]\n")
    
    examples = {
        ProblemType.LINEAR_EQUATION: ["2x + 5 = 13", "3x - 7 = 8"],
        ProblemType.QUADRATIC_EQUATION: ["x^2 - 5x + 6 = 0", "x^2 - 9 = 0"],
        ProblemType.GEOMETRY: ["Area of circle with radius 5", "Perimeter of rectangle 4x6"],
        ProblemType.WORD_PROBLEM: ["John has 3 times as many apples as Mary."],
        ProblemType.CALCULUS: ["d/dx (x^2)", "∫(2x)dx"],
        ProblemType.POLYNOMIAL: ["x^3 - 8 = 0"],
        ProblemType.SYSTEM_OF_EQUATIONS: ["x + y = 10, x - y = 2"]
    }
    
    for ptype in ProblemType:
        if ptype != ProblemType.UNKNOWN:
            console.print(f"[cyan]{ptype.value}[/cyan]")
            if ptype in examples:
                for example in examples[ptype]:
                    console.print(f"  • {example}")
            console.print()

@cli.command()
def languages():
    """List supported languages"""
    
    languages = {
        "en": "English",
        "tr": "Turkish (Türkçe)",
        "es": "Spanish (Español)",
        "fr": "French (Français)",
        "de": "German (Deutsch)"
    }
    
    console.print("\n[bold]Supported Languages:[/bold]\n")
    
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Code", style="cyan", width=6)
    table.add_column("Language", style="white")
    
    for code, name in languages.items():
        table.add_row(code, name)
    
    console.print(table)

@cli.command()
@click.option('--host', '-h', default='0.0.0.0', help='API host')
@click.option('--port', '-p', default=8000, help='API port')
def serve(host, port):
    """Start the API server"""
    from .api.server import start_server
    
    console.print(f"\n[bold green]Starting EquationExplainerAI API server...[/bold green]")
    console.print(f"Host: {host}")
    console.print(f"Port: {port}")
    console.print(f"\nAPI docs: http://{host}:{port}/docs")
    console.print(f"Health check: http://{host}:{port}/\n")
    
    start_server(host, port)

def main():
    """Main entry point"""
    cli()

if __name__ == "__main__":
    main()