"""FastAPI server for EquationExplainerAI"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import uvicorn
from datetime import datetime
import logging

from ..core import EquationSolver, ExplanationGenerator

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="EquationExplainerAI API",
    description="AI-powered mathematical equation solver with step-by-step explanations",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize solvers
solver = EquationSolver()
explainer = ExplanationGenerator()

# Request/Response models
class SolveRequest(BaseModel):
    equation: str = Field(..., description="Mathematical equation or problem to solve")
    language: str = Field("en", description="Language for explanation (en, tr, es, fr, de)")
    detail_level: str = Field("detailed", description="Level of detail (basic, detailed, expert)")
    student_level: str = Field("high_school", description="Student level for explanation")
    include_visuals: bool = Field(False, description="Generate visual aids")
    include_practice: bool = Field(False, description="Generate practice problems")

class Step(BaseModel):
    step: str
    expression: Optional[str] = None
    explanation: str
    detailed_explanation: Optional[str] = None

class SolveResponse(BaseModel):
    problem: str
    problem_type: str
    steps: List[Step]
    final_answer: str
    confidence: float
    explanation: Optional[Dict[str, Any]] = None
    visuals: Optional[List[str]] = None
    practice_problems: Optional[List[Dict]] = None
    processing_time: float

class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str
    models_loaded: bool

# Endpoints
@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        timestamp=datetime.utcnow().isoformat(),
        models_loaded=solver.model is not None
    )

@app.post("/solve", response_model=SolveResponse)
async def solve_equation(request: SolveRequest):
    """Solve a mathematical equation with explanations"""
    start_time = datetime.utcnow()
    
    try:
        # Solve the equation
        solution = solver.solve(
            problem=request.equation,
            detail_level=request.detail_level,
            language=request.language
        )
        
        # Generate explanation
        explanation = None
        if request.language != "en" or request.detail_level == "detailed":
            explanation = explainer.generate_explanation(
                solution.__dict__,
                language=request.language,
                student_level=request.student_level
            )
            explanation = {
                "language": explanation.language,
                "introduction": explanation.introduction,
                "steps": explanation.steps,
                "conclusion": explanation.conclusion,
                "tips": explanation.tips,
                "common_mistakes": explanation.common_mistakes
            }
        
        # Generate visuals if requested
        visuals = None
        if request.include_visuals:
            visuals = explainer.generate_visual_explanation(solution.__dict__)
        
        # Generate practice problems if requested
        practice = None
        if request.include_practice:
            practice = explainer.generate_practice_problems(solution.__dict__)
        
        # Calculate processing time
        processing_time = (datetime.utcnow() - start_time).total_seconds()
        
        # Prepare response
        return SolveResponse(
            problem=solution.problem,
            problem_type=solution.problem_type.value,
            steps=[Step(**step) for step in solution.steps],
            final_answer=solution.final_answer,
            confidence=solution.confidence,
            explanation=explanation,
            visuals=visuals,
            practice_problems=practice,
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Error solving equation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_solve")
async def batch_solve(equations: List[str], language: str = "en"):
    """Solve multiple equations in batch"""
    results = []
    
    for equation in equations:
        try:
            solution = solver.solve(equation, language=language)
            results.append({
                "equation": equation,
                "success": True,
                "answer": solution.final_answer,
                "confidence": solution.confidence
            })
        except Exception as e:
            results.append({
                "equation": equation,
                "success": False,
                "error": str(e)
            })
    
    return {"results": results}

@app.get("/problem_types")
async def get_problem_types():
    """Get list of supported problem types"""
    from ..core.solver import ProblemType
    
    return {
        "problem_types": [
            {
                "type": pt.value,
                "name": pt.name.replace("_", " ").title(),
                "examples": get_examples_for_type(pt)
            }
            for pt in ProblemType
        ]
    }

def get_examples_for_type(problem_type):
    """Get example problems for each type"""
    examples = {
        "linear_equation": ["2x + 5 = 13", "3x - 7 = 8", "x/2 + 3 = 7"],
        "quadratic_equation": ["x^2 - 5x + 6 = 0", "2x^2 + 3x - 2 = 0", "x^2 - 9 = 0"],
        "system_of_equations": ["x + y = 10, x - y = 2", "2x + 3y = 12, x - y = 1"],
        "polynomial": ["x^3 - 8 = 0", "x^4 - 16 = 0"],
        "calculus": ["d/dx (x^2 + 3x)", "∫(2x + 1)dx"],
        "geometry": ["Area of circle with radius 5", "Perimeter of rectangle 4x6"],
        "word_problem": ["John has 3 times as many apples as Mary. Together they have 24 apples."]
    }
    return examples.get(problem_type.value, [])

@app.get("/languages")
async def get_supported_languages():
    """Get list of supported languages"""
    return {
        "languages": [
            {"code": "en", "name": "English"},
            {"code": "tr", "name": "Turkish"},
            {"code": "es", "name": "Spanish"},
            {"code": "fr", "name": "French"},
            {"code": "de", "name": "German"}
        ]
    }

def start_server(host: str = "0.0.0.0", port: int = 8000):
    """Start the API server"""
    logger.info(f"Starting EquationExplainerAI API server on {host}:{port}")
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    start_server()