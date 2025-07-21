"""Lightweight mathematical reasoning agent for integration with other systems"""

from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass
import asyncio
import json
from enum import Enum
import time

from ..core import EquationSolver
from ..core.math_tokenizer import MathTokenizer

class TaskPriority(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

@dataclass
class MathTask:
    """Represents a mathematical task for the agent"""
    task_id: str
    problem: str
    priority: TaskPriority
    callback: Optional[Callable] = None
    context: Optional[Dict] = None
    timeout: float = 30.0
    created_at: float = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = time.time()

class MathAgent:
    """
    Lightweight mathematical reasoning agent for efficient problem solving.
    Designed for integration with larger AI systems and workflows.
    """
    
    def __init__(self, model_name: Optional[str] = None, max_concurrent_tasks: int = 5):
        self.solver = EquationSolver(model_name=model_name, use_quantization=True)
        self.tokenizer = MathTokenizer()
        self.max_concurrent_tasks = max_concurrent_tasks
        self.task_queue = asyncio.PriorityQueue()
        self.active_tasks = {}
        self.results_cache = {}
        self._running = False
        
    async def start(self):
        """Start the agent's task processing loop"""
        self._running = True
        tasks = []
        
        # Start worker tasks
        for i in range(self.max_concurrent_tasks):
            task = asyncio.create_task(self._worker(f"worker-{i}"))
            tasks.append(task)
        
        # Wait for all workers
        await asyncio.gather(*tasks)
    
    async def stop(self):
        """Stop the agent gracefully"""
        self._running = False
        
    async def _worker(self, worker_id: str):
        """Worker coroutine that processes tasks from the queue"""
        while self._running:
            try:
                # Get task from queue (with timeout to check _running flag)
                priority, task = await asyncio.wait_for(
                    self.task_queue.get(), 
                    timeout=1.0
                )
                
                # Process task
                result = await self._process_task(task)
                
                # Store result
                self.active_tasks[task.task_id] = result
                
                # Call callback if provided
                if task.callback:
                    await self._call_callback(task.callback, result)
                    
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                print(f"Worker {worker_id} error: {e}")
    
    async def solve_async(self, problem: str, priority: TaskPriority = TaskPriority.MEDIUM,
                         context: Optional[Dict] = None) -> str:
        """
        Submit a problem for asynchronous solving
        
        Args:
            problem: Mathematical problem to solve
            priority: Task priority
            context: Additional context for the problem
            
        Returns:
            task_id: Unique identifier for tracking the task
        """
        task_id = f"task-{int(time.time() * 1000)}"
        
        task = MathTask(
            task_id=task_id,
            problem=problem,
            priority=priority,
            context=context
        )
        
        # Add to queue with priority (lower number = higher priority)
        await self.task_queue.put((priority.value, task))
        
        return task_id
    
    def solve_sync(self, problem: str, timeout: float = 10.0) -> Dict:
        """
        Synchronous problem solving for immediate results
        
        Args:
            problem: Mathematical problem to solve
            timeout: Maximum time to wait for solution
            
        Returns:
            Solution dictionary
        """
        # Check cache first
        cache_key = hash(problem)
        if cache_key in self.results_cache:
            return self.results_cache[cache_key]
        
        # Solve
        start_time = time.time()
        solution = self.solver.solve(problem, detail_level="basic")
        
        # Create lightweight result
        result = {
            "answer": solution.final_answer,
            "confidence": solution.confidence,
            "steps_count": len(solution.steps),
            "solving_time": time.time() - start_time,
            "model_used": solution.model_used
        }
        
        # Cache result
        self.results_cache[cache_key] = result
        
        # Limit cache size
        if len(self.results_cache) > 1000:
            # Remove oldest entries
            oldest_keys = list(self.results_cache.keys())[:500]
            for key in oldest_keys:
                del self.results_cache[key]
        
        return result
    
    async def _process_task(self, task: MathTask) -> Dict:
        """Process a single mathematical task"""
        try:
            # Add timeout
            result = await asyncio.wait_for(
                self._solve_with_context(task),
                timeout=task.timeout
            )
            
            return {
                "task_id": task.task_id,
                "status": "completed",
                "result": result,
                "processing_time": time.time() - task.created_at
            }
            
        except asyncio.TimeoutError:
            return {
                "task_id": task.task_id,
                "status": "timeout",
                "error": f"Task exceeded timeout of {task.timeout}s"
            }
        except Exception as e:
            return {
                "task_id": task.task_id,
                "status": "error",
                "error": str(e)
            }
    
    async def _solve_with_context(self, task: MathTask) -> Dict:
        """Solve problem with context consideration"""
        problem = task.problem
        
        # Apply context if provided
        if task.context:
            # Modify problem based on context
            if "variables" in task.context:
                for var, value in task.context["variables"].items():
                    problem = problem.replace(var, str(value))
            
            if "constraints" in task.context:
                problem += f" with constraints: {task.context['constraints']}"
        
        # Run solver in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            self.solve_sync,
            problem
        )
        
        return result
    
    async def _call_callback(self, callback: Callable, result: Dict):
        """Call callback function with result"""
        if asyncio.iscoroutinefunction(callback):
            await callback(result)
        else:
            callback(result)
    
    def get_status(self) -> Dict:
        """Get agent status and statistics"""
        return {
            "running": self._running,
            "queue_size": self.task_queue.qsize(),
            "active_tasks": len(self.active_tasks),
            "cache_size": len(self.results_cache),
            "model": self.solver.current_model
        }
    
    def analyze_complexity(self, problem: str) -> Dict:
        """Analyze problem complexity for resource allocation"""
        tokens = self.tokenizer.tokenize(problem)
        
        complexity_score = 0
        
        # Factor in token count
        complexity_score += len(tokens) * 0.1
        
        # Check for complex operations
        complex_ops = ['integral', 'derivative', 'limit', 'matrix', 'differential']
        for token in tokens:
            if any(op in token.text.lower() for op in complex_ops):
                complexity_score += 2
        
        # Check for multiple equations
        equations = self.tokenizer.extract_equations(problem)
        complexity_score += len(equations) * 1.5
        
        # Determine resource needs
        if complexity_score < 5:
            resource_level = "low"
            estimated_time = 0.5
        elif complexity_score < 15:
            resource_level = "medium"
            estimated_time = 2.0
        else:
            resource_level = "high"
            estimated_time = 5.0
        
        return {
            "complexity_score": complexity_score,
            "resource_level": resource_level,
            "estimated_time": estimated_time,
            "token_count": len(tokens),
            "equation_count": len(equations)
        }

class MathAgentPool:
    """Pool of math agents for load balancing"""
    
    def __init__(self, num_agents: int = 3, models: Optional[List[str]] = None):
        if models is None:
            models = EquationSolver.MODEL_PRIORITY[:num_agents]
        
        self.agents = []
        for i, model in enumerate(models[:num_agents]):
            agent = MathAgent(model_name=model)
            self.agents.append(agent)
        
        self.current_agent = 0
    
    async def start_all(self):
        """Start all agents in the pool"""
        tasks = [agent.start() for agent in self.agents]
        await asyncio.gather(*tasks)
    
    async def stop_all(self):
        """Stop all agents in the pool"""
        tasks = [agent.stop() for agent in self.agents]
        await asyncio.gather(*tasks)
    
    def get_next_agent(self) -> MathAgent:
        """Get next agent using round-robin"""
        agent = self.agents[self.current_agent]
        self.current_agent = (self.current_agent + 1) % len(self.agents)
        return agent
    
    def get_least_busy_agent(self) -> MathAgent:
        """Get agent with smallest queue"""
        return min(self.agents, key=lambda a: a.task_queue.qsize())
    
    async def solve_balanced(self, problem: str, strategy: str = "least_busy") -> str:
        """Solve using load balancing strategy"""
        if strategy == "round_robin":
            agent = self.get_next_agent()
        else:  # least_busy
            agent = self.get_least_busy_agent()
        
        return await agent.solve_async(problem)

# Integration helpers for common frameworks

def create_langchain_tool(agent: MathAgent):
    """Create a LangChain tool from MathAgent"""
    from langchain.tools import Tool
    
    def solve_math(query: str) -> str:
        result = agent.solve_sync(query)
        return f"Answer: {result['answer']} (confidence: {result['confidence']:.0%})"
    
    return Tool(
        name="MathSolver",
        func=solve_math,
        description="Solves mathematical problems and equations. Input should be a mathematical expression or word problem."
    )

def create_autogen_function(agent: MathAgent):
    """Create an AutoGen function from MathAgent"""
    def math_solver_function(problem: str) -> Dict[str, Any]:
        """
        Solve mathematical problems
        
        Args:
            problem: Mathematical expression or word problem
            
        Returns:
            Dictionary with answer and confidence
        """
        return agent.solve_sync(problem)
    
    return math_solver_function

async def create_fastapi_endpoint(agent: MathAgent):
    """Create FastAPI endpoint for MathAgent"""
    from fastapi import FastAPI, BackgroundTasks
    from pydantic import BaseModel
    
    app = FastAPI()
    
    class MathRequest(BaseModel):
        problem: str
        priority: str = "medium"
    
    @app.post("/solve")
    async def solve_problem(request: MathRequest, background_tasks: BackgroundTasks):
        priority = TaskPriority[request.priority.upper()]
        task_id = await agent.solve_async(request.problem, priority)
        return {"task_id": task_id, "status": "processing"}
    
    @app.get("/status/{task_id}")
    async def get_status(task_id: str):
        if task_id in agent.active_tasks:
            return agent.active_tasks[task_id]
        return {"status": "not_found"}
    
    return app