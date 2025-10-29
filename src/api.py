"""
FastAPI interface for the Single-Rider Multi-Package Delivery Optimization system.
Provides REST API endpoints for delivery route optimization.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
import uvicorn
import json
import os
from datetime import datetime

from .delivery_optimizer import (
    DeliveryOptimizer, DeliveryRequest, Restaurant, OptimizationResult,
    create_sample_delivery_scenario
)
from .graph_model import RoadGraph, create_campus_graph
from .visualization import PerformanceVisualizer


# Pydantic models for API
class DeliveryRequestModel(BaseModel):
    customer_id: int
    customer_name: str = Field(..., min_length=1, max_length=100)
    address: str = Field(..., min_length=1, max_length=200)
    node_id: int = Field(..., ge=0)
    priority: int = Field(default=1, ge=1, le=3)

class RestaurantModel(BaseModel):
    restaurant_id: int
    name: str = Field(..., min_length=1, max_length=100)
    node_id: int = Field(..., ge=0)

class OptimizationRequest(BaseModel):
    restaurant: RestaurantModel
    delivery_requests: List[DeliveryRequestModel] = Field(..., min_items=1, max_items=50)
    algorithm: str = Field(default="auto", regex="^(auto|held-karp|nearest-neighbor|2-opt|christofides)$")

class OptimizationResponse(BaseModel):
    success: bool
    algorithm_used: str
    total_distance: float
    total_time: float
    total_cost: float
    runtime: float
    route: List[int]
    delivery_sequence: List[Dict[str, Any]]
    cost_breakdown: Dict[str, float]
    message: Optional[str] = None

class ComparisonResponse(BaseModel):
    success: bool
    results: Dict[str, OptimizationResponse]
    best_algorithm: str
    message: Optional[str] = None

class GraphInfoResponse(BaseModel):
    num_nodes: int
    num_edges: int
    density: float
    is_connected: bool
    average_clustering: float

# Initialize FastAPI app
app = FastAPI(
    title="Single-Rider Multi-Package Delivery Optimization API",
    description="API for optimizing delivery routes using TSP algorithms",
    version="1.0.0",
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

# Global variables for caching
road_graph_cache: Optional[RoadGraph] = None
optimizer_cache: Optional[DeliveryOptimizer] = None


def get_or_create_graph() -> RoadGraph:
    """Get or create the road graph (cached)."""
    global road_graph_cache
    if road_graph_cache is None:
        road_graph_cache = create_campus_graph()
    return road_graph_cache


def get_or_create_optimizer(restaurant: Restaurant) -> DeliveryOptimizer:
    """Get or create the delivery optimizer (cached)."""
    global optimizer_cache
    road_graph = get_or_create_graph()
    optimizer_cache = DeliveryOptimizer(road_graph, restaurant)
    return optimizer_cache


@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint with API information."""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Delivery Optimization API</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            .header { color: #2c3e50; }
            .endpoint { background: #f8f9fa; padding: 10px; margin: 10px 0; border-radius: 5px; }
            .method { font-weight: bold; color: #28a745; }
        </style>
    </head>
    <body>
        <h1 class="header">Single-Rider Multi-Package Delivery Optimization API</h1>
        <p>Welcome to the delivery optimization API! This system helps optimize delivery routes using various TSP algorithms.</p>
        
        <h2>Available Endpoints:</h2>
        <div class="endpoint">
            <span class="method">GET</span> /graph/info - Get road graph information
        </div>
        <div class="endpoint">
            <span class="method">POST</span> /optimize - Optimize delivery route
        </div>
        <div class="endpoint">
            <span class="method">POST</span> /compare - Compare all algorithms
        </div>
        <div class="endpoint">
            <span class="method">GET</span> /sample - Get sample delivery scenario
        </div>
        <div class="endpoint">
            <span class="method">GET</span> /docs - Interactive API documentation
        </div>
        
        <h2>Quick Start:</h2>
        <p>1. Visit <a href="/docs">/docs</a> for interactive API documentation</p>
        <p>2. Try the sample scenario at <a href="/sample">/sample</a></p>
        <p>3. Use POST /optimize to optimize your own delivery routes</p>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.get("/graph/info", response_model=GraphInfoResponse)
async def get_graph_info():
    """Get information about the road graph."""
    try:
        road_graph = get_or_create_graph()
        info = road_graph.get_graph_info()
        return GraphInfoResponse(**info)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting graph info: {str(e)}")


@app.get("/sample")
async def get_sample_scenario():
    """Get a sample delivery scenario for testing."""
    try:
        road_graph, restaurant, delivery_requests = create_sample_delivery_scenario()
        
        # Convert to API format
        sample_data = {
            "restaurant": {
                "restaurant_id": restaurant.restaurant_id,
                "name": restaurant.name,
                "node_id": restaurant.node_id
            },
            "delivery_requests": [
                {
                    "customer_id": req.customer_id,
                    "customer_name": req.customer_name,
                    "address": req.address,
                    "node_id": req.node_id,
                    "priority": req.priority
                }
                for req in delivery_requests
            ]
        }
        
        return {
            "success": True,
            "data": sample_data,
            "graph_info": road_graph.get_graph_info(),
            "message": "Sample scenario created successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating sample scenario: {str(e)}")


@app.post("/optimize", response_model=OptimizationResponse)
async def optimize_delivery_route(request: OptimizationRequest):
    """
    Optimize delivery route for the given restaurant and delivery requests.
    """
    try:
        # Convert API models to internal models
        restaurant = Restaurant(
            restaurant_id=request.restaurant.restaurant_id,
            name=request.restaurant.name,
            node_id=request.restaurant.node_id
        )
        
        delivery_requests = [
            DeliveryRequest(
                customer_id=req.customer_id,
                customer_name=req.customer_name,
                address=req.address,
                node_id=req.node_id,
                priority=req.priority
            )
            for req in request.delivery_requests
        ]
        
        # Get optimizer
        optimizer = get_or_create_optimizer(restaurant)
        
        # Optimize route
        result = optimizer.optimize_delivery_route(delivery_requests, request.algorithm)
        
        # Convert to API response format
        delivery_sequence = [
            {
                "customer_id": delivery.customer_id,
                "customer_name": delivery.customer_name,
                "address": delivery.address,
                "node_id": delivery.node_id,
                "priority": delivery.priority
            }
            for delivery in result.delivery_sequence
        ]
        
        return OptimizationResponse(
            success=True,
            algorithm_used=result.algorithm_used,
            total_distance=result.total_distance,
            total_time=result.total_time,
            total_cost=result.cost_breakdown['total_cost'],
            runtime=result.runtime,
            route=result.route,
            delivery_sequence=delivery_sequence,
            cost_breakdown=result.cost_breakdown,
            message="Route optimized successfully"
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error optimizing route: {str(e)}")


@app.post("/compare", response_model=ComparisonResponse)
async def compare_algorithms(request: OptimizationRequest):
    """
    Compare all available TSP algorithms on the same delivery problem.
    """
    try:
        # Convert API models to internal models
        restaurant = Restaurant(
            restaurant_id=request.restaurant.restaurant_id,
            name=request.restaurant.name,
            node_id=request.restaurant.node_id
        )
        
        delivery_requests = [
            DeliveryRequest(
                customer_id=req.customer_id,
                customer_name=req.customer_name,
                address=req.address,
                node_id=req.node_id,
                priority=req.priority
            )
            for req in request.delivery_requests
        ]
        
        # Get optimizer
        optimizer = get_or_create_optimizer(restaurant)
        
        # Compare algorithms
        results = optimizer.compare_algorithms(delivery_requests)
        
        # Convert to API response format
        api_results = {}
        for algorithm, result in results.items():
            delivery_sequence = [
                {
                    "customer_id": delivery.customer_id,
                    "customer_name": delivery.customer_name,
                    "address": delivery.address,
                    "node_id": delivery.node_id,
                    "priority": delivery.priority
                }
                for delivery in result.delivery_sequence
            ]
            
            api_results[algorithm] = OptimizationResponse(
                success=True,
                algorithm_used=algorithm,
                total_distance=result.total_distance,
                total_time=result.total_time,
                total_cost=result.cost_breakdown['total_cost'],
                runtime=result.runtime,
                route=result.route,
                delivery_sequence=delivery_sequence,
                cost_breakdown=result.cost_breakdown
            )
        
        # Find best algorithm
        best_algorithm = min(results.keys(), key=lambda k: results[k].total_distance)
        
        return ComparisonResponse(
            success=True,
            results=api_results,
            best_algorithm=best_algorithm,
            message="Algorithm comparison completed successfully"
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error comparing algorithms: {str(e)}")


@app.post("/visualize")
async def create_visualizations(request: OptimizationRequest, background_tasks: BackgroundTasks):
    """
    Create and save visualizations for the delivery optimization.
    """
    try:
        # Convert API models to internal models
        restaurant = Restaurant(
            restaurant_id=request.restaurant.restaurant_id,
            name=request.restaurant.name,
            node_id=request.restaurant.node_id
        )
        
        delivery_requests = [
            DeliveryRequest(
                customer_id=req.customer_id,
                customer_name=req.customer_name,
                address=req.address,
                node_id=req.node_id,
                priority=req.priority
            )
            for req in request.delivery_requests
        ]
        
        # Get optimizer
        optimizer = get_or_create_optimizer(restaurant)
        
        # Compare algorithms
        results = optimizer.compare_algorithms(delivery_requests)
        
        # Create visualizations in background
        def create_viz():
            visualizer = PerformanceVisualizer()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_path = f"../results/visualizations_{timestamp}/"
            visualizer.save_all_visualizations(optimizer, results, base_path)
        
        background_tasks.add_task(create_viz)
        
        return {
            "success": True,
            "message": "Visualizations are being created in the background",
            "results_path": f"../results/visualizations_{datetime.now().strftime('%Y%m%d_%H%M%S')}/"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating visualizations: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    }


@app.get("/algorithms")
async def get_available_algorithms():
    """Get list of available TSP algorithms."""
    return {
        "algorithms": [
            {
                "name": "auto",
                "description": "Automatically select best algorithm based on problem size",
                "complexity": "Variable"
            },
            {
                "name": "held-karp",
                "description": "Exact solution using Dynamic Programming (Held-Karp)",
                "complexity": "O(n²2ⁿ) - Use only for small problems (≤15 cities)"
            },
            {
                "name": "nearest-neighbor",
                "description": "Greedy heuristic starting from nearest unvisited city",
                "complexity": "O(n²)"
            },
            {
                "name": "2-opt",
                "description": "Local search improvement using 2-opt swaps",
                "complexity": "O(n²)"
            },
            {
                "name": "christofides",
                "description": "Approximation algorithm with 1.5x optimal guarantee",
                "complexity": "O(n³)"
            }
        ]
    }


if __name__ == "__main__":
    print("Starting Delivery Optimization API...")
    print("API Documentation available at: http://localhost:8000/docs")
    print("Sample scenario available at: http://localhost:8000/sample")
    
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
