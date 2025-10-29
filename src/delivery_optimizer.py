"""
Main delivery optimization system that integrates graph modeling and TSP algorithms.
Implements the Single-Rider Multi-Package Delivery Optimization as specified in the project synopsis.
"""

import numpy as np
import time
import psutil
import os
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
import pandas as pd
from dataclasses import dataclass

from graph_model import RoadGraph, create_campus_graph
from tsp_algorithms import TSPComparison, TSPResult


@dataclass
class DeliveryRequest:
    """Represents a delivery request."""
    customer_id: int
    customer_name: str
    address: str
    node_id: int  # Node in the road graph
    priority: int = 1  # 1=normal, 2=high, 3=urgent


@dataclass
class Restaurant:
    """Represents a restaurant location."""
    restaurant_id: int
    name: str
    node_id: int  # Node in the road graph


@dataclass
class OptimizationResult:
    """Results of delivery optimization."""
    route: List[int]
    total_distance: float
    total_time: float
    algorithm_used: str
    runtime: float
    memory_usage: float
    delivery_sequence: List[DeliveryRequest]
    cost_breakdown: Dict[str, float]


class DeliveryOptimizer:
    """
    Main class for Single-Rider Multi-Package Delivery Optimization.
    """
    
    def __init__(self, road_graph: RoadGraph, restaurant: Restaurant):
        """
        Initialize the delivery optimizer.
        
        Args:
            road_graph: Road network graph
            restaurant: Restaurant location
        """
        self.road_graph = road_graph
        self.restaurant = restaurant
        self.distance_matrix_cache = {}
        
    def optimize_delivery_route(self, delivery_requests: List[DeliveryRequest], 
                              algorithm: str = "auto") -> OptimizationResult:
        """
        Optimize delivery route for multiple packages from a single restaurant.
        
        Args:
            delivery_requests: List of delivery requests
            algorithm: TSP algorithm to use ("auto", "held-karp", "nearest-neighbor", 
                      "2-opt", "christofides")
            
        Returns:
            OptimizationResult with optimized route and metrics
        """
        start_time = time.time()
        start_memory = self._get_memory_usage()
        
        if not delivery_requests:
            raise ValueError("No delivery requests provided")
        
        # Get all nodes involved (restaurant + delivery points)
        all_nodes = [self.restaurant.node_id] + [req.node_id for req in delivery_requests]
        
        # Compute distance matrix
        distance_matrix = self._get_distance_matrix(all_nodes)
        
        # Solve TSP
        tsp_result = self._solve_tsp(distance_matrix, algorithm)
        
        # Map TSP solution back to delivery sequence
        delivery_sequence = self._map_route_to_deliveries(tsp_result.route, delivery_requests)
        
        # Calculate metrics
        total_distance = tsp_result.cost
        total_time = self._estimate_delivery_time(total_distance)
        runtime = time.time() - start_time
        memory_usage = self._get_memory_usage() - start_memory
        
        # Cost breakdown
        cost_breakdown = self._calculate_cost_breakdown(delivery_sequence, total_distance)
        
        return OptimizationResult(
            route=tsp_result.route,
            total_distance=total_distance,
            total_time=total_time,
            algorithm_used=tsp_result.algorithm,
            runtime=runtime,
            memory_usage=memory_usage,
            delivery_sequence=delivery_sequence,
            cost_breakdown=cost_breakdown
        )
    
    def _get_distance_matrix(self, nodes: List[int]) -> np.ndarray:
        """
        Get or compute distance matrix for given nodes.
        
        Args:
            nodes: List of node indices
            
        Returns:
            Distance matrix
        """
        # Create cache key
        cache_key = tuple(sorted(nodes))
        
        if cache_key in self.distance_matrix_cache:
            return self.distance_matrix_cache[cache_key]
        
        # Compute distance matrix
        distance_matrix = self.road_graph.get_distance_matrix(nodes)
        
        # Cache result
        self.distance_matrix_cache[cache_key] = distance_matrix
        
        return distance_matrix
    
    def _solve_tsp(self, distance_matrix: np.ndarray, algorithm: str) -> TSPResult:
        """
        Solve TSP using specified algorithm.
        
        Args:
            distance_matrix: Distance matrix for TSP
            algorithm: Algorithm to use
            
        Returns:
            TSPResult
        """
        comparison = TSPComparison(distance_matrix)
        
        if algorithm == "auto":
            # Use best algorithm based on problem size
            n = len(distance_matrix)
            if n <= 10:
                algorithm = "held-karp"
            elif n <= 20:
                algorithm = "2-opt"
            else:
                algorithm = "christofides"
        
        # Run all algorithms and get the specified one
        results = comparison.run_all_algorithms()
        
        if algorithm in results:
            return results[algorithm]
        else:
            # Fallback to best available
            return comparison.get_best_solution()[1]
    
    def _map_route_to_deliveries(self, route: List[int], 
                                delivery_requests: List[DeliveryRequest]) -> List[DeliveryRequest]:
        """
        Map TSP route indices back to delivery requests.
        
        Args:
            route: TSP route (indices into distance matrix)
            delivery_requests: Original delivery requests
            
        Returns:
            Delivery sequence in route order
        """
        # Create mapping from node_id to delivery request
        node_to_request = {req.node_id: req for req in delivery_requests}
        
        delivery_sequence = []
        for node_idx in route[1:-1]:  # Skip start and end (restaurant)
            # Find corresponding delivery request
            for req in delivery_requests:
                if req.node_id == node_idx:
                    delivery_sequence.append(req)
                    break
        
        return delivery_sequence
    
    def _estimate_delivery_time(self, total_distance: float) -> float:
        """
        Estimate total delivery time based on distance.
        
        Args:
            total_distance: Total distance in graph units
            
        Returns:
            Estimated time in minutes
        """
        # Assume average speed of 20 km/h in city traffic
        # and 1 graph unit = 100 meters
        speed_kmh = 20
        distance_km = total_distance * 0.1  # Convert to km
        time_hours = distance_km / speed_kmh
        return time_hours * 60  # Convert to minutes
    
    def _calculate_cost_breakdown(self, delivery_sequence: List[DeliveryRequest], 
                                total_distance: float) -> Dict[str, float]:
        """
        Calculate cost breakdown for the delivery route.
        
        Args:
            delivery_sequence: Sequence of deliveries
            total_distance: Total distance
            
        Returns:
            Cost breakdown dictionary
        """
        # Base costs (in rupees)
        base_cost_per_km = 5.0
        base_cost_per_delivery = 10.0
        priority_multiplier = {1: 1.0, 2: 1.2, 3: 1.5}
        
        total_cost = 0
        breakdown = {
            "distance_cost": total_distance * base_cost_per_km,
            "delivery_fees": 0,
            "priority_surcharges": 0
        }
        
        for delivery in delivery_sequence:
            delivery_fee = base_cost_per_delivery * priority_multiplier[delivery.priority]
            breakdown["delivery_fees"] += delivery_fee
            
            if delivery.priority > 1:
                surcharge = base_cost_per_delivery * (priority_multiplier[delivery.priority] - 1)
                breakdown["priority_surcharges"] += surcharge
        
        breakdown["total_cost"] = sum(breakdown.values())
        return breakdown
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024
    
    def compare_algorithms(self, delivery_requests: List[DeliveryRequest]) -> Dict[str, OptimizationResult]:
        """
        Compare all TSP algorithms on the same delivery problem.
        
        Args:
            delivery_requests: List of delivery requests
            
        Returns:
            Dictionary mapping algorithm names to OptimizationResult objects
        """
        all_nodes = [self.restaurant.node_id] + [req.node_id for req in delivery_requests]
        distance_matrix = self._get_distance_matrix(all_nodes)
        
        comparison = TSPComparison(distance_matrix)
        tsp_results = comparison.run_all_algorithms()
        
        optimization_results = {}
        for algorithm_name, tsp_result in tsp_results.items():
            delivery_sequence = self._map_route_to_deliveries(tsp_result.route, delivery_requests)
            total_time = self._estimate_delivery_time(tsp_result.cost)
            cost_breakdown = self._calculate_cost_breakdown(delivery_sequence, tsp_result.cost)
            
            optimization_results[algorithm_name] = OptimizationResult(
                route=tsp_result.route,
                total_distance=tsp_result.cost,
                total_time=total_time,
                algorithm_used=algorithm_name,
                runtime=tsp_result.runtime,
                memory_usage=0,  # Will be calculated separately
                delivery_sequence=delivery_sequence,
                cost_breakdown=cost_breakdown
            )
        
        return optimization_results
    
    def visualize_route(self, result: OptimizationResult, 
                       title: str = "Optimized Delivery Route") -> plt.Figure:
        """
        Visualize the optimized delivery route.
        
        Args:
            result: OptimizationResult to visualize
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        # Get all nodes in the route
        route_nodes = result.route
        
        # Create visualization
        fig = self.road_graph.visualize(
            highlight_nodes=route_nodes,
            highlight_path=route_nodes,
            title=title
        )
        
        # Add delivery information
        ax = fig.gca()
        
        # Mark restaurant
        restaurant_pos = self.road_graph.get_node_positions()[self.restaurant.node_id]
        ax.scatter(restaurant_pos[0], restaurant_pos[1], 
                  c='red', s=200, marker='s', label='Restaurant', zorder=5)
        
        # Mark delivery points
        for i, delivery in enumerate(result.delivery_sequence):
            pos = self.road_graph.get_node_positions()[delivery.node_id]
            ax.scatter(pos[0], pos[1], c='blue', s=100, 
                      marker='o', alpha=0.7, zorder=4)
            ax.annotate(f'{i+1}', (pos[0], pos[1]), 
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=8, fontweight='bold')
        
        ax.legend()
        return fig
    
    def generate_performance_report(self, results: Dict[str, OptimizationResult]) -> str:
        """
        Generate a performance comparison report.
        
        Args:
            results: Dictionary of algorithm results
            
        Returns:
            Formatted report string
        """
        report = []
        report.append("="*80)
        report.append("DELIVERY OPTIMIZATION PERFORMANCE REPORT")
        report.append("="*80)
        report.append(f"Restaurant: {self.restaurant.name} (Node {self.restaurant.node_id})")
        report.append(f"Number of deliveries: {len(list(results.values())[0].delivery_sequence)}")
        report.append("")
        
        # Sort by total distance
        sorted_results = sorted(results.items(), key=lambda x: x[1].total_distance)
        
        report.append("ALGORITHM COMPARISON:")
        report.append("-" * 50)
        report.append(f"{'Algorithm':<20} {'Distance':<12} {'Time':<10} {'Runtime':<10} {'Cost':<10}")
        report.append("-" * 50)
        
        for algorithm, result in sorted_results:
            report.append(f"{algorithm:<20} {result.total_distance:<12.2f} "
                         f"{result.total_time:<10.1f} {result.runtime:<10.4f} "
                         f"{result.cost_breakdown['total_cost']:<10.2f}")
        
        report.append("")
        
        # Best solution details
        best_algorithm, best_result = sorted_results[0]
        report.append(f"BEST SOLUTION: {best_algorithm}")
        report.append("-" * 30)
        report.append(f"Total Distance: {best_result.total_distance:.2f} units")
        report.append(f"Estimated Time: {best_result.total_time:.1f} minutes")
        report.append(f"Total Cost: ₹{best_result.cost_breakdown['total_cost']:.2f}")
        report.append(f"Runtime: {best_result.runtime:.4f} seconds")
        report.append("")
        
        report.append("DELIVERY SEQUENCE:")
        report.append("-" * 20)
        for i, delivery in enumerate(best_result.delivery_sequence):
            report.append(f"{i+1}. {delivery.customer_name} - {delivery.address} "
                         f"(Priority: {delivery.priority})")
        
        report.append("")
        report.append("COST BREAKDOWN:")
        report.append("-" * 20)
        for cost_type, amount in best_result.cost_breakdown.items():
            if cost_type != "total_cost":
                report.append(f"{cost_type.replace('_', ' ').title()}: ₹{amount:.2f}")
        report.append(f"Total Cost: ₹{best_result.cost_breakdown['total_cost']:.2f}")
        
        return "\n".join(report)


def create_sample_delivery_scenario() -> Tuple[RoadGraph, Restaurant, List[DeliveryRequest]]:
    """
    Create a sample delivery scenario for testing.
    
    Returns:
        Tuple of (road_graph, restaurant, delivery_requests)
    """
    # Create campus graph
    road_graph = create_campus_graph()
    
    # Create restaurant (at main gate)
    restaurant = Restaurant(
        restaurant_id=1,
        name="Campus Food Court",
        node_id=0  # Main gate
    )
    
    # Create sample delivery requests
    delivery_requests = [
        DeliveryRequest(1, "John Doe", "Hostel A", 3, priority=1),
        DeliveryRequest(2, "Jane Smith", "Hostel B", 4, priority=2),
        DeliveryRequest(3, "Bob Johnson", "Academic Block A", 5, priority=1),
        DeliveryRequest(4, "Alice Brown", "Library", 1, priority=1),
        DeliveryRequest(5, "Charlie Wilson", "Sports Complex", 7, priority=3),
        DeliveryRequest(6, "Diana Lee", "Academic Block B", 6, priority=2),
        DeliveryRequest(7, "Eve Davis", "Parking Area", 8, priority=1),
        DeliveryRequest(8, "Frank Miller", "Admin Block", 9, priority=1)
    ]
    
    return road_graph, restaurant, delivery_requests


if __name__ == "__main__":
    # Test the delivery optimizer
    print("Testing Delivery Optimizer...")
    
    # Create sample scenario
    road_graph, restaurant, delivery_requests = create_sample_delivery_scenario()
    
    # Create optimizer
    optimizer = DeliveryOptimizer(road_graph, restaurant)
    
    # Test single algorithm
    print("\nTesting single algorithm optimization...")
    result = optimizer.optimize_delivery_route(delivery_requests, algorithm="2-opt")
    
    print(f"Algorithm: {result.algorithm_used}")
    print(f"Total Distance: {result.total_distance:.2f}")
    print(f"Estimated Time: {result.total_time:.1f} minutes")
    print(f"Runtime: {result.runtime:.4f} seconds")
    print(f"Total Cost: ₹{result.cost_breakdown['total_cost']:.2f}")
    
    # Test algorithm comparison
    print("\nTesting algorithm comparison...")
    comparison_results = optimizer.compare_algorithms(delivery_requests)
    
    # Generate and print report
    report = optimizer.generate_performance_report(comparison_results)
    print(report)
    
    # Save report
    with open("../results/performance_report.txt", "w") as f:
        f.write(report)
    
    # Visualize best route
    best_algorithm = min(comparison_results.keys(), 
                        key=lambda k: comparison_results[k].total_distance)
    best_result = comparison_results[best_algorithm]
    
    fig = optimizer.visualize_route(best_result, 
                                   f"Best Route - {best_algorithm}")
    fig.savefig("../results/best_route.png", dpi=300, bbox_inches='tight')
    fig.show()
    
    print(f"\nResults saved to ../results/")
    print(f"Best algorithm: {best_algorithm}")
    print(f"Best route visualization saved as best_route.png")
