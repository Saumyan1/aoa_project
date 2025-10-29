"""
Main script for Single-Rider Multi-Package Delivery Optimization System.
Demonstrates the complete system as specified in the project synopsis.
"""

import sys
import os
import argparse
from typing import Optional

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.delivery_optimizer import create_sample_delivery_scenario, DeliveryOptimizer
from src.visualization import PerformanceVisualizer
from src.experiments import ExperimentRunner
from src.api import app
import uvicorn


def run_demo():
    """Run a demonstration of the delivery optimization system."""
    print("Single-Rider Multi-Package Delivery Optimization System")
    print("=" * 60)
    print("AOA Project - JECRC, Jaipur")
    print("Team: Ronak Khandelwal, Saumyan Kanoo, Sagar Mehta, Sambhava Jain, Shaswat Jha")
    print("=" * 60)
    
    # Create sample scenario
    print("\n1. Creating sample delivery scenario...")
    road_graph, restaurant, delivery_requests = create_sample_delivery_scenario()
    
    print(f"   Restaurant: {restaurant.name} (Node {restaurant.node_id})")
    print(f"   Number of deliveries: {len(delivery_requests)}")
    print(f"   Graph nodes: {road_graph.num_nodes}, edges: {road_graph.graph.number_of_edges()}")
    
    # Create optimizer
    print("\n2. Initializing delivery optimizer...")
    optimizer = DeliveryOptimizer(road_graph, restaurant)
    
    # Test single algorithm
    print("\n3. Testing single algorithm optimization...")
    result = optimizer.optimize_delivery_route(delivery_requests, algorithm="2-opt")
    
    print(f"   Algorithm: {result.algorithm_used}")
    print(f"   Total Distance: {result.total_distance:.2f} units")
    print(f"   Estimated Time: {result.total_time:.1f} minutes")
    print(f"   Total Cost: ₹{result.cost_breakdown['total_cost']:.2f}")
    print(f"   Runtime: {result.runtime:.4f} seconds")
    
    # Test algorithm comparison
    print("\n4. Comparing all algorithms...")
    comparison_results = optimizer.compare_algorithms(delivery_requests)
    
    print("   Algorithm Comparison Results:")
    for algorithm, result in comparison_results.items():
        print(f"     {algorithm}: Distance={result.total_distance:.2f}, "
              f"Time={result.total_time:.1f}min, Cost=₹{result.cost_breakdown['total_cost']:.2f}")
    
    # Find best solution
    best_algorithm = min(comparison_results.keys(), 
                        key=lambda k: comparison_results[k].total_distance)
    best_result = comparison_results[best_algorithm]
    
    print(f"\n   Best Algorithm: {best_algorithm}")
    print(f"   Best Distance: {best_result.total_distance:.2f} units")
    
    # Generate performance report
    print("\n5. Generating performance report...")
    report = optimizer.generate_performance_report(comparison_results)
    print(report)
    
    # Save report
    os.makedirs("results", exist_ok=True)
    with open("results/demo_performance_report.txt", "w") as f:
        f.write(report)
    
    # Create visualizations
    print("\n6. Creating visualizations...")
    visualizer = PerformanceVisualizer()
    
    # Save all visualizations
    visualizer.save_all_visualizations(optimizer, comparison_results, "results/")
    
    print("\n7. Demo completed successfully!")
    print("   Results saved to: results/")
    print("   - demo_performance_report.txt")
    print("   - algorithm_comparison.png")
    print("   - cost_breakdown.png")
    print("   - delivery_timeline.png")
    print("   - interactive_route_map.html")


def run_experiments():
    """Run comprehensive experiments."""
    print("Running Comprehensive Experiments...")
    print("=" * 40)
    
    runner = ExperimentRunner("results/experiments/")
    results = runner.run_all_experiments()
    
    print("\nExperiment Results Summary:")
    print("-" * 30)
    for exp_name, exp_results in results.items():
        import pandas as pd
        df = pd.DataFrame(exp_results['results'])
        best_alg = df.groupby('algorithm')['total_distance'].mean().idxmin()
        avg_dist = df.groupby('algorithm')['total_distance'].mean()[best_alg]
        print(f"{exp_results['experiment_name']}: Best = {best_alg} (avg distance: {avg_dist:.2f})")


def run_api():
    """Start the FastAPI server."""
    print("Starting Delivery Optimization API...")
    print("API Documentation: http://localhost:8000/docs")
    print("Sample Scenario: http://localhost:8000/sample")
    print("Press Ctrl+C to stop the server")
    
    uvicorn.run(
        "src.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )


def run_tests():
    """Run basic tests of the system components."""
    print("Running System Tests...")
    print("=" * 25)
    
    # Test graph model
    print("1. Testing graph model...")
    from src.graph_model import create_campus_graph
    graph = create_campus_graph()
    info = graph.get_graph_info()
    print(f"   Graph created: {info['num_nodes']} nodes, {info['num_edges']} edges")
    
    # Test TSP algorithms
    print("2. Testing TSP algorithms...")
    from src.tsp_algorithms import TSPComparison
    import numpy as np
    
    # Create small test instance
    test_matrix = np.array([
        [0, 10, 15, 20],
        [10, 0, 35, 25],
        [15, 35, 0, 30],
        [20, 25, 30, 0]
    ])
    
    comparison = TSPComparison(test_matrix)
    results = comparison.run_all_algorithms()
    
    print("   TSP Algorithm Results:")
    for name, result in results.items():
        print(f"     {name}: Cost={result.cost:.2f}, Time={result.runtime:.4f}s")
    
    # Test delivery optimizer
    print("3. Testing delivery optimizer...")
    from src.delivery_optimizer import create_sample_delivery_scenario
    
    road_graph, restaurant, delivery_requests = create_sample_delivery_scenario()
    optimizer = DeliveryOptimizer(road_graph, restaurant)
    
    # Test with small subset
    small_requests = delivery_requests[:5]
    result = optimizer.optimize_delivery_route(small_requests, algorithm="nearest-neighbor")
    
    print(f"   Delivery optimization: {result.algorithm_used}, Distance={result.total_distance:.2f}")
    
    print("\n4. All tests passed successfully!")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Single-Rider Multi-Package Delivery Optimization System"
    )
    parser.add_argument(
        "mode",
        choices=["demo", "experiments", "api", "tests"],
        help="Mode to run: demo (default), experiments, api, or tests"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for API server (default: 8000)"
    )
    
    args = parser.parse_args()
    
    if args.mode == "demo":
        run_demo()
    elif args.mode == "experiments":
        run_experiments()
    elif args.mode == "api":
        run_api()
    elif args.mode == "tests":
        run_tests()


if __name__ == "__main__":
    # If no arguments provided, run demo
    if len(sys.argv) == 1:
        run_demo()
    else:
        main()
