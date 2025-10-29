"""
Experiment runner for testing delivery optimization with different parameters.
Implements experiments with different graph densities and delivery counts as specified in the project synopsis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import random
from typing import List, Dict, Tuple, Any
import json
import os
from datetime import datetime

from graph_model import RoadGraph
from delivery_optimizer import DeliveryOptimizer, DeliveryRequest, Restaurant
from visualization import PerformanceVisualizer


class ExperimentRunner:
    """
    Runs experiments to evaluate TSP algorithms under different conditions.
    """
    
    def __init__(self, results_dir: str = "../results/experiments/"):
        """
        Initialize experiment runner.
        
        Args:
            results_dir: Directory to save experiment results
        """
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        
        # Set random seed for reproducibility
        np.random.seed(42)
        random.seed(42)
    
    def experiment_graph_density(self, num_nodes: int = 50, 
                               delivery_counts: List[int] = [5, 10, 15, 20],
                               densities: List[float] = [0.2, 0.3, 0.4, 0.5]) -> Dict[str, Any]:
        """
        Experiment 1: Test algorithms with different graph densities.
        
        Args:
            num_nodes: Number of nodes in the graph
            delivery_counts: List of delivery counts to test
            densities: List of graph densities to test
            
        Returns:
            Dictionary containing experiment results
        """
        print("Running Experiment 1: Graph Density Analysis")
        print("=" * 50)
        
        results = {
            "experiment_name": "Graph Density Analysis",
            "parameters": {
                "num_nodes": num_nodes,
                "delivery_counts": delivery_counts,
                "densities": densities
            },
            "results": []
        }
        
        for density in densities:
            print(f"\nTesting density: {density}")
            
            # Create graph with specified density
            road_graph = RoadGraph(num_nodes=num_nodes, density=density)
            
            # Create restaurant at node 0
            restaurant = Restaurant(1, f"Restaurant_Density_{density}", 0)
            
            for delivery_count in delivery_counts:
                print(f"  Delivery count: {delivery_count}")
                
                # Create delivery requests
                delivery_requests = self._create_random_deliveries(
                    delivery_count, num_nodes, restaurant.node_id
                )
                
                # Create optimizer
                optimizer = DeliveryOptimizer(road_graph, restaurant)
                
                # Compare algorithms
                try:
                    algorithm_results = optimizer.compare_algorithms(delivery_requests)
                    
                    # Store results
                    for algorithm, result in algorithm_results.items():
                        results["results"].append({
                            "density": density,
                            "delivery_count": delivery_count,
                            "algorithm": algorithm,
                            "total_distance": result.total_distance,
                            "total_time": result.total_time,
                            "runtime": result.runtime,
                            "total_cost": result.cost_breakdown['total_cost']
                        })
                        
                except Exception as e:
                    print(f"    Error with {delivery_count} deliveries: {e}")
                    continue
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"{self.results_dir}density_experiment_{timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nDensity experiment results saved to: {results_file}")
        return results
    
    def experiment_delivery_count_scalability(self, num_nodes: int = 100,
                                            delivery_counts: List[int] = [5, 10, 15, 20, 25, 30],
                                            density: float = 0.3) -> Dict[str, Any]:
        """
        Experiment 2: Test scalability with increasing delivery counts.
        
        Args:
            num_nodes: Number of nodes in the graph
            delivery_counts: List of delivery counts to test
            density: Graph density to use
            
        Returns:
            Dictionary containing experiment results
        """
        print("Running Experiment 2: Delivery Count Scalability")
        print("=" * 50)
        
        results = {
            "experiment_name": "Delivery Count Scalability",
            "parameters": {
                "num_nodes": num_nodes,
                "delivery_counts": delivery_counts,
                "density": density
            },
            "results": []
        }
        
        # Create graph
        road_graph = RoadGraph(num_nodes=num_nodes, density=density)
        restaurant = Restaurant(1, "Scalability_Restaurant", 0)
        
        for delivery_count in delivery_counts:
            print(f"Testing {delivery_count} deliveries...")
            
            # Create delivery requests
            delivery_requests = self._create_random_deliveries(
                delivery_count, num_nodes, restaurant.node_id
            )
            
            # Create optimizer
            optimizer = DeliveryOptimizer(road_graph, restaurant)
            
            # Compare algorithms
            try:
                algorithm_results = optimizer.compare_algorithms(delivery_requests)
                
                # Store results
                for algorithm, result in algorithm_results.items():
                    results["results"].append({
                        "delivery_count": delivery_count,
                        "algorithm": algorithm,
                        "total_distance": result.total_distance,
                        "total_time": result.total_time,
                        "runtime": result.runtime,
                        "total_cost": result.cost_breakdown['total_cost']
                    })
                    
            except Exception as e:
                print(f"  Error with {delivery_count} deliveries: {e}")
                continue
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"{self.results_dir}scalability_experiment_{timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nScalability experiment results saved to: {results_file}")
        return results
    
    def experiment_algorithm_comparison(self, num_nodes: int = 50,
                                      delivery_count: int = 15,
                                      density: float = 0.3,
                                      num_trials: int = 10) -> Dict[str, Any]:
        """
        Experiment 3: Statistical comparison of algorithms with multiple trials.
        
        Args:
            num_nodes: Number of nodes in the graph
            delivery_count: Number of deliveries
            density: Graph density
            num_trials: Number of trials to run
            
        Returns:
            Dictionary containing experiment results
        """
        print("Running Experiment 3: Algorithm Statistical Comparison")
        print("=" * 50)
        
        results = {
            "experiment_name": "Algorithm Statistical Comparison",
            "parameters": {
                "num_nodes": num_nodes,
                "delivery_count": delivery_count,
                "density": density,
                "num_trials": num_trials
            },
            "results": []
        }
        
        for trial in range(num_trials):
            print(f"Trial {trial + 1}/{num_trials}")
            
            # Create new graph for each trial
            road_graph = RoadGraph(num_nodes=num_nodes, density=density)
            restaurant = Restaurant(1, f"Trial_{trial}_Restaurant", 0)
            
            # Create delivery requests
            delivery_requests = self._create_random_deliveries(
                delivery_count, num_nodes, restaurant.node_id
            )
            
            # Create optimizer
            optimizer = DeliveryOptimizer(road_graph, restaurant)
            
            # Compare algorithms
            try:
                algorithm_results = optimizer.compare_algorithms(delivery_requests)
                
                # Store results
                for algorithm, result in algorithm_results.items():
                    results["results"].append({
                        "trial": trial + 1,
                        "algorithm": algorithm,
                        "total_distance": result.total_distance,
                        "total_time": result.total_time,
                        "runtime": result.runtime,
                        "total_cost": result.cost_breakdown['total_cost']
                    })
                    
            except Exception as e:
                print(f"  Error in trial {trial + 1}: {e}")
                continue
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"{self.results_dir}statistical_experiment_{timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nStatistical experiment results saved to: {results_file}")
        return results
    
    def _create_random_deliveries(self, count: int, num_nodes: int, 
                                restaurant_node: int) -> List[DeliveryRequest]:
        """
        Create random delivery requests.
        
        Args:
            count: Number of deliveries to create
            num_nodes: Total number of nodes in graph
            restaurant_node: Restaurant node (to avoid)
            
        Returns:
            List of DeliveryRequest objects
        """
        # Get available nodes (excluding restaurant)
        available_nodes = [i for i in range(num_nodes) if i != restaurant_node]
        
        # Randomly select delivery nodes
        delivery_nodes = random.sample(available_nodes, min(count, len(available_nodes)))
        
        # Create delivery requests
        deliveries = []
        for i, node_id in enumerate(delivery_nodes):
            delivery = DeliveryRequest(
                customer_id=i + 1,
                customer_name=f"Customer_{i + 1}",
                address=f"Address_{node_id}",
                node_id=node_id,
                priority=random.choice([1, 1, 1, 2, 3])  # Weighted towards normal priority
            )
            deliveries.append(delivery)
        
        return deliveries
    
    def analyze_results(self, results: Dict[str, Any]) -> pd.DataFrame:
        """
        Analyze experiment results and create summary statistics.
        
        Args:
            results: Experiment results dictionary
            
        Returns:
            DataFrame with analysis results
        """
        df = pd.DataFrame(results["results"])
        
        # Calculate summary statistics
        summary = df.groupby('algorithm').agg({
            'total_distance': ['mean', 'std', 'min', 'max'],
            'runtime': ['mean', 'std', 'min', 'max'],
            'total_cost': ['mean', 'std', 'min', 'max']
        }).round(4)
        
        return summary
    
    def create_experiment_visualizations(self, results: Dict[str, Any], 
                                       experiment_name: str):
        """
        Create visualizations for experiment results.
        
        Args:
            results: Experiment results dictionary
            experiment_name: Name of the experiment
        """
        df = pd.DataFrame(results["results"])
        
        # Create visualizations based on experiment type
        if "density" in df.columns:
            self._plot_density_results(df, experiment_name)
        elif "delivery_count" in df.columns and len(df['delivery_count'].unique()) > 1:
            self._plot_scalability_results(df, experiment_name)
        else:
            self._plot_statistical_results(df, experiment_name)
    
    def _plot_density_results(self, df: pd.DataFrame, experiment_name: str):
        """Plot results for density experiment."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Distance vs Density
        for algorithm in df['algorithm'].unique():
            alg_data = df[df['algorithm'] == algorithm]
            axes[0, 0].plot(alg_data['density'], alg_data['total_distance'], 
                           marker='o', label=algorithm, linewidth=2)
        axes[0, 0].set_xlabel('Graph Density')
        axes[0, 0].set_ylabel('Total Distance')
        axes[0, 0].set_title('Distance vs Graph Density')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Runtime vs Density
        for algorithm in df['algorithm'].unique():
            alg_data = df[df['algorithm'] == algorithm]
            axes[0, 1].plot(alg_data['density'], alg_data['runtime'], 
                           marker='s', label=algorithm, linewidth=2)
        axes[0, 1].set_xlabel('Graph Density')
        axes[0, 1].set_ylabel('Runtime (seconds)')
        axes[0, 1].set_title('Runtime vs Graph Density')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Cost vs Density
        for algorithm in df['algorithm'].unique():
            alg_data = df[df['algorithm'] == algorithm]
            axes[1, 0].plot(alg_data['density'], alg_data['total_cost'], 
                           marker='^', label=algorithm, linewidth=2)
        axes[1, 0].set_xlabel('Graph Density')
        axes[1, 0].set_ylabel('Total Cost (₹)')
        axes[1, 0].set_title('Cost vs Graph Density')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Algorithm comparison box plot
        df.boxplot(column='total_distance', by='algorithm', ax=axes[1, 1])
        axes[1, 1].set_title('Distance Distribution by Algorithm')
        axes[1, 1].set_xlabel('Algorithm')
        axes[1, 1].set_ylabel('Total Distance')
        
        plt.suptitle(f'{experiment_name} - Results Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_file = f"{self.results_dir}{experiment_name.lower().replace(' ', '_')}_{timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Visualization saved to: {plot_file}")
    
    def _plot_scalability_results(self, df: pd.DataFrame, experiment_name: str):
        """Plot results for scalability experiment."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Distance vs Delivery Count
        for algorithm in df['algorithm'].unique():
            alg_data = df[df['algorithm'] == algorithm]
            axes[0].plot(alg_data['delivery_count'], alg_data['total_distance'], 
                        marker='o', label=algorithm, linewidth=2, markersize=6)
        axes[0].set_xlabel('Number of Deliveries')
        axes[0].set_ylabel('Total Distance')
        axes[0].set_title('Distance vs Delivery Count')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Runtime vs Delivery Count (log scale)
        for algorithm in df['algorithm'].unique():
            alg_data = df[df['algorithm'] == algorithm]
            axes[1].plot(alg_data['delivery_count'], alg_data['runtime'], 
                        marker='s', label=algorithm, linewidth=2, markersize=6)
        axes[1].set_xlabel('Number of Deliveries')
        axes[1].set_ylabel('Runtime (seconds)')
        axes[1].set_title('Runtime vs Delivery Count')
        axes[1].set_yscale('log')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Cost vs Delivery Count
        for algorithm in df['algorithm'].unique():
            alg_data = df[df['algorithm'] == algorithm]
            axes[2].plot(alg_data['delivery_count'], alg_data['total_cost'], 
                        marker='^', label=algorithm, linewidth=2, markersize=6)
        axes[2].set_xlabel('Number of Deliveries')
        axes[2].set_ylabel('Total Cost (₹)')
        axes[2].set_title('Cost vs Delivery Count')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.suptitle(f'{experiment_name} - Scalability Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_file = f"{self.results_dir}{experiment_name.lower().replace(' ', '_')}_{timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Visualization saved to: {plot_file}")
    
    def _plot_statistical_results(self, df: pd.DataFrame, experiment_name: str):
        """Plot results for statistical experiment."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Box plots for each metric
        metrics = ['total_distance', 'runtime', 'total_cost']
        titles = ['Total Distance', 'Runtime (seconds)', 'Total Cost (₹)']
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[i//2, i%2]
            df.boxplot(column=metric, by='algorithm', ax=ax)
            ax.set_title(f'{title} Distribution by Algorithm')
            ax.set_xlabel('Algorithm')
            ax.set_ylabel(title)
        
        # Performance comparison bar chart
        summary = df.groupby('algorithm')['total_distance'].mean().sort_values()
        axes[1, 1].bar(summary.index, summary.values)
        axes[1, 1].set_title('Average Distance by Algorithm')
        axes[1, 1].set_ylabel('Average Total Distance')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.suptitle(f'{experiment_name} - Statistical Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_file = f"{self.results_dir}{experiment_name.lower().replace(' ', '_')}_{timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Visualization saved to: {plot_file}")
    
    def run_all_experiments(self):
        """Run all experiments and generate comprehensive report."""
        print("Starting Comprehensive Experiment Suite")
        print("=" * 60)
        
        all_results = {}
        
        # Experiment 1: Graph Density
        print("\n1. Running Graph Density Experiment...")
        density_results = self.experiment_graph_density()
        all_results['density'] = density_results
        self.create_experiment_visualizations(density_results, "Graph Density Analysis")
        
        # Experiment 2: Scalability
        print("\n2. Running Scalability Experiment...")
        scalability_results = self.experiment_delivery_count_scalability()
        all_results['scalability'] = scalability_results
        self.create_experiment_visualizations(scalability_results, "Delivery Count Scalability")
        
        # Experiment 3: Statistical Comparison
        print("\n3. Running Statistical Comparison Experiment...")
        statistical_results = self.experiment_algorithm_comparison()
        all_results['statistical'] = statistical_results
        self.create_experiment_visualizations(statistical_results, "Algorithm Statistical Comparison")
        
        # Generate comprehensive report
        self._generate_comprehensive_report(all_results)
        
        print("\n" + "=" * 60)
        print("All experiments completed successfully!")
        print(f"Results saved to: {self.results_dir}")
        
        return all_results
    
    def _generate_comprehensive_report(self, all_results: Dict[str, Any]):
        """Generate a comprehensive report of all experiments."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = f"{self.results_dir}comprehensive_report_{timestamp}.txt"
        
        with open(report_file, 'w') as f:
            f.write("COMPREHENSIVE EXPERIMENT REPORT\n")
            f.write("=" * 50 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            for exp_name, results in all_results.items():
                f.write(f"\n{results['experiment_name'].upper()}\n")
                f.write("-" * 30 + "\n")
                
                # Summary statistics
                df = pd.DataFrame(results['results'])
                summary = self.analyze_results(results)
                
                f.write("Summary Statistics:\n")
                f.write(str(summary))
                f.write("\n\n")
                
                # Best algorithm
                best_alg = df.groupby('algorithm')['total_distance'].mean().idxmin()
                f.write(f"Best Algorithm (by average distance): {best_alg}\n")
                f.write(f"Average distance: {df.groupby('algorithm')['total_distance'].mean()[best_alg]:.2f}\n\n")
        
        print(f"Comprehensive report saved to: {report_file}")


if __name__ == "__main__":
    # Run experiments
    print("Single-Rider Multi-Package Delivery Optimization - Experiments")
    print("=" * 70)
    
    # Create experiment runner
    runner = ExperimentRunner()
    
    # Run all experiments
    results = runner.run_all_experiments()
    
    print("\nExperiment Summary:")
    print("-" * 20)
    for exp_name, exp_results in results.items():
        df = pd.DataFrame(exp_results['results'])
        best_alg = df.groupby('algorithm')['total_distance'].mean().idxmin()
        avg_dist = df.groupby('algorithm')['total_distance'].mean()[best_alg]
        print(f"{exp_results['experiment_name']}: Best = {best_alg} (avg distance: {avg_dist:.2f})")
    
    print(f"\nAll results and visualizations saved to: {runner.results_dir}")
