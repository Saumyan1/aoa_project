"""
Visualization module for delivery optimization results.
Creates performance charts and route visualizations as specified in the project synopsis.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from delivery_optimizer import OptimizationResult, DeliveryOptimizer


class PerformanceVisualizer:
    """
    Creates performance charts and visualizations for delivery optimization.
    """
    
    def __init__(self, style: str = "default"):
        """
        Initialize visualizer with specified style.
        
        Args:
            style: Matplotlib style to use
        """
        plt.style.use(style)
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                      '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    def plot_algorithm_comparison(self, results: Dict[str, OptimizationResult], 
                                save_path: Optional[str] = None) -> plt.Figure:
        """
        Create comparison chart of different TSP algorithms.
        
        Args:
            results: Dictionary mapping algorithm names to OptimizationResult objects
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        algorithms = list(results.keys())
        distances = [result.total_distance for result in results.values()]
        runtimes = [result.runtime for result in results.values()]
        costs = [result.cost_breakdown['total_cost'] for result in results.values()]
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Distance comparison
        bars1 = ax1.bar(algorithms, distances, color=self.colors[:len(algorithms)])
        ax1.set_title('Total Distance Comparison', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Distance (units)')
        ax1.tick_params(axis='x', rotation=45)
        self._add_value_labels(ax1, bars1, distances)
        
        # Runtime comparison
        bars2 = ax2.bar(algorithms, runtimes, color=self.colors[:len(algorithms)])
        ax2.set_title('Runtime Comparison', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Runtime (seconds)')
        ax2.tick_params(axis='x', rotation=45)
        self._add_value_labels(ax2, bars2, runtimes, format_str='{:.4f}')
        
        # Cost comparison
        bars3 = ax3.bar(algorithms, costs, color=self.colors[:len(algorithms)])
        ax3.set_title('Total Cost Comparison', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Cost (₹)')
        ax3.tick_params(axis='x', rotation=45)
        self._add_value_labels(ax3, bars3, costs, format_str='₹{:.2f}')
        
        # Performance score (normalized)
        # Lower distance, runtime, and cost are better
        normalized_distances = np.array(distances) / max(distances)
        normalized_runtimes = np.array(runtimes) / max(runtimes)
        normalized_costs = np.array(costs) / max(costs)
        
        # Performance score = average of normalized metrics (lower is better)
        performance_scores = (normalized_distances + normalized_runtimes + normalized_costs) / 3
        
        bars4 = ax4.bar(algorithms, performance_scores, color=self.colors[:len(algorithms)])
        ax4.set_title('Overall Performance Score', fontsize=14, fontweight='bold')
        ax4.set_ylabel('Performance Score (lower is better)')
        ax4.tick_params(axis='x', rotation=45)
        self._add_value_labels(ax4, bars4, performance_scores, format_str='{:.3f}')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_scalability_analysis(self, scalability_data: Dict[str, List[Tuple[int, float, float]]], 
                                 save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot scalability analysis showing how algorithms perform with increasing problem size.
        
        Args:
            scalability_data: Dictionary mapping algorithm names to lists of (size, distance, runtime) tuples
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        for i, (algorithm, data) in enumerate(scalability_data.items()):
            sizes, distances, runtimes = zip(*data)
            
            # Distance vs problem size
            ax1.plot(sizes, distances, marker='o', label=algorithm, 
                    color=self.colors[i % len(self.colors)], linewidth=2, markersize=6)
            
            # Runtime vs problem size
            ax2.plot(sizes, runtimes, marker='s', label=algorithm, 
                    color=self.colors[i % len(self.colors)], linewidth=2, markersize=6)
        
        ax1.set_xlabel('Number of Delivery Points')
        ax1.set_ylabel('Total Distance (units)')
        ax1.set_title('Distance vs Problem Size', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.set_xlabel('Number of Delivery Points')
        ax2.set_ylabel('Runtime (seconds)')
        ax2.set_title('Runtime vs Problem Size', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale('log')  # Log scale for runtime
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_cost_breakdown(self, result: OptimizationResult, 
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        Create pie chart showing cost breakdown.
        
        Args:
            result: OptimizationResult to analyze
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        cost_breakdown = result.cost_breakdown
        total_cost = cost_breakdown['total_cost']
        
        # Prepare data for pie chart
        labels = []
        sizes = []
        colors = []
        
        for cost_type, amount in cost_breakdown.items():
            if cost_type != 'total_cost' and amount > 0:
                labels.append(cost_type.replace('_', ' ').title())
                sizes.append(amount)
                colors.append(self.colors[len(labels) - 1])
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                                         startangle=90, textprops={'fontsize': 12})
        
        # Enhance text
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        ax.set_title(f'Cost Breakdown - {result.algorithm_used}\nTotal Cost: ₹{total_cost:.2f}', 
                    fontsize=16, fontweight='bold')
        
        # Add legend with actual values
        legend_labels = [f'{label}: ₹{size:.2f}' for label, size in zip(labels, sizes)]
        ax.legend(wedges, legend_labels, title="Cost Components", 
                 loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_delivery_sequence(self, result: OptimizationResult, 
                              save_path: Optional[str] = None) -> plt.Figure:
        """
        Create timeline visualization of delivery sequence.
        
        Args:
            result: OptimizationResult to visualize
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        deliveries = result.delivery_sequence
        
        # Calculate cumulative time
        cumulative_time = [0]
        for i in range(len(deliveries)):
            # Estimate time to next delivery (simplified)
            time_to_next = 5  # 5 minutes per delivery
            cumulative_time.append(cumulative_time[-1] + time_to_next)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create timeline
        y_positions = range(len(deliveries))
        
        for i, (delivery, time) in enumerate(zip(deliveries, cumulative_time[1:])):
            # Color based on priority
            color = self.colors[delivery.priority - 1] if delivery.priority <= 3 else self.colors[0]
            
            # Create bar
            ax.barh(i, time, left=cumulative_time[i], height=0.6, 
                   color=color, alpha=0.7, edgecolor='black', linewidth=1)
            
            # Add delivery info
            ax.text(cumulative_time[i] + time/2, i, 
                   f'{delivery.customer_name}\n{delivery.address}\nPriority: {delivery.priority}',
                   ha='center', va='center', fontsize=9, fontweight='bold')
        
        ax.set_yticks(y_positions)
        ax.set_yticklabels([f'Delivery {i+1}' for i in range(len(deliveries))])
        ax.set_xlabel('Time (minutes)')
        ax.set_title(f'Delivery Sequence Timeline - {result.algorithm_used}', 
                    fontsize=14, fontweight='bold')
        
        # Add priority legend
        priority_colors = [self.colors[i] for i in range(3)]
        priority_labels = ['Normal', 'High', 'Urgent']
        legend_elements = [plt.Rectangle((0,0),1,1, facecolor=color, alpha=0.7, 
                                       label=label) for color, label in zip(priority_colors, priority_labels)]
        ax.legend(handles=legend_elements, title="Priority Levels", loc='upper right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_interactive_route_map(self, optimizer: DeliveryOptimizer, 
                                   result: OptimizationResult) -> go.Figure:
        """
        Create interactive route map using Plotly.
        
        Args:
            optimizer: DeliveryOptimizer instance
            result: OptimizationResult to visualize
            
        Returns:
            Plotly figure
        """
        # Get node positions
        node_positions = optimizer.road_graph.get_node_positions()
        
        # Prepare data
        route_nodes = result.route
        x_coords = [node_positions[node][0] for node in route_nodes]
        y_coords = [node_positions[node][1] for node in route_nodes]
        
        # Create figure
        fig = go.Figure()
        
        # Add route line
        fig.add_trace(go.Scatter(
            x=x_coords, y=y_coords,
            mode='lines+markers',
            name='Route',
            line=dict(color='red', width=3),
            marker=dict(size=8, color='red'),
            hovertemplate='Node: %{text}<br>Position: (%{x:.1f}, %{y:.1f})<extra></extra>',
            text=[f'Node {node}' for node in route_nodes]
        ))
        
        # Add restaurant marker
        restaurant_pos = node_positions[optimizer.restaurant.node_id]
        fig.add_trace(go.Scatter(
            x=[restaurant_pos[0]], y=[restaurant_pos[1]],
            mode='markers',
            name='Restaurant',
            marker=dict(size=15, color='green', symbol='square'),
            hovertemplate=f'Restaurant: {optimizer.restaurant.name}<br>Position: ({restaurant_pos[0]:.1f}, {restaurant_pos[1]:.1f})<extra></extra>'
        ))
        
        # Add delivery points
        delivery_x = []
        delivery_y = []
        delivery_text = []
        
        for i, delivery in enumerate(result.delivery_sequence):
            pos = node_positions[delivery.node_id]
            delivery_x.append(pos[0])
            delivery_y.append(pos[1])
            delivery_text.append(f'Delivery {i+1}: {delivery.customer_name}<br>Address: {delivery.address}<br>Priority: {delivery.priority}')
        
        fig.add_trace(go.Scatter(
            x=delivery_x, y=delivery_y,
            mode='markers',
            name='Delivery Points',
            marker=dict(size=10, color='blue', symbol='circle'),
            hovertemplate='%{text}<extra></extra>',
            text=delivery_text
        ))
        
        # Update layout
        fig.update_layout(
            title=f'Interactive Delivery Route - {result.algorithm_used}<br>Total Distance: {result.total_distance:.2f} units',
            xaxis_title='X Coordinate',
            yaxis_title='Y Coordinate',
            hovermode='closest',
            showlegend=True,
            width=800,
            height=600
        )
        
        return fig
    
    def _add_value_labels(self, ax, bars, values, format_str='{:.2f}'):
        """Add value labels on top of bars."""
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                   format_str.format(value), ha='center', va='bottom', fontweight='bold')
    
    def save_all_visualizations(self, optimizer: DeliveryOptimizer, 
                              results: Dict[str, OptimizationResult],
                              base_path: str = "../results/"):
        """
        Save all visualizations to files.
        
        Args:
            optimizer: DeliveryOptimizer instance
            results: Dictionary of algorithm results
            base_path: Base directory to save files
        """
        import os
        os.makedirs(base_path, exist_ok=True)
        
        # Algorithm comparison
        fig1 = self.plot_algorithm_comparison(results)
        fig1.savefig(f"{base_path}algorithm_comparison.png", dpi=300, bbox_inches='tight')
        plt.close(fig1)
        
        # Cost breakdown for best solution
        best_algorithm = min(results.keys(), key=lambda k: results[k].total_distance)
        best_result = results[best_algorithm]
        
        fig2 = self.plot_cost_breakdown(best_result)
        fig2.savefig(f"{base_path}cost_breakdown.png", dpi=300, bbox_inches='tight')
        plt.close(fig2)
        
        # Delivery sequence timeline
        fig3 = self.plot_delivery_sequence(best_result)
        fig3.savefig(f"{base_path}delivery_timeline.png", dpi=300, bbox_inches='tight')
        plt.close(fig3)
        
        # Interactive route map
        fig4 = self.create_interactive_route_map(optimizer, best_result)
        fig4.write_html(f"{base_path}interactive_route_map.html")
        
        print(f"All visualizations saved to {base_path}")


if __name__ == "__main__":
    # Test visualization module
    from delivery_optimizer import create_sample_delivery_scenario
    
    print("Testing Visualization Module...")
    
    # Create sample data
    road_graph, restaurant, delivery_requests = create_sample_delivery_scenario()
    optimizer = DeliveryOptimizer(road_graph, restaurant)
    results = optimizer.compare_algorithms(delivery_requests)
    
    # Create visualizer
    visualizer = PerformanceVisualizer()
    
    # Test all visualizations
    print("Creating algorithm comparison chart...")
    fig1 = visualizer.plot_algorithm_comparison(results)
    fig1.show()
    
    print("Creating cost breakdown chart...")
    best_algorithm = min(results.keys(), key=lambda k: results[k].total_distance)
    best_result = results[best_algorithm]
    fig2 = visualizer.plot_cost_breakdown(best_result)
    fig2.show()
    
    print("Creating delivery sequence timeline...")
    fig3 = visualizer.plot_delivery_sequence(best_result)
    fig3.show()
    
    print("Creating interactive route map...")
    fig4 = visualizer.create_interactive_route_map(optimizer, best_result)
    fig4.show()
    
    print("Saving all visualizations...")
    visualizer.save_all_visualizations(optimizer, results)
    
    print("Visualization tests completed!")
