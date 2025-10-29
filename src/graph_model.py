"""
Graph modeling module for road network representation.
Implements weighted graph with nodes as intersections/locations and edges as roads.
"""

import numpy as np
import random
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from collections import defaultdict
import heapq


class RoadGraph:
    """
    Represents a road network as a weighted graph for delivery optimization.
    """
    
    def __init__(self, num_nodes: int = 100, density: float = 0.3):
        """
        Initialize a road graph with specified number of nodes and density.
        
        Args:
            num_nodes: Number of nodes (intersections/locations)
            density: Edge density (probability of edge existence between nodes)
        """
        self.num_nodes = num_nodes
        self.density = density
        self.graph = defaultdict(dict)  # adjacency list representation
        self.node_positions = {}
        self._generate_graph()
    
    def _generate_graph(self):
        """Generate a random road graph with realistic properties."""
        # Add nodes with positions
        for i in range(self.num_nodes):
            self.node_positions[i] = (random.uniform(0, 100), random.uniform(0, 100))
        
        # Add edges with weights (travel time/distance)
        for i in range(self.num_nodes):
            for j in range(i + 1, self.num_nodes):
                if random.random() < self.density:
                    # Calculate Euclidean distance as base weight
                    pos_i = self.node_positions[i]
                    pos_j = self.node_positions[j]
                    distance = np.sqrt((pos_i[0] - pos_j[0])**2 + (pos_i[1] - pos_j[1])**2)
                    
                    # Add some randomness to simulate real road conditions
                    weight = distance * random.uniform(0.8, 1.2)
                    self.graph[i][j] = weight
                    self.graph[j][i] = weight  # undirected graph
    
    def get_shortest_paths(self, source: int) -> Dict[int, Tuple[List[int], float]]:
        """
        Compute shortest paths from source to all other nodes using Dijkstra's algorithm.
        
        Args:
            source: Source node index
            
        Returns:
            Dictionary mapping target nodes to (path, distance) tuples
        """
        # Dijkstra's algorithm implementation
        distances = {node: float('inf') for node in range(self.num_nodes)}
        previous = {node: None for node in range(self.num_nodes)}
        distances[source] = 0
        
        # Priority queue: (distance, node)
        pq = [(0, source)]
        visited = set()
        
        while pq:
            current_dist, current_node = heapq.heappop(pq)
            
            if current_node in visited:
                continue
                
            visited.add(current_node)
            
            # Check all neighbors
            for neighbor, weight in self.graph[current_node].items():
                if neighbor in visited:
                    continue
                    
                new_dist = current_dist + weight
                if new_dist < distances[neighbor]:
                    distances[neighbor] = new_dist
                    previous[neighbor] = current_node
                    heapq.heappush(pq, (new_dist, neighbor))
        
        # Reconstruct paths
        result = {}
        for target in range(self.num_nodes):
            if distances[target] != float('inf'):
                path = []
                current = target
                while current is not None:
                    path.append(current)
                    current = previous[current]
                path.reverse()
                result[target] = (path, distances[target])
        
        return result
    
    def get_distance_matrix(self, nodes: List[int]) -> np.ndarray:
        """
        Compute pairwise distances between specified nodes.
        
        Args:
            nodes: List of node indices
            
        Returns:
            Distance matrix where entry (i,j) is distance from nodes[i] to nodes[j]
        """
        n = len(nodes)
        distance_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    # Get shortest path distance between nodes[i] and nodes[j]
                    shortest_paths = self.get_shortest_paths(nodes[i])
                    if nodes[j] in shortest_paths:
                        distance_matrix[i][j] = shortest_paths[nodes[j]][1]
                    else:
                        distance_matrix[i][j] = float('inf')
        
        return distance_matrix
    
    def visualize(self, highlight_nodes: Optional[List[int]] = None, 
                  highlight_path: Optional[List[int]] = None,
                  title: str = "Road Network"):
        """
        Visualize the road graph.
        
        Args:
            highlight_nodes: Nodes to highlight (e.g., restaurant, delivery points)
            highlight_path: Path to highlight (e.g., optimized route)
            title: Plot title
        """
        plt.figure(figsize=(12, 8))
        
        # Draw all edges
        for node, neighbors in self.graph.items():
            for neighbor, weight in neighbors.items():
                if node < neighbor:  # Avoid drawing edges twice
                    x1, y1 = self.node_positions[node]
                    x2, y2 = self.node_positions[neighbor]
                    plt.plot([x1, x2], [y1, y2], 'b-', alpha=0.3, linewidth=0.5)
        
        # Draw all nodes
        for node, (x, y) in self.node_positions.items():
            plt.scatter(x, y, c='lightblue', s=50, alpha=0.7, zorder=2)
        
        # Highlight specific nodes
        if highlight_nodes:
            for node in highlight_nodes:
                if node in self.node_positions:
                    x, y = self.node_positions[node]
                    plt.scatter(x, y, c='red', s=200, alpha=0.8, zorder=3)
        
        # Highlight path
        if highlight_path and len(highlight_path) > 1:
            for i in range(len(highlight_path) - 1):
                node1, node2 = highlight_path[i], highlight_path[i + 1]
                if node1 in self.node_positions and node2 in self.node_positions:
                    x1, y1 = self.node_positions[node1]
                    x2, y2 = self.node_positions[node2]
                    plt.plot([x1, x2], [y1, y2], 'r-', linewidth=3, alpha=0.8, zorder=4)
        
        plt.title(title)
        plt.axis('off')
        plt.tight_layout()
        return plt
    
    def get_node_positions(self) -> Dict[int, Tuple[float, float]]:
        """Get positions of all nodes."""
        return self.node_positions
    
    def get_graph_info(self) -> Dict:
        """Get basic information about the graph."""
        num_edges = sum(len(neighbors) for neighbors in self.graph.values()) // 2  # undirected
        total_possible_edges = self.num_nodes * (self.num_nodes - 1) // 2
        density = num_edges / total_possible_edges if total_possible_edges > 0 else 0
        
        return {
            'num_nodes': self.num_nodes,
            'num_edges': num_edges,
            'density': density,
            'is_connected': self._is_connected(),
            'average_clustering': 0.0  # Simplified - could implement if needed
        }
    
    def _is_connected(self) -> bool:
        """Check if the graph is connected using DFS."""
        if self.num_nodes == 0:
            return True
        
        visited = set()
        stack = [0]  # Start from node 0
        
        while stack:
            node = stack.pop()
            if node not in visited:
                visited.add(node)
                for neighbor in self.graph[node]:
                    if neighbor not in visited:
                        stack.append(neighbor)
        
        return len(visited) == self.num_nodes


def create_campus_graph() -> RoadGraph:
    """
    Create a realistic campus road graph with common delivery points.
    
    Returns:
        RoadGraph instance representing a campus road network
    """
    graph = RoadGraph(num_nodes=50, density=0.4)
    
    # Add some realistic campus locations
    campus_locations = {
        0: "Main Gate",
        1: "Library", 
        2: "Cafeteria",
        3: "Hostel A",
        4: "Hostel B",
        5: "Academic Block A",
        6: "Academic Block B",
        7: "Sports Complex",
        8: "Parking Area",
        9: "Admin Block"
    }
    
    # Store location names (could be used for display purposes)
    graph.location_names = campus_locations
    
    return graph


if __name__ == "__main__":
    # Test the graph model
    print("Creating road graph...")
    graph = create_campus_graph()
    
    print("Graph Information:")
    info = graph.get_graph_info()
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Test shortest path computation
    print("\nTesting shortest paths from node 0:")
    paths = graph.get_shortest_paths(0)
    for target, (path, distance) in list(paths.items())[:5]:
        print(f"  To node {target}: {path} (distance: {distance:.2f})")
    
    # Test distance matrix
    print("\nTesting distance matrix for nodes [0, 1, 2, 3, 4]:")
    test_nodes = [0, 1, 2, 3, 4]
    dist_matrix = graph.get_distance_matrix(test_nodes)
    print(dist_matrix)
    
    # Visualize
    print("\nGenerating visualization...")
    plt = graph.visualize(highlight_nodes=[0, 1, 2], title="Campus Road Network")
    plt.savefig("../results/campus_graph.png", dpi=300, bbox_inches='tight')
    plt.show()
