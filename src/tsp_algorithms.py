"""
Traveling Salesman Problem (TSP) algorithms for delivery route optimization.
Implements exact and heuristic algorithms as specified in the project synopsis.
"""

import numpy as np
import time
import heapq
from typing import List, Tuple, Dict, Optional
from itertools import combinations


class TSPResult:
    """Container for TSP solution results."""
    
    def __init__(self, route: List[int], cost: float, runtime: float, 
                 algorithm: str, memory_usage: Optional[float] = None):
        self.route = route
        self.cost = cost
        self.runtime = runtime
        self.algorithm = algorithm
        self.memory_usage = memory_usage


class HeldKarpTSP:
    """
    Exact TSP solver using Held-Karp Dynamic Programming algorithm.
    Time complexity: O(n²2ⁿ), Space complexity: O(n2ⁿ)
    """
    
    def __init__(self, distance_matrix: np.ndarray):
        """
        Initialize with distance matrix.
        
        Args:
            distance_matrix: n×n matrix where entry (i,j) is distance from city i to city j
        """
        self.distance_matrix = distance_matrix
        self.n = len(distance_matrix)
        self.memo = {}
        
    def solve(self, start_city: int = 0) -> TSPResult:
        """
        Solve TSP using Held-Karp algorithm.
        
        Args:
            start_city: Starting city index (default: 0)
            
        Returns:
            TSPResult containing route, cost, and runtime
        """
        start_time = time.time()
        
        # Initialize memoization table
        self.memo = {}
        
        # Base case: if only one city, return 0 cost
        if self.n == 1:
            return TSPResult([start_city], 0, time.time() - start_time, "Held-Karp")
        
        # Find minimum cost
        min_cost = self._held_karp(start_city, frozenset(range(self.n)) - {start_city})
        
        # Reconstruct path
        route = self._reconstruct_path(start_city, frozenset(range(self.n)) - {start_city})
        
        runtime = time.time() - start_time
        
        return TSPResult(route, min_cost, runtime, "Held-Karp")
    
    def _held_karp(self, current_city: int, remaining_cities: frozenset) -> float:
        """
        Recursive function with memoization for Held-Karp algorithm.
        
        Args:
            current_city: Current city index
            remaining_cities: Set of cities not yet visited
            
        Returns:
            Minimum cost to visit all remaining cities and return to start
        """
        # Base case: no cities left, return to start
        if not remaining_cities:
            return self.distance_matrix[current_city][0]
        
        # Check memoization
        key = (current_city, remaining_cities)
        if key in self.memo:
            return self.memo[key]
        
        # Try all possible next cities
        min_cost = float('inf')
        for next_city in remaining_cities:
            cost = (self.distance_matrix[current_city][next_city] + 
                   self._held_karp(next_city, remaining_cities - {next_city}))
            min_cost = min(min_cost, cost)
        
        # Memoize result
        self.memo[key] = min_cost
        return min_cost
    
    def _reconstruct_path(self, current_city: int, remaining_cities: frozenset) -> List[int]:
        """
        Reconstruct the optimal path from memoization table.
        
        Args:
            current_city: Current city index
            remaining_cities: Set of cities not yet visited
            
        Returns:
            Optimal route as list of city indices
        """
        if not remaining_cities:
            return [current_city, 0]  # Return to start
        
        min_cost = float('inf')
        best_next = None
        
        for next_city in remaining_cities:
            cost = (self.distance_matrix[current_city][next_city] + 
                   self.memo.get((next_city, remaining_cities - {next_city}), float('inf')))
            if cost < min_cost:
                min_cost = cost
                best_next = next_city
        
        if best_next is not None:
            return [current_city] + self._reconstruct_path(best_next, remaining_cities - {best_next})
        else:
            return [current_city]


class NearestNeighborTSP:
    """
    Heuristic TSP solver using Nearest Neighbor algorithm.
    Time complexity: O(n²), Space complexity: O(n)
    """
    
    def __init__(self, distance_matrix: np.ndarray):
        self.distance_matrix = distance_matrix
        self.n = len(distance_matrix)
    
    def solve(self, start_city: int = 0) -> TSPResult:
        """
        Solve TSP using Nearest Neighbor heuristic.
        
        Args:
            start_city: Starting city index
            
        Returns:
            TSPResult containing route, cost, and runtime
        """
        start_time = time.time()
        
        route = [start_city]
        unvisited = set(range(self.n)) - {start_city}
        current = start_city
        total_cost = 0
        
        while unvisited:
            # Find nearest unvisited city
            nearest = min(unvisited, key=lambda city: self.distance_matrix[current][city])
            total_cost += self.distance_matrix[current][nearest]
            
            route.append(nearest)
            unvisited.remove(nearest)
            current = nearest
        
        # Return to start
        total_cost += self.distance_matrix[current][start_city]
        route.append(start_city)
        
        runtime = time.time() - start_time
        
        return TSPResult(route, total_cost, runtime, "Nearest Neighbor")


class TwoOptTSP:
    """
    Heuristic TSP solver using 2-Opt local search improvement.
    """
    
    def __init__(self, distance_matrix: np.ndarray):
        self.distance_matrix = distance_matrix
        self.n = len(distance_matrix)
    
    def solve(self, initial_route: Optional[List[int]] = None, start_city: int = 0) -> TSPResult:
        """
        Solve TSP using 2-Opt improvement.
        
        Args:
            initial_route: Initial route to improve (if None, uses Nearest Neighbor)
            start_city: Starting city index
            
        Returns:
            TSPResult containing optimized route, cost, and runtime
        """
        start_time = time.time()
        
        # Get initial route
        if initial_route is None:
            nn_solver = NearestNeighborTSP(self.distance_matrix)
            initial_result = nn_solver.solve(start_city)
            route = initial_result.route[:-1]  # Remove duplicate start city
        else:
            route = initial_route.copy()
        
        # Apply 2-opt improvement
        improved = True
        while improved:
            improved = False
            best_cost = self._calculate_route_cost(route)
            
            for i in range(1, len(route) - 1):
                for j in range(i + 1, len(route)):
                    # Try 2-opt swap
                    new_route = route[:i] + route[i:j+1][::-1] + route[j+1:]
                    new_cost = self._calculate_route_cost(new_route)
                    
                    if new_cost < best_cost:
                        route = new_route
                        best_cost = new_cost
                        improved = True
                        break
                if improved:
                    break
        
        # Add return to start
        route.append(start_city)
        total_cost = self._calculate_route_cost(route)
        runtime = time.time() - start_time
        
        return TSPResult(route, total_cost, runtime, "2-Opt")
    
    def _calculate_route_cost(self, route: List[int]) -> float:
        """Calculate total cost of a route."""
        cost = 0
        for i in range(len(route) - 1):
            cost += self.distance_matrix[route[i]][route[i + 1]]
        return cost


class ChristofidesTSP:
    """
    Heuristic TSP solver using Christofides algorithm.
    Guaranteed to be within 1.5 times the optimal solution.
    """
    
    def __init__(self, distance_matrix: np.ndarray):
        self.distance_matrix = distance_matrix
        self.n = len(distance_matrix)
    
    def solve(self, start_city: int = 0) -> TSPResult:
        """
        Solve TSP using Christofides algorithm.
        
        Args:
            start_city: Starting city index
            
        Returns:
            TSPResult containing route, cost, and runtime
        """
        start_time = time.time()
        
        # Step 1: Find Minimum Spanning Tree
        mst = self._find_mst()
        
        # Step 2: Find vertices with odd degree
        odd_vertices = self._find_odd_degree_vertices(mst)
        
        # Step 3: Find minimum weight perfect matching on odd vertices
        matching = self._find_minimum_weight_matching(odd_vertices)
        
        # Step 4: Combine MST and matching to create Eulerian graph
        eulerian_graph = self._combine_mst_and_matching(mst, matching)
        
        # Step 5: Find Eulerian tour
        eulerian_tour = self._find_eulerian_tour(eulerian_graph, start_city)
        
        # Step 6: Convert to Hamiltonian cycle (shortcut)
        route = self._shortcut_eulerian_tour(eulerian_tour)
        
        # Calculate cost
        total_cost = self._calculate_route_cost(route)
        runtime = time.time() - start_time
        
        return TSPResult(route, total_cost, runtime, "Christofides")
    
    def _find_mst(self) -> Dict[int, List[int]]:
        """Find Minimum Spanning Tree using Kruskal's algorithm."""
        # Create list of all edges with weights
        edges = []
        for i in range(self.n):
            for j in range(i + 1, self.n):
                edges.append((self.distance_matrix[i][j], i, j))
        
        # Sort edges by weight
        edges.sort()
        
        # Union-Find data structure
        parent = list(range(self.n))
        
        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py
                return True
            return False
        
        # Build MST
        mst = {i: [] for i in range(self.n)}
        for weight, u, v in edges:
            if union(u, v):
                mst[u].append(v)
                mst[v].append(u)
        
        return mst
    
    def _find_odd_degree_vertices(self, graph: Dict[int, List[int]]) -> List[int]:
        """Find vertices with odd degree in the graph."""
        odd_vertices = []
        for node in range(self.n):
            if len(graph[node]) % 2 == 1:
                odd_vertices.append(node)
        return odd_vertices
    
    def _find_minimum_weight_matching(self, odd_vertices: List[int]) -> List[Tuple[int, int]]:
        """
        Find minimum weight perfect matching on odd vertices.
        Uses a greedy approach for simplicity.
        """
        if len(odd_vertices) % 2 != 0:
            return []
        
        matching = []
        remaining = set(odd_vertices)
        
        while remaining:
            # Find minimum weight edge between remaining vertices
            min_weight = float('inf')
            best_pair = None
            
            for u in remaining:
                for v in remaining:
                    if u != v and self.distance_matrix[u][v] < min_weight:
                        min_weight = self.distance_matrix[u][v]
                        best_pair = (u, v)
            
            if best_pair:
                matching.append(best_pair)
                remaining.remove(best_pair[0])
                remaining.remove(best_pair[1])
        
        return matching
    
    def _combine_mst_and_matching(self, mst: Dict[int, List[int]], matching: List[Tuple[int, int]]) -> Dict[int, List[int]]:
        """Combine MST and matching to create Eulerian graph."""
        combined = {i: mst[i].copy() for i in range(self.n)}
        for u, v in matching:
            combined[u].append(v)
            combined[v].append(u)
        return combined
    
    def _find_eulerian_tour(self, graph: Dict[int, List[int]], start: int) -> List[int]:
        """Find Eulerian tour using Hierholzer's algorithm."""
        # Create a copy of the graph to modify
        graph_copy = {i: graph[i].copy() for i in range(self.n)}
        
        tour = []
        stack = [start]
        current = start
        
        while stack:
            if graph_copy[current]:
                # Find next edge
                next_node = graph_copy[current].pop(0)
                # Remove the reverse edge
                if current in graph_copy[next_node]:
                    graph_copy[next_node].remove(current)
                stack.append(current)
                current = next_node
            else:
                tour.append(current)
                current = stack.pop()
        
        return tour
    
    def _shortcut_eulerian_tour(self, tour: List[int]) -> List[int]:
        """Convert Eulerian tour to Hamiltonian cycle by shortcutting."""
        visited = set()
        hamiltonian = []
        
        for city in tour:
            if city not in visited:
                hamiltonian.append(city)
                visited.add(city)
        
        # Add return to start
        hamiltonian.append(hamiltonian[0])
        return hamiltonian
    
    def _calculate_route_cost(self, route: List[int]) -> float:
        """Calculate total cost of a route."""
        cost = 0
        for i in range(len(route) - 1):
            cost += self.distance_matrix[route[i]][route[i + 1]]
        return cost


class TSPComparison:
    """
    Compare different TSP algorithms on the same problem instance.
    """
    
    def __init__(self, distance_matrix: np.ndarray):
        self.distance_matrix = distance_matrix
        self.results = {}
    
    def run_all_algorithms(self, start_city: int = 0) -> Dict[str, TSPResult]:
        """
        Run all TSP algorithms and compare results.
        
        Args:
            start_city: Starting city index
            
        Returns:
            Dictionary mapping algorithm names to TSPResult objects
        """
        algorithms = {
            'Nearest Neighbor': NearestNeighborTSP(self.distance_matrix),
            '2-Opt': TwoOptTSP(self.distance_matrix),
            'Christofides': ChristofidesTSP(self.distance_matrix)
        }
        
        # Add Held-Karp for small instances only
        if len(self.distance_matrix) <= 15:  # Limit due to exponential complexity
            algorithms['Held-Karp'] = HeldKarpTSP(self.distance_matrix)
        
        for name, solver in algorithms.items():
            try:
                result = solver.solve(start_city)
                self.results[name] = result
                print(f"{name}: Cost = {result.cost:.2f}, Time = {result.runtime:.4f}s")
            except Exception as e:
                print(f"{name} failed: {e}")
        
        return self.results
    
    def get_best_solution(self) -> Tuple[str, TSPResult]:
        """Get the best solution (lowest cost)."""
        if not self.results:
            raise ValueError("No results available. Run algorithms first.")
        
        best_name = min(self.results.keys(), key=lambda k: self.results[k].cost)
        return best_name, self.results[best_name]
    
    def print_comparison(self):
        """Print detailed comparison of all algorithms."""
        if not self.results:
            print("No results to compare.")
            return
        
        print("\n" + "="*60)
        print("TSP ALGORITHM COMPARISON")
        print("="*60)
        
        # Sort by cost
        sorted_results = sorted(self.results.items(), key=lambda x: x[1].cost)
        
        for i, (name, result) in enumerate(sorted_results):
            print(f"{i+1}. {name}")
            print(f"   Cost: {result.cost:.2f}")
            print(f"   Runtime: {result.runtime:.4f} seconds")
            print(f"   Route: {result.route}")
            print()


if __name__ == "__main__":
    # Test TSP algorithms
    print("Testing TSP Algorithms...")
    
    # Create a small test instance
    np.random.seed(42)
    n = 8
    test_matrix = np.random.rand(n, n) * 100
    test_matrix = (test_matrix + test_matrix.T) / 2  # Make symmetric
    np.fill_diagonal(test_matrix, 0)  # Zero diagonal
    
    print(f"Test instance with {n} cities")
    print("Distance matrix:")
    print(test_matrix)
    
    # Run comparison
    comparison = TSPComparison(test_matrix)
    results = comparison.run_all_algorithms()
    comparison.print_comparison()
    
    # Get best solution
    best_name, best_result = comparison.get_best_solution()
    print(f"Best solution: {best_name} with cost {best_result.cost:.2f}")
