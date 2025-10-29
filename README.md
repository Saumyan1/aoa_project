# Single-Rider Multi-Package Delivery Optimization

A comprehensive system for optimizing delivery routes using Traveling Salesman Problem (TSP) algorithms, implemented as part of the AOA (Analysis of Algorithms) project at JECRC, Jaipur.

## Project Overview

This project focuses on optimizing delivery routes for a single delivery person who picks up multiple orders from a fixed restaurant and delivers them to multiple customer addresses in one trip. The system models the city/campus roads as a weighted graph and solves the routing problem using various TSP algorithms.

## Team Members

- **Ronak Khandelwal** (23EJCAD137)
- **Saumyan Kanoo** (23EJCAD147) 
- **Sagar Mehta** (23EJCAD144)
- **Sambhava Jain** (23EJCAD145)
- **Shaswat Jha** (23EJCAD148)

**Supervisor:** Prof. Ms. Swati Vijay  
**Department:** Artificial Intelligence & Data Science  
**Institution:** Jaipur Engineering College and Research Center, Jaipur

## Features

### Core Algorithms Implemented

1. **Held-Karp Dynamic Programming** - Exact solution for small instances (≤15 cities)
2. **Nearest Neighbor** - Greedy heuristic algorithm
3. **2-Opt Local Search** - Improvement algorithm using 2-opt swaps
4. **Christofides Algorithm** - Approximation algorithm with 1.5x optimal guarantee

### System Components

- **Graph Modeling**: Road network representation using NetworkX
- **Shortest Path Computation**: Dijkstra's algorithm for pairwise distances
- **TSP Solvers**: Multiple algorithms with performance comparison
- **Visualization**: Route maps, performance charts, and interactive visualizations
- **API Interface**: FastAPI-based REST API for system integration
- **Experiments**: Comprehensive testing with different parameters

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download the project
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Demo

Run the complete system demonstration:
```bash
python main.py demo
```

### API Server

Start the FastAPI server:
```bash
python main.py api
```

Access the interactive API documentation at: http://localhost:8000/docs

### Experiments

Run comprehensive experiments:
```bash
python main.py experiments
```

### Tests

Run system tests:
```bash
python main.py tests
```

## API Endpoints

- `GET /` - API information and documentation
- `GET /graph/info` - Road graph information
- `POST /optimize` - Optimize delivery route
- `POST /compare` - Compare all algorithms
- `GET /sample` - Get sample delivery scenario
- `GET /algorithms` - List available algorithms
- `GET /health` - Health check

## Project Structure

```
aoa_project/
├── src/
│   ├── __init__.py
│   ├── graph_model.py          # Road graph modeling
│   ├── tsp_algorithms.py       # TSP algorithm implementations
│   ├── delivery_optimizer.py   # Main optimization system
│   ├── visualization.py        # Performance charts and visualizations
│   ├── experiments.py          # Experiment runner
│   └── api.py                  # FastAPI interface
├── tests/                      # Test files
├── data/                       # Data files
├── results/                    # Output results and visualizations
├── main.py                     # Main entry point
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Algorithm Performance

The system evaluates algorithms based on:

- **Total Distance**: Minimize travel distance
- **Runtime**: Algorithm execution time
- **Memory Usage**: Memory consumption
- **Scalability**: Performance with increasing problem size
- **Solution Quality**: Approximation ratio compared to optimal

### Typical Performance Characteristics

| Algorithm | Time Complexity | Space Complexity | Approximation Ratio |
|-----------|----------------|------------------|-------------------|
| Held-Karp | O(n²2ⁿ) | O(n2ⁿ) | 1.0 (exact) |
| Nearest Neighbor | O(n²) | O(n) | ~1.25-1.5 |
| 2-Opt | O(n²) | O(n) | ~1.1-1.2 |
| Christofides | O(n³) | O(n²) | 1.5 |

## Experiment Results

The system includes comprehensive experiments testing:

1. **Graph Density Analysis**: Performance with different road network densities
2. **Scalability Testing**: Algorithm performance with increasing delivery counts
3. **Statistical Comparison**: Multiple trials for robust performance evaluation

## Applications

- **Food Delivery**: Batch optimization for restaurant deliveries
- **Courier Services**: Multi-drop logistics optimization
- **Campus Delivery**: University campus delivery services
- **Pharmacy Distribution**: Medical supply delivery routes

## Technical Implementation

### Graph Modeling
- Nodes represent intersections/locations
- Edges represent roads with travel time/distance weights
- Configurable graph density (30-200 nodes)
- Realistic campus road network simulation

### TSP Solution Methods
- **Exact**: Held-Karp DP for small instances
- **Heuristic**: Nearest Neighbor, 2-Opt, Christofides
- **Comparison**: Side-by-side algorithm evaluation

### Visualization Features
- Interactive route maps using Plotly
- Performance comparison charts
- Cost breakdown analysis
- Delivery sequence timelines
- Scalability analysis plots

## Results and Outputs

The system generates:

- **Performance Reports**: Detailed algorithm comparison
- **Route Visualizations**: Interactive maps and static charts
- **Cost Analysis**: Breakdown of delivery costs
- **Experiment Data**: JSON files with detailed results
- **API Documentation**: Interactive Swagger UI

## Future Enhancements

- Real-time traffic integration
- Dynamic re-routing capabilities
- Multi-vehicle optimization
- Machine learning-based route prediction
- Mobile application interface

## References

1. Christofides, N. (1976). Worst-case analysis of a new heuristic for the travelling salesman problem.
2. Dantzig, G., Fulkerson, R., & Johnson, S. (1954). Solution of a large-scale traveling-salesman problem.
3. García, J., et al. (2024). Genetic Algorithms for Last-Mile Delivery optimization.

## License

This project is developed for academic purposes as part of the AOA course at JECRC, Jaipur.

## Contact

For questions or contributions, please contact the project team through the JECRC AI&DS department.
