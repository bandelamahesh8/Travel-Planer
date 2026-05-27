# Travel Planner using Graphs

A small Python project that models locations as graph nodes and travel routes as weighted edges. It can:

- find the shortest route by distance, time, or cost
- search for possible routes with BFS and DFS
- filter routes by travel mode
- respect a maximum budget and stop limit
- show a leg-by-leg route breakdown for the best path
- compare the best route by distance, time, and cost
- use real location coordinates for better A* style ranking

## How it works

The sample graph includes locations such as Seattle, Portland, San Francisco, Los Angeles, Las Vegas, Denver, Chicago, and New York. Each edge stores:

- distance in kilometers
- travel time in minutes
- cost in USD
- supported travel modes such as road, rail, and air

Each location also includes latitude and longitude so the heuristic can use straight-line distance instead of a placeholder estimate.

## Run

```bash
python travel_planner.py
```

## Notes

This is a console-based teaching project. You can extend it with real map data, APIs, or a GUI later.
