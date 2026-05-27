from __future__ import annotations

import math
from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class Location:
    name: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class RouteEdge:
    destination: str
    distance_km: float
    travel_time_min: float
    cost_usd: float
    modes: Tuple[str, ...]


@dataclass(frozen=True)
class RouteLeg:
    source: str
    destination: str
    mode: str
    distance_km: float
    travel_time_min: float
    cost_usd: float


@dataclass
class RouteResult:
    path: List[str]
    total_distance_km: float
    total_time_min: float
    total_cost_usd: float

    def summary(self) -> str:
        return (
            f"Route: {' -> '.join(self.path)}\n"
            f"Distance: {self.total_distance_km:.1f} km\n"
            f"Travel time: {self.total_time_min:.1f} min\n"
            f"Cost: ${self.total_cost_usd:.2f}"
        )


class TravelGraph:
    def __init__(self) -> None:
        self._adjacency: Dict[str, List[RouteEdge]] = {}
        self._locations: Dict[str, Location] = {}

    def add_location(self, location: str, *, latitude: float = 0.0, longitude: float = 0.0) -> None:
        self._adjacency.setdefault(location, [])
        self._locations[location] = Location(location, latitude, longitude)

    def add_route(
        self,
        source: str,
        destination: str,
        *,
        distance_km: float,
        travel_time_min: float,
        cost_usd: float,
        modes: Iterable[str] = ("road",),
        bidirectional: bool = True,
    ) -> None:
        self.add_location(source)
        self.add_location(destination)

        edge = RouteEdge(
            destination=destination,
            distance_km=distance_km,
            travel_time_min=travel_time_min,
            cost_usd=cost_usd,
            modes=tuple(sorted({mode.lower() for mode in modes})),
        )
        self._adjacency[source].append(edge)

        if bidirectional:
            reverse = RouteEdge(
                destination=source,
                distance_km=distance_km,
                travel_time_min=travel_time_min,
                cost_usd=cost_usd,
                modes=edge.modes,
            )
            self._adjacency[destination].append(reverse)

    def _straight_line_distance_km(self, source: str, destination: str) -> float:
        source_location = self._locations.get(source)
        destination_location = self._locations.get(destination)
        if source_location is None or destination_location is None:
            return 0.0

        radius_km = 6371.0
        source_lat = math.radians(source_location.latitude)
        destination_lat = math.radians(destination_location.latitude)
        latitude_delta = math.radians(destination_location.latitude - source_location.latitude)
        longitude_delta = math.radians(destination_location.longitude - source_location.longitude)

        a = math.sin(latitude_delta / 2) ** 2 + math.cos(source_lat) * math.cos(destination_lat) * math.sin(
            longitude_delta / 2
        ) ** 2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        return radius_km * c

    def _heuristic(self, source: str, destination: str, metric_key: str, use_a_star: bool) -> float:
        if not use_a_star:
            return 0.0

        estimated_distance = self._straight_line_distance_km(source, destination)
        if metric_key == "distance":
            return estimated_distance
        if metric_key == "time":
            return estimated_distance / 80.0 * 60.0
        return estimated_distance * 0.18

    def locations(self) -> List[str]:
        return sorted(self._adjacency)

    def neighbors(self, location: str) -> List[RouteEdge]:
        return list(self._adjacency.get(location, []))

    def route_legs(self, path: List[str]) -> List[RouteLeg]:
        legs: List[RouteLeg] = []
        for source, destination in zip(path, path[1:]):
            edge = next((edge for edge in self._adjacency.get(source, []) if edge.destination == destination), None)
            if edge is None:
                continue
            mode = edge.modes[0] if edge.modes else "road"
            legs.append(
                RouteLeg(
                    source=source,
                    destination=destination,
                    mode=mode,
                    distance_km=edge.distance_km,
                    travel_time_min=edge.travel_time_min,
                    cost_usd=edge.cost_usd,
                )
            )
        return legs

    def format_route_details(self, path: List[str]) -> str:
        if len(path) < 2:
            return "No leg details available."

        lines = ["Leg breakdown:"]
        for index, leg in enumerate(self.route_legs(path), start=1):
            lines.append(
                f"  {index}. {leg.source} -> {leg.destination} via {leg.mode} | "
                f"{leg.distance_km:.1f} km | {leg.travel_time_min:.1f} min | ${leg.cost_usd:.2f}"
            )
        return "\n".join(lines)

    def breadth_first_routes(
        self,
        source: str,
        destination: str,
        *,
        preferred_mode: Optional[str] = None,
        max_stops: Optional[int] = None,
    ) -> List[List[str]]:
        if source not in self._adjacency or destination not in self._adjacency:
            return []

        mode = preferred_mode.lower() if preferred_mode else None
        queue: List[List[str]] = [[source]]
        routes: List[List[str]] = []

        while queue:
            path = queue.pop(0)
            current = path[-1]

            if current == destination:
                routes.append(path)
                continue

            if max_stops is not None and len(path) - 1 >= max_stops:
                continue

            for edge in self._adjacency[current]:
                if mode and mode not in edge.modes:
                    continue
                if edge.destination in path:
                    continue
                queue.append(path + [edge.destination])

        return routes

    def depth_first_routes(
        self,
        source: str,
        destination: str,
        *,
        preferred_mode: Optional[str] = None,
        max_stops: Optional[int] = None,
    ) -> List[List[str]]:
        if source not in self._adjacency or destination not in self._adjacency:
            return []

        mode = preferred_mode.lower() if preferred_mode else None
        routes: List[List[str]] = []

        def dfs(current: str, path: List[str]) -> None:
            if current == destination:
                routes.append(path[:])
                return

            if max_stops is not None and len(path) - 1 >= max_stops:
                return

            for edge in self._adjacency[current]:
                if mode and mode not in edge.modes:
                    continue
                if edge.destination in path:
                    continue
                path.append(edge.destination)
                dfs(edge.destination, path)
                path.pop()

        dfs(source, [source])
        return routes

    def shortest_path(
        self,
        source: str,
        destination: str,
        *,
        metric: str = "distance",
        preferred_mode: Optional[str] = None,
        max_budget_usd: Optional[float] = None,
        max_stops: Optional[int] = None,
        use_a_star: bool = False,
    ) -> Optional[RouteResult]:
        if source not in self._adjacency or destination not in self._adjacency:
            return None

        metric_key = metric.lower()
        if metric_key not in {"distance", "time", "cost"}:
            raise ValueError("metric must be one of: distance, time, cost")

        mode = preferred_mode.lower() if preferred_mode else None
        queue: List[Tuple[float, str, List[str], float, float, float]] = []
        heappush(queue, (0.0, source, [source], 0.0, 0.0, 0.0))

        while queue:
            priority, current, path, total_distance, total_time, total_cost = heappop(queue)

            if current == destination:
                return RouteResult(path, total_distance, total_time, total_cost)

            if max_stops is not None and len(path) - 1 >= max_stops:
                continue

            for edge in self._adjacency[current]:
                if mode and mode not in edge.modes:
                    continue
                if edge.destination in path:
                    continue

                next_cost = total_cost + edge.cost_usd
                if max_budget_usd is not None and next_cost > max_budget_usd:
                    continue

                next_distance = total_distance + edge.distance_km
                next_time = total_time + edge.travel_time_min
                next_metric = {
                    "distance": next_distance,
                    "time": next_time,
                    "cost": next_cost,
                }[metric_key]

                heuristic = self._heuristic(edge.destination, destination, metric_key, use_a_star)
                heappush(
                    queue,
                    (
                        next_metric + heuristic,
                        edge.destination,
                        path + [edge.destination],
                        next_distance,
                        next_time,
                        next_cost,
                    ),
                )

        return None


def build_sample_graph() -> TravelGraph:
    graph = TravelGraph()

    graph.add_location("Seattle", latitude=47.6062, longitude=-122.3321)
    graph.add_location("Portland", latitude=45.5152, longitude=-122.6784)
    graph.add_location("San Francisco", latitude=37.7749, longitude=-122.4194)
    graph.add_location("Los Angeles", latitude=34.0522, longitude=-118.2437)
    graph.add_location("Las Vegas", latitude=36.1699, longitude=-115.1398)
    graph.add_location("Denver", latitude=39.7392, longitude=-104.9903)
    graph.add_location("Chicago", latitude=41.8781, longitude=-87.6298)
    graph.add_location("New York", latitude=40.7128, longitude=-74.0060)

    graph.add_route("Seattle", "Portland", distance_km=280, travel_time_min=180, cost_usd=40, modes=("road", "rail"))
    graph.add_route("Portland", "San Francisco", distance_km=960, travel_time_min=650, cost_usd=120, modes=("road", "air"))
    graph.add_route("San Francisco", "Los Angeles", distance_km=610, travel_time_min=420, cost_usd=90, modes=("road", "rail", "air"))
    graph.add_route("Los Angeles", "Las Vegas", distance_km=435, travel_time_min=260, cost_usd=70, modes=("road", "air"))
    graph.add_route("Las Vegas", "Denver", distance_km=1250, travel_time_min=840, cost_usd=160, modes=("road", "air"))
    graph.add_route("Denver", "Chicago", distance_km=1610, travel_time_min=980, cost_usd=220, modes=("road", "air", "rail"))
    graph.add_route("Chicago", "New York", distance_km=1270, travel_time_min=780, cost_usd=180, modes=("road", "rail", "air"))
    graph.add_route("Los Angeles", "Denver", distance_km=1640, travel_time_min=900, cost_usd=200, modes=("air",))
    graph.add_route("Portland", "Denver", distance_km=2150, travel_time_min=1280, cost_usd=250, modes=("air",))
    graph.add_route("San Francisco", "Chicago", distance_km=2990, travel_time_min=1710, cost_usd=260, modes=("air",))

    return graph


def print_routes(title: str, routes: List[List[str]]) -> None:
    print(f"\n{title}")
    if not routes:
        print("  No routes found.")
        return
    for index, route in enumerate(routes, start=1):
        print(f"  {index}. {' -> '.join(route)}")


def prompt_optional_float(prompt: str) -> Optional[float]:
    while True:
        value = input(prompt).strip()
        if not value:
            return None
        try:
            return float(value)
        except ValueError:
            print("Please enter a valid number or leave it blank.")


def prompt_optional_int(prompt: str) -> Optional[int]:
    while True:
        value = input(prompt).strip()
        if not value:
            return None
        try:
            return int(value)
        except ValueError:
            print("Please enter a whole number or leave it blank.")


def prompt_choice(prompt: str, options: List[str], *, allow_blank: bool = False) -> Optional[str]:
    while True:
        print(prompt)
        for index, option in enumerate(options, start=1):
            print(f"  {index}. {option}")

        value = input("Select an option by number: ").strip()
        if allow_blank and not value:
            return None

        try:
            choice_index = int(value)
        except ValueError:
            print("Please enter a valid option number.")
            continue

        if 1 <= choice_index <= len(options):
            return options[choice_index - 1]

        print("Please choose one of the listed option numbers.")


def prompt_metric() -> str:
    valid_metrics = ["distance", "time", "cost"]
    while True:
        choice = prompt_choice("Optimize by:", [metric.title() for metric in valid_metrics])
        if choice is not None:
            return choice.lower()


def prompt_location(prompt: str, locations: List[str]) -> str:
    while True:
        choice = prompt_choice(prompt, locations)
        if choice is not None:
            return choice


def main() -> None:
    graph = build_sample_graph()

    print("Travel Planner using Graphs")
    print("Available locations:")
    print("  " + ", ".join(graph.locations()))

    source = prompt_location("Select source location:", graph.locations())
    destination = prompt_location("Select destination location:", graph.locations())
    metric = prompt_metric()
    preferred_mode_choice = prompt_choice("Preferred mode:", ["Road", "Rail", "Air", "Any"], allow_blank=False)
    preferred_mode = None if preferred_mode_choice == "Any" else preferred_mode_choice.lower() if preferred_mode_choice else None
    max_budget = prompt_optional_float("Maximum budget in USD, or leave blank: ")
    max_stops = prompt_optional_int("Maximum stops, or leave blank: ")

    shortest = graph.shortest_path(
        source,
        destination,
        metric=metric,
        preferred_mode=preferred_mode,
        max_budget_usd=max_budget,
        max_stops=max_stops,
        use_a_star=True,
    )

    if shortest is None:
        print("\nNo valid route found with the chosen constraints.")
        return

    print("\nBest route")
    print(shortest.summary())
    print(graph.format_route_details(shortest.path))

    bfs_routes = graph.breadth_first_routes(source, destination, preferred_mode=preferred_mode, max_stops=max_stops)
    print_routes("\nPossible routes discovered with BFS", bfs_routes[:5])

    dfs_routes = graph.depth_first_routes(source, destination, preferred_mode=preferred_mode, max_stops=max_stops)
    print_routes("\nPossible routes discovered with DFS", dfs_routes[:5])

    comparison_metrics = [name for name in ("distance", "time", "cost") if name != metric]
    for comparison_metric in comparison_metrics:
        comparison = graph.shortest_path(
            source,
            destination,
            metric=comparison_metric,
            preferred_mode=preferred_mode,
            max_budget_usd=max_budget,
            max_stops=max_stops,
            use_a_star=True,
        )
        if comparison is not None:
            print(f"\nBest route by {comparison_metric}")
            print(comparison.summary())


if __name__ == "__main__":
    main()
