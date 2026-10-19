"""Single worker, deterministic work budget. Utility maximized at 1e-6 precision."""

from ortools.sat.python import cp_model
from .schemas import RouteRequest


def optimize_single_day(request: RouteRequest):
    n = len(request.pois) + 1
    if n == 1:
        return {
            "status": "feasible",
            "selected_pois": [],
            "total_utility": 0.0,
            "total_travel_time_min": 0,
            "schedule": [],
            "warnings": [],
        }
    model = cp_model.CpModel()
    # AddCircuit allows skipped nodes with self loops; depot can self-loop for empty routes.
    edges = {(i, j): model.new_bool_var(f"e{i}_{j}") for i in range(n) for j in range(n)}
    model.add_circuit([(i, j, var) for (i, j), var in edges.items()])
    visits = {i: edges[i, i].Not() for i in range(1, n)}
    model.add(sum(visits.values()) == 0).only_enforce_if(edges[0, 0])
    arrivals = {0: request.day_start_min}
    horizon = request.day_end_min
    for i, p in enumerate(request.pois, 1):
        arrivals[i] = model.new_int_var(request.day_start_min, horizon, f"t{i}")
        if p.mandatory:
            model.add(visits[i] == 1)
        lo = max(request.day_start_min, p.open_minute if p.open_minute is not None else request.day_start_min)
        hi = min(horizon, p.close_minute if p.close_minute is not None else horizon) - p.visit_duration_min
        model.add(arrivals[i] >= lo).only_enforce_if(visits[i])
        model.add(arrivals[i] <= hi).only_enforce_if(visits[i])
    for (i, j), edge in edges.items():
        if i == j:
            continue
        duration = request.pois[i - 1].visit_duration_min if i else 0
        finish = arrivals[i] + duration + request.travel_time_matrix_min[i][j]
        if j:
            model.add(arrivals[j] >= finish).only_enforce_if(edge)
        else:
            model.add(finish <= horizon).only_enforce_if(edge)
    travel = sum(request.travel_time_matrix_min[i][j] * e for (i, j), e in edges.items() if i != j)
    max_travel = (n + 1) * max(max(row) for row in request.travel_time_matrix_min)
    utility = sum(round(p.utility * 1_000_000) * visits[i] for i, p in enumerate(request.pois, 1))
    model.maximize(utility * (max_travel + 1) - travel)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 42
    solver.parameters.max_deterministic_time = 1.0
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {
            "status": "infeasible" if status == cp_model.INFEASIBLE else "search_limit",
            "selected_pois": [],
            "total_utility": 0.0,
            "total_travel_time_min": 0,
            "schedule": [],
            "warnings": [],
        }
    selected = []
    schedule = []
    warnings = []
    idx = 0
    total_travel = 0
    while True:
        nxt = next(j for j in range(n) if solver.boolean_value(edges[idx, j]))
        total_travel += request.travel_time_matrix_min[idx][nxt]
        if nxt == 0:
            break
        p = request.pois[nxt - 1]
        selected.append(p)
        arrival = solver.value(arrivals[nxt])
        schedule.append(
            {"poi_id": p.poi_id, "arrival_min": arrival, "departure_min": arrival + p.visit_duration_min}
        )
        if p.open_minute is None or p.close_minute is None:
            warnings.append(f"{p.poi_id}: часы работы неизвестны или неполны")
        idx = nxt
    return {
        "status": "feasible",
        "selected_pois": [p.poi_id for p in selected],
        "total_utility": sum(p.utility for p in selected),
        "total_travel_time_min": total_travel,
        "schedule": schedule,
        "warnings": warnings,
        "optimality_claimed": False,
    }
