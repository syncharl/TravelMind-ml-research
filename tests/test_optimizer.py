import pytest
from pydantic import ValidationError
from travelmind_ml.schemas import RouteRequest
from travelmind_ml.optimizer import optimize_single_day


def request(**kwargs):
    return RouteRequest.model_validate(
        dict(
            day_start_min=600,
            day_end_min=720,
            pois=[
                dict(
                    poi_id="p1",
                    utility=0.9,
                    visit_duration_min=30,
                    open_minute=610,
                    close_minute=680,
                    mandatory=True,
                ),
                dict(poi_id="p2", utility=0.8, visit_duration_min=30),
            ],
            travel_time_matrix_min=[[0, 10, 15], [10, 0, 10], [15, 10, 0]],
            **kwargs,
        )
    )


def test_route_feasible_deterministic():
    req = request()
    result = optimize_single_day(req)
    assert result["status"] == "feasible" and set(result["selected_pois"]) == {"p1", "p2"}
    assert result["total_travel_time_min"] == 35
    assert result["total_utility"] == pytest.approx(1.7)
    assert next(x for x in result["schedule"] if x["poi_id"] == "p1")["departure_min"] <= 680
    assert result["warnings"] and result == optimize_single_day(req)


def test_infeasible_mandatory():
    r = request()
    r.pois[0].visit_duration_min = 300
    assert optimize_single_day(r)["status"] == "infeasible"


def test_return_leg_matters():
    r = RouteRequest(
        day_start_min=600,
        day_end_min=660,
        pois=[dict(poi_id="x", utility=1, visit_duration_min=40, mandatory=True)],
        travel_time_matrix_min=[[0, 15], [15, 0]],
    )
    assert optimize_single_day(r)["status"] == "infeasible"


def test_end_of_visit_before_close():
    r = RouteRequest(
        day_start_min=600,
        day_end_min=900,
        pois=[
            dict(
                poi_id="x",
                utility=1,
                visit_duration_min=40,
                mandatory=True,
                open_minute=600,
                close_minute=630,
            )
        ],
        travel_time_matrix_min=[[0, 0], [0, 0]],
    )
    assert optimize_single_day(r)["status"] == "infeasible"


def test_empty():
    assert (
        optimize_single_day(
            RouteRequest(day_start_min=600, day_end_min=900, pois=[], travel_time_matrix_min=[[0]])
        )["selected_pois"]
        == []
    )


def test_matrix_invalid():
    with pytest.raises(ValidationError):
        RouteRequest(day_start_min=600, day_end_min=900, pois=[], travel_time_matrix_min=[[0, 1]])
