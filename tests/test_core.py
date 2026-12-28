"""Tests for validation and result handling.

These tests deliberately avoid running the physics engines, so they are fast
and do not depend on a particular HyRAM+ model result.
"""

import importlib

import numpy as np
import pytest

api_module = importlib.import_module("hyram_physics_decoupled_v1_0")


# ---------------------------------------------------------------------------
# PhysicsUtils.to_scalar: fail loudly instead of inventing numbers
# ---------------------------------------------------------------------------

def test_to_scalar_accepts_plain_numbers():
    assert api_module.PhysicsUtils.to_scalar(3.5) == 3.5
    assert api_module.PhysicsUtils.to_scalar("2.5") == 2.5


def test_to_scalar_accepts_single_element_array():
    assert api_module.PhysicsUtils.to_scalar(np.array([4.0])) == 4.0


def test_to_scalar_rejects_multi_element_array():
    with pytest.raises(ValueError):
        api_module.PhysicsUtils.to_scalar(np.array([1.0, 2.0]))


def test_to_scalar_rejects_none_and_garbage():
    with pytest.raises(ValueError):
        api_module.PhysicsUtils.to_scalar(None)
    with pytest.raises(ValueError):
        api_module.PhysicsUtils.to_scalar("not-a-number")


def test_to_scalar_uses_default_only_when_explicit():
    assert api_module.PhysicsUtils.to_scalar(None, default=7.0) == 7.0


# ---------------------------------------------------------------------------
# Nozzle model mapping
# ---------------------------------------------------------------------------

def test_nozzle_model_unknown_is_rejected():
    with pytest.raises(ValueError):
        api_module.NozzleModelMapper.get_params("NotAModel")


def test_nozzle_model_known_returns_params():
    assert api_module.NozzleModelMapper.get_params("Birch") == (False, "T0")


# ---------------------------------------------------------------------------
# Fire result unpacking
# ---------------------------------------------------------------------------

def _fire_result(flux_w_m2):
    distances = [float(i + 1) for i in range(len(flux_w_m2))]
    return api_module.FireResult(
        heat_flux_values=np.array(flux_w_m2, dtype=float),
        flux_locations=[(d, 0.0, 0.0) for d in distances],
        srad=1000.0,
        visible_length=2.0,
        radiant_fraction=0.2,
    )


def test_unpack_result_rejects_unexpected_shape():
    analyzer = api_module.JetFireAnalyzer()
    with pytest.raises(ValueError):
        analyzer._unpack_result({"unexpected": "dict"}, [(1.0, 0.0, 0.0)])
    with pytest.raises(ValueError):
        analyzer._unpack_result((1, 2, 3), [(1.0, 0.0, 0.0)])


def test_unpack_result_reads_valid_tuple():
    analyzer = api_module.JetFireAnalyzer()
    flame_result = (None, None, np.array([1000.0, 500.0]), None, 5000.0, 3.0, 0.25)
    result = analyzer._unpack_result(flame_result, [(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    assert result.srad == 5000.0
    assert result.visible_length == 3.0
    assert result.radiant_fraction == 0.25
    assert list(result.heat_flux_values) == [1000.0, 500.0]


# ---------------------------------------------------------------------------
# Threshold distance interpolation
# ---------------------------------------------------------------------------

def test_threshold_distance_interpolates_between_points():
    # 10 kW/m2 at 1 m, 5 kW/m2 at 2 m, 2 kW/m2 at 3 m.
    fire = _fire_result([10000.0, 5000.0, 2000.0])
    analyzer = api_module.JetFireAnalyzer()

    custom = analyzer._calculate_threshold_distances(fire, [7.5])
    assert len(custom) == 1
    assert custom[0].distance_m == pytest.approx(1.5, abs=0.01)
    assert custom[0].label == "Custom threshold"

    standard = analyzer._calculate_threshold_distances(
        fire, [api_module.PERSONNEL_HAZARD_KW_M2]
    )
    assert standard[0].distance_m == pytest.approx(2.09, abs=0.01)
    assert standard[0].label == api_module.THRESHOLD_LABELS[api_module.PERSONNEL_HAZARD_KW_M2]


def test_threshold_never_reached_is_skipped():
    fire = _fire_result([10000.0, 5000.0, 2000.0])
    analyzer = api_module.JetFireAnalyzer()
    assert analyzer._calculate_threshold_distances(fire, [50.0]) == []


def test_threshold_always_exceeded_uses_last_distance():
    fire = _fire_result([10000.0, 5000.0, 2000.0])
    analyzer = api_module.JetFireAnalyzer()
    result = analyzer._calculate_threshold_distances(fire, [0.5])
    assert result[0].distance_m == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# API request validation, using FastAPI's TestClient
# ---------------------------------------------------------------------------

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

client = TestClient(api_module.app)


def _valid_payload():
    return {"species": "hydrogen", "d_orifice_mm": 3.0}


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_invalid_species_is_rejected():
    payload = _valid_payload()
    payload["species"] = "gasoline"
    assert client.post("/analyze", json=payload).status_code == 422


def test_unknown_nozzle_model_is_rejected():
    payload = _valid_payload()
    payload["nozzle_model"] = "NotAModel"
    assert client.post("/analyze", json=payload).status_code == 422


def test_batch_size_is_capped():
    response = client.post(
        "/batch", json={"scenarios": [_valid_payload() for _ in range(11)]}
    )
    assert response.status_code == 422


def test_empty_batch_is_rejected():
    assert client.post("/batch", json={"scenarios": []}).status_code == 422
