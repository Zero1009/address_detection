"""Pytest configuration: ensure src/ is on sys.path and provide shared fixtures."""

from __future__ import annotations

import sys
from pathlib import Path
from random import Random

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thai_addr.geo_data import GeoData  # noqa: E402


@pytest.fixture
def tiny_geo() -> GeoData:
    """A small deterministic in-memory GeoData fixture (no files needed).

    Includes a regular province (เชียงใหม่) and Bangkok, each with at least
    one district and subdistrict, so random_full_location() always succeeds.
    """
    provinces = [
        {"id": 1, "name_th": "เชียงใหม่"},
        {"id": 2, "name_th": "กรุงเทพมหานคร"},
        {"id": 3, "name_th": "ขอนแก่น"},
    ]
    districts = [
        {"id": 101, "name_th": "เมืองเชียงใหม่", "province_id": 1},
        {"id": 102, "name_th": "สันทราย", "province_id": 1},
        {"id": 201, "name_th": "บางรัก", "province_id": 2},
        {"id": 301, "name_th": "เมืองขอนแก่น", "province_id": 3},
    ]
    subdistricts = [
        {"id": 10101, "name_th": "ศรีภูมิ", "district_id": 101, "postal_code": "50200"},
        {"id": 10201, "name_th": "หนองหาร", "district_id": 102, "postal_code": "50290"},
        {"id": 20101, "name_th": "สีลม", "district_id": 201, "postal_code": "10500"},
        {"id": 30101, "name_th": "ในเมือง", "district_id": 301, "postal_code": "40000"},
    ]
    return GeoData(provinces=provinces, districts=districts, subdistricts=subdistricts)


@pytest.fixture
def rng() -> Random:
    """Deterministic RNG seeded for test reproducibility."""
    return Random(42)
