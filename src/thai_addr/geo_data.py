"""Thai administrative geography data: download + load provinces/districts/subdistricts.

Data source: raw GitHub JSON from the `thailand-geography-data/thailand-geography-json`
repository. This module performs no import of heavy ML deps and is safe to import
without network access -- `download_geo` is the only function that touches the network,
and it is not called at import time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from typing import Any

BASE_URL = (
    "https://raw.githubusercontent.com/thailand-geography-data/"
    "thailand-geography-json/main/src"
)

GEO_FILES = {
    "provinces": "provinces.json",
    "districts": "districts.json",
    "subdistricts": "subdistricts.json",
}

BANGKOK_NAME = "กรุงเทพมหานคร"


def download_geo(dest_dir: str | Path, timeout: float = 30.0) -> None:
    """Download provinces/districts/subdistricts JSON files if not already present.

    Args:
        dest_dir: Directory to save raw JSON files into (created if missing).
        timeout: Per-request timeout in seconds.
    """
    import requests  # lazy import: keep module import network-free

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    for key, filename in GEO_FILES.items():
        out_path = dest / filename
        if out_path.exists():
            continue
        url = f"{BASE_URL}/{filename}"
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        out_path.write_text(resp.text, encoding="utf-8")


@dataclass
class GeoData:
    """In-memory Thai geography reference data.

    Attributes:
        provinces: list of province dicts with at least {"id", "name_th"}.
        districts: list of district dicts with {"id", "name_th", "province_id"}.
        subdistricts: list of subdistrict dicts with
            {"id", "name_th", "district_id", "postal_code"}.
    """

    provinces: list[dict[str, Any]] = field(default_factory=list)
    districts: list[dict[str, Any]] = field(default_factory=list)
    subdistricts: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._province_by_id = {p["id"]: p for p in self.provinces}
        self._districts_by_province: dict[Any, list[dict[str, Any]]] = {}
        for d in self.districts:
            self._districts_by_province.setdefault(d["province_id"], []).append(d)
        self._subdistricts_by_district: dict[Any, list[dict[str, Any]]] = {}
        for s in self.subdistricts:
            self._subdistricts_by_district.setdefault(s["district_id"], []).append(s)

    def is_bangkok(self, province_name: str) -> bool:
        """Return True if the given province name refers to Bangkok."""
        return province_name.strip() in (BANGKOK_NAME, "กรุงเทพฯ", "กทม.", "กทม")

    def random_province(self, rng: Random) -> dict[str, Any]:
        """Pick a random province dict."""
        if not self.provinces:
            raise ValueError("GeoData has no provinces loaded")
        return rng.choice(self.provinces)

    def random_full_location(self, rng: Random) -> dict[str, Any]:
        """Pick a coherent random (subdistrict, district, province, postal_code).

        Returns:
            dict with keys: province (name_th), district (name_th),
            subdistrict (name_th), postal_code (str), is_bangkok (bool).
        """
        # Prefer provinces that actually have districts with subdistricts.
        candidates = [
            p
            for p in self.provinces
            if self._districts_by_province.get(p["id"])
        ]
        if not candidates:
            raise ValueError("GeoData has no province with districts loaded")
        province = rng.choice(candidates)

        districts = self._districts_by_province.get(province["id"], [])
        districts_with_sub = [
            d for d in districts if self._subdistricts_by_district.get(d["id"])
        ]
        if districts_with_sub:
            district = rng.choice(districts_with_sub)
            subdistricts = self._subdistricts_by_district.get(district["id"], [])
            subdistrict = rng.choice(subdistricts)
            postal = str(subdistrict.get("postal_code", "")) or "10000"
        elif districts:
            district = rng.choice(districts)
            subdistrict = {"name_th": ""}
            postal = "10000"
        else:
            district = {"name_th": ""}
            subdistrict = {"name_th": ""}
            postal = "10000"

        return {
            "province": province["name_th"],
            "district": district.get("name_th", ""),
            "subdistrict": subdistrict.get("name_th", ""),
            "postal_code": postal,
            "is_bangkok": self.is_bangkok(province["name_th"]),
        }


def load_geo(dir_path: str | Path) -> GeoData:
    """Load GeoData from a directory containing provinces/districts/subdistricts JSON.

    Args:
        dir_path: Directory containing provinces.json, districts.json,
            subdistricts.json (as produced by download_geo).

    Returns:
        Populated GeoData instance.
    """
    d = Path(dir_path)
    provinces = [_norm_province(p) for p in _load_json_list(d / GEO_FILES["provinces"])]
    districts = [_norm_district(x) for x in _load_json_list(d / GEO_FILES["districts"])]
    subdistricts = [
        _norm_subdistrict(x) for x in _load_json_list(d / GEO_FILES["subdistricts"])
    ]
    return GeoData(provinces=provinces, districts=districts, subdistricts=subdistricts)


def _first(rec: dict[str, Any], *keys: str, default: Any = "") -> Any:
    """Return the first present key's value (supports schema variants)."""
    for k in keys:
        if k in rec and rec[k] not in (None, ""):
            return rec[k]
    return default


def _norm_province(rec: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw province record to canonical {id, name_th}.

    Links are keyed on `provinceCode` (the join key used by districts).
    """
    return {
        "id": _first(rec, "provinceCode", "id"),
        "name_th": _first(rec, "provinceNameTh", "name_th", "name"),
    }


def _norm_district(rec: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw district record to canonical
    {id, name_th, province_id, postal_code}."""
    return {
        "id": _first(rec, "districtCode", "id"),
        "name_th": _first(rec, "districtNameTh", "name_th", "name"),
        "province_id": _first(rec, "provinceCode", "province_id"),
        "postal_code": str(_first(rec, "postalCode", "postal_code", default="")),
    }


def _norm_subdistrict(rec: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw subdistrict record to canonical
    {id, name_th, district_id, postal_code}."""
    return {
        "id": _first(rec, "subdistrictCode", "id"),
        "name_th": _first(rec, "subdistrictNameTh", "name_th", "name"),
        "district_id": _first(rec, "districtCode", "district_id"),
        "postal_code": str(_first(rec, "postalCode", "postal_code", default="")),
    }


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        # Some dumps wrap the list under a key; try common patterns.
        for v in data.values():
            if isinstance(v, list):
                return v
        return []
    return data
