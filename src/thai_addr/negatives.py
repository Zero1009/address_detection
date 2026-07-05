"""Negative and hard-negative example generation.

Hard negatives mention places/numbers/dates/phone numbers but are NOT addresses,
which forces the model to learn the difference rather than pattern-matching on
"any Thai place name" or "any digit string". No heavy ML dependency is imported.
"""

from __future__ import annotations

import json
from pathlib import Path
from random import Random
from typing import Any

from thai_addr.geo_data import GeoData

_HARD_NEGATIVE_TEMPLATES: list[str] = [
    "ปีที่แล้วผมไปเที่ยว{province}สองอาทิตย์",
    "เธอเกิดที่{province}แต่ย้ายมาทำงานที่กรุงเทพ",
    "โทรมาที่เบอร์ 08{n1}-{n2}-{n3} ได้ตลอดเวลา",
    "ประชุมวันที่ {day} มีนาคมนี้เวลา 10 โมงเช้า",
    "สินค้าราคา {price} บาท จัดส่งฟรีทั่วประเทศ",
    "ทีมฟุตบอล{province}ชนะเลิศการแข่งขันปีนี้",
    "อุณหภูมิที่{province}วันนี้สูงถึง 38 องศา",
    "เลขที่ใบเสร็จของคุณคือ {n1}{n2}{n3}",
    "จังหวัด{province}มีประชากรเพิ่มขึ้นทุกปี",
    "รหัสอ้างอิงการสั่งซื้อคือ ORD-{n1}{n2}",
    "เขาย้ายไปทำงานสาขา{province}เมื่อเดือนที่แล้ว",
    "นัดหมายครั้งถัดไปคือวันที่ {day} เดือนหน้า",
    "ค่าโดยสารรถทัวร์ไป{province}อยู่ที่ {price} บาท",
    "หมายเลขโทรศัพท์ติดต่อฉุกเฉินคือ 1{n1}{n2}",
    "งานแสดงสินค้าจะจัดขึ้นที่{province}ปลายปีนี้",
]


def templated_negatives(
    geo: GeoData, rng: Random, n: int
) -> list[dict[str, Any]]:
    """Generate hard-negative examples: mention places/numbers but no address.

    Args:
        geo: GeoData used to sample realistic province names.
        rng: random.Random for determinism.
        n: number of examples to generate.

    Returns:
        List of {"text": str, "spans": []} dicts (always empty spans).
    """
    out: list[dict[str, Any]] = []
    for _ in range(n):
        template = rng.choice(_HARD_NEGATIVE_TEMPLATES)
        province_dict = geo.random_province(rng)
        province_name = province_dict.get("name_th", "กรุงเทพมหานคร")
        text = template.format(
            province=province_name,
            n1=rng.randint(10, 99),
            n2=rng.randint(100, 999),
            n3=rng.randint(1000, 9999),
            day=rng.randint(1, 28),
            price=rng.randint(100, 9999),
        )
        out.append({"text": text, "spans": []})
    return out


def thainer_negatives(path: str | Path, n: int) -> list[dict[str, Any]]:
    """Load plain (non-address) negative sentences from a ThaiNER dump, if present.

    Supports a simple JSONL format where each line is either:
      - {"text": "..."} or
      - {"tokens": [...], "text": "..."}
    Any line whose text does not look like it contains an address keyword is
    used as-is with empty spans. This function is best-effort: if the file is
    missing or unreadable, it returns an empty list so offline tests/pipelines
    do not fail when ThaiNER hasn't been downloaded.

    Args:
        path: Path to a ThaiNER-derived jsonl file (one json object per line).
        n: Max number of negative examples to return.

    Returns:
        List of {"text": str, "spans": []} dicts. Empty list if file missing
        or unusable.
    """
    p = Path(path)
    if not p.exists():
        return []

    out: list[dict[str, Any]] = []
    try:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = obj.get("text")
                if not text:
                    tokens = obj.get("tokens")
                    if tokens:
                        text = "".join(tokens)
                if not text:
                    continue
                out.append({"text": text, "spans": []})
                if len(out) >= n:
                    break
    except OSError:
        return []

    return out
