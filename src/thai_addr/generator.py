"""Synthetic Thai address generator.

Builds realistic, varied Thai address strings from GeoData components, then wraps
them in carrier sentences/paragraphs while tracking exact character spans of the
address substring(s). No heavy ML dependency is imported here.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Any

from thai_addr.geo_data import GeoData

ADDR_LABEL = "ADDR"

# Hardcoded pool of filler Thai sentences used to build paragraph-style carriers.
# These deliberately avoid addresses/provinces/postal codes so they don't
# collide with the address span.
FILLER_SENTENCES: list[str] = [
    "วันนี้อากาศดีมากเหมาะแก่การออกไปทำกิจกรรมกลางแจ้ง",
    "ผมชอบดื่มกาแฟตอนเช้าก่อนเริ่มทำงานทุกวัน",
    "บริษัทของเรากำลังมองหาพนักงานใหม่หลายตำแหน่ง",
    "เมื่อคืนฝนตกหนักทำให้การจราจรติดขัดมาก",
    "เขาเป็นคนขยันและตั้งใจทำงานมาโดยตลอด",
    "ร้านอาหารร้านนี้มีเมนูอร่อยหลากหลายให้เลือก",
    "การประชุมทีมจะจัดขึ้นในสัปดาห์หน้าตามกำหนดการเดิม",
    "เธอชอบอ่านหนังสือแนวสืบสวนสอบสวนในเวลาว่าง",
    "โรงเรียนแห่งนี้มีชื่อเสียงด้านวิชาการมาอย่างยาวนาน",
    "การเดินทางด้วยรถไฟฟ้าช่วยประหยัดเวลาได้มาก",
    "ทีมงานฝ่ายขายทำยอดได้ดีในไตรมาสที่ผ่านมา",
    "เขาตัดสินใจเปลี่ยนงานใหม่หลังจากคิดอยู่นาน",
    "สวนสาธารณะแห่งนี้เป็นที่นิยมของคนออกกำลังกาย",
    "ลูกค้าหลายรายให้ความเห็นในเชิงบวกต่อสินค้าของเรา",
    "งานสัมมนาครั้งนี้มีผู้เข้าร่วมมากกว่าที่คาดไว้",
    "เขาฝึกซ้อมกีฬาอย่างสม่ำเสมอทุกสัปดาห์",
    "การพัฒนาแอปพลิเคชันนี้ใช้เวลาเกือบหนึ่งปี",
    "ครอบครัวของเธอมักไปเที่ยวต่างจังหวัดช่วงปีใหม่",
    "หนังเรื่องนี้ได้รับคำวิจารณ์ที่ดีจากนักวิจารณ์หลายคน",
    "บทความนี้อธิบายแนวคิดพื้นฐานได้อย่างชัดเจน",
]

# Carrier templates that wrap an address placeholder "{addr}".
_CARRIER_TEMPLATES: list[str] = [
    "{addr}",
    "ติดต่อได้ที่ {addr}",
    "จัดส่งไปที่ {addr} ครับ",
    "ที่อยู่ตามบัตรประชาชน {addr}",
    "กรุณาส่งเอกสารมาที่ {addr} ด้วยนะครับ",
    "บ้านของฉันอยู่ที่ {addr}",
    "สามารถส่งพัสดุมาได้ที่ {addr}",
    "{addr} คือที่อยู่ปัจจุบันของลูกค้า",
]


@dataclass
class AddressGenerator:
    """Generates synthetic Thai address text with character-span labels.

    Args:
        geo: GeoData providing provinces/districts/subdistricts.
        rng: A random.Random instance for deterministic generation.
    """

    geo: GeoData
    rng: Random

    def _house_no(self) -> str:
        r = self.rng
        num = f"{r.randint(1, 999)}"
        if r.random() < 0.5:
            num += f"/{r.randint(1, 99)}"
        style = r.choice(["เลขที่ {n}", "บ้านเลขที่ {n}", "{n}"])
        return style.format(n=num)

    def _moo(self) -> str | None:
        if self.rng.random() < 0.55:
            n = self.rng.randint(1, 20)
            return self.rng.choice([f"หมู่ {n}", f"ม.{n}", f"หมู่{n}"])
        return None

    def _soi(self) -> str | None:
        if self.rng.random() < 0.35:
            names = ["สุขุมวิท 21", "ลาดพร้าว 15", "งามวงศ์วาน 5", "รามคำแหง 24", "อารีย์ 3"]
            n = self.rng.choice(names)
            return self.rng.choice([f"ซอย{n}", f"ซ.{n}"])
        return None

    def _road(self) -> str | None:
        if self.rng.random() < 0.3:
            names = ["สุขุมวิท", "พหลโยธิน", "รัชดาภิเษก", "เพชรบุรี", "ลาดพร้าว", "สีลม"]
            n = self.rng.choice(names)
            return self.rng.choice([f"ถนน{n}", f"ถ.{n}"])
        return None

    def _building(self) -> str | None:
        if self.rng.random() < 0.25:
            kind = self.rng.choice(
                [
                    "อาคาร{n}",
                    "หมู่บ้าน{n}",
                    "คอนโด{n}",
                ]
            )
            names = ["สิริ", "เดอะไพรม์", "กรีนวิว", "บ้านสุขใจ", "เลิศนิมิตร"]
            base = kind.format(n=self.rng.choice(names))
            extras = []
            if self.rng.random() < 0.5:
                extras.append(f"ชั้น {self.rng.randint(1, 40)}")
            if self.rng.random() < 0.5:
                extras.append(f"ห้อง {self.rng.randint(101, 4099)}")
            parts = [base] + extras
            return " ".join(parts)
        return None

    def _subdistrict(self, name: str, is_bangkok: bool) -> str | None:
        if not name:
            return None
        if is_bangkok:
            return self.rng.choice([f"แขวง{name}", f"แขวง {name}"])
        return self.rng.choice([f"ตำบล{name}", f"ต.{name}", f"ต.{name}"])

    def _district(self, name: str, is_bangkok: bool) -> str | None:
        if not name:
            return None
        if is_bangkok:
            return self.rng.choice([f"เขต{name}", f"เขต {name}"])
        return self.rng.choice([f"อำเภอ{name}", f"อ.{name}"])

    def _province(self, name: str, is_bangkok: bool) -> str:
        if is_bangkok:
            return self.rng.choice(["กรุงเทพมหานคร", "กรุงเทพฯ", "กทม.", "กทม"])
        return self.rng.choice([f"จังหวัด{name}", f"จ.{name}", name])

    def build_address(self, full: bool | None = None) -> tuple[str, dict[str, Any]]:
        """Build one synthetic Thai address string.

        Args:
            full: If True, always include all optional components. If False,
                build a partial address (subset of components). If None,
                randomly decide.

        Returns:
            (address_text, meta) where meta records which components were used
            and the location dict.
        """
        r = self.rng
        loc = self.geo.random_full_location(r)
        is_bkk = loc["is_bangkok"]

        if full is None:
            full = r.random() < 0.6

        components: list[str] = []
        used: dict[str, bool] = {}

        # House number: almost always present for a "full" address, sometimes
        # dropped for partial ones.
        if full or r.random() < 0.7:
            components.append(self._house_no())
            used["house_no"] = True

        for name, fn, prob_full, prob_partial in [
            ("moo", self._moo, 1.0, 0.4),
            ("soi", self._soi, 1.0, 0.25),
            ("road", self._road, 1.0, 0.2),
            ("building", self._building, 1.0, 0.15),
        ]:
            prob = prob_full if full else prob_partial
            if r.random() < prob:
                val = fn()
                if val:
                    components.append(val)
                    used[name] = True

        subdistrict = self._subdistrict(loc["subdistrict"], is_bkk)
        district = self._district(loc["district"], is_bkk)

        if full or r.random() < 0.6:
            if subdistrict:
                components.append(subdistrict)
                used["subdistrict"] = True
        if full or r.random() < 0.7:
            if district:
                components.append(district)
                used["district"] = True

        # Province: keep high probability even in partial addresses -- a
        # bare province+postal is still a realistic partial address.
        if full or r.random() < 0.85:
            components.append(self._province(loc["province"], is_bkk))
            used["province"] = True

        if full or r.random() < 0.75:
            components.append(loc["postal_code"])
            used["postal_code"] = True

        # Ensure we always have at least 2 components so it resembles an address.
        if len(components) < 2:
            components = [
                self._house_no(),
                self._province(loc["province"], is_bkk),
            ]
            used["house_no"] = True
            used["province"] = True

        # Randomly mix spacing between components.
        sep_choices = [" ", " ", "", ", "]
        text_parts = []
        for i, comp in enumerate(components):
            if i == 0:
                text_parts.append(comp)
            else:
                sep = r.choice(sep_choices)
                text_parts.append(sep + comp)
        address_text = "".join(text_parts)

        meta = {"used": used, "location": loc, "full": full}
        return address_text, meta

    def build_example(
        self, n_addresses: int | None = None, carrier: str | None = None
    ) -> dict[str, Any]:
        """Build one training example: text with 0..n embedded addresses.

        Args:
            n_addresses: Number of addresses to embed (default: random 0 or 1,
                weighted towards 1, occasionally 2).
            carrier: Force a specific carrier style: "standalone", "sentence",
                or "paragraph". Random if None.

        Returns:
            dict with "text": str and "spans": list of
            {"start": int, "end": int, "label": "ADDR"}.
        """
        r = self.rng
        if n_addresses is None:
            roll = r.random()
            if roll < 0.05:
                n_addresses = 0
            elif roll < 0.9:
                n_addresses = 1
            else:
                n_addresses = 2

        if n_addresses == 0:
            text = self._build_negative_carrier_text()
            return {"text": text, "spans": []}

        if carrier is None:
            carrier = r.choice(["standalone", "sentence", "sentence", "paragraph"])

        if carrier == "standalone" or n_addresses > 1:
            return self._build_multi_or_standalone(n_addresses)

        if carrier == "sentence":
            return self._build_sentence_carrier()

        return self._build_paragraph_carrier()

    def _build_negative_carrier_text(self) -> str:
        r = self.rng
        n_sent = r.randint(1, 3)
        sentences = [r.choice(FILLER_SENTENCES) for _ in range(n_sent)]
        return " ".join(sentences)

    def _build_multi_or_standalone(self, n_addresses: int) -> dict[str, Any]:
        r = self.rng
        text = ""
        spans: list[dict[str, Any]] = []
        for i in range(n_addresses):
            addr_text, _ = self.build_address()
            if i > 0:
                joiner = r.choice([" และ ", " กับ ", "; ", " / "])
                text += joiner
            start = len(text)
            text += addr_text
            end = len(text)
            assert text[start:end] == addr_text
            spans.append({"start": start, "end": end, "label": ADDR_LABEL})
        return {"text": text, "spans": spans}

    def _build_sentence_carrier(self) -> dict[str, Any]:
        r = self.rng
        addr_text, _ = self.build_address()
        template = r.choice(_CARRIER_TEMPLATES)
        prefix, _, suffix = template.partition("{addr}")
        text = prefix + addr_text + suffix
        start = len(prefix)
        end = start + len(addr_text)
        assert text[start:end] == addr_text
        return {"text": text, "spans": [{"start": start, "end": end, "label": ADDR_LABEL}]}

    def _build_paragraph_carrier(self) -> dict[str, Any]:
        """Embed an address in the middle of a longer filler paragraph."""
        r = self.rng
        addr_text, _ = self.build_address()
        template = r.choice(_CARRIER_TEMPLATES)
        prefix, _, suffix = template.partition("{addr}")
        sentence = prefix + addr_text + suffix

        n_before = r.randint(1, 2)
        n_after = r.randint(1, 2)
        before_sentences = [r.choice(FILLER_SENTENCES) for _ in range(n_before)]
        after_sentences = [r.choice(FILLER_SENTENCES) for _ in range(n_after)]

        before_text = " ".join(before_sentences)
        after_text = " ".join(after_sentences)

        parts = []
        if before_text:
            parts.append(before_text)
        parts.append(sentence)
        if after_text:
            parts.append(after_text)
        text = " ".join(parts)

        # Recompute exact offset of `sentence` (and within it, addr_text) in text.
        sentence_start = text.index(sentence)
        addr_start = sentence_start + len(prefix)
        addr_end = addr_start + len(addr_text)
        assert text[addr_start:addr_end] == addr_text

        return {
            "text": text,
            "spans": [{"start": addr_start, "end": addr_end, "label": ADDR_LABEL}],
        }
