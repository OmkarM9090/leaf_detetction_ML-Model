"""Deterministic, versioned agricultural knowledge engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from leafguard_sdk.schemas import AdvisoryEntry
from ml.model import CONFIGS_DIR

DEFAULT_KB_PATH = CONFIGS_DIR / "knowledge_base.json"


class KnowledgeEngine:
    """Lookup reviewed, source-linked agricultural guidance by canonical condition ID."""

    def __init__(self, kb_path: Path | None = None) -> None:
        self.kb_path = kb_path or DEFAULT_KB_PATH
        self._data: dict[str, Any] = {}
        if self.kb_path.exists():
            with self.kb_path.open("r", encoding="utf-8") as f:
                self._data = json.load(f)

    @property
    def version(self) -> str:
        return str(self._data.get("version", "0.0.0"))

    def get_uncertain_guidance(self, reason: str = "") -> AdvisoryEntry:
        """Safe recapture and expert escalation guidance for uncertain/unsupported results."""
        return AdvisoryEntry(
            canonical_label="uncertain_or_unsupported",
            review_status="reviewed_general_guidance",
            disease_name="Uncertain / Unsupported Diagnosis",
            crop="Unknown or Unconfirmed",
            symptoms=["Visual evidence is insufficient or falls outside reviewed crop-condition profiles."],
            risk_factors=["Low resolution, motion blur, extreme lighting, multiple overlapping leaves, or unsupported species."],
            prevention=[
                "Capture a well-lit, sharp close-up of a single dominant leaf against a neutral background.",
                "Avoid severe shadows, glare, or motion blur during capture.",
            ],
            ipm_management=["Do not apply chemical treatments without confirmed diagnosis."],
            next_steps=[
                "Retake the photograph following capture guidance.",
                "Consult a local Krishi Vigyan Kendra (KVK) or state agricultural extension officer for field verification.",
            ],
            expert_confirmation_needed=True,
            applicable_region="General / India",
            sources=[
                {
                    "title": "ICAR — Krishi Vigyan Kendra (KVK) Portal",
                    "url": "https://kvk.icar.gov.in/",
                },
                {
                    "title": "APEDA Farmer Connect — Integrated Pest Management",
                    "url": "https://farmerconnect.apeda.gov.in/Home/IntegratedPestManagement",
                },
            ],
            review_date="2026-12-14",
            disclaimer=reason or "Visual screening estimate only; confirm with an agricultural specialist before treatment.",
        )

    def get_advisory(self, canonical_label: str | None, lang: str = "en") -> AdvisoryEntry:
        """Return verified guidance for `canonical_label`, or explicit pending/uncertain guidance."""
        if not canonical_label:
            return self.get_uncertain_guidance()

        entries = self._data.get("entries", {})
        entry = entries.get(canonical_label)
        if not entry:
            return AdvisoryEntry(
                canonical_label=canonical_label,
                review_status="guidance_pending",
                disease_name=canonical_label.replace("_", " ").title(),
                crop=canonical_label.split("_", 1)[0].title(),
                symptoms=["Verified condition-specific guidance is pending expert agricultural review."],
                risk_factors=["Pending review."],
                prevention=["Maintain field hygiene and monitor crop regularly."],
                ipm_management=["Pending verified ICAR/university IPM guidance."],
                next_steps=["Consult a local Krishi Vigyan Kendra (KVK) or agronomist before intervention."],
                expert_confirmation_needed=True,
                applicable_region="India (Pending regional verification)",
                sources=[
                    {
                        "title": "APEDA Farmer Connect — Integrated Pest Management",
                        "url": "https://farmerconnect.apeda.gov.in/Home/IntegratedPestManagement",
                    }
                ],
                review_date=str(self._data.get("default_review_date", "2026-12-14")),
                disclaimer="Guidance pending review. Never apply unverified chemical dosages.",
            )

        loc = entry.get("translations", {}).get(lang, {}) if lang != "en" else {}
        return AdvisoryEntry(
            canonical_label=canonical_label,
            review_status=entry.get("review_status", "reviewed"),
            disease_name=loc.get("disease_name", entry["disease_name"]),
            crop=loc.get("crop", entry["crop"]),
            symptoms=loc.get("symptoms", entry["symptoms"]),
            risk_factors=loc.get("risk_factors", entry["risk_factors"]),
            prevention=loc.get("prevention", entry["prevention"]),
            ipm_management=loc.get("ipm_management", entry["ipm_management"]),
            next_steps=loc.get("next_steps", entry["next_steps"]),
            expert_confirmation_needed=bool(entry.get("expert_confirmation_needed", True)),
            applicable_region=entry.get("applicable_region", "India"),
            sources=entry.get("sources", []),
            review_date=entry.get("review_date", "2026-12-14"),
            disclaimer="Visual screening guidance only; no chemical dosage prescriptions. Confirm with local extension expert.",
        )
