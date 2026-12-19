"""Medical entity dataclasses."""

from dataclasses import dataclass, field, asdict
from typing import List, Optional


@dataclass
class TestIndicator:
    name: str
    value: str = ""
    unit: str = ""
    normal_range: str = ""


@dataclass
class Medication:
    name: str
    dosage: str = ""
    frequency: str = ""
    duration: str = ""
    route: str = ""


@dataclass
class MedicalEntities:
    disease_names: List[str] = field(default_factory=list)
    symptoms: List[str] = field(default_factory=list)
    test_indicators: List[TestIndicator] = field(default_factory=list)
    treatment_plans: List[str] = field(default_factory=list)
    medication_info: List[Medication] = field(default_factory=list)
    # Metadata
    source_text: str = ""
    extraction_time: str = ""
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "disease_names": self.disease_names,
            "symptoms": self.symptoms,
            "test_indicators": [asdict(ti) for ti in self.test_indicators],
            "treatment_plans": self.treatment_plans,
            "medication_info": [asdict(m) for m in self.medication_info],
        }

    def summary(self) -> str:
        lines = []
        lines.append(f"**疾病诊断**")
        if self.disease_names:
            for d in self.disease_names:
                lines.append(f"  - {d}")
        else:
            lines.append("  - 无")
        lines.append(f"**临床症状**")
        if self.symptoms:
            for s in self.symptoms:
                lines.append(f"  - {s}")
        else:
            lines.append("  - 无")
        lines.append(f"**检查指标** ({len(self.test_indicators)}项)")
        if self.test_indicators:
            for ti in self.test_indicators:
                val_str = f" {ti.value}{ti.unit}" if ti.value else ""
                ref_str = f"（参考: {ti.normal_range}）" if ti.normal_range else ""
                lines.append(f"  - {ti.name}{val_str} {ref_str}")
        lines.append(f"**治疗方案**")
        if self.treatment_plans:
            for t in self.treatment_plans:
                lines.append(f"  - {t}")
        else:
            lines.append("  - 无")
        lines.append(f"**用药信息** ({len(self.medication_info)}种)")
        if self.medication_info:
            for m in self.medication_info:
                detail = f"{m.dosage} {m.frequency} {m.route}".strip()
                dur = f" 疗程:{m.duration}" if m.duration else ""
                lines.append(f"  - {m.name}: {detail}{dur}")
        else:
            lines.append("  - 无")
        return "\n".join(lines)

    def __repr__(self):
        return f"MedicalEntities(diseases={len(self.disease_names)}, symptoms={len(self.symptoms)})"
