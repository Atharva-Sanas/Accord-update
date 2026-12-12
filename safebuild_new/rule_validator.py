"""Improvement 4: Hybrid Rule-Based Constraint Validation (ML + Symbolic Checks).

Validates every generated entity-relation rule across six explicit checks:
1. argument_existence: both arg1 and arg2 exist as non-empty extracted entities.
2. type_compatibility: entity types are compatible with the predicted relation.
3. numerical_units: numerical value entities include a recognised measurement unit.
4. comparison_operands: comparison relations (greater, greater-equal, equal,
   less-equal, less) connect a quantitative operand (property/object/quality) to a value.
5. contradiction_free: no conflicting quantitative bounds or part-of vs not-part-of
   contradictions across rules in the same regulatory set.
6. source_traceability: rule carries a non-empty reference to its source sentence
   and both argument spans appear in the source sentence.
"""

from __future__ import annotations

import re

COMPARISON_RELATIONS = {"greater", "greater-equal", "equal", "less-equal", "less"}

# Compatible (arg1_type, arg2_type) pairs for each CODE-ACCORD relation
COMPATIBLE_TYPES: dict[str, set[tuple[str, str]]] = {
    "selection": {
        ("object", "object"),
        ("object", "quality"),
        ("quality", "object"),
        ("object", "property"),
        ("property", "object"),
        ("property", "quality"),
        ("quality", "property"),
        ("quality", "quality"),
        ("property", "property"),
    },
    "necessity": {
        ("object", "quality"),
        ("object", "property"),
        ("object", "object"),
        ("property", "quality"),
        ("property", "value"),
        ("object", "value"),
        ("quality", "object"),
        ("quality", "quality"),
    },
    "part-of": {
        ("property", "object"),
        ("object", "object"),
        ("property", "property"),
        ("object", "property"),
    },
    "not-part-of": {
        ("property", "object"),
        ("object", "object"),
        ("property", "property"),
        ("object", "property"),
    },
    "greater": {("property", "value"), ("object", "value"), ("quality", "value"), ("value", "property")},
    "greater-equal": {("property", "value"), ("object", "value"), ("quality", "value"), ("value", "property")},
    "equal": {("property", "value"), ("object", "value"), ("quality", "value"), ("value", "property")},
    "less-equal": {("property", "value"), ("object", "value"), ("quality", "value"), ("value", "property")},
    "less": {("property", "value"), ("object", "value"), ("quality", "value"), ("value", "property")},
}

_NUMBER_RE = re.compile(
    r"(?:\d+(?:[.,]\d+)?|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|fifty|hundred)\b)",
    re.IGNORECASE,
)

_UNIT_RE = re.compile(
    r"\b(?:mm|cm|m|km|millimetre|millimetres|millimeter|millimeters|centimetre|centimetres|"
    r"metre|metres|meter|meters|sq\.?\s*m|m2|m²|m3|m³|square\s+metres?|cubic\s+metres?|"
    r"per\s*cent|percent|%|degrees?|°c|°|db|decibels?|minutes?|mins?|hours?|hrs?|seconds?|"
    r"watts?|w|kw|kwh|lux|lx|pa|kpa|kn|n/m2|kg|litres?|liters?|l/s|m/s|storeys?|stories|"
    r"floors?|persons?|people|ei\s*\d+|rei\s*\d+|class\s*[a-f]\d*|a1|a2|b|c|d|e|f)\b",
    re.IGNORECASE,
)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _extract_number(text: str) -> float | None:
    m = re.search(r"\d+(?:,\d{3})*(?:\.\d+)?", text)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def has_numerical_value(text: str) -> bool:
    return _NUMBER_RE.search(text) is not None


def has_unit(text: str) -> bool:
    return _UNIT_RE.search(text) is not None


def canonical_rule_string(predicate: str, arg1_text: str, arg2_text: str) -> str:
    return f"{predicate}({_slug(arg1_text)}, {arg2_text.strip()})"


def validate_rules(
    sentence: str,
    entities: list[dict],
    relations: list[dict],
    source_ref: dict | None = None,
) -> dict:
    """Run all 6 hybrid rule-based constraint checks on extracted rules."""
    source_ref = source_ref or {}
    sentence_lower = sentence.lower()
    entity_ids = {e["id"] for e in entities}

    validated_rules = []
    # Track quantitative bounds and part-of assertions for contradiction detection
    bounds: dict[str, list[tuple[str, float, int]]] = {}
    part_assertions: dict[tuple[str, str], set[str]] = {}

    for idx, rel in enumerate(relations):
        pred = rel.get("relation_type") or rel.get("type")
        if pred == "none":
            continue
        arg1_text = (rel.get("head_text") or rel.get("source_text") or "").strip()
        arg2_text = (rel.get("tail_text") or rel.get("target_text") or "").strip()
        arg1_type = rel.get("head_type", "")
        arg2_type = rel.get("tail_type", "")
        src_id = rel.get("source")
        tgt_id = rel.get("target")

        # Check 1: Both arguments exist
        c1_exists = bool(arg1_text and arg2_text)
        if src_id is not None and tgt_id is not None and entity_ids:
            c1_exists = c1_exists and (src_id in entity_ids) and (tgt_id in entity_ids)

        # Check 2: Entity types compatible with relation
        allowed = COMPATIBLE_TYPES.get(pred, set())
        c2_types = (arg1_type, arg2_type) in allowed

        # Check 3: Numerical values have units
        c3_units = True
        unit_note = "No numerical value operand requiring a unit"
        for txt, typ in ((arg1_text, arg1_type), (arg2_text, arg2_type)):
            if typ == "value" or has_numerical_value(txt):
                if has_unit(txt):
                    unit_note = f"Unit verified in '{txt}'"
                else:
                    c3_units = False
                    unit_note = f"Missing measurement unit in '{txt}'"
                    break

        # Check 4: Comparison relations have valid operands
        if pred in COMPARISON_RELATIONS:
            has_val = (arg1_type == "value") or (arg2_type == "value") or has_numerical_value(arg2_text) or has_numerical_value(arg1_text)
            has_target = (arg1_type in {"property", "object", "quality"}) or (arg2_type in {"property", "object", "quality"})
            c4_comparison = has_val and has_target
        else:
            c4_comparison = True

        # Check 6: Source traceability
        c6_trace = bool(sentence.strip()) and (arg1_text.lower() in sentence_lower) and (arg2_text.lower() in sentence_lower)

        rule_record = {
            "rule_id": f"R{len(validated_rules) + 1}",
            "predicate": pred,
            "arg1": {"text": arg1_text, "type": arg1_type},
            "arg2": {"text": arg2_text, "type": arg2_type},
            "canonical": canonical_rule_string(pred, arg1_text, arg2_text),
            "confidence": float(rel.get("score", rel.get("confidence", 0.0))),
            "source_sentence": sentence,
            "source_ref": source_ref,
            "checks": {
                "argument_existence": c1_exists,
                "type_compatibility": c2_types,
                "numerical_units": c3_units,
                "comparison_operands": c4_comparison,
                "contradiction_free": True,
                "source_traceability": c6_trace,
            },
            "notes": [unit_note],
        }
        r_idx = len(validated_rules)
        validated_rules.append(rule_record)

        # Register for Check 5 (contradiction detection)
        key = _slug(arg1_text)
        num = _extract_number(arg2_text)
        if pred in COMPARISON_RELATIONS and num is not None:
            bounds.setdefault(key, []).append((pred, num, r_idx))
        if pred in {"part-of", "not-part-of"}:
            pair_key = (_slug(arg1_text), _slug(arg2_text))
            part_assertions.setdefault(pair_key, set()).add(pred)

    # Check 5: Cross-rule contradiction detection
    for key, entries in bounds.items():
        lows = [v for p, v, _ in entries if p in {"greater", "greater-equal"}]
        highs = [v for p, v, _ in entries if p in {"less", "less-equal"}]
        if lows and highs and max(lows) > min(highs):
            for _, _, r_idx in entries:
                validated_rules[r_idx]["checks"]["contradiction_free"] = False
                validated_rules[r_idx]["notes"].append(
                    f"Contradictory bounds on '{key}': min {max(lows)} > max {min(highs)}"
                )

    for pair_key, preds in part_assertions.items():
        if "part-of" in preds and "not-part-of" in preds:
            for rec in validated_rules:
                if (_slug(rec["arg1"]["text"]), _slug(rec["arg2"]["text"])) == pair_key:
                    rec["checks"]["contradiction_free"] = False
                    rec["notes"].append(f"Contradictory part-of / not-part-of on {pair_key}")

    for rec in validated_rules:
        rec["valid"] = all(rec["checks"].values())
        failed = [name for name, ok in rec["checks"].items() if not ok]
        rec["failed_checks"] = failed

    n_total = len(validated_rules)
    n_valid = sum(1 for r in validated_rules if r["valid"])
    return {
        "total_rules": n_total,
        "valid_rules": n_valid,
        "rejected_rules": n_total - n_valid,
        "pass_rate": (n_valid / n_total) if n_total else 1.0,
        "rules": validated_rules,
    }
