import re
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "routing.yaml"


def load_config(path=DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_action(confidence: float, config: dict) -> str:
    t = config["thresholds"]
    if confidence >= t["auto_route"]:
        return "auto_route"
    if confidence >= t["needs_review"]:
        return "needs_review"
    return "manual"


def find_escalation_keywords(text: str, config: dict) -> list:
    """Keywords from the config that appear in the text (matched at the start of a word)."""
    keywords = (config.get("escalation") or {}).get("keywords") or []
    return [k for k in keywords if re.search(rf"\b{re.escape(k)}", text, flags=re.IGNORECASE)]


def route(label: str, confidence: float, config: dict = None, text: str = None) -> dict:
    """Route a classified document.

    Without `text` the result has the 4 standard fields. With `text`, escalation
    keywords are checked; if one is found the result also gets `priority`,
    `escalation_keywords` and `base_route_to` (the department without escalation).
    """
    config = config or load_config()
    department = config["routes"].get(label, config["fallback_department"])
    action = get_action(confidence, config)
    if label not in config["routes"]:
        action = "manual"
    result = {
        "document_type": label,
        "confidence": round(float(confidence), 4),
        "route_to": department,
        "action": action,
    }

    escalation = config.get("escalation") or {}
    if text and label not in (escalation.get("exclude_labels") or []):
        found = find_escalation_keywords(text, config)
        if found:
            result["base_route_to"] = department
            result["route_to"] = escalation.get("department", "Escalation")
            result["priority"] = "high"
            result["escalation_keywords"] = found
    return result


if __name__ == "__main__":
    print(route("Complaint", 0.94))
    print(route("Contract", 0.72))
    print(route("Complaint", 0.40))
    print(route("Complaint", 0.90, text="This is urgent, I suspect fraud on my card"))