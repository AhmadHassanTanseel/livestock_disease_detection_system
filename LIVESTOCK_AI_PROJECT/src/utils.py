"""Utility helpers for AgriGuard AI."""

import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.class_names import DISPLAY_NAMES, DISEASE_INFO, RISK_LEVELS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
PREDICTIONS_FILE = LOGS_DIR / "predictions.csv"

LOG_COLUMNS = [
    "date_time",
    "animal_type",
    "label",
    "display_label",
    "confidence",
    "risk",
    "source",
]


def _ensure_logs_dir():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def format_label(label):
    """Convert internal label to display name."""
    return DISPLAY_NAMES.get(label, label.replace("_", " ").title())


def get_risk_level(label):
    """Return risk level for a prediction label."""
    return RISK_LEVELS.get(label, "Medium")


def get_disease_info(label):
    """Return description and recommendation for a label."""
    info = DISEASE_INFO.get(
        label,
        {
            "description": "No detailed information available for this label.",
            "recommendation": "Consult a qualified veterinary doctor.",
        },
    )
    return info.get("description", ""), info.get("recommendation", "")


def save_prediction_log(animal_type, label, display_label, confidence, risk, source):
    """Append a prediction record to logs/predictions.csv."""
    _ensure_logs_dir()

    row = {
        "date_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "animal_type": animal_type,
        "label": label,
        "display_label": display_label,
        "confidence": confidence,
        "risk": risk,
        "source": source,
    }

    if PREDICTIONS_FILE.exists():
        df = pd.read_csv(PREDICTIONS_FILE)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row], columns=LOG_COLUMNS)

    df.to_csv(PREDICTIONS_FILE, index=False)


def load_prediction_history():
    """Load prediction history as DataFrame, or empty DataFrame."""
    _ensure_logs_dir()
    if PREDICTIONS_FILE.exists():
        return pd.read_csv(PREDICTIONS_FILE)
    return pd.DataFrame(columns=LOG_COLUMNS)


def clear_prediction_history():
    """Reset predictions log file."""
    _ensure_logs_dir()
    pd.DataFrame(columns=LOG_COLUMNS).to_csv(PREDICTIONS_FILE, index=False)


def generate_basic_alerts(
    animal_type,
    temperature,
    feed_intake,
    water_intake,
    activity,
    production_value,
):
    """
    Generate list of alert strings based on routine inputs.
    production_value: milk (cattle/goat) or egg (poultry) level 0-100.
    """
    alerts = []

    temp_thresholds = {"Cattle": 39.5, "Goat": 40.0, "Poultry": 42.0}
    threshold = temp_thresholds.get(animal_type, 39.5)
    if temperature > threshold:
        alerts.append(
            f"High temperature alert: {temperature}°C exceeds normal range (>{threshold}°C)"
        )

    if feed_intake < 50:
        alerts.append(f"Low feed intake alert: {feed_intake}% (below 50%)")

    if water_intake < 50:
        alerts.append(f"Low water intake alert: {water_intake}% (below 50%)")

    if activity < 50:
        alerts.append(f"Low activity alert: {activity}% (below 50%)")

    if animal_type in ("Cattle", "Goat") and production_value < 50:
        alerts.append(f"Low milk production alert: {production_value}% (below 50%)")

    if animal_type == "Poultry" and production_value < 50:
        alerts.append(f"Low egg production alert: {production_value}% (below 50%)")

    return alerts


def map_symptoms_to_diseases(animal_type, symptoms):
    """Rule-based symptom mapping to possible diseases."""
    possible = []

    if animal_type == "Cattle":
        if "Skin lumps" in symptoms:
            possible.append("Lumpy Skin Disease")
        if "Mouth blisters" in symptoms:
            possible.append("Foot and Mouth Disease")
        if "Eye redness" in symptoms or "Eye cloudiness" in symptoms:
            possible.append("Infectious Bovine Keratoconjunctivitis (IBK)")
        if "Udder swelling" in symptoms or "Low milk production" in symptoms:
            possible.append("Mastitis (suspicion — cattle)")

    elif animal_type == "Poultry":
        if "Diarrhea" in symptoms:
            possible.extend(["Coccidiosis", "Salmonella"])
        if "Weakness" in symptoms or "Respiratory signs" in symptoms:
            possible.append("Newcastle Disease")

    elif animal_type == "Goat":
        if "Mouth blisters" in symptoms:
            possible.append("Sore Mouth / ORF")
        if "Eye redness" in symptoms or "Eye cloudiness" in symptoms:
            possible.append("Pink Eye")
        if "Swelling / abscess" in symptoms:
            possible.append("Abscess / Caseous Lymphadenitis")
        if "Udder swelling" in symptoms or "Low milk production" in symptoms:
            possible.append("Mastitis")

    return list(dict.fromkeys(possible))
