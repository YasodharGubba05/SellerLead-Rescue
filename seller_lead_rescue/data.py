from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "seller_leads.csv"
BRANDS = ["Maruti Suzuki", "Hyundai", "Tata", "Honda", "Toyota", "Mahindra", "Kia"]
STAGES = ["New lead", "Valuation", "Inspection", "Offer"]
DROP_REASONS = [
    "Lost contact",
    "Valuation concern",
    "Inspection friction",
    "Offer mismatch",
    "Changed plans",
]


def generate_leads(n: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Create reproducible, fictional seller leads with realistic funnel signals."""
    rng = np.random.default_rng(seed)
    brand = rng.choice(BRANDS, n, p=[0.30, 0.19, 0.15, 0.10, 0.09, 0.09, 0.08])
    car_age = np.clip(rng.gamma(shape=2.2, scale=2.1, size=n) + 1, 1, 15).round().astype(int)
    brand_value = pd.Series(brand).map(
        {
            "Maruti Suzuki": 720_000,
            "Hyundai": 850_000,
            "Tata": 910_000,
            "Honda": 980_000,
            "Toyota": 1_250_000,
            "Mahindra": 1_180_000,
            "Kia": 1_300_000,
        }
    ).to_numpy()
    value_noise = rng.normal(1.0, 0.13, n)
    car_value = np.maximum(150_000, brand_value * np.exp(-0.105 * (car_age - 1)) * value_noise)
    days_since = np.clip(rng.gamma(2.0, 3.2, n), 0, 30).round().astype(int)
    followups = np.clip(rng.poisson(1.7, n), 0, 7)

    valuation_completed = rng.random(n) < np.clip(0.90 - days_since * 0.009, 0.55, 0.9)
    inspection_scheduled = valuation_completed & (rng.random(n) < 0.77)
    inspection_completed = inspection_scheduled & (rng.random(n) < 0.72)

    risk_logit = (
        -1.65
        + 0.085 * days_since
        + 0.20 * followups
        - 0.85 * valuation_completed
        - 0.62 * inspection_scheduled
        - 0.72 * inspection_completed
        + 0.00000010 * np.maximum(car_value - 1_000_000, 0)
        + 0.035 * car_age
    )
    drop_probability = 1 / (1 + np.exp(-risk_logit))
    is_active = rng.random(n) < 0.18
    is_dropoff = (~is_active) & (rng.random(n) < drop_probability)
    is_converted = (~is_active) & (~is_dropoff)

    current_stage = np.select(
        [inspection_completed, inspection_scheduled, valuation_completed],
        ["Offer", "Inspection", "Valuation"],
        default="New lead",
    )
    dropoff_stage = np.where(is_dropoff, current_stage, np.where(is_converted, "Converted", "Active"))

    reasons = []
    for i in range(n):
        if not is_dropoff[i]:
            reasons.append("")
        elif days_since[i] >= 10 or followups[i] == 0:
            reasons.append("Lost contact")
        elif not valuation_completed[i]:
            reasons.append("Valuation concern")
        elif not inspection_completed[i]:
            reasons.append("Inspection friction")
        elif car_value[i] > 1_250_000 or followups[i] >= 4:
            reasons.append("Offer mismatch")
        else:
            reasons.append("Changed plans")

    lead_dates = pd.Timestamp.today().normalize() - pd.to_timedelta(
        rng.integers(0, 365, n), unit="D"
    )
    df = pd.DataFrame(
        {
            "Lead ID": [f"SLR-{i:05d}" for i in range(1, n + 1)],
            "Car Brand": brand,
            "Car Age (years)": car_age,
            "Estimated Value (INR)": np.round(car_value / 5000) * 5000,
            "Lead Created": lead_dates,
            "Valuation Completed": valuation_completed,
            "Inspection Scheduled": inspection_scheduled,
            "Inspection Completed": inspection_completed,
            "Days Since Last Interaction": days_since,
            "Follow-ups": followups,
            "Current Stage": current_stage,
            "Drop-off Stage": dropoff_stage,
            "Lead Status": np.select([is_active, is_converted], ["Active", "Converted"], default="Dropped"),
            "Lead Converted": np.where(is_converted, "Yes", "No"),
            "Drop-off Reason": reasons,
        }
    )
    return df


def load_or_create_leads(path: Path = DATA_PATH, regenerate: bool = False) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    if regenerate or not path.exists():
        df = generate_leads()
        df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path, parse_dates=["Lead Created"])
    return df
