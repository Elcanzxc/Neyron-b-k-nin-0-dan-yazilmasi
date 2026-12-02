"""
Avtomobil Satışı və Qiymət Bazarı Datasetinin Yaradılması / Car Sales Market Dataset
====================================================================================
Generates a realistic 3,600-vehicle automotive market dataset (USD & AZN prices)
with 12 Brands and 66 real Car Models, where BOTH Brand and exact Model drive pricing,
alongside nonlinear age depreciation, mileage wear, engine/HP, fuel, and condition.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

USD_TO_AZN = 1.70
CURRENT_YEAR = 2026

# Each model entry: (model_name, body_type, default_fuel, engine_liters, horsepower, model_base_usd)
BRAND_SPECS: Dict[str, dict] = {
    "Toyota": {
        "retention": 0.940, "tier": "Mass-Reliable",
        "models": [
            ("Corolla", "Sedan", "Petrol", 1.8, 140, 22500),
            ("Camry", "Sedan", "Hybrid", 2.5, 215, 31000),
            ("RAV4", "SUV", "Hybrid", 2.5, 219, 34000),
            ("Highlander", "SUV", "Hybrid", 2.5, 243, 44500),
            ("Land Cruiser Prado", "SUV", "Petrol", 2.8, 204, 59000),
            ("Land Cruiser 300", "SUV", "Petrol", 3.5, 409, 89000),
        ],
    },
    "Mercedes-Benz": {
        "retention": 0.914, "tier": "Luxury",
        "models": [
            ("CLA 250", "Coupe", "Petrol", 2.0, 221, 44500),
            ("C-Class (C300)", "Sedan", "Petrol", 2.0, 255, 48500),
            ("E-Class (E300)", "Sedan", "Petrol", 2.0, 258, 63000),
            ("GLE 450", "SUV", "Petrol", 3.0, 367, 77500),
            ("S-Class (S500)", "Sedan", "Petrol", 3.0, 429, 118000),
            ("G-Class (G63 AMG)", "SUV", "Petrol", 4.0, 577, 178000),
        ],
    },
    "BMW": {
        "retention": 0.909, "tier": "Luxury",
        "models": [
            ("3 Series (330i)", "Sedan", "Petrol", 2.0, 255, 46000),
            ("4 Series Coupe", "Coupe", "Petrol", 2.0, 255, 51500),
            ("5 Series (530i)", "Sedan", "Petrol", 2.0, 252, 60000),
            ("X3", "SUV", "Petrol", 2.0, 248, 51500),
            ("X5", "SUV", "Petrol", 3.0, 340, 72000),
            ("X7", "SUV", "Petrol", 3.0, 375, 93000),
        ],
    },
    "Hyundai": {
        "retention": 0.922, "tier": "Mass-Market",
        "models": [
            ("Accent", "Sedan", "Petrol", 1.6, 123, 17500),
            ("Elantra", "Sedan", "Petrol", 2.0, 150, 22500),
            ("Sonata", "Sedan", "Hybrid", 2.0, 192, 28500),
            ("Tucson", "SUV", "Hybrid", 1.6, 226, 31500),
            ("Santa Fe", "SUV", "Petrol", 2.5, 277, 38000),
            ("Ioniq 5", "Crossover", "Electric", 0.0, 225, 43500),
        ],
    },
    "Kia": {
        "retention": 0.923, "tier": "Mass-Market",
        "models": [
            ("Rio", "Hatchback", "Petrol", 1.6, 123, 17000),
            ("Cerato", "Sedan", "Petrol", 2.0, 150, 21500),
            ("K5 (Optima)", "Sedan", "Petrol", 2.5, 194, 28000),
            ("Sportage", "SUV", "Hybrid", 1.6, 227, 31000),
            ("Sorento", "SUV", "Diesel", 2.2, 202, 38500),
            ("EV6", "Crossover", "Electric", 0.0, 225, 44500),
        ],
    },
    "Lexus": {
        "retention": 0.943, "tier": "Luxury",
        "models": [
            ("ES 300h", "Sedan", "Hybrid", 2.5, 215, 47500),
            ("NX 350", "Crossover", "Petrol", 2.4, 275, 49500),
            ("RX 350", "SUV", "Hybrid", 2.5, 246, 60500),
            ("GX 460", "SUV", "Petrol", 4.6, 301, 67500),
            ("LX 600", "SUV", "Petrol", 3.5, 409, 109000),
        ],
    },
    "Porsche": {
        "retention": 0.930, "tier": "Ultra-Luxury",
        "models": [
            ("Macan", "SUV", "Petrol", 2.0, 261, 64500),
            ("Cayenne", "SUV", "Petrol", 3.0, 348, 86500),
            ("Taycan", "Sedan", "Electric", 0.0, 402, 96000),
            ("Panamera", "Coupe", "Petrol", 2.9, 348, 103000),
            ("911 Carrera", "Coupe", "Petrol", 3.0, 388, 129000),
        ],
    },
    "Audi": {
        "retention": 0.906, "tier": "Luxury",
        "models": [
            ("A4", "Sedan", "Petrol", 2.0, 201, 42500),
            ("A5 Sportback", "Coupe", "Petrol", 2.0, 261, 47500),
            ("A6", "Sedan", "Petrol", 2.0, 261, 58000),
            ("Q5", "SUV", "Petrol", 2.0, 261, 49500),
            ("Q7", "SUV", "Petrol", 3.0, 335, 66500),
            ("Q8", "SUV", "Petrol", 3.0, 335, 78500),
        ],
    },
    "Land Rover": {
        "retention": 0.900, "tier": "Ultra-Luxury",
        "models": [
            ("Range Rover Evoque", "Crossover", "Petrol", 2.0, 246, 51500),
            ("Defender 110", "SUV", "Petrol", 3.0, 395, 69500),
            ("Range Rover Sport", "SUV", "Diesel", 3.0, 350, 87000),
            ("Range Rover Vogue", "SUV", "Petrol", 3.0, 395, 119000),
        ],
    },
    "Volkswagen": {
        "retention": 0.914, "tier": "Mass-Market",
        "models": [
            ("Polo", "Hatchback", "Petrol", 1.6, 110, 19500),
            ("Golf", "Hatchback", "Petrol", 1.5, 150, 26500),
            ("Passat", "Sedan", "Petrol", 2.0, 174, 30500),
            ("Tiguan", "SUV", "Petrol", 2.0, 184, 33500),
            ("Touareg", "SUV", "Diesel", 3.0, 286, 62000),
            ("ID.4", "Crossover", "Electric", 0.0, 201, 39500),
        ],
    },
    "Chevrolet": {
        "retention": 0.902, "tier": "Budget",
        "models": [
            ("Cruze", "Sedan", "Petrol", 1.4, 153, 18500),
            ("Malibu", "Sedan", "Petrol", 1.5, 160, 24500),
            ("Equinox", "SUV", "Petrol", 1.5, 175, 27500),
            ("Camaro", "Coupe", "Petrol", 2.0, 275, 37000),
            ("Tahoe", "SUV", "Petrol", 5.3, 355, 63000),
        ],
    },
    "Ford": {
        "retention": 0.908, "tier": "Mass-Market",
        "models": [
            ("Focus", "Hatchback", "Petrol", 1.5, 150, 20500),
            ("Fusion", "Sedan", "Hybrid", 2.0, 188, 25500),
            ("Escape", "Crossover", "Petrol", 2.0, 192, 29000),
            ("Mustang", "Coupe", "Petrol", 2.3, 315, 39000),
            ("Explorer", "SUV", "Petrol", 2.3, 300, 42000),
        ],
    },
}

# Build quick lookup (brand, model) -> model spec tuple
MODEL_LOOKUP: Dict[tuple, dict] = {}
for _br, _binfo in BRAND_SPECS.items():
    for _m_name, _body, _fuel, _eng, _hp, _m_base in _binfo["models"]:
        MODEL_LOOKUP[(_br, _m_name)] = {
            "body_type": _body,
            "default_fuel": _fuel,
            "engine_liters": _eng,
            "horsepower": _hp,
            "base_usd": _m_base,
            "retention": _binfo["retention"],
            "tier": _binfo["tier"],
        }

NUMERIC_COLS = ["year", "mileage_km", "engine_liters", "horsepower", "accident_free", "is_new"]
# Notice: BOTH "brand" and "model" are now explicit inputs to the neural network!
CATEGORICAL_COLS = ["brand", "model", "body_type", "fuel_type", "transmission"]


def compute_true_market_price_usd(
    brand: str,
    model: str,
    body_type: str,
    fuel_type: str,
    transmission: str,
    year: int,
    mileage_km: float,
    engine_liters: float,
    horsepower: float,
    accident_free: int,
    is_new: int,
) -> float:
    """
    Nonlinear economic pricing formula driven by exact (Brand, Model) base price,
    trim/horsepower delta, age retention curve, nonlinear mileage wear, and condition.
    """
    info = MODEL_LOOKUP.get((brand, model))
    if info is None:
        # Fallback if a custom brand/model combo is passed
        first_m = BRAND_SPECS[brand]["models"][0]
        base = float(first_m[5])
        ref_hp = float(first_m[4])
        retention = float(BRAND_SPECS[brand]["retention"])
    else:
        base = float(info["base_usd"])
        ref_hp = float(info["horsepower"])
        retention = float(info["retention"])

    age = max(0.0, float(CURRENT_YEAR - year))

    # Trim / engine / horsepower adjustment relative to model's standard trim
    hp_ratio = horsepower / max(90.0, ref_hp)
    trim_mult = 0.86 + 0.14 * hp_ratio + 0.06 * max(0.0, hp_ratio - 1.08) ** 1.3
    eng_bonus = 1.0 + 0.025 * max(0.0, engine_liters - 2.0)

    # Fuel technology × vehicle age interaction
    if fuel_type == "Hybrid":
        fuel_mult = 1.06 if age <= 7 else 1.01
    elif fuel_type == "Electric":
        fuel_mult = 1.08 if age <= 4 else 0.86
    elif fuel_type == "Diesel":
        fuel_mult = 1.02 if body_type == "SUV" else 0.98
    else:
        fuel_mult = 1.00

    trans_mult = {"Automatic": 1.03, "Robot": 1.00, "Manual": 0.91}[transmission]

    # Exponential age depreciation + showroom new premium
    age_dep = (retention ** age) * (1.06 if is_new == 1 else 1.0)

    # Nonlinear mileage wear
    km_ratio = mileage_km / 100_000.0
    km_dep = np.exp(-0.135 * km_ratio) * (1.0 / (1.0 + 0.08 * max(0.0, km_ratio - 1.4) ** 2))

    # Accident history penalty
    cond_mult = 1.0 if accident_free == 1 else (0.81 if base > 45000 else 0.85)

    raw_price = base * trim_mult * eng_bonus * fuel_mult * trans_mult * age_dep * km_dep * cond_mult
    return float(max(3200.0, raw_price))


def generate_car_sales_dataset(n_samples: int = 3600, seed: int = 42, save_path: Path | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brands = list(BRAND_SPECS.keys())
    brand_probs = np.array([0.14, 0.12, 0.11, 0.12, 0.11, 0.07, 0.05, 0.07, 0.04, 0.06, 0.06, 0.05])
    brand_probs /= brand_probs.sum()

    rows: List[dict] = []
    for _ in range(n_samples):
        brand = str(rng.choice(brands, p=brand_probs))
        models = BRAND_SPECS[brand]["models"]
        model_name, default_body, def_fuel, base_eng, base_hp, _ = models[int(rng.integers(0, len(models)))]

        age = int(np.clip(np.round(rng.gamma(shape=2.1, scale=3.1)), 0, 20))
        year = CURRENT_YEAR - age

        if def_fuel == "Electric":
            fuel_type = "Electric"
            year = max(year, 2019)
            age = CURRENT_YEAR - year
            engine_liters = 0.0
        else:
            if rng.random() < 0.68:
                fuel_type = def_fuel
            else:
                fuel_probs = [0.64, 0.18, 0.18] if year >= 2016 else [0.76, 0.20, 0.04]
                fuel_type = str(rng.choice(["Petrol", "Diesel", "Hybrid"], p=fuel_probs))
            engine_liters = round(float(np.clip(base_eng + rng.choice([-0.2, 0.0, 0.0, 0.2, 0.4]), 1.2, 5.8)), 1)

        horsepower = int(np.clip(round(base_hp * rng.uniform(0.90, 1.15)), 95, 620))
        body_type = default_body

        if fuel_type in ("Electric", "Hybrid") or brand in ("Lexus", "Porsche", "Land Rover", "Mercedes-Benz"):
            transmission = str(rng.choice(["Automatic", "Robot"], p=[0.88, 0.12]))
        else:
            transmission = str(rng.choice(["Automatic", "Manual", "Robot"], p=[0.75, 0.15, 0.10]))

        is_new = 1 if (age == 0 and rng.random() < 0.65) else 0
        if is_new:
            mileage_km = int(rng.integers(0, 120))
            accident_free = 1
        else:
            avg_annual_km = rng.uniform(11_500, 22_000)
            mileage_km = int(np.clip(age * avg_annual_km + rng.normal(4500, 8500), 1200, 360_000))
            acc_prob = min(0.42, 0.04 + 0.021 * age + 0.04 * (mileage_km / 100_000.0))
            accident_free = 0 if rng.random() < acc_prob else 1

        clean_usd = compute_true_market_price_usd(
            brand=brand,
            model=model_name,
            body_type=body_type,
            fuel_type=fuel_type,
            transmission=transmission,
            year=year,
            mileage_km=mileage_km,
            engine_liters=engine_liters,
            horsepower=horsepower,
            accident_free=accident_free,
            is_new=is_new,
        )
        noisy_usd = round(clean_usd * float(rng.normal(1.0, 0.04)), -1)
        noisy_usd = max(3200.0, noisy_usd)
        price_azn = round(noisy_usd * USD_TO_AZN, -1)

        rows.append(
            {
                "brand": brand,
                "model": model_name,
                "year": year,
                "body_type": body_type,
                "fuel_type": fuel_type,
                "transmission": transmission,
                "engine_liters": engine_liters,
                "horsepower": horsepower,
                "mileage_km": mileage_km,
                "accident_free": accident_free,
                "is_new": is_new,
                "price_usd": noisy_usd,
                "price_azn": price_azn,
            }
        )

    df = pd.DataFrame(rows)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "data" / "car_sales.csv"
    df_gen = generate_car_sales_dataset(save_path=out)
    print(f"Generated {len(df_gen)} cars across {df_gen['model'].nunique()} models -> {out}")
    print(df_gen[["brand", "model", "year", "horsepower", "mileage_km", "price_usd", "price_azn"]].head(8))
