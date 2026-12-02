"""
AutoNeuron AI — Avtomobil Qiymətlərinin Təhlili və Neyron Şəbəkə Studiyası (AZ / EN)
Interactive Bilingual Web Application powered by our Pure-NumPy Neural Network From Scratch,
with full Brand -> Model cascading selection across 12 Brands and 66 Car Models.

Run with:
    python app.py
"""

from __future__ import annotations
import socket
import threading
import webbrowser
from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from car_data import (
    BRAND_SPECS,
    CATEGORICAL_COLS,
    CURRENT_YEAR,
    NUMERIC_COLS,
    USD_TO_AZN,
    generate_car_sales_dataset,
)
from neural_net import (
    NeuralNetworkFromScratch,
    TabularCarPreprocessor,
    mae_np,
    mape_np,
    r2_score_np,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "car_sales.csv"
MODEL_PATH = ROOT / "models" / "car_price_mlp.npz"
OUTPUTS_DIR = ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    generate_car_sales_dataset(save_path=DATA_PATH)

DF_CARS = pd.read_csv(DATA_PATH)

if not MODEL_PATH.exists():
    from train_and_visualize import main as train_main
    train_main()

MODEL, EXTRA_META = NeuralNetworkFromScratch.load(MODEL_PATH)
PREPROCESSOR = TabularCarPreprocessor.from_dict(EXTRA_META["preprocessor"])
SAVED_METRICS = EXTRA_META.get("metrics", {})

# Cached train/val split for live browser neural network training
_rng = np.random.default_rng(42)
_perm = _rng.permutation(len(DF_CARS))
_n_tr = int(0.80 * len(DF_CARS))
_tr_df = DF_CARS.iloc[_perm[:_n_tr]].reset_index(drop=True)
_te_df = DF_CARS.iloc[_perm[_n_tr:]].reset_index(drop=True)
X_TR_CACHE = PREPROCESSOR.transform_X(_tr_df[NUMERIC_COLS + CATEGORICAL_COLS].to_dict(orient="records"))
X_TE_CACHE = PREPROCESSOR.transform_X(_te_df[NUMERIC_COLS + CATEGORICAL_COLS].to_dict(orient="records"))
Y_TR_USD_CACHE = _tr_df["price_usd"].to_numpy(dtype=np.float64)
Y_TE_USD_CACHE = _te_df["price_usd"].to_numpy(dtype=np.float64)
Y_TR_SCALED_CACHE = PREPROCESSOR.transform_y(Y_TR_USD_CACHE)
Y_TE_SCALED_CACHE = PREPROCESSOR.transform_y(Y_TE_USD_CACHE)

app = FastAPI(title="AutoNeuron AI — Car Price Neural Network From Scratch")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


class CarValuationRequest(BaseModel):
    brand: str = "Toyota"
    model: str = "Camry"
    body_type: str = "Sedan"
    fuel_type: str = "Hybrid"
    transmission: str = "Automatic"
    year: int = 2022
    mileage_km: float = 42000
    engine_liters: float = 2.5
    horsepower: float = 215
    accident_free: int = 1
    is_new: int = 0
    asking_price_usd: Optional[float] = None


class LiveTrainRequest(BaseModel):
    hidden_layers: List[int] = [128, 64, 32]
    activation: str = "relu"
    optimizer: str = "adam"
    lr: float = 0.003
    epochs: int = 80


@app.get("/api/init")
def api_init():
    brand_stats = (
        DF_CARS.groupby("brand")
        .agg(
            count=("price_usd", "count"),
            median_usd=("price_usd", "median"),
            mean_usd=("price_usd", "mean"),
            avg_hp=("horsepower", "mean"),
        )
        .sort_values("median_usd", ascending=False)
        .reset_index()
        .to_dict(orient="records")
    )

    model_stats = (
        DF_CARS.groupby(["brand", "model"])
        .agg(
            count=("price_usd", "count"),
            median_usd=("price_usd", "median"),
            avg_hp=("horsepower", "mean"),
        )
        .sort_values("median_usd", ascending=False)
        .reset_index()
        .to_dict(orient="records")
    )

    preds_te = PREPROCESSOR.inverse_transform_y(MODEL.predict(X_TE_CACHE[:120]))
    sample_listings = []
    for idx in range(min(100, len(_te_df))):
        r = _te_df.iloc[idx]
        p_u = float(preds_te[idx])
        a_u = float(r["price_usd"])
        sample_listings.append({
            "brand": str(r["brand"]),
            "model": str(r["model"]),
            "year": int(r["year"]),
            "body_type": str(r["body_type"]),
            "fuel_type": str(r["fuel_type"]),
            "mileage_km": int(r["mileage_km"]),
            "horsepower": int(r["horsepower"]),
            "actual_usd": round(a_u, 0),
            "pred_usd": round(p_u, 0),
            "err_pct": round(abs(p_u - a_u) / a_u * 100.0, 1),
        })

    brands_payload = {}
    for b_name, sp in BRAND_SPECS.items():
        brands_payload[b_name] = {
            "tier": sp["tier"],
            "models": [
                {
                    "name": m[0],
                    "body_type": m[1],
                    "fuel_type": m[2],
                    "engine_liters": m[3],
                    "horsepower": m[4],
                    "base_usd": m[5],
                }
                for m in sp["models"]
            ],
        }

    return {
        "usd_to_azn": USD_TO_AZN,
        "current_year": CURRENT_YEAR,
        "n_features": int(X_TR_CACHE.shape[1]),
        "metrics": SAVED_METRICS,
        "brands": brands_payload,
        "brand_stats": brand_stats,
        "model_stats": model_stats,
        "sample_listings": sample_listings,
    }


@app.post("/api/predict")
def api_predict(req: CarValuationRequest):
    rec = {
        "brand": req.brand,
        "model": req.model,
        "body_type": req.body_type,
        "fuel_type": req.fuel_type,
        "transmission": req.transmission,
        "year": int(req.year),
        "mileage_km": float(req.mileage_km),
        "engine_liters": 0.0 if req.fuel_type == "Electric" else float(req.engine_liters),
        "horsepower": float(req.horsepower),
        "accident_free": int(req.accident_free),
        "is_new": int(req.is_new),
    }
    X_in = PREPROCESSOR.transform_X([rec])
    out_scaled, acts = MODEL.forward(X_in, return_all_layers=True)
    pred_usd = float(PREPROCESSOR.inverse_transform_y(out_scaled)[0])
    pred_azn = pred_usd * USD_TO_AZN

    mape_frac = SAVED_METRICS.get("mape_pct", 4.7) / 100.0
    low_usd = pred_usd * (1.0 - mape_frac)
    high_usd = pred_usd * (1.0 + mape_frac)

    forecast = []
    for yr_offset in range(0, 6):
        eff_year = max(2005, int(req.year) - yr_offset)
        eff_km = float(req.mileage_km) + yr_offset * 15_000.0
        f_rec = dict(rec, year=eff_year, mileage_km=eff_km, is_new=1 if (yr_offset == 0 and req.is_new) else 0)
        f_usd = float(PREPROCESSOR.inverse_transform_y(MODEL.predict(PREPROCESSOR.transform_X([f_rec])))[0])
        forecast.append({
            "year_offset": yr_offset,
            "label": f"+{yr_offset}y",
            "usd": round(f_usd, 0),
            "azn": round(f_usd * USD_TO_AZN, 0),
        })

    def norm_list(arr: np.ndarray, k: int) -> List[float]:
        v = np.abs(arr.ravel())
        if len(v) > k:
            idx = np.linspace(0, len(v) - 1, k, dtype=int)
            v = v[idx]
        mx = float(np.max(v)) if np.max(v) > 1e-8 else 1.0
        return [round(float(x / mx), 3) for x in v]

    layer_activations = [
        norm_list(acts[0], 8),
        norm_list(acts[1], 10),
        norm_list(acts[2], 8),
        norm_list(acts[3], 6),
        [1.0],
    ]

    deal = None
    if req.asking_price_usd is not None and req.asking_price_usd > 0:
        diff_pct = (req.asking_price_usd - pred_usd) / pred_usd * 100.0
        if diff_pct <= -6.5:
            status = "great"
        elif diff_pct <= 6.5:
            status = "fair"
        else:
            status = "high"
        deal = {
            "asking_usd": round(req.asking_price_usd, 0),
            "asking_azn": round(req.asking_price_usd * USD_TO_AZN, 0),
            "diff_pct": round(diff_pct, 1),
            "status": status,
        }

    return {
        "car_title": f"{req.year} {req.brand} {req.model}",
        "pred_usd": round(pred_usd, 0),
        "pred_azn": round(pred_azn, 0),
        "low_usd": round(low_usd, 0),
        "high_usd": round(high_usd, 0),
        "low_azn": round(low_usd * USD_TO_AZN, 0),
        "high_azn": round(high_usd * USD_TO_AZN, 0),
        "forecast": forecast,
        "layer_activations": layer_activations,
        "deal": deal,
    }


@app.post("/api/train_live")
def api_train_live(req: LiveTrainRequest):
    epochs = int(np.clip(req.epochs, 15, 160))
    hidden = [int(np.clip(h, 8, 256)) for h in req.hidden_layers[:4]]
    layer_sizes = [X_TR_CACHE.shape[1]] + hidden + [1]

    live_net = NeuralNetworkFromScratch(
        layer_sizes=layer_sizes,
        hidden_activation=req.activation,
        task="regression",
        optimizer_name=req.optimizer,
        lr=float(np.clip(req.lr, 1e-4, 0.1)),
        l2_lambda=1e-4,
        seed=42,
    )
    live_net.fit(
        X_TR_CACHE, Y_TR_SCALED_CACHE,
        X_val=X_TE_CACHE, y_val=Y_TE_SCALED_CACHE,
        epochs=epochs, batch_size=32,
    )
    pred_usd = PREPROCESSOR.inverse_transform_y(live_net.predict(X_TE_CACHE))
    r2_f = r2_score_np(Y_TE_USD_CACHE, pred_usd)
    mae_f = mae_np(Y_TE_USD_CACHE, pred_usd)
    mape_f = mape_np(Y_TE_USD_CACHE, pred_usd)

    return {
        "layer_sizes": layer_sizes,
        "n_params": live_net.count_parameters(),
        "train_loss": [round(x, 5) for x in live_net.history["train_loss"]],
        "val_loss": [round(x, 5) for x in live_net.history["val_loss"]],
        "val_r2": [round(max(0.0, x) * 100.0, 2) for x in live_net.history["val_metric"]],
        "final_r2_pct": round(r2_f * 100.0, 2),
        "final_mae_usd": round(mae_f, 0),
        "final_mape_pct": round(mape_f, 2),
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="az">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AutoNeuron AI — Neyron Şəbəkə 0-dan</title>
<style>
  :root {
    --bg: #0b1120;
    --card: #111827;
    --card2: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent2: #818cf8;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #f43f5e;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
  body { background: radial-gradient(circle at top right, #1e1b4b, #0b1120 45%); color: var(--text); min-height: 100vh; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    padding: 16px 28px; background: rgba(17, 24, 39, 0.88); backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 50; gap: 12px;
  }
  .brand-wrap { display: flex; align-items: center; gap: 12px; }
  .logo-badge {
    width: 42px; height: 42px; border-radius: 12px;
    background: linear-gradient(135deg, #38bdf8, #818cf8);
    display: flex; align-items: center; justify-content: center; font-size: 22px; font-weight: bold; color: #0f172a;
  }
  .brand-title h1 { font-size: 18px; font-weight: 700; letter-spacing: -0.2px; }
  .brand-title p { font-size: 12px; color: var(--muted); }
  .controls-bar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .kpi-pill {
    background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.3);
    color: var(--accent); padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
  }
  .toggle-group {
    display: inline-flex; background: var(--card2); border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
  }
  .toggle-group button {
    background: transparent; color: var(--muted); border: none; padding: 7px 13px; cursor: pointer; font-size: 12.5px; font-weight: 600; transition: 0.18s;
  }
  .toggle-group button.active { background: var(--accent); color: #0f172a; }
  .container { max-width: 1340px; margin: 0 auto; padding: 22px 24px 48px; }
  .tabs { display: flex; gap: 10px; margin-bottom: 22px; flex-wrap: wrap; }
  .tab-btn {
    background: var(--card); color: var(--muted); border: 1px solid var(--border);
    padding: 10px 18px; border-radius: 11px; cursor: pointer; font-size: 14px; font-weight: 600; transition: 0.2s;
  }
  .tab-btn:hover { border-color: var(--accent); color: var(--text); }
  .tab-btn.active { background: linear-gradient(135deg, rgba(56,189,248,0.2), rgba(129,140,248,0.22)); border-color: var(--accent); color: #fff; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .grid-main { display: grid; grid-template-columns: 430px 1fr; gap: 22px; }
  @media (max-width: 980px) { .grid-main { grid-template-columns: 1fr; } }
  .card {
    background: rgba(17, 24, 39, 0.9); border: 1px solid var(--border); border-radius: 16px; padding: 20px;
    box-shadow: 0 12px 32px rgba(0,0,0,0.28);
  }
  .card h2 { font-size: 16px; font-weight: 700; margin-bottom: 14px; display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .presets { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px; }
  .preset-chip {
    background: var(--card2); border: 1px solid var(--border); color: #cbd5e1;
    padding: 5px 10px; border-radius: 8px; font-size: 11.5px; cursor: pointer; transition: 0.15s;
  }
  .preset-chip:hover { border-color: var(--accent); color: #fff; }
  .form-row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  .field { display: flex; flex-direction: column; gap: 5px; margin-bottom: 11px; }
  .field label { font-size: 12px; color: var(--muted); font-weight: 600; display: flex; justify-content: space-between; }
  .field label span.val { color: var(--accent); font-weight: 700; }
  select, input[type="number"] {
    background: var(--card2); color: var(--text); border: 1px solid var(--border);
    border-radius: 9px; padding: 8px 10px; font-size: 13.5px; outline: none;
  }
  select:focus, input[type="number"]:focus { border-color: var(--accent); }
  input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .checks { display: flex; gap: 16px; margin: 10px 0 14px; }
  .checks label { display: flex; align-items: center; gap: 7px; font-size: 13px; cursor: pointer; color: #e2e8f0; }
  .hero-price-box {
    background: linear-gradient(135deg, rgba(16,185,129,0.14), rgba(56,189,248,0.14));
    border: 1px solid rgba(56,189,248,0.38); border-radius: 14px; padding: 20px; margin-bottom: 18px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;
  }
  .car-selected-pill {
    display: inline-block; background: rgba(129,140,248,0.2); border: 1px solid rgba(129,140,248,0.45);
    color: #e0e7ff; padding: 4px 10px; border-radius: 7px; font-size: 13px; font-weight: 700; margin-bottom: 6px;
  }
  .price-big { font-size: 35px; font-weight: 800; color: #34d399; letter-spacing: -0.5px; }
  .price-sub { font-size: 13px; color: #cbd5e1; margin-top: 4px; }
  .deal-badge {
    padding: 10px 16px; border-radius: 12px; font-weight: 700; font-size: 13.5px; text-align: right;
  }
  .deal-great { background: rgba(16,185,129,0.2); border: 1px solid #10b981; color: #6ee7b7; }
  .deal-fair  { background: rgba(56,189,248,0.2); border: 1px solid #38bdf8; color: #bae6fd; }
  .deal-high  { background: rgba(244,63,94,0.2); border: 1px solid #f43f5e; color: #fda4af; }
  .charts-two { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 820px) { .charts-two { grid-template-columns: 1fr; } }
  canvas { width: 100%; background: rgba(15, 23, 42, 0.72); border-radius: 12px; border: 1px solid rgba(51,65,85,0.65); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 9px 10px; border-bottom: 1px solid rgba(51,65,85,0.6); text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 12px; }
  .gallery-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 18px; margin-top: 18px; }
  .gallery-item { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 12px; }
  .gallery-item img { width: 100%; border-radius: 9px; display: block; }
  .gallery-item p { font-size: 12.5px; color: var(--muted); margin-top: 8px; font-weight: 600; }
  .btn-primary {
    background: linear-gradient(135deg, #38bdf8, #6366f1); color: #fff; border: none;
    padding: 11px 20px; border-radius: 10px; font-weight: 700; font-size: 14px; cursor: pointer; width: 100%;
    transition: transform 0.12s;
  }
  .btn-primary:hover { transform: translateY(-1px); }
</style>
</head>
<body>

<header>
  <div class="brand-wrap">
    <div class="logo-badge">🧠</div>
    <div class="brand-title">
      <h1 id="txt_app_title">AutoNeuron AI — Neyron Şəbəkə 0-dan</h1>
      <p id="txt_app_sub">12 Marka • 66 Model üzrə Xalis NumPy ilə Qiymət Təhlili və Proqnozu</p>
    </div>
  </div>
  <div class="controls-bar">
    <span class="kpi-pill" id="kpi_r2">R²: 99.41%</span>
    <span class="kpi-pill" id="kpi_mape">MAPE: 4.74%</span>
    <div class="toggle-group">
      <button id="cur_azn" class="active" onclick="setCurrency('AZN')">₼ AZN</button>
      <button id="cur_usd" onclick="setCurrency('USD')">$ USD</button>
    </div>
    <div class="toggle-group">
      <button id="lang_az" class="active" onclick="setLang('az')">🇦🇿 AZ</button>
      <button id="lang_en" onclick="setLang('en')">🇬🇧 EN</button>
    </div>
  </div>
</header>

<div class="container">
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('calc', this)" id="tab_calc">🚗 Qiymət Kalkulyatoru</button>
    <button class="tab-btn" onclick="switchTab('market', this)" id="tab_market">📊 Bazar Analitikası (Marka & Model)</button>
    <button class="tab-btn" onclick="switchTab('train', this)" id="tab_train">🧪 Şəbəkəni Canlı Öyrət (0-dan)</button>
  </div>

  <!-- TAB 1: CALCULATOR -->
  <div id="panel_calc" class="tab-panel active">
    <div class="grid-main">
      <div class="card">
        <h2 id="txt_cfg_title">⚙️ Avtomobilin Marka, Model və Parametrləri</h2>
        <div class="presets">
          <button class="preset-chip" onclick="applyPreset('Toyota','Camry','Sedan','Hybrid','Automatic',2022,42000,2.5,215,1,0,22000)">2022 Toyota Camry</button>
          <button class="preset-chip" onclick="applyPreset('Toyota','Land Cruiser 300','SUV','Petrol','Automatic',2023,28000,3.5,409,1,0,74000)">2023 Land Cruiser 300</button>
          <button class="preset-chip" onclick="applyPreset('Mercedes-Benz','G-Class (G63 AMG)','SUV','Petrol','Automatic',2024,12000,4.0,577,1,0,155000)">2024 Mercedes G63</button>
          <button class="preset-chip" onclick="applyPreset('BMW','X5','SUV','Petrol','Automatic',2021,58000,3.0,340,1,0,48000)">2021 BMW X5</button>
          <button class="preset-chip" onclick="applyPreset('Hyundai','Elantra','Sedan','Petrol','Automatic',2019,95000,2.0,150,1,0,13500)">2019 Hyundai Elantra</button>
          <button class="preset-chip" onclick="applyPreset('Kia','EV6','Crossover','Electric','Automatic',2023,24000,0.0,225,1,0,34000)">2023 Kia EV6</button>
        </div>

        <div class="form-row">
          <div class="field">
            <label id="lbl_brand">Marka / Brand</label>
            <select id="in_brand" onchange="onBrandChange()"></select>
          </div>
          <div class="field">
            <label id="lbl_model">Model</label>
            <select id="in_model" onchange="onModelChange()"></select>
          </div>
        </div>

        <div class="form-row">
          <div class="field">
            <label id="lbl_body">Ban növü</label>
            <select id="in_body" onchange="updatePrediction()">
              <option value="Sedan">Sedan</option>
              <option value="SUV">SUV</option>
              <option value="Crossover">Crossover</option>
              <option value="Coupe">Coupe</option>
              <option value="Hatchback">Hatchback</option>
            </select>
          </div>
          <div class="field">
            <label id="lbl_fuel">Yanacaq</label>
            <select id="in_fuel" onchange="onFuelChange()">
              <option value="Petrol">Petrol / Benzin</option>
              <option value="Diesel">Diesel / Dizel</option>
              <option value="Hybrid" selected>Hybrid / Hibrid</option>
              <option value="Electric">Electric / Elektrik</option>
            </select>
          </div>
        </div>

        <div class="field">
          <label id="lbl_trans">Sürətlər qutusu</label>
          <select id="in_trans" onchange="updatePrediction()">
            <option value="Automatic" selected>Automatic / Avtomat</option>
            <option value="Robot">Robot</option>
            <option value="Manual">Manual / Mexaniki</option>
          </select>
        </div>

        <div class="field">
          <label><span id="lbl_year">Buraxılış ili</span> <span class="val" id="val_year">2022</span></label>
          <input type="range" id="in_year" min="2006" max="2026" value="2022" oninput="syncSlider('year')" />
        </div>

        <div class="field">
          <label><span id="lbl_km">Yürüş (km)</span> <span class="val" id="val_km">42,000 km</span></label>
          <input type="range" id="in_km" min="0" max="340000" step="2000" value="42000" oninput="syncSlider('km')" />
        </div>

        <div class="field">
          <label><span id="lbl_hp">At gücü (HP)</span> <span class="val" id="val_hp">215 HP</span></label>
          <input type="range" id="in_hp" min="95" max="600" step="5" value="215" oninput="syncSlider('hp')" />
        </div>

        <div class="field">
          <label><span id="lbl_eng">Mühərrik həcmi (L)</span> <span class="val" id="val_eng">2.5 L</span></label>
          <input type="range" id="in_eng" min="0.0" max="5.8" step="0.1" value="2.5" oninput="syncSlider('eng')" />
        </div>

        <div class="checks">
          <label><input type="checkbox" id="in_acc" checked onchange="updatePrediction()" /> <span id="lbl_acc">Vuruqsuz (Accident-Free)</span></label>
          <label><input type="checkbox" id="in_new" onchange="updatePrediction()" /> <span id="lbl_new">Yeni (0 km)</span></label>
        </div>

        <div class="field">
          <label id="lbl_ask">Satıcının qiyməti — USD (Elanı yoxla)</label>
          <input type="number" id="in_ask" value="22000" step="500" oninput="updatePrediction()" placeholder="e.g. 24000" />
        </div>
      </div>

      <div>
        <div class="hero-price-box">
          <div>
            <div class="car-selected-pill" id="out_car_title">🚗 2022 Toyota Camry</div>
            <div style="font-size:12px; color:#94a3b8; font-weight:600;" id="txt_est_label">NEYRON ŞƏBƏKƏ QİYMƏTLƏNDİRMƏSİ (PURE NUMPY)</div>
            <div class="price-big" id="out_price_main">—</div>
            <div class="price-sub" id="out_price_range">—</div>
          </div>
          <div id="out_deal_box" class="deal-badge deal-fair">—</div>
        </div>

        <div class="charts-two">
          <div class="card">
            <h2 id="txt_dep_chart">📉 5 İllik Qiymət Proqnozu (Amortizasiya)</h2>
            <canvas id="cv_forecast" width="460" height="250"></canvas>
          </div>
          <div class="card">
            <h2 id="txt_nn_live">⚡ Canlı Neyron Aktivasiyası (96→128→64→32→1)</h2>
            <canvas id="cv_network" width="460" height="250"></canvas>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2: MARKET ANALYTICS -->
  <div id="panel_market" class="tab-panel">
    <div class="charts-two" style="margin-bottom:20px;">
      <div class="card">
        <h2>
          <span id="txt_brand_chart">🏆 Modellərə görə Median Qiymət</span>
          <select id="mkt_brand_filter" onchange="renderMarketWidgets()" style="font-size:12.5px; padding:5px 9px;"></select>
        </h2>
        <canvas id="cv_brands" width="560" height="310"></canvas>
      </div>
      <div class="card" style="max-height:382px; overflow-y:auto;">
        <h2 id="txt_tbl_title">📋 Test Seçməsində Faktiki vs Neyron Proqnoz</h2>
        <table>
          <thead>
            <tr>
              <th>Marka & Model</th>
              <th>İl • Yürüş</th>
              <th>Faktiki</th>
              <th>Proqnoz</th>
              <th>Xəta</th>
            </tr>
          </thead>
          <tbody id="tbl_samples"></tbody>
        </table>
      </div>
    </div>

    <h2 style="margin: 18px 0 10px; font-size:17px;" id="txt_gal_header">🖼️ Elmi Qrafiklər və Öyrənmə Animasiyası (outputs/)</h2>
    <div class="gallery-grid">
      <div class="gallery-item"><img src="/outputs/06_depreciation_learning.gif" alt="GIF" /><p>06. Neyron Şəbəkənin Qiymət Əyrisini Öyrənməsi (Animasiya / GIF)</p></div>
      <div class="gallery-item"><img src="/outputs/01_nn_architecture.png" alt="Arch" /><p>01. Neyron Şəbəkənin Arxitekturası / Architecture</p></div>
      <div class="gallery-item"><img src="/outputs/04_training_and_optimizers.png" alt="Opt" /><p>04. SGD vs Momentum vs Adam & Xətti Model Müqayisəsi</p></div>
      <div class="gallery-item"><img src="/outputs/05_predictions_and_showcase.png" alt="Pred" /><p>05. Faktiki vs Proqnoz Qiymətlər (R² = 99.41%)</p></div>
      <div class="gallery-item"><img src="/outputs/02_car_market_eda.png" alt="EDA" /><p>02. Avtomobil Bazarının Təhlili / Market EDA</p></div>
      <div class="gallery-item"><img src="/outputs/07_feature_importance_and_neurons.png" alt="Imp" /><p>07. Qiymətə Təsir Edən Amillər (Model, Marka, İl...)</p></div>
    </div>
  </div>

  <!-- TAB 3: LIVE TRAINING -->
  <div id="panel_train" class="tab-panel">
    <div class="grid-main">
      <div class="card">
        <h2 id="txt_tr_cfg">🧠 Hiperparametrləri Seç və Sıfırdan Öyrət</h2>
        <div class="field">
          <label>Gizli təbəqələr / Hidden Layers</label>
          <select id="tr_arch">
            <option value="64,32">[64, 32] — Yüngül / Compact</option>
            <option value="128,64,32" selected>[128, 64, 32] — Optimal Deep MLP</option>
            <option value="256,128,64">[256, 128, 64] — Geniş / Wide MLP</option>
          </select>
        </div>
        <div class="field">
          <label>Aktivasiya funksiyası / Activation</label>
          <select id="tr_act">
            <option value="relu" selected>ReLU — max(0, z)</option>
            <option value="leaky_relu">Leaky ReLU</option>
            <option value="tanh">Tanh</option>
            <option value="sigmoid">Sigmoid</option>
          </select>
        </div>
        <div class="field">
          <label>Optimizator (0-dan NumPy)</label>
          <select id="tr_opt">
            <option value="adam" selected>Adam</option>
            <option value="momentum">SGD + Momentum</option>
            <option value="sgd">SGD</option>
          </select>
        </div>
        <div class="field">
          <label><span>Learning Rate (η)</span> <span class="val" id="val_lr">0.003</span></label>
          <input type="range" id="tr_lr" min="0.0005" max="0.02" step="0.0005" value="0.003" oninput="document.getElementById('val_lr').textContent=this.value" />
        </div>
        <div class="field">
          <label><span>Epoxa sayı / Epochs</span> <span class="val" id="val_ep">80</span></label>
          <input type="range" id="tr_ep" min="20" max="140" step="10" value="80" oninput="document.getElementById('val_ep').textContent=this.value" />
        </div>
        <button class="btn-primary" id="btn_train" onclick="runLiveTraining()">🚀 Sıfırdan Öyrət / Train Neural Network</button>
        <p id="tr_status" style="margin-top:12px; font-size:13px; color:#34d399; font-weight:600;"></p>
      </div>

      <div class="charts-two">
        <div class="card">
          <h2>📉 MSE İtki Əyrisi (Train vs Val Loss)</h2>
          <canvas id="cv_tr_loss" width="460" height="270"></canvas>
        </div>
        <div class="card">
          <h2>📈 Test R² Dəqiqliyi (%)</h2>
          <canvas id="cv_tr_r2" width="460" height="270"></canvas>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let STATE = { lang: 'az', currency: 'AZN', usdToAzn: 1.70, initData: null, lastPred: null };

const I18N = {
  az: {
    app_title: "AutoNeuron AI — Neyron Şəbəkə 0-dan",
    app_sub: "12 Marka • 66 Model üzrə Xalis NumPy ilə Qiymət Təhlili və Proqnozu",
    tab_calc: "🚗 Qiymət Kalkulyatoru",
    tab_market: "📊 Bazar Analitikası (Marka & Model)",
    tab_train: "🧪 Şəbəkəni Canlı Öyrət (0-dan)",
    cfg_title: "⚙️ Avtomobilin Marka, Model və Parametrləri",
    lbl_brand: "Marka", lbl_model: "Model", lbl_body: "Ban növü", lbl_fuel: "Yanacaq növü", lbl_trans: "Sürətlər qutusu",
    lbl_year: "Buraxılış ili", lbl_km: "Yürüş (km)", lbl_hp: "At gücü (HP)", lbl_eng: "Mühərrik həcmi (L)",
    lbl_acc: "Vuruqsuz (Təmiz tarixçə)", lbl_new: "Yeni (0 km)",
    lbl_ask: "Satıcının qiyməti — USD (Elanı yoxla)",
    est_label: "NEYRON ŞƏBƏKƏ PROQNOZU (100% XALİS NUMPY)",
    range_prefix: "Ədalətli bazar aralığı: ",
    dep_chart: "📉 5 İllik Qiymət Proqnozu (Amortizasiya)",
    nn_live: "⚡ Canlı Neyron Aktivasiyası (96→128→64→32→1)",
    brand_chart: "🏆 Modellərə görə Median Qiymət",
    tbl_title: "📋 Test Seçməsində Faktiki vs Neyron Proqnoz",
    gal_header: "🖼️ Elmi Qrafiklər və Öyrənmə Animasiyası",
    tr_cfg: "🧠 Hiperparametrləri Seç və Sıfırdan Öyrət",
    btn_train: "🚀 Sıfırdan Öyrət (Pure NumPy)",
    deal_great: "🔥 Əla Təklif!", deal_fair: "✅ Normal Bazar Qiyməti", deal_high: "⚠️ Baha Qiymət",
    no_ask: "Elan qiymətini daxil edin",
    all_brands: "Bütün Markalar (Median)"
  },
  en: {
    app_title: "AutoNeuron AI — Neural Network From Scratch",
    app_sub: "Car Sales Valuation across 12 Brands & 66 Models in Pure NumPy",
    tab_calc: "🚗 Car Price Calculator",
    tab_market: "📊 Market Analytics (Brands & Models)",
    tab_train: "🧪 Train Network Live (From Scratch)",
    cfg_title: "⚙️ Brand, Model & Vehicle Specs",
    lbl_brand: "Brand", lbl_model: "Model", lbl_body: "Body Type", lbl_fuel: "Fuel Type", lbl_trans: "Transmission",
    lbl_year: "Manufacturing Year", lbl_km: "Mileage (km)", lbl_hp: "Horsepower (HP)", lbl_eng: "Engine Volume (L)",
    lbl_acc: "Accident-Free", lbl_new: "Showroom New (0 km)",
    lbl_ask: "Seller Asking Price in USD (Deal Analyzer)",
    est_label: "NEURAL NETWORK VALUATION (100% PURE NUMPY)",
    range_prefix: "Fair market range: ",
    dep_chart: "📉 5-Year Resale Depreciation Forecast",
    nn_live: "⚡ Live Neuron Activations (96→128→64→32→1)",
    brand_chart: "🏆 Median Market Price by Model",
    tbl_title: "📋 Actual vs Neural Network Predicted (Test Set)",
    gal_header: "🖼️ Generated Research Figures & Training GIF",
    tr_cfg: "🧠 Configure & Train Neural Network From Scratch",
    btn_train: "🚀 Train From Scratch (Pure NumPy)",
    deal_great: "🔥 Great Deal!", deal_fair: "✅ Fair Market Price", deal_high: "⚠️ Overpriced Listing",
    no_ask: "Enter seller asking price",
    all_brands: "All Brands (Overview)"
  }
};

function fmtMoney(usd) {
  if (STATE.currency === 'AZN') {
    return Math.round(usd * STATE.usdToAzn).toLocaleString('en-US') + ' ₼';
  }
  return '$' + Math.round(usd).toLocaleString('en-US');
}

function populateModelsForBrand(brand, preferredModel = null) {
  const modelSel = document.getElementById('in_model');
  modelSel.innerHTML = '';
  const models = (STATE.initData.brands[brand] || {}).models || [];
  models.forEach((m, idx) => {
    const opt = document.createElement('option');
    opt.value = m.name;
    opt.textContent = `${m.name} (${m.body_type})`;
    if ((preferredModel && m.name === preferredModel) || (!preferredModel && idx === 0)) {
      opt.selected = true;
    }
    modelSel.appendChild(opt);
  });
}

function onBrandChange() {
  const brand = document.getElementById('in_brand').value;
  populateModelsForBrand(brand, null);
  onModelChange();
}

function onModelChange() {
  const brand = document.getElementById('in_brand').value;
  const modelName = document.getElementById('in_model').value;
  const models = (STATE.initData.brands[brand] || {}).models || [];
  const spec = models.find(m => m.name === modelName);
  if (spec) {
    document.getElementById('in_body').value = spec.body_type;
    document.getElementById('in_fuel').value = spec.fuel_type;
    document.getElementById('in_eng').value = spec.engine_liters;
    document.getElementById('in_hp').value = spec.horsepower;
    document.getElementById('val_eng').textContent = Number(spec.engine_liters).toFixed(1) + ' L';
    document.getElementById('val_hp').textContent = spec.horsepower + ' HP';
  }
  updatePrediction();
}

function setLang(l) {
  STATE.lang = l;
  document.getElementById('lang_az').classList.toggle('active', l === 'az');
  document.getElementById('lang_en').classList.toggle('active', l === 'en');
  const t = I18N[l];
  document.getElementById('txt_app_title').textContent = t.app_title;
  document.getElementById('txt_app_sub').textContent = t.app_sub;
  document.getElementById('tab_calc').textContent = t.tab_calc;
  document.getElementById('tab_market').textContent = t.tab_market;
  document.getElementById('tab_train').textContent = t.tab_train;
  document.getElementById('txt_cfg_title').textContent = t.cfg_title;
  document.getElementById('lbl_brand').textContent = t.lbl_brand;
  document.getElementById('lbl_model').textContent = t.lbl_model;
  document.getElementById('lbl_body').textContent = t.lbl_body;
  document.getElementById('lbl_fuel').textContent = t.lbl_fuel;
  document.getElementById('lbl_trans').textContent = t.lbl_trans;
  document.getElementById('lbl_year').textContent = t.lbl_year;
  document.getElementById('lbl_km').textContent = t.lbl_km;
  document.getElementById('lbl_hp').textContent = t.lbl_hp;
  document.getElementById('lbl_eng').textContent = t.lbl_eng;
  document.getElementById('lbl_acc').textContent = t.lbl_acc;
  document.getElementById('lbl_new').textContent = t.lbl_new;
  document.getElementById('lbl_ask').textContent = t.lbl_ask;
  document.getElementById('txt_est_label').textContent = t.est_label;
  document.getElementById('txt_dep_chart').textContent = t.dep_chart;
  document.getElementById('txt_nn_live').textContent = t.nn_live;
  document.getElementById('txt_brand_chart').textContent = t.brand_chart;
  document.getElementById('txt_tbl_title').textContent = t.tbl_title;
  document.getElementById('txt_gal_header').textContent = t.gal_header;
  document.getElementById('txt_tr_cfg').textContent = t.tr_cfg;
  document.getElementById('btn_train').textContent = t.btn_train;
  const fOpt0 = document.querySelector('#mkt_brand_filter option[value="ALL"]');
  if (fOpt0) fOpt0.textContent = t.all_brands;
  renderPredictionUI();
  renderMarketWidgets();
}

function setCurrency(c) {
  STATE.currency = c;
  document.getElementById('cur_azn').classList.toggle('active', c === 'AZN');
  document.getElementById('cur_usd').classList.toggle('active', c === 'USD');
  renderPredictionUI();
  renderMarketWidgets();
}

function switchTab(name, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('panel_' + name).classList.add('active');
  btn.classList.add('active');
  if (name === 'market') renderMarketWidgets();
}

function syncSlider(which) {
  if (which === 'year') document.getElementById('val_year').textContent = document.getElementById('in_year').value;
  if (which === 'km') document.getElementById('val_km').textContent = Number(document.getElementById('in_km').value).toLocaleString() + ' km';
  if (which === 'hp') document.getElementById('val_hp').textContent = document.getElementById('in_hp').value + ' HP';
  if (which === 'eng') document.getElementById('val_eng').textContent = Number(document.getElementById('in_eng').value).toFixed(1) + ' L';
  updatePrediction();
}

function onFuelChange() {
  const f = document.getElementById('in_fuel').value;
  if (f === 'Electric') {
    document.getElementById('in_eng').value = 0;
    document.getElementById('val_eng').textContent = '0.0 L';
  } else if (Number(document.getElementById('in_eng').value) === 0) {
    document.getElementById('in_eng').value = 2.0;
    document.getElementById('val_eng').textContent = '2.0 L';
  }
  updatePrediction();
}

function applyPreset(brand, model, body, fuel, trans, year, km, eng, hp, acc, isNew, ask) {
  document.getElementById('in_brand').value = brand;
  populateModelsForBrand(brand, model);
  document.getElementById('in_body').value = body;
  document.getElementById('in_fuel').value = fuel;
  document.getElementById('in_trans').value = trans;
  document.getElementById('in_year').value = year;
  document.getElementById('in_km').value = km;
  document.getElementById('in_eng').value = eng;
  document.getElementById('in_hp').value = hp;
  document.getElementById('in_acc').checked = !!acc;
  document.getElementById('in_new').checked = !!isNew;
  document.getElementById('in_ask').value = ask;
  syncSlider('year'); syncSlider('km'); syncSlider('hp'); syncSlider('eng');
}

async function updatePrediction() {
  const askRaw = document.getElementById('in_ask').value;
  const payload = {
    brand: document.getElementById('in_brand').value,
    model: document.getElementById('in_model').value,
    body_type: document.getElementById('in_body').value,
    fuel_type: document.getElementById('in_fuel').value,
    transmission: document.getElementById('in_trans').value,
    year: Number(document.getElementById('in_year').value),
    mileage_km: Number(document.getElementById('in_km').value),
    engine_liters: Number(document.getElementById('in_eng').value),
    horsepower: Number(document.getElementById('in_hp').value),
    accident_free: document.getElementById('in_acc').checked ? 1 : 0,
    is_new: document.getElementById('in_new').checked ? 1 : 0,
    asking_price_usd: askRaw ? Number(askRaw) : null
  };
  const res = await fetch('/api/predict', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
  STATE.lastPred = await res.json();
  renderPredictionUI();
}

function renderPredictionUI() {
  const d = STATE.lastPred;
  if (!d) return;
  const t = I18N[STATE.lang];
  document.getElementById('out_car_title').textContent = '🚗 ' + d.car_title;
  const altStr = STATE.currency === 'AZN' ? ('$' + d.pred_usd.toLocaleString('en-US')) : (d.pred_azn.toLocaleString('en-US') + ' ₼');
  document.getElementById('out_price_main').textContent = fmtMoney(d.pred_usd) + '  (' + altStr + ')';
  document.getElementById('out_price_range').textContent = t.range_prefix + fmtMoney(d.low_usd) + ' — ' + fmtMoney(d.high_usd);

  const box = document.getElementById('out_deal_box');
  if (d.deal) {
    box.className = 'deal-badge deal-' + (d.deal.status === 'great' ? 'great' : (d.deal.status === 'fair' ? 'fair' : 'high'));
    const label = d.deal.status === 'great' ? t.deal_great : (d.deal.status === 'fair' ? t.deal_fair : t.deal_high);
    const sign = d.deal.diff_pct > 0 ? '+' : '';
    box.innerHTML = `${label}<div style="font-size:11.5px; margin-top:3px; opacity:0.9;">${fmtMoney(d.deal.asking_usd)} (${sign}${d.deal.diff_pct}%)</div>`;
  } else {
    box.className = 'deal-badge deal-fair';
    box.textContent = t.no_ask;
  }

  drawForecastChart(d.forecast);
  drawNetworkGraph(d.layer_activations);
}

function drawForecastChart(forecast) {
  const cv = document.getElementById('cv_forecast');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);

  const vals = forecast.map(f => STATE.currency === 'AZN' ? f.azn : f.usd);
  const maxV = Math.max(...vals) * 1.12;
  const minV = Math.min(...vals) * 0.82;
  const padL = 68, padR = 22, padT = 24, padB = 34;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  ctx.strokeStyle = 'rgba(148,163,184,0.18)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = padT + (plotH * i) / 4;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    const v = maxV - ((maxV - minV) * i) / 4;
    ctx.fillStyle = '#94a3b8'; ctx.font = '11px sans-serif';
    ctx.fillText(STATE.currency === 'AZN' ? Math.round(v/1000)+'k ₼' : '$'+Math.round(v/1000)+'k', 8, y + 4);
  }

  const pts = vals.map((v, idx) => ({
    x: padL + (plotW * idx) / (vals.length - 1),
    y: padT + plotH * (1 - (v - minV) / (maxV - minV + 1e-6)),
    lbl: forecast[idx].label,
    val: v
  }));

  const grad = ctx.createLinearGradient(0, padT, 0, H - padB);
  grad.addColorStop(0, 'rgba(56,189,248,0.38)');
  grad.addColorStop(1, 'rgba(56,189,248,0.0)');
  ctx.beginPath();
  ctx.moveTo(pts[0].x, H - padB);
  pts.forEach(p => ctx.lineTo(p.x, p.y));
  ctx.lineTo(pts[pts.length - 1].x, H - padB);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  pts.forEach((p, i) => i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 3; ctx.stroke();

  pts.forEach(p => {
    ctx.beginPath(); ctx.arc(p.x, p.y, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = '#34d399'; ctx.fill();
    ctx.fillStyle = '#e2e8f0'; ctx.font = '11px sans-serif';
    ctx.fillText(p.lbl, p.x - 10, H - 12);
  });
}

function drawNetworkGraph(layers) {
  const cv = document.getElementById('cv_network');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);

  const xs = [46, 145, 245, 345, 420];
  const colors = ['#38bdf8', '#818cf8', '#c084fc', '#f472b6', '#34d399'];
  const coords = layers.map((acts, li) => {
    const n = acts.length;
    return acts.map((a, ni) => ({
      x: xs[li],
      y: n === 1 ? H / 2 : 26 + ((H - 52) * ni) / (n - 1),
      a: a
    }));
  });

  for (let l = 0; l < coords.length - 1; l++) {
    coords[l].forEach(n1 => {
      coords[l + 1].forEach(n2 => {
        const strength = 0.06 + 0.42 * (n1.a * n2.a);
        ctx.strokeStyle = `rgba(96, 165, 250, ${strength.toFixed(2)})`;
        ctx.lineWidth = 0.9 + 1.2 * n1.a * n2.a;
        ctx.beginPath(); ctx.moveTo(n1.x, n1.y); ctx.lineTo(n2.x, n2.y); ctx.stroke();
      });
    });
  }

  coords.forEach((layerNodes, li) => {
    layerNodes.forEach(nd => {
      const r = li === coords.length - 1 ? 12 : 6.5;
      ctx.beginPath(); ctx.arc(nd.x, nd.y, r, 0, Math.PI * 2);
      ctx.fillStyle = colors[li];
      ctx.globalAlpha = 0.32 + 0.68 * nd.a;
      ctx.fill();
      ctx.globalAlpha = 1.0;
      ctx.strokeStyle = '#f8fafc'; ctx.lineWidth = 1.2; ctx.stroke();
    });
  });
}

function renderMarketWidgets() {
  if (!STATE.initData) return;
  const filterBrand = document.getElementById('mkt_brand_filter').value || 'ALL';
  const cv = document.getElementById('cv_brands');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);

  let bars = [];
  if (filterBrand === 'ALL') {
    bars = STATE.initData.brand_stats.map(s => ({ label: s.brand, usd: s.median_usd }));
  } else {
    bars = STATE.initData.model_stats
      .filter(s => s.brand === filterBrand)
      .map(s => ({ label: s.model, usd: s.median_usd }));
  }

  const maxU = Math.max(...bars.map(b => b.usd), 1) * 1.15;
  const rowH = Math.min(42, (H - 24) / Math.max(bars.length, 1));
  bars.forEach((b, i) => {
    const y = 12 + i * rowH;
    const barW = ((W - 220) * b.usd) / maxU;
    ctx.fillStyle = '#e2e8f0'; ctx.font = '12px sans-serif';
    ctx.fillText(b.label, 10, y + rowH * 0.65);
    ctx.fillStyle = filterBrand === 'ALL' ? '#6366f1' : '#10b981';
    ctx.fillRect(150, y + 4, barW, Math.max(10, rowH - 9));
    ctx.fillStyle = '#38bdf8'; ctx.font = 'bold 11.5px sans-serif';
    ctx.fillText(fmtMoney(b.usd), 158 + barW, y + rowH * 0.65);
  });

  const rows = filterBrand === 'ALL'
    ? STATE.initData.sample_listings.slice(0, 25)
    : STATE.initData.sample_listings.filter(r => r.brand === filterBrand);

  const tbody = document.getElementById('tbl_samples');
  tbody.innerHTML = rows.map(r => `
    <tr>
      <td><b>${r.brand} ${r.model}</b><br><span style="color:#94a3b8;font-size:11px;">${r.body_type} • ${r.fuel_type} • ${r.horsepower} HP</span></td>
      <td>${r.year} • ${(r.mileage_km/1000).toFixed(0)}k km</td>
      <td>${fmtMoney(r.actual_usd)}</td>
      <td style="color:#34d399;font-weight:700;">${fmtMoney(r.pred_usd)}</td>
      <td>${r.err_pct}%</td>
    </tr>
  `).join('');
}

async function runLiveTraining() {
  const statusEl = document.getElementById('tr_status');
  statusEl.textContent = STATE.lang === 'az' ? '⏳ Neyron şəbəkə 0-dan öyrədilir...' : '⏳ Training neural network from scratch...';
  const hidden = document.getElementById('tr_arch').value.split(',').map(Number);
  const payload = {
    hidden_layers: hidden,
    activation: document.getElementById('tr_act').value,
    optimizer: document.getElementById('tr_opt').value,
    lr: Number(document.getElementById('tr_lr').value),
    epochs: Number(document.getElementById('tr_ep').value)
  };
  const res = await fetch('/api/train_live', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
  const data = await res.json();
  statusEl.textContent = `✅ [${data.layer_sizes.join('→')}] (${data.n_params.toLocaleString()} params) • R²: ${data.final_r2_pct}% • MAE: ${fmtMoney(data.final_mae_usd)} • MAPE: ${data.final_mape_pct}%`;

  drawLineSeries('cv_tr_loss', [
    { vals: data.train_loss, col: '#38bdf8', lbl: 'Train Loss' },
    { vals: data.val_loss, col: '#f43f5e', lbl: 'Val Loss' }
  ]);
  drawLineSeries('cv_tr_r2', [
    { vals: data.val_r2, col: '#10b981', lbl: 'Val R² (%)' }
  ]);
}

function drawLineSeries(canvasId, seriesList) {
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const all = seriesList.flatMap(s => s.vals);
  const minV = Math.min(...all), maxV = Math.max(...all);
  const padL = 52, padR = 18, padT = 22, padB = 28;
  const pW = W - padL - padR, pH = H - padT - padB;

  for (let i = 0; i <= 4; i++) {
    const y = padT + (pH * i) / 4;
    ctx.strokeStyle = 'rgba(148,163,184,0.16)';
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    const v = maxV - ((maxV - minV) * i) / 4;
    ctx.fillStyle = '#94a3b8'; ctx.font = '10.5px sans-serif';
    ctx.fillText(v.toFixed(v > 10 ? 1 : 3), 6, y + 4);
  }

  seriesList.forEach((s, si) => {
    ctx.beginPath();
    s.vals.forEach((v, idx) => {
      const x = padL + (pW * idx) / Math.max(1, s.vals.length - 1);
      const y = padT + pH * (1 - (v - minV) / (maxV - minV + 1e-8));
      idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.strokeStyle = s.col; ctx.lineWidth = 2.4; ctx.stroke();
    ctx.fillStyle = s.col; ctx.font = 'bold 11.5px sans-serif';
    ctx.fillText(s.lbl, padL + si * 110, 15);
  });
}

async function boot() {
  const res = await fetch('/api/init');
  STATE.initData = await res.json();
  STATE.usdToAzn = STATE.initData.usd_to_azn;
  if (STATE.initData.metrics.r2) {
    document.getElementById('kpi_r2').textContent = 'R²: ' + (STATE.initData.metrics.r2 * 100).toFixed(2) + '%';
    document.getElementById('kpi_mape').textContent = 'MAPE: ' + STATE.initData.metrics.mape_pct.toFixed(2) + '%';
  }
  const sel = document.getElementById('in_brand');
  const mktSel = document.getElementById('mkt_brand_filter');
  const optAll = document.createElement('option');
  optAll.value = 'ALL';
  optAll.textContent = I18N[STATE.lang].all_brands;
  mktSel.appendChild(optAll);

  Object.keys(STATE.initData.brands).forEach(b => {
    const opt = document.createElement('option');
    opt.value = b; opt.textContent = b;
    if (b === 'Toyota') opt.selected = true;
    sel.appendChild(opt);

    const optM = document.createElement('option');
    optM.value = b; optM.textContent = b + ' — Modellər';
    mktSel.appendChild(optM);
  });

  populateModelsForBrand('Toyota', 'Camry');
  await updatePrediction();
  runLiveTraining();
}
boot();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


if __name__ == "__main__":
    port = 8050
    url = f"http://127.0.0.1:{port}"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        already_running = s.connect_ex(("127.0.0.1", port)) == 0
    if already_running:
        print(f"AutoNeuron AI is already running! Opening {url} ...")
        webbrowser.open(url)
    else:
        print(f"AutoNeuron AI running at: {url}")
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
