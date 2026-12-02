"""
Avtomobil Qiymətlərinin Neyron Şəbəkə ilə Təhlili və Proqnozlaşdırılması (0-dan NumPy)
Car Sales Analysis & Price Prediction via Neural Network From Scratch
======================================================================================
Trains our pure-NumPy Multi-Layer Perceptron on 3,200 automotive listings, compares
optimizers & linear baselines, and exports bilingual (AZ / EN) visualizations + GIF.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from car_data import (
    BRAND_SPECS,
    CATEGORICAL_COLS,
    CURRENT_YEAR,
    NUMERIC_COLS,
    USD_TO_AZN,
    generate_car_sales_dataset,
)
from neural_net import (
    Activation,
    NeuralNetworkFromScratch,
    TabularCarPreprocessor,
    mae_np,
    mape_np,
    r2_score_np,
    rmse_np,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "car_sales.csv"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# DejaVu Sans cleanly renders all Azerbaijani glyphs (ə, Ə, ş, ç, ğ, ö, ü, ı, İ) & math symbols
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def plot_architecture_diagram(n_features: int) -> Path:
    """01. Visual diagram of our Car Price MLP built from scratch."""
    fig, ax = plt.subplots(figsize=(12.5, 6.2), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    specs = [
        {"x": 1.3, "n": 6, "title": "Giriş Təbəqəsi\n(Input Layer)", "sub": f"{n_features} əlamət / features\n(Brand, Model, Year, KM...)", "color": "#38bdf8"},
        {"x": 3.8, "n": 8, "title": "Gizli Təbəqə 1\n(Hidden Layer 1)", "sub": "128 neyron • ReLU\nHe Init", "color": "#818cf8"},
        {"x": 6.2, "n": 7, "title": "Gizli Təbəqə 2\n(Hidden Layer 2)", "sub": "64 neyron • ReLU\nHe Init", "color": "#c084fc"},
        {"x": 8.4, "n": 5, "title": "Gizli Təbəqə 3\n(Hidden Layer 3)", "sub": "32 neyron • ReLU\nHe Init", "color": "#f472b6"},
        {"x": 10.2, "n": 1, "title": "Çıxış / Output\n(Car Price)", "sub": "Linear → Qiymət\n($ USD / AZN)", "color": "#34d399"},
    ]

    positions = []
    for sp in specs:
        ys = [3.1] if sp["n"] == 1 else np.linspace(1.35, 4.85, sp["n"])
        positions.append([(sp["x"], float(y)) for y in ys])

    rng = np.random.default_rng(11)
    for l_i in range(len(positions) - 1):
        for (x1, y1) in positions[l_i]:
            for (x2, y2) in positions[l_i + 1]:
                alpha = rng.uniform(0.10, 0.42)
                col = "#60a5fa" if rng.random() > 0.35 else "#fb7185"
                ax.plot([x1, x2], [y1, y2], color=col, alpha=alpha, lw=1.05, zorder=1)

    in_labels = ["Brand", "Model", "Year", "KM", "HP", "..."]
    for l_i, (sp, coords) in enumerate(zip(specs, positions)):
        for idx, (x, y) in enumerate(coords):
            radius = 0.30 if sp["n"] == 1 else 0.19
            circle = plt.Circle((x, y), radius, facecolor=sp["color"], edgecolor="#f8fafc", lw=1.7, zorder=3)
            ax.add_patch(circle)
            if l_i == 0:
                ax.text(x - 0.32, y, in_labels[idx], color="#e2e8f0", fontsize=8.5, ha="right", va="center")
            elif l_i == len(specs) - 1:
                ax.text(x, y, "$", color="#0f172a", fontsize=13, fontweight="bold", ha="center", va="center", zorder=4)

        ax.text(sp["x"], 5.62, sp["title"], color="#f8fafc", fontsize=10.5, fontweight="bold", ha="center", va="center")
        ax.text(sp["x"], 0.65, sp["sub"], color="#cbd5e1", fontsize=8.8, ha="center", va="center")

    ax.text(
        5.7, 6.28,
        "İrəli Yayılma / Forward Pass:   Z = A · W + b,   A = ReLU(Z)   →   y_hat = log(Price + 1)",
        color="#38bdf8", fontsize=10.5, fontweight="bold", ha="center", va="center",
    )
    ax.annotate("", xy=(9.9, 6.0), xytext=(1.5, 6.0), arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=2.0))
    ax.annotate("", xy=(1.5, 0.22), xytext=(9.9, 0.22), arrowprops=dict(arrowstyle="->", color="#fb7185", lw=2.0, ls="--"))
    ax.text(
        5.7, 0.04,
        "Əks Yayılma / Backpropagation (Pure NumPy):   dL/dW = Aᵀ · delta + lambda·W   (Adam Optimizer)",
        color="#fb7185", fontsize=10.0, fontweight="bold", ha="center", va="center",
    )

    out = OUTPUTS_DIR / "01_nn_architecture.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return out


def plot_car_market_eda(df: pd.DataFrame) -> Path:
    """02. Car Market Exploratory Data Analysis (AZ / EN)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), dpi=150)
    fig.suptitle(
        "Avtomobil Bazarının Təhlili / Car Sales Market Exploratory Analysis (N = 3,200)",
        fontsize=14, fontweight="bold", y=0.99,
    )

    # 1. Median & IQR Price by Brand
    ax1 = axes[0, 0]
    brand_stats = df.groupby("brand")["price_usd"].agg(["median", lambda s: np.percentile(s, 25), lambda s: np.percentile(s, 75)])
    brand_stats.columns = ["median", "q25", "q75"]
    brand_stats = brand_stats.sort_values("median", ascending=True)
    y_pos = np.arange(len(brand_stats))
    colors = plt.cm.viridis(np.linspace(0.25, 0.9, len(brand_stats)))
    ax1.barh(y_pos, brand_stats["median"], color=colors, height=0.68, alpha=0.92)
    ax1.errorbar(
        brand_stats["median"], y_pos,
        xerr=[brand_stats["median"] - brand_stats["q25"], brand_stats["q75"] - brand_stats["median"]],
        fmt="none", ecolor="#1e293b", elinewidth=1.4, capsize=3,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(brand_stats.index, fontsize=9.5)
    ax1.set_xlabel("Qiymət / Price ($ USD)")
    ax1.set_title("Markalara görə Median Qiymət / Median Price by Brand", fontweight="bold", fontsize=11)
    ax1.grid(axis="x", alpha=0.25)

    # 2. Nonlinear Depreciation by Year
    ax2 = axes[0, 1]
    tier_map = {b: spec["tier"] for b, spec in BRAND_SPECS.items()}
    df_temp = df.assign(tier=df["brand"].map(tier_map))
    tier_palette = {
        "Ultra-Luxury": ("#e11d48", "Ultra-Luxury (Porsche, Land Rover)"),
        "Luxury": ("#7c3aed", "Luxury (Mercedes, BMW, Lexus, Audi)"),
        "Mass-Reliable": ("#059669", "Reliable (Toyota)"),
        "Mass-Market": ("#2563eb", "Mass-Market (Hyundai, Kia, VW, Ford)"),
        "Budget": ("#d97706", "Budget (Chevrolet)"),
    }
    for tier_key, (col, lbl) in tier_palette.items():
        sub = df_temp[df_temp["tier"] == tier_key]
        yearly = sub.groupby("year")["price_usd"].median().sort_index()
        ax2.plot(yearly.index, yearly.values, marker="o", ms=4, lw=2.2, color=col, label=lbl)
    ax2.set_title("İlə görə Qeyri-xətti Amortizasiya / Nonlinear Depreciation by Year", fontweight="bold", fontsize=11)
    ax2.set_xlabel("Buraxılış ili / Year")
    ax2.set_ylabel("Median Qiymət / Price ($ USD)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.2, loc="upper left")

    # 3. Mileage vs Price scatter
    ax3 = axes[1, 0]
    sc = ax3.scatter(
        df["mileage_km"] / 1000.0, df["price_usd"],
        c=df["year"], cmap="plasma", alpha=0.52, s=16, edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax3, pad=0.02)
    cbar.set_label("Buraxılış ili / Year", fontsize=9)
    ax3.set_title("Yürüş və Qiymət Əlaqəsi / Mileage vs Market Price", fontweight="bold", fontsize=11)
    ax3.set_xlabel("Yürüş / Mileage (×1,000 km)")
    ax3.set_ylabel("Qiymət / Price ($ USD)")
    ax3.grid(True, alpha=0.25)

    # 4. Horsepower vs Price by Body Type
    ax4 = axes[1, 1]
    body_cols = {"SUV": "#2563eb", "Sedan": "#10b981", "Coupe": "#f43f5e", "Crossover": "#8b5cf6", "Hatchback": "#f59e0b"}
    for b_type, col in body_cols.items():
        sub = df[df["body_type"] == b_type]
        ax4.scatter(sub["horsepower"], sub["price_usd"], color=col, alpha=0.5, s=18, label=b_type)
    ax4.set_title("At Gücü və Ban Növü / Horsepower & Body Type vs Price", fontweight="bold", fontsize=11)
    ax4.set_xlabel("At gücü / Horsepower (HP)")
    ax4.set_ylabel("Qiymət / Price ($ USD)")
    ax4.grid(True, alpha=0.25)
    ax4.legend(fontsize=8.8)

    out = OUTPUTS_DIR / "02_car_market_eda.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_activations_and_gradcheck(X_sample: np.ndarray, y_sample: np.ndarray) -> Tuple[Path, dict]:
    """03. Activation functions + Numerical Gradient Check verification."""
    check_net = NeuralNetworkFromScratch(
        layer_sizes=[X_sample.shape[1], 16, 8, 1],
        hidden_activation="tanh",
        task="regression",
        l2_lambda=1e-3,
        seed=7,
    )
    grad_report = check_net.gradient_check(X_sample[:10], y_sample[:10])

    fig = plt.figure(figsize=(14, 5.2), dpi=150)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.0])

    z = np.linspace(-4, 4, 300)
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(z, Activation.relu(z), lw=2.5, color="#10b981", label="ReLU(z)")
    ax1.plot(z, Activation.leaky_relu(z, 0.08), lw=2.0, ls="--", color="#f59e0b", label="LeakyReLU(z)")
    ax1.plot(z, Activation.tanh(z), lw=2.2, color="#6366f1", label="Tanh(z)")
    ax1.plot(z, Activation.sigmoid(z), lw=2.2, color="#ec4899", label="Sigmoid(z)")
    ax1.axhline(0, color="#94a3b8", lw=0.8)
    ax1.axvline(0, color="#94a3b8", lw=0.8)
    ax1.set_title("Aktivasiya Funksiyaları / Activations f(z)", fontweight="bold")
    ax1.set_ylim(-1.3, 3.2)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.5)

    ax2 = fig.add_subplot(gs[1])
    ax2.plot(z, Activation.relu_deriv(z), lw=2.4, color="#10b981", label="ReLU'(z)")
    ax2.plot(z, Activation.tanh_deriv(z), lw=2.2, color="#6366f1", label="Tanh'(z)")
    ax2.plot(z, Activation.sigmoid_deriv(z), lw=2.2, color="#ec4899", label="Sigmoid'(z)")
    ax2.set_title("Analitik Törəmələr / Derivatives f'(z) (Backprop)", fontweight="bold")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.5)

    ax3 = fig.add_subplot(gs[2])
    layers_lbl = ["Layer 1\n(W1, b1)", "Layer 2\n(W2, b2)", "Layer 3\n(W3, b3)"]
    errs = [grad_report["layer_1"], grad_report["layer_2"], grad_report["layer_3"]]
    bars = ax3.bar(layers_lbl, errs, color=["#3b82f6", "#8b5cf6", "#10b981"], width=0.52)
    ax3.set_yscale("log")
    ax3.axhline(1e-7, color="#ef4444", ls="--", lw=1.5, label="Hədd / Threshold (1e-7)")
    ax3.set_ylim(1e-12, 1e-5)
    ax3.set_title("Qradiyent Yoxlaması / Gradient Check", fontweight="bold")
    ax3.set_ylabel("Nisbi xəta / Relative Error (log)")
    for b, val in zip(bars, errs):
        ax3.text(b.get_x() + b.get_width() / 2, val * 2.2, f"{val:.1e}", ha="center", fontsize=8.5, fontweight="bold")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=8.5)

    out = OUTPUTS_DIR / "03_activations_and_gradcheck.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out, grad_report


def train_models_and_visualize(df: pd.DataFrame) -> dict:
    """Trains Linear baseline, SGD/Momentum/Adam networks, and our main Deep Car Price MLP."""
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(df))
    n_train = int(0.80 * len(df))
    train_df = df.iloc[idx[:n_train]].reset_index(drop=True)
    test_df = df.iloc[idx[n_train:]].reset_index(drop=True)

    train_records = train_df[NUMERIC_COLS + CATEGORICAL_COLS].to_dict(orient="records")
    test_records = test_df[NUMERIC_COLS + CATEGORICAL_COLS].to_dict(orient="records")
    y_train_usd = train_df["price_usd"].to_numpy(dtype=np.float64)
    y_test_usd = test_df["price_usd"].to_numpy(dtype=np.float64)

    prep = TabularCarPreprocessor(NUMERIC_COLS, CATEGORICAL_COLS)
    prep.fit(train_records, y_train_usd)

    X_train = prep.transform_X(train_records)
    X_test = prep.transform_X(test_records)
    y_train_scaled = prep.transform_y(y_train_usd)
    y_test_scaled = prep.transform_y(y_test_usd)

    n_in = X_train.shape[1]
    p1 = plot_architecture_diagram(n_in)
    p2 = plot_car_market_eda(df)
    p3, grad_report = plot_activations_and_gradcheck(X_train, y_train_scaled)

    # 1. Linear Baseline (0 hidden layers -> pure linear regression in log-space / raw USD)
    # Compare against direct USD linear model to show why nonlinear hidden layers matter!
    X_tr_bias = np.c_[np.ones(len(X_train)), X_train]
    X_te_bias = np.c_[np.ones(len(X_test)), X_test]
    w_lin = np.linalg.pinv(X_tr_bias.T @ X_tr_bias + 1e-2 * np.eye(X_tr_bias.shape[1])) @ (X_tr_bias.T @ y_train_usd)
    pred_lin_usd = np.maximum(2500.0, X_te_bias @ w_lin)
    lin_r2 = r2_score_np(y_test_usd, pred_lin_usd)
    lin_mae = mae_np(y_test_usd, pred_lin_usd)

    # 2. Optimizer comparison (SGD vs Momentum vs Adam)
    opt_histories = {}
    for label, opt_name, lr, col in [
        ("SGD (lr=0.015)", "sgd", 0.015, "#ef4444"),
        ("SGD + Momentum (lr=0.008)", "momentum", 0.008, "#f59e0b"),
        ("Adam 0-dan / From Scratch (lr=0.003)", "adam", 0.003, "#10b981"),
    ]:
        m_opt = NeuralNetworkFromScratch(
            layer_sizes=[n_in, 128, 64, 32, 1],
            hidden_activation="relu",
            task="regression",
            optimizer_name=opt_name,
            lr=lr,
            l2_lambda=1e-4,
            seed=42,
        )
        m_opt.fit(X_train, y_train_scaled, X_val=X_test, y_val=y_test_scaled, epochs=110, batch_size=32)
        opt_histories[label] = (m_opt.history, col)

    # 3. Main Production Deep Neural Network From Scratch (with snapshots for animation)
    snap_epochs = [0, 1, 3, 6, 12, 22, 40, 70, 105, 140]
    mlp = NeuralNetworkFromScratch(
        layer_sizes=[n_in, 128, 64, 32, 1],
        hidden_activation="relu",
        task="regression",
        optimizer_name="adam",
        lr=0.0028,
        l2_lambda=1.2e-4,
        seed=42,
    )
    snapshots = mlp.fit(
        X_train, y_train_scaled,
        X_val=X_test, y_val=y_test_scaled,
        epochs=140, batch_size=32,
        snapshot_epochs=snap_epochs,
        verbose=True,
    )

    pred_test_scaled = mlp.predict(X_test)
    pred_test_usd = prep.inverse_transform_y(pred_test_scaled)
    mlp_r2 = r2_score_np(y_test_usd, pred_test_usd)
    mlp_mae = mae_np(y_test_usd, pred_test_usd)
    mlp_rmse = rmse_np(y_test_usd, pred_test_usd)
    mlp_mape = mape_np(y_test_usd, pred_test_usd)

    # Save model + preprocessor + dataset stats for app.py and notebook
    mlp.save(
        MODELS_DIR / "car_price_mlp.npz",
        extra_meta={
            "preprocessor": prep.to_dict(),
            "metrics": {
                "r2": mlp_r2,
                "mae_usd": mlp_mae,
                "mae_azn": mlp_mae * USD_TO_AZN,
                "rmse_usd": mlp_rmse,
                "mape_pct": mlp_mape,
                "linear_r2": lin_r2,
                "linear_mae_usd": lin_mae,
                "grad_check_error": grad_report["max_relative_error"],
                "n_train": len(train_df),
                "n_test": len(test_df),
                "n_parameters": mlp.count_parameters(),
            },
        },
    )

    # --- Chart 04: Training Dynamics, Optimizer Comparison & Linear vs Deep NN ---
    fig4, axes4 = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)
    fig4.suptitle(
        "Neyron Şəbəkənin Öyrənmə Dinamikası / Training Convergence & Baseline Comparison",
        fontsize=13.5, fontweight="bold", y=1.02,
    )

    ep_main = np.arange(1, len(mlp.history["train_loss"]) + 1)
    axes4[0].plot(ep_main, mlp.history["train_loss"], color="#2563eb", lw=2.2, label="Train MSE Loss")
    axes4[0].plot(ep_main, mlp.history["val_loss"], color="#f43f5e", lw=2.2, ls="--", label="Val MSE Loss")
    axes4[0].set_yscale("log")
    axes4[0].set_title("İtki Funksiyası / MSE Loss (log scale)", fontweight="bold")
    axes4[0].set_xlabel("Epoxa / Epoch")
    axes4[0].set_ylabel("Loss")
    axes4[0].grid(True, alpha=0.25)
    axes4[0].legend()

    ep_opt = np.arange(1, 111)
    for lbl, (hist, col) in opt_histories.items():
        axes4[1].plot(ep_opt, np.clip(hist["val_metric"], 0.4, 1.0) * 100.0, color=col, lw=2.2, label=lbl)
    axes4[1].set_title("Optimizatorların Müqayisəsi / Val R² (%) ↑", fontweight="bold")
    axes4[1].set_xlabel("Epoxa / Epoch")
    axes4[1].set_ylabel("R² Dəqiqliyi / R² Score (%)")
    axes4[1].grid(True, alpha=0.25)
    axes4[1].legend(fontsize=8.5, loc="lower right")

    models_cmp = ["Xətti Model\n(Linear Baseline)", "Neyron Şəbəkə 0-dan\n(Deep MLP NumPy)"]
    r2_vals = [lin_r2 * 100.0, mlp_r2 * 100.0]
    mae_vals = [lin_mae, mlp_mae]
    x_b = np.arange(2)
    b1 = axes4[2].bar(x_b - 0.17, r2_vals, width=0.32, color="#10b981", label="R² Score (%) ↑")
    ax4_twin = axes4[2].twinx()
    b2 = ax4_twin.bar(x_b + 0.17, mae_vals, width=0.32, color="#6366f1", label="MAE Xəta ($ USD) ↓")
    axes4[2].set_xticks(x_b)
    axes4[2].set_xticklabels(models_cmp, fontsize=9.5, fontweight="bold")
    axes4[2].set_ylim(0, 112)
    axes4[2].set_ylabel("R² (%)", color="#059669", fontweight="bold")
    ax4_twin.set_ylabel("Orta Xəta / MAE ($ USD)", color="#4f46e5", fontweight="bold")
    ax4_twin.set_ylim(0, max(mae_vals) * 1.32)
    axes4[2].set_title("Niyə Neyron Şəbəkə? / Linear vs Deep MLP", fontweight="bold")
    for bar, v in zip(b1, r2_vals):
        axes4[2].text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold", color="#059669")
    for bar, v in zip(b2, mae_vals):
        ax4_twin.text(bar.get_x() + bar.get_width() / 2, v + 140, f"${v:,.0f}", ha="center", fontsize=9, fontweight="bold", color="#4f46e5")

    p4 = OUTPUTS_DIR / "04_training_and_optimizers.png"
    fig4.tight_layout()
    fig4.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig4)

    # --- Chart 05: Actual vs Predicted Scatter + Error Histogram + Real Vehicle Cards ---
    fig5 = plt.figure(figsize=(15.5, 6.2), dpi=150)
    gs5 = fig5.add_gridspec(1, 3, width_ratios=[1.15, 0.95, 1.35])
    fig5.suptitle(
        f"Proqnozların Vizual Nəticəsi / Car Price Prediction Results (R² = {mlp_r2*100:.2f}%, MAE = ${mlp_mae:,.0f} | MAPE = {mlp_mape:.2f}%)",
        fontsize=13, fontweight="bold", y=1.01,
    )

    ax5_sc = fig5.add_subplot(gs5[0])
    max_p = float(max(y_test_usd.max(), pred_test_usd.max()) * 1.04)
    ax5_sc.plot([0, max_p], [0, max_p], ls="--", lw=1.8, color="#ef4444", label="İdeal xətt / Ideal (y = x)")
    ax5_sc.scatter(y_test_usd, pred_test_usd, alpha=0.55, s=22, c="#2563eb", edgecolors="white", lw=0.3)
    ax5_sc.set_xlim(2000, max_p)
    ax5_sc.set_ylim(2000, max_p)
    ax5_sc.set_xlabel("Faktiki Bazar Qiyməti / Actual Price ($)")
    ax5_sc.set_ylabel("Neyron Şəbəkə Proqnozu / Predicted ($)")
    ax5_sc.set_title("Faktiki vs Proqnoz / Actual vs Predicted", fontweight="bold")
    ax5_sc.grid(True, alpha=0.25)
    ax5_sc.legend()

    ax5_err = fig5.add_subplot(gs5[1])
    pct_err = (pred_test_usd - y_test_usd) / y_test_usd * 100.0
    ax5_err.hist(pct_err, bins=32, color="#8b5cf6", edgecolor="white", alpha=0.88)
    ax5_err.axvline(0, color="#10b981", lw=2.0, ls="--", label="0% Xəta / Zero Error")
    ax5_err.set_title("Nisbi Xəta Paylanması / Error (%) Distribution", fontweight="bold")
    ax5_err.set_xlabel("Xəta / Percentage Error (%)")
    ax5_err.set_ylabel("Avtomobil sayı / Count")
    ax5_err.grid(True, alpha=0.25)
    ax5_err.legend()

    ax5_tbl = fig5.add_subplot(gs5[2])
    ax5_tbl.axis("off")
    ax5_tbl.set_title("Test Avtomobilləri Nümunəsi / Sample Test Vehicles", fontweight="bold", pad=10)
    sample_rows = []
    pick_indices = np.linspace(0, len(test_df) - 1, 9, dtype=int)
    for r_i in pick_indices:
        row = test_df.iloc[r_i]
        act_u = y_test_usd[r_i]
        prd_u = pred_test_usd[r_i]
        diff_p = abs(prd_u - act_u) / act_u * 100.0
        sample_rows.append([
            f"{row['brand']} {row['model']}",
            f"{int(row['year'])} • {int(row['mileage_km'])//1000}k km",
            f"${act_u:,.0f}",
            f"${prd_u:,.0f}",
            f"{diff_p:.1f}%",
        ])
    table = ax5_tbl.table(
        cellText=sample_rows,
        colLabels=["Avtomobil / Car", "İl • Yürüş", "Faktiki", "Proqnoz", "Xəta"],
        loc="center",
        cellLoc="center",
        colColours=["#e2e8f0"] * 5,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.3)
    table.scale(1.05, 1.48)

    p5 = OUTPUTS_DIR / "05_predictions_and_showcase.png"
    fig5.tight_layout()
    fig5.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig5)

    # --- Chart 06 + Animated GIF: How the NN Learns Market Depreciation Curves ---
    years_curve = np.arange(2006, CURRENT_YEAR + 1)
    profiles = [
        ("Porsche Cayenne (SUV, 348 HP)", "Porsche", "Cayenne", "SUV", "Petrol", "Automatic", 3.0, 348, "#e11d48"),
        ("Mercedes E-Class (Sedan, 258 HP)", "Mercedes-Benz", "E-Class (E300)", "Sedan", "Petrol", "Automatic", 2.0, 258, "#7c3aed"),
        ("Toyota Camry (Sedan, 215 HP)", "Toyota", "Camry", "Sedan", "Hybrid", "Automatic", 2.5, 215, "#059669"),
        ("Hyundai Elantra (Sedan, 150 HP)", "Hyundai", "Elantra", "Sedan", "Petrol", "Automatic", 2.0, 150, "#2563eb"),
    ]

    from car_data import compute_true_market_price_usd

    curve_inputs = {}
    curve_truth = {}
    for title_p, br, mdl, bd, fl, tr, eng, hp, col in profiles:
        recs = []
        trues = []
        for yr in years_curve:
            age = CURRENT_YEAR - int(yr)
            km = 0 if age == 0 else age * 15_500
            is_n = 1 if age == 0 else 0
            recs.append({
                "brand": br, "model": mdl, "body_type": bd, "fuel_type": fl, "transmission": tr,
                "year": int(yr), "mileage_km": km, "engine_liters": eng,
                "horsepower": hp, "accident_free": 1, "is_new": is_n,
            })
            trues.append(compute_true_market_price_usd(br, mdl, bd, fl, tr, int(yr), km, eng, hp, 1, is_n))
        curve_inputs[title_p] = (prep.transform_X(recs), col)
        curve_truth[title_p] = np.array(trues)

    panel_eps = [0, 3, 12, 140]
    fig6, axes6 = plt.subplots(1, 4, figsize=(16, 4.4), dpi=150, sharey=True)
    fig6.suptitle(
        "Neyron Şəbəkənin Qiymət Əyrilərini Öyrənmə Prosesi / How Our Neural Network Learns Depreciation Curves",
        fontsize=13, fontweight="bold", y=1.03,
    )
    for ax, ep in zip(axes6, panel_eps):
        w_snap = snapshots[ep]
        for title_p, (X_c, col) in curve_inputs.items():
            y_tr_c = curve_truth[title_p]
            y_pr_c = prep.inverse_transform_y(mlp.predict_with_snapshot(X_c, w_snap))
            ax.plot(years_curve, y_tr_c / 1000.0, ls=":", lw=1.5, color=col, alpha=0.55)
            ax.plot(years_curve, y_pr_c / 1000.0, lw=2.3, color=col, label=title_p.split(" (")[0])
        ax.set_title(f"Epoxa / Epoch {ep}", fontweight="bold")
        ax.set_xlabel("Buraxılış ili / Year")
        ax.set_ylim(0, 145)
        ax.grid(True, alpha=0.25)
    axes6[0].set_ylabel("Qiymət / Price (×$1,000 USD)")
    axes6[-1].legend(fontsize=8.2, loc="upper left")

    p6 = OUTPUTS_DIR / "06_depreciation_learning.png"
    fig6.tight_layout()
    fig6.savefig(p6, dpi=150, bbox_inches="tight")
    plt.close(fig6)

    # Create animated GIF over all snapshot epochs
    gif_frames = []
    for ep in snap_epochs:
        fig_g, ax_g = plt.subplots(figsize=(6.4, 4.6), dpi=115)
        w_snap = snapshots[ep]
        r2_ep = r2_score_np(y_test_usd, prep.inverse_transform_y(mlp.predict_with_snapshot(X_test, w_snap)))
        for title_p, (X_c, col) in curve_inputs.items():
            y_tr_c = curve_truth[title_p]
            y_pr_c = prep.inverse_transform_y(mlp.predict_with_snapshot(X_c, w_snap))
            ax_g.plot(years_curve, y_tr_c / 1000.0, ls=":", lw=1.5, color=col, alpha=0.5)
            ax_g.plot(years_curve, y_pr_c / 1000.0, lw=2.5, color=col, label=title_p.split(" (")[0])
        ax_g.set_ylim(0, 145)
        ax_g.set_xlabel("Buraxılış ili / Manufacturing Year")
        ax_g.set_ylabel("Qiymət / Market Price (×$1,000 USD)")
        ax_g.set_title(
            f"Neyron Şəbəkə 0-dan (Pure NumPy) • Epoxa {ep}/140\nTest R²: {max(-99.0, r2_ep*100):.1f}%  (Qırıq xətt = Həqiqi bazar / Dotted = True)",
            fontsize=10, fontweight="bold",
        )
        ax_g.grid(True, alpha=0.25)
        ax_g.legend(loc="upper left", fontsize=8.5)
        fig_g.tight_layout()
        fig_g.canvas.draw()
        w_px, h_px = fig_g.canvas.get_width_height()
        buf = np.frombuffer(fig_g.canvas.buffer_rgba(), dtype=np.uint8).reshape(h_px, w_px, 4)
        gif_frames.append(Image.fromarray(buf[:, :, :3]))
        plt.close(fig_g)

    gif_path = OUTPUTS_DIR / "06_depreciation_learning.gif"
    durations = [420] * (len(gif_frames) - 1) + [1600]
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=durations, loop=0)

    # --- Chart 07: Gradient Feature Importance & Hidden Neuron Activations ---
    sens = mlp.input_sensitivity(X_test) * np.std(X_test, axis=0)
    grouped_imp = {}
    for fname, val in zip(prep.feature_names, sens):
        base_col = fname.split("=")[0]
        grouped_imp[base_col] = grouped_imp.get(base_col, 0.0) + float(val)

    pretty_names = {
        "model": "Model / Car Model",
        "brand": "Marka / Brand",
        "year": "Buraxılış ili / Year",
        "horsepower": "At gücü / Horsepower",
        "mileage_km": "Yürüş / Mileage (km)",
        "body_type": "Ban növü / Body Type",
        "fuel_type": "Yanacaq / Fuel Type",
        "transmission": "Sürətlər qutusu / Transmission",
        "accident_free": "Vuruqsuz / Accident-Free",
        "engine_liters": "Mühərrik həcmi / Engine (L)",
        "is_new": "Yeni / Showroom New",
    }
    imp_items = sorted(grouped_imp.items(), key=lambda kv: kv[1], reverse=True)
    imp_total = sum(v for _, v in imp_items)
    imp_labels = [pretty_names.get(k, k) for k, _ in imp_items][::-1]
    imp_pcts = [v / imp_total * 100.0 for _, v in imp_items][::-1]

    fig7, (ax7_a, ax7_b) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=150)
    fig7.suptitle(
        "Neyron Şəbəkənin Daxili Analizi / Feature Sensitivity & Hidden Neuron Activations",
        fontsize=13, fontweight="bold", y=1.02,
    )

    cols_imp = plt.cm.GnBu(np.linspace(0.4, 0.92, len(imp_labels)))
    ax7_a.barh(imp_labels, imp_pcts, color=cols_imp, height=0.65)
    ax7_a.set_xlabel("Nisbi Təsir Gücü / Gradient Sensitivity Share (%)")
    ax7_a.set_title("Hansı Amillər Qiymətə Daha Çox Təsir Edir? (|∂y/∂x|)", fontweight="bold")
    ax7_a.grid(axis="x", alpha=0.25)
    for idx_b, v in enumerate(imp_pcts):
        ax7_a.text(v + 0.4, idx_b, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax7_a.set_xlim(0, max(imp_pcts) * 1.18)

    # Compare Layer 3 (32 ReLU neurons) activation patterns for 3 distinct car archetypes
    archetypes = [
        {"brand": "Chevrolet", "model": "Cruze", "body_type": "Sedan", "fuel_type": "Petrol", "transmission": "Manual", "year": 2013, "mileage_km": 195000, "engine_liters": 1.5, "horsepower": 153, "accident_free": 0, "is_new": 0},
        {"brand": "Toyota", "model": "RAV4", "body_type": "SUV", "fuel_type": "Hybrid", "transmission": "Automatic", "year": 2022, "mileage_km": 42000, "engine_liters": 2.5, "horsepower": 219, "accident_free": 1, "is_new": 0},
        {"brand": "Porsche", "model": "Cayenne", "body_type": "SUV", "fuel_type": "Petrol", "transmission": "Automatic", "year": 2025, "mileage_km": 6000, "engine_liters": 3.0, "horsepower": 348, "accident_free": 1, "is_new": 0},
    ]
    X_arch = prep.transform_X(archetypes)
    _, acts_arch = mlp.forward(X_arch, return_all_layers=True)
    layer3_acts = acts_arch[3]  # (3, 32)
    im7 = ax7_b.imshow(layer3_acts, aspect="auto", cmap="magma")
    ax7_b.set_yticks([0, 1, 2])
    ax7_b.set_yticklabels([
        "Budget Sedan\n(2013 Cruze)",
        "Mid SUV Hybrid\n(2022 RAV4)",
        "Luxury SUV\n(2025 Cayenne)",
    ], fontsize=9, fontweight="bold")
    ax7_b.set_xlabel("Gizli Təbəqə 3 Neyronları / Hidden Layer 3 Neurons (0..31)")
    ax7_b.set_title("Neyron Aktivasiya Xəritəsi / Neuron Activation Signature", fontweight="bold")
    fig7.colorbar(im7, ax=ax7_b, fraction=0.046, pad=0.04, label="ReLU Activation")

    p7 = OUTPUTS_DIR / "07_feature_importance_and_neurons.png"
    fig7.tight_layout()
    fig7.savefig(p7, dpi=150, bbox_inches="tight")
    plt.close(fig7)

    return {
        "r2": mlp_r2,
        "mae_usd": mlp_mae,
        "mape": mlp_mape,
        "lin_r2": lin_r2,
        "lin_mae": lin_mae,
        "grad_err": grad_report["max_relative_error"],
        "charts": [p1, p2, p3, p4, p5, p6, gif_path, p7],
    }


def main() -> None:
    if not DATA_PATH.exists():
        generate_car_sales_dataset(save_path=DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    res = train_models_and_visualize(df)
    print("\n=== SUMMARY / YEKUN NƏTİCƏ ===")
    print(f"Gradient Check Relative Error : {res['grad_err']:.2e}")
    print(f"Linear Baseline               : R² = {res['lin_r2']*100:.2f}% | MAE = ${res['lin_mae']:,.0f}")
    print(f"Deep Neural Network (0-dan)   : R² = {res['r2']*100:.2f}% | MAE = ${res['mae_usd']:,.0f} | MAPE = {res['mape']:.2f}%")
    print(f"Saved {len(res['charts'])} visual files to {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
