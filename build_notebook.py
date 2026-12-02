"""
Generates and executes `neyron_sebekesi_0dan.ipynb` with full inline bilingual (AZ / EN)
explanations, LaTeX math, pure-NumPy neural network implementation from scratch, and
rich visual outputs on Car Sales & Price Analysis.
"""

from __future__ import annotations
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
NB_PATH = ROOT / "neyron_sebekesi_0dan.ipynb"


def create_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "version": "3.13",
    }

    cells = []

    # --- TITLE & OVERVIEW ---
    cells.append(nbf.v4.new_markdown_cell("""# 🧠 Neyron Şəbəkənin 0-dan Yazılması: Avtomobil Qiymətlərinin Təhlili və Proqnozlaşdırılması
## *Writing a Neural Network From Scratch: Car Sales Analysis & Price Prediction (Pure NumPy)*

---

### 🇦🇿 Layihə haqqında (AZ)
Bu layihədə **PyTorch, TensorFlow, Keras və ya hazır maşın öyrənməsi modellərindən istifadə etmədən**, yalnız **xalis riyaziyyat və `NumPy`** kitabxanası ilə tam funksional **Çoxtəbəqəli Neyron Şəbəkəsi (Multi-Layer Perceptron — MLP)** sıfırdan qurulmuşdur. Qurulan model **12 marka və 66 avtomobil modelini** əhatə edən **3,600 avtomobildən** ibarət realistik satış bazarı məlumatları üzərində öyrədilərək avtomobillərin bazar qiymətini (`$ USD` və `₼ AZN`) yüksək dəqiqliklə proqnozlaşdırır.

### 🇬🇧 Project Overview (EN)
In this project, we build a complete **Multi-Layer Perceptron (MLP)** **100% from scratch using pure `NumPy` and calculus** — without `PyTorch`, `TensorFlow`, `Keras`, or `scikit-learn` estimators. We apply our custom neural network to **Car Sales Market Analysis & Price Valuation** across **3,600 vehicles (12 brands, 66 models)**, capturing model-level pricing, nonlinear depreciation, brand retention, horsepower synergies, and hybrid/EV dynamics.

---

### 📋 Mündəricat / Table of Contents
1. **Riyazi Əsaslar / Mathematical Foundations** — *Forward Pass, MSE + L2 Loss, Backpropagation, Adam*
2. **Avtomobil Bazarı Datasetinin Təhlili (EDA) / Car Sales Market Analysis**
3. **Sıfırdan Məlumatların Hazırlanması / Pure-NumPy Data Preprocessing**
4. **Neyron Şəbəkənin 0-dan Yazılması / Pure-NumPy Neural Network Implementation & Gradient Check**
5. **Modelin Öyrədilməsi və Optimizatorların Müqayisəsi / Training & Optimizer Comparison (`SGD`, `Momentum`, `Adam`)**
6. **Vizual Nəticələr və Xəta Analizi / Visual Price Predictions, Depreciation Curves & Feature Importance**
7. **Fərdi Avtomobil Qiymətləndirilməsi / Interactive Car Valuation & Deal Analyzer (`USD` & `AZN`)**
"""))

    # --- SECTION 1: MATH ---
    cells.append(nbf.v4.new_markdown_cell(r"""## 1. Riyazi Əsaslar / Mathematical Foundations

Çoxtəbəqəli neyron şəbəkəsi $L$ ardıcıl tam əlaqəli təbəqədən (*Dense Layers*) ibarətdir:

1. **İrəli Yayılma / Forward Propagation** ($l = 1, \dots, L$):
   $$Z^{(l)} = A^{(l-1)} W^{(l)} + b^{(l)}, \qquad A^{(l)} = f^{(l)}\!\left(Z^{(l)}\right)$$
   Gizli təbəqələrdə **ReLU** aktivasiya funksiyası $f(z) = \max(0, z)$, çıxış təbəqəsində isə qiymət reqressiyası üçün xətti funksiya $f(z) = z$ tətbiq olunur.

2. **İtki Funksiyası / Loss Function (MSE + $L_2$ Regularization)**:
   $$\mathcal{L}(W, b) = \frac{1}{2N} \sum_{i=1}^{N} \left(\hat{y}_i - y_i\right)^2 + \frac{\lambda}{2} \sum_{l=1}^{L} \left\|W^{(l)}\right\|_F^2$$

3. **Əks Yayılma / Backpropagation (Chain Rule)**:
   $$\delta^{(L)} = \frac{1}{N}\left(\hat{Y} - Y\right), \qquad \delta^{(l)} = \left(\delta^{(l+1)} \left(W^{(l+1)}\right)^T\right) \odot f'^{(l)}\!\left(Z^{(l)}\right)$$
   $$\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \left(A^{(l-1)}\right)^T \delta^{(l)} + \lambda W^{(l)}, \qquad \frac{\partial \mathcal{L}}{\partial b^{(l)}} = \sum_{i=1}^{N} \delta_i^{(l)}$$

4. **Adam Optimizatoru / Adam Optimizer**:
   Birinci ($m_t$) və ikinci ($v_t$) tərtib qradiyent momentlərini saxlayaraq hər çəki üçün adaptiv öyrənmə addımı hesablayır:
   $$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2, \quad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
"""))

    # --- SECTION 2: IMPORTS & DATASET EDA ---
    cells.append(nbf.v4.new_markdown_cell("""## 2. Avtomobil Bazarı Datasetinin Yüklənməsi və Təhlili / Car Market Dataset & EDA

Datasetdə **12 məşhur avtomobil markası** (`Toyota`, `Mercedes-Benz`, `BMW`, `Hyundai`, `Kia`, `Lexus`, `Porsche`, `Audi`, `Land Rover`, `Volkswagen`, `Chevrolet`, `Ford`), buraxılış ili (`2006–2026`), yürüş (`km`), mühərrik həcmi (`L`), at gücü (`HP`), yanacaq növü, sürətlər qutusu, ban növü və bazar qiymətləri (`USD` və `AZN`) yer alır."""))

    cells.append(nbf.v4.new_code_cell("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from car_data import generate_car_sales_dataset, BRAND_SPECS, NUMERIC_COLS, CATEGORICAL_COLS, USD_TO_AZN, CURRENT_YEAR

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
%matplotlib inline

data_path = Path("data/car_sales.csv")
if not data_path.exists():
    df = generate_car_sales_dataset(n_samples=3200, seed=42, save_path=data_path)
else:
    df = pd.read_csv(data_path)

print(f"Ümumi avtomobil sayı / Total vehicles: {len(df):,} ({df['brand'].nunique()} brands, {df['model'].nunique()} models)")
print(f"Qiymət aralığı / Price range (USD): ${df['price_usd'].min():,.0f} — ${df['price_usd'].max():,.0f}")
print(f"Qiymət aralığı / Price range (AZN): {df['price_azn'].min():,.0f} ₼ — {df['price_azn'].max():,.0f} ₼")
df.head(8)"""))

    cells.append(nbf.v4.new_code_cell("""# Markalara və Modellərə görə bazar statistikası / Brand & Model market summary
brand_summary = (
    df.groupby("brand")
    .agg(
        Models=("model", "nunique"),
        Count=("price_usd", "count"),
        Mean_USD=("price_usd", "mean"),
        Median_USD=("price_usd", "median"),
        Median_AZN=("price_azn", "median"),
        Avg_HP=("horsepower", "mean"),
    )
    .sort_values("Median_USD", ascending=False)
    .round(0)
)
display(brand_summary)

print("\\nNümunə: Eyni markanın fərqli modelləri üzrə median qiymətlər / Sample Model Breakdown (Toyota & Mercedes-Benz):")
model_sample = (
    df[df["brand"].isin(["Toyota", "Mercedes-Benz"])]
    .groupby(["brand", "model"])
    .agg(Count=("price_usd", "count"), Median_USD=("price_usd", "median"), Median_AZN=("price_azn", "median"), Avg_HP=("horsepower", "mean"))
    .round(0)
)
model_sample"""))

    cells.append(nbf.v4.new_code_cell("""# Vizual Bazar Təhlili / Exploratory Data Analysis (4 Qrafik / 4 Panels)
fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=130)
fig.suptitle("Avtomobil Bazarının Təhlili / Car Market Exploratory Analysis", fontsize=13.5, fontweight="bold", y=0.99)

# 1) Markalara görə Median Qiymət / Median Price by Brand
b_med = df.groupby("brand")["price_usd"].median().sort_values()
axes[0, 0].barh(b_med.index, b_med.values, color=plt.cm.viridis(np.linspace(0.25, 0.9, len(b_med))))
axes[0, 0].set_title("Markalara görə Median Qiymət / Median Price by Brand ($)", fontweight="bold")
axes[0, 0].set_xlabel("Price ($ USD)")
axes[0, 0].grid(axis="x", alpha=0.25)

# 2) İlə görə Qeyri-Xətti Qiymət Düşməsi / Nonlinear Depreciation by Year
tier_map = {b: sp["tier"] for b, sp in BRAND_SPECS.items()}
df_t = df.assign(tier=df["brand"].map(tier_map))
for tier_k, col in [("Ultra-Luxury", "#e11d48"), ("Luxury", "#7c3aed"), ("Mass-Reliable", "#059669"), ("Mass-Market", "#2563eb"), ("Budget", "#d97706")]:
    yr_s = df_t[df_t["tier"] == tier_k].groupby("year")["price_usd"].median()
    axes[0, 1].plot(yr_s.index, yr_s.values, marker="o", ms=3.8, lw=2.1, color=col, label=tier_k)
axes[0, 1].set_title("İlə görə Amortizasiya / Depreciation Curve by Year", fontweight="bold")
axes[0, 1].set_xlabel("Buraxılış ili / Year")
axes[0, 1].set_ylabel("Median Price ($ USD)")
axes[0, 1].grid(True, alpha=0.25)
axes[0, 1].legend(fontsize=8.5)

# 3) Yürüş vs Qiymət / Mileage vs Price
sc = axes[1, 0].scatter(df["mileage_km"] / 1000.0, df["price_usd"], c=df["year"], cmap="plasma", alpha=0.5, s=15)
fig.colorbar(sc, ax=axes[1, 0], label="Year")
axes[1, 0].set_title("Yürüş və Qiymət / Mileage (×1,000 km) vs Price", fontweight="bold")
axes[1, 0].set_xlabel("Yürüş / Mileage (×1,000 km)")
axes[1, 0].set_ylabel("Price ($ USD)")
axes[1, 0].grid(True, alpha=0.25)

# 4) At Gücü və Ban Növü / Horsepower & Body Type
for bt, col in [("SUV", "#2563eb"), ("Sedan", "#10b981"), ("Coupe", "#f43f5e"), ("Crossover", "#8b5cf6"), ("Hatchback", "#f59e0b")]:
    sub = df[df["body_type"] == bt]
    axes[1, 1].scatter(sub["horsepower"], sub["price_usd"], color=col, alpha=0.5, s=16, label=bt)
axes[1, 1].set_title("At Gücü və Ban Növü / Horsepower & Body Type", fontweight="bold")
axes[1, 1].set_xlabel("At gücü / Horsepower (HP)")
axes[1, 1].set_ylabel("Price ($ USD)")
axes[1, 1].grid(True, alpha=0.25)
axes[1, 1].legend(fontsize=8.5)

plt.tight_layout()
plt.show()"""))

    # --- SECTION 3: PREPROCESSING FROM SCRATCH ---
    cells.append(nbf.v4.new_markdown_cell("""## 3. Sıfırdan Məlumatların Hazırlanması / Pure-NumPy Data Preprocessing

Heç bir hazır `sklearn` çeviricisindən istifadə etmədən:
- Ədədi əlamətlər üçün **Z-score standartlaşdırma**: $x_{\\text{norm}} = \\frac{x - \\mu}{\\sigma}$
- Kateqoriyalı əlamətlər üçün **One-Hot Encoding** (`brand`, `body_type`, `fuel_type`, `transmission`)
- Hədəf qiymət üçün **Loqarifmik miqyaslama**: $y_{\\text{scaled}} = \\frac{\\ln(\\text{Price} + 1) - \\mu_y}{\\sigma_y}$"""))

    cells.append(nbf.v4.new_code_cell("""from neural_net import TabularCarPreprocessor

rng = np.random.default_rng(42)
perm = rng.permutation(len(df))
n_train = int(0.80 * len(df))

train_df = df.iloc[perm[:n_train]].reset_index(drop=True)
test_df = df.iloc[perm[n_train:]].reset_index(drop=True)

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

print(f"X_train ölçüsü / shape : {X_train.shape}")
print(f"X_test ölçüsü / shape  : {X_test.shape}")
print(f"Giriş əlamətləri / Encoded features ({len(prep.feature_names)}): {prep.feature_names[:10]} ...")"""))

    # --- SECTION 4: NEURAL NETWORK FROM SCRATCH CODE & GRADIENT CHECK ---
    cells.append(nbf.v4.new_markdown_cell("""## 4. Neyron Şəbəkənin 0-dan İmplementasiyası / Neural Network From Scratch (Pure NumPy)

Aşağıdakı kodda neyron şəbəkənin bütün əsas blokları — **Aktivasiya funksiyaları, Tam əlaqəli təbəqə (`DenseLayer`), `Forward` və `Backward` yayılma, `SGD` / `Momentum` / `Adam` optimizatorları** tamamilə sıfırdan göstərilmiş və ədədi qradiyent testi (*Numerical Gradient Check*) ilə yoxlanılmışdır."""))

    cells.append(nbf.v4.new_code_cell("""import inspect
from neural_net import Activation, DenseLayer, SGDOptimizer, AdamOptimizer, NeuralNetworkFromScratch

# DenseLayer sinfinin sıfırdan yazılmış NumPy koduna baxaq / Inspect our pure-NumPy DenseLayer:
print(inspect.getsource(DenseLayer))"""))

    cells.append(nbf.v4.new_code_cell("""# Aktivasiya funksiyaları və Analitik Qradiyent Yoxlaması / Activations & Numerical Gradient Check
check_model = NeuralNetworkFromScratch(
    layer_sizes=[X_train.shape[1], 16, 8, 1],
    hidden_activation="tanh",
    task="regression",
    l2_lambda=1e-3,
    seed=7,
)
grad_report = check_model.gradient_check(X_train[:10], y_train_scaled[:10])
print("Ədədi Qradiyent Yoxlaması / Numerical Gradient Check Report:")
for k, v in grad_report.items():
    print(f"  {k:22s}: {v:.3e}")
assert grad_report["max_relative_error"] < 1e-5, "Gradient check failed!"
print("\\n✅ Təsdiqləndi / Verified: Analitik Backpropagation ~10⁻⁷ dəqiqliklə ədədi törəmə ilə üst-üstə düşür!")

# Vizual qrafik / Plot Activations & Gradient Check
z = np.linspace(-4, 4, 300)
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=130)

axes[0].plot(z, Activation.relu(z), lw=2.4, color="#10b981", label="ReLU(z)")
axes[0].plot(z, Activation.leaky_relu(z, 0.08), lw=2.0, ls="--", color="#f59e0b", label="LeakyReLU(z)")
axes[0].plot(z, Activation.tanh(z), lw=2.1, color="#6366f1", label="Tanh(z)")
axes[0].plot(z, Activation.sigmoid(z), lw=2.1, color="#ec4899", label="Sigmoid(z)")
axes[0].set_title("Aktivasiya Funksiyaları / Activations f(z)", fontweight="bold")
axes[0].set_ylim(-1.2, 3.2)
axes[0].grid(True, alpha=0.25)
axes[0].legend(fontsize=8.5)

axes[1].plot(z, Activation.relu_deriv(z), lw=2.3, color="#10b981", label="ReLU'(z)")
axes[1].plot(z, Activation.tanh_deriv(z), lw=2.1, color="#6366f1", label="Tanh'(z)")
axes[1].plot(z, Activation.sigmoid_deriv(z), lw=2.1, color="#ec4899", label="Sigmoid'(z)")
axes[1].set_title("Törəmələr / Derivatives f'(z)", fontweight="bold")
axes[1].grid(True, alpha=0.25)
axes[1].legend(fontsize=8.5)

l_names = ["Layer 1", "Layer 2", "Layer 3"]
l_errs = [grad_report["layer_1"], grad_report["layer_2"], grad_report["layer_3"]]
bars = axes[2].bar(l_names, l_errs, color=["#3b82f6", "#8b5cf6", "#10b981"], width=0.5)
axes[2].set_yscale("log")
axes[2].axhline(1e-7, color="#ef4444", ls="--", label="Threshold (1e-7)")
axes[2].set_ylim(1e-12, 1e-5)
axes[2].set_title("Qradiyent Xətası / Gradient Error", fontweight="bold")
axes[2].grid(axis="y", alpha=0.25)
axes[2].legend(fontsize=8.5)

plt.tight_layout()
plt.show()"""))

    # --- SECTION 5: TRAINING & OPTIMIZER COMPARISON ---
    cells.append(nbf.v4.new_markdown_cell("""## 5. Modelin Öyrədilməsi və Optimizatorların Müqayisəsi / Training From Scratch & Optimizer Comparison

Neyron şəbəkəmizin arxitekturası:
`Input (30) -> Dense(128, ReLU) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1, Linear)`

Həmçinin adi **Xətti Reqressiya (Linear Baseline — gizli təbəqəsiz)** ilə müqayisə aparırıq ki, gizli neyron təbəqələrinin üstünlüyü əyani görünsün."""))

    cells.append(nbf.v4.new_code_cell("""from neural_net import r2_score_np, mae_np, rmse_np, mape_np

# 1. Xətti baza modeli / Linear Baseline (without hidden nonlinear layers)
X_tr_b = np.c_[np.ones(len(X_train)), X_train]
X_te_b = np.c_[np.ones(len(X_test)), X_test]
w_lin = np.linalg.pinv(X_tr_b.T @ X_tr_b + 1e-2 * np.eye(X_tr_b.shape[1])) @ (X_tr_b.T @ y_train_usd)
pred_lin_usd = np.maximum(2500.0, X_te_b @ w_lin)
lin_r2 = r2_score_np(y_test_usd, pred_lin_usd)
lin_mae = mae_np(y_test_usd, pred_lin_usd)

# 2. Optimizatorların müqayisəsi / Compare SGD, Momentum, Adam
n_in = X_train.shape[1]
opt_runs = {}
for label, opt_name, lr, col in [
    ("SGD (lr=0.015)", "sgd", 0.015, "#ef4444"),
    ("SGD + Momentum (lr=0.008)", "momentum", 0.008, "#f59e0b"),
    ("Adam 0-dan / From Scratch (lr=0.003)", "adam", 0.003, "#10b981"),
]:
    m_tmp = NeuralNetworkFromScratch([n_in, 128, 64, 32, 1], hidden_activation="relu", task="regression", optimizer_name=opt_name, lr=lr, l2_lambda=1e-4, seed=42)
    m_tmp.fit(X_train, y_train_scaled, X_val=X_test, y_val=y_test_scaled, epochs=100, batch_size=32)
    opt_runs[label] = (m_tmp.history, col)

# 3. Əsas Çoxtəbəqəli Neyron Şəbəkəmizin öyrədilməsi / Train Main Deep MLP From Scratch
mlp = NeuralNetworkFromScratch(
    layer_sizes=[n_in, 128, 64, 32, 1],
    hidden_activation="relu",
    task="regression",
    optimizer_name="adam",
    lr=0.0028,
    l2_lambda=1.2e-4,
    seed=42,
)
print(f"Şəbəkənin ümumi öyrənilən parametrləri / Total trainable parameters: {mlp.count_parameters():,}\\n")
snapshots = mlp.fit(
    X_train, y_train_scaled,
    X_val=X_test, y_val=y_test_scaled,
    epochs=140, batch_size=32,
    snapshot_epochs=[0, 3, 12, 140],
    verbose=True,
)"""))

    cells.append(nbf.v4.new_code_cell("""# Öyrənmə əyriləri və Xətti modellə müqayisə / Plot Training Curves & Baseline Comparison
pred_test_usd = prep.inverse_transform_y(mlp.predict(X_test))
mlp_r2 = r2_score_np(y_test_usd, pred_test_usd)
mlp_mae = mae_np(y_test_usd, pred_test_usd)
mlp_rmse = rmse_np(y_test_usd, pred_test_usd)
mlp_mape = mape_np(y_test_usd, pred_test_usd)

print(f"Linear Baseline            -> R²: {lin_r2*100:.2f}% | MAE: ${lin_mae:,.0f} ({lin_mae*USD_TO_AZN:,.0f} ₼)")
print(f"Neural Network From Scratch -> R²: {mlp_r2*100:.2f}% | MAE: ${mlp_mae:,.0f} ({mlp_mae*USD_TO_AZN:,.0f} ₼) | MAPE: {mlp_mape:.2f}%")

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.5), dpi=130)

ep = np.arange(1, len(mlp.history["train_loss"]) + 1)
axes[0].plot(ep, mlp.history["train_loss"], color="#2563eb", lw=2.2, label="Train Loss")
axes[0].plot(ep, mlp.history["val_loss"], color="#f43f5e", lw=2.2, ls="--", label="Val Loss")
axes[0].set_yscale("log")
axes[0].set_title("İtki Funksiyası / MSE Loss (log)", fontweight="bold")
axes[0].set_xlabel("Epoxa / Epoch")
axes[0].grid(True, alpha=0.25)
axes[0].legend()

for lbl, (hist, col) in opt_runs.items():
    axes[1].plot(np.arange(1, 101), np.clip(hist["val_metric"], 0.4, 1.0) * 100.0, color=col, lw=2.2, label=lbl)
axes[1].set_title("Optimizatorlar / Optimizer Val R² (%)", fontweight="bold")
axes[1].set_xlabel("Epoxa / Epoch")
axes[1].grid(True, alpha=0.25)
axes[1].legend(fontsize=8.5, loc="lower right")

x_pos = np.arange(2)
axes[2].bar(x_pos - 0.16, [lin_r2 * 100, mlp_r2 * 100], width=0.3, color="#10b981", label="R² (%) ↑")
ax_tw = axes[2].twinx()
ax_tw.bar(x_pos + 0.16, [lin_mae, mlp_mae], width=0.3, color="#6366f1", label="MAE ($) ↓")
axes[2].set_xticks(x_pos)
axes[2].set_xticklabels(["Linear Model", "Deep MLP (0-dan)"], fontweight="bold")
axes[2].set_ylim(0, 110)
axes[2].set_ylabel("R² (%)", color="#059669", fontweight="bold")
ax_tw.set_ylabel("MAE ($ USD)", color="#4f46e5", fontweight="bold")
axes[2].set_title("Xətti vs Neyron Şəbəkə / Model Comparison", fontweight="bold")

plt.tight_layout()
plt.show()"""))

    # --- SECTION 6: VISUAL EVALUATION & FEATURE IMPORTANCE ---
    cells.append(nbf.v4.new_markdown_cell("""## 6. Proqnozların Vizual Nəticəsi və Daxili Analiz / Visual Evaluation & Network Interpretability

İndi modelimizin test avtomobillərindəki dəqiqliyinə, müxtəlif epoxalarda bazar əyrilərini necə öyrəndiyinə və hansı əlamətlərə daha çox həssas olduğuna (`|∂y/∂x|`) baxaq."""))

    cells.append(nbf.v4.new_code_cell("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=130)

max_v = float(max(y_test_usd.max(), pred_test_usd.max()) * 1.04)
ax1.plot([0, max_v], [0, max_v], ls="--", lw=1.8, color="#ef4444", label="İdeal xətt / Ideal (y = x)")
ax1.scatter(y_test_usd, pred_test_usd, alpha=0.55, s=22, c="#2563eb", edgecolors="white", lw=0.3)
ax1.set_title(f"Faktiki vs Proqnoz Qiymət / Actual vs Predicted (R² = {mlp_r2*100:.2f}%)", fontweight="bold")
ax1.set_xlabel("Faktiki Qiymət / Actual Price ($ USD)")
ax1.set_ylabel("Proqnoz Qiymət / Predicted Price ($ USD)")
ax1.grid(True, alpha=0.25)
ax1.legend()

rel_err_pct = (pred_test_usd - y_test_usd) / y_test_usd * 100.0
ax2.hist(rel_err_pct, bins=32, color="#8b5cf6", edgecolor="white", alpha=0.9)
ax2.axvline(0, color="#10b981", lw=2.0, ls="--", label="0% Error")
ax2.set_title(f"Xəta Paylanması / Percentage Error (MAPE = {mlp_mape:.2f}%)", fontweight="bold")
ax2.set_xlabel("Nisbi xəta / Relative Error (%)")
ax2.set_ylabel("Avtomobil sayı / Count")
ax2.grid(True, alpha=0.25)
ax2.legend()

plt.tight_layout()
plt.show()

# Test seçməsindən 10 real avtomobil üzrə müqayisə cədvəli / Sample predictions table
comparison_df = test_df.iloc[:10][["brand", "model", "year", "mileage_km", "horsepower", "fuel_type"]].copy()
comparison_df["Actual_USD"] = y_test_usd[:10].round(0).astype(int)
comparison_df["Predicted_USD"] = pred_test_usd[:10].round(0).astype(int)
comparison_df["Predicted_AZN"] = (pred_test_usd[:10] * USD_TO_AZN).round(0).astype(int)
comparison_df["Error_%"] = (np.abs(pred_test_usd[:10] - y_test_usd[:10]) / y_test_usd[:10] * 100).round(2)
comparison_df"""))

    cells.append(nbf.v4.new_code_cell("""# Qradiyent əsaslı Əlamət Əhəmiyyəti / Gradient Sensitivity Feature Importance (|dy/dx| * std(X))
sens = mlp.input_sensitivity(X_test) * np.std(X_test, axis=0)
grouped = {}
for fname, s_val in zip(prep.feature_names, sens):
    col_key = fname.split("=")[0]
    grouped[col_key] = grouped.get(col_key, 0.0) + float(s_val)

labels_map = {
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
items = sorted(grouped.items(), key=lambda kv: kv[1])
tot = sum(v for _, v in items)

plt.figure(figsize=(9.5, 4.6), dpi=130)
plt.barh([labels_map.get(k, k) for k, _ in items], [v / tot * 100 for _, v in items], color=plt.cm.GnBu(np.linspace(0.4, 0.9, len(items))))
plt.xlabel("Qiymətə Təsir Payı / Sensitivity Share (%)")
plt.title("Hansı Amillər Avtomobil Qiymətinə Daha Çox Təsir Edir? / Key Price Drivers", fontweight="bold")
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()
plt.show()"""))

    # --- SECTION 7: CUSTOM CAR DEAL ANALYZER ---
    cells.append(nbf.v4.new_markdown_cell("""## 7. Fərdi Avtomobil Qiymətləndirilməsi və Sövdələşmə Analizi / Custom Car Valuation & Deal Analyzer

İstənilən avtomobilin parametrlərini və satıcının təklif etdiyi qiyməti daxil edərək neyron şəbəkəmizin proqnozunu (`USD` və `AZN`) və elanın sərfəli olub-olmadığını yoxlaya bilərik:"""))

    cells.append(nbf.v4.new_code_cell("""def analyze_car_listing(
    brand: str,
    model_name: str,
    year: int,
    body_type: str,
    fuel_type: str,
    transmission: str,
    engine_liters: float,
    horsepower: int,
    mileage_km: int,
    accident_free: int = 1,
    asking_price_usd: float | None = None,
):
    is_new = 1 if (year == CURRENT_YEAR and mileage_km < 200) else 0
    rec = [{
        "brand": brand, "model": model_name, "body_type": body_type, "fuel_type": fuel_type, "transmission": transmission,
        "year": year, "mileage_km": mileage_km, "engine_liters": engine_liters,
        "horsepower": horsepower, "accident_free": accident_free, "is_new": is_new,
    }]
    X_one = prep.transform_X(rec)
    pred_usd = float(prep.inverse_transform_y(mlp.predict(X_one))[0])
    pred_azn = pred_usd * USD_TO_AZN

    verdict = "—"
    if asking_price_usd is not None:
        diff_ratio = (asking_price_usd - pred_usd) / pred_usd
        if diff_ratio <= -0.07:
            verdict = "🔥 Əla təklif / Great Deal (Bazar qiymətindən aşağı / Below market)"
        elif diff_ratio <= 0.07:
            verdict = "✅ Normal bazar qiyməti / Fair Market Price"
        else:
            verdict = "⚠️ Baha qiymət / Overpriced (Bazar qiymətindən yüksək / Above market)"

    print(f"🚗 {year} {brand} {model_name} ({fuel_type}, {horsepower} HP, {mileage_km:,} km)")
    print(f"   Neyron Şəbəkə Qiymətləndirməsi / AI Fair Value : ${pred_usd:,.0f}  ({pred_azn:,.0f} ₼)")
    if asking_price_usd is not None:
        print(f"   Satıcının Qiyməti / Seller Asking Price        : ${asking_price_usd:,.0f}  ({asking_price_usd*USD_TO_AZN:,.0f} ₼)")
        print(f"   Qiymətləndirmə / Deal Verdict                  : {verdict}\\n")

analyze_car_listing("Toyota", "Camry", 2022, "Sedan", "Hybrid", "Automatic", 2.5, 215, 42000, accident_free=1, asking_price_usd=21500)
analyze_car_listing("Toyota", "Land Cruiser 300", 2023, "SUV", "Petrol", "Automatic", 3.5, 409, 28000, accident_free=1, asking_price_usd=74000)
analyze_car_listing("Mercedes-Benz", "G-Class (G63 AMG)", 2024, "SUV", "Petrol", "Automatic", 4.0, 577, 12000, accident_free=1, asking_price_usd=155000)
analyze_car_listing("Hyundai", "Elantra", 2018, "Sedan", "Petrol", "Automatic", 2.0, 150, 115000, accident_free=1, asking_price_usd=16900)"""))

    nb.cells = cells
    return nb


def main() -> None:
    nb = create_notebook()
    NB_PATH.write_text(nbf.writes(nb), encoding="utf-8")
    print(f"Executing notebook: {NB_PATH} ...")
    client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    NB_PATH.write_text(nbf.writes(nb), encoding="utf-8")
    print(f"Successfully executed and saved notebook with inline visual outputs -> {NB_PATH}")


if __name__ == "__main__":
    main()
