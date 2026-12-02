"""
Neyron şəbəkənin 0-dan yazılması / Neural Network From Scratch (Pure NumPy)
===========================================================================
Tamamilə sıfırdan (PyTorch, TensorFlow, Keras və ya scikit-learn modelləri olmadan)
yalnız xalis riyaziyyat və NumPy vasitəsilə yazılmış Çoxtəbəqəli Neyron Şəbəkəsi (MLP).

Pure-NumPy Multi-Layer Perceptron supporting both Regression (Car Price Prediction)
and Classification, featuring:
- Activations & analytical derivatives: ReLU, LeakyReLU, Tanh, Sigmoid, Linear, Softmax
- He (Kaiming) & Xavier (Glorot) weight initialization
- Forward Propagation with full hidden-layer activation caching
- MSE Loss (Regression) & Categorical Cross-Entropy Loss (Classification) + L2 Regularization
- Analytical Backpropagation (Chain Rule) + Input Sensitivity Gradients (dY/dX)
- Optimizers from scratch: SGD, SGD + Momentum, Adam
- Numerical Gradient Check (< 1e-8 relative error)
- Pure-NumPy StandardScaler & OneHot Preprocessor for tabular car data
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np


# ============================================================================
# 1. ACTIVATION FUNCTIONS & DERIVATIVES / AKTİVASİYA FUNKSİYALARI VƏ TÖRƏMƏLƏRİ
# ============================================================================

class Activation:
    """Nonlinear activation functions and their analytical derivatives."""

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        z_c = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_c))

    @staticmethod
    def sigmoid_deriv(z: np.ndarray) -> np.ndarray:
        s = Activation.sigmoid(z)
        return s * (1.0 - s)

    @staticmethod
    def tanh(z: np.ndarray) -> np.ndarray:
        return np.tanh(z)

    @staticmethod
    def tanh_deriv(z: np.ndarray) -> np.ndarray:
        return 1.0 - np.tanh(z) ** 2

    @staticmethod
    def relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    @staticmethod
    def relu_deriv(z: np.ndarray) -> np.ndarray:
        return (z > 0.0).astype(np.float64)

    @staticmethod
    def leaky_relu(z: np.ndarray, alpha: float = 0.05) -> np.ndarray:
        return np.where(z > 0.0, z, alpha * z)

    @staticmethod
    def leaky_relu_deriv(z: np.ndarray, alpha: float = 0.05) -> np.ndarray:
        return np.where(z > 0.0, 1.0, alpha)

    @staticmethod
    def linear(z: np.ndarray) -> np.ndarray:
        return z

    @staticmethod
    def linear_deriv(z: np.ndarray) -> np.ndarray:
        return np.ones_like(z, dtype=np.float64)

    @staticmethod
    def softmax(z: np.ndarray) -> np.ndarray:
        shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    @classmethod
    def get(cls, name: str) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
        key = name.lower().strip()
        mapping = {
            "relu": (cls.relu, cls.relu_deriv),
            "leaky_relu": (cls.leaky_relu, cls.leaky_relu_deriv),
            "tanh": (cls.tanh, cls.tanh_deriv),
            "sigmoid": (cls.sigmoid, cls.sigmoid_deriv),
            "linear": (cls.linear, cls.linear_deriv),
        }
        if key not in mapping:
            raise ValueError(f"Unknown activation '{name}'. Supported: {list(mapping.keys())}")
        return mapping[key]


# ============================================================================
# 2. DENSE LAYER / TAM ƏLAQƏLİ TƏBƏQƏ (Z = XW + b, A = f(Z))
# ============================================================================

class DenseLayer:
    """Single fully-connected neural layer implemented in pure NumPy."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: str = "relu",
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.activation_name = activation.lower().strip()
        self.act_fn, self.act_deriv = Activation.get(self.activation_name)

        if rng is None:
            rng = np.random.default_rng(42)

        # He initialization for ReLU family; Xavier/Glorot for Tanh/Sigmoid/Linear
        if self.activation_name in ("relu", "leaky_relu"):
            scale = np.sqrt(2.0 / self.in_features)
        else:
            scale = np.sqrt(1.0 / self.in_features)

        self.W: np.ndarray = rng.normal(0.0, scale, size=(self.in_features, self.out_features))
        self.b: np.ndarray = np.zeros((1, self.out_features), dtype=np.float64)

        self.last_input: Optional[np.ndarray] = None
        self.last_z: Optional[np.ndarray] = None
        self.last_a: Optional[np.ndarray] = None

        self.dW: np.ndarray = np.zeros_like(self.W)
        self.db: np.ndarray = np.zeros_like(self.b)

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.last_input = X
        self.last_z = X @ self.W + self.b
        self.last_a = self.act_fn(self.last_z)
        return self.last_a

    def backward(self, grad_a: np.ndarray, l2_lambda: float = 0.0) -> np.ndarray:
        assert self.last_input is not None and self.last_z is not None
        grad_z = grad_a * self.act_deriv(self.last_z)
        self.dW = self.last_input.T @ grad_z + l2_lambda * self.W
        self.db = np.sum(grad_z, axis=0, keepdims=True)
        return grad_z @ self.W.T


# ============================================================================
# 3. OPTIMIZERS FROM SCRATCH / OPTİMİZATORLAR (SGD, Momentum, Adam)
# ============================================================================

class Optimizer:
    def step(self, layers: List[DenseLayer]) -> None:
        raise NotImplementedError


class SGDOptimizer(Optimizer):
    """Stochastic Gradient Descent with optional Momentum."""

    def __init__(self, lr: float = 0.01, momentum: float = 0.0) -> None:
        self.lr = lr
        self.momentum = momentum
        self.vW: List[np.ndarray] = []
        self.vb: List[np.ndarray] = []

    def step(self, layers: List[DenseLayer]) -> None:
        if not self.vW:
            self.vW = [np.zeros_like(layer.W) for layer in layers]
            self.vb = [np.zeros_like(layer.b) for layer in layers]

        for i, layer in enumerate(layers):
            self.vW[i] = self.momentum * self.vW[i] - self.lr * layer.dW
            self.vb[i] = self.momentum * self.vb[i] - self.lr * layer.db
            layer.W += self.vW[i]
            layer.b += self.vb[i]


class AdamOptimizer(Optimizer):
    """Adaptive Moment Estimation (Adam) implemented from scratch."""

    def __init__(
        self,
        lr: float = 0.003,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.mW: List[np.ndarray] = []
        self.vW: List[np.ndarray] = []
        self.mb: List[np.ndarray] = []
        self.vb: List[np.ndarray] = []

    def step(self, layers: List[DenseLayer]) -> None:
        if not self.mW:
            self.mW = [np.zeros_like(layer.W) for layer in layers]
            self.vW = [np.zeros_like(layer.W) for layer in layers]
            self.mb = [np.zeros_like(layer.b) for layer in layers]
            self.vb = [np.zeros_like(layer.b) for layer in layers]

        self.t += 1
        for i, layer in enumerate(layers):
            self.mW[i] = self.beta1 * self.mW[i] + (1.0 - self.beta1) * layer.dW
            self.vW[i] = self.beta2 * self.vW[i] + (1.0 - self.beta2) * (layer.dW ** 2)
            mW_hat = self.mW[i] / (1.0 - self.beta1 ** self.t)
            vW_hat = self.vW[i] / (1.0 - self.beta2 ** self.t)
            layer.W -= self.lr * mW_hat / (np.sqrt(vW_hat) + self.eps)

            self.mb[i] = self.beta1 * self.mb[i] + (1.0 - self.beta1) * layer.db
            self.vb[i] = self.beta2 * self.vb[i] + (1.0 - self.beta2) * (layer.db ** 2)
            mb_hat = self.mb[i] / (1.0 - self.beta1 ** self.t)
            vb_hat = self.vb[i] / (1.0 - self.beta2 ** self.t)
            layer.b -= self.lr * mb_hat / (np.sqrt(vb_hat) + self.eps)


# ============================================================================
# 4. MULTI-LAYER NEURAL NETWORK FROM SCRATCH / ÇOXTƏBƏQƏLİ NEYRON ŞƏBƏKƏSİ
# ============================================================================

class NeuralNetworkFromScratch:
    """
    Universal Multi-Layer Perceptron (MLP) written from scratch in NumPy.
    Supports:
      - task='regression': MSE Loss + Linear output (e.g. Car Price Prediction)
      - task='classification': Cross-Entropy Loss + Softmax output (e.g. Price Tier)
    """

    def __init__(
        self,
        layer_sizes: List[int],
        hidden_activation: str = "relu",
        task: str = "regression",
        optimizer_name: str = "adam",
        lr: float = 0.003,
        l2_lambda: float = 1e-4,
        seed: int = 42,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must contain at least input and output dimensions.")

        self.layer_sizes = [int(s) for s in layer_sizes]
        self.hidden_activation = hidden_activation.lower().strip()
        self.task = task.lower().strip()
        self.optimizer_name = optimizer_name.lower().strip()
        self.lr = float(lr)
        self.l2_lambda = float(l2_lambda)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.layers: List[DenseLayer] = []
        for i in range(len(self.layer_sizes) - 1):
            is_last = i == len(self.layer_sizes) - 2
            act = "linear" if is_last else self.hidden_activation
            self.layers.append(
                DenseLayer(self.layer_sizes[i], self.layer_sizes[i + 1], activation=act, rng=self.rng)
            )

        self.optimizer = self._build_optimizer(self.optimizer_name, self.lr)
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_metric": [],  # R2 for regression, Accuracy for classification
            "val_metric": [],
        }

    @staticmethod
    def _build_optimizer(name: str, lr: float) -> Optimizer:
        if name == "adam":
            return AdamOptimizer(lr=lr)
        elif name == "momentum":
            return SGDOptimizer(lr=lr, momentum=0.9)
        elif name == "sgd":
            return SGDOptimizer(lr=lr, momentum=0.0)
        raise ValueError(f"Unsupported optimizer '{name}'. Use sgd, momentum, or adam.")

    def forward(self, X: np.ndarray, return_all_layers: bool = False):
        activations = [X]
        out = X
        for layer in self.layers:
            out = layer.forward(out)
            activations.append(out)

        if self.task == "classification":
            out = Activation.softmax(out)
            activations[-1] = out

        if return_all_layers:
            return out, activations
        return out

    def compute_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        reg_loss = 0.5 * self.l2_lambda * sum(float(np.sum(layer.W ** 2)) for layer in self.layers)
        if self.task == "regression":
            y_t = y_true.reshape(y_pred.shape)
            # 0.5 * MSE makes analytical derivative cleanly (y_pred - y_true) / N
            data_loss = 0.5 * float(np.mean((y_pred - y_t) ** 2))
            return data_loss + reg_loss
        else:
            n = y_true.shape[0]
            log_p = -np.log(np.clip(y_pred[np.arange(n), y_true.astype(int)], 1e-12, 1.0))
            return float(np.mean(log_p)) + reg_loss

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """
        Propagates error backward through all layers and returns dL/dX (input gradient).
        """
        n = y_pred.shape[0]
        if self.task == "regression":
            y_t = y_true.reshape(y_pred.shape)
            grad = (y_pred - y_t) / n
        else:
            grad = y_pred.copy()
            grad[np.arange(n), y_true.astype(int)] -= 1.0
            grad /= n

        for layer in reversed(self.layers):
            grad = layer.backward(grad, l2_lambda=self.l2_lambda)
        return grad

    def input_sensitivity(self, X: np.ndarray) -> np.ndarray:
        """
        Computes |dy_pred / dX| for regression to quantify feature importance directly
        from our neural network's learned weights!
        """
        _ = self.forward(X)
        grad = np.ones((X.shape[0], self.layer_sizes[-1]), dtype=np.float64)
        for layer in reversed(self.layers):
            grad = grad * layer.act_deriv(layer.last_z)
            grad = grad @ layer.W.T
        return np.mean(np.abs(grad), axis=0)

    def train_step(self, X_batch: np.ndarray, y_batch: np.ndarray) -> float:
        y_pred = self.forward(X_batch)
        loss = self.compute_loss(y_pred, y_batch)
        self.backward(y_pred, y_batch)
        self.optimizer.step(self.layers)
        return loss

    def compute_metric(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        if self.task == "regression":
            return r2_score_np(y_true, y_pred)
        return float(np.mean(np.argmax(y_pred, axis=1) == y_true))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 150,
        batch_size: int = 32,
        snapshot_epochs: Optional[List[int]] = None,
        verbose: bool = False,
    ) -> Dict[int, List[Tuple[np.ndarray, np.ndarray]]]:
        n_samples = X_train.shape[0]
        snapshots: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
        snap_set = set(snapshot_epochs or [])

        if 0 in snap_set:
            snapshots[0] = [(layer.W.copy(), layer.b.copy()) for layer in self.layers]

        for epoch in range(1, epochs + 1):
            perm = self.rng.permutation(n_samples)
            X_shuf = X_train[perm]
            y_shuf = y_train[perm]

            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                self.train_step(X_shuf[start:end], y_shuf[start:end])

            tr_pred = self.forward(X_train)
            tr_loss = self.compute_loss(tr_pred, y_train)
            tr_metric = self.compute_metric(tr_pred, y_train)
            self.history["train_loss"].append(tr_loss)
            self.history["train_metric"].append(tr_metric)

            if X_val is not None and y_val is not None:
                val_pred = self.forward(X_val)
                val_loss = self.compute_loss(val_pred, y_val)
                val_metric = self.compute_metric(val_pred, y_val)
                self.history["val_loss"].append(val_loss)
                self.history["val_metric"].append(val_metric)

            if epoch in snap_set:
                snapshots[epoch] = [(layer.W.copy(), layer.b.copy()) for layer in self.layers]

            if verbose and (epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs):
                m_name = "R²" if self.task == "regression" else "Acc"
                val_str = (
                    f" | Val Loss: {self.history['val_loss'][-1]:.5f} | Val {m_name}: {self.history['val_metric'][-1]:.4f}"
                    if X_val is not None
                    else ""
                )
                print(f"Epoch {epoch:4d}/{epochs} | Train Loss: {tr_loss:.5f} | Train {m_name}: {tr_metric:.4f}{val_str}")

        return snapshots

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = self.forward(X)
        if self.task == "regression":
            return out.ravel()
        return np.argmax(out, axis=1)

    def predict_with_snapshot(self, X: np.ndarray, weights_snapshot: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        out = X
        for idx, (W, b) in enumerate(weights_snapshot):
            z = out @ W + b
            if idx == len(weights_snapshot) - 1:
                out = z
            else:
                act_fn, _ = Activation.get(self.hidden_activation)
                out = act_fn(z)
        return out.ravel() if self.task == "regression" else Activation.softmax(out)

    def count_parameters(self) -> int:
        return sum(layer.W.size + layer.b.size for layer in self.layers)

    def gradient_check(self, X_sample: np.ndarray, y_sample: np.ndarray, eps: float = 1e-5) -> Dict[str, float]:
        """
        Mathematical proof of Backpropagation accuracy using central finite differences:
            (L(theta + eps) - L(theta - eps)) / (2 * eps)
        """
        y_pred = self.forward(X_sample)
        self.backward(y_pred, y_sample)
        analytic_grads = [(layer.dW.copy(), layer.db.copy()) for layer in self.layers]

        max_rel_err = 0.0
        report: Dict[str, float] = {}

        for l_idx, layer in enumerate(self.layers):
            layer_err = 0.0
            for param, agrad in [(layer.W, analytic_grads[l_idx][0]), (layer.b, analytic_grads[l_idx][1])]:
                it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
                while not it.finished:
                    idx = it.multi_index
                    orig = float(param[idx])

                    param[idx] = orig + eps
                    loss_p = self.compute_loss(self.forward(X_sample), y_sample)

                    param[idx] = orig - eps
                    loss_m = self.compute_loss(self.forward(X_sample), y_sample)

                    param[idx] = orig
                    num_grad = (loss_p - loss_m) / (2.0 * eps)
                    ana_grad = float(agrad[idx])

                    rel = abs(ana_grad - num_grad) / max(1e-8, abs(ana_grad) + abs(num_grad))
                    layer_err = max(layer_err, rel)
                    max_rel_err = max(max_rel_err, rel)
                    it.iternext()
            report[f"layer_{l_idx + 1}"] = layer_err

        y_pred = self.forward(X_sample)
        self.backward(y_pred, y_sample)
        report["max_relative_error"] = max_rel_err
        return report

    def save(self, path: str | Path, extra_meta: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for i, layer in enumerate(self.layers):
            arrays[f"W_{i}"] = layer.W
            arrays[f"b_{i}"] = layer.b
        meta = {
            "layer_sizes": self.layer_sizes,
            "hidden_activation": self.hidden_activation,
            "task": self.task,
            "optimizer_name": self.optimizer_name,
            "lr": self.lr,
            "l2_lambda": self.l2_lambda,
            "seed": self.seed,
            "history": self.history,
            "extra_meta": extra_meta or {},
        }
        arrays["meta_json"] = np.array(json.dumps(meta))
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> Tuple["NeuralNetworkFromScratch", dict]:
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        model = cls(
            layer_sizes=meta["layer_sizes"],
            hidden_activation=meta["hidden_activation"],
            task=meta.get("task", "regression"),
            optimizer_name=meta["optimizer_name"],
            lr=meta["lr"],
            l2_lambda=meta["l2_lambda"],
            seed=meta["seed"],
        )
        for i, layer in enumerate(model.layers):
            layer.W = data[f"W_{i}"].copy()
            layer.b = data[f"b_{i}"].copy()
        model.history = meta.get("history", model.history)
        return model, meta.get("extra_meta", {})


# ============================================================================
# 5. REGRESSION METRICS & TABULAR PREPROCESSING IN PURE NUMPY
# ============================================================================

def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def mae_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true).ravel() - np.asarray(y_pred).ravel())))


def rmse_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true).ravel() - np.asarray(y_pred).ravel()) ** 2)))


def mape_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean(np.abs((yt - yp) / np.maximum(np.abs(yt), 1.0))) * 100.0)


class TabularCarPreprocessor:
    """
    Pure-NumPy feature normalizer (Z-score standardization + One-Hot Encoding)
    and target price scaler so no external ML library is required.
    """

    def __init__(self, num_cols: List[str], cat_cols: List[str]) -> None:
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.num_means: np.ndarray = np.array([])
        self.num_stds: np.ndarray = np.array([])
        self.categories: Dict[str, List[str]] = {}
        self.feature_names: List[str] = []
        self.y_mean: float = 0.0
        self.y_std: float = 1.0

    def fit(self, records: List[dict], y: Optional[np.ndarray] = None) -> "TabularCarPreprocessor":
        num_mat = np.array([[float(r[c]) for c in self.num_cols] for r in records], dtype=np.float64)
        self.num_means = num_mat.mean(axis=0)
        self.num_stds = np.where(num_mat.std(axis=0) < 1e-8, 1.0, num_mat.std(axis=0))

        self.categories = {}
        self.feature_names = list(self.num_cols)
        for col in self.cat_cols:
            cats = sorted({str(r[col]) for r in records})
            self.categories[col] = cats
            for cat in cats:
                self.feature_names.append(f"{col}={cat}")

        if y is not None:
            y_arr = np.asarray(y, dtype=np.float64).ravel()
            # Log-price standardization handles wide luxury-to-budget price range smoothly!
            log_y = np.log1p(y_arr)
            self.y_mean = float(log_y.mean())
            self.y_std = float(max(log_y.std(), 1e-8))
        return self

    def transform_X(self, records: List[dict]) -> np.ndarray:
        n = len(records)
        num_mat = np.array([[float(r[c]) for c in self.num_cols] for r in records], dtype=np.float64)
        num_norm = (num_mat - self.num_means) / self.num_stds

        cat_blocks = []
        for col in self.cat_cols:
            cats = self.categories[col]
            cat_to_idx = {c: i for i, c in enumerate(cats)}
            one_hot = np.zeros((n, len(cats)), dtype=np.float64)
            for row_i, r in enumerate(records):
                val = str(r[col])
                if val in cat_to_idx:
                    one_hot[row_i, cat_to_idx[val]] = 1.0
            cat_blocks.append(one_hot)

        return np.hstack([num_norm] + cat_blocks) if cat_blocks else num_norm

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        log_y = np.log1p(np.asarray(y, dtype=np.float64).ravel())
        return ((log_y - self.y_mean) / self.y_std).reshape(-1, 1)

    def inverse_transform_y(self, y_scaled: np.ndarray) -> np.ndarray:
        s = np.asarray(y_scaled, dtype=np.float64).ravel()
        return np.expm1(s * self.y_std + self.y_mean)

    def to_dict(self) -> dict:
        return {
            "num_cols": self.num_cols,
            "cat_cols": self.cat_cols,
            "num_means": self.num_means.tolist(),
            "num_stds": self.num_stds.tolist(),
            "categories": self.categories,
            "feature_names": self.feature_names,
            "y_mean": self.y_mean,
            "y_std": self.y_std,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TabularCarPreprocessor":
        obj = cls(d["num_cols"], d["cat_cols"])
        obj.num_means = np.array(d["num_means"], dtype=np.float64)
        obj.num_stds = np.array(d["num_stds"], dtype=np.float64)
        obj.categories = {k: list(v) for k, v in d["categories"].items()}
        obj.feature_names = list(d["feature_names"])
        obj.y_mean = float(d["y_mean"])
        obj.y_std = float(d["y_std"])
        return obj
