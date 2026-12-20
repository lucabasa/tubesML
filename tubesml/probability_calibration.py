import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.special import logit
from sklearn.base import BaseEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


def calibrate_probabilities(true_labels, oof_prob, pred_prob, method="platt"):
    method_dict = {"isotonic": IsotonicCalibrator, "platt": PlattCalibrator, "beta": BetaCalibrator}

    if method not in method_dict.keys():
        raise AttributeError(f"{method} method not supported. Allowed values: {method_dict.keys().tolist()}")

    calibrator = method_dict[method]()
    calibrator.fit(oof_prob, true_labels)
    calibrated_probabilities = calibrator.predict_proba(pred_prob)

    return calibrated_probabilities


class PlattCalibrator(BaseEstimator):
    def __init__(self, C=1e6, eps=1e-7):
        self.C = C
        self.eps = eps

    def _features(self, probabilities):
        p = np.asarray(probabilities, dtype=float)
        if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
            raise ValueError("Excpected 1D array or finite probabilities in [0,1]")
        if not 0 < self.eps < 0.5:
            raise ValueError("eps must be between 0 and 0.5")
        return logit(np.clip(p, self.eps, 1 - self.eps)).reshape(-1, 1)

    def fit(self, oof_probabilities, y_true):
        X = self._features(oof_probabilities)
        y = np.asarray(y_true).ravel()

        self.model_ = LogisticRegression(C=self.C, solver="lbfgs", max_iter=1000, random_state=342)
        self.model_.fit(X, y)
        return self

    def predict(self, probabilities):
        return self.model_.predict_proba(self._features(probabilities))[:, 1]

    def predict_proba(self, fold_probabilities):
        folds = np.asarray(fold_probabilities, dtype=float)
        calibrated = self.predict(folds.ravel()).reshape(folds.shape)

        return calibrated


class IsotonicCalibrator(BaseEstimator):
    def __init__(self):
        self.model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")

    def fit(self, oof_probabilities, y_true):
        self.model.fit(np.asarray(oof_probabilities).ravel(), np.asarray(y_true).ravel())

    def predict(self, probabilities):
        return self.model.predict(np.asarray(probabilities).ravel())

    def predict_proba(self, fold_probabilities):
        folds = np.asarray(fold_probabilities)
        calibrated = self.predict(folds.ravel()).reshape(folds.shape)

        return calibrated


class BetaCalibrator(BaseEstimator):
    def __init__(self, eps=1e-7):
        self.eps = eps

    def _features(self, probabilities):
        p = np.asarray(probabilities, dtype=float).ravel()

        if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
            raise ValueError("Excpected 1D array or finite probabilities in [0,1]")

        p = np.clip(p, self.eps, 1 - self.eps)

        return np.column_stack(np.log(p), -np.log1p(-p))

    def fit(self, oof_probabilities, y_true):
        X = self._features(oof_probabilities)
        y = np.asarray(y_true).ravel()

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Labels must be binary (0 or 1)")

        def objective(params):
            a, b, c = params
            probabilities = expit(a * X[:, 0] + b * X[:, 1] + c)
            return log_loss(y, probabilities, labels=[0, 1])

        result = minimize(objective, x0=[1.0, 1.0, 0.0], method="L-BFGS-B", bounds=[(0, None), (0, None), (None, None)])

        if not result.success:
            print(f"Beta calibration failed: {result.message}")
            self.coef_ = np.array([1.0, 1.0, 0.0])
        else:
            self.coef_ = result.x

        return self

    def predict(self, probabilities):
        X = self._features(probabilities)

        a, b, c = self.coef_

        return expit(a * X[:, 0] + b * X[:, 1] + c)

    def predict_proba(self, fold_probabilities):
        folds = np.asarray(fold_probabilities)
        calibrated = self.predict(folds.ravel()).reshape(folds.shape)

        return calibrated
