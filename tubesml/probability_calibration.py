import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.special import logit
from sklearn.base import BaseEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


def calibrate_probabilities(true_labels, oof_prob, pred_prob, method="platt"):
    """
    Calibrate predicted probabilities using out-of-fold predictions.

    Fits a calibration model on the out-of-fold predictions and their true labels,
    then applies the fitted calibration to a separate set of predicted probabilities.
    The original shape of the predictions is preserved.

    :param true_labels: numpy array or pandas Series.
                        True binary labels corresponding to the out-of-fold predictions.

    :param oof_prob: numpy array.
                    Out-of-fold predicted probabilities for the positive class.
                    Values must be between 0 and 1.

    :param pred_prob: numpy array.
                    Predicted probabilities to calibrate. It can be a one-dimensional
                    array or a multidimensional array containing the predictions
                    obtained from different cross-validation folds.

    :param method: string, default='platt'.
                Calibration method. Supported values are:

                - ``platt``: logistic regression applied to logit-transformed probabilities.
                - ``isotonic``: non-parametric calibration using isotonic regression.
                - ``beta``: parametric calibration using logarithmic transformations
                    of the predicted probabilities.

    :return: numpy array with the calibrated probabilities, preserving the original
            shape of `pred_prob`.
    """
    method_dict = {"isotonic": IsotonicCalibrator, "platt": PlattCalibrator, "beta": BetaCalibrator}

    if method not in method_dict.keys():
        raise AttributeError(f"{method} method not supported. Allowed values: {method_dict.keys().tolist()}")

    calibrator = method_dict[method]()
    calibrator.fit(oof_prob, true_labels)
    calibrated_probabilities = calibrator.predict_proba(pred_prob)

    return calibrated_probabilities


class PlattCalibrator(BaseEstimator):
    """
    Calibrate binary classification probabilities using Platt scaling.

    Fits a logistic regression model on the logit-transformed predicted probabilities.
    The fitted model is then used to transform uncalibrated probabilities into
    calibrated probabilities.

    :param C: float, default=1e6.
            Inverse regularization strength of the logistic regression model.
            Larger values correspond to weaker regularization.

    :param eps: float, default=1e-7.
                Small value used to clip probabilities before applying the logit
                transformation, avoiding numerical issues with probabilities
                equal to 0 or 1.
    """

    def __init__(self, C=1e6, eps=1e-7):
        self.C = C
        self.eps = eps

    def _features(self, probabilities):
        """
        Transform probabilities into logit features.

        :param probabilities: numpy array.
                            One-dimensional array of predicted probabilities
                            between 0 and 1.

        :return: numpy array of shape (n_samples, 1) containing the logit-transformed
                probabilities.
        """
        p = np.asarray(probabilities, dtype=float)
        if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
            raise ValueError("Excpected 1D array or finite probabilities in [0,1]")
        if not 0 < self.eps < 0.5:
            raise ValueError("eps must be between 0 and 0.5")
        return logit(np.clip(p, self.eps, 1 - self.eps)).reshape(-1, 1)

    def fit(self, oof_probabilities, y_true):
        """
        Fit the calibration model using out-of-fold predictions.

        :param oof_probabilities: numpy array.
                                Out-of-fold predicted probabilities for the
                                positive class.

        :param y_true: numpy array or pandas Series.
                    True binary labels corresponding to the out-of-fold predictions.

        :return: fitted PlattCalibrator instance.
        """
        X = self._features(oof_probabilities)
        y = np.asarray(y_true).ravel()

        self.model_ = LogisticRegression(C=self.C, solver="lbfgs", max_iter=1000, random_state=342)
        self.model_.fit(X, y)
        return self

    def predict(self, probabilities):
        """
        Calculate calibrated probabilities using the fitted logistic regression model.

        :param probabilities: numpy array.
                            One-dimensional array of uncalibrated probabilities.

        :return: numpy array with the calibrated probabilities for the positive class.
        """
        return self.model_.predict_proba(self._features(probabilities))[:, 1]

    def predict_proba(self, fold_probabilities):
        """
        Calibrate predicted probabilities while preserving their original shape.

        :param fold_probabilities: numpy array.
                                Predicted probabilities to calibrate. Can contain
                                predictions from multiple cross-validation folds.

        :return: numpy array with the calibrated probabilities, preserving the shape
                of `fold_probabilities`.
        """
        folds = np.asarray(fold_probabilities, dtype=float)
        calibrated = self.predict(folds.ravel()).reshape(folds.shape)

        return calibrated


class IsotonicCalibrator(BaseEstimator):
    """
    Calibrate binary classification probabilities using isotonic regression.

    Fits a non-parametric, monotonically increasing mapping between predicted
    probabilities and observed binary outcomes.

    The calibration mapping is constrained to return probabilities between 0 and 1.
    Predictions outside the range observed during fitting are clipped to the
    nearest fitted boundary value.

    Unlike parametric calibration methods, isotonic regression does not assume
    a specific functional relationship between the original and calibrated
    probabilities.
    """

    def __init__(self):
        self.model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")

    def fit(self, oof_probabilities, y_true):
        """
        Fit the isotonic regression model using out-of-fold predictions.

        :param oof_probabilities: numpy array.
                                Out-of-fold predicted probabilities for the
                                positive class.

        :param y_true: numpy array or pandas Series.
                    True binary labels corresponding to the out-of-fold predictions.

        :return: None. The underlying isotonic regression model is fitted in place.
        """
        self.model.fit(np.asarray(oof_probabilities).ravel(), np.asarray(y_true).ravel())
        return self

    def predict(self, probabilities):
        """
        Calculate calibrated probabilities using the fitted isotonic regression model.

        :param probabilities: numpy array.
                            Uncalibrated predicted probabilities.

        :return: numpy array with the calibrated probabilities for the positive class.
        """
        return self.model.predict(np.asarray(probabilities).ravel())

    def predict_proba(self, fold_probabilities):
        """
        Calibrate predicted probabilities while preserving their original shape.

        :param fold_probabilities: numpy array.
                                Predicted probabilities to calibrate. Can contain
                                predictions from multiple cross-validation folds.

        :return: numpy array with the calibrated probabilities, preserving the shape
                of `fold_probabilities`.
        """
        folds = np.asarray(fold_probabilities)
        calibrated = self.predict(folds.ravel()).reshape(folds.shape)

        return calibrated


class BetaCalibrator(BaseEstimator):
    """
    Calibrate binary classification probabilities using beta calibration.

    Fits a parametric calibration mapping based on logarithmic transformations
    of the predicted probabilities.

    The calibrated probabilities are calculated as:

        sigmoid(a * log(p) - b * log(1-p) + c)

    where a, b and c are coefficients estimated by minimizing the binary log loss.

    The coefficients a and b are constrained to be non-negative to ensure that
    the calibration mapping is monotonically non-decreasing.

    :param eps: float, default=1e-7.
                Small value used to clip probabilities before applying logarithmic
                transformations, avoiding numerical issues with probabilities
                equal to 0 or 1.
    """

    def __init__(self, eps=1e-7):
        self.eps = eps

    def _features(self, probabilities):
        """
        Transform probabilities into logarithmic features for beta calibration.

        For each probability p, two features are calculated: log(p) and -log(1-p).

        :param probabilities: numpy array.
                            Uncalibrated predicted probabilities between 0 and 1.

        :return: numpy array of shape (n_samples, 2) containing the logarithmic
                features used for calibration.
        """
        p = np.asarray(probabilities, dtype=float).ravel()

        if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
            raise ValueError("Excpected 1D array or finite probabilities in [0,1]")

        p = np.clip(p, self.eps, 1 - self.eps)

        return np.column_stack(np.log(p), -np.log1p(-p))

    def fit(self, oof_probabilities, y_true):
        """
        Fit the beta calibration coefficients using out-of-fold predictions.

        The coefficients are estimated by minimizing binary log loss using the
        L-BFGS-B optimization algorithm.

        If optimization fails, the coefficients are set to their initial values
        [1.0, 1.0, 0.0], corresponding to the identity calibration mapping
        for probabilities unaffected by clipping.

        :param oof_probabilities: numpy array.
                                Out-of-fold predicted probabilities for the
                                positive class.

        :param y_true: numpy array or pandas Series.
                    True binary labels corresponding to the out-of-fold predictions.
                    Values must be 0 or 1.

        :return: fitted BetaCalibrator instance.
        """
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
        """
        Calculate calibrated probabilities using the fitted beta calibration coefficients.

        :param probabilities: numpy array.
                            Uncalibrated predicted probabilities for the positive class.

        :return: numpy array with the calibrated probabilities for the positive class.
        """
        X = self._features(probabilities)

        a, b, c = self.coef_

        return expit(a * X[:, 0] + b * X[:, 1] + c)

    def predict_proba(self, fold_probabilities):
        """
        Calibrate predicted probabilities while preserving their original shape.

        :param fold_probabilities: numpy array.
                                Predicted probabilities to calibrate. Can contain
                                predictions from multiple cross-validation folds.

        :return: numpy array with the calibrated probabilities, preserving the shape
                of `fold_probabilities`.
        """
        folds = np.asarray(fold_probabilities)
        calibrated = self.predict(folds.ravel()).reshape(folds.shape)

        return calibrated
