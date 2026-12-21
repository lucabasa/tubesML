import inspect
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ttest_rel
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.metrics import log_loss
from statsmodels.stats.contingency_tables import mcnemar


class CompareModels:
    """
    Compare predictions from two models on the same evaluation dataset.

    Supports regression, binary classification, probability evaluation,
    statistical significance testing, model stability comparisons,
    and regression prediction interval evaluation.

    :param data: Feature data corresponding to the evaluation observations.
    :type data: pandas.DataFrame
    :param true_label: Observed target values.
    :type true_label: array-like
    :param pred_1: Predictions from Model 1.
    :type pred_1: array-like
    :param pred_2: Predictions from Model 2.
    :type pred_2: array-like
    :param metric_func: Function used to evaluate model performance.
    :type metric_func: callable
    :param res_dict_1: Optional results dictionary from Model 1's CrossValidate.
    :type res_dict_1: dict or None
    :param res_dict_2: Optional results dictionary from Model 2's CrossValidate.
    :type res_dict_2: dict or None
    :param regression: Whether the problem is regression.
    :type regression: bool
    :param probabilities: Whether classification predictions are probabilities.
    :type probabilities: bool

    :raises ValueError: If input lengths or prediction values are invalid.

    .. note::
        Statistical inference assumes independent evaluation observations.
        Tests on OOF predictions should be considered exploratory.

        Prediction intervals must be provided as calibrated half-widths.
    """

    def __init__(
        self,
        data,
        true_label,
        pred_1,
        pred_2,
        metric_func,
        res_dict_1=None,
        res_dict_2=None,
        regression=True,
        probabilities=True,
    ):
        self.data = data
        self.true_label = np.asarray(true_label).ravel()
        self.pred_1 = np.asarray(pred_1).ravel()
        self.pred_2 = np.asarray(pred_2).ravel()

        self.metric_func = metric_func
        self.regression = regression
        self.probabilities = probabilities if not regression else False

        self.res_dict_1 = res_dict_1 or {}
        self.res_dict_2 = res_dict_2 or {}

        self._check_input()

        self.pred_df = pd.DataFrame(
            {
                "True Value": self.true_label,
                "Model 1": self.pred_1,
                "Model 2": self.pred_2,
            }
        )

        self.prediction_intervals = all("test_intervals" in d for d in (self.res_dict_1, self.res_dict_2))

        self.interval_df = self._build_interval_df()

    def _check_input(self):
        """
        Validate prediction lengths, missing values, and probability ranges.

        :raises ValueError: If inputs are inconsistent or invalid.
        """
        n = len(self.true_label)

        if n == 0 or any(len(x) != n for x in (self.data, self.pred_1, self.pred_2)):
            raise ValueError("Data, labels and predictions must have the same nonzero length.")

        for x in (self.true_label, self.pred_1, self.pred_2):
            if pd.isna(x).any():
                raise ValueError("Missing values are not supported.")

        if self.regression:
            for x in (self.true_label, self.pred_1, self.pred_2):
                if not np.issubdtype(x.dtype, np.number):
                    raise ValueError("Regression inputs must be numeric.")
                if not np.all(np.isfinite(x)):
                    raise ValueError("Regression inputs must be finite.")

        if not self.regression and self.probabilities:
            if not np.all(np.isin(self.true_label, [0, 1])):
                raise ValueError("Probability comparisons require binary labels 0 and 1.")

            for p in (self.pred_1, self.pred_2):
                if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
                    raise ValueError("Probabilities must be finite and between 0 and 1.")

    def _build_interval_df(self):
        """
        Prepare model stability and prediction interval information.

        :return: DataFrame containing predictions and optional uncertainty estimates.
        :rtype: pandas.DataFrame
        """
        df = pd.DataFrame(
            {
                "true_label": self.true_label,
                "predicted_label_model_1": self.pred_1,
                "predicted_label_model_2": self.pred_2,
            }
        )

        if self.regression:
            ranks = pd.Series(self.true_label).rank(method="first")

            df["target_quantile"] = (
                pd.qcut(
                    ranks,
                    q=min(5, len(df)),
                    labels=False,
                )
                + 1
            )

        for i, res_dict in enumerate(
            (self.res_dict_1, self.res_dict_2),
            start=1,
        ):
            if "fold_predictions" in res_dict:
                folds = np.asarray(
                    res_dict["fold_predictions"],
                    dtype=float,
                )

                if folds.ndim != 2 or folds.shape[0] != len(df):
                    raise ValueError("fold_predictions must have shape " "(n_samples, n_folds).")

                if not np.all(np.isfinite(folds)):
                    raise ValueError("Fold predictions must be finite.")

                df[f"prediction_spread_model_{i}"] = np.ptp(
                    folds,
                    axis=1,
                )

            if "test_intervals" in res_dict:
                widths = np.asarray(
                    res_dict["test_intervals"],
                    dtype=float,
                )

                if widths.shape != (len(df),) or not np.all(np.isfinite(widths)) or np.any(widths < 0):
                    raise ValueError(
                        "test_intervals must contain one finite, " "nonnegative half-width per observation."
                    )

                df[f"prediction_interval_half_width_model_{i}"] = widths

        return df

    def compare_metrics(self, greater_is_better=None, plot=True):
        """
        Calculate and optionally plot the selected metric for both models.

        :param greater_is_better: Whether larger metric values indicate better performance.
        :type greater_is_better: bool or None
        :param plot: Whether to display a bar chart.
        :type plot: bool

        :return: Metric values for both models.
        :rtype: pandas.Series
        """

        def evaluate(pred):
            try:
                signature = inspect.signature(self.metric_func)

                key = (
                    "y_score"
                    if "y_score" in signature.parameters and "y_pred" not in signature.parameters
                    else "y_pred"
                )

                return float(
                    self.metric_func(
                        y_true=self.true_label,
                        **{key: pred},
                    )
                )
            except (TypeError, ValueError):
                return float(self.metric_func(self.true_label, pred))

        score_1 = evaluate(self.pred_1)
        score_2 = evaluate(self.pred_2)

        result = pd.Series(
            {
                "Model 1": score_1,
                "Model 2": score_2,
            },
            name="metric",
        )

        if plot:
            fig, ax = plt.subplots(figsize=(8, 4))

            result.plot.bar(ax=ax, rot=0)

            difference = score_1 - score_2

            title = f"Model 1 - Model 2 = {difference:.4g}"

            if greater_is_better is not None:
                if score_1 == score_2:
                    winner = "Tie"
                elif (score_1 > score_2) == greater_is_better:
                    winner = "Model 1"
                else:
                    winner = "Model 2"

                title += f" | Better: {winner}"

            ax.set_title(title)
            ax.set_ylabel(getattr(self.metric_func, "__name__", "Metric"))

            fig.tight_layout()
            plt.show()

        return result

    def _correct(self, threshold=0.5):
        """
        Determine whether each classification prediction is correct.

        :param threshold: Decision threshold for binary probabilities.
        :type threshold: float

        :return: Boolean correctness arrays for both models.
        :rtype: tuple[numpy.ndarray, numpy.ndarray]
        """
        if self.regression:
            raise ValueError("Classification correctness is not defined for regression.")

        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")

        if self.probabilities:
            p1 = (self.pred_1 >= threshold).astype(int)
            p2 = (self.pred_2 >= threshold).astype(int)
        else:
            p1 = self.pred_1
            p2 = self.pred_2

        return (
            p1 == self.true_label,
            p2 == self.true_label,
        )

    def _plot_agreement(self, right_1, right_2, ax):
        """
        Plot the correctness agreement between two models.

        :param right_1: Boolean correctness indicators for Model 1.
        :type right_1: numpy.ndarray
        :param right_2: Boolean correctness indicators for Model 2.
        :type right_2: numpy.ndarray
        :param ax: Matplotlib axis.
        :type ax: matplotlib.axes.Axes

        :return: Updated axis.
        :rtype: matplotlib.axes.Axes
        """
        cm = np.array(
            [
                [
                    np.mean(~right_1 & right_2),
                    np.mean(right_1 & right_2),
                ],
                [
                    np.mean(~right_1 & ~right_2),
                    np.mean(right_1 & ~right_2),
                ],
            ]
        )

        sns.heatmap(
            cm,
            ax=ax,
            annot=True,
            fmt=".1%",
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=["Wrong", "Correct"],
            yticklabels=["Correct", "Wrong"],
        )

        ax.set_xlabel("Model 1")
        ax.set_ylabel("Model 2")
        ax.set_title("Prediction correctness agreement")

        return ax

    def compare_predictions(
        self,
        error_margin=0.05,
        error_type="relative",
        threshold=0.5,
    ):
        """
        Visually compare predictions and prediction correctness.

        For regression, correctness is defined by an absolute or relative
        error threshold. For classification, correctness is determined by
        comparing predicted and observed classes.

        :param error_margin: Maximum acceptable regression prediction error.
        :type error_margin: float
        :param error_type: Regression error definition, either 'absolute' or 'relative'.
        :type error_type: str
        :param threshold: Classification threshold for predicted probabilities.
        :type threshold: float

        :return: None. Displays comparison plots.
        :rtype: None
        """
        if self.regression:
            if error_margin < 0:
                raise ValueError("error_margin cannot be negative.")

            if error_type not in ("absolute", "relative"):
                raise ValueError("error_type must be 'absolute' or 'relative'.")

            if error_type == "relative":
                if np.any(self.true_label == 0):
                    raise ValueError("Relative error is undefined for zero targets.")

                scale = np.abs(self.true_label)
            else:
                scale = 1

            right_1 = np.abs(self.true_label - self.pred_1) / scale <= error_margin

            right_2 = np.abs(self.true_label - self.pred_2) / scale <= error_margin

        else:
            right_1, right_2 = self._correct(threshold)

        if self.regression or self.probabilities:
            fig, ax = plt.subplots(1, 2, figsize=(12, 5))

            self._plot_agreement(right_1, right_2, ax[0])

            ax[1].scatter(
                self.pred_1,
                self.pred_2,
                alpha=0.6,
            )

            low = min(self.pred_1.min(), self.pred_2.min())
            high = max(self.pred_1.max(), self.pred_2.max())

            ax[1].plot(
                [low, high],
                [low, high],
                "--",
                color="gray",
            )

            ax[1].set_xlabel("Model 1")
            ax[1].set_ylabel("Model 2")
            ax[1].set_title("Prediction comparison")
            ax[1].set_aspect("equal", adjustable="box")

        else:
            fig, ax = plt.subplots(figsize=(7, 5))
            self._plot_agreement(right_1, right_2, ax)

        fig.tight_layout()
        plt.show()

    def _losses(self, loss, threshold=0.5):
        """
        Calculate observation-level losses for both models.

        :param loss: Loss function name.
        :type loss: str
        :param threshold: Classification decision threshold.
        :type threshold: float

        :return: Arrays of observation-level losses.
        :rtype: tuple[numpy.ndarray, numpy.ndarray]

        :raises ValueError: If the loss is incompatible with the task.
        """
        y = self.true_label

        if self.regression:
            if loss == "squared":
                return (
                    (y - self.pred_1) ** 2,
                    (y - self.pred_2) ** 2,
                )

            if loss == "absolute":
                return (
                    np.abs(y - self.pred_1),
                    np.abs(y - self.pred_2),
                )

        elif self.probabilities:
            if loss == "brier":
                return (
                    (y - self.pred_1) ** 2,
                    (y - self.pred_2) ** 2,
                )

            if loss == "log_loss":
                eps = 1e-15

                p1 = np.clip(self.pred_1, eps, 1 - eps)
                p2 = np.clip(self.pred_2, eps, 1 - eps)

                return (
                    -(y * np.log(p1) + (1 - y) * np.log1p(-p1)),
                    -(y * np.log(p2) + (1 - y) * np.log1p(-p2)),
                )

        if not self.regression and loss == "zero_one":
            right_1, right_2 = self._correct(threshold)

            return (
                (~right_1).astype(float),
                (~right_2).astype(float),
            )

        raise ValueError(f"Loss '{loss}' is not supported for this prediction type.")

    def statistical_significance(
        self,
        error_margin=None,
        loss=None,
        threshold=0.5,
        n_bootstrap=2000,
        random_state=42,
    ):
        """
        Compare paired model losses using statistical inference.

        For classification correctness, performs an exact McNemar test.
        For continuous losses, performs a paired t-test and calculates
        a paired bootstrap confidence interval for the mean loss difference.

        Differences are calculated as Model 1 minus Model 2.
        Positive values therefore favor Model 2 when comparing losses.

        :param error_margin: Deprecated parameter retained for compatibility.
        :type error_margin: float or None
        :param loss: Loss function. Supported values are 'squared', 'absolute',
            'brier', 'log_loss', and 'zero_one'.
        :type loss: str or None
        :param threshold: Decision threshold for classification probabilities.
        :type threshold: float
        :param n_bootstrap: Number of bootstrap resamples.
        :type n_bootstrap: int
        :param random_state: Random seed.
        :type random_state: int

        :return: Dictionary containing test statistics, p-values,
            loss differences, and confidence intervals.
        :rtype: dict

        :raises ValueError: If the selected loss or bootstrap configuration is invalid.

        .. warning::
            Inference assumes independent evaluation observations.
            Results calculated on OOF predictions are exploratory.
        """
        if error_margin is not None:
            warnings.warn(
                "error_margin is deprecated. Use threshold for classification.",
                DeprecationWarning,
                stacklevel=2,
            )

        if loss is None:
            if self.regression:
                loss = "squared"
            elif self.probabilities:
                loss = "brier"
            else:
                loss = "zero_one"

        if loss == "zero_one":
            right_1, right_2 = self._correct(threshold)

            b = int(np.sum(right_1 & ~right_2))
            c = int(np.sum(~right_1 & right_2))

            table = np.array(
                [
                    [np.sum(right_1 & right_2), b],
                    [c, np.sum(~right_1 & ~right_2)],
                ]
            )

            if b + c == 0:
                p_value = 1.0
            else:
                p_value = float(mcnemar(table, exact=True).pvalue)

            return {
                "test": "McNemar exact",
                "table": table,
                "discordant_model_1_only": b,
                "discordant_model_2_only": c,
                "p_value": p_value,
            }

        loss_1, loss_2 = self._losses(loss, threshold)

        differences = np.asarray(
            loss_1 - loss_2,
            dtype=float,
        )

        if not isinstance(n_bootstrap, int) or n_bootstrap < 100:
            raise ValueError("n_bootstrap must be an integer of at least 100.")

        rng = np.random.default_rng(random_state)

        bootstrap_means = np.empty(n_bootstrap)

        # Process bootstrap samples in batches to limit memory usage.
        for start in range(0, n_bootstrap, 256):
            end = min(start + 256, n_bootstrap)

            indices = rng.integers(
                0,
                len(differences),
                size=(end - start, len(differences)),
            )

            bootstrap_means[start:end] = differences[indices].mean(axis=1)

        ci_lower, ci_upper = np.quantile(
            bootstrap_means,
            [0.025, 0.975],
        )

        if len(differences) > 1:
            test = ttest_rel(loss_1, loss_2)
            statistic = float(test.statistic)
            p_value = float(test.pvalue)
        else:
            statistic = np.nan
            p_value = np.nan

        return {
            "test": "paired losses",
            "loss": loss,
            "mean_loss_model_1": float(np.mean(loss_1)),
            "mean_loss_model_2": float(np.mean(loss_2)),
            "mean_difference": float(np.mean(differences)),
            "ci_95": (float(ci_lower), float(ci_upper)),
            "t_statistic": statistic,
            "p_value": p_value,
            "n_observations": len(differences),
        }

    def _plot_grouped(self, columns, title, ylabel):
        """
        Plot overall and target-quantile comparisons.

        :param columns: Names of the two columns to compare.
        :type columns: list[str]
        :param title: Figure title.
        :type title: str
        :param ylabel: Vertical axis label.
        :type ylabel: str

        :return: Data used to construct the plots.
        :rtype: pandas.DataFrame
        """
        if not self.regression:
            raise ValueError("Target quantile comparisons require regression.")

        if not all(c in self.interval_df for c in columns):
            raise ValueError("Both result dictionaries must contain the required values.")

        tmp = self.interval_df[["target_quantile", *columns]].copy()

        tmp = tmp.rename(
            columns={
                columns[0]: "Model 1",
                columns[1]: "Model 2",
            }
        )

        fig, ax = plt.subplots(1, 2, figsize=(12, 4))

        tmp[["Model 1", "Model 2"]].mean().plot.bar(
            ax=ax[0],
            rot=0,
        )

        grouped = tmp.groupby("target_quantile")[["Model 1", "Model 2"]].mean()

        grouped.plot.bar(ax=ax[1], rot=0)

        ax[0].set_ylabel(ylabel)
        ax[1].set_ylabel(ylabel)
        ax[1].set_xlabel("Target quantile")

        fig.suptitle(title)
        fig.tight_layout()
        plt.show()

        return tmp

    def compare_model_stability(self):
        """
        Compare fold prediction spreads between two regression models.

        The spread is the difference between the maximum and minimum
        predictions across fitted fold models.

        :return: DataFrame containing model spreads and target quantiles.
        :rtype: pandas.DataFrame

        :raises ValueError: If fold predictions are unavailable.

        .. note::
            Fold prediction spread is a descriptive measure of model
            instability, not a confidence interval.
        """
        return self._plot_grouped(
            [
                "prediction_spread_model_1",
                "prediction_spread_model_2",
            ],
            title="Fold prediction spread",
            ylabel="Prediction range",
        )

    def compare_prediction_intervals(self, coverage=0.9):
        """
        Compare regression prediction interval coverage and efficiency.

        Calculates empirical coverage, average interval half-width,
        and the mean interval score.

        :param coverage: Nominal target coverage probability.
        :type coverage: float

        :return: DataFrame containing interval evaluation metrics.
        :rtype: pandas.DataFrame

        :raises ValueError: If prediction intervals are unavailable
            or the coverage parameter is invalid.
        """
        if not self.regression or not self.prediction_intervals:
            raise ValueError("Both regression models must provide test_intervals.")

        if not 0 < coverage < 1:
            raise ValueError("coverage must be strictly between 0 and 1.")

        self._plot_grouped(
            [
                "prediction_interval_half_width_model_1",
                "prediction_interval_half_width_model_2",
            ],
            title="Prediction interval half-width",
            ylabel="Half-width",
        )

        tmp = self.interval_df[["target_quantile"]].copy()

        summary = {}

        for i, predictions in (
            (1, self.pred_1),
            (2, self.pred_2),
        ):
            widths = self.interval_df[f"prediction_interval_half_width_model_{i}"].to_numpy()

            errors = np.abs(self.true_label - predictions)

            covered = errors <= widths

            interval_scores = 2 * widths + 2 / (1 - coverage) * np.maximum(errors - widths, 0)

            tmp[f"Model {i}"] = covered

            summary[f"Model {i}"] = {
                "coverage": float(covered.mean()),
                "mean_half_width": float(widths.mean()),
                "mean_interval_score": float(interval_scores.mean()),
            }

        fig, ax = plt.subplots(1, 2, figsize=(12, 4))

        tmp[["Model 1", "Model 2"]].mean().plot.bar(
            ax=ax[0],
            rot=0,
        )

        tmp.groupby("target_quantile")[["Model 1", "Model 2"]].mean().plot.bar(
            ax=ax[1],
            rot=0,
        )

        for axis in ax:
            axis.axhline(
                coverage,
                linestyle="--",
                color="gray",
            )
            axis.set_ylim(0, 1)
            axis.set_ylabel("Empirical coverage")

        ax[1].set_xlabel("Target quantile")

        fig.suptitle("Prediction interval coverage")
        fig.tight_layout()
        plt.show()

        return pd.DataFrame(summary).T

    def compare_probability_calibration(self, n_bins=10):
        """
        Compare binary probability quality and calibration.

        Calculates Brier score and log loss for both models and
        displays reliability diagrams using quantile-based bins.

        :param n_bins: Number of bins used in reliability diagrams.
        :type n_bins: int

        :return: DataFrame containing Brier scores and log losses.
        :rtype: pandas.DataFrame

        :raises ValueError: If the predictions are not binary probabilities.
        """
        if self.regression or not self.probabilities:
            raise ValueError("Probability calibration comparison requires " "binary probability predictions.")

        if not isinstance(n_bins, int) or n_bins < 2:
            raise ValueError("n_bins must be an integer >= 2.")

        metrics = {}

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.plot(
            [0, 1],
            [0, 1],
            "--",
            color="gray",
            label="Perfect calibration",
        )

        for name, probabilities in (
            ("Model 1", self.pred_1),
            ("Model 2", self.pred_2),
        ):
            metrics[name] = {
                "brier": brier_score_loss(
                    self.true_label,
                    probabilities,
                ),
                "log_loss": log_loss(
                    self.true_label,
                    np.clip(
                        probabilities,
                        1e-15,
                        1 - 1e-15,
                    ),
                    labels=[0, 1],
                ),
            }

            fraction_positive, mean_probability = calibration_curve(
                self.true_label,
                probabilities,
                n_bins=n_bins,
                strategy="quantile",
            )

            ax.plot(
                mean_probability,
                fraction_positive,
                marker="o",
                label=name,
            )

        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive rate")
        ax.set_title("Probability calibration")
        ax.legend()

        fig.tight_layout()
        plt.show()

        return pd.DataFrame(metrics).T
