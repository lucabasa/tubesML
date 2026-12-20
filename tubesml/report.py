__author__ = "lucabasa"
__version__ = "3.0.0"
__status__ = "development"

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report, roc_curve, confusion_matrix
from sklearn.calibration import calibration_curve

import warnings


def _plot_diagonal(ax):
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    low = min(xmin, xmax)
    high = max(xmin, xmax)
    scl = (high - low) / 100

    line = pd.DataFrame(
        {"x": np.arange(low, high, scl), "y": np.arange(low, high, scl)}  # small hack for a diagonal line
    )
    ax.plot(line.x, line.y, color="black", linestyle="--")

    return ax


def _plot_simple_predictions(fig, ax, tmp, hue):
    legend = False
    addition = ""
    if hue is not None:
        if tmp[hue].nunique() > 5:
            warnings.warn(f"{hue} has more than 5 unique values, hue will be ignored", UserWarning)
            hue = None
        else:
            legend = True
            addition = f" by {hue}"

    sns.scatterplot(x="True Label", y="Prediction", data=tmp, ax=ax[0], hue=hue, legend=legend, alpha=0.5)

    ax[0] = _plot_diagonal(ax[0])
    ax[0].set_title(f"True Label vs Prediction{addition}", fontsize=14)

    sns.histplot(data=tmp, x=tmp["True Label"], kde=True, ax=ax[1], color="blue", label="True Label", alpha=0.4)
    sns.histplot(data=tmp, x=tmp["Prediction"], kde=True, ax=ax[1], color="red", label="Prediction", alpha=0.6)
    ax[1].legend()
    ax[1].set_xlabel("Target")
    ax[1].set_title("Distribution of target and prediction", fontsize=14)

    return fig, ax


def _plot_feature_predictions(fig, ax, tmp, feature):
    legend = "full"
    sns.scatterplot(x=feature, y="True Label", data=tmp, ax=ax[0], label="True Label", legend="full", alpha=0.4)

    sns.scatterplot(x=feature, y="Prediction", data=tmp, ax=ax[0], label="Prediction", legend="full", alpha=0.7)

    sns.scatterplot(x=feature, y="Residual", data=tmp, ax=ax[1], legend=legend, alpha=0.7)
    ax[1].axhline(y=0, color="r", linestyle="--")

    ax[0].set_title(f"{feature} vs Predictions")
    ax[1].set_title(f"{feature} vs Residuals")
    return fig, ax


def eval_regression(
    data,
    true_label,
    pred_label,
    res_dict=None,
    metric_func=None,
    plot=False,
    return_values=False,
    verbose=True,
    **kwargs,
):
    """
    Evaluate a regressor using the provided metric function and diagnostic plots.
    The user must provide data, true label, and predictions on a holdout set.

    If the result of `tml.CrossValidate` is provided in the form of `res_dict`,
    the function reports on the prediction spread across folds
    If prediction intervals were estimated, the function reports on them by
    checking for coverage, both globally and per quantile of the true label.

    :param data: pandas DataFrame.
                Dataset used for plotting ``plot == True``.

    :param true_label: array-like.
                    Ground truth labels.

    :param pred_label: array-like.
                    Predicted labels.

    :param res_dict: dictionary, optional.
                    The dictionary returned by ``tml.CrossValidate.score()``. It has info about
                    prediction spread and, optionally, prediction intervals.

    :param metric_func: sklearn type metric to evaluate the predictions.

    :param plot: bool, optional.
                Controls if plotting result with ``plot_regression_predictions``.

    :param return_values: bool, optional.
            If True, a dataframe with predictions, true labels, spread, prediction intervals is returned.

    :param verbose: bool, if True, the results are printed out.

    :param kwargs: dict, optional.
                    Additional keyword arguments passed to ``plot_regression_predictions``.

    :return: None.
                Prints evaluation metrics and displays plots depending on settings.
    """
    if metric_func is not None:
        try:
            eval = metric_func(y_true=true_label, y_pred=pred_label)
        except TypeError:
            eval = metric_func(y_true=true_label, y_score=pred_label)

        if verbose:
            print(f"Evaluation metric: {eval}")

    if plot:
        plot_regression_predictions(data=data, true_label=true_label, pred_label=pred_label, **kwargs)

    if res_dict is not None:
        fp = res_dict["fold_predictions"]
        tmp = pd.DataFrame(fp, columns=[f"fold_{i + 1}" for i in range(fp.shape[1])])

        df_pred = pd.DataFrame()

        df_pred["prediction_spread"] = abs(tmp.max(axis=1) - tmp.min(axis=1))

        if "test_intervals" in res_dict.keys():
            df_pred["prediction_interval_size"] = res_dict["test_intervals"] * 2
            cov = round((abs(true_label - pred_label) < res_dict["test_intervals"]).mean() * 100, 2)
            if verbose:
                print(f"Prediction interval coverage: {cov}")
            df_pred = _coverage_report(df_pred, res_dict["test_intervals"], true_label, pred_label, verbose)

        if verbose:
            print(df_pred.describe())

        if return_values:
            return df_pred


def _coverage_report(df_pred, pi, true_label, pred_label, verbose):
    df_cov = df_pred.copy()
    df_cov["prediction_interval"] = pi
    df_cov["true_label"] = true_label.reset_index(drop=True)
    df_cov["predicted_label"] = pred_label
    df_cov["pred_quantile"] = pd.qcut(df_cov["true_label"], q=5)
    df_cov["coverage"] = abs(true_label - pred_label) < pi

    if verbose:
        print("Coverage report per label magnitude:")
        print(
            df_cov.groupby("pred_quantile")[
                ["prediction_spread", "prediction_interval_size", "true_label", "predicted_label", "coverage"]
            ]
            .mean()
            .T
        )

    return df_cov.drop(["pred_quantile", "coverage"], axis=1)


def plot_regression_predictions(data, true_label, pred_label, hue=None, feature=None, savename=None):
    """
    Plot prediction vs true label and the distribution of both the label and the predictions.
    Display also the influence of categorical features via the `hue` parameter.
    You can also display the prediction vs a feature or more in the data.
    This will help identify non-desired patterns also with the help of a residuals plot.

    :param data: pandas DataFrame.
                Ideally, the dataframe used for training the model you are evaluating. It must have the same
                number of rows of ``true_label`` and ``pred_label``.

    :param true_label: pandas Series, numpy array, or list with the true values of the target variable.

    :param pred_label: pandas Series, numpy array, or list with the predicted values of the target variable.

    :param hue: (optional) str, name of the feature to use as hue in the scatter plot. It must be in ``data``
                or it will be ignored after a warning.
                It is ignored when the unique values are more than 5 for readability.

    :param feature: (optional), str or list, feature(s) to use as x-axis in the scatter plot against the prediction.
                Using this option will produce 2 more plots for each feature provided,
                one with the feature vs the prediction and one with the feature vs the residuals

    :param savename: (optional) str with the name of the file to use to save the figure. If not provided,
                the function simply plots the figure.
    """

    tmp = data.copy()
    tmp["Prediction"] = pred_label
    tmp["True Label"] = true_label
    tmp["Residual"] = tmp["True Label"] - tmp["Prediction"]

    if feature is None:
        fig, ax = plt.subplots(1, 2, figsize=(15, 6))
        fig, ax = _plot_simple_predictions(fig, ax, tmp, hue)

    else:
        if isinstance(feature, str):
            feature = [feature]
        fig, ax = plt.subplots(len(feature) + 1, 2, figsize=(15, 6 * (len(feature) + 1)))
        fig, ax[0] = _plot_simple_predictions(fig, ax[0], tmp, hue)
        i = 1
        for feat in feature:
            fig, ax[i] = _plot_feature_predictions(fig, ax[i], tmp, feat)
            i += 1

    if savename is not None:
        plt.savefig(savename)
        plt.close()
    else:
        plt.show()
        plt.close()


def plot_confusion_matrix(true_label, pred_label, ax=None, thrs=0.5, proba=True):
    """
    Plot a normalized confusion matrix from true and predicted labels.

    The function computes a confusion matrix and displays it as a heatmap.
    If predicted values are probabilities, a threshold can be applied to convert
    them into class labels. A custom matplotlib axis can be provided; otherwise,
    a new figure is created.

    :param true_label: array-like.
                       Ground truth labels.

    :param pred_label: array-like.
                       Predicted labels or predicted probabilities.

    :param ax: matplotlib Axes, optional.
               Axis on which to draw the heatmap. If None, a new figure is created.

    :param thrs: float, optional.
                 Threshold applied to predicted probabilities when ``proba=True``
                 (default is 0.5).

    :param proba: bool, optional.
                  If True, ``pred_label`` is treated as probabilities and thresholded.
                  If False, ``pred_label`` is assumed to contain class labels.

    :return: matplotlib Axes or None.
             Returns the axis when provided; otherwise displays the plot.
    """
    if ax is None:
        _, ax = plt.subplots(1, figsize=(12, 12))
        end_action = True
    else:
        end_action = False

    if proba:
        preds = pred_label > thrs
    else:
        preds = pred_label
    cm = confusion_matrix(y_true=true_label, y_pred=preds, normalize="all")
    sns.heatmap(cm, cbar=False, ax=ax, annot=True, fmt=".2%", annot_kws={"size": 15}, linewidths=0.5, cmap="coolwarm")
    ax.set_xlabel("Predicted labels", fontsize=14)
    ax.set_ylabel("True labels", fontsize=14)
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=12)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=12)

    if end_action:
        plt.show()
    else:
        return ax


def plot_classification_probs(
    data, true_label, pred_label, thrs=0.5, sample=None, feat=None, hue_feat=None, savename=None
):
    """
    Visualize predicted probabilities against true labels with multiple diagnostic plots.

    The function produces a set of four plots to help evaluate the behavior of a
    probabilistic classifier:

    - Histogram of predicted probabilities split by true label
    - Normalized confusion matrix
    - Barplot comparing mean true label vs. mean predicted probability
    - Scatterplot of a continuous feature vs. predicted probability, optionally segmented
      by a categorical feature

    A continuous feature can be provided for the scatterplot; if missing, a dummy
    feature is created. A categorical feature may be used for segmentation, provided
    it has no more than five unique values.

    :param data: pandas DataFrame.
                 Input dataset containing the features and labels.

    :param true_label: array-like.
                       Ground truth binary labels.

    :param pred_label: array-like.
                       Predicted probabilities from a classifier.

    :param thrs: float, optional.
                 Threshold applied to predicted probabilities to derive class labels
                 (default is 0.5).

    :param sample: int, optional.
                   If provided, randomly samples this many rows for the scatterplot
                   to improve readability.

    :param feat: str, optional.
                 Name of a continuous feature to plot against predicted probabilities.
                 If missing or invalid, a dummy feature is created.

    :param hue_feat: str, optional.
                     Name of a categorical feature used to segment the scatterplot.
                     Ignored if not present or if it has more than five unique values.

    :param savename: str, optional.
                     If provided, saves the figure to this path instead of displaying it.

    :return: None.
             Displays or saves a 2x2 grid of diagnostic plots.
    """

    # prepare data
    tmp = data.copy()
    tmp["Prediction"] = pred_label
    tmp["True Label"] = true_label
    # the x axis of the third plot has to be a continuos feature
    # If missing, make one
    if feat is not None:
        if feat not in tmp.columns:
            warnings.warn(f"The feature {feat} is not in the provided data, it will be ignored", UserWarning)
            feat = None
    if feat is None:
        tmp["DUMMY_FEAT"] = np.arange(0, len(tmp))
        feat = "DUMMY_FEAT"

    fig, ax = plt.subplots(2, 2, figsize=(15, 12))

    # Plotting probability vs true label
    tmp[tmp["True Label"] == 1]["Prediction"].hist(bins=50, ax=ax[0][0], alpha=0.5, color="g", label="1")
    tmp[tmp["True Label"] == 0]["Prediction"].hist(bins=50, ax=ax[0][0], alpha=0.5, color="r", label="0")
    ax[0][0].axvline(thrs, color="k", linestyle="--")
    ax[0][0].grid(False)
    ax[0][0].legend()
    ax[0][0].set_title("Predicted Probability vs True Label", fontsize=14)

    # Confusion matrix
    ax[0][1] = plot_confusion_matrix(tmp["True Label"], tmp["Prediction"], ax=ax[0][1], thrs=thrs, proba=True)

    # This is to allow for segmenting the data by a categorical feature
    addition = ""
    if hue_feat is not None:
        if hue_feat not in tmp.columns:
            warnings.warn(f"{hue_feat} not in the provided data, it will be ignored", UserWarning)
            hue_feat = None
            sizes = None
        elif tmp[hue_feat].nunique() > 5:
            warnings.warn(f"{hue_feat} has more than 5 unique values, it will be ignored", UserWarning)
            hue_feat = None
            sizes = None
        else:
            addition = f" by {hue_feat}"
            # The hue_feature will be displayed with size
            n_vals = tmp[hue_feat].nunique()
            sizes = {val: (i + 1) * 100 / n_vals for i, val in enumerate(np.sort(tmp[hue_feat].unique()))}
    else:
        sizes = None

    # Barplot of mean target vs mean prediction
    if hue_feat is None:
        tmp[["True Label", "Prediction"]].mean().plot(kind="bar", ax=ax[1][1], color=["r", "g"], alpha=0.7)
    else:
        tmp.groupby(hue_feat)[["True Label", "Prediction"]].mean().plot(
            kind="bar", ax=ax[1][1], color=["r", "g"], alpha=0.7
        )

    ax[1][1].axhline(tmp["True Label"].mean(), color="r", linestyle="--")
    ax[1][1].axhline(tmp["Prediction"].mean(), color="g", linestyle="--")
    ax[1][1].set_xticklabels(ax[1][1].get_xticklabels(), rotation=0)
    ax[1][1].set_ylim((0, 1))
    ax[1][1].set_title(f"Mean Label vs Mean Prediction{addition}", fontsize=14)

    if sample:  # to make the plot more readable
        tmp = tmp.sample(sample)

    # Plot continuous feature vs prediction, the true label is the hue
    # Possible to add size to also see the role of categorical feature
    sns.scatterplot(
        x=feat,
        y="Prediction",
        data=tmp,
        ax=ax[1][0],
        palette=["r", "g"],
        size=hue_feat,
        sizes=sizes,
        hue="True Label",
        legend=True,
        alpha=0.3,
        edgecolor=None,
    )

    ax[1][0].axhline(thrs, color="k", linestyle="--")
    ax[1][0].set_title(f"True Label vs Prediction{addition}", fontsize=14)

    if savename is not None:
        plt.savefig(savename)
        plt.close()
    else:
        plt.show()


def eval_classification(
    data,
    true_label,
    pred_label,
    proba=False,
    thrs=0.5,
    plot=True,
    metric_func=None,
    verbose=True,
    res_dict=None,
    calibration_bins="root_cube",
    **kwargs,
):
    """
    Evaluate a binary classifier using classification metrics and diagnostic plots.

    The function calculates accuracy, ROC AUC, and a classification report. If a
    custom evaluation metric is provided, it is also calculated.

    When predicted probabilities are provided, a threshold is applied to obtain
    binary predictions. Depending on the plotting level, additional diagnostics
    such as probability distributions, confusion matrices, and ROC curves are shown.

    If cross-validation results are provided through ``res_dict``, the function
    also calculates the prediction spread across folds for each observation.
    When plotting is enabled, a calibration curve is generated, comparing
    calibrated and uncalibrated probabilities if both are available.

    :param data: pandas DataFrame.
                Dataset used for plotting probability diagnostics.

    :param true_label: numpy array or pandas Series.
                    True binary labels.

    :param pred_label: numpy array or pandas Series.
                    Predicted class labels or probabilities for the positive class,
                    depending on the value of ``proba``.

    :param proba: bool, default=False.
                If True, ``pred_label`` contains predicted probabilities.
                A threshold is applied to obtain binary class predictions.

    :param thrs: float, default=0.5.
                Threshold used to convert predicted probabilities into binary
                class predictions when ``proba=True``.

    :param plot: int or bool, default=True.
                Controls the level of plotting:

                - 0 or False: no plots.
                - 1 or True: probability diagnostics or confusion matrix,
                together with a calibration curve.
                - 2 or higher: additionally plots the ROC curve when
                ``proba=True``.

    :param metric_func: callable, default=None.
                        Optional custom evaluation function. It must accept
                        either ``y_true`` and ``y_pred`` or ``y_true`` and
                        ``y_score`` as keyword arguments.
                        The result is printed when ``verbose=True``.

    :param verbose: bool, default=True.
                    If True, prints the evaluation metrics, classification report,
                    and prediction spread statistics when available.

    :param res_dict: dict, default=None.
                    Dictionary containing additional cross-validation results.
                    Supported keys are:

                    - ``fold_predictions``: numpy array of shape
                    (n_samples, n_folds), containing the predictions
                    generated by each fold-trained model. Used to calculate
                    the prediction spread for each observation.

                    - ``uncalibrated_probabilities``: numpy array of shape
                    (n_samples, n_folds), containing the original predicted
                    probabilities before calibration. When available, their
                    mean across folds is compared against the calibrated
                    probabilities in the calibration plot.

    :param calibration_bins: str or int, optional.
            To be passed as n_bins to sklearn calibration curve.

    :param kwargs: dict, optional.
                Additional keyword arguments passed to
                ``plot_classification_probs`` when ``proba=True``.

    :return: None.
            Prints evaluation metrics and displays diagnostic plots depending
            on the selected settings.
    """
    if metric_func is not None:
        try:
            eval = metric_func(y_true=true_label, y_pred=pred_label)
        except TypeError:
            eval = metric_func(y_true=true_label, y_score=pred_label)

        if verbose:
            print(f"Evaluation metric: {eval}")

    if proba:
        preds_bin = pred_label >= thrs
        fpr, tpr, _ = roc_curve(true_label, pred_label)
        if plot > 0:
            plot_classification_probs(data, true_label, pred_label, thrs=thrs, **kwargs)
        if plot > 1:
            plt.plot(fpr, tpr)
            plt.title("ROC", fontsize=14)
            plt.show()
    else:
        preds_bin = pred_label
        if plot > 0:
            plot_confusion_matrix(true_label, pred_label, thrs=None, proba=False)
            plt.show()

    if verbose:
        print(f"Accuracy score: \t{round(accuracy_score(true_label, preds_bin), 4)}")
        print(f"AUC ROC: \t\t{round(roc_auc_score(true_label, pred_label), 4)}")
        print(classification_report(true_label, preds_bin))

    if res_dict is not None:
        fp = res_dict["fold_predictions"]
        tmp = pd.DataFrame(fp, columns=[f"fold_{i + 1}" for i in range(fp.shape[1])])

        df_pred = pd.DataFrame()

        df_pred["prediction_spread"] = abs(tmp.max(axis=1) - tmp.min(axis=1))

        if verbose:
            print(df_pred.describe())

        if plot:
            uncalibrated = res_dict.get("uncalibrated_probabilities", None)
            plot_calibration(
                y_true=true_label,
                predictions=pred_label,
                uncalibrated=uncalibrated.mean(axis=1) if uncalibrated is not None else None,
                n_bins=calibration_bins,
            )

    else:
        if plot and proba:
            plot_calibration(y_true=true_label, predictions=pred_label, n_bins=calibration_bins)


def plot_calibration(y_true, predictions, uncalibrated=None, n_bins="cube_root"):
    """
    Plot calibration curves for binary classification probabilities.

    The function compares the mean predicted probability within each bin
    against the observed fraction of positive labels.

    A perfectly calibrated model follows the diagonal line. If uncalibrated
    probabilities are provided, both the calibrated and uncalibrated curves
    are displayed for comparison.

    The bins are constructed using the quantile strategy, so they contain
    approximately the same number of observations.

    :param y_true: numpy array or pandas Series.
                True binary labels.

    :param predictions: numpy array or pandas Series.
                        Predicted probabilities for the positive class.
                        Values must be between 0 and 1.

    :param uncalibrated: numpy array or pandas Series, default=None.
                        Original predicted probabilities before calibration.
                        If provided, both calibrated and uncalibrated curves
                        are plotted. Otherwise, only the curve corresponding
                        to ``predictions`` is displayed.

    :param n_bins: int or string, default='cube_root'.
                Number of bins used to calculate the calibration curves.
                If ``cube_root``, the number of bins is determined from
                the cube root of the number of observations.

    :return: None.
            Displays the calibration curves and the perfect calibration
            reference line.
    """
    plt.figure(figsize=(6, 6))

    curves = {"Calibrated": predictions}

    if uncalibrated is not None:
        curves["Uncalibrated"] = uncalibrated
    else:
        curves = {"Model": predictions}

    for label, probabilities in curves.items():
        prob_true, prob_pred = calibration_curve(y_true, probabilities, n_bins=n_bins, strategy="quantile")
        plt.plot(prob_pred, prob_true, marker="o", label=label)

    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
