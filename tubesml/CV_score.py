import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from tubesml.base import BaseTransformer
from tubesml.model_inspection import get_coef
from tubesml.model_inspection import get_feature_importance
from tubesml.model_inspection import get_pdp
from tubesml.probability_calibration import calibrate_probabilities
from tubesml.shap_values import get_shap_importance
from tubesml.shap_values import get_shap_values


class CrossValidate:
    """
    Train and test a pipeline in kfold cross validation

    :param data: pandas DataFrame.
           Data to tune the hyperparameters.

    :param target: numpy array or pandas Series.
            Target column.

    :param estimator: sklearn compatible estimator.
            It must have a ``predict`` method and a ``get_params`` method.
            It can be a Pipeline. If it is not a Pipeline, it will be made one for
            compatibility with other functionalities.

    :param cv: KFold or StratifiedKFold object.
            For cross-validation, the estimates will be done across these folds.

    :param test: pandas DataFrame, default=None
            Data to predict on within each fold. If provided, each model trained in each fold predicts
            on this set. The predictions are then averaged across the folds. If it is a classification
            problem and we are not predicting the probabilities, the most frequent class is used. If
            there is no majority class (it can happen with an even number of folds), the class is chosen
            at random.

    :param target_proc: function, default=None.
            It must take target as input (in this context it can be one or more arrays or series) and 2
            indices for train and validation. It must return 2 series with the train and validation
            targets

    :param imp_coef: bool, default=False.
            If True, returns the feature importance or the coefficient values averaged across the folds,
            with standard deviation on the mean.

    :param pdp: string or list, default=None.
            If not None, returns the partial dependence of the given features averaged across the folds,
            with standard deviation on the mean.
            The partial dependence of 2 features simultaneously is not supported.

    :param shap: bool, default=False.
            If True, it calculates the shape values for a sample of the data in each fold. In that case
            the results will also have the shap values (concatenated) and the feature importance will have
            the one coming from the shap values.
            WARNING: if you can't guarantee the same number of features in each fold, the shap calculation
            will break.

    :param class_pos: bool, default=1.
            Position of the class of interest, relevant if using ``predict_proba`` and for some shap values
            explainers. If None, all the classes probabilities will be returned but it will conflict with
            some shap values explainers.

    :param shap_sample: int, default=700.
            Number of samples to calculate the shap values in each fold.

    :param predict_proba: bool, default=False.
            If True, calls the ``predict_proba`` method instead of the ``predict`` one.

    :param early_stopping: bool, default=False.
                        If True, uses early stopping within the folds for the estimators that support it.

    :param fit_params: dict, default=None.
                        If a dictionary is provided, it will pass it to the fit method.
                        This is useful to control the verbosity of the fit method as some packages
                        like XGBoost and LightGBM do not do that in the estimator declaration.

    :param regression: bool, default=True.
                        If True, the predictions on the test set will be averaged across folds. Set it to
                        false if the problem is a classification problem and you are not using
                        ``predict_proba``.

    :param multiclass: bool, default=False.
                        Set to true to deal with multiclassification problems. The test set predictions in this
                        case are a vote across the folds.

    :param check_shap_additivity: bool, default=True.
                        If False, it will skip the additivity check during the shap values calculation,
                        this may be necessary for a few models when the discrapancy is really small.
                        If often happens with infrequent dummies.

    :param groups: string, default=None.
                        If provided, it must be a column present in `data`, to be used to use GroupKFold

    :param pseudo_label: bool, default=False.
                        If True, it uses the predictions on the test set to retrain the model on more data.
                        This makes the process twice as slow.

    :param pseudo_label_confidence: float, default=0.95.
                        Relevant only if `pseudo_label=True`. For classification problems, we only train on samples
                        for which the prediction is quite certain. This parameter defines how certain must it be

    :param prediction_intervals: bool, default=False.
                        If True, it generates adaptive prediction intervals using out of residual estimation and
                        conformal calibration. Only applicable to regression.

    :param prediction_intervals_coverage: float, default=0.9.
                        Relevant only if `conformal_intervals=True`. Target coverage probability for the prediction
                        intervals. Must be between 0 and 1. For example, 0.9 requests intervals intended to contain
                        approximatively 90% of unseen target values. Actual coverage is not guaranteed because
                        calibration is based on out-of-fold predictions.

    :param calibrate_probabilities: bool, default=False.
                        If True, it uses ``tml.probability_calibration.calibrate_probabilities`` to return calibrated
                        probabilities using the method specified in `calibration_method`. The uncalibrated probabilities
                        will be available in `res_dict`

    :param calibration_method: string, default=platt.
                        Which calibration method to use in ``tml.probability_calibration.calibrate_probabilities``

    :return oof: numpy array with the out of fold predictions for the entire train set.

    :return res_dict: A dictionary with additional results. If ``imp_coef=True``,
                    it contains a pd.DataFrame with the coefficients or
                    feature importances of the estimator, it can be found under the key ``feat_imp``.
                    If ``early_stopping=True``, it contains a list with the best iteration number per fold,
                    it can be found under the key ``iterations``. If ``pdp`` is not ``None``, it contains a
                    pd.DataFrame with the partial dependence of the given features, it can be found under
                    the key ``pdp``. If ``shap`` is true, it contains the shap values under the key ``shap_values``,
                    moreover, the feature importance will also have the average shap values.

    :return pred: (optional) numpy array with the prediction done on the test set (if provided).

    """

    def __init__(
        self,
        data,
        target,
        estimator,
        cv,
        test=None,
        target_proc=None,
        imp_coef=False,
        pdp=None,
        shap=False,
        class_pos=1,
        shap_sample=700,
        predict_proba=False,
        early_stopping=False,
        fit_params=None,
        regression=True,
        multiclass=False,
        check_shap_additivity=True,
        groups=None,
        pseudo_label=False,
        pseudo_label_confidence=0.95,
        prediction_intervals=False,
        prediction_intervals_coverage=0.9,
        prediction_intervals_model=None,
        calibrate_probabilities=False,
        calibration_method="platt",
    ):
        self.train = data.copy()
        if test is None:
            self.df_test = None
        else:
            self.df_test = test.copy()
        self.target = target.copy()
        self.estimator = estimator
        self.cv = cv
        self.target_proc = target_proc
        self.imp_coef = imp_coef
        self.pdp = pdp
        self.shap = shap
        self.class_pos = class_pos
        self.shap_sample = shap_sample
        self.predict_proba = predict_proba
        self.early_stopping = early_stopping
        self.fit_params = fit_params
        self.regression = regression
        self.multiclass = multiclass
        self.check_shap_additivity = check_shap_additivity
        if groups is None:
            self.groups = None
        else:
            self.groups = data[groups]
            self.train = data.drop(groups, axis=1).copy()
        self.pseudo_label = pseudo_label
        self.pseudo_label_confidence = pseudo_label_confidence
        self.prediction_intervals = prediction_intervals
        self.prediction_intervals_coverage = prediction_intervals_coverage
        if prediction_intervals_model is None:
            self.prediction_intervals_model = clone(self.estimator)
        else:
            self.prediction_intervals_model = prediction_intervals_model
        self.calibrate_probabilities = calibrate_probabilities
        self.calibration_method = calibration_method
        self._check_input()
        self._initialize_loop()

    def score(self):
        """
        Main method to loop over the folds, train and predict. It produces out of fold predictions
        and, if provided, an average prediction on the test set. It can also produce various insights
        on the model, like feature importance and pdp's.
        """
        for n_fold, (train_index, test_index) in enumerate(
            self.cv.split(self.train.values, self.target.values, groups=self.groups)
        ):
            trn_data = self.train.iloc[train_index, :].reset_index(drop=True)
            val_data = self.train.iloc[test_index, :].reset_index(drop=True)

            trn_target, val_target = self._get_train_val_target(train_index, test_index)

            trn_data, val_data, test_data, model, transf_pipe = self._prepare_cv_iteration(
                trn_data, val_data, trn_target
            )

            if self.sample_weight is not None:
                trn_weight = self.sample_weight.iloc[train_index].values.ravel()
            else:
                trn_weight = None

            if self.pseudo_label:
                model_2 = clone(model)

            oof, pred = self._fit_predict(
                model=model,
                trn_data=trn_data,
                trn_target=trn_target,
                trn_weight=trn_weight,
                val_data=val_data,
                val_target=val_target,
                test_data=test_data,
            )

            if self.pseudo_label and self.df_test is not None:
                trn_data_2, trn_target_2 = self._add_pseudo_labels(trn_data, trn_target, test_data, pred)

                oof, pred = self._fit_predict(
                    model=model_2,
                    trn_data=trn_data_2,
                    trn_target=trn_target_2,
                    trn_weight=trn_weight,
                    val_data=val_data,
                    val_target=val_target,
                    test_data=test_data,
                )
            if self.multiclass and self.predict_proba:
                self.oof[test_index] = oof
                if self.df_test is not None:
                    self.pred += pred
            else:
                self.oof[test_index] = oof
                if self.df_test is not None:
                    self.pred[:, n_fold] = pred

            if self.imp_coef:
                self._fold_imp(model, trn_data, n_fold)

            if self.pdp is not None:
                self._fold_pdp(model, transf_pipe, n_fold)

            if self.shap:
                self._fold_shap(model, trn_data)

        self._summarize_results()

        if self.df_test is None:
            self.pred = None
            return self.oof, self.result_dict
        else:
            if not (self.multiclass and self.predict_proba):
                self.result_dict["fold_predictions"] = self.pred
            if self.calibrate_probabilities:
                self.result_dict["uncalibrated_probabilities"] = self.pred
                calibrated_prob = calibrate_probabilities(
                    true_labels=self.target, oof_prob=self.oof, pred_prob=self.pred
                )
                self.result_dict["fold_predictions"] = self.pred
                self.pred = calibrated_prob
            self._postprocess_prediction()
            if self.prediction_intervals:
                train_intervals, test_intervals = self._get_prediction_intervals()
                self.result_dict["train_intervals"] = train_intervals
                self.result_dict["test_intervals"] = test_intervals
            return self.oof, self.final_pred, self.result_dict

    def _fit_predict(self, model, trn_data, trn_target, val_data, val_target, test_data, trn_weight):
        pred = None
        if self.early_stopping:
            # Fit the model with early stopping
            try:
                model.fit(
                    trn_data,
                    trn_target,
                    eval_X=val_data,
                    eval_y=val_target,
                    sample_weight=trn_weight,
                    **self.fit_params,
                )
            except TypeError:
                model.fit(
                    trn_data,
                    trn_target,
                    eval_set=[(trn_data, trn_target), (val_data, val_target)],
                    sample_weight=trn_weight,
                    **self.fit_params,
                )
            # store iteration used
            try:
                self.iteration.append(model.best_iteration)
            except AttributeError:
                self.iteration.append(model.best_iteration_)
        else:
            model.fit(trn_data, trn_target, sample_weight=trn_weight, **self.fit_params)

        if self.regression:
            oof = model.predict(val_data).ravel()
            if self.df_test is not None:
                pred = model.predict(test_data).ravel()

        elif self.multiclass:
            if self.predict_proba:
                oof = model.predict_proba(val_data)[:, :]
                if self.df_test is not None:
                    pred = model.predict_proba(test_data)[:, :]
            else:
                oof = model.predict(val_data).ravel()
                if self.df_test is not None:
                    pred = model.predict(test_data).ravel()

        else:
            if self.predict_proba:
                oof = model.predict_proba(val_data)[:, self.class_pos]
                if self.df_test is not None:
                    pred = model.predict_proba(test_data)[:, self.class_pos]
            else:
                oof = model.predict(val_data).ravel()
                if self.df_test is not None:
                    pred = model.predict(test_data).ravel()

        return oof, pred

    def _get_prediction_intervals(self):
        # Get the residuals
        residuals = abs(self.oof - self.target)

        # Train/test data for residual model
        residual_model_train = self.train.copy()
        residual_model_train["prediction"] = self.oof
        residual_model_test = self.df_test.copy()
        residual_model_test["prediction"] = self.final_pred

        # Train residual model using the same kfolds, predict on the test set.
        cv_score = CrossValidate(
            data=residual_model_train,
            target=residuals,
            test=residual_model_test,
            estimator=self.prediction_intervals_model,
            cv=self.cv,
            groups=self.groups,
            early_stopping=self.early_stopping,
            fit_params=self.fit_params,
        )
        estimated_residuals, test_residuals, _ = cv_score.score()
        estimated_residuals = np.where(estimated_residuals >= 0, estimated_residuals, 0)
        test_residuals = np.where(test_residuals >= 0, test_residuals, 0)

        # calculate calibration score per observation
        residual_score = np.where(estimated_residuals < 0.0001, residuals / 0.0001, residuals / estimated_residuals)
        residual_quantile = np.quantile(residual_score, self.prediction_intervals_coverage)

        return estimated_residuals * residual_quantile, test_residuals * residual_quantile

    def _check_input(self):
        """
        Check the consistency of the input to avoid weird behaviors
        """
        if self.regression and self.predict_proba:
            raise AttributeError("It can't be both a regression problem and predict probabilities")
        if self.regression and self.multiclass:
            raise AttributeError("It can't be both a regression problem and a multiclassification one")
        if self.multiclass and self.class_pos is not None:
            raise AttributeError(
                "Providing the position of the class of interest makes this problem not a multiclassification one"
            )
        if not self.multiclass and self.class_pos is None:
            raise AttributeError("Provide a class position if it is not a multiclassification problem")

        if self.prediction_intervals and not self.regression:
            raise AttributeError("Prediction intervals are supported only for regression problems")

        if (self.regression and self.calibrate_probabilities) or (self.multiclass and self.calibrate_probabilities):
            raise AttributeError("Probability calibration possible only for binary classification problems")

        if self.calibrate_probabilities and not self.predict_proba:
            raise AttributeError("Probability calibration possible only with `predict_proba`")

    def _initialize_loop(self):
        """
        Prepares everything needed to loop over the folds.
        The estimator must be a pipeline, so we make it one if it isn't
        """
        if self.multiclass and self.predict_proba:
            self.oof = np.zeros((len(self.train), self.target.nunique()))
        else:  # regressions, and classification of any kind if we don't care about probabilities of each class
            self.oof = np.zeros(len(self.train))

        if self.df_test is not None:
            n = len(self.df_test)
            if self.multiclass and self.predict_proba:
                self.pred = np.zeros((n, self.target.nunique()))
            else:
                self.pred = np.zeros((n, self.cv.get_n_splits()))
        else:
            self.pred = self.oof
        self.result_dict = {}

        self.feat_df = pd.DataFrame()
        self.iteration = []
        self.feat_pdp = pd.DataFrame()
        self.shap_values = np.ndarray(shape=(0, 1))

        if self.fit_params is None:
            self.fit_params = {}

        try:  # If estimator is not a pipeline, make a pipeline
            self.estimator.steps
        except AttributeError:
            self.estimator = Pipeline([("transf", BaseTransformer()), ("model", self.estimator)])

        if "sample_weight" in self.fit_params.keys():
            self.sample_weight = self.fit_params.pop("sample_weight")
            if not isinstance(self.sample_weight, pd.Series):
                self.sample_weight = pd.Series(self.sample_weight)
        else:
            self.sample_weight = None

    def _get_train_val_target(self, train_index, test_index):
        """
        Prepare the target for training and validation within the Fold
        """
        if self.target_proc is None:
            trn_target = pd.Series(self.target.iloc[train_index].values.ravel())
            val_target = pd.Series(self.target.iloc[test_index].values.ravel())
        else:
            trn_target, val_target = self.target_proc(self.target, train_index, test_index)

        return trn_target, val_target

    def _prepare_cv_iteration(self, trn_data, val_data, trn_target):
        """
        In each fold, make sure the data is processed without leaks.
        It separates the processing from the model in the pipeline.
        """
        # create model and transform pipelines
        transf_pipe = clone(Pipeline(self.estimator.steps[:-1]))
        model = clone(self.estimator.steps[-1][1])  # it creates issues with match_cols in dummy otherwise
        # Transform the data for the model
        trn_data = transf_pipe.fit_transform(trn_data, trn_target)
        val_data = transf_pipe.transform(val_data)

        if self.df_test is not None:
            test_data = transf_pipe.transform(self.df_test)
        else:
            test_data = val_data

        return trn_data, val_data, test_data, model, transf_pipe

    def _add_pseudo_labels(self, trn_data, trn_target, test_data, pred):
        if self.regression:
            high_conf_mask = pred.index
            pseudo_preds = pred
        elif self.multiclass:
            confidence = np.max(pred, axis=1)
            high_conf_mask = confidence > self.pseudo_label_confidence  # Only use confident predictions
            pseudo_preds = np.argmax(pred[high_conf_mask], axis=1)
        else:
            high_conf_mask = pred > self.pseudo_label_confidence
            pseudo_preds = pred[high_conf_mask]

        print(f"Adding {len(high_conf_mask)} samples")
        X_concat = [trn_data, test_data[high_conf_mask]]
        y_concat = [trn_target, pseudo_preds]

        trn_data_2 = pd.concat(X_concat, axis=0)
        trn_target_2 = np.concatenate(y_concat, axis=0)

        return trn_data_2, trn_target_2

    def _fold_imp(self, model, trn_data, n_fold):
        feats = trn_data.columns
        try:
            fold_df = get_coef(model, feats)
        except (AttributeError, KeyError):
            fold_df = get_feature_importance(model, feats)

        fold_df["fold"] = n_fold + 1
        self.feat_df = pd.concat([self.feat_df, fold_df], axis=0)

    def _fold_pdp(self, model, transf_pipe, n_fold):
        pdp_set = transf_pipe.transform(self.train)  # to have the same data ranges in each fold
        # The pdp will still be different by fold
        if isinstance(self.pdp, str):
            self.pdp = [self.pdp]
        fold_pdp = []
        for feat in self.pdp:
            if isinstance(feat, tuple):  # 2-way pdp is not supported as we can't take a good average
                continue
            fold_tmp = get_pdp(model, feat, pdp_set)
            fold_tmp["fold"] = n_fold + 1
            fold_pdp.append(fold_tmp)
        fold_pdp = pd.concat(fold_pdp, axis=0)
        self.feat_pdp = pd.concat([self.feat_pdp, fold_pdp], axis=0)

    def _fold_shap(self, model, trn_data):
        shap_values = get_shap_values(
            trn_data,
            model,
            sample=self.shap_sample,
            class_pos=self.class_pos,
            check_additivity=self.check_shap_additivity,
        )
        if len(self.shap_values) == 0:
            self.shap_values = shap_values
        else:
            self.shap_values.values = np.append(self.shap_values.values, shap_values.values, axis=0)
            self.shap_values.data = np.append(self.shap_values.data, shap_values.data, axis=0)
            self.shap_values.base_values = np.append(self.shap_values.base_values, shap_values.base_values, axis=0)

    def _summarize_results(self):
        if self.imp_coef:
            feat_df = self.feat_df.groupby("Feature")["score"].agg(["mean", "std"])
            feat_df["abs_sco"] = abs(feat_df["mean"])
            feat_df = feat_df.sort_values(by=["abs_sco"], ascending=False)
            feat_df["std"] = feat_df["std"] / np.sqrt(self.cv.get_n_splits() - 1)  # std of the mean, unbiased
            del feat_df["abs_sco"]
            self.result_dict["feat_imp"] = feat_df

        if self.early_stopping:
            self.result_dict["iterations"] = self.iteration

        if self.pdp is not None:
            feat_pdp = self.feat_pdp.groupby(["feat", "x"])["y"].agg(["mean", "std"]).reset_index()
            feat_pdp["std"] = feat_pdp["std"] / np.sqrt(self.cv.get_n_splits() - 1)
            self.result_dict["pdp"] = feat_pdp

        if self.shap:
            feat_df = get_shap_importance(shap_values=self.shap_values)
            if self.imp_coef:
                tmp = pd.merge(feat_df, self.result_dict["feat_imp"], on="Feature")
                self.result_dict["feat_imp"] = tmp
            else:
                self.result_dict["feat_imp"] = feat_df

            self.result_dict["shap_values"] = self.shap_values

    def _postprocess_prediction(self):
        """
        Averages the predictions on the test set across the folds.
        If it is a classification problem and we were not predicting the probabilities, the class
        most often predicted is used. Ties are solved with a random choice.
        """
        if self.multiclass and self.predict_proba:
            self.final_pred = self.pred / self.cv.get_n_splits()
        elif self.regression or self.predict_proba:
            self.final_pred = self.pred.mean(axis=1)
        else:
            self.final_pred = self._get_modes()

    def _get_modes(self):
        rng = np.random.default_rng()
        modes = []
        for row in self.pred:
            vals, counts = np.unique(row, return_counts=True)
            tied = vals[counts == counts.max()]
            modes.append(rng.choice(tied))
        return np.array(modes)
