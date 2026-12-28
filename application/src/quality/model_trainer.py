
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from application.src.quality.dataset_builder import DatasetBuilder
from application.src.quality.ensemble_model import EnsembleModel


class ModelTrainer:
    """
    Обучение и сравнительная оценка алгоритмов классификации
    качества изделий.

    Обучение выполняется на Train.
    Выбор модели и подбор порога выполняются на Validation.
    Финальная оценка выполняется на Test.

    Разделение по experiment_id обеспечивает DatasetBuilder.
    """

    def __init__(
        self,
        dataset_builder=None,
        output_dir=None,
        model_dir=None,
        random_state=42
    ):
        self.dataset_builder = (
            dataset_builder
            if dataset_builder is not None
            else DatasetBuilder(random_state=random_state)
        )

        project_root = Path(__file__).resolve().parents[3]

        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else project_root / "data" / "quality"
        )

        self.model_dir = (
            Path(model_dir)
            if model_dir is not None
            else project_root / "data" / "model"
        )

        self.random_state = int(random_state)

        self.ensemble_model = None
        self.individual_models = {}
        self.results = {}
        self.comparison = None
        self.best_model_name = None
        self.best_model_object = None
        self.best_threshold = 0.5
        self.test_results = {}
        self.probability_diagnostics = []

        self.dataset_id = None

    # =========================================================
    # ПРОВЕРКА ДАННЫХ
    # =========================================================

    @staticmethod
    def _validate_target(
        target,
        expected_length=None,
        name="Целевая переменная",
        require_both_classes=False
    ):
        """Строго проверяет целевую переменную 0/1."""

        try:
            target = pd.to_numeric(
                pd.Series(target).reset_index(drop=True),
                errors="raise"
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{name} должна содержать только числовые "
                "значения 0 и 1."
            ) from error

        if target.empty:
            raise ValueError(f"{name} не должна быть пустой.")

        if (
            expected_length is not None
            and len(target) != expected_length
        ):
            raise ValueError(
                f"Количество значений в {name} не совпадает "
                "с количеством записей."
            )

        if target.isna().any():
            raise ValueError(
                f"{name} содержит пропуски."
            )

        if not target.isin([0, 1]).all():
            raise ValueError(
                f"{name} должна содержать только классы "
                "0 (GOOD) и 1 (DEFECT)."
            )

        target = target.astype(int)

        if require_both_classes and target.nunique() != 2:
            raise ValueError(
                f"{name} должна содержать оба класса: "
                "GOOD (0) и DEFECT (1)."
            )

        return target

    @staticmethod
    def _validate_threshold(threshold):
        """Проверяет порог классификации."""

        try:
            threshold = float(threshold)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Порог классификации должен быть числом от 0 до 1."
            ) from error

        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(
                "Порог классификации должен находиться в диапазоне [0, 1]."
            )

        return threshold

    @staticmethod
    def _validate_dataframe(
        dataframe,
        name,
        require_both_classes=True
    ):
        """Проверяет структуру и содержимое выборки."""

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                f"{name} должен быть pandas DataFrame."
            )

        if dataframe.empty:
            raise ValueError(
                f"{name} не должен быть пустым."
            )

        required_columns = {
            "product_id",
            "target",
            "experiment_id"
        }

        missing = required_columns - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"В {name} отсутствуют колонки: "
                f"{', '.join(sorted(missing))}"
            )

        if dataframe["product_id"].isna().any():
            raise ValueError(
                f"{name} содержит записи без product_id."
            )

        if dataframe["experiment_id"].isna().any():
            raise ValueError(
                f"{name} содержит записи без experiment_id."
            )

        target = ModelTrainer._validate_target(
            dataframe["target"],
            expected_length=len(dataframe),
            name=f"{name}: target",
            require_both_classes=require_both_classes
        )

        return target

    @staticmethod
    def _validate_probabilities(
        probabilities,
        classes,
        expected_length
    ):
        """Проверяет размерность и значения матрицы вероятностей."""

        try:
            probabilities = np.asarray(
                probabilities,
                dtype=float
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Не удалось преобразовать вероятности в числовую матрицу."
            ) from error

        classes = np.asarray(classes)

        if probabilities.ndim != 2:
            raise ValueError(
                "Матрица вероятностей должна иметь два измерения."
            )

        if probabilities.shape[0] != expected_length:
            raise ValueError(
                "Количество строк вероятностей не совпадает "
                "с количеством записей."
            )

        if probabilities.shape[1] != len(classes):
            raise ValueError(
                "Количество столбцов вероятностей не совпадает "
                "с количеством классов."
            )

        if probabilities.shape[1] == 0:
            raise ValueError(
                "Модель не вернула вероятности классов."
            )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Матрица вероятностей содержит NaN или бесконечность."
            )

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ValueError(
                "Вероятности должны находиться в диапазоне [0, 1]."
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-5
        ):
            raise ValueError(
                "Сумма вероятностей классов должна быть равна 1."
            )

        return probabilities

    @staticmethod
    def _get_class_indices(classes):
        """Возвращает индексы классов модели."""

        classes = np.asarray(classes)

        class_indices = {
            int(class_value): index
            for index, class_value in enumerate(classes)
        }

        if 1 not in class_indices:
            raise ValueError(
                "Модель не обучена распознавать класс DEFECT."
            )

        return class_indices

    # =========================================================
    # ЗАГРУЗКА И ПРОВЕРКА ВЫБОРОК
    # =========================================================

    def _load_datasets(
        self,
        train_dataframe=None,
        validation_dataframe=None,
        test_dataframe=None
    ):
        """Получает три выборки и проверяет непересечение experiment_id."""

        supplied = [
            train_dataframe,
            validation_dataframe,
            test_dataframe
        ]

        supplied_count = sum(
            dataframe is not None
            for dataframe in supplied
        )

        if supplied_count not in (0, 3):
            raise ValueError(
                "Необходимо передать либо все три выборки "
                "(Train, Validation, Test), либо ни одной."
            )

        if supplied_count == 0:
            info = self.dataset_builder.build_dataset()

            train_dataframe = info["train_dataframe"]
            validation_dataframe = info["validation_dataframe"]
            test_dataframe = info["test_dataframe"]

            builder_dataset_id = info.get("dataset_id")

            if builder_dataset_id is not None:
                self.dataset_id = str(builder_dataset_id)

        train = train_dataframe.copy()
        validation = validation_dataframe.copy()
        test = test_dataframe.copy()

        self._validate_dataframe(
            train,
            "Обучающая выборка",
            True
        )

        self._validate_dataframe(
            validation,
            "Валидационная выборка",
            True
        )

        self._validate_dataframe(
            test,
            "Тестовая выборка",
            False
        )

        group_sets = [
            set(frame["experiment_id"].astype(str))
            for frame in (train, validation, test)
        ]

        if (
            (group_sets[0] & group_sets[1])
            or (group_sets[0] & group_sets[2])
            or (group_sets[1] & group_sets[2])
        ):
            raise ValueError(
                "Обнаружена утечка experiment_id "
                "между Train, Validation и Test."
            )

        return train, validation, test

    # =========================================================
    # ПОДГОТОВКА ПРИЗНАКОВ
    # =========================================================

    def _prepare_features(
        self,
        train_dataframe,
        evaluation_dataframe,
        feature_manager=None
    ):
        """
        Формирует матрицы признаков.

        Обработчик признаков определяется исключительно по Train.
        При передаче существующего feature_manager повторно
        используется уже определённая структура признаков.
        """

        if feature_manager is None:
            feature_manager = EnsembleModel(
                random_state=self.random_state
            )

            x_train = feature_manager._select_features(
                train_dataframe,
                training=True
            )
        else:
            x_train = None

        x_evaluation = feature_manager._select_features(
            evaluation_dataframe
        )

        if x_train is not None:
            y_train = self._validate_target(
                train_dataframe["target"],
                expected_length=len(train_dataframe),
                name="Train target",
                require_both_classes=True
            )
        else:
            y_train = None

        y_evaluation = self._validate_target(
            evaluation_dataframe["target"],
            expected_length=len(evaluation_dataframe),
            name="Evaluation target"
        )

        if x_train is not None and x_train.shape[1] == 0:
            raise ValueError(
                "Не удалось определить признаки для обучения."
            )

        return (
            feature_manager,
            x_train,
            x_evaluation,
            y_train,
            y_evaluation
        )

    # =========================================================
    # СОЗДАНИЕ ОТДЕЛЬНЫХ МОДЕЛЕЙ
    # =========================================================

    def _build_individual_models(self, feature_manager):
        """Создаёт отдельные модели с одинаковой структурой признаков."""

        random_forest = Pipeline(
            steps=[
                (
                    "preprocessor",
                    feature_manager._build_preprocessor()
                ),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=None,
                        min_samples_split=2,
                        min_samples_leaf=1,
                        class_weight="balanced",
                        random_state=self.random_state,
                        n_jobs=-1
                    )
                )
            ]
        )

        extra_trees = Pipeline(
            steps=[
                (
                    "preprocessor",
                    feature_manager._build_preprocessor()
                ),
                (
                    "classifier",
                    ExtraTreesClassifier(
                        n_estimators=200,
                        max_depth=None,
                        min_samples_split=2,
                        min_samples_leaf=1,
                        class_weight="balanced",
                        random_state=self.random_state,
                        n_jobs=-1
                    )
                )
            ]
        )

        gradient_boosting = Pipeline(
            steps=[
                (
                    "preprocessor",
                    feature_manager._build_preprocessor()
                ),
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=100,
                        learning_rate=0.05,
                        max_depth=3,
                        min_samples_split=2,
                        min_samples_leaf=1,
                        subsample=0.9,
                        random_state=self.random_state
                    )
                )
            ]
        )

        return {
            "Random Forest": random_forest,
            "Extra Trees": extra_trees,
            "Gradient Boosting": gradient_boosting
        }

    # =========================================================
    # ОЦЕНКА ПО ВЕРОЯТНОСТЯМ И ПОРОГУ
    # =========================================================

    @staticmethod
    def _evaluate_probabilities(
        y_test,
        probabilities,
        classes,
        threshold=0.5
    ):
        """Рассчитывает метрики при заданном пороге классификации."""

        y_test = ModelTrainer._validate_target(
            y_test,
            name="Оцениваемая целевая переменная"
        )

        threshold = ModelTrainer._validate_threshold(threshold)

        probabilities = ModelTrainer._validate_probabilities(
            probabilities,
            classes,
            expected_length=len(y_test)
        )

        class_indices = ModelTrainer._get_class_indices(classes)
        defect_index = class_indices[1]

        defect_probabilities = probabilities[:, defect_index]

        predictions = (
            defect_probabilities >= threshold
        ).astype(int)

        roc_auc = None

        if y_test.nunique() == 2:
            roc_auc = float(
                roc_auc_score(
                    y_test,
                    defect_probabilities
                )
            )

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["GOOD", "DEFECT"],
            output_dict=True,
            zero_division=0
        )

        return {
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "precision": float(
                precision_score(
                    y_test,
                    predictions,
                    pos_label=1,
                    zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_test,
                    predictions,
                    pos_label=1,
                    zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    y_test,
                    predictions,
                    pos_label=1,
                    zero_division=0
                )
            ),
            "roc_auc": roc_auc,
            "threshold": threshold,
            "classes": [
                int(value)
                for value in classes
            ],
            "confusion_matrix": matrix.tolist(),
            "classification_report": report,
            "predictions": predictions.astype(int).tolist(),
            "probabilities": probabilities.tolist()
        }

    @staticmethod
    def _evaluate_model(
        model,
        x_test,
        y_test,
        threshold=0.5
    ):
        """Рассчитывает метрики отдельной модели."""

        probabilities = model.predict_proba(x_test)

        return ModelTrainer._evaluate_probabilities(
            y_test,
            probabilities,
            model.classes_,
            threshold
        )

    # =========================================================
    # ПОДБОР ПОРОГА НА VALIDATION
    # =========================================================

    @staticmethod
    def _find_best_threshold(
        model,
        x_validation,
        y_validation
    ):
        """
        Подбирает порог исключительно на Validation.

        Основной критерий — F1 для DEFECT.
        При одинаковом F1 выбирается больший Recall.
        При равенстве F1 и Recall — порог ближе к 0.5.
        """

        y_validation = ModelTrainer._validate_target(
            y_validation,
            name="Validation target",
            require_both_classes=True
        )

        probabilities = model.predict_proba(x_validation)

        probabilities = ModelTrainer._validate_probabilities(
            probabilities,
            model.classes_,
            expected_length=len(y_validation)
        )

        class_indices = ModelTrainer._get_class_indices(
            model.classes_
        )

        defect_index = class_indices[1]
        defect_probabilities = probabilities[:, defect_index]

        best_threshold = 0.5
        best_metrics = None
        best_score = None

        thresholds = np.arange(
            0.05,
            0.951,
            0.01
        )

        for threshold in thresholds:
            predictions = (
                defect_probabilities >= threshold
            ).astype(int)

            precision = precision_score(
                y_validation,
                predictions,
                zero_division=0
            )

            recall = recall_score(
                y_validation,
                predictions,
                zero_division=0
            )

            f1 = f1_score(
                y_validation,
                predictions,
                zero_division=0
            )

            score = (
                float(f1),
                float(recall),
                -abs(float(threshold) - 0.5)
            )

            if best_score is None or score > best_score:
                best_score = score
                best_threshold = float(threshold)

                best_metrics = {
                    "precision": float(precision),
                    "recall": float(recall),
                    "f1": float(f1)
                }

        return best_threshold, best_metrics

    # =========================================================
    # ОЦЕНКА ПО КАЖДОМУ ИЗДЕЛИЮ
    # =========================================================

    @staticmethod
    def _evaluate_by_product(
        dataframe,
        predictions,
        probabilities,
        classes
    ):
        """Рассчитывает метрики отдельно для каждого изделия."""

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "Ожидается pandas DataFrame."
            )

        if "product_id" not in dataframe.columns:
            raise ValueError(
                "В таблице отсутствует product_id."
            )

        if "target" not in dataframe.columns:
            raise ValueError(
                "В таблице отсутствует target."
            )

        target = ModelTrainer._validate_target(
            dataframe["target"],
            expected_length=len(dataframe),
            name="Per-product target"
        )

        predictions = np.asarray(predictions)

        if predictions.ndim != 1:
            raise ValueError(
                "Прогнозы должны быть одномерным массивом."
            )

        if len(predictions) != len(dataframe):
            raise ValueError(
                "Количество прогнозов не совпадает "
                "с количеством записей."
            )

        if not np.isin(predictions, [0, 1]).all():
            raise ValueError(
                "Прогнозы должны содержать только классы 0 и 1."
            )

        probabilities = ModelTrainer._validate_probabilities(
            probabilities,
            classes,
            expected_length=len(dataframe)
        )

        class_indices = ModelTrainer._get_class_indices(classes)
        defect_index = class_indices[1]

        defect_probabilities = probabilities[:, defect_index]

        evaluation_data = pd.DataFrame({
            "product_id": dataframe["product_id"].reset_index(drop=True),
            "target": target,
            "prediction": predictions.astype(int),
            "defect_probability": defect_probabilities
        })

        results = {}

        for product_id, group in evaluation_data.groupby(
            "product_id",
            sort=True
        ):
            y_true = group["target"].to_numpy()
            y_pred = group["prediction"].to_numpy()
            y_probability = group["defect_probability"].to_numpy()

            matrix = confusion_matrix(
                y_true,
                y_pred,
                labels=[0, 1]
            )

            roc_auc = None

            if len(np.unique(y_true)) == 2:
                roc_auc = float(
                    roc_auc_score(
                        y_true,
                        y_probability
                    )
                )

            report = classification_report(
                y_true,
                y_pred,
                labels=[0, 1],
                target_names=["GOOD", "DEFECT"],
                output_dict=True,
                zero_division=0
            )

            normalized_product_id = (
                product_id.item()
                if isinstance(product_id, np.generic)
                else product_id
            )

            results[str(product_id)] = {
                "product_id": normalized_product_id,
                "records": int(len(group)),
                "good_count": int((y_true == 0).sum()),
                "defect_count": int((y_true == 1).sum()),
                "accuracy": float(
                    accuracy_score(y_true, y_pred)
                ),
                "precision": float(
                    precision_score(
                        y_true,
                        y_pred,
                        pos_label=1,
                        zero_division=0
                    )
                ),
                "recall": float(
                    recall_score(
                        y_true,
                        y_pred,
                        pos_label=1,
                        zero_division=0
                    )
                ),
                "f1": float(
                    f1_score(
                        y_true,
                        y_pred,
                        pos_label=1,
                        zero_division=0
                    )
                ),
                "roc_auc": roc_auc,
                "confusion_matrix": matrix.tolist(),
                "classification_report": report
            }

        return results

    # =========================================================
    # ДИАГНОСТИКА РАСПРЕДЕЛЕНИЯ ВЕРОЯТНОСТЕЙ
    # =========================================================

    @staticmethod
    def _build_probability_diagnostics(
        dataframe,
        probabilities,
        classes,
        split_name,
        model_name,
        threshold
    ):
        """Формирует построчную диагностику вероятностей DEFECT."""

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "Ожидается pandas DataFrame."
            )

        required_columns = {
            "target",
            "experiment_id",
            "product_id"
        }

        missing = required_columns - set(dataframe.columns)

        if missing:
            raise ValueError(
                "Для диагностики отсутствуют колонки: "
                f"{', '.join(sorted(missing))}"
            )

        target = ModelTrainer._validate_target(
            dataframe["target"],
            expected_length=len(dataframe),
            name=f"{split_name} target"
        )

        threshold = ModelTrainer._validate_threshold(threshold)

        probabilities = ModelTrainer._validate_probabilities(
            probabilities,
            classes,
            expected_length=len(dataframe)
        )

        class_indices = ModelTrainer._get_class_indices(classes)
        defect_index = class_indices[1]

        defect_probabilities = probabilities[:, defect_index]
        y_true = target.to_numpy()

        predictions = (
            defect_probabilities >= threshold
        ).astype(int)

        diagnostics = pd.DataFrame({
            "split": split_name,
            "model": model_name,
            "experiment_id": dataframe["experiment_id"].astype(str).to_numpy(),
            "product_id": dataframe["product_id"].to_numpy(),
            "target": y_true,
            "true_class": np.where(
                y_true == 1,
                "DEFECT",
                "GOOD"
            ),
            "defect_probability": defect_probabilities,
            "prediction": predictions,
            "predicted_class": np.where(
                predictions == 1,
                "DEFECT",
                "GOOD"
            ),
            "threshold": threshold,
            "correct": predictions == y_true
        })

        return diagnostics

    @staticmethod
    def _summarize_probability_diagnostics(diagnostics):
        """Сводит распределения вероятностей по выборкам и классам."""

        if diagnostics.empty:
            return pd.DataFrame()

        summary = (
            diagnostics
            .groupby(
                ["split", "model", "product_id", "true_class"],
                dropna=False
            )["defect_probability"]
            .agg(
                count="count",
                mean="mean",
                std="std",
                min="min",
                q25=lambda values: values.quantile(0.25),
                median="median",
                q75=lambda values: values.quantile(0.75),
                max="max"
            )
            .reset_index()
        )

        return summary

    # =========================================================
    # СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
    # =========================================================

    def _save_results(self):
        """Сохраняет отчёты и обученные модели."""

        if self.comparison is None or self.comparison.empty:
            raise RuntimeError(
                "Нет результатов сравнения для сохранения."
            )

        if self.best_model_object is None:
            raise RuntimeError(
                "Не определена лучшая модель."
            )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.model_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        report_path = (
            self.output_dir / "model_comparison.json"
        )

        comparison_path = (
            self.output_dir / "model_comparison.csv"
        )

        individual_models_path = (
            self.model_dir / "individual_models.joblib"
        )

        report = {
            "dataset_id": self.dataset_id,
            "random_state": self.random_state,
            "models": self.results,
            "best_model": self.best_model_name,
            "best_threshold": self.best_threshold,
            "selection_metric": "predefined_primary_model",
            "primary_model": "Voting Classifier",
            "model_roles": {
                "primary": "Voting Classifier",
                "base_and_comparison": [
                    "Random Forest",
                    "Extra Trees",
                    "Gradient Boosting"
                ]
            },
            "test_results": self.test_results
        }

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                report,
                file,
                ensure_ascii=False,
                indent=4,
                allow_nan=False
            )

        self.comparison.to_csv(
            comparison_path,
            index=False,
            encoding="utf-8-sig"
        )

        joblib.dump(
            self.individual_models,
            individual_models_path
        )

        ensemble_path = self.ensemble_model.save()

        best_model_path = (
            self.model_dir / "best_model.joblib"
        )

        joblib.dump(
            {
                "name": self.best_model_name,
                "model": self.best_model_object,
                "threshold": self.best_threshold,
                "dataset_id": self.dataset_id
            },
            best_model_path
        )

        diagnostics_path = (
            self.output_dir / "probability_diagnostics.csv"
        )

        probability_summary_path = (
            self.output_dir / "probability_distribution_summary.csv"
        )

        diagnostics_dataframe = (
            pd.concat(
                self.probability_diagnostics,
                ignore_index=True
            )
            if self.probability_diagnostics
            else pd.DataFrame()
        )

        diagnostics_dataframe.to_csv(
            diagnostics_path,
            index=False,
            encoding="utf-8-sig"
        )

        probability_summary = (
            self._summarize_probability_diagnostics(
                diagnostics_dataframe
            )
        )

        probability_summary.to_csv(
            probability_summary_path,
            index=False,
            encoding="utf-8-sig"
        )

        return {
            "report": str(report_path),
            "comparison": str(comparison_path),
            "individual_models": str(individual_models_path),
            "ensemble_model": ensemble_path,
            "best_model": str(best_model_path),
            "probability_diagnostics": str(diagnostics_path),
            "probability_summary": str(probability_summary_path)
        }

    # =========================================================
    # ОСНОВНОЙ ЦИКЛ ОБУЧЕНИЯ
    # =========================================================

    def train(
        self,
        train_dataframe=None,
        test_dataframe=None,
        validation_dataframe=None,
        dataset_id=None
    ):
        """
        Обучает модели на Train, выбирает по Validation,
        финально оценивает на Test.

        Порядок аргументов train_dataframe, test_dataframe
        сохранён для обратной совместимости.

        Для ручной передачи необходимо указать все три выборки.
        """

        self.dataset_id = (
            str(dataset_id)
            if dataset_id is not None
            else None
        )

        supplied = [
            train_dataframe,
            test_dataframe,
            validation_dataframe
        ]

        supplied_count = sum(
            dataframe is not None
            for dataframe in supplied
        )

        if supplied_count not in (0, 3):
            raise ValueError(
                "Необходимо передать все три выборки: "
                "train_dataframe, test_dataframe и validation_dataframe. "
                "Либо вызвать train() без аргументов."
            )

        (
            train_dataframe,
            validation_dataframe,
            test_dataframe
        ) = self._load_datasets(
            train_dataframe=train_dataframe,
            validation_dataframe=validation_dataframe,
            test_dataframe=test_dataframe
        )

        self.results = {}
        self.individual_models = {}
        self.test_results = {}
        self.probability_diagnostics = []

        # -----------------------------------------------------
        # ПОДГОТОВКА ПРИЗНАКОВ
        # -----------------------------------------------------

        (
            feature_manager,
            x_train,
            x_validation,
            y_train,
            y_validation
        ) = self._prepare_features(
            train_dataframe,
            validation_dataframe
        )

        # Используем тот же feature_manager, который был
        # определён на Train. Повторный выбор признаков не выполняется.
        (
            _,
            _,
            x_test,
            _,
            y_test
        ) = self._prepare_features(
            train_dataframe,
            test_dataframe,
            feature_manager=feature_manager
        )

        # -----------------------------------------------------
        # ОБУЧЕНИЕ ОТДЕЛЬНЫХ МОДЕЛЕЙ
        # -----------------------------------------------------

        candidates = self._build_individual_models(
            feature_manager
        )

        for name, model in candidates.items():
            print(f"\nОбучение модели: {name}")

            model.fit(
                x_train,
                y_train
            )

            self.individual_models[name] = model

            threshold, threshold_metrics = (
                self._find_best_threshold(
                    model,
                    x_validation,
                    y_validation
                )
            )

            self.results[name] = self._evaluate_model(
                model,
                x_validation,
                y_validation,
                threshold
            )

            validation_probabilities = model.predict_proba(
                x_validation
            )

            self.probability_diagnostics.append(
                self._build_probability_diagnostics(
                    validation_dataframe,
                    validation_probabilities,
                    model.classes_,
                    "Validation",
                    name,
                    threshold
                )
            )

            print(
                f"Порог: {threshold:.2f} | "
                f"Precision: {threshold_metrics['precision']:.4f} | "
                f"Recall: {threshold_metrics['recall']:.4f} | "
                f"F1: {threshold_metrics['f1']:.4f}"
            )

        # -----------------------------------------------------
        # ОБУЧЕНИЕ АНСАМБЛЯ
        # -----------------------------------------------------

        print("\nОбучение ансамблевой модели...")

        self.ensemble_model = EnsembleModel(
            random_state=self.random_state
        )

        self.ensemble_model.fit(
            train_dataframe
        )

        ensemble_threshold, ensemble_threshold_metrics = (
            self._find_best_threshold(
                self.ensemble_model,
                validation_dataframe,
                y_validation
            )
        )

        # Синхронизируем порог с самой моделью.
        # predict(), predict_quality(), evaluate() и save()
        # будут использовать именно этот порог.
        self.ensemble_model.threshold = ensemble_threshold

        ensemble_probabilities = (
            self.ensemble_model.predict_proba(
                validation_dataframe
            )
        )

        self.results["Voting Classifier"] = (
            self._evaluate_probabilities(
                y_validation,
                ensemble_probabilities,
                self.ensemble_model.classes_,
                ensemble_threshold
            )
        )

        self.probability_diagnostics.append(
            self._build_probability_diagnostics(
                validation_dataframe,
                ensemble_probabilities,
                self.ensemble_model.classes_,
                "Validation",
                "Voting Classifier",
                ensemble_threshold
            )
        )

        print(
            f"Порог ансамбля: {ensemble_threshold:.2f} | "
            f"Precision: {ensemble_threshold_metrics['precision']:.4f} | "
            f"Recall: {ensemble_threshold_metrics['recall']:.4f} | "
            f"F1: {ensemble_threshold_metrics['f1']:.4f}"
        )

        # -----------------------------------------------------
        # СРАВНЕНИЕ МОДЕЛЕЙ И НАЗНАЧЕНИЕ ОСНОВНОЙ МОДЕЛИ
        # -----------------------------------------------------

        comparison_rows = []

        for name, metrics in self.results.items():
            comparison_rows.append({
                "model": name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "threshold": metrics["threshold"]
            })

        # Ранжирование сохраняется для исследовательского сравнения.
        # Оно НЕ определяет основную модель системы.
        self.comparison = pd.DataFrame(
            comparison_rows
        ).sort_values(
            by=["f1", "roc_auc", "accuracy"],
            ascending=False,
            na_position="last"
        ).reset_index(drop=True)

        # Voting Classifier заранее определён как основная модель.
        # Индивидуальные алгоритмы используются как базовые модели
        # ансамбля и самостоятельные объекты сравнения.
        self.best_model_name = "Voting Classifier"
        self.best_model_object = self.ensemble_model

        # Используется порог, подобранный для ансамбля на Validation.
        self.best_threshold = float(
            self.results["Voting Classifier"]["threshold"]
        )

        # Синхронизация порога гарантирует, что сохранённая модель,
        # predict() и predict_quality() используют одно значение.
        self.ensemble_model.threshold = self.best_threshold

        # -----------------------------------------------------
        # ФИНАЛЬНАЯ ОЦЕНКА НА TEST
        # -----------------------------------------------------

        if self.best_model_name == "Voting Classifier":
            test_probabilities = (
                self.ensemble_model.predict_proba(
                    test_dataframe
                )
            )

            best_test = self._evaluate_probabilities(
                y_test,
                test_probabilities,
                self.ensemble_model.classes_,
                self.best_threshold
            )

        else:
            test_probabilities = (
                self.best_model_object.predict_proba(x_test)
            )

            best_test = self._evaluate_probabilities(
                y_test,
                test_probabilities,
                self.best_model_object.classes_,
                self.best_threshold
            )

        best_classes_for_metrics = (
            self.ensemble_model.classes_
            if self.best_model_name == "Voting Classifier"
            else self.best_model_object.classes_
        )

        best_test["per_product"] = self._evaluate_by_product(
            test_dataframe,
            best_test["predictions"],
            best_test["probabilities"],
            best_classes_for_metrics
        )

        self.probability_diagnostics.append(
            self._build_probability_diagnostics(
                test_dataframe,
                best_test["probabilities"],
                best_classes_for_metrics,
                "Test",
                self.best_model_name,
                self.best_threshold
            )
        )

        self.test_results = {
            "best_model": self.best_model_name,
            "threshold": self.best_threshold,
            "metrics": best_test
        }

        # -----------------------------------------------------
        # ВЫВОД РЕЗУЛЬТАТОВ
        # -----------------------------------------------------

        print("\n======= СРАВНЕНИЕ МОДЕЛЕЙ НА VALIDATION =======")

        print(
            self.comparison.to_string(index=False)
        )

        print(
            f"\nОсновная модель системы: {self.best_model_name}"
        )

        print(
            f"Выбранный порог DEFECT: {self.best_threshold:.2f}"
        )

        print("\n======= ФИНАЛЬНАЯ ОЦЕНКА НА TEST =======")

        for metric in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ):
            print(
                f"{metric}: {best_test.get(metric)}"
            )

        print("\nМатрица ошибок:")

        print(
            np.array(
                best_test["confusion_matrix"]
            )
        )

        print("\nРезультаты по изделиям:")

        for product_id, metrics in best_test["per_product"].items():
            print(f"\nИзделие {product_id}:")
            print(f"Записей: {metrics['records']}")
            print(f"GOOD: {metrics['good_count']}")
            print(f"DEFECT: {metrics['defect_count']}")
            print(f"Accuracy: {metrics['accuracy']:.4f}")
            print(f"Precision: {metrics['precision']:.4f}")
            print(f"Recall: {metrics['recall']:.4f}")
            print(f"F1: {metrics['f1']:.4f}")
            print(f"ROC-AUC: {metrics['roc_auc']}")

            print("Матрица ошибок:")

            print(
                np.array(
                    metrics["confusion_matrix"]
                )
            )

        # -----------------------------------------------------
        # СОХРАНЕНИЕ
        # -----------------------------------------------------

        paths = self._save_results()

        return {
            "dataset_id": self.dataset_id,
            "comparison": self.comparison,
            "results": self.results,
            "best_model": self.best_model_name,
            "best_threshold": self.best_threshold,
            "best_validation_metrics": self.results[
                self.best_model_name
            ],
            "test_results": self.test_results,
            "train_records": len(train_dataframe),
            "validation_records": len(validation_dataframe),
            "test_records": len(test_dataframe),
            "train_experiments": (
                train_dataframe["experiment_id"].nunique()
            ),
            "validation_experiments": (
                validation_dataframe["experiment_id"].nunique()
            ),
            "test_experiments": (
                test_dataframe["experiment_id"].nunique()
            ),
            "train_products": (
                train_dataframe["product_id"].nunique()
            ),
            "validation_products": (
                validation_dataframe["product_id"].nunique()
            ),
            "test_products": (
                test_dataframe["product_id"].nunique()
            ),
            "paths": paths
        }
