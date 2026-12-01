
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

    Сравниваемые модели:
    - Random Forest;
    - Extra Trees;
    - Gradient Boosting;
    - Voting Classifier.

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

        # ID датасета, на котором обучалась модель.
        self.dataset_id = None

    # =========================================================
    # ПРОВЕРКА ДАТАСЕТА
    # =========================================================

    @staticmethod
    def _validate_dataframe(
        dataframe,
        name,
        require_both_classes=True
    ):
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

        if dataframe["target"].isna().any():
            raise ValueError(
                f"{name} содержит пустые целевые метки."
            )

        target = set(
            dataframe["target"].astype(int).unique()
        )

        if not target.issubset({0, 1}):
            raise ValueError(
                f"{name}: target должен содержать только 0 и 1."
            )

        if require_both_classes and len(target) < 2:
            raise ValueError(
                f"{name} должен содержать оба класса: GOOD и DEFECT."
            )

    def _load_datasets(
        self,
        train_dataframe=None,
        validation_dataframe=None,
        test_dataframe=None
    ):
        """Получает три выборки и проверяет непересечение experiment_id."""

        if (
            train_dataframe is None
            or validation_dataframe is None
            or test_dataframe is None
        ):
            info = self.dataset_builder.build_dataset()

            train_dataframe = info["train_dataframe"]
            validation_dataframe = info["validation_dataframe"]
            test_dataframe = info["test_dataframe"]

            # Получаем ID из информации о сформированном датасете.
            if self.dataset_id is None:
                self.dataset_id = info.get("dataset_id")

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
            False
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
        evaluation_dataframe
    ):
        """
        Формирует матрицы признаков.

        Обработчик признаков определяется по Train.
        """

        feature_manager = EnsembleModel(
            random_state=self.random_state
        )

        x_train = feature_manager._select_features(
            train_dataframe,
            training=True
        )

        x_evaluation = feature_manager._select_features(
            evaluation_dataframe
        )

        y_train = (
            train_dataframe["target"]
            .astype(int)
            .reset_index(drop=True)
        )

        y_evaluation = (
            evaluation_dataframe["target"]
            .astype(int)
            .reset_index(drop=True)
        )

        if y_train.value_counts().min() < 2:
            raise ValueError(
                "В Train должно быть минимум два примера каждого класса."
            )

        if x_train.shape[1] == 0:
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
        """Создаёт отдельные модели с одинаковой обработкой признаков."""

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
        """
        Рассчитывает метрики при заданном пороге классификации.

        DEFECT определяется по вероятности класса 1.
        """

        class_indices = {
            int(class_value): index
            for index, class_value in enumerate(classes)
        }

        defect_index = class_indices.get(1)

        if defect_index is None:
            raise ValueError(
                "Модель не обучена распознавать класс DEFECT."
            )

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
            "threshold": float(threshold),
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
        Подбирает порог классификации исключительно на Validation.

        Основной критерий — F1 для класса DEFECT.

        При одинаковом F1 выбирается вариант с большим Recall.
        При равенстве F1 и Recall выбирается порог,
        ближайший к 0.5.
        """

        probabilities = model.predict_proba(x_validation)

        class_indices = {
            int(class_value): index
            for index, class_value in enumerate(model.classes_)
        }

        defect_index = class_indices.get(1)

        if defect_index is None:
            raise ValueError(
                "Модель не распознаёт класс DEFECT."
            )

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
                f1,
                recall,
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
        """
        Рассчитывает метрики отдельно для каждого изделия.
        """

        class_indices = {
            int(class_value): index
            for index, class_value in enumerate(classes)
        }

        defect_index = class_indices.get(1)

        if defect_index is None:
            raise ValueError(
                "Модель не обучена распознавать класс DEFECT."
            )

        evaluation_data = pd.DataFrame({
            "product_id": (
                dataframe["product_id"]
                .reset_index(drop=True)
            ),
            "target": (
                dataframe["target"]
                .astype(int)
                .reset_index(drop=True)
            ),
            "prediction": np.asarray(
                predictions,
                dtype=int
            ),
            "defect_probability": np.asarray(
                probabilities
            )[:, defect_index]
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

            results[str(product_id)] = {
                "product_id": (
                    product_id.item()
                    if isinstance(product_id, np.generic)
                    else product_id
                ),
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
        """
        Формирует построчную диагностику вероятностей DEFECT.

        Validation используется для анализа и выбора модели.
        Test добавляется только после фиксации модели и порога.
        """

        class_indices = {
            int(class_value): index
            for index, class_value in enumerate(classes)
        }

        defect_index = class_indices.get(1)

        if defect_index is None:
            raise ValueError(
                "Модель не обучена распознавать класс DEFECT."
            )

        defect_probabilities = np.asarray(probabilities)[:, defect_index]
        y_true = dataframe["target"].astype(int).to_numpy()
        predictions = (defect_probabilities >= threshold).astype(int)

        diagnostics = pd.DataFrame({
            "split": split_name,
            "model": model_name,
            "experiment_id": dataframe["experiment_id"].astype(str).to_numpy(),
            "product_id": dataframe["product_id"].to_numpy(),
            "target": y_true,
            "true_class": np.where(y_true == 1, "DEFECT", "GOOD"),
            "defect_probability": defect_probabilities,
            "prediction": predictions,
            "predicted_class": np.where(
                predictions == 1, "DEFECT", "GOOD"
            ),
            "threshold": float(threshold),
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
            "selection_metric": "validation_f1",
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
            pd.concat(self.probability_diagnostics, ignore_index=True)
            if self.probability_diagnostics
            else pd.DataFrame()
        )

        diagnostics_dataframe.to_csv(
            diagnostics_path,
            index=False,
            encoding="utf-8-sig"
        )

        probability_summary = self._summarize_probability_diagnostics(
            diagnostics_dataframe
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

        Для обратной совместимости сохранён порядок первых
        двух аргументов: train_dataframe, test_dataframe.

        dataset_id — идентификатор датасета, на котором
        выполняется обучение. Он сохраняется вместе с результатами.

        Если выборки передаются вручную, необходимо передать
        все три выборки.
        """

        # Сохраняем ID перед загрузкой выборок.
        # Если ID не передан, попробуем получить его из DatasetBuilder.
        if dataset_id is not None:
            self.dataset_id = str(dataset_id)
        else:
            builder_dataset_id = getattr(
                self.dataset_builder,
                "dataset_id",
                None
            )

            self.dataset_id = (
                str(builder_dataset_id)
                if builder_dataset_id is not None
                else None
            )

        if (
            train_dataframe is not None
            and test_dataframe is not None
            and validation_dataframe is None
        ):
            raise ValueError(
                "Для ручной передачи данных укажите все три выборки: "
                "train_dataframe, test_dataframe и validation_dataframe. "
                "Либо вызовите train() без аргументов."
            )

        (
            train_dataframe,
            validation_dataframe,
            test_dataframe
        ) = self._load_datasets(
            train_dataframe,
            validation_dataframe,
            test_dataframe
        )

        self.results = {}
        self.individual_models = {}
        self.test_results = {}
        self.probability_diagnostics = []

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

        (
            _,
            _,
            x_test,
            _,
            y_test
        ) = self._prepare_features(
            train_dataframe,
            test_dataframe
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

            validation_probabilities = model.predict_proba(x_validation)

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
        # ВЫБОР ЛУЧШЕЙ МОДЕЛИ ПО VALIDATION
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

        self.comparison = pd.DataFrame(
            comparison_rows
        ).sort_values(
            by=["f1", "roc_auc", "accuracy"],
            ascending=False,
            na_position="last"
        ).reset_index(drop=True)

        self.best_model_name = str(
            self.comparison.iloc[0]["model"]
        )

        self.best_model_object = (
            self.ensemble_model
            if self.best_model_name == "Voting Classifier"
            else self.individual_models[self.best_model_name]
        )

        self.best_threshold = float(
            self.results[self.best_model_name]["threshold"]
        )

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
            best_test = self._evaluate_model(
                self.best_model_object,
                x_test,
                y_test,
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

        print("\n======= ВЫБОР МОДЕЛИ ПО VALIDATION =======")

        print(
            self.comparison.to_string(
                index=False
            )
        )

        print(
            f"\nВыбрана модель: {self.best_model_name}"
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
