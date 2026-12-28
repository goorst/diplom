
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class EnsembleModel:
    """
    Ансамблевая модель классификации качества изделий.

    Используемые алгоритмы:
    - Random Forest;
    - Extra Trees;
    - Gradient Boosting.

    Итоговый прогноз формируется методом мягкого голосования.
    """

    def __init__(
        self,
        random_state=42,
        voting_weights=(2, 2, 1)
    ):
        self.random_state = random_state
        self.voting_weights = voting_weights

        self.model = None
        self.feature_columns = None
        self.numeric_features = None
        self.categorical_features = None
        self.classes_ = None
        self.threshold = 0.5

    @staticmethod
    def _validate_dataframe(dataframe):
        """Проверяет входную таблицу."""

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Ожидается pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Передана пустая таблица.")

    @staticmethod
    def _validate_target(target, expected_length=None):
        """
        Проверяет целевую переменную без неявного преобразования
        дробных значений в целые классы.
        """

        try:
            target = pd.to_numeric(
                pd.Series(target).reset_index(drop=True),
                errors="raise"
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Целевая переменная должна содержать только "
                "числовые значения 0 и 1."
            ) from error

        if target.empty:
            raise ValueError("Целевая переменная пуста.")

        if expected_length is not None and len(target) != expected_length:
            raise ValueError(
                "Количество целевых меток не совпадает "
                "с количеством записей."
            )

        if target.isna().any():
            raise ValueError(
                "Целевая переменная содержит пропуски."
            )

        if not target.isin([0, 1]).all():
            raise ValueError(
                "Целевая переменная должна содержать "
                "только классы 0 (GOOD) и 1 (DEFECT)."
            )

        return target.astype(int)

    def _validate_threshold(self):
        """Проверяет установленный порог классификации."""

        try:
            threshold = float(self.threshold)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Порог классификации должен быть числом от 0 до 1."
            ) from error

        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(
                "Порог классификации должен находиться в диапазоне [0, 1]."
            )

        return threshold

    def _check_fitted(self):
        """Проверяет, обучена ли модель."""

        if (
            self.model is None
            or not hasattr(self.model, "classes_")
            or self.feature_columns is None
        ):
            raise RuntimeError(
                "Модель ещё не обучена или не загружена."
            )

    def _build_preprocessor(self):
        """Создаёт обработчик числовых и категориальных признаков."""

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]
        )

        transformers = []

        if self.numeric_features:
            transformers.append(
                (
                    "numeric",
                    numeric_pipeline,
                    self.numeric_features
                )
            )

        if self.categorical_features:
            transformers.append(
                (
                    "categorical",
                    categorical_pipeline,
                    self.categorical_features
                )
            )

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

    def _build_model(self):
        """Создаёт три алгоритма и объединяет их в ансамбль."""

        random_forest = Pipeline(
            steps=[
                ("preprocessor", self._build_preprocessor()),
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
                ("preprocessor", self._build_preprocessor()),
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
                ("preprocessor", self._build_preprocessor()),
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

        self.model = VotingClassifier(
            estimators=[
                ("random_forest", random_forest),
                ("extra_trees", extra_trees),
                ("gradient_boosting", gradient_boosting)
            ],
            voting="soft",
            weights=list(self.voting_weights),
            n_jobs=1
        )

    def _select_features(self, dataframe, training=False):
        """
        Выбирает product_id и числовые измерения measurement__*.
        """

        self._validate_dataframe(dataframe)

        if training:
            measurement_columns = [
                column
                for column in dataframe.columns
                if column.startswith("measurement__")
            ]

            if "product_id" not in dataframe.columns:
                raise ValueError(
                    "В датасете отсутствует product_id."
                )

            if not measurement_columns:
                raise ValueError(
                    "Не найдены признаки измерений measurement__*."
                )

            self.numeric_features = measurement_columns
            self.categorical_features = ["product_id"]
            self.feature_columns = (
                self.categorical_features + self.numeric_features
            )

        if not self.feature_columns:
            raise RuntimeError(
                "Сначала необходимо обучить или загрузить модель."
            )

        features = dataframe.copy()

        # Отсутствующие при эксплуатации признаки заполняются NaN.
        # Далее их обрабатывает обученный preprocessing pipeline.
        for column in self.feature_columns:
            if column not in features.columns:
                features[column] = np.nan

        features = features[self.feature_columns].copy()

        for column in self.numeric_features:
            features[column] = pd.to_numeric(
                features[column],
                errors="coerce"
            )

        for column in self.categorical_features:
            features[column] = features[column].astype("string")

        return features

    def _get_probabilities(self, dataframe):
        """Получает и проверяет вероятности классов."""

        self._check_fitted()

        features = self._select_features(dataframe)
        probabilities = np.asarray(
            self.model.predict_proba(features),
            dtype=float
        )

        classes = np.asarray(self.model.classes_)

        if probabilities.ndim != 2:
            raise ValueError(
                "Модель вернула вероятности неверной размерности."
            )

        if probabilities.shape[0] != len(dataframe):
            raise ValueError(
                "Количество строк вероятностей не совпадает "
                "с количеством входных записей."
            )

        if probabilities.shape[1] != len(classes):
            raise ValueError(
                "Количество столбцов вероятностей не совпадает "
                "с количеством классов модели."
            )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Модель вернула NaN или бесконечные вероятности."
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

    def _get_class_indices(self):
        """Возвращает индексы классов GOOD и DEFECT."""

        self._check_fitted()

        class_indices = {
            int(class_value): index
            for index, class_value in enumerate(self.model.classes_)
        }

        if 1 not in class_indices:
            raise ValueError(
                "Модель не обучена распознавать класс DEFECT."
            )

        return class_indices

    def fit(self, dataframe, target=None):
        """
        Обучает ансамблевую модель.

        dataframe:
            Таблица с product_id и измерениями.

        target:
            Целевая переменная 0/1.
            Если не передана, берётся из колонки target.
        """

        self._validate_dataframe(dataframe)

        if target is None:
            if "target" not in dataframe.columns:
                raise ValueError(
                    "Не найдена целевая колонка target."
                )
            target = dataframe["target"]

        target = self._validate_target(
            target,
            expected_length=len(dataframe)
        )

        if target.nunique() < 2:
            raise ValueError(
                "Для обучения необходимы оба класса: "
                "GOOD (0) и DEFECT (1)."
            )

        if target.value_counts().min() < 2:
            raise ValueError(
                "Для каждого класса необходимо минимум "
                "два обучающих примера."
            )

        features = self._select_features(
            dataframe,
            training=True
        )

        self._build_model()

        self.model.fit(features, target)

        self.classes_ = np.asarray(self.model.classes_)

        # При повторном обучении возвращаем стандартный порог.
        # ModelTrainer после подбора установит оптимальный порог.
        self.threshold = 0.5

        return self

    def predict_proba(self, dataframe):
        """Возвращает вероятности принадлежности к классам."""

        return self._get_probabilities(dataframe)

    def predict(self, dataframe):
        """
        Возвращает классы с учётом установленного порога DEFECT.
        """

        probabilities = self._get_probabilities(dataframe)
        class_indices = self._get_class_indices()
        threshold = self._validate_threshold()

        defect_index = class_indices[1]
        defect_probabilities = probabilities[:, defect_index]

        return (
            defect_probabilities >= threshold
        ).astype(int)

    def predict_quality(self, dataframe):
        """Возвращает класс и вероятности качества каждой записи."""

        probabilities = self._get_probabilities(dataframe)
        class_indices = self._get_class_indices()
        threshold = self._validate_threshold()

        good_index = class_indices.get(0)
        defect_index = class_indices[1]

        results = []

        for row_probabilities in probabilities:
            good_probability = (
                float(row_probabilities[good_index])
                if good_index is not None else 0.0
            )

            defect_probability = float(
                row_probabilities[defect_index]
            )

            predicted_class = int(
                defect_probability >= threshold
            )

            results.append({
                "predicted_class": predicted_class,
                "predicted_status": (
                    "DEFECT" if predicted_class == 1 else "GOOD"
                ),
                "good_probability": good_probability,
                "defect_probability": defect_probability,
                "threshold": threshold,
            })

        return results

    def evaluate(self, dataframe, target=None):
        """
        Оценивает качество модели на переданной выборке.

        Прогнозы формируются с учётом self.threshold.
        """

        self._validate_dataframe(dataframe)
        self._check_fitted()

        if target is None:
            if "target" not in dataframe.columns:
                raise ValueError(
                    "Не найдена целевая колонка target."
                )
            target = dataframe["target"]

        target = self._validate_target(
            target,
            expected_length=len(dataframe)
        )

        predictions = self.predict(dataframe)
        probabilities = self.predict_proba(dataframe)

        class_indices = self._get_class_indices()
        defect_index = class_indices[1]

        roc_auc = None

        if target.nunique() == 2:
            roc_auc = float(
                roc_auc_score(
                    target,
                    probabilities[:, defect_index]
                )
            )

        matrix = confusion_matrix(
            target,
            predictions,
            labels=[0, 1]
        )

        report = classification_report(
            target,
            predictions,
            labels=[0, 1],
            target_names=["GOOD", "DEFECT"],
            output_dict=True,
            zero_division=0
        )

        return {
            "accuracy": float(
                accuracy_score(target, predictions)
            ),
            "precision": float(
                precision_score(
                    target,
                    predictions,
                    pos_label=1,
                    zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    target,
                    predictions,
                    pos_label=1,
                    zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    target,
                    predictions,
                    pos_label=1,
                    zero_division=0
                )
            ),
            "roc_auc": roc_auc,
            "confusion_matrix": matrix.tolist(),
            "classification_report": report,
            "predictions": predictions.tolist(),
            "probabilities": probabilities.tolist()
        }

    def save(self, path=None):
        """Сохраняет обученную модель."""

        self._check_fitted()
        self._validate_threshold()

        if path is None:
            project_root = Path(__file__).resolve().parents[3]

            path = (
                project_root
                / "data"
                / "model"
                / "ensemble_model.joblib"
            )

        path = Path(path)
        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        model_data = {
            "model": self.model,
            "feature_columns": self.feature_columns,
            "numeric_features": self.numeric_features,
            "categorical_features": self.categorical_features,
            "classes": self.classes_,
            "random_state": self.random_state,
            "voting_weights": self.voting_weights,
            "threshold": float(self.threshold),
        }

        joblib.dump(model_data, path)

        return str(path)

    def load(self, path=None):
        """Загружает ранее обученную модель."""

        if path is None:
            project_root = Path(__file__).resolve().parents[3]

            path = (
                project_root
                / "data"
                / "model"
                / "ensemble_model.joblib"
            )

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(
                f"Файл модели не найден: {path}"
            )

        model_data = joblib.load(path)

        required_keys = {
            "model",
            "feature_columns",
            "numeric_features",
            "categorical_features",
            "classes",
            "random_state",
            "voting_weights",
        }

        missing_keys = required_keys.difference(model_data)

        if missing_keys:
            raise ValueError(
                "Файл модели имеет неполную структуру. "
                f"Отсутствуют поля: {sorted(missing_keys)}"
            )

        self.model = model_data["model"]
        self.feature_columns = model_data["feature_columns"]
        self.numeric_features = model_data["numeric_features"]
        self.categorical_features = model_data["categorical_features"]
        self.classes_ = model_data["classes"]
        self.random_state = model_data["random_state"]
        self.voting_weights = model_data["voting_weights"]
        self.threshold = float(model_data.get("threshold", 0.5))

        self._check_fitted()
        self._validate_threshold()

        if not np.array_equal(
            np.asarray(self.classes_),
            np.asarray(self.model.classes_)
        ):
            raise ValueError(
                "Сохранённые классы не совпадают с классами модели."
            )

        return self
