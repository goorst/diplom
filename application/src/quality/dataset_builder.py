import json
import math
import random

from pathlib import Path
from uuid import uuid4

import pandas as pd

from application.src.core.measurement_logger import MeasurementLogger


class DatasetBuilder:
    """
    Формирование датасета для предиктивного контроля качества.

    Признаки:
    - product_id;
    - measurement__*.

    Целевая переменная:
    - GOOD = 0;
    - DEFECT = 1.

    Разделение выполняется исключительно по experiment_id.
    Все записи одного эксперимента остаются в одной выборке,
    даже если эксперимент включает несколько номенклатур.
    """

    def __init__(
        self,
        measurement_logger=None,
        output_dir=None,
        test_size=0.2,
        validation_size=0.15,
        random_state=42,
        split_candidates=5000,
    ):
        self.measurement_logger = (
            measurement_logger
            if measurement_logger is not None
            else MeasurementLogger()
        )

        project_root = Path(__file__).resolve().parents[3]

        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else project_root / "data" / "quality"
        )

        self.test_size = float(test_size)
        self.validation_size = float(validation_size)
        self.random_state = int(random_state)
        self.split_candidates = int(split_candidates)

        if not 0 < self.test_size < 1:
            raise ValueError(
                "test_size должен находиться между 0 и 1."
            )

        if not 0 < self.validation_size < 1:
            raise ValueError(
                "validation_size должен находиться между 0 и 1."
            )

        if self.test_size + self.validation_size >= 1:
            raise ValueError(
                "Сумма validation_size и test_size должна быть меньше 1."
            )

        if self.split_candidates < 1:
            raise ValueError(
                "split_candidates должен быть больше 0."
            )

        self.dataset = None
        self.train_dataset = None
        self.validation_dataset = None
        self.test_dataset = None

        self.dataset_id = None

    # ---------------------------------------------------------
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
    # ---------------------------------------------------------

    @staticmethod
    def _parse_json(value):
        """
        Разбирает JSON-строку, если она содержит словарь.
        Для остальных типов возвращает пустой словарь.
        """

        if isinstance(value, dict):
            return value

        if isinstance(value, str):
            try:
                parsed = json.loads(value)
                return parsed if isinstance(parsed, dict) else {}
            except (json.JSONDecodeError, TypeError):
                return {}

        return {}

    @staticmethod
    def _parse_json_value(value):
        """
        Разбирает JSON-строку любого поддерживаемого типа:
        словарь, список, число, строка и т. д.
        """

        if not isinstance(value, str):
            return value

        normalized = value.strip()

        if not normalized:
            return None

        try:
            return json.loads(normalized)
        except (json.JSONDecodeError, TypeError):
            return value

    @staticmethod
    def _normalize_identifier(value):
        """
        Нормализует идентификаторы.

        None, NaN, pd.NA, пустая строка и строка из пробелов
        рассматриваются как отсутствующий идентификатор.
        """

        if value is None:
            return None

        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        normalized = str(value).strip()

        return normalized if normalized else None

    @staticmethod
    def _to_float(value):
        """Преобразует значение в конечное число."""

        if value is None or isinstance(value, bool):
            return None

        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        try:
            number = float(
                str(value).strip().replace(",", ".")
            )

            if math.isfinite(number):
                return number

        except (ValueError, TypeError, OverflowError):
            pass

        return None

    @staticmethod
    def _to_bool(value):
        """
        Безопасно преобразует значение в bool.

        NaN, None и pd.NA не считаются истинными значениями.
        """

        if value is None:
            return False

        try:
            if pd.isna(value):
                return False
        except (TypeError, ValueError):
            pass

        if isinstance(value, bool):
            return value

        if isinstance(value, (int, float)):
            return value != 0

        if isinstance(value, str):
            normalized = value.strip().lower()

            if normalized in (
                "1",
                "true",
                "yes",
                "y",
                "да",
            ):
                return True

            if normalized in (
                "0",
                "false",
                "no",
                "n",
                "нет",
                "",
                "none",
                "null",
            ):
                return False

        return False

    @staticmethod
    def _has_payload(value):
        """
        Проверяет наличие содержимого в поле с искусственными
        дефектами или изменёнными параметрами.

        Поддерживает:
        - списки;
        - словари;
        - JSON-строки;
        - обычные непустые строки.
        """

        value = DatasetBuilder._parse_json_value(value)

        if value is None:
            return False

        if isinstance(value, bool):
            return value

        if isinstance(value, (int, float)):
            return value != 0

        if isinstance(value, (list, dict, tuple, set)):
            return len(value) > 0

        if isinstance(value, str):
            return value.strip().lower() not in (
                "",
                "none",
                "null",
                "false",
                "0",
                "[]",
                "{}",
            )

        return False

    @staticmethod
    def _get_numeric_measurements(measurements):
        """Преобразует измерения готового изделия в числовые признаки."""

        result = {}

        if not isinstance(measurements, dict):
            return result

        for name, raw_value in measurements.items():

            if isinstance(raw_value, dict):
                value = raw_value.get("value")
            else:
                value = raw_value

            number = DatasetBuilder._to_float(value)

            if number is not None:
                result[f"measurement__{name}"] = number

        return result

    @staticmethod
    def _get_class_counts(dataframe):
        return {
            "good": int(
                (dataframe["target"] == 0).sum()
            ),
            "defect": int(
                (dataframe["target"] == 1).sum()
            ),
        }

    def load_records(self):
        records = self.measurement_logger.get_all_records(
            limit=1000000
        )

        return records or []

    def _get_saved_paths(self):
        return {
            "dataset": self.output_dir / "dataset.csv",
            "train": self.output_dir / "train.csv",
            "validation": self.output_dir / "validation.csv",
            "test": self.output_dir / "test.csv",
            "info": self.output_dir / "split_info.json",
        }

    def _build_dataset_info(
        self,
        dataframe,
        train,
        validation,
        test,
        paths,
    ):
        measurement_columns = [
            column
            for column in dataframe.columns
            if column.startswith("measurement__")
        ]

        total_classes = self._get_class_counts(dataframe)
        train_classes = self._get_class_counts(train)
        validation_classes = self._get_class_counts(validation)
        test_classes = self._get_class_counts(test)

        return {
            "dataset_id": self.dataset_id,

            "total": len(dataframe),
            "train": len(train),
            "validation": len(validation),
            "test": len(test),

            "experiments": int(
                dataframe["experiment_id"].nunique()
            ),
            "train_experiments": int(
                train["experiment_id"].nunique()
            ),
            "validation_experiments": int(
                validation["experiment_id"].nunique()
            ),
            "test_experiments": int(
                test["experiment_id"].nunique()
            ),

            "products": int(
                dataframe["product_id"].nunique()
            ),

            "features": len(measurement_columns) + 1,
            "measurement_features": measurement_columns,

            "process_features": [],

            "good": total_classes["good"],
            "defect": total_classes["defect"],

            "train_good": train_classes["good"],
            "train_defect": train_classes["defect"],

            "validation_good": validation_classes["good"],
            "validation_defect": validation_classes["defect"],

            "test_good": test_classes["good"],
            "test_defect": test_classes["defect"],

            "paths": {
                key: str(value)
                for key, value in paths.items()
            },

            "dataframe": dataframe,
            "train_dataframe": train,
            "validation_dataframe": validation,
            "test_dataframe": test,
        }

    # ---------------------------------------------------------
    # ПРОВЕРКА СОХРАНЁННЫХ ДАННЫХ
    # ---------------------------------------------------------

    @staticmethod
    def _validate_dataframe(
        dataframe,
        name,
        require_both_classes=False,
    ):
        if dataframe.empty:
            raise ValueError(
                f"Файл {name}.csv содержит пустой датасет."
            )

        required_columns = {
            "experiment_id",
            "product_id",
            "target",
        }

        missing_columns = (
            required_columns - set(dataframe.columns)
        )

        if missing_columns:
            raise ValueError(
                f"В файле {name}.csv отсутствуют обязательные "
                f"колонки: {', '.join(sorted(missing_columns))}."
            )

        dataframe["experiment_id"] = (
            dataframe["experiment_id"]
            .map(DatasetBuilder._normalize_identifier)
        )

        dataframe["product_id"] = (
            dataframe["product_id"]
            .map(DatasetBuilder._normalize_identifier)
        )

        if dataframe[
            ["experiment_id", "product_id"]
        ].isnull().any().any():
            raise ValueError(
                f"В файле {name}.csv обнаружены пустые идентификаторы."
            )

        numeric_target = pd.to_numeric(
            dataframe["target"],
            errors="raise",
        )

        if not numeric_target.isin([0, 1]).all():
            raise ValueError(
                f"В файле {name}.csv обнаружены недопустимые "
                "значения target. Допустимы только 0 и 1."
            )

        dataframe["target"] = numeric_target.astype(int)

        measurement_columns = [
            column
            for column in dataframe.columns
            if column.startswith("measurement__")
        ]

        if not measurement_columns:
            raise ValueError(
                f"В файле {name}.csv отсутствуют признаки measurement__*."
            )

        for column in measurement_columns:

            original_values = dataframe[column]

            numeric_values = pd.to_numeric(
                original_values,
                errors="coerce",
            )

            # Проверяем, что непустые исходные значения
            # действительно удалось преобразовать в числа.
            invalid_values = (
                original_values.notna()
                & numeric_values.isna()
            )

            if invalid_values.any():
                raise ValueError(
                    f"В файле {name}.csv признак {column} "
                    "содержит нечисловые значения."
                )

            # NaN допускаются: разные номенклатуры могут
            # иметь разные наборы измерительных параметров.
            finite_values = numeric_values.dropna()

            if not finite_values.map(
                lambda value: math.isfinite(float(value))
            ).all():
                raise ValueError(
                    f"В файле {name}.csv признак {column} "
                    "содержит бесконечные значения."
                )

            dataframe[column] = numeric_values.astype(float)

        if require_both_classes:
            if set(dataframe["target"].unique()) != {0, 1}:
                raise ValueError(
                    f"В выборке {name} должны присутствовать "
                    "оба класса: GOOD и DEFECT."
                )

    # ---------------------------------------------------------
    # ЗАГРУЗКА СОХРАНЁННОГО ДАТАСЕТА
    # ---------------------------------------------------------

    def load_saved_dataset(self):
        """
        Загружает ранее сформированный датасет из CSV.

        Повторное формирование датасета и обращение к базе
        измерений не требуются.
        """

        paths = self._get_saved_paths()

        missing_files = [
            str(path)
            for path in paths.values()
            if not path.is_file()
        ]

        if missing_files:
            print(
                "\nСохранённый датасет не найден "
                "или сохранён не полностью."
            )

            for path in missing_files:
                print(f"Отсутствует файл: {path}")

            return None

        try:
            with open(
                paths["info"],
                "r",
                encoding="utf-8",
            ) as file:
                info = json.load(file)

            if not isinstance(info, dict):
                raise ValueError(
                    "Файл split_info.json имеет некорректную структуру."
                )

            dataframe = pd.read_csv(
                paths["dataset"],
                encoding="utf-8-sig",
            )

            train = pd.read_csv(
                paths["train"],
                encoding="utf-8-sig",
            )

            validation = pd.read_csv(
                paths["validation"],
                encoding="utf-8-sig",
            )

            test = pd.read_csv(
                paths["test"],
                encoding="utf-8-sig",
            )

            dataframes = {
                "dataset": dataframe,
                "train": train,
                "validation": validation,
                "test": test,
            }

            for name, current_dataframe in dataframes.items():
                self._validate_dataframe(
                    current_dataframe,
                    name,
                    require_both_classes=(
                        name in ("dataset", "train", "validation")
                    ),
                )

            expected_columns = set(dataframe.columns)

            for name, current_dataframe in (
                ("train", train),
                ("validation", validation),
                ("test", test),
            ):
                if set(current_dataframe.columns) != expected_columns:
                    raise ValueError(
                        f"Набор колонок в {name}.csv "
                        "не совпадает с dataset.csv."
                    )

            train_experiments = set(
                train["experiment_id"].unique()
            )

            validation_experiments = set(
                validation["experiment_id"].unique()
            )

            test_experiments = set(
                test["experiment_id"].unique()
            )

            if train_experiments & validation_experiments:
                raise ValueError(
                    "Обнаружено пересечение experiment_id "
                    "между Train и Validation."
                )

            if train_experiments & test_experiments:
                raise ValueError(
                    "Обнаружено пересечение experiment_id "
                    "между Train и Test."
                )

            if validation_experiments & test_experiments:
                raise ValueError(
                    "Обнаружено пересечение experiment_id "
                    "между Validation и Test."
                )

            all_experiments = set(
                dataframe["experiment_id"].unique()
            )

            combined_experiments = (
                train_experiments
                | validation_experiments
                | test_experiments
            )

            if combined_experiments != all_experiments:
                raise ValueError(
                    "Состав experiment_id в выборках "
                    "не соответствует полному датасету."
                )

            if (
                len(train)
                + len(validation)
                + len(test)
                != len(dataframe)
            ):
                raise ValueError(
                    "Количество записей в выборках "
                    "не соответствует полному датасету."
                )

            combined = pd.concat(
                [train, validation, test],
                ignore_index=True,
            )

            comparison_columns = list(dataframe.columns)

            original_sorted = (
                dataframe[comparison_columns]
                .sort_values(
                    by=comparison_columns,
                    kind="mergesort",
                    na_position="last",
                )
                .reset_index(drop=True)
            )

            combined_sorted = (
                combined[comparison_columns]
                .sort_values(
                    by=comparison_columns,
                    kind="mergesort",
                    na_position="last",
                )
                .reset_index(drop=True)
            )

            try:
                pd.testing.assert_frame_equal(
                    original_sorted,
                    combined_sorted,
                    check_dtype=False,
                    check_exact=False,
                )

            except AssertionError as error:
                raise ValueError(
                    "Содержимое выборок не соответствует "
                    "полному датасету."
                ) from error

            saved_dataset_id = info.get("dataset_id")

            if saved_dataset_id is not None:
                saved_dataset_id = str(saved_dataset_id).strip()

                if not saved_dataset_id:
                    saved_dataset_id = None

            self.dataset_id = saved_dataset_id

            self.dataset = dataframe
            self.train_dataset = train
            self.validation_dataset = validation
            self.test_dataset = test

            dataset_info = self._build_dataset_info(
                dataframe,
                train,
                validation,
                test,
                paths,
            )

            print(
                "\n======= ЗАГРУЖЕН СОХРАНЁННЫЙ ДАТАСЕТ ======="
            )

            print(
                f"Dataset ID: {self.dataset_id or 'отсутствует'}"
            )

            print(f"Всего записей: {len(dataframe)}")
            print(f"Train: {len(train)}")
            print(f"Validation: {len(validation)}")
            print(f"Test: {len(test)}")

            print(
                f"Экспериментов: "
                f"{dataframe['experiment_id'].nunique()}"
            )

            print(
                f"Изделий: {dataframe['product_id'].nunique()}"
            )

            return dataset_info

        except (
            OSError,
            json.JSONDecodeError,
            ValueError,
            TypeError,
            KeyError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as error:

            print(
                "\nНе удалось загрузить сохранённый датасет:"
            )
            print(str(error))

            self.dataset = None
            self.train_dataset = None
            self.validation_dataset = None
            self.test_dataset = None
            self.dataset_id = None

            return None

    # ---------------------------------------------------------
    # ФОРМИРОВАНИЕ ДАТАСЕТА
    # ---------------------------------------------------------

    def prepare_dataset(self, records):
        """Формирует строки датасета из измерений готовых изделий."""

        rows = []

        counters = {
            "total": 0,
            "invalid_records": 0,
            "unknown": 0,
            "without_experiment_id": 0,
            "without_product_id": 0,
            "without_measurements": 0,
            "simulated_defects": 0,
            "accepted": 0,
        }

        for record in records:
            counters["total"] += 1

            if not isinstance(record, dict):
                counters["invalid_records"] += 1
                continue

            nested_result = self._parse_json(
                record.get("result")
            )

            status = (
                record.get("status")
                or nested_result.get("status")
                or "UNKNOWN"
            )

            status = str(status).strip().upper()

            if status not in ("GOOD", "DEFECT"):
                counters["unknown"] += 1
                continue

            # -------------------------------------------------
            # ИСКЛЮЧЕНИЕ ИСКУССТВЕННЫХ ДЕФЕКТОВ
            # -------------------------------------------------

            top_level_simulated = self._to_bool(
                record.get("simulated_defect", False)
            )

            nested_simulated = self._to_bool(
                nested_result.get("simulated_defect", False)
            )

            injected_defects = (
                record.get("injected_defects")
                or nested_result.get("injected_defects")
            )

            simulated_parameters = (
                record.get("simulated_defective_parameters")
                or nested_result.get(
                    "simulated_defective_parameters"
                )
            )

            has_injected_defects = self._has_payload(
                injected_defects
            )

            has_simulated_parameters = self._has_payload(
                simulated_parameters
            )

            if (
                top_level_simulated
                or nested_simulated
                or has_injected_defects
                or has_simulated_parameters
            ):
                counters["simulated_defects"] += 1
                continue

            # -------------------------------------------------
            # ИДЕНТИФИКАТОРЫ
            # -------------------------------------------------

            experiment_id = self._normalize_identifier(
                record.get("experiment_id")
            )

            if experiment_id is None:
                experiment_id = self._normalize_identifier(
                    nested_result.get("experiment_id")
                )

            if experiment_id is None:
                counters["without_experiment_id"] += 1
                continue

            product_id = record.get("product_id")

            if product_id is None:
                product_id = nested_result.get("product_id")

            product_id = self._normalize_identifier(product_id)

            if product_id is None:
                counters["without_product_id"] += 1
                continue

            # -------------------------------------------------
            # ИЗМЕРЕНИЯ
            # -------------------------------------------------

            measurements = record.get("measurements")

            if (
                not isinstance(measurements, dict)
                or not measurements
            ):
                measurements = nested_result.get(
                    "measurements",
                    {},
                )

            measurements = self._parse_json(measurements)

            measurement_features = (
                self._get_numeric_measurements(measurements)
            )

            if not measurement_features:
                counters["without_measurements"] += 1
                continue

            # -------------------------------------------------
            # ДОПОЛНИТЕЛЬНЫЕ ДАННЫЕ
            # -------------------------------------------------

            product_name = (
                nested_result.get("product_name")
                or record.get("product_name")
                or product_id
            )

            run_id = self._normalize_identifier(
                record.get("run_id")
            )

            if run_id is None:
                run_id = self._normalize_identifier(
                    nested_result.get("run_id")
                )

            item_id = (
                record.get("item_id")
                or nested_result.get("item_id")
                or ""
            )

            row = {
                "experiment_id": experiment_id,
                "run_id": run_id or "",
                "item_id": str(item_id),
                "product_id": product_id,
                "product_name": str(product_name),
            }

            row.update(measurement_features)

            row["target"] = (
                0 if status == "GOOD" else 1
            )

            rows.append(row)
            counters["accepted"] += 1

        # -----------------------------------------------------
        # СТАТИСТИКА ФИЛЬТРАЦИИ
        # -----------------------------------------------------

        print("\n======= ФИЛЬТРАЦИЯ ЗАПИСЕЙ =======")

        print(f"Всего записей: {counters['total']}")
        print(f"Принято записей: {counters['accepted']}")
        print(f"Некорректных записей: {counters['invalid_records']}")
        print(f"UNKNOWN: {counters['unknown']}")

        print(
            f"Без experiment_id: "
            f"{counters['without_experiment_id']}"
        )

        print(
            f"Без product_id: "
            f"{counters['without_product_id']}"
        )

        print(
            f"Без числовых измерений: "
            f"{counters['without_measurements']}"
        )

        print(
            f"С искусственными дефектами: "
            f"{counters['simulated_defects']}"
        )

        if not rows:
            raise ValueError(
                "Не удалось сформировать датасет. "
                "Не найдены записи GOOD/DEFECT с числовыми "
                "измерениями и без искусственно внесённых дефектов."
            )

        dataframe = pd.DataFrame(rows)

        measurement_columns = [
            column
            for column in dataframe.columns
            if column.startswith("measurement__")
        ]

        if not measurement_columns:
            raise ValueError(
                "В датасете отсутствуют признаки measurement__*."
            )

        dataframe = dataframe.dropna(
            subset=measurement_columns,
            how="all",
        ).copy()

        if dataframe.empty:
            raise ValueError(
                "После проверки числовых измерений "
                "датасет оказался пустым."
            )

        # Проверяем конечность всех числовых измерений.
        for column in measurement_columns:

            numeric_values = pd.to_numeric(
                dataframe[column],
                errors="coerce",
            )

            valid_values = numeric_values.dropna()

            if not valid_values.map(
                lambda value: math.isfinite(float(value))
            ).all():
                raise ValueError(
                    f"Признак {column} содержит бесконечные значения."
                )

            dataframe[column] = numeric_values

        if dataframe["target"].nunique() < 2:
            raise ValueError(
                "В датасете присутствует только один класс."
            )

        # product_id хранится как строковый категориальный
        # идентификатор, а не как количественная величина.
        dataframe["product_id"] = (
            dataframe["product_id"].astype(str)
        )

        print("\n======= СОСТАВ ПРИЗНАКОВ ИЗМЕРЕНИЙ =======")

        for column in measurement_columns:
            print(column)

        print(
            f"\nВсего признаков измерений: "
            f"{len(measurement_columns)}"
        )

        print(
            f"Всего признаков модели: "
            f"{len(measurement_columns) + 1}"
        )

        return dataframe

    # ---------------------------------------------------------
    # СТАТИСТИКА
    # ---------------------------------------------------------

    @staticmethod
    def _get_product_statistics(dataframe):
        result = {}

        for product_id, group in dataframe.groupby("product_id"):

            result[str(product_id)] = {
                "experiments": int(
                    group["experiment_id"].nunique()
                ),
                "records": int(len(group)),
                "good": int(
                    (group["target"] == 0).sum()
                ),
                "defect": int(
                    (group["target"] == 1).sum()
                ),
            }

        return result

    @staticmethod
    def _get_experiment_statistics(dataframe):
        """
        Формирует статистику глобально по experiment_id.

        Один эксперимент может включать несколько изделий.
        Поэтому группировка по product_id здесь не используется.
        """

        result = []

        for experiment_id, group in dataframe.groupby(
            "experiment_id",
            sort=False,
        ):
            products = {}

            for product_id, product_group in group.groupby(
                "product_id"
            ):
                products[str(product_id)] = {
                    "records": int(len(product_group)),
                    "good": int(
                        (product_group["target"] == 0).sum()
                    ),
                    "defect": int(
                        (product_group["target"] == 1).sum()
                    ),
                }

            result.append({
                "experiment_id": str(experiment_id),
                "records": int(len(group)),
                "good": int(
                    (group["target"] == 0).sum()
                ),
                "defect": int(
                    (group["target"] == 1).sum()
                ),
                "products": products,
            })

        return result

    # ---------------------------------------------------------
    # ГЕНЕРАЦИЯ КАНДИДАТА РАЗДЕЛЕНИЯ
    # ---------------------------------------------------------

    def _generate_candidate_assignment(
        self,
        experiment_statistics,
        rng,
    ):
        """
        Распределяет целые эксперименты между тремя выборками.

        Эксперимент рассматривается как единая группа,
        независимо от количества номенклатур внутри него.
        """

        names = ("train", "validation", "test")

        assignment = {
            name: set()
            for name in names
        }

        groups = [
            dict(group)
            for group in experiment_statistics
        ]

        rng.shuffle(groups)

        groups.sort(
            key=lambda group: (
                group["records"],
                group["defect"],
                rng.random(),
            ),
            reverse=True,
        )

        total_records = sum(
            group["records"]
            for group in groups
        )

        total_good = sum(
            group["good"]
            for group in groups
        )

        total_defect = sum(
            group["defect"]
            for group in groups
        )

        ratios = {
            "train": (
                1.0
                - self.validation_size
                - self.test_size
            ),
            "validation": self.validation_size,
            "test": self.test_size,
        }

        targets = {
            name: {
                "records": total_records * ratios[name],
                "good": total_good * ratios[name],
                "defect": total_defect * ratios[name],
            }
            for name in names
        }

        current = {
            name: {
                "records": 0,
                "good": 0,
                "defect": 0,
            }
            for name in names
        }

        def calculate_cost(projected):
            score = 0.0

            scales = {
                "records": max(total_records, 1),
                "good": max(total_good, 1),
                "defect": max(total_defect, 1),
            }

            weights = {
                "records": 1.0,
                "good": 1.0,
                "defect": 2.5,
            }

            for name in names:
                for metric in scales:

                    difference = (
                        projected[name][metric]
                        - targets[name][metric]
                    ) / scales[metric]

                    score += (
                        weights[metric]
                        * difference ** 2
                    )

            return score

        for index, group in enumerate(groups):

            remaining = len(groups) - index

            empty_bins = [
                name
                for name in names
                if not assignment[name]
            ]

            if remaining == len(empty_bins):
                destinations = empty_bins
            else:
                destinations = list(names)

            best_destination = None
            best_cost = float("inf")

            for destination in destinations:

                projected = {
                    name: dict(current[name])
                    for name in names
                }

                projected[destination]["records"] += (
                    group["records"]
                )

                projected[destination]["good"] += (
                    group["good"]
                )

                projected[destination]["defect"] += (
                    group["defect"]
                )

                cost = calculate_cost(projected)

                # Небольшой случайный компонент позволяет
                # получать разные варианты распределения.
                cost += rng.random() * 0.0001

                if cost < best_cost:
                    best_cost = cost
                    best_destination = destination

            assignment[best_destination].add(
                group["experiment_id"]
            )

            current[best_destination]["records"] += (
                group["records"]
            )

            current[best_destination]["good"] += (
                group["good"]
            )

            current[best_destination]["defect"] += (
                group["defect"]
            )

        return assignment

    # ---------------------------------------------------------
    # ОЦЕНКА РАЗДЕЛЕНИЯ
    # ---------------------------------------------------------

    def _evaluate_three_way_split(
        self,
        dataframe,
        train,
        validation,
        test,
    ):
        """
        Оценивает качество разделения.

        Учитываются:
        - размеры выборок;
        - баланс классов;
        - распределение номенклатур;
        - распределение классов внутри номенклатур;
        - количество независимых экспериментов;
        - представленность номенклатур в выборках.

        Чем меньше итоговая оценка, тем лучше разделение.
        """

        subsets = {
            "train": train,
            "validation": validation,
            "test": test,
        }

        if any(subset.empty for subset in subsets.values()):
            return float("inf")

        ratios = {
            "train": (
                1.0
                - self.validation_size
                - self.test_size
            ),
            "validation": self.validation_size,
            "test": self.test_size,
        }

        score = 0.0

        total_records = len(dataframe)

        total_good = int(
            (dataframe["target"] == 0).sum()
        )

        total_defect = int(
            (dataframe["target"] == 1).sum()
        )

        total_experiments = int(
            dataframe["experiment_id"].nunique()
        )

        # -----------------------------------------------------
        # 1. ОБЩИЙ РАЗМЕР ВЫБОРОК
        # -----------------------------------------------------

        for name, subset in subsets.items():

            actual = len(subset) / total_records
            expected = ratios[name]

            score += 100 * (actual - expected) ** 2

        # -----------------------------------------------------
        # 2. БАЛАНС КЛАССОВ
        # -----------------------------------------------------

        for name, subset in subsets.items():

            for class_value, total_class in (
                (0, total_good),
                (1, total_defect),
            ):

                if total_class == 0:
                    continue

                actual = int(
                    (subset["target"] == class_value).sum()
                )

                expected = total_class * ratios[name]

                difference = (
                    actual - expected
                ) / total_class

                weight = (
                    3.0
                    if class_value == 1
                    else 1.0
                )

                score += (
                    weight
                    * 100
                    * difference ** 2
                )

        # -----------------------------------------------------
        # 3. РАСПРЕДЕЛЕНИЕ КОЛИЧЕСТВА ЭКСПЕРИМЕНТОВ
        # -----------------------------------------------------

        for name, subset in subsets.items():

            actual_experiments = int(
                subset["experiment_id"].nunique()
            )

            expected_experiments = (
                total_experiments * ratios[name]
            )

            difference = (
                actual_experiments - expected_experiments
            ) / max(total_experiments, 1)

            # Вес ниже, чем у количества записей:
            # эксперименты могут существенно различаться по размеру.
            score += 20 * difference ** 2

        # -----------------------------------------------------
        # 4. ПРЕДСТАВЛЕННОСТЬ НОМЕНКЛАТУР
        # -----------------------------------------------------

        for product_id, original in dataframe.groupby(
            "product_id"
        ):
            original_records = len(original)

            original_good = int(
                (original["target"] == 0).sum()
            )

            original_defect = int(
                (original["target"] == 1).sum()
            )

            original_experiments = int(
                original["experiment_id"].nunique()
            )

            for name, subset in subsets.items():

                part = subset[
                    subset["product_id"] == product_id
                ]

                if part.empty:

                    # Если номенклатура присутствует минимум
                    # в трёх независимых экспериментах, её
                    # отсутствие в одной из выборок нежелательно.
                    if original_experiments >= 3:
                        score += 250

                    # Если независимых экспериментов меньше трёх,
                    # полное покрытие всех выборок невозможно.
                    else:
                        score += 20

                    continue

                actual_records = len(part)

                expected_records = (
                    original_records * ratios[name]
                )

                record_difference = (
                    actual_records - expected_records
                ) / max(original_records, 1)

                score += (
                    100
                    * record_difference ** 2
                )

                if original_good > 0:

                    actual_good = int(
                        (part["target"] == 0).sum()
                    )

                    expected_good = (
                        original_good * ratios[name]
                    )

                    difference = (
                        actual_good - expected_good
                    ) / original_good

                    score += 30 * difference ** 2

                if original_defect > 0:

                    actual_defect = int(
                        (part["target"] == 1).sum()
                    )

                    expected_defect = (
                        original_defect * ratios[name]
                    )

                    difference = (
                        actual_defect - expected_defect
                    ) / original_defect

                    score += 60 * difference ** 2

        # -----------------------------------------------------
        # 5. НАЛИЧИЕ КЛАССОВ
        # -----------------------------------------------------

        for name, subset in subsets.items():

            if subset["target"].nunique() == 2:
                continue

            if name == "train":
                score += 1000

            elif name == "validation":
                score += 1000

            # Test допускает наличие только одного класса.

        return float(score)

    # ---------------------------------------------------------
    # РАЗДЕЛЕНИЕ ДАТАСЕТА
    # ---------------------------------------------------------

    def split_dataset(self, dataframe):
        if dataframe.empty:
            raise ValueError(
                "Нельзя разделить пустой датасет."
            )

        dataframe = dataframe.copy()

        dataframe["experiment_id"] = (
            dataframe["experiment_id"]
            .map(self._normalize_identifier)
        )

        dataframe["product_id"] = (
            dataframe["product_id"]
            .map(self._normalize_identifier)
        )

        if dataframe[
            ["experiment_id", "product_id"]
        ].isnull().any().any():
            raise ValueError(
                "Для группового разделения все записи должны "
                "содержать experiment_id и product_id."
            )

        numeric_target = pd.to_numeric(
            dataframe["target"],
            errors="raise",
        )

        if not numeric_target.isin([0, 1]).all():
            raise ValueError(
                "target должен содержать только значения 0 и 1."
            )

        dataframe["target"] = numeric_target.astype(int)

        if dataframe["target"].nunique() != 2:
            raise ValueError(
                "Для формирования датасета необходимы оба класса."
            )

        experiment_statistics = (
            self._get_experiment_statistics(dataframe)
        )

        print(
            "\n======= ДЕТАЛЬНАЯ СТАТИСТИКА ЭКСПЕРИМЕНТОВ ======="
        )

        for group in experiment_statistics:

            print(
                f"\nЭксперимент: {group['experiment_id']}"
            )

            print(
                f"Записей: {group['records']}, "
                f"GOOD: {group['good']}, "
                f"DEFECT: {group['defect']}"
            )

            print("Номенклатуры:")

            for product_id, stats in group["products"].items():

                print(
                    f"  Изделие {product_id}: "
                    f"{stats['records']} записей, "
                    f"GOOD {stats['good']}, "
                    f"DEFECT {stats['defect']}"
                )

        total_experiments = len(experiment_statistics)

        print(
            "\n======= ОБЩАЯ СТАТИСТИКА ======="
        )

        print(
            f"Независимых экспериментов: "
            f"{total_experiments}"
        )

        print(
            f"Записей: {len(dataframe)}"
        )

        print(
            f"Номенклатур: "
            f"{dataframe['product_id'].nunique()}"
        )

        if total_experiments < 3:
            raise ValueError(
                "Для разделения на Train, Validation и Test "
                "необходимо минимум три независимых experiment_id. "
                "Нельзя разделять один эксперимент между выборками."
            )

        rng = random.Random(self.random_state)

        all_experiments = set(
            dataframe["experiment_id"].unique()
        )

        # Сколько независимых экспериментов содержит каждая номенклатура.
        product_experiment_counts = (
            dataframe.groupby("product_id")["experiment_id"]
            .nunique()
            .to_dict()
        )

        print(
            "\n======= ДОСТУПНОСТЬ НОМЕНКЛАТУР ======="
        )

        for product_id, count in sorted(
            product_experiment_counts.items(),
            key=lambda item: str(item[0]),
        ):
            if count >= 3:
                status = (
                    "может быть представлена во всех трёх выборках"
                )
            else:
                status = (
                    "недостаточно независимых экспериментов "
                    "для полного покрытия"
                )

            print(
                f"Изделие {product_id}: "
                f"{count} экспериментов — {status}"
            )

        def build_subsets(assignment):
            masks = {
                name: dataframe["experiment_id"].isin(ids)
                for name, ids in assignment.items()
            }

            return {
                name: dataframe[mask].copy()
                for name, mask in masks.items()
            }

        def validate_assignment(assignment):
            names = (
                "train",
                "validation",
                "test",
            )

            if any(
                not assignment[name]
                for name in names
            ):
                return False

            combined = (
                assignment["train"]
                | assignment["validation"]
                | assignment["test"]
            )

            if combined != all_experiments:
                return False

            if (
                assignment["train"]
                & assignment["validation"]
            ):
                return False

            if (
                assignment["train"]
                & assignment["test"]
            ):
                return False

            if (
                assignment["validation"]
                & assignment["test"]
            ):
                return False

            subsets = build_subsets(assignment)

            if any(
                subset.empty
                for subset in subsets.values()
            ):
                return False

            # Train и Validation обязательно содержат оба класса.
            # Test может содержать только один класс.
            if subsets["train"]["target"].nunique() < 2:
                return False

            if subsets["validation"]["target"].nunique() < 2:
                return False

            return True

        def calculate_score(assignment):
            subsets = build_subsets(assignment)

            return self._evaluate_three_way_split(
                dataframe,
                subsets["train"],
                subsets["validation"],
                subsets["test"],
            )

        # -----------------------------------------------------
        # ПОИСК ЛУЧШЕГО РАЗДЕЛЕНИЯ
        # -----------------------------------------------------

        best_assignment = None
        best_score = float("inf")

        print(
            "\n======= ПОИСК РАЗДЕЛЕНИЯ ======="
        )

        valid_candidates = 0

        for candidate_number in range(
            self.split_candidates
        ):
            assignment = self._generate_candidate_assignment(
                experiment_statistics,
                rng,
            )

            if not validate_assignment(assignment):
                continue

            valid_candidates += 1

            score = calculate_score(assignment)

            if score < best_score:
                best_score = score

                best_assignment = {
                    name: set(ids)
                    for name, ids in assignment.items()
                }

        if best_assignment is None:
            raise ValueError(
                "Не удалось сформировать корректное разделение. "
                "Проверь количество независимых экспериментов "
                "и распределение GOOD/DEFECT между ними. "
                "Train и Validation должны содержать оба класса."
            )

        print(
            f"Проверено вариантов: {self.split_candidates}"
        )

        print(
            f"Допустимых вариантов: {valid_candidates}"
        )

        print(
            f"Лучшая оценка разделения: {best_score:.4f}"
        )

        # -----------------------------------------------------
        # ФОРМИРОВАНИЕ ВЫБОРОК
        # -----------------------------------------------------

        if not validate_assignment(best_assignment):
            raise RuntimeError(
                "Нарушены ограничения группового разделения."
            )

        subsets = build_subsets(best_assignment)

        train = subsets["train"]
        validation = subsets["validation"]
        test = subsets["test"]

        group_sets = [
            set(train["experiment_id"].unique()),
            set(validation["experiment_id"].unique()),
            set(test["experiment_id"].unique()),
        ]

        if (
            group_sets[0] & group_sets[1]
            or group_sets[0] & group_sets[2]
            or group_sets[1] & group_sets[2]
        ):
            raise RuntimeError(
                "Обнаружена утечка experiment_id между выборками."
            )

        if (
            group_sets[0]
            | group_sets[1]
            | group_sets[2]
        ) != all_experiments:
            raise RuntimeError(
                "Не все эксперименты включены в выборки."
            )

        # -----------------------------------------------------
        # ПРОВЕРКА ПРЕДСТАВЛЕННОСТИ НОМЕНКЛАТУР
        # -----------------------------------------------------

        print(
            "\n======= ПРОВЕРКА ПРЕДСТАВЛЕННОСТИ НОМЕНКЛАТУР ======="
        )

        for product_id, experiment_count in sorted(
            product_experiment_counts.items(),
            key=lambda item: str(item[0]),
        ):
            product_presence = {}

            for name, subset in (
                ("Train", train),
                ("Validation", validation),
                ("Test", test),
            ):
                product_presence[name] = bool(
                    (
                        subset["product_id"] == product_id
                    ).any()
                )

            missing = [
                name
                for name, present in product_presence.items()
                if not present
            ]

            if not missing:
                print(
                    f"Изделие {product_id}: "
                    "представлено во всех выборках."
                )

            elif experiment_count >= 3:
                print(
                    f"ВНИМАНИЕ: изделие {product_id} "
                    f"отсутствует в выборках: {', '.join(missing)}."
                )

            else:
                print(
                    f"Изделие {product_id}: "
                    f"полное покрытие невозможно гарантировать "
                    f"({experiment_count} независимых эксперимента)."
                )

        # -----------------------------------------------------
        # РЕЗУЛЬТАТ
        # -----------------------------------------------------

        print(
            "\n======= РЕЗУЛЬТАТ РАЗДЕЛЕНИЯ ======="
        )

        total_records = len(dataframe)

        for name, subset in (
            ("Train", train),
            ("Validation", validation),
            ("Test", test),
        ):
            percentage = (
                len(subset) / total_records * 100
            )

            print(
                f"\n{name}: "
                f"{len(subset)} записей "
                f"({percentage:.2f}%), "
                f"{subset['experiment_id'].nunique()} экспериментов, "
                f"GOOD {(subset['target'] == 0).sum()}, "
                f"DEFECT {(subset['target'] == 1).sum()}"
            )

            print(
                pd.crosstab(
                    subset["product_id"],
                    subset["target"],
                ).rename(
                    columns={
                        0: "GOOD",
                        1: "DEFECT",
                    }
                )
            )

        print(
            f"\nИтоговая оценка разделения: "
            f"{best_score:.4f}"
        )

        return train, validation, test

    # ---------------------------------------------------------
    # СОХРАНЕНИЕ ДАТАСЕТА
    # ---------------------------------------------------------

    def save_dataset(
        self,
        dataframe,
        train,
        validation,
        test,
    ):
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        paths = self._get_saved_paths()

        self.dataset_id = str(uuid4())

        for key, subset in (
            ("dataset", dataframe),
            ("train", train),
            ("validation", validation),
            ("test", test),
        ):
            subset.to_csv(
                paths[key],
                index=False,
                encoding="utf-8-sig",
            )

        measurement_columns = [
            column
            for column in dataframe.columns
            if column.startswith("measurement__")
        ]

        info = {
            "dataset_id": self.dataset_id,

            "dataset_type": (
                "predictive_finished_product_measurements"
            ),

            "prediction_description": (
                "Классификация качества готового изделия "
                "по числовым измерениям его характеристик"
            ),

            "total_records": len(dataframe),
            "train_records": len(train),
            "validation_records": len(validation),
            "test_records": len(test),

            "total_experiments": int(
                dataframe["experiment_id"].nunique()
            ),

            "train_experiments": sorted(
                train["experiment_id"].unique().tolist()
            ),

            "validation_experiments": sorted(
                validation["experiment_id"].unique().tolist()
            ),

            "test_experiments": sorted(
                test["experiment_id"].unique().tolist()
            ),

            "product_statistics": (
                self._get_product_statistics(dataframe)
            ),

            "measurement_features": measurement_columns,

            "feature_columns": (
                ["product_id"] + measurement_columns
            ),

            "excluded_features": [
                "process_parameters",
                "simulated_defect",
                "simulated_defective_parameters",
                "injected_defects",
                "experiment_id",
                "run_id",
                "item_id",
                "product_name",
            ],

            "target_column": "target",

            "target_classes": {
                "GOOD": 0,
                "DEFECT": 1,
            },

            "class_distribution": {
                str(key): int(value)
                for key, value in (
                    dataframe["target"]
                    .value_counts()
                    .sort_index()
                    .items()
                )
            },

            "validation_size": self.validation_size,
            "test_size": self.test_size,

            "random_state": self.random_state,
            "split_candidates": self.split_candidates,

            "split_method": (
                "Global group split by experiment_id. "
                "All products belonging to the same experiment "
                "remain in one subset. Candidate assignments "
                "are evaluated using record counts, class balance, "
                "product representation and experiment counts."
            ),

            "test_allows_single_class": True,
        }

        with open(
            paths["info"],
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                info,
                file,
                ensure_ascii=False,
                indent=4,
            )

        return {
            key: str(value)
            for key, value in paths.items()
        }

    # ---------------------------------------------------------
    # ПОЛНЫЙ ЦИКЛ
    # ---------------------------------------------------------

    def build_dataset(self, records=None):
        if records is None:
            records = self.load_records()

        if not records:
            raise ValueError(
                "В базе данных пока нет записей контроля."
            )

        dataframe = self.prepare_dataset(records)

        train, validation, test = self.split_dataset(
            dataframe
        )

        paths = self.save_dataset(
            dataframe,
            train,
            validation,
            test,
        )

        self.dataset = dataframe
        self.train_dataset = train
        self.validation_dataset = validation
        self.test_dataset = test

        return self._build_dataset_info(
            dataframe,
            train,
            validation,
            test,
            paths,
        )