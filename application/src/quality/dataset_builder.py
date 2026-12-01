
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
    - measurement__* (числовые измерения готового изделия).

    Разделение выполняется по experiment_id.
    Эксперименты не разделяются между выборками.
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
            raise ValueError("test_size должен находиться между 0 и 1.")

        if not 0 < self.validation_size < 1:
            raise ValueError(
                "validation_size должен находиться между 0 и 1."
            )

        if self.test_size + self.validation_size >= 1:
            raise ValueError(
                "Сумма validation_size и test_size должна быть меньше 1."
            )

        if self.split_candidates < 1:
            raise ValueError("split_candidates должен быть больше 0.")

        self.dataset = None
        self.train_dataset = None
        self.validation_dataset = None
        self.test_dataset = None

        # Идентификатор конкретной версии датасета.
        self.dataset_id = None

    # ---------------------------------------------------------
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
    # ---------------------------------------------------------

    @staticmethod
    def _parse_json(value):
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
                return parsed if isinstance(parsed, dict) else {}
            except (json.JSONDecodeError, TypeError):
                return {}

        if isinstance(value, dict):
            return value

        return {}

    @staticmethod
    def _to_float(value):
        if value is None or isinstance(value, bool):
            return None

        try:
            number = float(str(value).strip().replace(",", "."))

            if math.isfinite(number):
                return number

        except (ValueError, TypeError):
            pass

        return None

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

    def load_records(self):
        records = self.measurement_logger.get_all_records(
            limit=1000000
        )

        return records or []

    def _get_saved_paths(self):
        """Возвращает пути к сохранённым файлам датасета."""

        return {
            "dataset": self.output_dir / "dataset.csv",
            "train": self.output_dir / "train.csv",
            "validation": self.output_dir / "validation.csv",
            "test": self.output_dir / "test.csv",
            "info": self.output_dir / "split_info.json",
        }

    @staticmethod
    def _get_class_counts(dataframe):
        """Возвращает количество GOOD и DEFECT."""

        return {
            "good": int((dataframe["target"] == 0).sum()),
            "defect": int((dataframe["target"] == 1).sum()),
        }

    def _build_dataset_info(
        self,
        dataframe,
        train,
        validation,
        test,
        paths,
    ):
        """
        Формирует структуру dataset_info.

        Используется как при создании нового датасета,
        так и при загрузке ранее сохранённого.
        """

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

            # Сохраняем ключ для совместимости со старым кодом GUI.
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
    # ЗАГРУЗКА СОХРАНЁННОГО ДАТАСЕТА
    # ---------------------------------------------------------

    def load_saved_dataset(self):
        """
        Загружает ранее сформированный датасет из CSV.

        Повторное формирование датасета и обращение к базе
        измерений для этого не требуются.

        Если отсутствуют необходимые файлы или обнаружены
        ошибки целостности, возвращает None.
        """

        paths = self._get_saved_paths()

        # Все пять файлов должны существовать.
        missing_files = [
            str(path)
            for path in paths.values()
            if not path.is_file()
        ]

        if missing_files:
            print(
                "\nСохранённый датасет не найден или сохранён не полностью."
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

            required_columns = {
                "experiment_id",
                "product_id",
                "target",
            }

            # Проверка обязательных колонок и непустых выборок.
            for name, current_dataframe in dataframes.items():

                if current_dataframe.empty:
                    raise ValueError(
                        f"Файл {name}.csv содержит пустой датасет."
                    )

                missing_columns = (
                    required_columns
                    - set(current_dataframe.columns)
                )

                if missing_columns:
                    raise ValueError(
                        f"В файле {name}.csv отсутствуют обязательные "
                        f"колонки: {', '.join(sorted(missing_columns))}."
                    )

                if current_dataframe[
                    ["experiment_id", "product_id", "target"]
                ].isnull().any().any():
                    raise ValueError(
                        f"В файле {name}.csv обнаружены пропуски "
                        "в обязательных колонках."
                    )

                # Проверяем, что target содержит только 0 и 1.
                target_values = set(
                    pd.to_numeric(
                        current_dataframe["target"],
                        errors="raise",
                    ).unique().tolist()
                )

                if not target_values.issubset({0, 1}):
                    raise ValueError(
                        f"В файле {name}.csv обнаружены "
                        "недопустимые значения target."
                    )

                current_dataframe["target"] = (
                    pd.to_numeric(
                        current_dataframe["target"],
                        errors="raise",
                    ).astype(int)
                )

            # В полном датасете должны присутствовать оба класса.
            if set(dataframe["target"].unique()) != {0, 1}:
                raise ValueError(
                    "В сохранённом датасете должны присутствовать "
                    "оба класса: GOOD и DEFECT."
                )

            # Все три выборки должны содержать оба класса.
            for name, current_dataframe in (
                ("train", train),
                ("validation", validation),
                ("test", test),
            ):
                if set(current_dataframe["target"].unique()) != {0, 1}:
                    raise ValueError(
                        f"В выборке {name} отсутствует один из классов."
                    )

            # Проверка, что состав колонок выборок соответствует
            # полному датасету.
            expected_columns = set(dataframe.columns)

            for name, current_dataframe in (
                ("train", train),
                ("validation", validation),
                ("test", test),
            ):
                if set(current_dataframe.columns) != expected_columns:
                    raise ValueError(
                        f"Набор колонок в {name}.csv не совпадает "
                        "с dataset.csv."
                    )

            # Проверка отсутствия пересечения experiment_id.
            train_experiments = set(
                train["experiment_id"].astype(str).unique()
            )

            validation_experiments = set(
                validation["experiment_id"].astype(str).unique()
            )

            test_experiments = set(
                test["experiment_id"].astype(str).unique()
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

            # Все эксперименты полного датасета должны находиться
            # ровно в одной из трёх выборок.
            all_experiments = set(
                dataframe["experiment_id"].astype(str).unique()
            )

            combined_experiments = (
                train_experiments
                | validation_experiments
                | test_experiments
            )

            if combined_experiments != all_experiments:
                raise ValueError(
                    "Состав experiment_id в выборках не соответствует "
                    "полному датасету."
                )

            # Проверка, что строки выборок в сумме соответствуют
            # полному датасету.
            if len(train) + len(validation) + len(test) != len(dataframe):
                raise ValueError(
                    "Количество записей в выборках не соответствует "
                    "количеству записей полного датасета."
                )

            # Проверяем, что данные выборок действительно содержатся
            # в полном датасете.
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

            # Для старых датасетов без dataset_id оставляем None.
            # Это не позволит ошибочно связать их с результатами
            # обучения, созданными для другой версии датасета.
            saved_dataset_id = info.get("dataset_id")

            if saved_dataset_id is not None:
                saved_dataset_id = str(saved_dataset_id).strip()

                if not saved_dataset_id:
                    saved_dataset_id = None

            self.dataset_id = saved_dataset_id

            # Восстанавливаем состояние объекта.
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

            print("\n======= ЗАГРУЖЕН СОХРАНЁННЫЙ ДАТАСЕТ =======")
            print(f"Dataset ID: {self.dataset_id or 'отсутствует'}")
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
        """Формирует строки датасета из фактических измерений изделий."""

        rows = []

        counters = {
            "total": 0,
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
                continue

            nested_result = self._parse_json(record.get("result"))

            status = (
                record.get("status")
                or nested_result.get("status")
                or "UNKNOWN"
            )
            status = str(status).strip().upper()

            if status not in ("GOOD", "DEFECT"):
                counters["unknown"] += 1
                continue

            simulated_defect = record.get(
                "simulated_defect",
                nested_result.get("simulated_defect", False),
            )
            if isinstance(simulated_defect, str):
                simulated_defect = (
                    simulated_defect.strip().lower()
                    in ("1", "true", "yes", "y")
                )
            if bool(simulated_defect):
                counters["simulated_defects"] += 1
                continue

            experiment_id = (
                record.get("experiment_id")
                or nested_result.get("experiment_id")
            )
            if not experiment_id:
                counters["without_experiment_id"] += 1
                continue

            product_id = (
                record.get("product_id")
                or nested_result.get("product_id")
            )
            if product_id is None:
                counters["without_product_id"] += 1
                continue

            # MeasurementLogger возвращает measurements отдельным полем,
            # а исходный полный результат также содержит measurements.
            measurements = record.get("measurements")
            if not isinstance(measurements, dict) or not measurements:
                measurements = nested_result.get("measurements", {})
            measurements = self._parse_json(measurements)

            measurement_features = self._get_numeric_measurements(
                measurements
            )
            if not measurement_features:
                counters["without_measurements"] += 1
                continue

            product_name = (
                nested_result.get("product_name")
                or record.get("product_name")
                or str(product_id)
            )

            row = {
                "experiment_id": str(experiment_id),
                "run_id": (
                    record.get("run_id")
                    or nested_result.get("run_id")
                    or ""
                ),
                "item_id": (
                    record.get("item_id")
                    or nested_result.get("item_id")
                    or ""
                ),
                "product_id": str(product_id),
                "product_name": str(product_name),
            }
            row.update(measurement_features)
            row["target"] = 0 if status == "GOOD" else 1

            rows.append(row)
            counters["accepted"] += 1

        print("\n======= ФИЛЬТРАЦИЯ ЗАПИСЕЙ =======")
        print(f"Всего записей: {counters['total']}")
        print(f"Принято записей: {counters['accepted']}")
        print(f"UNKNOWN: {counters['unknown']}")
        print(f"Без experiment_id: {counters['without_experiment_id']}")
        print(f"Без product_id: {counters['without_product_id']}")
        print(f"Без числовых измерений: {counters['without_measurements']}")
        print(f"С искусственными дефектами: {counters['simulated_defects']}")

        if not rows:
            raise ValueError(
                "Не удалось сформировать датасет. Не найдены записи "
                "GOOD/DEFECT с числовыми измерениями и без искусственно "
                "внесённых дефектов."
            )

        dataframe = pd.DataFrame(rows)
        measurement_columns = [
            column for column in dataframe.columns
            if column.startswith("measurement__")
        ]

        if not measurement_columns:
            raise ValueError("В датасете отсутствуют признаки measurement__*.")

        # У разных изделий наборы характеристик различаются. Пропуски
        # сохраняются как NaN и обрабатываются внутри sklearn Pipeline.
        dataframe = dataframe.dropna(
            subset=measurement_columns,
            how="all",
        ).copy()

        if dataframe.empty:
            raise ValueError(
                "После проверки числовых измерений датасет оказался пустым."
            )

        if dataframe["target"].nunique() < 2:
            raise ValueError("В датасете присутствует только один класс.")

        print("\n======= СОСТАВ ПРИЗНАКОВ ИЗМЕРЕНИЙ =======")
        for column in measurement_columns:
            print(column)
        print(f"\nВсего признаков измерений: {len(measurement_columns)}")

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
                "good": int((group["target"] == 0).sum()),
                "defect": int((group["target"] == 1).sum()),
            }

        return result

    @staticmethod
    def _get_experiment_statistics(dataframe):
        """
        Формирует статистику каждой независимой группы.
        """

        result = {}

        grouped = dataframe.groupby(
            ["product_id", "experiment_id"]
        )

        for (product_id, experiment_id), group in grouped:
            result.setdefault(str(product_id), [])

            result[str(product_id)].append({
                "experiment_id": str(experiment_id),
                "records": int(len(group)),
                "good": int((group["target"] == 0).sum()),
                "defect": int((group["target"] == 1).sum()),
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
        Распределяет целые эксперименты с учетом:
        - количества записей;
        - количества GOOD;
        - количества DEFECT;
        - количества независимых экспериментов.

        Ни один experiment_id не разделяется между выборками.
        """

        assignment = {
            "train": set(),
            "validation": set(),
            "test": set(),
        }

        names = ("train", "validation", "test")

        ratios = {
            "train": 1.0 - self.validation_size - self.test_size,
            "validation": self.validation_size,
            "test": self.test_size,
        }

        for product_id, experiments in experiment_statistics.items():

            groups = [dict(group) for group in experiments]

            if not groups:
                continue

            total_records = sum(g["records"] for g in groups)
            total_good = sum(g["good"] for g in groups)
            total_defect = sum(g["defect"] for g in groups)

            total_experiments = len(groups)

            # Целевые значения для каждого изделия.
            targets = {
                name: {
                    "records": total_records * ratios[name],
                    "good": total_good * ratios[name],
                    "defect": total_defect * ratios[name],
                    "experiments": total_experiments * ratios[name],
                }
                for name in names
            }

            # Перемешивание используется для получения
            # различных кандидатов при одинаковых характеристиках.
            rng.shuffle(groups)

            # Сначала рассматриваем крупные и информативные группы.
            # Небольшой случайный коэффициент изменяет порядок
            # между кандидатами.
            groups.sort(
                key=lambda g: (
                    g["records"]
                    + 2.0 * g["defect"]
                    + rng.random() * max(g["records"], 1) * 0.05
                ),
                reverse=True,
            )

            bins = {
                name: []
                for name in names
            }

            current = {
                name: {
                    "records": 0,
                    "good": 0,
                    "defect": 0,
                    "experiments": 0,
                }
                for name in names
            }

            def calculate_cost(projected):
                """
                Оценивает отклонение от целевого состава.

                DEFECT получает больший вес, поскольку этот класс
                менее представлен и особенно важен для задачи.
                """

                cost = 0.0

                scales = {
                    "records": max(total_records, 1),
                    "good": max(total_good, 1),
                    "defect": max(total_defect, 1),
                    "experiments": max(total_experiments, 1),
                }

                weights = {
                    "records": 1.0,
                    "good": 1.0,
                    "defect": 3.0,
                    "experiments": 0.5,
                }

                for name in names:
                    for metric in scales:
                        difference = (
                            projected[name][metric]
                            - targets[name][metric]
                        ) / scales[metric]

                        cost += weights[metric] * difference ** 2

                return cost

            for index, group in enumerate(groups):

                remaining = len(groups) - index

                # Если осталось ровно столько экспериментов,
                # сколько пустых частей, назначаем по одному
                # эксперименту в каждую пустую часть.
                empty_bins = [
                    name
                    for name in names
                    if not bins[name]
                ]

                if remaining == len(empty_bins) and empty_bins:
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

                    projected[destination]["records"] += group["records"]
                    projected[destination]["good"] += group["good"]
                    projected[destination]["defect"] += group["defect"]
                    projected[destination]["experiments"] += 1

                    cost = calculate_cost(projected)

                    # Случайный небольшой фактор разрешает равенство
                    # между несколькими вариантами.
                    cost += rng.random() * 0.00001

                    if cost < best_cost:
                        best_cost = cost
                        best_destination = destination

                bins[best_destination].append(group)

                current[best_destination]["records"] += group["records"]
                current[best_destination]["good"] += group["good"]
                current[best_destination]["defect"] += group["defect"]
                current[best_destination]["experiments"] += 1

            for name in names:
                for group in bins[name]:
                    assignment[name].add(group["experiment_id"])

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
        Оценка качества группового разделения.

        Учитывает:
        - пропорции размеров выборок;
        - распределение GOOD/DEFECT;
        - распределение классов по изделиям;
        - количество независимых экспериментов;
        - количество экспериментов, содержащих каждый класс.
        """

        subsets = {
            "train": train,
            "validation": validation,
            "test": test,
        }

        if any(subset.empty for subset in subsets.values()):
            return float("inf")

        ratios = {
            "train": 1.0 - self.validation_size - self.test_size,
            "validation": self.validation_size,
            "test": self.test_size,
        }

        score = 0.0

        # ---------------------------------------------------------
        # 1. Общие размеры выборок
        # ---------------------------------------------------------

        total_records = len(dataframe)

        for name, subset in subsets.items():

            actual = len(subset) / total_records
            expected = ratios[name]

            score += 100 * (actual - expected) ** 2

        # ---------------------------------------------------------
        # 2. Общее распределение GOOD / DEFECT
        # ---------------------------------------------------------

        total_good = int((dataframe["target"] == 0).sum())
        total_defect = int((dataframe["target"] == 1).sum())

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

                weight = 3.0 if class_value == 1 else 1.0

                score += weight * 100 * difference ** 2

                if actual == 0:
                    score += 100 if name == "train" else 30

        # ---------------------------------------------------------
        # 3. Распределение каждого изделия
        # ---------------------------------------------------------

        for product_id, original in dataframe.groupby("product_id"):

            original_records = len(original)

            original_good = int(
                (original["target"] == 0).sum()
            )

            original_defect = int(
                (original["target"] == 1).sum()
            )

            original_experiments = (
                original["experiment_id"].nunique()
            )

            class_experiments = (
                original.groupby("target")["experiment_id"]
                .nunique()
                .to_dict()
            )

            for name, subset in subsets.items():

                part = subset[
                    subset["product_id"] == product_id
                ]

                if part.empty:

                    if name == "train":
                        score += 100

                    elif original_experiments >= 3:
                        score += 30

                    continue

                # -------------------------------------------------
                # 3.1. Размер изделия в выборке
                # -------------------------------------------------

                actual_records = len(part)

                expected_records = (
                    original_records * ratios[name]
                )

                record_difference = (
                    actual_records - expected_records
                ) / max(original_records, 1)

                score += 1000 * record_difference ** 2

                # -------------------------------------------------
                # 3.2. Количество GOOD
                # -------------------------------------------------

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

                    score += 50 * difference ** 2

                # -------------------------------------------------
                # 3.3. Количество DEFECT
                # -------------------------------------------------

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

                    score += 150 * difference ** 2

                    if actual_defect == 0:
                        score += 40

                # -------------------------------------------------
                # 3.4. Независимые эксперименты каждого класса
                # -------------------------------------------------

                for class_value in (0, 1):

                    available = int(
                        class_experiments.get(class_value, 0)
                    )

                    if available == 0:
                        continue

                    class_part = part[
                        part["target"] == class_value
                    ]

                    actual_experiments = (
                        class_part["experiment_id"].nunique()
                    )

                    expected_experiments = (
                        available * ratios[name]
                    )

                    difference = (
                        actual_experiments - expected_experiments
                    ) / available

                    weight = 100 if class_value == 1 else 30

                    score += weight * difference ** 2

                    # Train должен иметь возможность обучаться
                    # на каждом доступном классе.
                    if name == "train" and actual_experiments == 0:
                        score += 200

                    # При наличии достаточного количества
                    # независимых экспериментов проверяемые
                    # выборки также должны содержать класс.
                    if (
                        name in ("validation", "test")
                        and available >= 3
                        and actual_experiments == 0
                    ):
                        score += 100

        # ---------------------------------------------------------
        # 4. Проверка наличия классов в целом
        # ---------------------------------------------------------

        for name, subset in subsets.items():

            if subset["target"].nunique() < 2:

                if name == "train":
                    score += 1000
                else:
                    score += 200

        return float(score)

    # ---------------------------------------------------------
    # РАЗДЕЛЕНИЕ ДАТАСЕТА
    # ---------------------------------------------------------

    def split_dataset(self, dataframe):
        if dataframe.empty:
            raise ValueError(
                "Нельзя разделить пустой датасет."
            )

        # ---------------------------------------------------------
        # 1. ПРОВЕРКА ЭКСПЕРИМЕНТОВ
        # ---------------------------------------------------------

        products_per_experiment = (
            dataframe.groupby("experiment_id")["product_id"]
            .nunique()
        )

        mixed = products_per_experiment[
            products_per_experiment > 1
        ]

        if not mixed.empty:
            raise ValueError(
                "Обнаружены experiment_id, содержащие записи "
                "нескольких изделий: "
                + ", ".join(
                    mixed.index.astype(str).tolist()[:10]
                )
            )

        statistics = self._get_product_statistics(dataframe)

        experiment_statistics = (
            self._get_experiment_statistics(dataframe)
        )

        print(
            "\n======= ДЕТАЛЬНАЯ СТАТИСТИКА ЭКСПЕРИМЕНТОВ ======="
        )

        for product_id, groups in experiment_statistics.items():
            print(f"\nИзделие {product_id}:")

            statistics_table = pd.DataFrame(groups)

            print(
                statistics_table[
                    [
                        "experiment_id",
                        "records",
                        "good",
                        "defect",
                    ]
                ].to_string(index=False)
            )

        print(
            "\n======= НЕЗАВИСИМЫЕ ЭКСПЕРИМЕНТЫ ПО ИЗДЕЛИЯМ ======="
        )

        for product_id, stats in statistics.items():
            print(
                f"Изделие {product_id}: "
                f"экспериментов {stats['experiments']}, "
                f"записей {stats['records']}, "
                f"GOOD {stats['good']}, "
                f"DEFECT {stats['defect']}"
            )

        # ---------------------------------------------------------
        # 2. ПОДГОТОВКА ГРУПП
        # ---------------------------------------------------------

        rng = random.Random(self.random_state)

        all_experiments = set(
            dataframe["experiment_id"].astype(str).unique()
        )

        all_products = set(
            dataframe["product_id"].astype(str).unique()
        )

        experiment_to_product = (
            dataframe[
                ["experiment_id", "product_id"]
            ]
            .drop_duplicates()
            .set_index("experiment_id")["product_id"]
            .astype(str)
            .to_dict()
        )

        # ---------------------------------------------------------
        # 3. ПРОВЕРКА КАНДИДАТА
        # ---------------------------------------------------------

        def build_subsets(assignment):
            masks = {
                name: dataframe["experiment_id"].astype(str).isin(ids)
                for name, ids in assignment.items()
            }

            return {
                name: dataframe[mask].copy()
                for name, mask in masks.items()
            }

        def validate_assignment(assignment):
            names = ("train", "validation", "test")

            # Каждая часть должна содержать эксперименты.
            if any(not assignment[name] for name in names):
                return False

            # Все эксперименты должны использоваться ровно один раз.
            combined = (
                assignment["train"]
                | assignment["validation"]
                | assignment["test"]
            )

            if combined != all_experiments:
                return False

            if (
                assignment["train"] & assignment["validation"]
                or assignment["train"] & assignment["test"]
                or assignment["validation"] & assignment["test"]
            ):
                return False

            subsets = build_subsets(assignment)

            for subset in subsets.values():

                if subset.empty:
                    return False

                # В каждой выборке должны присутствовать
                # все изделия.
                products = set(
                    subset["product_id"].astype(str).unique()
                )

                if products != all_products:
                    return False

                # В каждой выборке должны присутствовать
                # оба класса.
                if subset["target"].nunique() < 2:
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

        # ---------------------------------------------------------
        # 4. ПОИСК ЛУЧШЕГО НАЧАЛЬНОГО РАЗДЕЛЕНИЯ
        # ---------------------------------------------------------

        best_assignment = None
        best_score = float("inf")

        print("\n======= ПОИСК НАЧАЛЬНОГО РАЗДЕЛЕНИЯ =======")

        for candidate_number in range(self.split_candidates):

            assignment = self._generate_candidate_assignment(
                experiment_statistics,
                rng,
            )

            if not validate_assignment(assignment):
                continue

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
                "и распределение классов."
            )

        print(
            f"Лучший начальный результат: {best_score:.4f}"
        )

        # ---------------------------------------------------------
        # 5. ЛОКАЛЬНАЯ ОПТИМИЗАЦИЯ
        # ---------------------------------------------------------

        print("\n======= ЛОКАЛЬНАЯ ОПТИМИЗАЦИЯ =======")

        current_assignment = {
            name: set(ids)
            for name, ids in best_assignment.items()
        }

        current_score = best_score

        optimized_assignment = {
            name: set(ids)
            for name, ids in best_assignment.items()
        }

        optimized_score = best_score

        names = ("train", "validation", "test")

        optimization_iterations = 3000

        accepted_moves = 0
        improved_moves = 0

        for iteration in range(optimization_iterations):

            candidate = {
                name: set(ids)
                for name, ids in current_assignment.items()
            }

            # Случайно выбираем операцию:
            # перенос одного эксперимента или обмен двух.
            operation = rng.choice(("move", "swap"))

            if operation == "move":

                source = rng.choice(names)

                destinations = [
                    name
                    for name in names
                    if name != source
                ]

                destination = rng.choice(destinations)

                if not candidate[source]:
                    continue

                experiment_id = rng.choice(
                    tuple(candidate[source])
                )

                product_id = experiment_to_product[
                    experiment_id
                ]

                # Не удаляем последнее изделие из исходной части.
                source_product_experiments = [
                    exp_id
                    for exp_id in candidate[source]
                    if experiment_to_product[exp_id] == product_id
                ]

                if len(source_product_experiments) <= 1:
                    continue

                candidate[source].remove(experiment_id)
                candidate[destination].add(experiment_id)

            else:

                first, second = rng.sample(names, 2)

                if not candidate[first] or not candidate[second]:
                    continue

                first_experiment = rng.choice(
                    tuple(candidate[first])
                )

                second_experiment = rng.choice(
                    tuple(candidate[second])
                )

                candidate[first].remove(first_experiment)
                candidate[second].remove(second_experiment)

                candidate[first].add(second_experiment)
                candidate[second].add(first_experiment)

            # Проверяем ограничения до вычисления оценки.
            if not validate_assignment(candidate):
                continue

            candidate_score = calculate_score(candidate)

            difference = candidate_score - current_score

            # Температура постепенно уменьшается.
            # Это позволяет в начале выходить из локальных
            # минимумов, а ближе к концу закреплять улучшения.
            progress = iteration / optimization_iterations

            temperature = max(
                0.01,
                0.25 * (1.0 - progress),
            )

            accept = (
                difference < 0
                or rng.random() < math.exp(
                    -difference / temperature
                )
            )

            if accept:
                current_assignment = {
                    name: set(ids)
                    for name, ids in candidate.items()
                }

                current_score = candidate_score
                accepted_moves += 1

            if candidate_score < optimized_score:
                optimized_score = candidate_score

                optimized_assignment = {
                    name: set(ids)
                    for name, ids in candidate.items()
                }

                improved_moves += 1

        print(
            f"Количество итераций: {optimization_iterations}"
        )
        print(
            f"Принято изменений: {accepted_moves}"
        )
        print(
            f"Найдено улучшений: {improved_moves}"
        )
        print(
            f"Начальная оценка: {best_score:.4f}"
        )
        print(
            f"Итоговая оценка: {optimized_score:.4f}"
        )

        # ---------------------------------------------------------
        # 6. ФОРМИРОВАНИЕ ИТОГОВЫХ ВЫБОРОК
        # ---------------------------------------------------------

        if not validate_assignment(optimized_assignment):
            raise RuntimeError(
                "После оптимизации нарушены ограничения разделения."
            )

        subsets = build_subsets(optimized_assignment)

        train = subsets["train"]
        validation = subsets["validation"]
        test = subsets["test"]

        # ---------------------------------------------------------
        # 7. ФИНАЛЬНАЯ ПРОВЕРКА УТЕЧЕК
        # ---------------------------------------------------------

        group_sets = [
            set(train["experiment_id"].astype(str)),
            set(validation["experiment_id"].astype(str)),
            set(test["experiment_id"].astype(str)),
        ]

        if (
            group_sets[0] & group_sets[1]
            or group_sets[0] & group_sets[2]
            or group_sets[1] & group_sets[2]
        ):
            raise RuntimeError(
                "Обнаружена утечка experiment_id между выборками."
            )

        # ---------------------------------------------------------
        # 8. ВЫВОД СТАТИСТИКИ
        # ---------------------------------------------------------

        print("\n======= РЕЗУЛЬТАТ РАЗДЕЛЕНИЯ =======")

        total_records = len(dataframe)

        for name, subset in (
            ("Train", train),
            ("Validation", validation),
            ("Test", test),
        ):

            percentage = len(subset) / total_records * 100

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
            f"{optimized_score:.4f}"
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

        # Каждое новое формирование датасета получает
        # собственный уникальный идентификатор.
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
            "dataset_type": "predictive_finished_product_measurements",
            "prediction_description": (
                "Классификация качества готового изделия "
                "по числовым измерениям его характеристик"
            ),
            "total_records": len(dataframe),
            "train_records": len(train),
            "validation_records": len(validation),
            "test_records": len(test),
            "train_experiments": sorted(
                train["experiment_id"].astype(str).unique().tolist()
            ),
            "validation_experiments": sorted(
                validation["experiment_id"].astype(str).unique().tolist()
            ),
            "test_experiments": sorted(
                test["experiment_id"].astype(str).unique().tolist()
            ),
            "product_statistics": self._get_product_statistics(
                dataframe
            ),
            "measurement_features": measurement_columns,
            "feature_columns": ["product_id"] + measurement_columns,
            "excluded_features": [
                "process_parameters",
                "simulated_defect",
                "simulated_defective_parameters",
                "injected_defects",
                "experiment_id",
                "run_id",
                "item_id",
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
                "Group split by experiment_id with "
                "experiment-size and class balancing"
            ),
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
