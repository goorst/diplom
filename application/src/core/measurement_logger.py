import json
import sqlite3

from pathlib import Path
from datetime import datetime


class MeasurementLogger:
    """
    Журнал результатов контроля качества и решений контроллера.

    Таблица measurements:
        Измерения, фактическое качество и результаты ML.

    Таблица control_decisions:
        Решения контроллера и аналитические предупреждения
        мониторинга технологического процесса.

    experiment_id:
        Идентификатор независимого эксперимента.
        Формируется компонентом, управляющим симуляцией.

    run_id:
        Идентификатор запуска или сессии внутри эксперимента.

    Журнал не генерирует experiment_id и run_id самостоятельно.

    Данные управляющих решений не включаются в датасет ML.
    """

    def __init__(self, db_path=None):

        if db_path is None:
            project_root = Path(__file__).resolve().parents[3]

            db_path = (
                project_root
                / "data"
                / "quality"
                / "measurements.db"
            )

        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize_database()

    # ---------------------------------------------------------
    # ПОДКЛЮЧЕНИЕ К БАЗЕ ДАННЫХ
    # ---------------------------------------------------------

    def get_connection(self):
        connection = sqlite3.connect(
            str(self.db_path),
            timeout=30,
        )

        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")

        return connection

    def initialize_database(self):
        """
        Создаёт таблицы и выполняет необходимые миграции.

        Существующие записи не удаляются и не изменяются.
        """

        with self.get_connection() as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS measurements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_id INTEGER NOT NULL,
                    item_id INTEGER,
                    measurements_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    defects_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    simulated_defect INTEGER NOT NULL DEFAULT 0,
                    injected_defects_json TEXT NOT NULL DEFAULT '[]',
                    experiment_id TEXT,
                    run_id TEXT,
                    created_at TEXT NOT NULL
                )
            """)

            existing_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(measurements)"
                ).fetchall()
            }

            migrations = {
                "injected_defects_json": (
                    "ALTER TABLE measurements "
                    "ADD COLUMN injected_defects_json "
                    "TEXT NOT NULL DEFAULT '[]'"
                ),

                "experiment_id": (
                    "ALTER TABLE measurements "
                    "ADD COLUMN experiment_id TEXT"
                ),

                "run_id": (
                    "ALTER TABLE measurements "
                    "ADD COLUMN run_id TEXT"
                ),
            }

            for column, sql in migrations.items():

                if column not in existing_columns:
                    connection.execute(sql)

            # Отдельный журнал решений контроллера.
            #
            # Старые столбцы recommendation_json и
            # process_warning_json сохраняются для совместимости
            # с существующей базой данных.

            connection.execute("""
                CREATE TABLE IF NOT EXISTS control_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    measurement_record_id INTEGER,

                    product_id INTEGER NOT NULL,
                    item_id INTEGER,

                    action TEXT NOT NULL,
                    reason TEXT,

                    actual_status TEXT,
                    ml_status TEXT,
                    defect_probability REAL,

                    simulated_defect INTEGER NOT NULL DEFAULT 0,

                    process_warning_json TEXT,
                    recommendation_json TEXT,
                    decision_json TEXT NOT NULL,

                    experiment_id TEXT,
                    run_id TEXT,

                    created_at TEXT NOT NULL,

                    FOREIGN KEY (measurement_record_id)
                        REFERENCES measurements(id)
                        ON DELETE CASCADE
                )
            """)

            indexes = [
                """
                CREATE INDEX IF NOT EXISTS
                idx_measurements_product_id
                ON measurements(product_id)
                """,

                """
                CREATE INDEX IF NOT EXISTS
                idx_measurements_status
                ON measurements(status)
                """,

                """
                CREATE INDEX IF NOT EXISTS
                idx_measurements_created_at
                ON measurements(created_at)
                """,

                """
                CREATE INDEX IF NOT EXISTS
                idx_measurements_experiment_id
                ON measurements(experiment_id)
                """,

                """
                CREATE INDEX IF NOT EXISTS
                idx_measurements_run_id
                ON measurements(run_id)
                """,

                """
                CREATE INDEX IF NOT EXISTS
                idx_control_measurement_id
                ON control_decisions(measurement_record_id)
                """,

                """
                CREATE INDEX IF NOT EXISTS
                idx_control_product_id
                ON control_decisions(product_id)
                """,

                """
                CREATE INDEX IF NOT EXISTS
                idx_control_experiment_id
                ON control_decisions(experiment_id)
                """,

                """
                CREATE INDEX IF NOT EXISTS
                idx_control_run_id
                ON control_decisions(run_id)
                """,
            ]

            for sql in indexes:
                connection.execute(sql)

            connection.commit()

    # ---------------------------------------------------------
    # НОРМАЛИЗАЦИЯ ДАННЫХ
    # ---------------------------------------------------------

    @staticmethod
    def _normalize_status(status):
        status = str(
            status or "UNKNOWN"
        ).strip().upper()

        if status not in (
            "GOOD",
            "DEFECT",
            "UNKNOWN",
        ):
            return "UNKNOWN"

        return status

    @staticmethod
    def _normalize_identifier(value):
        """
        Нормализует experiment_id и run_id.

        Пустые строки и строки из пробелов преобразуются в None.

        Идентификаторы не генерируются автоматически.
        """

        if value is None:
            return None

        normalized = str(value).strip()

        return normalized if normalized else None

    @staticmethod
    def _resolve_identifier(explicit_value, result_value):
        """
        Выбирает идентификатор из аргумента метода
        или из словаря результата.

        Приоритет:
        1. Явно переданный непустой идентификатор.
        2. Идентификатор из result.
        3. None.

        experiment_id и run_id не заменяют друг друга.
        """

        explicit_value = (
            MeasurementLogger._normalize_identifier(
                explicit_value
            )
        )

        if explicit_value is not None:
            return explicit_value

        return MeasurementLogger._normalize_identifier(
            result_value
        )

    @staticmethod
    def _to_bool(value):
        """
        Безопасное преобразование значения в bool.

        В частности, строка "false" не должна
        интерпретироваться как True.
        """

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
            ):
                return True

            if normalized in (
                "0",
                "false",
                "no",
                "n",
                "",
            ):
                return False

        return False

    @staticmethod
    def _safe_json_loads(value, default=None):
        if default is None:
            default = {}

        if value is None:
            return default

        if isinstance(value, (dict, list)):
            return value

        if not isinstance(value, str):
            return default

        if not value.strip():
            return default

        try:
            return json.loads(value)

        except (
            json.JSONDecodeError,
            TypeError,
        ):
            return default

    @staticmethod
    def _build_filters(
        product_id=None,
        experiment_id=None,
        run_id=None,
    ):
        conditions = []
        values = []

        if product_id is not None:
            conditions.append("product_id = ?")
            values.append(product_id)

        experiment_id = (
            MeasurementLogger._normalize_identifier(
                experiment_id
            )
        )

        run_id = (
            MeasurementLogger._normalize_identifier(
                run_id
            )
        )

        if experiment_id is not None:
            conditions.append("experiment_id = ?")
            values.append(experiment_id)

        if run_id is not None:
            conditions.append("run_id = ?")
            values.append(run_id)

        where = ""

        if conditions:
            where = " WHERE " + " AND ".join(conditions)

        return where, values

    # ---------------------------------------------------------
    # СОХРАНЕНИЕ РЕЗУЛЬТАТА КОНТРОЛЯ
    # ---------------------------------------------------------

    def log_result(
        self,
        result,
        item_id=None,
        simulated_defect=False,
        experiment_id=None,
        run_id=None,
    ):
        """
        Сохраняет результат контроля готового изделия.

        Идентификаторы эксперимента и запуска берутся
        из аргументов метода либо из result.

        Самостоятельная генерация идентификаторов
        в MeasurementLogger не выполняется.
        """

        if not isinstance(result, dict):
            raise TypeError(
                "Результат контроля должен быть словарём."
            )

        product_id = result.get("product_id")

        if product_id is None:
            raise ValueError(
                "В результате контроля отсутствует product_id."
            )

        if item_id is None:
            item_id = result.get("item_id")

        # -----------------------------------------------------
        # Идентификаторы
        # -----------------------------------------------------

        experiment_id = self._resolve_identifier(
            experiment_id,
            result.get("experiment_id"),
        )

        run_id = self._resolve_identifier(
            run_id,
            result.get("run_id"),
        )

        # -----------------------------------------------------
        # Измерения и дефекты
        # -----------------------------------------------------

        measurements = result.get(
            "measurements",
            {},
        )

        defects = result.get(
            "defects",
            [],
        )

        injected_defects = result.get(
            "injected_defects",
            [],
        )

        if not isinstance(measurements, dict):
            raise TypeError(
                "Измерения должны быть представлены словарём."
            )

        if not isinstance(defects, list):
            defects = []

        if not isinstance(injected_defects, list):
            injected_defects = []

        # -----------------------------------------------------
        # Признак искусственного дефекта
        # -----------------------------------------------------

        simulated_defect = (
            self._to_bool(simulated_defect)
            or self._to_bool(
                result.get("simulated_defect", False)
            )
        )

        # Наличие явно внесённых искусственных дефектов
        # также учитывается при формировании признака.
        if injected_defects:
            simulated_defect = True

        # -----------------------------------------------------
        # Статус и время
        # -----------------------------------------------------

        status = self._normalize_status(
            result.get("status")
        )

        created_at = (
            result.get("processed_at")
            or result.get("checked_at")
            or datetime.now().isoformat(
                timespec="seconds"
            )
        )

        # -----------------------------------------------------
        # Подготовка JSON результата
        # -----------------------------------------------------

        result_to_save = dict(result)

        result_to_save.update({
            "status": status,

            "measurements": measurements,

            "defects": defects,

            "injected_defects": injected_defects,

            "simulated_defect": simulated_defect,

            "experiment_id": experiment_id,

            "run_id": run_id,
        })

        # -----------------------------------------------------
        # Запись в SQLite
        # -----------------------------------------------------

        with self.get_connection() as connection:

            cursor = connection.execute(
                """
                INSERT INTO measurements (
                    product_id,
                    item_id,
                    measurements_json,
                    status,
                    defects_json,
                    result_json,
                    simulated_defect,
                    injected_defects_json,
                    experiment_id,
                    run_id,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    product_id,
                    item_id,

                    json.dumps(
                        measurements,
                        ensure_ascii=False,
                    ),

                    status,

                    json.dumps(
                        defects,
                        ensure_ascii=False,
                    ),

                    json.dumps(
                        result_to_save,
                        ensure_ascii=False,
                    ),

                    int(simulated_defect),

                    json.dumps(
                        injected_defects,
                        ensure_ascii=False,
                    ),

                    experiment_id,

                    run_id,

                    created_at,
                ),
            )

            connection.commit()

            return cursor.lastrowid

    # ---------------------------------------------------------
    # СОХРАНЕНИЕ РЕШЕНИЯ КОНТРОЛЛЕРА
    # ---------------------------------------------------------

    def log_control_decision(
        self,
        decision,
        measurement_record_id=None,
        experiment_id=None,
        run_id=None,
    ):
        """
        Сохраняет решение контроллера отдельно от измерений.

        Сохраняются:
            - действие контроллера;
            - причина принятого решения;
            - фактический статус;
            - ML-статус;
            - вероятность дефекта;
            - предупреждение мониторинга.

        Рекомендации по корректировке процесса не сохраняются.
        """

        if not isinstance(decision, dict):
            raise TypeError(
                "Управляющее решение должно быть словарём."
            )

        product_id = decision.get("product_id")

        if product_id is None:
            raise ValueError(
                "В управляющем решении отсутствует product_id."
            )

        # -----------------------------------------------------
        # Идентификаторы
        # -----------------------------------------------------

        experiment_id = self._resolve_identifier(
            experiment_id,
            decision.get("experiment_id"),
        )

        run_id = self._resolve_identifier(
            run_id,
            decision.get("run_id"),
        )

        # -----------------------------------------------------
        # Остальные данные
        # -----------------------------------------------------

        warning = decision.get(
            "process_warning"
        )

        created_at = (
            decision.get("created_at")
            or datetime.now().isoformat(
                timespec="seconds"
            )
        )

        defect_probability = decision.get(
            "defect_probability"
        )

        try:
            defect_probability = (
                float(defect_probability)
                if defect_probability is not None
                else None
            )

        except (
            TypeError,
            ValueError,
            OverflowError,
        ):
            defect_probability = None

        if (
            defect_probability is not None
            and not (
                0.0 <= defect_probability <= 1.0
            )
        ):
            defect_probability = None

        simulated_defect = self._to_bool(
            decision.get(
                "simulated_defect",
                False,
            )
        )

        # Не сохраняем устаревшие рекомендации
        # в JSON решения.
        decision_to_save = {
            key: value
            for key, value in decision.items()
            if key != "recommendation"
        }

        decision_to_save.update({
            "experiment_id": experiment_id,
            "run_id": run_id,
            "simulated_defect": simulated_defect,
        })

        # -----------------------------------------------------
        # Запись
        # -----------------------------------------------------

        with self.get_connection() as connection:

            cursor = connection.execute(
                """
                INSERT INTO control_decisions (
                    measurement_record_id,
                    product_id,
                    item_id,
                    action,
                    reason,
                    actual_status,
                    ml_status,
                    defect_probability,
                    simulated_defect,
                    process_warning_json,
                    decision_json,
                    experiment_id,
                    run_id,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    measurement_record_id,

                    product_id,

                    decision.get("item_id"),

                    decision.get(
                        "action",
                        "HOLD",
                    ),

                    decision.get("reason"),

                    decision.get("actual_status"),

                    decision.get("ml_status"),

                    defect_probability,

                    int(simulated_defect),

                    json.dumps(
                        warning,
                        ensure_ascii=False,
                    ) if warning is not None else None,

                    json.dumps(
                        decision_to_save,
                        ensure_ascii=False,
                    ),

                    experiment_id,

                    run_id,

                    created_at,
                ),
            )

            connection.commit()

            return cursor.lastrowid

    # ---------------------------------------------------------
    # ПОЛУЧЕНИЕ РЕШЕНИЙ КОНТРОЛЛЕРА
    # ---------------------------------------------------------

    def get_control_decisions(
        self,
        product_id=None,
        experiment_id=None,
        run_id=None,
        limit=1000,
    ):
        where, values = self._build_filters(
            product_id=product_id,
            experiment_id=experiment_id,
            run_id=run_id,
        )

        query = """
            SELECT *
            FROM control_decisions
        """ + where + """
            ORDER BY id DESC
            LIMIT ?
        """

        values.append(
            max(1, int(limit))
        )

        with self.get_connection() as connection:

            rows = connection.execute(
                query,
                values,
            ).fetchall()

        results = []

        for row in rows:

            record = dict(row)

            record["process_warning"] = (
                self._safe_json_loads(
                    record.get("process_warning_json"),
                    default=None,
                )
            )

            # Устаревший recommendation_json не удаляется
            # из SQLite, но больше не используется приложением.
            record.pop(
                "recommendation_json",
                None,
            )

            decision = self._safe_json_loads(
                record.pop("decision_json", None),
                default={},
            )

            if not isinstance(decision, dict):
                decision = {}

            # Убираем возможные старые рекомендации
            # из исторического JSON решения.
            decision.pop(
                "recommendation",
                None,
            )

            record["decision"] = decision

            results.append(record)

        return results

    # ---------------------------------------------------------
    # ПОЛУЧЕНИЕ ЗАПИСЕЙ ИЗМЕРЕНИЙ
    # ---------------------------------------------------------

    def get_result(self, record_id):
        with self.get_connection() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM measurements
                WHERE id = ?
                """,
                (record_id,),
            ).fetchone()

        return (
            self._convert_row(row)
            if row
            else None
        )

    def get_all_records(
        self,
        product_id=None,
        limit=10000,
        experiment_id=None,
        run_id=None,
    ):
        where, values = self._build_filters(
            product_id=product_id,
            experiment_id=experiment_id,
            run_id=run_id,
        )

        query = """
            SELECT *
            FROM measurements
        """ + where + """
            ORDER BY id DESC
            LIMIT ?
        """

        values.append(
            max(1, int(limit))
        )

        with self.get_connection() as connection:

            rows = connection.execute(
                query,
                values,
            ).fetchall()

        return [
            self._convert_row(row)
            for row in rows
        ]

    def get_experiment_records(
        self,
        experiment_id,
        limit=10000,
    ):
        return self.get_all_records(
            experiment_id=experiment_id,
            limit=limit,
        )

    # ---------------------------------------------------------
    # СТАТИСТИКА КОНТРОЛЯ
    # ---------------------------------------------------------

    def get_statistics(
        self,
        product_id=None,
        experiment_id=None,
        run_id=None,
    ):
        where, values = self._build_filters(
            product_id=product_id,
            experiment_id=experiment_id,
            run_id=run_id,
        )

        query = """
            SELECT
                COUNT(*) AS total,

                SUM(
                    CASE WHEN status = 'GOOD'
                    THEN 1 ELSE 0 END
                ) AS good,

                SUM(
                    CASE WHEN status = 'DEFECT'
                    THEN 1 ELSE 0 END
                ) AS defect,

                SUM(
                    CASE WHEN status = 'UNKNOWN'
                    THEN 1 ELSE 0 END
                ) AS unknown

            FROM measurements
        """ + where

        with self.get_connection() as connection:

            row = connection.execute(
                query,
                values,
            ).fetchone()

        unknown = row["unknown"] or 0

        return {
            "total": row["total"] or 0,
            "good": row["good"] or 0,
            "defect": row["defect"] or 0,
            "unknown": unknown,
            "incomplete": unknown,
        }

    # ---------------------------------------------------------
    # СТАТИСТИКА ИСКУССТВЕННЫХ ДЕФЕКТОВ
    # ---------------------------------------------------------

    def get_simulation_statistics(
        self,
        product_id=None,
        experiment_id=None,
        run_id=None,
    ):
        where, values = self._build_filters(
            product_id=product_id,
            experiment_id=experiment_id,
            run_id=run_id,
        )

        query = """
            SELECT
                COUNT(*) AS total,

                SUM(
                    CASE WHEN simulated_defect = 1
                    THEN 1 ELSE 0 END
                ) AS generated_defects

            FROM measurements
        """ + where

        with self.get_connection() as connection:

            row = connection.execute(
                query,
                values,
            ).fetchone()

        return {
            "total": row["total"] or 0,

            "generated_defects": (
                row["generated_defects"] or 0
            ),
        }

    # ---------------------------------------------------------
    # УДАЛЕНИЕ ЗАПИСЕЙ
    # ---------------------------------------------------------

    def clear_records(
        self,
        product_id=None,
        experiment_id=None,
        run_id=None,
    ):
        """
        Удаляет измерения с заданными фильтрами.

        Связанные управляющие решения удаляются автоматически
        благодаря ON DELETE CASCADE.
        """

        where, values = self._build_filters(
            product_id=product_id,
            experiment_id=experiment_id,
            run_id=run_id,
        )

        with self.get_connection() as connection:

            connection.execute(
                "DELETE FROM measurements" + where,
                values,
            )

            connection.commit()

    # ---------------------------------------------------------
    # ПРЕОБРАЗОВАНИЕ ЗАПИСЕЙ
    # ---------------------------------------------------------

    @staticmethod
    def _convert_row(row):
        """
        Преобразует SQLite Row в словарь.

        Сохраняет совместимость с DatasetBuilder
        и остальными компонентами приложения.
        """

        if row is None:
            return None

        record = dict(row)

        record["measurements"] = (
            MeasurementLogger._safe_json_loads(
                record.pop("measurements_json", None),
                default={},
            )
        )

        record["defects"] = (
            MeasurementLogger._safe_json_loads(
                record.pop("defects_json", None),
                default=[],
            )
        )

        record["result"] = (
            MeasurementLogger._safe_json_loads(
                record.pop("result_json", None),
                default={},
            )
        )

        record["injected_defects"] = (
            MeasurementLogger._safe_json_loads(
                record.pop("injected_defects_json", None),
                default=[],
            )
        )

        # Нормализуем идентификаторы верхнего уровня.
        record["experiment_id"] = (
            MeasurementLogger._normalize_identifier(
                record.get("experiment_id")
            )
        )

        record["run_id"] = (
            MeasurementLogger._normalize_identifier(
                record.get("run_id")
            )
        )

        # Обеспечиваем корректную структуру вложенного результата.
        if not isinstance(record["result"], dict):
            record["result"] = {}

        # Для старых записей, где идентификаторы могли
        # сохраниться только внутри result_json.
        if record["experiment_id"] is None:
            record["experiment_id"] = (
                MeasurementLogger._normalize_identifier(
                    record["result"].get("experiment_id")
                )
            )

        if record["run_id"] is None:
            record["run_id"] = (
                MeasurementLogger._normalize_identifier(
                    record["result"].get("run_id")
                )
            )

        # Согласуем признак искусственного дефекта.
        record["simulated_defect"] = (
            MeasurementLogger._to_bool(
                record.get("simulated_defect", False)
            )
            or MeasurementLogger._to_bool(
                record["result"].get(
                    "simulated_defect",
                    False,
                )
            )
            or bool(record["injected_defects"])
        )

        # Обновляем вложенный результат для совместимости
        # с компонентами, которые используют record["result"].
        record["result"].setdefault(
            "experiment_id",
            record["experiment_id"],
        )

        record["result"].setdefault(
            "run_id",
            record["run_id"],
        )

        record["result"].setdefault(
            "simulated_defect",
            record["simulated_defect"],
        )

        record["result"].setdefault(
            "injected_defects",
            record["injected_defects"],
        )

        return record