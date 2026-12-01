
from collections import deque
from datetime import datetime


class QualityController:
    """
    Контроллер контроля качества готовых изделий.

    Функции:
        1. Принимает решение по отдельному изделию на основании
           фактической проверки и прогноза ML.
        2. Ведёт скользящую статистику качества отдельно
           для каждого изделия.
        3. Собирает накопительную диагностику отклонений
           по характеристикам за эксперимент.

    Контроллер не управляет технологическим процессом:
        - не формирует рекомендации;
        - не изменяет технологические параметры;
        - не запрашивает подтверждение корректировок.
    """

    ACTION_RELEASE = "RELEASE"
    ACTION_REJECT = "REJECT"
    ACTION_QUARANTINE = "QUARANTINE"
    ACTION_HOLD = "HOLD"

    def __init__(
        self,
        window_size=30,
        defect_rate_limit=0.15,
        min_samples=10,
    ):
        self.window_size = max(1, int(window_size))

        self.defect_rate_limit = max(
            0.0,
            min(1.0, float(defect_rate_limit)),
        )

        self.min_samples = max(
            1,
            min(int(min_samples), self.window_size),
        )

        # Скользящая история отдельно для каждого изделия.
        self.history = {}

        # Накопительная диагностика за эксперимент.
        self.diagnostics = {}

    # ---------------------------------------------------------
    # РЕШЕНИЕ ПО ОТДЕЛЬНОМУ ИЗДЕЛИЮ
    # ---------------------------------------------------------

    def _make_item_decision(self, result):
        actual_status = str(
            result.get("actual_status")
            or result.get("status")
            or "UNKNOWN"
        ).upper()

        ml_prediction = result.get("ml_prediction") or {}

        ml_available = bool(
            ml_prediction.get("available", False)
        )

        ml_status = str(
            ml_prediction.get("predicted_status", "UNAVAILABLE")
        ).upper()

        if actual_status == "DEFECT":
            return {
                "action": self.ACTION_REJECT,
                "reason": (
                    "Фактический контроль обнаружил "
                    "несоответствие допускам."
                ),
            }

        if actual_status == "UNKNOWN":
            return {
                "action": self.ACTION_HOLD,
                "reason": (
                    "Недостаточно данных для подтверждения качества."
                ),
            }

        if actual_status != "GOOD":
            return {
                "action": self.ACTION_HOLD,
                "reason": (
                    "Неизвестный результат фактического контроля."
                ),
            }

        if not ml_available:
            return {
                "action": self.ACTION_HOLD,
                "reason": (
                    "Фактический контроль пройден, "
                    "но ML-прогноз недоступен."
                ),
            }

        if ml_status == "DEFECT":
            return {
                "action": self.ACTION_QUARANTINE,
                "reason": (
                    "ML обнаружил вероятность брака. "
                    "Требуется дополнительная проверка."
                ),
            }

        if ml_status == "GOOD":
            return {
                "action": self.ACTION_RELEASE,
                "reason": (
                    "Фактический контроль и ML-прогноз "
                    "подтвердили соответствие изделия требованиям."
                ),
            }

        return {
            "action": self.ACTION_HOLD,
            "reason": (
                "Не удалось подтвердить результат ML-классификации."
            ),
        }

    # ---------------------------------------------------------
    # СКОЛЬЗЯЩАЯ СТАТИСТИКА КАЧЕСТВА
    # ---------------------------------------------------------

    def _get_product_history(self, product_id):
        if product_id not in self.history:
            self.history[product_id] = deque(
                maxlen=self.window_size
            )

        return self.history[product_id]

    @staticmethod
    def _get_defect_code(defect):
        return str(
            defect.get("code")
            or defect.get("parameter")
            or defect.get("name")
            or "UNKNOWN"
        )

    def _update_process_history(self, result):
        product_id = result.get("product_id")

        history = self._get_product_history(product_id)

        # Искусственные дефекты не учитываются в статистике.
        if result.get("simulated_defect", False):
            return self._get_process_statistics(product_id)

        actual_status = str(
            result.get("actual_status")
            or result.get("status")
            or "UNKNOWN"
        ).upper()

        if actual_status not in {"GOOD", "DEFECT"}:
            return self._get_process_statistics(product_id)

        defects = result.get("defects") or []

        history.append({
            "status": actual_status,
            "defects": defects,
        })

        return self._get_process_statistics(product_id)

    def _get_process_statistics(self, product_id):
        history = self._get_product_history(product_id)

        total = len(history)

        good = sum(
            1 for item in history
            if item["status"] == "GOOD"
        )

        defect = sum(
            1 for item in history
            if item["status"] == "DEFECT"
        )

        defect_rate = (
            defect / total
            if total else 0.0
        )

        enough_samples = total >= self.min_samples

        return {
            "window_size": self.window_size,
            "samples": total,
            "good": good,
            "defect": defect,
            "defect_rate": round(defect_rate, 4),
            "defect_rate_percent": round(
                defect_rate * 100,
                2,
            ),
            "limit_percent": round(
                self.defect_rate_limit * 100,
                2,
            ),
            "enough_samples": enough_samples,
            "limit_exceeded": (
                enough_samples
                and defect_rate > self.defect_rate_limit
            ),
        }

    # ---------------------------------------------------------
    # НАКОПИТЕЛЬНАЯ ДИАГНОСТИКА ПО ХАРАКТЕРИСТИКАМ
    # ---------------------------------------------------------

    @staticmethod
    def _to_float(value):
        if value is None:
            return None

        try:
            number = float(
                str(value).strip().replace(",", ".")
            )

            if number != number or abs(number) == float("inf"):
                return None

            return number

        except (ValueError, TypeError):
            return None

    def _get_product_diagnostics(self, product_id):
        if product_id not in self.diagnostics:
            self.diagnostics[product_id] = {
                "total": 0,
                "good": 0,
                "defect": 0,
                "characteristics": {},
            }

        return self.diagnostics[product_id]

    def _update_diagnostics(self, result):
        """
        Накапливает статистику за эксперимент.

        Искусственные дефекты и UNKNOWN исключаются.
        """

        if result.get("simulated_defect", False):
            return

        actual_status = str(
            result.get("actual_status")
            or result.get("status")
            or "UNKNOWN"
        ).upper()

        if actual_status not in {"GOOD", "DEFECT"}:
            return

        product_id = result.get("product_id")

        if product_id is None:
            return

        statistics = self._get_product_diagnostics(product_id)

        statistics["total"] += 1
        statistics[actual_status.lower()] += 1

        if actual_status != "DEFECT":
            return

        defects = result.get("defects") or []

        for defect in defects:
            code = self._get_defect_code(defect)

            characteristic = statistics["characteristics"].setdefault(
                code,
                {
                    "name": defect.get("name") or code,
                    "occurrences": 0,
                    "below_minimum": 0,
                    "above_maximum": 0,
                    "deviation_sum": 0.0,
                    "relative_deviation_sum": 0.0,
                    "measured_count": 0,
                    "relative_count": 0,
                },
            )

            characteristic["occurrences"] += 1

            defect_type = str(
                defect.get("defect_type", "")
            ).upper()

            measured = self._to_float(
                defect.get("measured")
            )

            minimum = self._to_float(
                defect.get("min_value")
            )

            maximum = self._to_float(
                defect.get("max_value")
            )

            deviation = None

            if defect_type == "BELOW_MINIMUM":
                characteristic["below_minimum"] += 1

                if measured is not None and minimum is not None:
                    deviation = minimum - measured

            elif defect_type == "ABOVE_MAXIMUM":
                characteristic["above_maximum"] += 1

                if measured is not None and maximum is not None:
                    deviation = measured - maximum

            if deviation is None:
                continue

            characteristic["deviation_sum"] += abs(deviation)
            characteristic["measured_count"] += 1

            if minimum is not None and maximum is not None:
                tolerance_width = maximum - minimum

                if tolerance_width > 0:
                    relative_deviation = (
                        abs(deviation) / tolerance_width * 100
                    )

                    characteristic[
                        "relative_deviation_sum"
                    ] += relative_deviation

                    characteristic["relative_count"] += 1

    # ---------------------------------------------------------
    # ВЫВОД ИТОГОВОЙ ДИАГНОСТИКИ
    # ---------------------------------------------------------

    def print_diagnostics(self, product_id=None):
        """
        Выводит накопительную диагностику в консоль.
        """

        if not self.diagnostics:
            print(
                "\nДиагностика: пока нет данных "
                "для анализа качества."
            )
            return

        if product_id is not None:
            product_ids = (
                [product_id]
                if product_id in self.diagnostics
                else []
            )
        else:
            product_ids = list(self.diagnostics.keys())

        if not product_ids:
            print(
                f"\nДиагностика для изделия {product_id}: "
                "данные отсутствуют."
            )
            return

        for current_product_id in product_ids:
            statistics = self.diagnostics[current_product_id]

            total = statistics["total"]
            good = statistics["good"]
            defect = statistics["defect"]

            defect_rate = (
                defect / total * 100
                if total else 0.0
            )

            print("\n" + "=" * 90)
            print("ДИАГНОСТИКА КАЧЕСТВА ИЗДЕЛИЙ")
            print(f"Изделие ID: {current_product_id}")
            print("=" * 90)

            print(f"Изделий без искусственных дефектов: {total}")
            print(f"Годных:                         {good}")
            print(f"Бракованных:                    {defect}")
            print(f"Доля брака:                     {defect_rate:.2f}%")

            characteristics = statistics["characteristics"]

            if not characteristics:
                print(
                    "\nОтклонений по характеристикам не обнаружено."
                )
                print("=" * 90)
                continue

            print("\nОТКЛОНЕНИЯ ПО ХАРАКТЕРИСТИКАМ")
            print("-" * 90)

            header = (
                f"{'Характеристика':<25}"
                f"{'Всего':>9}"
                f"{'Ниже':>9}"
                f"{'Выше':>9}"
                f"{'Ср. откл.':>14}"
                f"{'Ср. откл. %':>15}"
            )

            print(header)
            print("-" * 90)

            sorted_characteristics = sorted(
                characteristics.items(),
                key=lambda item: item[1]["occurrences"],
                reverse=True,
            )

            for code, data in sorted_characteristics:
                count = data["measured_count"]
                relative_count = data["relative_count"]

                average_deviation = (
                    data["deviation_sum"] / count
                    if count else 0.0
                )

                average_relative = (
                    data["relative_deviation_sum"] / relative_count
                    if relative_count else 0.0
                )

                name = str(data["name"])

                if len(name) > 24:
                    name = name[:21] + "..."

                print(
                    f"{name:<25}"
                    f"{data['occurrences']:>9}"
                    f"{data['below_minimum']:>9}"
                    f"{data['above_maximum']:>9}"
                    f"{average_deviation:>14.6f}"
                    f"{average_relative:>14.2f}%"
                )

            print("-" * 90)
            print(
                "Примечание: среднее отклонение рассчитывается "
                "от ближайшей границы допуска."
            )
            print(
                "Среднее относительное отклонение рассчитывается "
                "от ширины допуска."
            )
            print("=" * 90)

    # ---------------------------------------------------------
    # ОБРАБОТКА ИЗДЕЛИЯ
    # ---------------------------------------------------------

    def process_item(self, result, product_generator=None):
        """
        Обрабатывает результат контроля одного изделия.

        product_generator оставлен в сигнатуре для совместимости
        с существующим ConveyorSimulator.
        """

        if not isinstance(result, dict):
            raise TypeError(
                "Результат изделия должен быть словарём."
            )

        product_id = result.get("product_id")

        if product_id is None:
            raise ValueError(
                "В результате отсутствует product_id."
            )

        # Решение по отдельному изделию.
        item_decision = self._make_item_decision(result)

        # Скользящая статистика качества.
        process_statistics = self._update_process_history(
            result
        )

        # Накопительная диагностика за эксперимент.
        self._update_diagnostics(result)

        ml_prediction = result.get("ml_prediction") or {}

        return {
            "product_id": product_id,
            "item_id": result.get("item_id"),
            "action": item_decision["action"],
            "reason": item_decision["reason"],
            "actual_status": str(
                result.get("actual_status")
                or result.get("status")
                or "UNKNOWN"
            ).upper(),
            "ml_status": str(
                ml_prediction.get("predicted_status", "UNAVAILABLE")
            ).upper(),
            "defect_probability": ml_prediction.get(
                "defect_probability"
            ),
            "simulated_defect": bool(
                result.get("simulated_defect", False)
            ),
            "process_statistics": process_statistics,
            "created_at": datetime.now().isoformat(
                timespec="seconds"
            ),
        }

    # ---------------------------------------------------------
    # СБРОС
    # ---------------------------------------------------------

    def reset(self, product_id=None):
        if product_id is None:
            self.history.clear()
            self.diagnostics.clear()
        else:
            self.history.pop(product_id, None)
            self.diagnostics.pop(product_id, None)
