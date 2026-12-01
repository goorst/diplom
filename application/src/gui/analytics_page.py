
import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve, auc

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QTabWidget,
    QScrollArea,
    QLabel,
    QGroupBox,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
)

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg


class AnalyticsPage(QWidget):
    """Визуальная аналитика датасета и результатов обучения ML-моделей."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.dataset_info = None
        self.metrics = None
        self.trainer = None

        self.build_ui()

    # =====================================================
    # ИНТЕРФЕЙС
    # =====================================================

    def build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        title = QLabel("Аналитика машинного обучения")
        title.setStyleSheet(
            "font-size: 22px; font-weight: bold; padding: 8px;"
        )
        root.addWidget(title)

        description = QLabel(
            "Визуализация состава экспериментального датасета, "
            "разделения выборок, сравнения алгоритмов и "
            "результатов классификации."
        )
        description.setWordWrap(True)
        root.addWidget(description)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs)

        self.dataset_tab = self.create_scroll_tab()
        self.split_tab = self.create_scroll_tab()
        self.models_tab = self.create_scroll_tab()
        self.quality_tab = self.create_scroll_tab()
        self.errors_tab = self.create_scroll_tab()

        self.tabs.addTab(self.dataset_tab, "Распределение датасета")
        self.tabs.addTab(self.split_tab, "Разделение выборок")
        self.tabs.addTab(self.models_tab, "Сравнение моделей")
        self.tabs.addTab(self.quality_tab, "Качество модели")
        self.tabs.addTab(self.errors_tab, "Анализ ошибок")

        self.build_dataset_tab()
        self.build_split_tab()
        self.build_models_tab()
        self.build_quality_tab()
        self.build_errors_tab()

    @staticmethod
    def create_scroll_tab():
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        scroll.setWidget(content)
        scroll.content_widget = content
        scroll.content_layout = layout

        return scroll

    @staticmethod
    def create_group(parent_layout, title):
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        parent_layout.addWidget(group)
        return group, layout

    @staticmethod
    def create_chart(layout, height=4.5):
        figure = Figure(
            figsize=(9, height),
            tight_layout=True,
            facecolor="white",
        )

        figure.patch.set_facecolor("white")

        canvas = FigureCanvasQTAgg(figure)
        canvas.setMinimumHeight(300)
        canvas.setStyleSheet("background-color: white;")

        layout.addWidget(canvas)

        return figure, canvas

    @staticmethod
    def create_axes(figure):
        """Создаёт область графика с белым фоном."""
        ax = figure.add_subplot(111)
        ax.set_facecolor("white")
        figure.patch.set_facecolor("white")
        return ax

    @staticmethod
    def create_table(layout, headers):
        table = QTableWidget()
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)

        table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        table.setAlternatingRowColors(True)

        table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )

        table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )

        layout.addWidget(table)
        return table

    @staticmethod
    def set_table_data(table, rows):
        table.setRowCount(len(rows))

        for row_index, values in enumerate(rows):
            for column_index, value in enumerate(values):
                item = QTableWidgetItem(str(value))

                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                table.setItem(row_index, column_index, item)

        table.resizeColumnsToContents()

    # =====================================================
    # СОЗДАНИЕ ВКЛАДОК
    # =====================================================

    def build_dataset_tab(self):
        layout = self.dataset_tab.content_layout

        self.dataset_summary = QLabel(
            "Сначала сформируйте датасет на вкладке обучения ML-моделей."
        )
        self.dataset_summary.setWordWrap(True)
        layout.addWidget(self.dataset_summary)

        group, chart_layout = self.create_group(
            layout, "Распределение классов"
        )
        self.class_figure, self.class_canvas = self.create_chart(
            chart_layout
        )

        group, chart_layout = self.create_group(
            layout, "Количество записей по изделиям"
        )
        self.product_figure, self.product_canvas = self.create_chart(
            chart_layout
        )

        group, chart_layout = self.create_group(
            layout, "Распределение GOOD / DEFECT по изделиям"
        )
        self.product_class_figure, self.product_class_canvas = (
            self.create_chart(chart_layout)
        )

    def build_split_tab(self):
        layout = self.split_tab.content_layout

        self.split_summary = QLabel(
            "Информация о разделении появится после формирования датасета."
        )
        self.split_summary.setWordWrap(True)
        layout.addWidget(self.split_summary)

        group, chart_layout = self.create_group(
            layout, "Размер выборок"
        )
        self.split_size_figure, self.split_size_canvas = (
            self.create_chart(chart_layout)
        )

        group, chart_layout = self.create_group(
            layout, "Распределение классов в выборках"
        )
        self.split_class_figure, self.split_class_canvas = (
            self.create_chart(chart_layout)
        )

        group, chart_layout = self.create_group(
            layout, "Распределение изделий по выборкам"
        )
        self.split_product_figure, self.split_product_canvas = (
            self.create_chart(chart_layout)
        )

    def build_models_tab(self):
        layout = self.models_tab.content_layout

        self.models_summary = QLabel(
            "Сравнение моделей появится после обучения."
        )
        self.models_summary.setWordWrap(True)
        layout.addWidget(self.models_summary)

        group, chart_layout = self.create_group(
            layout, "Сравнение метрик на Validation"
        )
        self.models_figure, self.models_canvas = self.create_chart(
            chart_layout, height=5.5
        )

        self.models_table = self.create_table(
            layout,
            [
                "Модель",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "ROC-AUC",
            ],
        )

    def build_quality_tab(self):
        layout = self.quality_tab.content_layout

        self.quality_summary = QLabel(
            "Результаты выбранной модели появятся после обучения."
        )
        self.quality_summary.setWordWrap(True)
        layout.addWidget(self.quality_summary)

        group, chart_layout = self.create_group(
            layout, "Матрица ошибок на Test"
        )
        self.matrix_figure, self.matrix_canvas = self.create_chart(
            chart_layout
        )

        group, chart_layout = self.create_group(
            layout, "ROC-кривая выбранной модели на Test"
        )
        self.roc_figure, self.roc_canvas = self.create_chart(
            chart_layout
        )

        group, chart_layout = self.create_group(
            layout, "Распределение вероятностей DEFECT"
        )
        self.probability_figure, self.probability_canvas = (
            self.create_chart(chart_layout)
        )

    def build_errors_tab(self):
        layout = self.errors_tab.content_layout

        self.errors_summary = QLabel(
            "Анализ ошибок появится после обучения."
        )
        self.errors_summary.setWordWrap(True)
        layout.addWidget(self.errors_summary)

        group, chart_layout = self.create_group(
            layout, "Ошибки классификации по типам"
        )
        self.error_type_figure, self.error_type_canvas = (
            self.create_chart(chart_layout)
        )

        group, chart_layout = self.create_group(
            layout, "Ошибки по изделиям"
        )
        self.error_product_figure, self.error_product_canvas = (
            self.create_chart(chart_layout)
        )

        group, table_layout = self.create_group(
            layout, "Ошибочно классифицированные записи"
        )
        self.error_table = self.create_table(
            table_layout,
            [
                "Изделие",
                "Эксперимент",
                "Фактический класс",
                "Прогноз",
                "Тип ошибки",
                "Вероятность DEFECT",
            ],
        )

    # =====================================================
    # ПУБЛИЧНЫЕ МЕТОДЫ ОБНОВЛЕНИЯ
    # =====================================================

    def clear_data(self):
        self.dataset_info = None
        self.metrics = None
        self.trainer = None

        self.dataset_summary.setText(
            "Датасет ещё не сформирован."
        )

        self.split_summary.setText(
            "Данные о разделении отсутствуют."
        )

        self.models_summary.setText(
            "Обучение ещё не выполнено."
        )

        self.quality_summary.setText(
            "Результаты модели отсутствуют."
        )

        self.errors_summary.setText(
            "Данные об ошибках отсутствуют."
        )

        self.models_table.setRowCount(0)
        self.error_table.setRowCount(0)

        self.clear_all_charts()


    def update_data(self, dataset_info=None, metrics=None, trainer=None):
        print("\n========== ANALYTICS UPDATE ==========")
        print("update_data вызван")
        print("dataset_info:", dataset_info is not None)
        print("metrics:", metrics is not None)
        print("trainer:", trainer is not None)

        if dataset_info is not None:
            print("DataFrame:", dataset_info.get("dataframe") is not None)
            print("Размер датасета:", dataset_info.get("total"))
            print("Размер Train:", dataset_info.get("train"))
            print("Размер Validation:", dataset_info.get("validation"))
            print("Размер Test:", dataset_info.get("test"))

        if metrics is not None:
            print("Ключи metrics:", list(metrics.keys()))

        print("=====================================\n")

        self.dataset_info = dataset_info
        self.metrics = metrics
        self.trainer = trainer

        try:
            self.clear_all_charts()

            self.models_table.setRowCount(0)
            self.error_table.setRowCount(0)

            if dataset_info is None:
                self.clear_data()
                return

            self.update_dataset_charts()
            print("Графики датасета построены")

            self.update_split_charts()
            print("Графики разделения построены")

            if metrics is not None:
                self.update_model_charts()
                print("Графики сравнения моделей построены")

                self.update_quality_charts()
                print("Графики качества построены")

                self.update_error_charts()
                print("Графики ошибок построены")

            else:
                self.models_summary.setText(
                    "Датасет сформирован. Для сравнения моделей "
                    "запустите обучение."
                )

                self.quality_summary.setText(
                    "Оценка выбранной модели появится после обучения."
                )

                self.errors_summary.setText(
                    "Анализ ошибок появится после обучения."
                )

            print("Обновление аналитики завершено успешно")

        except Exception:
            import traceback

            traceback.print_exc()

            self.dataset_summary.setText(
                "Ошибка построения аналитики. "
                "Подробности находятся в консоли."
            )
    
    def clear_all_charts(self):
        figures = [
            self.class_figure,
            self.product_figure,
            self.product_class_figure,
            self.split_size_figure,
            self.split_class_figure,
            self.split_product_figure,
            self.models_figure,
            self.matrix_figure,
            self.roc_figure,
            self.probability_figure,
            self.error_type_figure,
            self.error_product_figure,
        ]

        canvases = [
            self.class_canvas,
            self.product_canvas,
            self.product_class_canvas,
            self.split_size_canvas,
            self.split_class_canvas,
            self.split_product_canvas,
            self.models_canvas,
            self.matrix_canvas,
            self.roc_canvas,
            self.probability_canvas,
            self.error_type_canvas,
            self.error_product_canvas,
        ]

        for figure, canvas in zip(figures, canvases):
            figure.clear()
            figure.patch.set_facecolor("white")
            canvas.draw_idle()

    # =====================================================
    # РАСПРЕДЕЛЕНИЕ ДАТАСЕТА
    # =====================================================

    def update_dataset_charts(self):
        dataframe = self.dataset_info.get("dataframe")

        if dataframe is None or dataframe.empty:
            self.dataset_summary.setText(
                "Датасет пуст или отсутствует."
            )
            return

        if not {"target", "product_id", "experiment_id"}.issubset(
            dataframe.columns
        ):
            self.dataset_summary.setText(
                "В датасете отсутствуют необходимые колонки."
            )
            return

        target = pd.to_numeric(
            dataframe["target"],
            errors="coerce"
        )

        good = int((target == 0).sum())
        defect = int((target == 1).sum())

        self.dataset_summary.setText(
            f"Всего записей: {len(dataframe)}\n"
            f"Изделий: {dataframe['product_id'].nunique()}\n"
            f"Экспериментов: {dataframe['experiment_id'].nunique()}\n"
            f"Измерительных признаков: "
            f"{len(self.dataset_info.get('measurement_features', []))}\n"
            f"GOOD: {good} | DEFECT: {defect}"
        )

        ax = self.create_axes(self.class_figure)

        if good + defect > 0:
            ax.pie(
                [good, defect],
                labels=["GOOD", "DEFECT"],
                autopct="%1.1f%%",
                startangle=90,
            )
        else:
            ax.text(
                0.5, 0.5,
                "Нет данных для отображения",
                ha="center",
                va="center",
            )

        ax.set_title("Общее распределение классов")
        self.class_canvas.draw_idle()

        product_stats = (
            dataframe.groupby("product_id")
            .size()
            .sort_values(ascending=False)
        )

        ax = self.create_axes(self.product_figure)

        product_stats.plot(kind="bar", ax=ax)

        ax.set_title("Количество записей по изделиям")
        ax.set_xlabel("Изделие")
        ax.set_ylabel("Количество записей")
        ax.tick_params(axis="x", rotation=45)

        self.product_canvas.draw_idle()

        class_stats = (
            dataframe.assign(target=target)
            .groupby(["product_id", "target"])
            .size()
            .unstack(fill_value=0)
        )

        class_stats = class_stats.reindex(
            columns=[0, 1],
            fill_value=0
        )

        class_stats = class_stats.rename(
            columns={0: "GOOD", 1: "DEFECT"}
        )

        ax = self.create_axes(self.product_class_figure)

        class_stats.plot(kind="bar", ax=ax)

        ax.set_title("Классы по изделиям")
        ax.set_xlabel("Изделие")
        ax.set_ylabel("Количество записей")
        ax.legend(title="Класс")
        ax.tick_params(axis="x", rotation=45)

        self.product_class_canvas.draw_idle()

    # =====================================================
    # РАЗДЕЛЕНИЕ ВЫБОРОК
    # =====================================================

    def update_split_charts(self):
        info = self.dataset_info

        names = ["Train", "Validation", "Test"]
        keys = ["train", "validation", "test"]

        sizes = [
            int(info.get(key, 0))
            for key in keys
        ]

        self.split_summary.setText(
            "Разделение выполнено по experiment_id. "
            "Один эксперимент не распределяется между разными выборками.\n"
            f"Train: {sizes[0]} записей, "
            f"{info.get('train_experiments', 0)} экспериментов\n"
            f"Validation: {sizes[1]} записей, "
            f"{info.get('validation_experiments', 0)} экспериментов\n"
            f"Test: {sizes[2]} записей, "
            f"{info.get('test_experiments', 0)} экспериментов"
        )

        ax = self.create_axes(self.split_size_figure)

        bars = ax.bar(names, sizes)

        ax.set_title("Объём выборок")
        ax.set_ylabel("Количество записей")

        for bar, value in zip(bars, sizes):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                str(value),
                ha="center",
                va="bottom",
            )

        self.split_size_canvas.draw_idle()

        good = [
            int(info.get("train_good", 0)),
            int(info.get("validation_good", 0)),
            int(info.get("test_good", 0)),
        ]

        defect = [
            int(info.get("train_defect", 0)),
            int(info.get("validation_defect", 0)),
            int(info.get("test_defect", 0)),
        ]

        ax = self.create_axes(self.split_class_figure)

        x = np.arange(len(names))
        width = 0.35

        ax.bar(x - width / 2, good, width, label="GOOD")
        ax.bar(x + width / 2, defect, width, label="DEFECT")

        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel("Количество записей")
        ax.set_title("Распределение классов")
        ax.legend()

        self.split_class_canvas.draw_idle()

        dataframes = [
            info.get("train_dataframe"),
            info.get("validation_dataframe"),
            info.get("test_dataframe"),
        ]

        product_counts = {}

        for name, dataframe in zip(names, dataframes):
            if (
                dataframe is not None
                and not dataframe.empty
                and "product_id" in dataframe.columns
            ):
                product_counts[name] = (
                    dataframe["product_id"].value_counts()
                )
            else:
                product_counts[name] = pd.Series(dtype=int)

        product_table = pd.DataFrame(product_counts).fillna(0)

        ax = self.create_axes(self.split_product_figure)

        if not product_table.empty:
            product_table.plot(kind="bar", ax=ax)
            ax.legend(title="Выборка")
        else:
            ax.text(
                0.5, 0.5,
                "Нет данных по изделиям",
                ha="center",
                va="center",
            )

        ax.set_title("Распределение изделий по выборкам")
        ax.set_xlabel("Изделие")
        ax.set_ylabel("Количество записей")
        ax.tick_params(axis="x", rotation=45)

        self.split_product_canvas.draw_idle()

    # =====================================================
    # СРАВНЕНИЕ МОДЕЛЕЙ
    # =====================================================

    def update_model_charts(self):
        comparison = self.metrics.get("comparison")

        if (
            comparison is None
            or not isinstance(comparison, pd.DataFrame)
            or comparison.empty
        ):
            self.models_summary.setText(
                "Данные сравнения моделей отсутствуют."
            )
            return

        self.models_summary.setText(
            f"Выбранная модель: "
            f"{self.metrics.get('best_model', 'не определена')}\n"
            "Критерий выбора: F1-score на Validation.\n"
            "Test не используется для выбора модели."
        )

        metric_names = [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
        ]

        display_names = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
        ]

        rows = []

        for _, row in comparison.iterrows():
            rows.append([
                row.get("model", "—"),
                self.format_value(row.get("accuracy")),
                self.format_value(row.get("precision")),
                self.format_value(row.get("recall")),
                self.format_value(row.get("f1")),
                self.format_value(row.get("roc_auc")),
            ])

        self.set_table_data(self.models_table, rows)

        required_columns = {"model", *metric_names}

        if not required_columns.issubset(comparison.columns):
            self.show_chart_message(
                self.models_figure,
                self.models_canvas,
                "В таблице сравнения отсутствуют необходимые метрики.",
            )
            return

        ax = self.create_axes(self.models_figure)

        x = np.arange(len(comparison))
        width = 0.15

        for index, (metric, display_name) in enumerate(
            zip(metric_names, display_names)
        ):
            values = pd.to_numeric(
                comparison[metric],
                errors="coerce"
            )

            ax.bar(
                x + (index - 2) * width,
                values,
                width,
                label=display_name,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(
            comparison["model"].astype(str),
            rotation=20,
            ha="right",
        )

        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Значение метрики")
        ax.set_title("Сравнение моделей на Validation")
        ax.legend(ncol=3)

        self.models_canvas.draw_idle()

    # =====================================================
    # КАЧЕСТВО ВЫБРАННОЙ МОДЕЛИ
    # =====================================================

    def update_quality_charts(self):
        test_results = self.metrics.get("test_results", {})
        best_metrics = test_results.get("metrics", {})

        if not best_metrics:
            self.quality_summary.setText(
                "Результаты тестирования отсутствуют."
            )
            return

        self.quality_summary.setText(
            f"Модель: {test_results.get('best_model', 'не определена')}\n"
            f"Порог DEFECT: "
            f"{self.format_value(test_results.get('threshold'))}\n"
            f"Accuracy: {self.format_value(best_metrics.get('accuracy'))}\n"
            f"Precision: {self.format_value(best_metrics.get('precision'))}\n"
            f"Recall: {self.format_value(best_metrics.get('recall'))}\n"
            f"F1-score: {self.format_value(best_metrics.get('f1'))}\n"
            f"ROC-AUC: {self.format_value(best_metrics.get('roc_auc'))}"
        )

        matrix = np.asarray(
            best_metrics.get("confusion_matrix", [])
        )

        if matrix.shape == (2, 2):
            ax = self.create_axes(self.matrix_figure)

            image = ax.imshow(
                matrix,
                interpolation="nearest",
                cmap="Blues",
            )

            self.matrix_figure.colorbar(image, ax=ax)

            ax.set(
                xticks=[0, 1],
                yticks=[0, 1],
                xticklabels=["GOOD", "DEFECT"],
                yticklabels=["GOOD", "DEFECT"],
                xlabel="Прогноз",
                ylabel="Фактический класс",
                title="Матрица ошибок на Test",
            )

            for row in range(2):
                for column in range(2):
                    ax.text(
                        column,
                        row,
                        str(matrix[row, column]),
                        ha="center",
                        va="center",
                        color="black",
                    )

            self.matrix_canvas.draw_idle()
        else:
            self.show_chart_message(
                self.matrix_figure,
                self.matrix_canvas,
                "Матрица ошибок недоступна.",
            )

        self.update_roc_chart(best_metrics)
        self.update_probability_chart(best_metrics)

    def get_test_probabilities(self, best_metrics):
        """
        Возвращает вероятности класса DEFECT.

        Для отдельных Pipeline и EnsembleModel определяется
        фактический индекс класса 1 через classes_.
        """

        probabilities = best_metrics.get("probabilities")

        if probabilities is None:
            return None

        try:
            probabilities = np.asarray(
                probabilities,
                dtype=float
            )
        except (TypeError, ValueError):
            return None

        if probabilities.ndim == 1:
            defect_probabilities = probabilities

        elif (
            probabilities.ndim == 2
            and probabilities.shape[1] >= 2
        ):
            class_index = None

            model = getattr(
                self.trainer,
                "best_model_object",
                None,
            )

            classes = getattr(
                model,
                "classes_",
                None,
            )

            if classes is not None:
                classes = list(classes)

                if 1 in classes:
                    class_index = classes.index(1)

            # ModelTrainer обучает обе модели на классах 0 и 1.
            # Если classes_ недоступен, используется стандартный
            # порядок sklearn: [0, 1].
            if class_index is None:
                class_index = 1

            if class_index >= probabilities.shape[1]:
                return None

            defect_probabilities = probabilities[:, class_index]

        else:
            return None

        if not np.isfinite(defect_probabilities).all():
            return None

        if (
            (defect_probabilities < 0).any()
            or (defect_probabilities > 1).any()
        ):
            return None

        return defect_probabilities

    def update_roc_chart(self, best_metrics):
        dataframe = self.dataset_info.get("test_dataframe")

        probabilities = self.get_test_probabilities(best_metrics)

        if dataframe is None or probabilities is None:
            self.show_chart_message(
                self.roc_figure,
                self.roc_canvas,
                "Недостаточно данных для построения ROC-кривой.",
            )
            return

        if "target" not in dataframe.columns:
            self.show_chart_message(
                self.roc_figure,
                self.roc_canvas,
                "В тестовой выборке отсутствует target.",
            )
            return

        y_true = pd.to_numeric(
            dataframe["target"],
            errors="coerce"
        ).to_numpy()

        if len(y_true) != len(probabilities):
            self.show_chart_message(
                self.roc_figure,
                self.roc_canvas,
                "Количество прогнозов не совпадает с размером Test.",
            )
            return

        if pd.isna(y_true).any() or len(np.unique(y_true)) < 2:
            self.show_chart_message(
                self.roc_figure,
                self.roc_canvas,
                "Для ROC-кривой необходимы оба класса.",
            )
            return

        fpr, tpr, _ = roc_curve(
            y_true.astype(int),
            probabilities,
            pos_label=1,
        )

        roc_auc = auc(fpr, tpr)

        ax = self.create_axes(self.roc_figure)

        ax.plot(
            fpr,
            tpr,
            label=f"ROC-AUC = {roc_auc:.4f}",
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            label="Случайная классификация",
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC-кривая на Test")
        ax.legend(loc="lower right")

        self.roc_canvas.draw_idle()

    def update_probability_chart(self, best_metrics):
        dataframe = self.dataset_info.get("test_dataframe")

        probabilities = self.get_test_probabilities(best_metrics)

        if dataframe is None or probabilities is None:
            self.show_chart_message(
                self.probability_figure,
                self.probability_canvas,
                "Вероятности классификации недоступны.",
            )
            return

        if "target" not in dataframe.columns:
            self.show_chart_message(
                self.probability_figure,
                self.probability_canvas,
                "В тестовой выборке отсутствует target.",
            )
            return

        if len(dataframe) != len(probabilities):
            self.show_chart_message(
                self.probability_figure,
                self.probability_canvas,
                "Количество вероятностей не совпадает с размером Test.",
            )
            return

        y_true = pd.to_numeric(
            dataframe["target"],
            errors="coerce"
        ).to_numpy()

        if pd.isna(y_true).any():
            self.show_chart_message(
                self.probability_figure,
                self.probability_canvas,
                "В тестовой выборке обнаружены некорректные метки.",
            )
            return

        good_probabilities = probabilities[y_true == 0]
        defect_probabilities = probabilities[y_true == 1]

        ax = self.create_axes(self.probability_figure)

        if len(good_probabilities):
            ax.hist(
                good_probabilities,
                bins=20,
                alpha=0.65,
                label="Фактический GOOD",
            )

        if len(defect_probabilities):
            ax.hist(
                defect_probabilities,
                bins=20,
                alpha=0.65,
                label="Фактический DEFECT",
            )

        ax.set_xlabel("Вероятность DEFECT")
        ax.set_ylabel("Количество изделий")
        ax.set_title("Распределение вероятностей на Test")
        ax.set_xlim(0, 1)

        if len(good_probabilities) or len(defect_probabilities):
            ax.legend()

        self.probability_canvas.draw_idle()

    # =====================================================
    # АНАЛИЗ ОШИБОК
    # =====================================================

    def update_error_charts(self):
        test_results = self.metrics.get("test_results", {})
        best_metrics = test_results.get("metrics", {})

        dataframe = self.dataset_info.get("test_dataframe")

        if dataframe is None or dataframe.empty:
            self.errors_summary.setText(
                "Тестовая выборка отсутствует."
            )
            return

        predictions = best_metrics.get("predictions")

        if predictions is None:
            self.errors_summary.setText(
                "Прогнозы выбранной модели недоступны."
            )
            return

        predictions = np.asarray(
            predictions,
            dtype=int
        ).reshape(-1)

        if "target" not in dataframe.columns:
            self.errors_summary.setText(
                "В тестовой выборке отсутствует target."
            )
            return

        y_true = pd.to_numeric(
            dataframe["target"],
            errors="coerce"
        ).to_numpy()

        if pd.isna(y_true).any():
            self.errors_summary.setText(
                "В тестовой выборке обнаружены некорректные метки."
            )
            return

        y_true = y_true.astype(int)

        if len(predictions) != len(y_true):
            self.errors_summary.setText(
                "Количество прогнозов не совпадает с размером Test."
            )
            return

        fp_mask = (y_true == 0) & (predictions == 1)
        fn_mask = (y_true == 1) & (predictions == 0)

        fp_count = int(fp_mask.sum())
        fn_count = int(fn_mask.sum())

        self.errors_summary.setText(
            f"False Positive: {fp_count} — годные изделия "
            "ошибочно классифицированы как DEFECT.\n"
            f"False Negative: {fn_count} — дефектные изделия "
            "ошибочно классифицированы как GOOD.\n"
            f"Всего ошибок: {fp_count + fn_count}"
        )

        # График количества ошибок

        ax = self.create_axes(self.error_type_figure)

        error_counts = [fp_count, fn_count]

        bars = ax.bar(
            ["False Positive", "False Negative"],
            error_counts,
        )

        ax.set_title("Типы ошибок классификации")
        ax.set_ylabel("Количество ошибок")

        for bar, value in zip(bars, error_counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                str(value),
                ha="center",
                va="bottom",
            )

        self.error_type_canvas.draw_idle()

        # Формирование таблицы ошибок по позициям,
        # а не по индексам DataFrame.
        # Это исключает ошибки при повторяющихся индексах.

        error_mask = fp_mask | fn_mask
        error_positions = np.flatnonzero(error_mask)

        if len(error_positions) == 0:
            self.errors_summary.setText(
                self.errors_summary.text()
                + "\nОшибок классификации на Test не обнаружено."
            )

            self.show_chart_message(
                self.error_product_figure,
                self.error_product_canvas,
                "Ошибок классификации на Test не обнаружено.",
            )

            self.error_table.setRowCount(0)
            return

        error_dataframe = dataframe.iloc[
            error_positions
        ].copy()

        error_dataframe["prediction"] = predictions[
            error_positions
        ]

        error_dataframe["error_type"] = np.where(
            fp_mask[error_positions],
            "False Positive",
            "False Negative",
        )

        # Ошибки по изделиям

        product_errors = (
            error_dataframe
            .groupby(["product_id", "error_type"])
            .size()
            .unstack(fill_value=0)
        )

        product_errors = product_errors.reindex(
            columns=["False Positive", "False Negative"],
            fill_value=0,
        )

        ax = self.create_axes(self.error_product_figure)

        product_errors.plot(
            kind="bar",
            ax=ax,
        )

        ax.set_title("Ошибки по изделиям")
        ax.set_xlabel("Изделие")
        ax.set_ylabel("Количество ошибок")
        ax.tick_params(axis="x", rotation=45)
        ax.legend(title="Тип ошибки")

        self.error_product_canvas.draw_idle()

        # Вероятности DEFECT для таблицы ошибок

        probabilities = self.get_test_probabilities(best_metrics)

        probabilities_available = (
            probabilities is not None
            and len(probabilities) == len(dataframe)
        )

        rows = []

        for position in error_positions:
            row = dataframe.iloc[position]

            probability = (
                probabilities[position]
                if probabilities_available
                else None
            )

            rows.append([
                row.get("product_name", row["product_id"]),
                row["experiment_id"],
                "GOOD" if y_true[position] == 0 else "DEFECT",
                "GOOD" if predictions[position] == 0 else "DEFECT",
                "False Positive" if fp_mask[position] else "False Negative",
                self.format_value(probability),
            ])

        self.set_table_data(self.error_table, rows)

    # =====================================================
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
    # =====================================================

    @staticmethod
    def format_value(value):
        if value is None:
            return "—"

        try:
            if pd.isna(value):
                return "—"

            return f"{float(value):.4f}"

        except (TypeError, ValueError):
            return str(value)

    @staticmethod
    def show_chart_message(figure, canvas, message):
        figure.clear()
        figure.patch.set_facecolor("white")

        ax = figure.add_subplot(111)
        ax.set_facecolor("white")

        ax.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            wrap=True,
        )

        ax.set_axis_off()
        canvas.draw_idle()
