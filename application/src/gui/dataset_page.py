
import json
from pathlib import Path

import pandas as pd

from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QFileDialog,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QScrollArea,
    QProgressBar,
    QSizePolicy,
    QTabWidget,
)
from PySide6.QtCore import Qt, QThread, Signal

from application.src.quality.dataset_builder import DatasetBuilder
from application.src.quality.model_trainer import ModelTrainer
from application.src.gui.analytics_page import AnalyticsPage


class DatasetTrainingWorker(QThread):
    """Формирование датасета или обучение моделей в отдельном потоке."""

    completed = Signal(object, object, object, object)
    failed = Signal(str)

    def __init__(
        self,
        builder=None,
        dataset_info=None,
        train_model=False,
        parent=None,
    ):
        super().__init__(parent)

        self.builder = builder
        self.dataset_info = dataset_info
        self.train_model = train_model

    def run(self):
        try:
            if self.builder is None:
                self.builder = DatasetBuilder()

            if self.dataset_info is None:
                self.dataset_info = self.builder.build_dataset()

            trainer = None
            metrics = None

            if self.train_model:
                trainer = ModelTrainer(
                    dataset_builder=self.builder
                )

                metrics = trainer.train(
                    train_dataframe=self.dataset_info[
                        "train_dataframe"
                    ],
                    test_dataframe=self.dataset_info[
                        "test_dataframe"
                    ],
                    validation_dataframe=self.dataset_info[
                        "validation_dataframe"
                    ],
                    dataset_id=self.dataset_info.get("dataset_id"),
                )

            self.completed.emit(
                self.builder,
                self.dataset_info,
                trainer,
                metrics,
            )

        except Exception as error:
            self.failed.emit(str(error))


class DatasetPage(QWidget):
    """Формирование датасета, обучение и анализ ML-моделей."""

    analytics_updated = Signal(object, object, object)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.builder = None
        self.dataset_info = None
        self.trainer = None

        self.worker = None
        self._analytics_loaded = False

        self.build_ui()

    # =====================================================
    # ПОСТРОЕНИЕ ИНТЕРФЕЙСА
    # =====================================================

    def build_ui(self):
        page_layout = QVBoxLayout(self)
        page_layout.setContentsMargins(6, 6, 6, 6)

        # Внутренние вкладки страницы обучения.
        self.inner_tabs = QTabWidget()

        # =================================================
        # ВКЛАДКА 1. ОБУЧЕНИЕ
        # =================================================

        self.training_tab = QWidget()

        training_tab_layout = QVBoxLayout(
            self.training_tab
        )

        training_tab_layout.setContentsMargins(
            0, 0, 0, 0
        )

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)

        content = QWidget()
        root = QVBoxLayout(content)

        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        title = QLabel(
            "Обучение и анализ ML-моделей"
        )

        title.setStyleSheet(
            "font-size: 22px; font-weight: bold; padding: 8px;"
        )

        root.addWidget(title)

        description = QLabel(
            "Формирование экспериментального датасета, "
            "сравнение алгоритмов машинного обучения и "
            "оценка качества прогнозирования изделий."
        )

        description.setWordWrap(True)
        root.addWidget(description)

        # -------------------------------------------------
        # 1. СОСТАВ ДАТАСЕТА
        # -------------------------------------------------

        dataset_group = QGroupBox(
            "Состав экспериментального датасета"
        )

        dataset_layout = QVBoxLayout(dataset_group)

        self.total_label = QLabel(
            "Записей в датасете: 0"
        )

        self.experiments_label = QLabel(
            "Независимых экспериментов: 0"
        )

        self.products_label = QLabel(
            "Количество изделий: 0"
        )

        self.features_label = QLabel(
            "Количество признаков: 0"
        )

        self.classes_label = QLabel(
            "GOOD: 0 | DEFECT: 0"
        )

        self.process_features_label = QLabel(
            "Технологические признаки: не определены"
        )

        self.process_features_label.setWordWrap(True)

        for label in (
            self.total_label,
            self.experiments_label,
            self.products_label,
            self.features_label,
            self.classes_label,
            self.process_features_label,
        ):
            dataset_layout.addWidget(label)

        root.addWidget(dataset_group)

        # -------------------------------------------------
        # 2. РАЗДЕЛЕНИЕ НА ВЫБОРКИ
        # -------------------------------------------------

        split_group = QGroupBox(
            "Разделение по независимым экспериментам"
        )

        split_layout = QVBoxLayout(split_group)

        self.split_label = QLabel(
            "Датасет ещё не сформирован."
        )

        self.split_label.setWordWrap(True)

        self.split_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        split_layout.addWidget(self.split_label)

        root.addWidget(split_group)

        # -------------------------------------------------
        # 3. УПРАВЛЕНИЕ ДАТАСЕТОМ
        # -------------------------------------------------

        dataset_control_group = QGroupBox(
            "Подготовка данных"
        )

        dataset_control_layout = QHBoxLayout(
            dataset_control_group
        )

        self.build_button = QPushButton(
            "Сформировать датасет"
        )

        self.build_button.clicked.connect(
            self.build_dataset
        )

        self.export_button = QPushButton(
            "Экспортировать выборки"
        )

        self.export_button.setEnabled(False)

        self.export_button.clicked.connect(
            self.export_dataset
        )

        dataset_control_layout.addWidget(
            self.build_button
        )

        dataset_control_layout.addWidget(
            self.export_button
        )

        dataset_control_layout.addStretch()

        root.addWidget(dataset_control_group)

        # -------------------------------------------------
        # 4. ОБУЧЕНИЕ МОДЕЛЕЙ
        # -------------------------------------------------

        training_group = QGroupBox(
            "Обучение и сравнение моделей"
        )

        training_layout = QVBoxLayout(training_group)

        training_buttons = QHBoxLayout()

        self.train_button = QPushButton(
            "Обучить и сравнить модели"
        )

        self.train_button.setEnabled(False)

        self.train_button.clicked.connect(
            self.train_models
        )

        training_buttons.addWidget(
            self.train_button
        )

        training_buttons.addStretch()

        training_layout.addLayout(training_buttons)

        self.training_status = QLabel(
            "Сначала сформируйте датасет."
        )

        self.training_status.setWordWrap(True)

        training_layout.addWidget(
            self.training_status
        )

        self.training_progress = QProgressBar()

        self.training_progress.setRange(0, 0)
        self.training_progress.setTextVisible(False)
        self.training_progress.hide()

        training_layout.addWidget(
            self.training_progress
        )

        root.addWidget(training_group)

        # -------------------------------------------------
        # 5. СРАВНЕНИЕ МОДЕЛЕЙ
        # -------------------------------------------------

        comparison_group = QGroupBox(
            "Сравнение моделей на Validation"
        )

        comparison_layout = QVBoxLayout(comparison_group)

        comparison_description = QLabel(
            "Лучшая модель выбирается по F1-score "
            "на валидационной выборке. "
            "Тестовая выборка при выборе модели не используется."
        )

        comparison_description.setWordWrap(True)

        comparison_layout.addWidget(comparison_description)

        self.comparison_table = QTableWidget()

        self.configure_table(
            self.comparison_table
        )

        self.comparison_table.setColumnCount(6)

        self.comparison_table.setHorizontalHeaderLabels([
            "Модель",
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "ROC-AUC",
        ])

        self.comparison_table.setMinimumHeight(190)

        comparison_header = (
            self.comparison_table.horizontalHeader()
        )

        comparison_header.setSectionResizeMode(
            0,
            QHeaderView.ResizeMode.Stretch
        )

        for column in range(1, 6):
            comparison_header.setSectionResizeMode(
                column,
                QHeaderView.ResizeMode.ResizeToContents
            )

        comparison_layout.addWidget(
            self.comparison_table
        )

        self.best_model_label = QLabel(
            "Лучшая модель ещё не определена."
        )

        self.best_model_label.setWordWrap(True)

        comparison_layout.addWidget(
            self.best_model_label
        )

        root.addWidget(comparison_group)

        # -------------------------------------------------
        # 6. ИТОГОВАЯ ОЦЕНКА НА TEST
        # -------------------------------------------------

        test_group = QGroupBox(
            "Итоговая оценка выбранной модели на Test"
        )

        test_layout = QVBoxLayout(test_group)

        self.test_metrics_label = QLabel(
            "Результаты появятся после обучения."
        )

        self.test_metrics_label.setWordWrap(True)

        test_layout.addWidget(
            self.test_metrics_label
        )

        self.confusion_label = QLabel(
            "Матрица ошибок ещё не сформирована."
        )

        self.confusion_label.setWordWrap(True)

        self.confusion_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        test_layout.addWidget(
            self.confusion_label
        )

        root.addWidget(test_group)

        # -------------------------------------------------
        # 7. МЕТРИКИ ПО ИЗДЕЛИЯМ
        # -------------------------------------------------

        product_metrics_group = QGroupBox(
            "Результаты тестирования по каждому изделию"
        )

        product_metrics_layout = QVBoxLayout(
            product_metrics_group
        )

        product_metrics_description = QLabel(
            "Оценка проводится отдельно для каждого изделия "
            "из тестовой выборки. Если в выборке отсутствует "
            "один из классов, ROC-AUC для этого изделия не рассчитывается."
        )

        product_metrics_description.setWordWrap(True)

        product_metrics_layout.addWidget(
            product_metrics_description
        )

        self.product_metrics_table = QTableWidget()

        self.configure_table(
            self.product_metrics_table
        )

        self.product_metrics_table.setColumnCount(9)

        self.product_metrics_table.setHorizontalHeaderLabels([
            "Изделие",
            "Записей",
            "GOOD",
            "DEFECT",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
        ])

        self.product_metrics_table.setMinimumHeight(180)

        product_header = (
            self.product_metrics_table.horizontalHeader()
        )

        product_header.setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )

        product_header.setMinimumSectionSize(85)

        product_metrics_layout.addWidget(
            self.product_metrics_table
        )

        root.addWidget(product_metrics_group)

        # -------------------------------------------------
        # 8. ПРОСМОТР ДАТАСЕТА
        # -------------------------------------------------

        preview_group = QGroupBox(
            "Предварительный просмотр датасета"
        )

        preview_layout = QVBoxLayout(preview_group)

        preview_info = QLabel(
            "Первые 20 записей сформированного датасета. "
            "Измеренные характеристики не используются "
            "в качестве признаков модели."
        )

        preview_info.setWordWrap(True)

        preview_layout.addWidget(preview_info)

        self.dataset_table = QTableWidget()

        self.configure_table(
            self.dataset_table
        )

        self.dataset_table.setMinimumHeight(350)

        self.dataset_table.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        self.dataset_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )

        preview_layout.addWidget(
            self.dataset_table
        )

        root.addWidget(preview_group)

        # -------------------------------------------------
        # 9. СОСТОЯНИЕ СИСТЕМЫ
        # -------------------------------------------------

        self.result_label = QLabel(
            "Ожидание формирования датасета."
        )

        self.result_label.setWordWrap(True)

        root.addWidget(self.result_label)

        root.addStretch()

        self.scroll_area.setWidget(content)

        training_tab_layout.addWidget(
            self.scroll_area
        )

        self.inner_tabs.addTab(
            self.training_tab,
            "Обучение"
        )

        # =================================================
        # ВКЛАДКА 2. АНАЛИТИКА ML
        # =================================================

        self.analytics_page = AnalyticsPage(self)

        self.analytics_updated.connect(
            self.analytics_page.update_data
        )

        self.inner_tabs.addTab(
            self.analytics_page,
            "Аналитика ML"
        )

        # Загрузка сохранённых данных при переходе
        # на вкладку аналитики.
        self.inner_tabs.currentChanged.connect(
            self.on_inner_tab_changed
        )

        page_layout.addWidget(
            self.inner_tabs
        )

    # =====================================================
    # НАСТРОЙКА ТАБЛИЦ
    # =====================================================

    @staticmethod
    def configure_table(table):
        table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        table.setAlternatingRowColors(True)
        table.setWordWrap(False)

        table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        table.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )

        table.verticalHeader().setDefaultSectionSize(28)

    # =====================================================
    # ЗАГРУЗКА СОХРАНЁННЫХ ДАННЫХ ДЛЯ АНАЛИТИКИ
    # =====================================================

    def on_inner_tab_changed(self, index):
        """Загружает сохранённую аналитику только при первом открытии."""

        if (
            self.inner_tabs.widget(index) == self.analytics_page
            and not self._analytics_loaded
        ):
            self.load_saved_analytics()

    def load_saved_analytics(self):
        """
        Загружает существующий датасет и результаты обучения.

        Не формирует новый датасет и не запускает обучение.
        """

        if self.worker is not None:
            return

        try:
            builder = DatasetBuilder()

            # -------------------------------------------------
            # 1. ЗАГРУЗКА СОХРАНЁННОГО ДАТАСЕТА
            # -------------------------------------------------

            dataset_info = builder.load_saved_dataset()

            if dataset_info is None:
                self._analytics_loaded = True
                self.builder = None
                self.dataset_info = None
                self.trainer = None

                self.analytics_page.update_data(
                    None,
                    None,
                    None
                )

                self.training_status.setText(
                    "Сохранённый датасет не найден. "
                    "Для построения аналитики сначала "
                    "сформируйте датасет."
                )

                self.result_label.setText(
                    "Нет сохранённых данных для аналитики."
                )

                self.train_button.setEnabled(False)
                self.export_button.setEnabled(False)

                return

            self.builder = builder
            self.dataset_info = dataset_info

            self.update_dataset_statistics()
            self.update_dataset_table()

            self.train_button.setEnabled(True)
            self.export_button.setEnabled(True)

            # -------------------------------------------------
            # 2. ПУТИ К СОХРАНЁННЫМ РЕЗУЛЬТАТАМ
            # -------------------------------------------------

            report_path = (
                builder.output_dir / "model_comparison.json"
            )

            comparison_path = (
                builder.output_dir / "model_comparison.csv"
            )

            # -------------------------------------------------
            # 3. ПРОВЕРКА НАЛИЧИЯ ОТЧЁТА
            # -------------------------------------------------

            if not report_path.is_file():
                self.analytics_page.update_data(
                    dataset_info,
                    None,
                    None
                )

                self.training_status.setText(
                    "Сохранённый датасет загружен. "
                    "Результаты обучения отсутствуют. "
                    "Для полной аналитики необходимо обучить модели."
                )

                self.result_label.setText(
                    "Данные датасета восстановлены из предыдущего запуска."
                )

                self._analytics_loaded = True
                return

            with open(
                report_path,
                "r",
                encoding="utf-8"
            ) as file:
                report = json.load(file)

            if not isinstance(report, dict):
                raise ValueError(
                    "Файл model_comparison.json имеет "
                    "некорректную структуру."
                )

            # -------------------------------------------------
            # 4. ПРОВЕРКА СВЯЗИ ДАТАСЕТА И МОДЕЛИ
            # -------------------------------------------------

            dataset_id = dataset_info.get("dataset_id")
            model_dataset_id = report.get("dataset_id")

            if (
                not dataset_id
                or not model_dataset_id
                or str(dataset_id) != str(model_dataset_id)
            ):
                self.analytics_page.update_data(
                    dataset_info,
                    None,
                    None
                )

                self.training_status.setText(
                    "Датасет загружен, но сохранённые результаты "
                    "обучения отсутствуют или относятся к другой "
                    "версии датасета. Для полной аналитики "
                    "необходимо обучить модели на текущем датасете."
                )

                self.result_label.setText(
                    "Доступна аналитика датасета. "
                    "Результаты старого обучения не используются."
                )

                self._analytics_loaded = True
                return

            # -------------------------------------------------
            # 5. ПРОВЕРКА НАЛИЧИЯ TEST-РЕЗУЛЬТАТОВ
            # -------------------------------------------------

            test_results = report.get("test_results")

            if (
                not isinstance(test_results, dict)
                or not isinstance(
                    test_results.get("metrics"),
                    dict
                )
            ):
                self.analytics_page.update_data(
                    dataset_info,
                    None,
                    None
                )

                self.training_status.setText(
                    "Датасет загружен, но результаты тестирования "
                    "модели отсутствуют. Необходимо повторно "
                    "обучить модели."
                )

                self._analytics_loaded = True
                return

            # -------------------------------------------------
            # 6. ВОССТАНОВЛЕНИЕ СРАВНЕНИЯ МОДЕЛЕЙ
            # -------------------------------------------------

            comparison = pd.DataFrame()

            if comparison_path.is_file():
                comparison = pd.read_csv(
                    comparison_path,
                    encoding="utf-8-sig"
                )

            # В model_comparison.json ключ "models" — словарь, а не список.
            # Если CSV отсутствует или неполон, восстанавливаем таблицу из JSON.
            required_comparison_columns = {
                "model", "accuracy", "precision", "recall", "f1"
            }

            if (
                comparison.empty
                or not required_comparison_columns.issubset(comparison.columns)
            ):
                saved_models = report.get("models", {})

                if isinstance(saved_models, dict) and saved_models:
                    comparison = pd.DataFrame([
                        {"model": model_name, **model_metrics}
                        for model_name, model_metrics in saved_models.items()
                        if isinstance(model_metrics, dict)
                    ])

            if comparison.empty:
                raise ValueError(
                    "В сохранённом отчёте отсутствуют данные сравнения моделей."
                )

            # -------------------------------------------------
            # 7. ВОССТАНОВЛЕНИЕ СЛОВАРЯ МЕТРИК
            # -------------------------------------------------

            saved_models = report.get("models", {})
            if not isinstance(saved_models, dict):
                saved_models = {}

            best_model_name = report.get("best_model")
            best_validation_metrics = saved_models.get(
                best_model_name,
                {}
            )

            best_metrics = test_results.get("metrics", {})
            test_dataframe = dataset_info.get("test_dataframe")

            if test_dataframe is None:
                raise ValueError(
                    "В сохранённом датасете отсутствует тестовая выборка."
                )

            predictions = best_metrics.get("predictions")
            probabilities = best_metrics.get("probabilities")

            if predictions is None or probabilities is None:
                raise ValueError(
                    "Сохранённый отчёт не содержит прогнозов или вероятностей "
                    "для тестовой выборки. Для восстановления полной аналитики "
                    "необходимо повторно обучить модель."
                )

            if len(predictions) != len(test_dataframe):
                raise ValueError(
                    "Количество сохранённых прогнозов не совпадает "
                    "с количеством записей Test."
                )

            if len(probabilities) != len(test_dataframe):
                raise ValueError(
                    "Количество сохранённых вероятностей не совпадает "
                    "с количеством записей Test."
                )

            metrics = {
                "results": saved_models,
                "comparison": comparison,
                "best_model": best_model_name,
                "best_threshold": report.get("best_threshold"),
                "best_validation_metrics": best_validation_metrics,
                "selection_metric": report.get("selection_metric"),
                "test_results": test_results,
            }

            # -------------------------------------------------
            # 8. ПЕРЕДАЧА ДАННЫХ В АНАЛИТИКУ
            # -------------------------------------------------

            self.show_training_results(metrics)

            self.analytics_page.update_data(
                dataset_info,
                metrics,
                None
            )

            self._analytics_loaded = True

            self.training_status.setText(
                "Сохранённый датасет и результаты обучения "
                "успешно загружены."
            )

            self.result_label.setText(
                "Аналитика восстановлена из данных предыдущего запуска. "
                "Повторное формирование датасета и обучение не выполнялись."
            )

        except Exception as error:
            self._analytics_loaded = True
            self.analytics_page.update_data(
                None,
                None,
                None
            )

            self.training_status.setText(
                "Не удалось загрузить сохранённые данные аналитики."
            )

            self.result_label.setText(
                f"Ошибка загрузки аналитики: {error}"
            )

            QMessageBox.warning(
                self,
                "Ошибка загрузки аналитики",
                str(error)
            )

    # =====================================================
    # ЗАПУСК ФОНОВОЙ ОПЕРАЦИИ
    # =====================================================

    def start_worker(
        self,
        builder=None,
        dataset_info=None,
        train_model=False,
    ):
        if self.worker is not None:
            return

        self.build_button.setEnabled(False)
        self.train_button.setEnabled(False)
        self.export_button.setEnabled(False)

        self.training_progress.show()

        if train_model:
            self.training_status.setText(
                "Выполняется обучение четырёх моделей. "
                "Не закрывайте приложение."
            )
        else:
            self.training_status.setText(
                "Формируется датасет и выполняется "
                "разделение на Train, Validation и Test."
            )

        self.result_label.setText(
            "Операция выполняется в фоновом потоке."
        )

        self.worker = DatasetTrainingWorker(
            builder=builder,
            dataset_info=dataset_info,
            train_model=train_model,
            parent=self,
        )

        self.worker.completed.connect(
            self.on_worker_completed
        )

        self.worker.failed.connect(
            self.on_worker_failed
        )

        self.worker.finished.connect(
            self.on_worker_finished
        )

        self.worker.start()

    # =====================================================
    # ФОРМИРОВАНИЕ ДАТАСЕТА
    # =====================================================

    def build_dataset(self):
        if self.worker is not None:
            return

        self._analytics_loaded = False
        self.analytics_updated.emit(None, None, None)

        self.trainer = None
        self.dataset_info = None
        self.builder = None

        self.clear_training_results()

        self.start_worker(
            train_model=False
        )

    # =====================================================
    # ОБУЧЕНИЕ МОДЕЛЕЙ
    # =====================================================

    def train_models(self):
        if self.worker is not None:
            return

        if self.builder is None or self.dataset_info is None:
            QMessageBox.information(
                self,
                "Обучение моделей",
                "Сначала сформируйте датасет."
            )
            return

        self.trainer = None
        self._analytics_loaded = False
        self.clear_training_results()

        self.analytics_updated.emit(
            self.dataset_info,
            None,
            None
        )

        self.start_worker(
            builder=self.builder,
            dataset_info=self.dataset_info,
            train_model=True,
        )

    # =====================================================
    # ОБРАБОТКА УСПЕШНОГО ЗАВЕРШЕНИЯ
    # =====================================================

    def on_worker_completed(
        self,
        builder,
        dataset_info,
        trainer,
        metrics,
    ):
        self.builder = builder
        self.dataset_info = dataset_info
        self.trainer = trainer

        self.update_dataset_statistics()
        self.update_dataset_table()

        if metrics is not None:
            self.show_training_results(metrics)

            self.training_status.setText(
                "Обучение завершено успешно.\n"
                f"Основная модель системы: {metrics['best_model']}"
            )

            self.result_label.setText(
                "Все алгоритмы обучены и сравнены. "
                "Лучшая модель сохранена в data/model/best_model.joblib."
            )

        else:
            self.training_status.setText(
                "Датасет сформирован и сохранён."
            )

            self.result_label.setText(
                "Теперь можно запустить обучение и сравнение моделей."
            )

        self.analytics_updated.emit(
            self.dataset_info,
            metrics,
            self.trainer
        )
        self._analytics_loaded = True

        self.train_button.setEnabled(True)
        self.export_button.setEnabled(True)

    # =====================================================
    # ОБРАБОТКА ОШИБКИ
    # =====================================================

    def on_worker_failed(self, error_message):
        self.training_status.setText(
            "Операция завершилась с ошибкой."
        )

        self.result_label.setText(
            "Не удалось выполнить операцию."
        )

        QMessageBox.critical(
            self,
            "Ошибка",
            error_message,
        )

    # =====================================================
    # ЗАВЕРШЕНИЕ ПОТОКА
    # =====================================================

    def on_worker_finished(self):
        self.worker = None

        self.training_progress.hide()

        self.build_button.setEnabled(True)

        self.train_button.setEnabled(
            self.dataset_info is not None
        )

        self.export_button.setEnabled(
            self.dataset_info is not None
        )

    # =====================================================
    # СТАТИСТИКА ДАТАСЕТА
    # =====================================================

    def update_dataset_statistics(self):
        info = self.dataset_info

        self.total_label.setText(
            f"Записей в датасете: {info['total']}"
        )

        self.experiments_label.setText(
            f"Независимых экспериментов: {info['experiments']}"
        )

        self.products_label.setText(
            f"Количество изделий: {info['products']}"
        )

        self.features_label.setText(
            f"Количество признаков: {info['features']}"
        )

        self.classes_label.setText(
            f"GOOD: {info['good']} | DEFECT: {info['defect']}"
        )

        self.process_features_label.setText(
            "Технологические признаки: "
            + ", ".join(info["process_features"])
        )

        self.split_label.setText(
            "Train:\n"
            f"  Записей: {info['train']}\n"
            f"  Экспериментов: {info['train_experiments']}\n"
            f"  GOOD: {info['train_good']}\n"
            f"  DEFECT: {info['train_defect']}\n\n"
            "Validation:\n"
            f"  Записей: {info['validation']}\n"
            f"  Экспериментов: {info['validation_experiments']}\n"
            f"  GOOD: {info['validation_good']}\n"
            f"  DEFECT: {info['validation_defect']}\n\n"
            "Test:\n"
            f"  Записей: {info['test']}\n"
            f"  Экспериментов: {info['test_experiments']}\n"
            f"  GOOD: {info['test_good']}\n"
            f"  DEFECT: {info['test_defect']}"
        )

    # =====================================================
    # ПРОСМОТР ДАТАСЕТА
    # =====================================================

    def update_dataset_table(self):
        dataframe = self.dataset_info["dataframe"]

        if dataframe is None or dataframe.empty:
            self.dataset_table.clear()
            self.dataset_table.setRowCount(0)
            self.dataset_table.setColumnCount(0)
            return

        preview = dataframe.head(20)

        self.fill_dataframe_table(
            self.dataset_table,
            preview,
        )

    # =====================================================
    # ЗАПОЛНЕНИЕ ТАБЛИЦЫ DATAFRAME
    # =====================================================

    @staticmethod
    def fill_dataframe_table(table, dataframe):
        if dataframe is None or dataframe.empty:
            table.clear()
            table.setRowCount(0)
            table.setColumnCount(0)
            return

        table.setUpdatesEnabled(False)

        try:
            table.clear()

            table.setRowCount(len(dataframe))
            table.setColumnCount(len(dataframe.columns))

            table.setHorizontalHeaderLabels(
                [str(column) for column in dataframe.columns]
            )

            for row_index, row in enumerate(
                dataframe.itertuples(index=False, name=None)
            ):
                for column_index, value in enumerate(row):
                    if pd.isna(value):
                        value_text = ""

                    elif isinstance(value, float):
                        value_text = f"{value:.4f}"

                    else:
                        value_text = str(value)

                    item = QTableWidgetItem(value_text)

                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignCenter
                    )

                    table.setItem(
                        row_index,
                        column_index,
                        item,
                    )

        finally:
            table.setUpdatesEnabled(True)

        table.resizeColumnsToContents()

    # =====================================================
    # СРАВНЕНИЕ МОДЕЛЕЙ
    # =====================================================

    def show_training_results(self, metrics):
        comparison = metrics["comparison"]

        self.comparison_table.setRowCount(
            len(comparison)
        )

        for row_index, row in comparison.iterrows():
            values = [
                str(row["model"]),
                self.format_metric(row["accuracy"]),
                self.format_metric(row["precision"]),
                self.format_metric(row["recall"]),
                self.format_metric(row["f1"]),
                self.format_metric(row["roc_auc"]),
            ]

            for column_index, value in enumerate(values):
                item = QTableWidgetItem(value)

                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                self.comparison_table.setItem(
                    row_index,
                    column_index,
                    item,
                )

            if row["model"] == metrics["best_model"]:
                for column_index in range(6):
                    item = self.comparison_table.item(
                        row_index,
                        column_index
                    )

                    if item is not None:
                        item.setBackground(
                            Qt.GlobalColor.darkGreen
                        )

        self.comparison_table.resizeColumnsToContents()

        best_metrics = metrics["best_validation_metrics"]

        self.best_model_label.setText(
            f"Выбранная модель: {metrics['best_model']}\n"
            "Критерий выбора: F1-score на Validation\n"
            f"Validation F1: {best_metrics['f1']:.4f}"
        )

        self.show_test_metrics(
            metrics["test_results"]
        )

    # =====================================================
    # МЕТРИКИ TEST
    # =====================================================

    def show_test_metrics(self, test_results):
        best_metrics = test_results["metrics"]

        self.test_metrics_label.setText(
            f"Выбранная модель: {test_results['best_model']}\n\n"
            f"Accuracy: {best_metrics['accuracy']:.4f}\n"
            f"Precision (DEFECT): {best_metrics['precision']:.4f}\n"
            f"Recall (DEFECT): {best_metrics['recall']:.4f}\n"
            f"F1-score (DEFECT): {best_metrics['f1']:.4f}\n"
            f"ROC-AUC: {self.format_metric(best_metrics['roc_auc'])}"
        )

        matrix = best_metrics["confusion_matrix"]

        tn = matrix[0][0]
        fp = matrix[0][1]
        fn = matrix[1][0]
        tp = matrix[1][1]

        self.confusion_label.setText(
            "Матрица ошибок:\n\n"
            "                         Прогноз GOOD    Прогноз DEFECT\n"
            f"Факт GOOD:                  {tn}                  {fp}\n"
            f"Факт DEFECT:                {fn}                  {tp}\n\n"
            f"Верно определено GOOD: {tn}\n"
            f"Ошибочно определено GOOD как DEFECT: {fp}\n"
            f"Пропущено дефектных изделий: {fn}\n"
            f"Верно определено DEFECT: {tp}"
        )

        self.show_product_metrics(
            best_metrics.get("per_product", {})
        )

    # =====================================================
    # МЕТРИКИ ПО ИЗДЕЛИЯМ
    # =====================================================

    def show_product_metrics(self, product_metrics):
        self.product_metrics_table.setRowCount(
            len(product_metrics)
        )

        for row_index, (product_id, data) in enumerate(
            product_metrics.items()
        ):
            values = [
                str(product_id),
                str(data["records"]),
                str(data["good_count"]),
                str(data["defect_count"]),
                self.format_metric(data["accuracy"]),
                self.format_metric(data["precision"]),
                self.format_metric(data["recall"]),
                self.format_metric(data["f1"]),
                self.format_metric(data["roc_auc"]),
            ]

            for column_index, value in enumerate(values):
                item = QTableWidgetItem(value)

                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                self.product_metrics_table.setItem(
                    row_index,
                    column_index,
                    item,
                )

        self.product_metrics_table.resizeColumnsToContents()

    # =====================================================
    # ФОРМАТИРОВАНИЕ МЕТРИК
    # =====================================================

    @staticmethod
    def format_metric(value):
        if value is None or pd.isna(value):
            return "—"

        return f"{float(value):.4f}"

    # =====================================================
    # ОЧИСТКА РЕЗУЛЬТАТОВ ОБУЧЕНИЯ
    # =====================================================

    def clear_training_results(self):
        self.comparison_table.setRowCount(0)
        self.product_metrics_table.setRowCount(0)

        self.best_model_label.setText(
            "Лучшая модель ещё не определена."
        )

        self.test_metrics_label.setText(
            "Результаты появятся после обучения."
        )

        self.confusion_label.setText(
            "Матрица ошибок ещё не сформирована."
        )

    # =====================================================
    # ЭКСПОРТ ВЫБОРОК
    # =====================================================

    def export_dataset(self):
        if self.dataset_info is None:
            return

        directory = QFileDialog.getExistingDirectory(
            self,
            "Выбрать папку для экспорта выборок",
        )

        if not directory:
            return

        try:
            export_builder = DatasetBuilder(
                output_dir=Path(directory)
            )

            paths = export_builder.save_dataset(
                self.dataset_info["dataframe"],
                self.dataset_info["train_dataframe"],
                self.dataset_info["validation_dataframe"],
                self.dataset_info["test_dataframe"],
            )

            QMessageBox.information(
                self,
                "Экспорт завершён",
                "Датасет успешно экспортирован.\n\n"
                f"Полный датасет:\n{paths['dataset']}\n\n"
                f"Train:\n{paths['train']}\n\n"
                f"Validation:\n{paths['validation']}\n\n"
                f"Test:\n{paths['test']}\n\n"
                f"Информация о разделении:\n{paths['info']}",
            )

        except Exception as error:
            QMessageBox.critical(
                self,
                "Ошибка экспорта",
                str(error),
            )
