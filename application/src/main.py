
import sys

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QTabWidget,
    QMessageBox,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QGroupBox,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
)

from application.src.products.product_manager import ProductManager
from application.src.products.document_manager import DocumentManager
from application.src.core.measurement_logger import MeasurementLogger

from application.src.gui.products_page import ProductsPage
from application.src.gui.quality_page import QualityPage
from application.src.gui.conveyor_page import ConveyorPage
from application.src.gui.dataset_page import DatasetPage


DARK_THEME = """
QMainWindow, QWidget {
    background-color: #202124;
    color: #e8eaed;
    font-family: Segoe UI;
    font-size: 13px;
}
QLabel { color: #e8eaed; }
QGroupBox {
    color: #e8eaed; background-color: #292a2d;
    border: 1px solid #45474b; border-radius: 7px;
    margin-top: 12px; padding: 12px; font-weight: bold;
}
QGroupBox::title {
    subcontrol-origin: margin; left: 10px; padding: 0 5px;
}
QPushButton {
    background-color: #3c4043; color: #f1f3f4;
    border: 1px solid #5f6368; border-radius: 5px;
    padding: 8px 12px;
}
QPushButton:hover {
    background-color: #505459; border-color: #8ab4f8;
}
QPushButton:pressed { background-color: #303134; }
QPushButton:disabled {
    color: #77797c; background-color: #292a2d;
    border-color: #3c4043;
}
QLineEdit, QTextEdit, QPlainTextEdit {
    background-color: #292a2d; color: #e8eaed;
    border: 1px solid #5f6368; border-radius: 4px; padding: 6px;
    selection-background-color: #3c65a0;
}
QLineEdit:focus, QTextEdit:focus {
    border: 1px solid #8ab4f8;
}
QTableWidget, QTableView {
    background-color: #292a2d;
    alternate-background-color: #303134;
    color: #e8eaed; gridline-color: #45474b;
    border: 1px solid #45474b;
    selection-background-color: #3c65a0;
    selection-color: white;
}
QHeaderView::section {
    background-color: #35363a; color: #e8eaed;
    border: 1px solid #45474b; padding: 7px;
    font-weight: bold;
}
QTabWidget::pane {
    background-color: #292a2d;
    border: 1px solid #45474b;
}
QTabBar::tab {
    background-color: #303134; color: #bdc1c6;
    padding: 10px 16px; margin-right: 2px;
    border: 1px solid #45474b; border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
}
QTabBar::tab:selected {
    background-color: #292a2d;
    color: #8ab4f8; font-weight: bold;
}
QTabBar::tab:hover {
    color: white; background-color: #3c4043;
}
QComboBox {
    background-color: #292a2d; color: #e8eaed;
    border: 1px solid #5f6368; border-radius: 4px; padding: 6px;
}
QComboBox QAbstractItemView {
    background-color: #292a2d; color: #e8eaed;
    selection-background-color: #3c65a0;
}
QScrollBar:vertical {
    background-color: #202124; width: 12px;
}
QScrollBar::handle:vertical {
    background-color: #5f6368; border-radius: 5px;
    min-height: 25px;
}
QScrollBar:horizontal {
    background-color: #202124; height: 12px;
}
QScrollBar::handle:horizontal {
    background-color: #5f6368; border-radius: 5px;
    min-width: 25px;
}
QSplitter::handle { background-color: #45474b; }
QStatusBar {
    background-color: #292a2d; color: #bdc1c6;
    border-top: 1px solid #45474b;
}
QMessageBox, QDialog {
    background-color: #292a2d; color: #e8eaed;
}
"""


# ============================================================
# ПОТОК ЗАГРУЗКИ ИСТОРИИ
# ============================================================

class HistoryLoadWorker(QThread):
    """
    Загружает записи истории в отдельном потоке.

    Qt-виджеты внутри этого класса не используются.
    """

    loaded = Signal(object)
    error = Signal(str)

    def __init__(self, measurement_logger, parent=None):
        super().__init__(parent)
        self.measurement_logger = measurement_logger

    def run(self):
        try:
            records = self.measurement_logger.get_all_records(limit=1000)
            self.loaded.emit(records)

        except Exception as error:
            self.error.emit(str(error))


# ============================================================
# ОБЗОР
# ============================================================

class OverviewPage(QWidget):
    """Краткая сводка по журналу."""

    def __init__(self, measurement_logger, parent=None):
        super().__init__(parent)

        self.measurement_logger = measurement_logger

        layout = QVBoxLayout(self)

        heading = QLabel("Оперативная сводка")
        heading.setStyleSheet("font-size: 20px; font-weight: bold;")
        layout.addWidget(heading)

        self.note = QLabel(
            "Показатели рассчитаны по сохранённым результатам симуляции "
            "и экспериментальных запусков. Это модельные данные, "
            "а не измерения реального производственного оборудования."
        )
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #fbbc04; padding: 8px 0;")
        layout.addWidget(self.note)

        self.stats_label = QLabel("Загрузка статистики...")
        self.stats_label.setWordWrap(True)
        self.stats_label.setStyleSheet("font-size: 16px; padding: 12px;")
        layout.addWidget(self.stats_label)

        refresh = QPushButton("Обновить сводку")
        refresh.clicked.connect(self.refresh)
        layout.addWidget(refresh, alignment=Qt.AlignmentFlag.AlignLeft)

        layout.addStretch(1)

        self.refresh()

    def refresh(self):
        stats = self.measurement_logger.get_statistics()

        total = stats.get("total", 0)
        good = stats.get("good", 0)
        defect = stats.get("defect", 0)
        unknown = stats.get("unknown", 0)

        defect_rate = (defect / total * 100) if total else 0.0

        self.stats_label.setText(
            f"Всего записей: {total}\n"
            f"Годные (GOOD): {good}\n"
            f"Несоответствующие (DEFECT): {defect}\n"
            f"Неопределённые (UNKNOWN): {unknown}\n"
            f"Доля DEFECT среди всех записей: {defect_rate:.2f}%"
        )


# ============================================================
# ИСТОРИЯ ПРОВЕРОК
# ============================================================

class HistoryPage(QWidget):
    """История проверок с асинхронной загрузкой записей."""

    def __init__(self, measurement_logger, parent=None):
        super().__init__(parent)

        self.measurement_logger = measurement_logger

        self.worker = None
        self.loading = False

        layout = QVBoxLayout(self)

        top = QHBoxLayout()

        title = QLabel("История проверок")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        top.addWidget(title)

        top.addStretch(1)

        self.refresh_button = QPushButton("Обновить")
        self.refresh_button.clicked.connect(self.refresh)
        top.addWidget(self.refresh_button)

        layout.addLayout(top)

        self.info = QLabel(
            "История отображает последние 1000 записей из общей базы "
            "симулятора и экспериментальных запусков. Записи не являются "
            "измерениями реального производственного оборудования."
        )
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color: #fbbc04; padding: 4px;")
        layout.addWidget(self.info)

        self.table = QTableWidget(0, 7)

        self.table.setHorizontalHeaderLabels([
            "ID",
            "Дата",
            "Изделие ID",
            "Статус",
            "Искусственный дефект",
            "Эксперимент",
            "Запуск",
        ])

        self.table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )

        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)

        # Оптимизация отображения таблицы.
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )
        header.setStretchLastSection(True)

        self.table.setColumnWidth(0, 70)
        self.table.setColumnWidth(1, 160)
        self.table.setColumnWidth(2, 100)
        self.table.setColumnWidth(3, 110)
        self.table.setColumnWidth(4, 160)
        self.table.setColumnWidth(5, 180)

        self.table.verticalHeader().setDefaultSectionSize(28)

        layout.addWidget(self.table)

    def refresh(self):
        """
        Запускает асинхронную загрузку истории.

        Повторная загрузка во время работы предыдущей запрещена.
        """

        if self.loading:
            return

        self.loading = True

        self.refresh_button.setEnabled(False)
        self.refresh_button.setText("Загрузка...")

        self.info.setText("Загрузка истории проверок...")

        self.worker = HistoryLoadWorker(self.measurement_logger, self)

        self.worker.loaded.connect(self._on_records_loaded)
        self.worker.error.connect(self._on_load_error)
        self.worker.finished.connect(self._on_worker_finished)

        self.worker.start()

    def _on_records_loaded(self, records):
        """Отображает полученные записи в таблице."""

        self.table.setUpdatesEnabled(False)

        try:
            self.table.clearContents()
            self.table.setRowCount(len(records))

            for row, record in enumerate(records):

                values = [
                    record.get("id"),
                    record.get("created_at"),
                    record.get("product_id"),
                    record.get("status"),
                    "Да" if record.get("simulated_defect") else "Нет",
                    record.get("experiment_id") or "—",
                    record.get("run_id") or "—",
                ]

                for column, value in enumerate(values):

                    text = "—" if value is None else str(value)

                    item = QTableWidgetItem(text)

                    item.setFlags(
                        item.flags() & ~Qt.ItemFlag.ItemIsEditable
                    )

                    self.table.setItem(row, column, item)

        finally:
            self.table.setUpdatesEnabled(True)

        self.info.setText(
            f"Загружено записей: {len(records)}. "
            "Отображаются последние 1000 записей."
        )

    def _on_load_error(self, message):
        """Обрабатывает ошибку загрузки."""

        self.info.setText("Не удалось загрузить историю проверок.")

        QMessageBox.warning(
            self,
            "Ошибка загрузки истории",
            f"Не удалось получить записи из базы данных:\n\n{message}",
        )

    def _on_worker_finished(self):
        """Возвращает элементы управления после завершения потока."""

        self.loading = False

        self.refresh_button.setEnabled(True)
        self.refresh_button.setText("Обновить")

        self.worker = None


# ============================================================
# ГЛАВНОЕ ОКНО
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle(
            "Система автоматического контроля качества изделий"
        )

        self.resize(1400, 850)
        self.setMinimumSize(1000, 650)

        # Единые экземпляры менеджеров для всех страниц.
        self.product_manager = ProductManager()
        self.document_manager = DocumentManager()
        self.measurement_logger = MeasurementLogger()

        self.init_ui()

    def init_ui(self):

        self.modes = QTabWidget()
        self.modes.setTabPosition(QTabWidget.TabPosition.North)

        # ----------------------------------------------------
        # РАБОЧИЙ РЕЖИМ
        # ----------------------------------------------------

        self.work_tabs = QTabWidget()

        self.overview_page = OverviewPage(
            self.measurement_logger
        )

        self.quality_page = QualityPage(
            product_manager=self.product_manager,
            measurement_logger=self.measurement_logger,
        )

        self.history_page = HistoryPage(
            self.measurement_logger
        )

        self.products_page = ProductsPage(
            product_manager=self.product_manager,
            document_manager=self.document_manager,
        )

        self.conveyor_page = ConveyorPage(
            product_manager=self.product_manager,
            measurement_logger=self.measurement_logger,
        )

        self.work_tabs.addTab(self.overview_page, "Обзор")
        self.work_tabs.addTab(
            self.conveyor_page,
            "Симулятор конвейера"
        )
        self.work_tabs.addTab(
            self.quality_page,
            "Контроль качества"
        )
        self.work_tabs.addTab(
            self.history_page,
            "История проверок"
        )
        self.work_tabs.addTab(
            self.products_page,
            "Номенклатура изделий"
        )

        self.modes.addTab(
            self.work_tabs,
            "Рабочий режим"
        )

        # ----------------------------------------------------
        # ИНЖЕНЕРНЫЙ РЕЖИМ
        # ----------------------------------------------------

        self.engineering_tabs = QTabWidget()

        self.dataset_page = DatasetPage()

        self.engineering_tabs.addTab(
            self.dataset_page,
            "Обучение и анализ ML"
        )

        self.modes.addTab(
            self.engineering_tabs,
            "Инженерный режим"
        )

        self.setCentralWidget(self.modes)

        self.statusBar().showMessage("Система готова к работе")

        self.work_tabs.currentChanged.connect(
            self._on_work_tab_changed
        )

        self.modes.currentChanged.connect(
            self._on_mode_changed
        )

    def _on_work_tab_changed(self, index):

        widget = self.work_tabs.widget(index)

        if widget is self.overview_page:
            self.overview_page.refresh()

        elif widget is self.history_page:
            self.history_page.refresh()

    def _on_mode_changed(self, index):

        if self.modes.widget(index) is self.work_tabs:
            self.overview_page.refresh()

    def closeEvent(self, event):

        if hasattr(self, "conveyor_page"):

            timer = getattr(
                self.conveyor_page,
                "timer",
                None
            )

            if timer is not None and timer.isActive():
                self.conveyor_page.stop_conveyor()

        # Не закрываем приложение, пока поток истории работает.
        if (
            hasattr(self, "history_page")
            and self.history_page.worker is not None
            and self.history_page.worker.isRunning()
        ):
            self.history_page.worker.wait()

        event.accept()


# ============================================================
# ЗАПУСК ПРИЛОЖЕНИЯ
# ============================================================

def main():

    app = QApplication(sys.argv)

    app.setApplicationName(
        "Система автоматического контроля качества"
    )

    app.setStyleSheet(DARK_THEME)

    try:

        window = MainWindow()
        window.show()

        sys.exit(app.exec())

    except Exception as error:

        QMessageBox.critical(
            None,
            "Ошибка запуска",
            f"Не удалось запустить приложение:\n\n{error}",
        )

        sys.exit(1)


if __name__ == "__main__":
    main()
