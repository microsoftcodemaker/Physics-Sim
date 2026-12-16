"""Edit a load's time table: type it, paste it from a spreadsheet, or import a CSV file."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from physics_sim.profiles import (
    TIME_UNITS,
    TableError,
    build_table,
    check_table,
    parse_table_text,
    table_value,
)

LAYOUTS = (("magnitude", "t, value  (along the load's direction)"),
           ("vector", "t, x, y, z  (the whole vector)"))
CURVE_COLORS = ("#4C9BE8", "#E45756", "#54A24B", "#4C78E8")


def preview_curves(table: np.ndarray, interpolation: str, repeat: bool, scale: float,
                   span: float) -> tuple[np.ndarray, list[np.ndarray]]:
    """Times and one value array per column, sampled over [0, span] like the simulation."""
    ts = np.linspace(0.0, span, 600)
    if interpolation == "step":
        # include the instants either side of each jump so steps draw square
        knots = table[:, 0]
        extra = [k - 1e-9 for k in knots if 0 < k <= span]
        ts = np.unique(np.concatenate([ts, knots[(knots >= 0) & (knots <= span)], extra]))
    vals = np.array([table_value(table, t, interpolation, repeat) for t in ts]) * scale
    return ts, [vals[:, j] for j in range(vals.shape[1])]


class ColumnPicker(QDialog):
    """Choose which columns of an imported file hold time and the value(s)."""

    def __init__(self, parent, names: list[str], vector: bool, source: str):
        super().__init__(parent)
        self.setWindowTitle("Choose columns")
        form = QFormLayout(self)
        form.addRow(QLabel(f"<b>{source}</b> has {len(names)} columns."))
        self.time = QComboBox()
        self.time.addItems(names)
        self.unit = QComboBox()
        self.unit.addItems(list(TIME_UNITS))
        form.addRow("Time column", self.time)
        form.addRow("Time is in", self.unit)
        self.time.currentTextChanged.connect(self._guess_unit)
        self._guess_unit(self.time.currentText())
        self.values: list[QComboBox] = []
        labels = ("x", "y", "z") if vector else ("Value",)
        for i, label in enumerate(labels):
            box = QComboBox()
            box.addItems(names)
            box.setCurrentIndex(min(i + 1, len(names) - 1))
            form.addRow(f"{label} column", box)
            self.values.append(box)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _guess_unit(self, name: str) -> None:
        """Pick ms or min when the column's name says so, e.g. "time_ms" or "t (min)"."""
        words = re.findall(r"[a-z]+", name.lower())
        self.unit.setCurrentText("ms" if "ms" in words else "min" if "min" in words else "s")

    def choice(self) -> tuple[int, list[int], float]:
        return (self.time.currentIndex(), [b.currentIndex() for b in self.values],
                TIME_UNITS[self.unit.currentText()])


class TableDialog(QDialog):
    """Edits a copy of a table; read ``table`` and ``source_name`` after it is accepted."""

    def __init__(self, parent, table: list[list[float]], units: str, name: str,
                 interpolation: str = "linear", repeat: bool = False, scale: float = 1.0):
        super().__init__(parent)
        self.setWindowTitle(f"Time table · {name}")
        self.units = units
        self.interpolation, self.repeat, self.scale = interpolation, repeat, scale
        self.table: list[list[float]] = [list(r) for r in table]
        self.source_name = ""
        self._filling = False

        outer = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Columns"))
        self.layout_box = QComboBox()
        for _, text in LAYOUTS:
            self.layout_box.addItem(text)
        self.layout_box.setCurrentIndex(1 if table and len(table[0]) == 4 else 0)
        self.layout_box.currentIndexChanged.connect(self._layout_changed)
        top.addWidget(self.layout_box, 1)
        outer.addLayout(top)

        buttons = QHBoxLayout()
        for text, slot, tip in (
            ("Import CSV…", self.import_file, "Read a CSV, TSV or text file; you pick the columns"),
            ("Paste", self.paste, "Paste cells copied from a spreadsheet"),
            ("Add row", self.add_row, "Add a row after the last one"),
            ("Remove rows", self.remove_rows, "Remove the selected rows"),
            ("Clear", self.clear, "Remove every row"),
        ):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        buttons.addStretch(1)
        outer.addLayout(buttons)

        split = QSplitter()
        self.grid = QTableWidget()
        self.grid.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.grid.itemChanged.connect(self._edited)
        split.addWidget(self.grid)
        pal = self.palette()
        self.plot = pg.PlotWidget(background=pal.base().color())
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel("bottom", "t", units="s")
        self.plot.addLegend(offset=(-10, 10))
        split.addWidget(self.plot)
        split.setSizes([320, 520])
        outer.addWidget(split, 1)

        self.status = QLabel()
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                               | QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        outer.addWidget(box)
        self.resize(900, 520)
        self._fill()

    # ---- table <-> grid

    @property
    def vector(self) -> bool:
        return self.layout_box.currentIndex() == 1

    def _headers(self) -> list[str]:
        u = self.units
        return ["t (s)", f"x ({u})", f"y ({u})", f"z ({u})"] if self.vector else \
            ["t (s)", f"value ({u})"]

    def _fill(self) -> None:
        self._filling = True
        heads = self._headers()
        self.grid.clear()
        self.grid.setColumnCount(len(heads))
        self.grid.setHorizontalHeaderLabels(heads)
        self.grid.setRowCount(len(self.table))
        for i, row in enumerate(self.table):
            for j in range(len(heads)):
                v = row[j] if j < len(row) else math.nan
                self.grid.setItem(i, j, QTableWidgetItem("" if math.isnan(v) else f"{v:.10g}"))
        self._filling = False
        self._refresh()

    def _read_grid(self) -> list[list[float]]:
        rows = []
        for i in range(self.grid.rowCount()):
            row = []
            for j in range(self.grid.columnCount()):
                item = self.grid.item(i, j)
                text = item.text().strip() if item else ""
                try:
                    row.append(float(text.replace(",", ".")) if text else math.nan)
                except ValueError:
                    row.append(math.nan)
            if not all(math.isnan(v) for v in row):
                rows.append(row)
        return rows

    def _edited(self, *_) -> None:
        if not self._filling:
            self.table = self._read_grid()
            self._refresh()

    def _layout_changed(self) -> None:
        width = 4 if self.vector else 2
        self.table = [(r + [0.0] * width)[:width] for r in self.table]
        self._fill()

    def _refresh(self) -> bool:
        """Check the table and redraw the preview; return whether it is usable."""
        self.plot.clear()
        try:
            arr = check_table(self.table)
        except TableError as exc:
            self.status.setText(f"<span style='color:#E45756'>Not usable yet: {exc}.</span>")
            return False
        end = float(arr[-1, 0])
        span = max(1.0, (3 if self.repeat else 1.25) * end)
        ts, curves = preview_curves(arr, self.interpolation, self.repeat, self.scale, span)
        names = ("x", "y", "z") if self.vector else ("value",)
        for name, ys, color in zip(names, curves, CURVE_COLORS[1:] if self.vector else
                                   CURVE_COLORS, strict=False):
            self.plot.plot(ts, ys, name=name, pen=pg.mkPen(color, width=2))
        self.plot.plot(arr[:, 0], arr[:, 1] * self.scale, pen=None, symbol="o", symbolSize=5,
                       symbolBrush=CURVE_COLORS[1 if self.vector else 0])
        after = "plays again from the start" if self.repeat else "holds its last value"
        self.status.setText(f"{len(arr)} points from {arr[0, 0]:g} s to {end:g} s. Before the "
                            f"first point the load holds its first value; after the last it "
                            f"{after}. The table's scale and interpolation are set in the "
                            "Properties panel.")
        return True

    # ---- actions

    def _take(self, text: str, source: str, choose=None) -> bool:
        """Fill the table from CSV-like text. choose(names) picks columns (for tests)."""
        try:
            names, rows = parse_table_text(text)
            need = 4 if self.vector else 2
            if len(names) == need:
                picked = (0, list(range(1, need)), 1.0)
            elif len(names) < need:
                raise TableError(f"it has {len(names)} column(s); this table needs {need}")
            elif choose is not None:
                picked = choose(names)
            else:
                picker = ColumnPicker(self, names, self.vector, source)
                if picker.exec() != QDialog.DialogCode.Accepted:
                    return False
                picked = picker.choice()
            self.table = build_table(rows, *picked)
        except TableError as exc:
            QMessageBox.warning(self, "Cannot use this data", f"{source}: {exc}.")
            return False
        self.source_name = source
        self._fill()
        return True

    def import_file(self, path: str | None = None, choose=None) -> bool:
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "Import time table", "", "Tables (*.csv *.tsv *.txt);;All files (*)")
            if not path:
                return False
        try:
            text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            QMessageBox.warning(self, "Cannot read file", str(exc))
            return False
        return self._take(text, Path(path).name, choose)

    def paste(self) -> bool:
        return self._take(QApplication.clipboard().text(), "pasted cells")

    def add_row(self) -> None:
        width = 4 if self.vector else 2
        last = self.table[-1] if self.table else [-0.1] + [0.0] * (width - 1)
        self.table.append([last[0] + 0.1, *last[1:]])
        self._fill()
        self.grid.scrollToBottom()

    def remove_rows(self) -> None:
        rows = {i.row() for i in self.grid.selectedIndexes()}
        self.table = [r for i, r in enumerate(self.table) if i not in rows]
        self._fill()

    def clear(self) -> None:
        self.table = []
        self._fill()

    def _accept(self) -> None:
        if not self._refresh():
            QMessageBox.warning(self, "Table not ready", self.status.text().split(">", 1)[-1]
                                .rsplit("<", 1)[0])
            return
        self.accept()
