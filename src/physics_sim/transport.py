"""The simulation bar under the 3D view: run, step, reset, speed, clock and state.

It sits between the view and the plots, apart from the building tools, because it
controls time rather than the bodies; and outside the Plots dock, so it stays put
when the plots are closed or floated.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QToolButton,
)

SPEEDS = ("0.1×", "0.25×", "0.5×", "1×", "2×", "5×", "10×")
STATES = {
    # label, background, text
    "editing": ("Editing", "palette(mid)", "palette(window-text)"),
    "running": ("Running", "#2E7D32", "white"),
    "paused": ("Paused", "#B26A00", "white"),
}
PRIMARY = {
    False: "#2E7D32",  # Run: green
    True: "#B26A00",  # Pause: amber, matching the Running/Paused chip
}


class TransportBar(QFrame):
    def __init__(self, run: QAction, step: QAction, reset: QAction, export: QAction,
                 parent=None):
        super().__init__(parent)
        self.setObjectName("Transport")
        self.setStyleSheet(
            "#Transport { border-top: 1px solid palette(mid); background: palette(window); }"
        )
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(6)

        self.run_button = self._button(run)
        self.run_button.setObjectName("RunButton")
        width = self.run_button.fontMetrics().horizontalAdvance("❚❚ Pause") + 34
        self.run_button.setMinimumWidth(width)
        self.set_running(False)
        lay.addWidget(self.run_button)
        lay.addWidget(self._button(step))
        lay.addWidget(self._button(reset))

        lay.addWidget(self._divider())
        speed_label = QLabel("Speed")
        lay.addWidget(speed_label)
        self.speed = QComboBox()
        self.speed.setEditable(True)
        self.speed.addItems(list(SPEEDS))
        self.speed.setCurrentText("1×")
        self.speed.setToolTip("Simulated seconds per real second (type any value)")
        self.speed.setMinimumWidth(self.speed.fontMetrics().horizontalAdvance("0.25×") + 44)
        speed_label.setBuddy(self.speed)
        lay.addWidget(self.speed)
        lay.addStretch(1)

        self.state = QLabel()
        self.state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.state.setMinimumWidth(self.state.fontMetrics().horizontalAdvance("Running") + 22)
        lay.addWidget(self.state)
        self.clock = QLabel()
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.clock.setFont(mono)
        self.clock.setMinimumWidth(self.clock.fontMetrics().horizontalAdvance("t = 00000.000 s"))
        self.clock.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.clock.setToolTip("Simulated time")
        lay.addWidget(self.clock)
        self.note = QLabel()
        self.note.setStyleSheet("color: palette(placeholder-text);")
        lay.addWidget(self.note)

        lay.addWidget(self._divider())
        lay.addWidget(self._button(export))
        self.show_state("editing", 0.0)

    @staticmethod
    def _button(action: QAction) -> QToolButton:
        b = QToolButton()
        b.setDefaultAction(action)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        b.setAutoRaise(True)
        return b

    @staticmethod
    def _divider() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        return line

    def set_running(self, running: bool) -> None:
        """Run is the one filled button; it turns into Pause while running."""
        color = PRIMARY[running]
        self.run_button.setStyleSheet(
            f"#RunButton {{ background: {color}; color: white; font-weight: 600;"
            " border: none; border-radius: 4px; padding: 3px 12px; }"
            f"#RunButton:hover {{ background: {color}; border: 1px solid white; }}"
            "#RunButton:disabled { background: palette(mid); }"
        )

    def show_state(self, state: str, t: float, slow: bool = False) -> None:
        label, bg, fg = STATES[state]
        self.state.setText(label)
        self.state.setStyleSheet(f"background: {bg}; color: {fg}; border-radius: 9px;"
                                 " padding: 1px 8px; font-weight: 600;")
        self.clock.setText(f"t = {t:.3f} s")
        self.note.setText("slower than real time" if slow else "")

    def speed_value(self) -> float:
        text = self.speed.currentText().replace("×", "").replace("x", "").strip()
        try:
            return min(100.0, max(0.01, float(text)))
        except ValueError:
            return 1.0
