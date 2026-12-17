"""The simulation bar under the 3D view: run, step, reset, speed, clock and state.

It sits between the view and the plots, apart from the building tools, because it
controls time rather than the bodies; and outside the Plots dock, so it stays put
when the plots are closed or floated.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QToolButton,
)

from physics_sim.icons import tool_icon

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

        # Run is drawn by hand (white icon on a coloured fill); the action keeps its own
        # palette-coloured icon for the Simulate menu
        self.run_button = QToolButton()
        self.run_button.setObjectName("RunButton")
        self.run_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.run_button.setIconSize(QSize(14, 14))
        self.run_button.setToolTip(run.toolTip())
        self.run_button.clicked.connect(run.trigger)
        run.changed.connect(lambda: self.run_button.setEnabled(run.isEnabled()))
        width = self.run_button.fontMetrics().horizontalAdvance("Pause") + 14 + 40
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
        self._panels_at = lay.count()  # panel buttons (Variables) go after the speed
        lay.addStretch(1)

        self.state = QLabel()
        self.state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.state.setMinimumWidth(self.state.fontMetrics().horizontalAdvance("Running") + 22)
        lay.addWidget(self.state)
        self.clock = QLabel()
        # the interface font, with digits of equal width so the clock doesn't jitter
        font = QFont(self.font())
        font.setFeature(QFont.Tag("tnum"), 1)
        self.clock.setFont(font)
        # a fixed size: it changes every frame, and then only it is repainted
        self.clock.setFixedSize(self.clock.fontMetrics().horizontalAdvance("t = 00000.000 s") + 4,
                                self.clock.sizeHint().height())
        self.clock.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.clock.setToolTip("Simulated time")
        lay.addWidget(self.clock)
        # short, with its room kept, so it fits narrow windows and doesn't shift the bar
        self.note = QLabel()
        self.note.setStyleSheet("color: #E0A100; font-weight: 600;")
        self.note.setToolTip("The computer can't keep up: simulated time is passing slower "
                             "than real time. Results are unaffected.")
        self.note.setMinimumWidth(self.note.fontMetrics().horizontalAdvance("slow") + 4)
        lay.addWidget(self.note)

        lay.addWidget(self._divider())
        lay.addWidget(self._button(export))
        self.show_state("editing", 0.0)

    @staticmethod
    def _button(action: QAction) -> QToolButton:
        b = QToolButton()
        b.setDefaultAction(action)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        b.setIconSize(QSize(14, 14))
        b.setAutoRaise(True)
        return b

    @staticmethod
    def _divider() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        return line

    def add_panel_button(self, action: QAction) -> QToolButton:
        """A button that shows or hides a panel used while running (e.g. Variables)."""
        lay = self.layout()
        if self._panels_at == lay.indexOf(self.speed) + 1:
            lay.insertWidget(self._panels_at, self._divider())
            self._panels_at += 1
        b = self._button(action)
        lay.insertWidget(self._panels_at, b)
        self._panels_at += 1
        return b

    def set_running(self, running: bool) -> None:
        """Run is the one filled button; it turns into Pause while running."""
        self.run_button.setText("Pause" if running else "Run")
        self.run_button.setIcon(tool_icon("pause" if running else "play", color="#FFFFFF"))
        color = PRIMARY[running]
        self.run_button.setStyleSheet(
            f"#RunButton {{ background: {color}; color: white; font-weight: 600;"
            " border: none; border-radius: 4px; padding: 3px 12px 3px 9px; }"
            f"#RunButton:hover {{ background: {color}; border: 1px solid white; }}"
            "#RunButton:disabled { background: palette(mid); }"
        )

    def show_state(self, state: str, t: float, slow: bool = False) -> None:
        # this runs every frame: restyle the chip only when the state changes (a style
        # sheet makes Qt re-polish the widget)
        if state != getattr(self, "_shown_state", None):
            self._shown_state = state
            label, bg, fg = STATES[state]
            self.state.setText(label)
            self.state.setStyleSheet(f"background: {bg}; color: {fg}; border-radius: 9px;"
                                     " padding: 1px 8px; font-weight: 600;")
        self.clock.setText(f"t = {t:.3f} s")
        note = "slow" if slow else ""
        if note != self.note.text():
            self.note.setText(note)

    def speed_value(self) -> float:
        text = self.speed.currentText().replace("×", "").replace("x", "").strip()
        try:
            return min(100.0, max(0.01, float(text)))
        except ValueError:
            return 1.0
