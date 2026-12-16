"""Open the app at several window sizes and report any clipped text or hidden buttons.

Run: python scripts/check_ui_clipping.py [screenshot-folder]
Exits 1 if anything is clipped.
"""

import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDockWidget,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QToolBar,
    QWidget,
)

from physics_sim.app import EXAMPLES, MainWindow

SIZES = [(1500, 950), (1280, 720), (1024, 640)]


def text_width(w: QWidget, text: str) -> int:
    return w.fontMetrics().horizontalAdvance(text)


def clipped(w: QWidget) -> str | None:
    """Describe how w cuts off its contents, or None."""
    if not w.isVisible() or w.width() <= 1:
        return None
    if isinstance(w, QAbstractSpinBox):
        edit = w.findChild(QLineEdit)
        if edit and text_width(edit, edit.text()) + 6 > edit.width():
            return f"spin box '{edit.text()}' needs {text_width(edit, edit.text()) + 6}px, has {edit.width()}"
    elif isinstance(w, QLineEdit) and not isinstance(w.parent(), (QAbstractSpinBox, QComboBox)):
        # free-text fields may scroll, but the default content should fit
        if w.text() and text_width(w, w.text()) + 10 > w.width():
            return f"line edit '{w.text()}' needs {text_width(w, w.text()) + 10}px, has {w.width()}"
    elif isinstance(w, QComboBox):
        if text_width(w, w.currentText()) + 30 > w.width():
            return f"combo '{w.currentText()}' too narrow ({w.width()}px)"
    elif isinstance(w, QPushButton):
        if w.sizeHint().width() > w.width() + 1:
            return f"button '{w.text()}' needs {w.sizeHint().width()}px, has {w.width()}"
    elif (isinstance(w, QLabel) and not w.wordWrap() and w.text()
          and w.minimumSizeHint().width() > w.width() + 1):
            return f"label '{w.text()[:40]}' needs {w.sizeHint().width()}px, has {w.width()}"
    return None


def check_window(win: MainWindow, label: str, problems: list[str]) -> None:
    app = QApplication.instance()
    for _ in range(3):
        app.processEvents()
    for tb in win.findChildren(QToolBar):
        for a in tb.actions():
            if a.isSeparator():
                continue
            w = tb.widgetForAction(a)
            if w is not None and not w.isVisible():
                problems.append(f"[{label}] toolbar '{tb.windowTitle()}' hides '{a.text()}'")
    for dock in win.findChildren(QDockWidget):
        inner = dock.widget()
        if dock.isVisible() and inner.width() + 1 < inner.minimumSizeHint().width():
            problems.append(f"[{label}] dock '{dock.windowTitle()}' narrower than its contents")
    for w in win.findChildren(QWidget):
        msg = clipped(w)
        if msg and w.window() is win:
            problems.append(f"[{label}] {msg}")


def main() -> int:
    shots = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    problems: list[str] = []
    QMessageBox.warning = staticmethod(lambda *a, **k: problems.append(f"dialog: {a[1:]}"))
    app = QApplication([])
    win = MainWindow()
    win.show()

    def run_checks():
        try:
            for size in SIZES:
                win.resize(*size)
                tag = f"{size[0]}x{size[1]}"
                check_window(win, f"{tag} empty", problems)
                for path in sorted(EXAMPLES.glob("*.json")):
                    win.dirty = False
                    win.open_path(path)
                    items = [*win.scene.bodies, *win.scene.attachments, *win.scene.loads]
                    for it in [None, *items]:
                        win.select(it.id if it else "")
                        check_window(win, f"{tag} {path.stem} edit {getattr(it, 'name', 'settings')}",
                                     problems)
                    win.toggle_run()
                    for _ in range(30):
                        win._advance()
                    for it in items:
                        win.select(it.id)
                        win._advance()
                        check_window(win, f"{tag} {path.stem} run {it.name}", problems)
                    if shots:
                        win.grab().save(str(shots / f"ui_{tag}_{path.stem}.png"))
                    win.reset_sim()
            win.dirty = False
        except Exception:  # noqa: BLE001
            problems.append(traceback.format_exc())
        app.quit()

    QTimer.singleShot(300, run_checks)
    app.exec()
    unique = list(dict.fromkeys(problems))
    for p in unique[:60]:
        print(p)
    print(f"{len(unique)} problem(s)")
    return 1 if unique else 0


if __name__ == "__main__":
    sys.exit(main())
