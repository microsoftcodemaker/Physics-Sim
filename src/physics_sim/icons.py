"""Tool icons, drawn from SVG in the palette's text colour so they suit light and dark themes."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

_ICONS = {
    # arrow pointer
    "select": '<path d="M6 3v16l4.2-4.1 2.9 6.4 2.6-1.2-2.9-6.3H19z" fill="{c}" stroke="{c}" '
              'stroke-width="1" stroke-linejoin="round"/>',
    # four-way arrows
    "move": '<g stroke="{c}" stroke-width="2" fill="none" stroke-linecap="round">'
            '<path d="M12 3v18M3 12h18"/></g>'
            '<g fill="{c}"><path d="M12 1l3.5 4h-7z"/><path d="M12 23l3.5-4h-7z"/>'
            '<path d="M1 12l4-3.5v7z"/><path d="M23 12l-4-3.5v7z"/></g>',
    # circular arrow
    "rotate": '<path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3" fill="none" stroke="{c}" '
              'stroke-width="2.2" stroke-linecap="round"/>'
              '<path d="M20.5 3.5v6.5h-6.5z" fill="{c}"/>',
    # box with a corner handle pulled out
    "scale": '<rect x="3" y="9" width="12" height="12" fill="none" stroke="{c}" stroke-width="2"/>'
             '<path d="M9 15L19 5" stroke="{c}" stroke-width="2" stroke-linecap="round"/>'
             '<rect x="16" y="2" width="6" height="6" fill="{c}"/>',
}


def tool_icon(name: str, size: int = 24) -> QIcon:
    pal = QApplication.palette()
    icon = QIcon()
    for mode, role in ((QIcon.Mode.Normal, QPalette.ColorRole.ButtonText),
                       (QIcon.Mode.Disabled, QPalette.ColorRole.PlaceholderText)):
        color = pal.color(QPalette.ColorGroup.Normal if mode == QIcon.Mode.Normal
                          else QPalette.ColorGroup.Disabled, role).name()
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
               + _ICONS[name].replace("{c}", color) + "</svg>")
        for scale in (1, 2):
            pm = QPixmap(size * scale, size * scale)
            pm.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pm)
            QSvgRenderer(QByteArray(svg.encode())).render(painter, QRectF(pm.rect()))
            painter.end()
            pm.setDevicePixelRatio(scale)
            icon.addPixmap(pm, mode)
    return icon
