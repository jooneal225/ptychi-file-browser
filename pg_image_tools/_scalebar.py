"""
Scale bar for ImagePlotWidget: settings, a settings dialog, and a renderer.

The bar is drawn with QPainter into a transparent QImage the size of the
displayed image (in screen orientation). The same renderer feeds both the
on-screen overlay and "Copy Image", so what you see is what gets copied.
"""

import math
from dataclasses import dataclass, replace

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

CORNERS = ["Bottom right", "Bottom left", "Top right", "Top left"]
UNITS = {"nm": 1e-9, "µm": 1e-6, "mm": 1e-3}


@dataclass
class ScaleBarSettings:
    enabled: bool = False
    length_m: float = 1e-6
    auto_length: bool = True      # re-suggest the length for every new image
    color: str = "white"          # "white" | "black"
    corner: str = "Bottom right"
    padding_px: int = -1          # image pixels from the edges; <0 = auto
    frame: bool = False           # contrasting backing box behind bar + label
    show_label: bool = True


def nice_length(target_m):
    """Largest 1-2-5 x 10^n value not above ``target_m``."""
    if not (target_m > 0 and math.isfinite(target_m)):
        return 1e-6
    exp = math.floor(math.log10(target_m))
    for mant in (5, 2, 1):
        value = mant * 10.0 ** exp
        if value <= target_m * (1 + 1e-9):
            return value
    return 10.0 ** exp


def suggest_length(width_px, pixel_size_m):
    """A round length about a fifth of the image width."""
    return nice_length(0.2 * width_px * pixel_size_m)


def pick_unit(length_m):
    if length_m < 1e-6:
        return "nm"
    if length_m < 1e-3:
        return "µm"
    return "mm"


def format_length(length_m):
    unit = pick_unit(length_m)
    return "%g %s" % (float("%.4g" % (length_m / UNITS[unit])), unit)


def default_padding(width_px, height_px):
    return max(2, round(0.04 * min(width_px, height_px)))


def render_scalebar(width_px, height_px, pixel_size_m, settings, scale=1):
    """
    Return a transparent ARGB QImage of ``width_px*scale`` x ``height_px*scale``
    with the scale bar painted on it, or None if there is nothing to draw.
    All geometry is in image pixels; ``scale`` only supersamples the result.
    """
    if not settings.enabled or width_px < 1 or height_px < 1 or pixel_size_m <= 0:
        return None
    bar_px = settings.length_m / pixel_size_m
    if bar_px <= 0:
        return None

    m = min(width_px, height_px)
    pad = settings.padding_px if settings.padding_px >= 0 else default_padding(width_px, height_px)
    thick = max(2.0, 0.02 * m)
    font_px = max(7.0, 0.05 * m)
    gap = 0.3 * font_px                 # between bar and label
    margin = 0.4 * font_px if settings.frame else 0.0   # frame inner margin

    fg = QtGui.QColor(Qt.white if settings.color == "white" else Qt.black)
    bg = QtGui.QColor(Qt.black if settings.color == "white" else Qt.white)

    image = QtGui.QImage(int(round(width_px * scale)), int(round(height_px * scale)),
                         QtGui.QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    p = QtGui.QPainter(image)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setRenderHint(QtGui.QPainter.TextAntialiasing)
    p.scale(scale, scale)

    font = QtGui.QFont()
    font.setPixelSize(max(1, int(round(font_px * scale))))
    font.setBold(True)
    label = format_length(settings.length_m) if settings.show_label else ""
    if label:
        metrics = QtGui.QFontMetricsF(font)
        text_w = metrics.horizontalAdvance(label) / scale
        text_h = metrics.height() / scale
    else:
        text_w = text_h = 0.0

    content_w = max(bar_px, text_w)
    content_h = thick + (gap + text_h if label else 0.0)
    box_w = content_w + 2 * margin
    box_h = content_h + 2 * margin

    right = "right" in settings.corner.lower()
    bottom = "bottom" in settings.corner.lower()
    box_x = width_px - pad - box_w if right else pad
    box_y = height_px - pad - box_h if bottom else pad

    if settings.frame:
        p.setPen(Qt.NoPen)
        p.setBrush(bg)
        p.drawRect(QtCore.QRectF(box_x, box_y, box_w, box_h))

    # bar aligned to the image edge the corner points at; label centred on it
    cx = box_x + margin
    bar_x = cx + (content_w - bar_px if right else 0.0)
    bar_y = box_y + margin
    text_y = bar_y + thick + gap
    if label and not bottom:
        pass  # label below bar in every corner (conventional)
    p.setPen(Qt.NoPen)
    p.setBrush(fg)
    p.drawRect(QtCore.QRectF(bar_x, bar_y, bar_px, thick))

    if label:
        p.save()
        p.scale(1.0 / scale, 1.0 / scale)    # draw text in device pixels so the font size holds
        p.setFont(font)
        p.setPen(fg)
        text_rect = QtCore.QRectF((bar_x + bar_px / 2 - text_w / 2) * scale, text_y * scale,
                                  text_w * scale, text_h * scale)
        # keep the label inside the box when it is wider than the bar
        if text_w > bar_px:
            text_rect.moveLeft(cx * scale)
        p.drawText(text_rect, Qt.AlignCenter, label)
        p.restore()

    p.end()
    return image


class ScaleBarDialog(QtWidgets.QDialog):
    """Modal dialog editing a :class:`ScaleBarSettings`; read ``settings()`` after accept."""

    def __init__(self, settings, suggested_m, width_px, height_px, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Scale Bar")
        self._suggested_m = suggested_m
        s = settings

        self.chk_show = QtWidgets.QCheckBox("Show scale bar")
        self.chk_show.setChecked(True)   # opening the dialog means "I want one"

        length_m = suggested_m if s.auto_length else s.length_m
        unit = pick_unit(length_m)
        self.spin_length = QtWidgets.QDoubleSpinBox()
        self.spin_length.setDecimals(3)
        self.spin_length.setRange(0.001, 1e6)
        self.spin_length.setValue(length_m / UNITS[unit])
        self.combo_unit = QtWidgets.QComboBox()
        self.combo_unit.addItems(list(UNITS))
        self.combo_unit.setCurrentText(unit)
        self.chk_auto = QtWidgets.QCheckBox("Auto (suggest for each image)")
        self.chk_auto.setChecked(s.auto_length)
        self.btn_suggest = QtWidgets.QPushButton("Suggest: %s" % format_length(suggested_m))
        self.btn_suggest.clicked.connect(self._apply_suggestion)
        # typing a length means the user wants that length, not the suggestion
        self.spin_length.valueChanged.connect(self._on_length_edited)
        self.combo_unit.currentIndexChanged.connect(self._on_length_edited)

        length_row = QtWidgets.QHBoxLayout()
        length_row.addWidget(self.spin_length, 1)
        length_row.addWidget(self.combo_unit)
        length_row.addWidget(self.btn_suggest)

        self.combo_color = QtWidgets.QComboBox()
        self.combo_color.addItems(["White", "Black"])
        self.combo_color.setCurrentText(s.color.capitalize())

        self.combo_corner = QtWidgets.QComboBox()
        self.combo_corner.addItems(CORNERS)
        self.combo_corner.setCurrentText(s.corner)

        self.spin_pad = QtWidgets.QSpinBox()
        self.spin_pad.setRange(0, max(0, min(width_px, height_px) // 2))
        self.spin_pad.setSuffix(" px")
        self.spin_pad.setValue(s.padding_px if s.padding_px >= 0
                               else default_padding(width_px, height_px))
        self.spin_pad.setToolTip("Distance from the image edges, in image pixels")

        self.chk_frame = QtWidgets.QCheckBox("Frame (contrasting box behind the bar)")
        self.chk_frame.setChecked(s.frame)
        self.chk_label = QtWidgets.QCheckBox("Show length label")
        self.chk_label.setChecked(s.show_label)

        form = QtWidgets.QFormLayout()
        form.addRow(self.chk_show)
        form.addRow("Length:", length_row)
        form.addRow("", self.chk_auto)
        form.addRow("Color:", self.combo_color)
        form.addRow("Corner:", self.combo_corner)
        form.addRow("Padding:", self.spin_pad)
        form.addRow(self.chk_frame)
        form.addRow(self.chk_label)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)
        self._base = s

    def _on_length_edited(self, *_):
        self.chk_auto.setChecked(False)

    def _apply_suggestion(self):
        unit = pick_unit(self._suggested_m)
        for w in (self.spin_length, self.combo_unit):
            w.blockSignals(True)
        self.combo_unit.setCurrentText(unit)
        self.spin_length.setValue(self._suggested_m / UNITS[unit])
        for w in (self.spin_length, self.combo_unit):
            w.blockSignals(False)
        self.chk_auto.setChecked(True)

    def settings(self):
        return replace(
            self._base,
            enabled=self.chk_show.isChecked(),
            length_m=self.spin_length.value() * UNITS[self.combo_unit.currentText()],
            auto_length=self.chk_auto.isChecked(),
            color=self.combo_color.currentText().lower(),
            corner=self.combo_corner.currentText(),
            padding_px=self.spin_pad.value(),
            frame=self.chk_frame.isChecked(),
            show_label=self.chk_label.isChecked(),
        )
