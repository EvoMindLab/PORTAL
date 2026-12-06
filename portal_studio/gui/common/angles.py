"""Degree-based rotation controls matching the saved settings.

Keep untouched loaded values exactly, including values displayed in a spinbox.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QLocale
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QLineEdit

from .widgets import NoWheelDoubleSpinBox


def degrees_text(degrees: float) -> str:
    return format(float(degrees), '.17g')


def display_degrees(degrees: float) -> str:
    return format(float(degrees), '.6g')


class DegreeLineEdit(QLineEdit):
    """Accept and return degrees without a unit conversion."""

    def __init__(self, degrees: float = 0.0, parent=None):
        super().__init__(parent)
        self.set_degrees(degrees)

    def set_degrees(self, degrees: float) -> None:
        self._loaded_degrees = float(degrees)
        self._loaded_text = degrees_text(degrees)
        self.setText(self._loaded_text)
        # Show the sign and leading digits when a precise value is wider
        # than the field; QLineEdit otherwise scrolls to its trailing digits.
        self.setCursorPosition(0)

    def degrees_value(self, default=None) -> float:
        text = self.text().strip()
        if text == self._loaded_text:
            return self._loaded_degrees
        if not text and default is not None:
            return float(default)
        value = float(text)
        if not math.isfinite(value):
            raise ValueError('Angles must be finite numbers in degrees.')
        return value


class DegreeSpinBox(NoWheelDoubleSpinBox):
    """The widget value and accessors use degrees, preserving loaded settings."""

    def __init__(self, parent=None):
        self._loading_degrees = False
        self._loaded_degrees = 0.0
        self._loaded_value = 0.0
        self._user_edited = False
        super().__init__(parent)
        self.setLocale(QLocale.c())
        self.setDecimals(17)
        self.setRange(-360.0, 360.0)
        self.setSingleStep(1.0)
        self.setButtonSymbols(self.ButtonSymbols.NoButtons)
        self.setMinimumWidth(78)
        self.setMaximumWidth(120)
        self.valueChanged.connect(self._on_value_changed)

    def _on_value_changed(self, _value: float) -> None:
        if not self._loading_degrees:
            self._user_edited = True

    def textFromValue(self, value: float) -> str:
        return format(value, '.17g')

    def valueFromText(self, text: str) -> float:
        cleaned = text.strip().replace(",", ".")
        try:
            val = float(cleaned)
        except ValueError:
            return self.value()
        return val if math.isfinite(val) else self.value()

    def validate(self, text: str, pos: int):
        cleaned = text.strip()
        if cleaned in ("", "-", "+", ".", "-.", "+."):
            return (QValidator.State.Intermediate, text, pos)
        norm = cleaned.replace(",", ".")
        if norm.lower().endswith(("e", "e+", "e-")):
            return (QValidator.State.Intermediate, text, pos)
        try:
            val = float(norm)
        except ValueError:
            return (QValidator.State.Invalid, text, pos)
        if not math.isfinite(val):
            return (QValidator.State.Invalid, text, pos)
        if self.minimum() <= val <= self.maximum():
            return (QValidator.State.Acceptable, text, pos)
        return (QValidator.State.Intermediate, text, pos)

    def set_degrees(self, degrees: float) -> None:
        self._loaded_degrees = float(degrees)
        self._user_edited = False
        self._loading_degrees = True
        try:
            self.setValue(degrees)
            self._loaded_value = self.value()
        finally:
            self._loading_degrees = False

    def degrees_value(self) -> float:
        if self._loading_degrees or (not self._user_edited and self.value() == self._loaded_value):
            return self._loaded_degrees
        return self.value()
