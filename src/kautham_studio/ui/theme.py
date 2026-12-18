STYLE = """
QWidget { background: #101e2c; color: #e5eef7; font: 14px "Inter", "Segoe UI", sans-serif; }
QWidget#bar, QFrame#panel { background: #16283a; border-radius: 10px; }
QLabel { background: transparent; }
QLabel#brand { font-size: 22px; font-weight: 700; color: #65eccb; }
QLabel#heading { font-size: 18px; font-weight: 600; }
QLabel#hint { color: #a7bbd2; font-size: 13px; }
QPushButton, QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    border: 1px solid #365067; border-radius: 6px; padding: 7px 9px; background: #1c3044;
}
QPushButton:hover { background: #29465f; border-color: #82accb; }
QPushButton:checked, QPushButton#primary { color: #0b2330; background: #62e6c6; font-weight: 600; }
QPushButton#primary:hover { background: #92f2d9; }
QPushButton:disabled { color: #718aa1; background: #1a2a3a; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #5fe2c3; }
QProgressBar { background:#263b4e; border:0; border-radius:4px; max-height:8px; }
QProgressBar::chunk { background:#62e6c6; border-radius:4px; }
QScrollArea { border: none; }
QToolTip { color:#101e2c; background:#e5eef7; }
"""
