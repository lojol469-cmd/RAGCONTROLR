from pathlib import Path

from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QWidget,
    QFrame,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QSizePolicy,
)

from frontend_app.utils import get_thumbnail_path, get_original_path


class ClickableFrame(QFrame):
    def __init__(self, on_click=None, parent=None):
        super().__init__(parent)
        self.on_click = on_click

    def mousePressEvent(self, event):
        if self.on_click:
            self.on_click()
        super().mousePressEvent(event)


class ItemCard(ClickableFrame):
    def __init__(self, item: dict, on_select):
        super().__init__(on_click=lambda: on_select(item))
        self.item = item
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setObjectName("ItemCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self.image_label = QLabel("No image")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumHeight(150)
        self.image_label.setStyleSheet("background:#101010; border-radius:8px;")
        layout.addWidget(self.image_label)

        title = item.get("title") or item.get("filename") or item.get("id", "untitled")
        title_label = QLabel(title)
        title_label.setWordWrap(True)
        title_label.setStyleSheet("font-weight: 700;")
        layout.addWidget(title_label)

        id_label = QLabel(item.get("id", ""))
        id_label.setWordWrap(True)
        id_label.setStyleSheet("color:#9aa0a6; font-size:11px;")
        layout.addWidget(id_label)

        tags = ", ".join(item.get("tags", [])[:8])
        tags_label = QLabel(tags if tags else "No tags")
        tags_label.setWordWrap(True)
        tags_label.setStyleSheet("color:#8ab4f8;")
        layout.addWidget(tags_label)

        flags = []
        for key, label in [
            ("has_canny", "canny"),
            ("has_pose", "pose"),
            ("has_depth", "depth"),
            ("has_lineart", "lineart"),
        ]:
            if item.get(key):
                flags.append(label)
        flags_label = QLabel(" | ".join(flags) if flags else "no controls")
        flags_label.setStyleSheet("color:#81c995;")
        layout.addWidget(flags_label)

        self.load_image()

    def load_image(self):
        img_path = get_thumbnail_path(self.item) or get_original_path(self.item)
        if not img_path or not Path(img_path).exists():
            self.image_label.setText("Image not found")
            return
        pix = QPixmap(img_path)
        if pix.isNull():
            self.image_label.setText("Image load failed")
            return
        self.image_label.setPixmap(
            pix.scaled(
                QSize(260, 170),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class PreviewCard(QFrame):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.title = title
        self.current_path = ""
        self.remote_url = ""
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setObjectName("PreviewCard")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet("font-weight:700; color:#8ab4f8;")
        layout.addWidget(self.title_label)

        self.image_label = QLabel("Missing")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumHeight(120)
        self.image_label.setStyleSheet("background:#101010; border-radius:8px;")
        layout.addWidget(self.image_label)

        self.info_label = QLabel("No file")
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet("color:#9aa0a6; font-size:11px;")
        layout.addWidget(self.info_label)

        self.open_btn = QPushButton(f"Open {title}")
        layout.addWidget(self.open_btn)

    def set_path(self, path: str, remote_url: str = ""):
        self.current_path = path or ""
        self.remote_url = remote_url or ""
        if not self.current_path:
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("Missing")
            self.info_label.setText("No file")
            return

        p = Path(self.current_path)
        if not p.exists():
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("Missing")
            self.info_label.setText(self.current_path)
            return

        pix = QPixmap(str(p))
        if pix.isNull():
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("Load failed")
            self.info_label.setText(p.name)
            return

        self.image_label.setText("")
        self.image_label.setPixmap(
            pix.scaled(
                QSize(220, 140),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        self.info_label.setText(p.name)
