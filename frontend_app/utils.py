import os
import sys
import shutil
import subprocess
from pathlib import Path

from PyQt6.QtGui import QPixmap, QImage


def pil_to_qpixmap(pil_img):
    pil_img = pil_img.convert("RGB")
    data = pil_img.tobytes("raw", "RGB")
    qimg = QImage(
        data,
        pil_img.width,
        pil_img.height,
        pil_img.width * 3,
        QImage.Format.Format_RGB888
    )
    return QPixmap.fromImage(qimg)


def safe_open_file(path: str) -> bool:
    if not path:
        return False
    p = Path(path)
    if not p.exists():
        return False

    try:
        if sys.platform.startswith("linux"):
            if shutil.which("xdg-open"):
                subprocess.Popen(["xdg-open", str(p)])
                return True
            if shutil.which("gio"):
                subprocess.Popen(["gio", "open", str(p)])
                return True
            return False
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
            return True
        elif os.name == "nt":
            os.startfile(str(p))
            return True
    except Exception:
        return False
    return False


def first_value(item: dict, keys):
    for key in keys:
        value = item.get(key)
        if value:
            return value
    return ""


def first_existing_value(item: dict, keys):
    for key in keys:
        value = item.get(key)
        if value and Path(value).exists():
            return value
    return ""


def get_original_path(item: dict):
    keys = [
        "original_path",
        "image_path",
        "source_path",
        "path",
        "file_path",
    ]
    return first_existing_value(item, keys) or first_value(item, keys)


def get_thumbnail_path(item: dict):
    keys = [
        "thumbnail_path",
        "thumb_path",
        "preview_path",
        "original_path",
        "image_path",
        "source_path",
        "path",
    ]
    return first_existing_value(item, keys) or first_value(item, keys)


def get_control_path(item: dict, control_name: str):
    mapping = {
        "canny": ["canny_path", "control_canny_path"],
        "pose": ["pose_path", "openpose_path", "control_pose_path"],
        "depth": ["depth_path", "control_depth_path"],
        "lineart": ["lineart_path", "control_lineart_path"],
    }
    keys = mapping.get(control_name, [])
    return first_existing_value(item, keys) or first_value(item, keys)


def safe_open_url(url: str) -> bool:
    if not url:
        return False
    try:
        import webbrowser
        return webbrowser.open(url)
    except Exception:
        return False
