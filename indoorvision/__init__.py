"""indoorvision: indoor object detection (YOLOv12) and two applications built on it,
a walkthrough-video object inventory with a 3D object map, and object detection in 360° panoramas."""

from .constants import CLASSES, CLASS_ID, default_weights

__version__ = "1.0.0"
__all__ = ["CLASSES", "CLASS_ID", "default_weights", "__version__"]
