"""Desktop controller layer: commands, lifecycle, and state publishing."""

from .desktop_controller import DesktopController
from .window import configure_window

__all__ = ["DesktopController", "configure_window"]
