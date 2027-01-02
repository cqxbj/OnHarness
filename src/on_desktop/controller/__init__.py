"""Desktop controller layer: domain composition root and window helpers."""

from .composer_controller import ComposerController
from .desktop_controller import DesktopController
from .dialog_controller import DialogController
from .session_controller import SessionController
from .settings_controller import SettingsController
from .window import configure_window
from .workspace_controller import WorkspaceController

__all__ = [
    "ComposerController",
    "DesktopController",
    "DialogController",
    "SessionController",
    "SettingsController",
    "WorkspaceController",
    "configure_window",
]
