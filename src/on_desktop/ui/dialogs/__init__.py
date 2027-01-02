"""Dialog View components and page-level modal builders."""

from .dialogs import (
    DialogSlot,
    build_approval_dialog,
    build_ask_user_dialog,
    build_link_confirm_dialog,
    build_new_project_dialog,
    build_remove_project_dialog,
    build_tool_detail_dialog,
    build_workspace_confirm_dialog,
)

__all__ = [
    "DialogSlot",
    "build_approval_dialog",
    "build_ask_user_dialog",
    "build_link_confirm_dialog",
    "build_new_project_dialog",
    "build_remove_project_dialog",
    "build_tool_detail_dialog",
    "build_workspace_confirm_dialog",
]
