"""Skills settings panel: discovered user/project skill packs."""

from __future__ import annotations

from collections.abc import Callable

import flet as ft

from on_core import contracts

from ...formatting import format_workspace
from ..theme import (
    RADIUS_CONTROL,
    Palette,
    mono_style,
)
from ..widgets import (
    empty_status,
    icon_action_button,
)
from .settings_kit import (
    collection_card,
    collection_header,
    empty_state,
    leading_icon,
    list_divider,
    panel_header,
    path_line,
)


def _skill_row(
    skill: contracts.SkillOutput,
    palette: Palette,
) -> ft.Container:
    return ft.Container(
        data=f"skill-card-{skill.name}",
        content=ft.Row(
            [
                leading_icon(palette, ft.Icons.AUTO_STORIES_OUTLINED),
                ft.Column(
                    [
                        ft.Text(
                            str(skill.name),
                            size=palette.fs(14),
                            weight=ft.FontWeight.W_600,
                            color=palette.text,
                            style=ft.TextStyle(letter_spacing=-0.15),
                        ),
                        ft.Text(
                            str(skill.description),
                            size=palette.fs(12),
                            color=palette.text_secondary,
                            style=ft.TextStyle(height=1.45),
                            max_lines=2,
                            overflow=ft.TextOverflow.ELLIPSIS,
                        ),
                    ],
                    spacing=3,
                    tight=True,
                    expand=True,
                    horizontal_alignment=ft.CrossAxisAlignment.START,
                ),
            ],
            spacing=12,
            vertical_alignment=ft.CrossAxisAlignment.START,
        ),
        padding=ft.Padding.symmetric(horizontal=16, vertical=15),
    )


def _skill_section(
    palette: Palette,
    *,
    title: str,
    description: str,
    skills: list[contracts.SkillOutput],
) -> ft.Container:
    rows: list[ft.Control] = []
    for index, skill in enumerate(skills):
        if index:
            rows.append(list_divider(palette, indent=52))
        rows.append(_skill_row(skill, palette))
    return collection_card(
        palette,
        header=collection_header(
            palette,
            title=title,
            meta=str(len(skills)),
            description=description,
        ),
        rows=rows,
    )


def SkillsPanel(
    palette: Palette,
    *,
    skills: tuple[contracts.SkillOutput, ...],
    user_skills_path: str,
    on_refresh: Callable[[], None] | None = None,
    on_open_folder: Callable[[], None] | None = None,
    status: tuple[str, bool] = empty_status(),
) -> ft.Column:
    user_skills = [skill for skill in skills if skill.scope == contracts.SkillScope.USER]
    project_skills = [skill for skill in skills if skill.scope == contracts.SkillScope.PROJECT]

    actions: list[ft.Control] = []
    if on_refresh is not None:
        actions.append(
            icon_action_button(
                palette,
                ft.Icons.REFRESH_ROUNDED,
                tooltip="Refresh skills",
                data="Refresh skills",
                on_click=lambda _e: on_refresh(),
            )
        )
    if on_open_folder is not None:
        actions.append(
            icon_action_button(
                palette,
                ft.Icons.FOLDER_OPEN_OUTLINED,
                tooltip="Open skills folder",
                data="Open folder",
                on_click=lambda _e: on_open_folder(),
            )
        )

    status_text, status_error = status
    path_display = format_workspace(user_skills_path or "~/.on-harness/skills")
    body: list[ft.Control] = [
        panel_header(
            palette,
            title="Skills",
            description="Instruction packs loaded on demand.",
            actions=actions,
            notice=(
                (status_text, palette.red if status_error else palette.accent)
                if status_text
                else None
            ),
            children=[path_line(palette, path_display)],
        )
    ]
    if not skills:
        body.append(
            empty_state(
                palette,
                icon=ft.Icons.AUTO_AWESOME_OUTLINED,
                title="No skills yet",
                description="Add a SKILL.md to the folder above, then refresh.",
            )
        )
    else:
        if project_skills:
            body.append(
                _skill_section(
                    palette,
                    title="Project skills",
                    description="Overrides user skills with the same name.",
                    skills=project_skills,
                )
            )
        if user_skills:
            body.append(
                _skill_section(
                    palette,
                    title="User skills",
                    description="Available in every workspace.",
                    skills=user_skills,
                )
            )
    body.append(
        ft.Row(
            [
                ft.Text(
                    "Activate from the composer with",
                    size=palette.fs(11.5),
                    color=palette.text_secondary,
                ),
                ft.Container(
                    content=ft.Text(
                        "/skill/<name>",
                        style=mono_style(
                            palette,
                            size=11,
                            color=palette.text_secondary,
                        ),
                    ),
                    bgcolor=palette.surface,
                    border=ft.Border.all(1, palette.border),
                    border_radius=RADIUS_CONTROL - 2,
                    padding=ft.Padding.symmetric(horizontal=7, vertical=2),
                ),
            ],
            spacing=6,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
    )
    return ft.Column(
        body,
        spacing=16,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )
