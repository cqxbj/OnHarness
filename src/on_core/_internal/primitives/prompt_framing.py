"""Layer-0 prompt framing primitives: escaped untrusted blocks and elements.

Harness-owned XML-like delimiters (``<memories>...</memories>``,
``<project-instructions>...</project-instructions>``, ``<task-result>...``,
``<agent status>...``, ``<harness-notice>...``) are only useful when untrusted
content cannot reproduce or close them. This module is the single place that
escapes attacker-controlled text and attributes before inserting it into such
markup.
"""

from __future__ import annotations

import html
import re
from collections.abc import Mapping, Sequence

_TAG_NAME_RE = re.compile(r"^[a-z][a-z0-9-]*(?: [a-z][a-z0-9-]*)*$")
_ATTR_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")


def escape_text(text: str) -> str:
    """Escape untrusted text for a prompt block body (quotes stay readable)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return html.escape(text, quote=False)


def escape_attr(text: str) -> str:
    """Escape an attribute value, including quote characters."""
    if not isinstance(text, str):
        raise TypeError("attribute values must be strings")
    return html.escape(text, quote=True)


def _open_tag(tag: str, attrs: Mapping[str, str] | None) -> str:
    if not isinstance(tag, str) or _TAG_NAME_RE.fullmatch(tag) is None:
        raise ValueError(f"invalid prompt tag name: {tag!r}")
    parts = [f"<{tag}"]
    if attrs is not None:
        for name, value in attrs.items():
            if not isinstance(name, str) or _ATTR_NAME_RE.fullmatch(name) is None:
                raise ValueError(f"invalid prompt attribute name: {name!r}")
            parts.append(f' {name}="{escape_attr(value)}"')
    parts.append(">")
    return "".join(parts)


def render_untrusted_element(
    tag: str,
    body: str,
    *,
    attrs: Mapping[str, str] | None = None,
) -> str:
    """Render inline ``<tag ...>escaped body</tag>`` markup."""
    return f"{_open_tag(tag, attrs)}{escape_text(body)}</{tag}>"


def render_untrusted_block(
    tag: str,
    body: str,
    *,
    attrs: Mapping[str, str] | None = None,
) -> str:
    """Render multiline ``<tag ...>\\nescaped body\\n</tag>`` markup."""
    return f"{_open_tag(tag, attrs)}\n{escape_text(body)}\n</{tag}>"


def render_container(tag: str, children: Sequence[str]) -> str:
    """Wrap already-rendered child markup in a harness-owned container tag.

    ``children`` must contain only markup produced by this module or static
    harness text already passed through :func:`escape_text`; never pass raw
    untrusted content directly.
    """
    for child in children:
        if not isinstance(child, str):
            raise TypeError("container children must be strings")
    body = "\n".join(children)
    return f"{_open_tag(tag, None)}\n{body}\n</{tag}>"
