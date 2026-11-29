"""Saved page copy. Edit controls exist only on this computer."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
STORY_PATH = ROOT / "story.json"


def load_story() -> dict[str, str]:
    if not STORY_PATH.exists():
        return {}
    try:
        saved = json.loads(STORY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(saved, dict):
        return {}
    return {str(key): str(value) for key, value in saved.items()}


def save_story(blocks: dict[str, str]) -> None:
    STORY_PATH.write_text(json.dumps(blocks, indent=2) + "\n", encoding="utf-8")


def load_story_history() -> dict[str, list[str]]:
    path = STORY_PATH.with_name("story_history.json")
    if not path.exists():
        return {}
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(saved, dict):
        return {}
    history: dict[str, list[str]] = {}
    for key, versions in saved.items():
        if isinstance(versions, list):
            history[str(key)] = [str(item) for item in versions if str(item).strip()]
    return history


def save_story_history(history: dict[str, list[str]]) -> None:
    STORY_PATH.with_name("story_history.json").write_text(
        json.dumps(history, indent=2) + "\n",
        encoding="utf-8",
    )


def archive_story(key: str, text: str) -> None:
    """Keep the wording a save is about to replace."""
    text = text.strip()
    if not text:
        return
    history = load_story_history()
    versions = history.get(key, [])
    if versions and versions[-1] == text:
        return
    versions.append(text)
    history[key] = versions[-8:]
    save_story_history(history)


def _removed_text(text: str) -> bool:
    return "".join(text.split()).lower() in {"delete", "deleted"}


def personal_copy() -> bool:
    """True only for the app running on this computer. The published site is view only."""
    if os.path.isdir("/mount/src"):
        return False
    try:
        url = str(st.context.url or "").lower()
        headers = st.context.headers
    except Exception:
        return False
    host = ""
    forwarded = ""
    if headers is not None:
        host = str(headers.get("Host") or headers.get("host") or "").lower()
        forwarded = str(headers.get("X-Forwarded-Host") or headers.get("x-forwarded-host") or "").lower()
    public = f"{url} {host} {forwarded}"
    if any(mark in public for mark in ("streamlit.app", "streamlit.io", "streamlit.cloud")):
        return False
    # A proxy in front of the process means this is not the local editor.
    if forwarded:
        return False
    return url.startswith("http://localhost") or url.startswith("http://127.0.0.1")


def story_removed(key: str) -> bool:
    return _removed_text(load_story().get(key, ""))


def story_line(key: str, default: str) -> str:
    saved = load_story().get(key, "")
    if _removed_text(saved):
        return ""
    if saved.strip():
        return saved
    return default


def story_html(text: str) -> str:
    return "<br>".join(html.escape(line) for line in text.split("\n"))


def story_paragraph(key: str, default: str, css_class: str) -> None:
    """Show one story paragraph. On localhost, Edit underneath opens that paragraph only."""
    shown = story_line(key, default)
    if story_removed(key) or not shown.strip():
        return
    state_key = f"story_edit_{key}"
    editing = personal_copy() and st.session_state.get("story_editing") == key
    if editing:
        if state_key not in st.session_state:
            st.session_state[state_key] = story_line(key, default)
        _left, mid, _right = st.columns([0.2, 2.6, 0.2])
        with mid:
            with st.form(f"story_form_{key}"):
                st.text_area("Paragraph", key=state_key, height=220, label_visibility="collapsed")
                st.caption("Clear the box and save to bring back the original.")
                save_col, cancel_col = st.columns(2)
                with save_col:
                    do_save = st.form_submit_button("Save", type="primary")
                with cancel_col:
                    do_cancel = st.form_submit_button("Cancel")
        if do_save:
            text = st.session_state.get(state_key, "").strip()
            current = story_line(key, default).strip()
            if current and current != text:
                archive_story(key, current)
            saved = load_story()
            if text and text != default.strip():
                saved[key] = text
            else:
                saved.pop(key, None)
            save_story(saved)
            st.session_state["story_editing"] = None
            st.session_state.pop(state_key, None)
            st.toast("Saved")
            st.rerun()
        if do_cancel:
            st.session_state["story_editing"] = None
            st.session_state.pop(state_key, None)
            st.rerun()
        return
    st.markdown(
        f'<p class="{css_class}">{story_html(shown)}</p>',
        unsafe_allow_html=True,
    )
    if not personal_copy():
        return
    _story_previous(key, default, with_edit=True)


def _story_previous(key: str, default: str, *, with_edit: bool = False) -> None:
    """On localhost, step back to the wording the last save replaced."""
    versions = load_story_history().get(key, [])
    if not personal_copy():
        return
    if with_edit and not versions:
        _left, mid, _right = st.columns([1, 0.28, 1])
        with mid:
            if st.button("Edit", key=f"story_edit_btn_{key}"):
                st.session_state["story_editing"] = key
                st.rerun()
        return
    if not with_edit and not versions:
        return
    _left, mid, _right = st.columns([1, 0.55, 1])
    with mid:
        edit_col, prev_col = st.columns(2)
        if with_edit:
            with edit_col:
                if st.button("Edit", key=f"story_edit_btn_{key}"):
                    st.session_state["story_editing"] = key
                    st.rerun()
        with prev_col:
            if versions and st.button("Previous version", key=f"story_prev_{key}"):
                history = load_story_history()
                stack = history.get(key, [])
                prior = stack.pop()
                current = story_line(key, default).strip()
                if current and current != prior:
                    stack.append(current)
                if stack:
                    history[key] = stack[-8:]
                else:
                    history.pop(key, None)
                save_story_history(history)
                saved = load_story()
                if prior.strip() == default.strip():
                    saved.pop(key, None)
                else:
                    saved[key] = prior
                save_story(saved)
                st.rerun()
