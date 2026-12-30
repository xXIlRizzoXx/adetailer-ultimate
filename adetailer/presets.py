"""Named tab-configuration presets, shared across all tabs.

A "preset" is a saved snapshot of every widget value in a single ADetailer
tab, identified by a user-chosen name. Presets live in
`<extension_root>/user_presets.json` and are loaded once per UI build.

Each tab gets a dropdown to pick a preset + Load/Save/Delete buttons. Saving
or deleting from any tab updates the dropdowns in every tab so the user
doesn't have to reload the UI to see fresh presets.

Like persistence.py, every I/O error is swallowed so a corrupted file or
permission issue can never break a generation.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from threading import RLock
from typing import Any

from adetailer.json_file import read_json_object, set_aside

_EXT_ROOT = Path(__file__).resolve().parent.parent
_PRESETS_FILE = _EXT_ROOT / "user_presets.json"
# Preset actions are unqueued and can arrive from different tabs/sessions.
_PRESETS_LOCK = RLock()

# Reasonable preset name = letters, digits, spaces and the punctuation below
# (no path separators or quotes). Doesn't need to be airtight; this is just
# to keep the JSON keys + dropdown labels sane.
_VALID_NAME = re.compile(r"^[\w\- .,()\[\]+!?@#&]{1,80}$")
# The dropdowns' "no preset selected" entry (PRESET_NONE in aaaaaa/ui.py). A
# preset with this name could never be loaded, renamed or deleted in the UI.
_RESERVED_NAME = "(none)"
# A preset is a flat {setting: value} dict; an imported one nested deeper
# than this is skipped.
_MAX_IMPORT_DEPTH = 32
# A backup or antivirus program can hold the file for a moment while the WebUI
# starts: tries, and seconds between them (as persistence.py does).
_READ_RETRIES = 5
_READ_WAIT = 0.2


def _nested_too_deeply(value: Any) -> bool:
    """Whether dicts/lists in `value` go past _MAX_IMPORT_DEPTH (iterative walk)."""
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, (dict, list)):
            if depth > _MAX_IMPORT_DEPTH:
                return True
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, depth + 1) for child in children)
    return False


def _read_raw() -> tuple[dict[str, Any] | None, bool]:
    return read_json_object(_PRESETS_FILE)


def _load_raw() -> dict[str, Any]:
    data, _damaged = _read_raw()
    return {} if data is None else data


def library_unreadable() -> bool:
    """Whether the library file is there but is damaged or cannot be read
    right now: the functions below then see it as empty."""
    return _read_raw()[0] is None


# Set when a save had to set an unreadable library aside; shown once by the UI.
_recovery_note = ""


def take_recovery_note() -> str:
    """Return, once, the message about a library that was set aside."""
    global _recovery_note
    note, _recovery_note = _recovery_note, ""
    return note


def _replace_library(presets: dict[str, Any], damaged: bool) -> bool:
    """Write the library; a damaged file is kept under a new name first."""
    global _recovery_note
    if damaged:
        backup = set_aside(_PRESETS_FILE)
        if backup is None:
            return False
        # Set before writing: even if the write fails, the old library now
        # lives under the new name and the user should hear where.
        _recovery_note = (
            f"The old preset file could not be read and was kept as {backup.name}."
        )
    return _write_raw(presets)


def _write_raw(presets: dict[str, Any]) -> bool:
    """Atomically write the library; callers hold _PRESETS_LOCK.

    A failed write must be reported to callers instead of acknowledging a
    save, import, rename, or deletion that never reached disk.
    """
    try:
        # The file behind a symbolic link: replacing the link itself left the
        # shared file as it was.
        target = Path(os.path.realpath(_PRESETS_FILE))
        tmp = target.with_name(target.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.write(json.dumps(presets, indent=2, default=str))
            # On disk before the rename: after a power cut the library is
            # then the old or the new one, never a file of zero bytes.
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass  # best effort: some file systems cannot sync
        os.replace(tmp, target)
    # An encoding error caught here is a failed write too.
    except (OSError, RecursionError):
        return False
    return True


def load_presets() -> dict[str, dict[str, Any]]:
    """All known presets, mapping name -> {attr: value}."""
    raw = _load_raw()
    out: dict[str, dict[str, Any]] = {}
    for k, v in raw.items():
        if isinstance(v, dict) and isinstance(k, str):
            out[k] = v
    return out


def get_preset_names() -> list[str]:
    """Sorted list of preset names. Used to populate Gradio dropdowns."""
    return sorted(load_presets())


def wait_for_library() -> None:
    """Before the panel is built: gives a library file that cannot be read
    right now about a second, then says that the menus start empty. A damaged
    file is not waited for: the first save sets it aside, with its own note."""
    for left in range(_READ_RETRIES, -1, -1):
        data, damaged = _read_raw()
        if data is not None or damaged:
            return
        if left:
            time.sleep(_READ_WAIT)
    print(
        f"[-] ADetailer: {_PRESETS_FILE.name} could not be read, so the preset "
        "menus start empty. The file is not changed: click Reload UI to try again.",
        file=sys.stderr,
    )


def is_valid_name(name: str) -> bool:
    """Whether `name` is acceptable as a preset key."""
    return (
        bool(name)
        and bool(_VALID_NAME.match(name.strip()))
        and name.strip() != _RESERVED_NAME
    )


def save_preset(name: str, state: dict[str, Any]) -> bool:
    """Persist a single preset. Returns True on success.

    Drops `is_api` (transient marker, not a real user setting).
    """
    name = (name or "").strip()
    if not is_valid_name(name):
        return False
    with _PRESETS_LOCK:
        presets, damaged = _read_raw()
        if presets is None and not damaged:
            return False  # unreadable right now: leave the file alone
        presets = presets or {}
        presets[name] = {k: v for k, v in state.items() if k != "is_api"}
        return _replace_library(presets, damaged)


def _stored_name(presets: dict[str, Any], name: str) -> str:
    """The key `name` stands for: in a file written by hand a name can have
    spaces around it, which the menus show as it is."""
    name = name or ""
    return name if name in presets else name.strip()


def delete_preset(name: str) -> bool:
    """Remove a preset by name. Returns True if it existed and was removed."""
    with _PRESETS_LOCK:
        presets = _load_raw()
        name = _stored_name(presets, name)
        if name not in presets:
            return False
        presets.pop(name, None)
        return _write_raw(presets)


def get_preset(name: str) -> dict[str, Any]:
    """Return the preset's state dict, or {} if not found."""
    presets = load_presets()
    return presets.get(_stored_name(presets, name), {})


def export_presets_json() -> str:
    """Return the entire preset library as a JSON string.

    Used by the UI export button to feed a `gr.File` download. The format
    matches the on-disk `user_presets.json` exactly, so a round-trip
    export → import is byte-identical (modulo key ordering).
    """
    presets = _load_raw()
    return json.dumps(presets, indent=2, default=str, sort_keys=True)


def import_presets_json(payload: str, *, overwrite: bool = False) -> tuple[int, int, list[str]]:
    """Merge an exported JSON payload into the local preset library.

    Parameters
    ----------
    payload : str
        Raw JSON text. Must decode to a dict[str, dict].
    overwrite : bool
        If True, incoming presets replace any local preset with the same
        name. If False, conflicting names are skipped and reported in the
        ``skipped`` list of the return tuple.

    Returns
    -------
    (added, replaced, skipped) : tuple[int, int, list[str]]
        - ``added``    — number of new preset names written.
        - ``replaced`` — number of existing presets overwritten (only > 0
          when ``overwrite=True``).
        - ``skipped``  — list of names skipped (conflicts when
          ``overwrite=False``, plus any names that fail `is_valid_name` or
          whose preset is nested deeper than `_MAX_IMPORT_DEPTH`; an
          entry that is not a {setting: value} dict is left out without
          being listed).

    If the library cannot be written, added and replaced are both zero and
    the incoming valid names are reported as skipped.
    """
    try:
        incoming = json.loads(payload)
    except (ValueError, TypeError, RecursionError):  # JSONDecodeError is a ValueError
        return 0, 0, []
    if not isinstance(incoming, dict):
        return 0, 0, []

    with _PRESETS_LOCK:
        current, damaged = _read_raw()
        unavailable = current is None and not damaged
        current = current or {}
        added = 0
        replaced = 0
        skipped: list[str] = []
        changed: list[str] = []
        for name, value in incoming.items():
            if not isinstance(name, str) or not isinstance(value, dict):
                continue
            clean_name = name.strip()
            if not is_valid_name(clean_name) or _nested_too_deeply(value):
                skipped.append(name)
                continue
            if clean_name in current:
                if overwrite:
                    current[clean_name] = {k: v for k, v in value.items() if k != "is_api"}
                    changed.append(clean_name)
                    replaced += 1
                else:
                    skipped.append(clean_name)
                continue
            current[clean_name] = {k: v for k, v in value.items() if k != "is_api"}
            changed.append(clean_name)
            added += 1

        if (added or replaced) and (
            unavailable or not _replace_library(current, damaged)
        ):
            return 0, 0, [*skipped, *changed]
        return added, replaced, skipped


def rename_preset(old_name: str, new_name: str) -> tuple[bool, str]:
    """Rename a preset on disk.

    Returns (success, message). On failure `message` describes why so the
    UI can surface it (preset missing, invalid name, name already taken).
    """
    old_name = old_name or ""
    new_name = (new_name or "").strip()
    if not old_name.strip():
        return False, "no preset selected"
    if not is_valid_name(new_name):
        return False, f"invalid name '{new_name}'"
    with _PRESETS_LOCK:
        presets = _load_raw()
        old_name = _stored_name(presets, old_name)
        if new_name == old_name:
            return True, "no change"
        if old_name not in presets:
            return False, f"preset '{old_name}' not found"
        if new_name in presets:
            return False, f"'{new_name}' already exists"
        presets[new_name] = presets.pop(old_name)
        if not _write_raw(presets):
            return False, "could not write preset file"
        return True, "ok"
