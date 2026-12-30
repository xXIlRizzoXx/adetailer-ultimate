import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from adetailer import json_file, presets


@pytest.fixture
def preset_file(tmp_path, monkeypatch):
    path = tmp_path / "user_presets.json"
    monkeypatch.setattr(presets, "_PRESETS_FILE", path)
    return path


def test_simultaneous_saves_preserve_both_presets(preset_file, monkeypatch):
    first_read = Event()
    second_read = Event()
    original_load = presets._read_raw

    def overlapping_load():
        current = original_load()
        if not first_read.is_set():
            first_read.set()
            second_read.wait(timeout=0.2)
        else:
            second_read.set()
        return current

    monkeypatch.setattr(presets, "_read_raw", overlapping_load)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(presets.save_preset, "faces", {"ad_prompt": "face"})
        assert first_read.wait(timeout=2)
        second = pool.submit(presets.save_preset, "hands", {"ad_prompt": "hand"})
        assert first.result(timeout=2)
        assert second.result(timeout=2)

    assert presets.load_presets() == {
        "faces": {"ad_prompt": "face"},
        "hands": {"ad_prompt": "hand"},
    }


def test_an_exported_library_imports_whole_into_an_empty_one(
    preset_file, tmp_path, monkeypatch
):
    # The Export button's own content: it is the user's backup copy.
    library = {
        "caf\u00e9": {"ad_prompt": "caf\u00e9, __eyes__ \\(a\\)\nline 2", "ad_tab_enable": True},
        "hands": {"ad_model": "hand_yolov8n.pt", "ad_confidence": 0.45, "ad_prompt": ""},
    }
    for name, state in library.items():
        assert presets.save_preset(name, state)
    exported = presets.export_presets_json()

    monkeypatch.setattr(presets, "_PRESETS_FILE", tmp_path / "another_webui.json")
    assert presets.load_presets() == {}
    assert presets.import_presets_json(exported) == (2, 0, [])
    assert presets.load_presets() == library


def test_delete_and_rename_change_the_file_and_only_the_named_preset(preset_file):
    face, hand = {"ad_prompt": "face"}, {"ad_prompt": "hand"}
    assert presets.save_preset("faces", face)
    assert presets.save_preset("hands", hand)

    # A name already taken: the other preset must not be replaced.
    assert presets.rename_preset("faces", "hands") == (False, "'hands' already exists")
    assert presets.load_presets() == {"faces": face, "hands": hand}

    assert presets.rename_preset("faces", "eyes") == (True, "ok")
    assert presets.load_presets() == {"eyes": face, "hands": hand}

    assert presets.delete_preset("eyes")
    assert presets.load_presets() == {"hands": hand}
    assert not presets.delete_preset("eyes")
    assert presets.load_presets() == {"hands": hand}


@pytest.mark.parametrize("operation", ["save", "delete", "rename", "import"])
def test_failed_writes_are_not_reported_as_success(
    preset_file, monkeypatch, operation
):
    assert presets.save_preset("original", {"ad_prompt": "keep me"})
    original_bytes = preset_file.read_bytes()

    def fail_replace(*args):
        raise OSError

    monkeypatch.setattr(presets.os, "replace", fail_replace)
    if operation == "save":
        assert not presets.save_preset("new", {"ad_prompt": "new"})
    elif operation == "delete":
        assert not presets.delete_preset("original")
    elif operation == "rename":
        ok, message = presets.rename_preset("original", "renamed")
        assert not ok
        assert "write" in message
    else:
        added, replaced, skipped = presets.import_presets_json(
            '{"new":{"ad_prompt":"new"},"original":{"ad_prompt":"replacement"}}',
            overwrite=True,
        )
        assert (added, replaced) == (0, 0)
        assert set(skipped) == {"new", "original"}

    assert preset_file.read_bytes() == original_bytes


def test_import_keeps_conflicts_unless_overwrite_requested(preset_file):
    assert presets.save_preset("original", {"ad_prompt": "keep me"})
    payload = '{"original":{"ad_prompt":"replace me","is_api":false}}'
    assert presets.import_presets_json(payload) == (0, 0, ["original"])
    assert presets.get_preset("original") == {"ad_prompt": "keep me"}
    assert presets.import_presets_json(payload, overwrite=True) == (0, 1, [])
    assert presets.get_preset("original") == {"ad_prompt": "replace me"}


def test_dropdown_placeholder_name_is_reserved(preset_file):
    # "(none)" is the dropdowns' "no preset selected" entry: a preset with that
    # name could be saved but never loaded, renamed or deleted in the UI.
    assert not presets.is_valid_name("(none)")
    assert not presets.is_valid_name(" (none) ")
    assert not presets.save_preset("(none)", {"ad_prompt": "face"})
    assert presets.save_preset("faces", {"ad_prompt": "face"})
    assert presets.rename_preset("faces", "(none)") == (False, "invalid name '(none)'")
    payload = '{"(none)": {"ad_prompt": "face"}}'
    assert presets.import_presets_json(payload, overwrite=True) == (0, 0, ["(none)"])
    assert presets.get_preset_names() == ["faces"]
    # Parentheses stay allowed in ordinary names.
    assert presets.is_valid_name("face (close-up)")


def test_reserved_name_matches_the_ui_placeholder():
    import ast
    from pathlib import Path

    ui = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(ui.read_text(encoding="utf-8"))
    placeholder = next(
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", "") == "PRESET_NONE" for t in node.targets)
    )
    assert placeholder == presets._RESERVED_NAME


def test_unreadable_encoding_does_not_break_ui_startup(preset_file):
    preset_file.write_bytes('{"caf\xe9": {"ad_prompt": "face"}}'.encode("cp1252"))
    assert presets.load_presets() == {}


def test_library_with_byte_order_mark_is_read(preset_file):
    preset_file.write_bytes(b'\xef\xbb\xbf{"faces": {"ad_prompt": "face"}}')
    assert presets.load_presets() == {"faces": {"ad_prompt": "face"}}
    assert presets.save_preset("hands", {"ad_prompt": "hand"})
    assert set(presets.load_presets()) == {"faces", "hands"}


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-be", "utf-32"])
def test_library_saved_as_utf16_is_read(preset_file, encoding):
    # Windows PowerShell 5.1 (">", Out-File) and Notepad's "Unicode" save
    # UTF-16. Class-name sidecars were read in it; the preset library was
    # treated as damaged, so every preset vanished from the dropdowns and the
    # next save set the whole library aside.
    preset_file.write_bytes('{"faces": {"ad_prompt": "face"}}'.encode(encoding))
    assert presets.load_presets() == {"faces": {"ad_prompt": "face"}}
    assert presets.save_preset("hands", {"ad_prompt": "hand"})
    assert presets.load_presets() == {
        "faces": {"ad_prompt": "face"},
        "hands": {"ad_prompt": "hand"},
    }
    assert not list(preset_file.parent.glob("user_presets.unreadable-*"))


DAMAGED_LIBRARIES = {
    "cp1252": '{"caf\xe9": {"ad_prompt": "face"}}'.encode("cp1252"),
    "trailing-comma": b'{"faces": {"ad_prompt": "face"},}',
    "not-an-object": b'[{"ad_prompt": "face"}]',
}


@pytest.mark.parametrize("operation", ["save", "import"])
@pytest.mark.parametrize("damage", DAMAGED_LIBRARIES)
def test_unreadable_library_is_kept_aside_before_a_save(
    preset_file, operation, damage
):
    original = DAMAGED_LIBRARIES[damage]
    preset_file.write_bytes(original)
    presets.take_recovery_note()

    if operation == "save":
        assert presets.save_preset("new", {"ad_prompt": "new"})
    else:
        assert presets.import_presets_json('{"new":{"ad_prompt":"new"}}') == (1, 0, [])

    assert presets.load_presets() == {"new": {"ad_prompt": "new"}}
    backups = list(preset_file.parent.glob("user_presets.unreadable-*.json"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == original
    note = presets.take_recovery_note()
    assert backups[0].name in note
    assert presets.take_recovery_note() == ""


@pytest.mark.parametrize("operation", ["delete", "rename"])
def test_unreadable_library_is_left_alone_when_nothing_is_written(
    preset_file, operation
):
    original = DAMAGED_LIBRARIES["cp1252"]
    preset_file.write_bytes(original)
    if operation == "delete":
        assert not presets.delete_preset("faces")
    else:
        assert not presets.rename_preset("faces", "renamed")[0]
    assert preset_file.read_bytes() == original
    assert not list(preset_file.parent.glob("user_presets.unreadable-*"))


@pytest.mark.parametrize("operation", ["save", "import"])
def test_library_that_cannot_be_read_right_now_is_not_replaced(
    preset_file, monkeypatch, operation
):
    assert presets.save_preset("original", {"ad_prompt": "keep me"})
    original = preset_file.read_bytes()

    def locked(*_args, **_kwargs):
        raise PermissionError("file in use")

    with monkeypatch.context() as patched:
        patched.setattr(type(preset_file), "read_bytes", locked)
        if operation == "save":
            assert not presets.save_preset("new", {"ad_prompt": "new"})
        else:
            added, replaced, skipped = presets.import_presets_json(
                '{"new":{"ad_prompt":"new"}}'
            )
            assert (added, replaced, skipped) == (0, 0, ["new"])
    assert preset_file.read_bytes() == original
    assert not list(preset_file.parent.glob("user_presets.unreadable-*"))


def test_undecodable_library_is_damaged_not_fatal(preset_file):
    preset_file.write_text("[" * 100_000 + "]" * 100_000, encoding="utf-8")
    assert presets.load_presets() == {}
    assert presets.save_preset("new", {"ad_prompt": "new"})
    assert len(list(preset_file.parent.glob("user_presets.unreadable-*.json"))) == 1


@pytest.mark.parametrize(
    "payload",
    ["[" * 100_000, '{"face": {"ad_steps": ' + "1" * 5000 + "}}"],
    ids=["bad-structure", "bad-number"],
)
def test_undecodable_import_is_rejected_not_fatal(preset_file, payload):
    # Neither payload can be decoded: the import is refused and nothing is
    # written.
    import sys

    if "1" * 5000 in payload:
        if not hasattr(sys, "set_int_max_str_digits"):
            pytest.skip("not applicable here")
        limit = sys.get_int_max_str_digits()
        sys.set_int_max_str_digits(4300)  # the same value in every environment
        try:
            result = presets.import_presets_json(payload)
        finally:
            sys.set_int_max_str_digits(limit)
    else:
        result = presets.import_presets_json(payload)

    assert result == (0, 0, [])
    assert not preset_file.exists()


@pytest.mark.parametrize("operation", ["import", "import-overwrite", "save", "rename", "delete"])
def test_library_that_cannot_be_encoded_is_reported_not_fatal(
    preset_file, monkeypatch, operation
):
    # A library that cannot be encoded: every write reports a failure and the
    # file on disk is kept. The encoding error is patched in.
    import json
    from types import SimpleNamespace

    assert presets.save_preset("original", {"ad_prompt": "face"})
    original = preset_file.read_bytes()

    def cannot_encode(*_args, **_kwargs):
        msg = "cannot encode"
        raise RecursionError(msg)

    monkeypatch.setattr(presets, "json", SimpleNamespace(loads=json.loads, dumps=cannot_encode))
    if operation == "import":
        result = presets.import_presets_json('{"hands": {"ad_prompt": "hand"}}')
        assert result == (0, 0, ["hands"])
    elif operation == "import-overwrite":
        result = presets.import_presets_json(
            '{"hands": {"ad_prompt": "hand"}, "original": {"ad_prompt": "eyes"}}',
            overwrite=True,
        )
        assert result == (0, 0, ["hands", "original"])
    elif operation == "save":
        assert not presets.save_preset("hands", {"ad_prompt": "hand"})
    elif operation == "rename":
        ok, message = presets.rename_preset("original", "renamed")
        assert not ok
        assert "write" in message
    else:
        assert not presets.delete_preset("original")

    assert preset_file.read_bytes() == original
    # Not monkeypatch.undo(): that would also point _PRESETS_FILE back at the
    # real library.
    monkeypatch.setattr(presets, "json", json)
    assert presets.import_presets_json('{"hands": {"ad_prompt": "hand"}}') == (1, 0, [])


@pytest.mark.parametrize("overwrite", [False, True])
def test_import_of_a_preset_nested_too_deeply_is_refused(preset_file, overwrite):
    # A preset nested too deeply is skipped and reported, and the library on
    # disk is left as it was.
    assert presets.save_preset("original", {"ad_prompt": "face"})
    original = preset_file.read_bytes()
    deep = '{"x": ' + "[" * 100 + "]" * 100 + "}"

    result = presets.import_presets_json(
        '{"deep": ' + deep + ', "original": ' + deep + "}", overwrite=overwrite
    )

    assert result == (0, 0, ["deep", "original"])
    assert preset_file.read_bytes() == original
    assert presets.get_preset_names() == ["original"]
    assert not list(preset_file.parent.glob("user_presets.unreadable-*"))
    # A normal preset beside it, also with a list value, still imports.
    assert presets.import_presets_json(
        '{"deep": ' + deep + ', "hands": {"ad_prompt": "hand", "x": [["hand"]]}}'
    ) == (1, 0, ["deep"])
    assert presets.get_preset_names() == ["hands", "original"]
    assert presets.get_preset("hands") == {"ad_prompt": "hand", "x": [["hand"]]}


def test_import_depth_limit_is_far_above_a_real_preset(preset_file):
    # Right at the limit still imports; one level more does not.
    limit = presets._MAX_IMPORT_DEPTH
    at_limit = "[" * (limit - 1) + "]" * (limit - 1)
    past_limit = "[" * limit + "]" * limit
    assert presets.import_presets_json('{"ok": {"x": ' + at_limit + "}}") == (1, 0, [])
    assert presets.import_presets_json('{"no": {"x": ' + past_limit + "}}") == (0, 0, ["no"])
    assert 8 <= limit <= 64


def test_backup_made_in_the_same_second_is_never_overwritten(preset_file, monkeypatch):
    monkeypatch.setattr(json_file.time, "strftime", lambda _fmt: "20260916-120000")
    earlier = preset_file.parent / "user_presets.unreadable-20260916-120000.json"
    earlier.write_bytes(b"earlier backup")
    preset_file.write_bytes(DAMAGED_LIBRARIES["trailing-comma"])

    assert presets.save_preset("new", {"ad_prompt": "new"})
    assert earlier.read_bytes() == b"earlier backup"
    second = preset_file.parent / "user_presets.unreadable-20260916-120000-2.json"
    assert second.read_bytes() == DAMAGED_LIBRARIES["trailing-comma"]


def test_library_whose_status_cannot_be_checked_does_not_break_the_ui(
    preset_file, monkeypatch
):
    def denied(*_args, **_kwargs):
        raise PermissionError("access denied")

    monkeypatch.setattr(type(preset_file), "is_file", denied)
    assert presets.load_presets() == {}
    assert not presets.save_preset("new", {"ad_prompt": "new"})


def test_library_is_on_disk_before_it_replaces_the_old_one(preset_file, monkeypatch):
    # Closing a file does not put it on disk. After a power cut the renamed
    # library could hold only zero bytes, and the next save dropped every
    # preset it had.
    events = []
    real_fsync, real_replace = presets.os.fsync, presets.os.replace

    def fsync(fd):
        events.append(("fsync", presets.os.fstat(fd).st_size))
        real_fsync(fd)

    def replace(src, dst):
        events.append(("replace", str(src), str(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(presets.os, "fsync", fsync)
    monkeypatch.setattr(presets.os, "replace", replace)
    assert presets.save_preset("face", {"ad_prompt": "x"})

    tmp = preset_file.with_suffix(".json.tmp")
    assert events == [
        ("fsync", preset_file.stat().st_size),
        ("replace", str(tmp), str(preset_file)),
    ]
    assert presets.get_preset("face") == {"ad_prompt": "x"}


def _link(path, target):
    try:
        path.symlink_to(target)
    except OSError:
        pytest.skip("symbolic links are not allowed here")


def test_a_preset_name_with_spaces_around_it_can_be_used(preset_file):
    # A key typed by hand: the menu listed it, but Load, Rename and Delete
    # looked for the name without the spaces.
    preset_file.write_text(
        '{" face ": {"ad_prompt": "x"}, "eyes ": {"ad_prompt": "y"},'
        ' "eyes": {"ad_prompt": "z"}}', encoding="utf-8",
    )
    assert presets.get_preset(" face ") == {"ad_prompt": "x"}
    assert presets.rename_preset(" face ", "face") == (True, "ok")
    assert presets.get_preset_names() == ["eyes", "eyes ", "face"]
    # The exact name first, then the one without spaces, as before.
    assert presets.get_preset("eyes ") == {"ad_prompt": "y"}
    assert presets.delete_preset("eyes ") is True
    assert presets.get_preset("eyes ") == {"ad_prompt": "z"}
    assert presets.rename_preset(" face ", "face") == (True, "no change")
    assert presets.delete_preset(" face ") is True
    assert presets.get_preset_names() == ["eyes"]
    assert presets.delete_preset("  ") is False
    assert presets.rename_preset("  ", "face") == (False, "no preset selected")


def test_a_library_that_is_a_symbolic_link_stays_one(preset_file, tmp_path):
    # Two WebUIs sharing one file: the first Save put a file of its own in
    # place of the link, and the shared one never got the preset.
    shared = tmp_path / "shared" / "all.json"
    shared.parent.mkdir()
    shared.write_text('{"face": {"ad_prompt": "x"}}', encoding="utf-8")
    _link(preset_file, shared)

    assert presets.save_preset("hands", {"ad_prompt": "y"})

    assert preset_file.is_symlink()
    assert sorted(json.loads(shared.read_text(encoding="utf-8"))) == ["face", "hands"]
    assert [p.name for p in shared.parent.iterdir()] == ["all.json"]
    # A damaged one is set aside next to it, and the link stays too.
    shared.write_text("{", encoding="utf-8")
    assert presets.save_preset("hands", {"ad_prompt": "y"})
    assert preset_file.is_symlink()
    assert list(json.loads(shared.read_text(encoding="utf-8"))) == ["hands"]
    [kept] = shared.parent.glob("all.unreadable-*.json")
    assert kept.read_text(encoding="utf-8") == "{"
    assert kept.name in presets.take_recovery_note()


def test_a_file_system_that_cannot_sync_still_saves(preset_file, monkeypatch):
    def fail_fsync(_fd):
        raise OSError

    monkeypatch.setattr(presets.os, "fsync", fail_fsync)
    assert presets.save_preset("face", {"ad_prompt": "x"})
    assert presets.get_preset("face") == {"ad_prompt": "x"}
    assert not preset_file.with_suffix(".json.tmp").exists()


@pytest.mark.parametrize(
    ("content", "unreadable"),
    [(None, False), ("{}", False), ('{"faces": {}}', False), ('{"faces": {}', True), ("[]", True)],
)
def test_the_library_says_whether_it_can_be_read(preset_file, content, unreadable):
    # A missing file is an empty library, not one that cannot be read.
    if content is not None:
        preset_file.write_text(content, encoding="utf-8")
    assert presets.library_unreadable() is unreadable
    assert presets.get_preset_names() == (["faces"] if content == '{"faces": {}}' else [])


@pytest.mark.parametrize("busy", [2, 1000])
def test_a_library_busy_for_a_moment_at_startup_is_waited_for(
    preset_file, monkeypatch, capsys, busy
):
    # Read once, the preset menus stayed empty until a save, without a word.
    assert presets.save_preset("mine", {"ad_prompt": "face"})
    waits, left, read = [], [busy], type(preset_file).read_bytes

    def read_bytes(path):
        if left[0]:
            left[0] -= 1
            raise PermissionError(13, "used by another program")
        return read(path)

    monkeypatch.setattr(type(preset_file), "read_bytes", read_bytes)
    monkeypatch.setattr(presets.time, "sleep", waits.append)

    presets.wait_for_library()

    assert sum(waits) == pytest.approx(0.4 if busy == 2 else 1.0)
    said = capsys.readouterr().err
    if busy == 2:
        assert (presets.get_preset_names(), said) == (["mine"], "")
    else:
        assert "user_presets.json could not be read" in said
    left[0] = 0
    # Nothing to wait for: no file yet, or a damaged one.
    del waits[:]
    for content in (b"{not json", None):
        preset_file.unlink()
        if content:
            preset_file.write_bytes(content)
        presets.wait_for_library()
    assert (waits, capsys.readouterr().err) == ([], "")


def test_a_locked_library_cannot_be_read(preset_file, monkeypatch):
    preset_file.write_text('{"faces": {}}', encoding="utf-8")

    def locked(_self):
        raise PermissionError(13, "used by another program")

    monkeypatch.setattr(type(preset_file), "read_bytes", locked)
    assert presets.library_unreadable() is True
