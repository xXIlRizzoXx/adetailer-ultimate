"""Standalone action lifecycle with synthetic host state; no WebUI/GPU needed."""

from __future__ import annotations

import ast
import html
import io
import json
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Event, Lock
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from aaaaaa.jobs import wrap_adetailer_detection, wrap_adetailer_job

# The end of every job imports adetailer.ultralytics (release_kept_detectors).
# Its first import loads torch and takes seconds: done here, it stays out of
# the short waits of the lock tests, also when this file runs on its own.
import adetailer.ultralytics  # noqa: F401, E402

# Imported inside the run on a folder too, where a test has a stand-in for the
# adetailer.args that it reads.
import adetailer.subject_guide  # noqa: F401, E402

_UI_PATH = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"


class _ObservedLock:
    def __init__(self):
        self.lock = Lock()
        self.attempted = Event()

    def __enter__(self):
        self.attempted.set()
        self.lock.acquire()

    def __exit__(self, *_exc):
        self.lock.release()


@pytest.fixture
def host(monkeypatch):
    lock = _ObservedLock()
    events = []

    class State:
        skipped = True
        interrupted = True
        stopping_generation = True
        job = "previous job"
        job_count = 9

        def begin(self, job):
            assert lock.lock.locked()
            events.append("begin")
            self.skipped = self.interrupted = self.stopping_generation = False
            self.job = job
            self.job_count = -1

        def end(self):
            assert lock.lock.locked()
            events.append("end")
            self.job = ""
            self.job_count = 0

    state = State()
    modules = ModuleType("modules")
    shared = ModuleType("modules.shared")
    shared.state = state
    queue = ModuleType("modules.call_queue")
    queue.queue_lock = lock
    modules.shared = shared
    modules.devices = SimpleNamespace(torch_gc=lambda: None)
    monkeypatch.setitem(sys.modules, "modules", modules)
    monkeypatch.setitem(sys.modules, "modules.shared", shared)
    monkeypatch.setitem(sys.modules, "modules.call_queue", queue)
    return SimpleNamespace(state=state, lock=lock, events=events)


@pytest.mark.parametrize("fails", [False, True])
def test_action_waits_for_host_lock_before_touching_state_and_cleans_up(host, fails):
    def action():
        assert not host.state.interrupted
        assert not host.state.skipped
        host.events.append("action")
        host.state.interrupted = host.state.skipped = True
        if fails:
            msg = "simulated callback failure"
            raise RuntimeError(msg)
        return ["result"], "original status"

    host.lock.lock.acquire()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(wrap_adetailer_job(action))
        try:
            assert host.lock.attempted.wait(timeout=2)
            assert host.events == []
            assert host.state.interrupted
            assert host.state.job == "previous job"
        finally:
            host.lock.lock.release()

        if fails:
            with pytest.raises(RuntimeError, match="simulated callback failure"):
                future.result(timeout=2)
        else:
            assert future.result(timeout=2) == (["result"], "original status")

    assert host.events == ["begin", "action", "end"]
    assert not host.lock.lock.locked()
    assert not host.state.interrupted
    assert not host.state.skipped
    assert not host.state.stopping_generation
    assert (host.state.job, host.state.job_count) == ("", 0)


def test_the_lock_tests_load_the_detector_module_before_their_short_waits():
    # Run alone, this file once failed the lock test above with a TimeoutError:
    # the job's end imported adetailer.ultralytics for the first time (torch,
    # seconds) inside its 2-second wait. The file imports it first.
    jobs = Path(__file__).resolve().parents[1] / "aaaaaa" / "jobs.py"
    wrapper = next(
        node for node in ast.walk(ast.parse(jobs.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef) and node.name == "wrap_adetailer_job"
    )
    assert any(
        isinstance(node, ast.ImportFrom) and node.module == "adetailer.ultralytics"
        for node in ast.walk(wrapper)
    )
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    assert any(
        isinstance(node, ast.Import)
        and any(alias.name == "adetailer.ultralytics" for alias in node.names)
        for node in tree.body
    )
    assert "release_kept_detectors" in vars(sys.modules["adetailer.ultralytics"])


def test_action_runs_on_a_host_whose_begin_takes_no_job_label(host, monkeypatch):
    def begin_without_label(self):
        host.events.append("begin")
        self.skipped = self.interrupted = self.stopping_generation = False

    monkeypatch.setattr(type(host.state), "begin", begin_without_label)
    assert wrap_adetailer_job(lambda: "done")() == "done"
    assert host.events == ["begin", "end"]
    assert not host.lock.lock.locked()


def test_detector_serializes_without_resetting_generation_state(host):
    def detect():
        assert host.lock.lock.locked()
        return "preview", "status"

    assert wrap_adetailer_detection(detect)() == ("preview", "status")
    assert host.events == []
    assert host.state.interrupted
    assert host.state.skipped
    assert host.state.job == "previous job"


def test_no_event_forces_the_gradio_queue():
    # Gradio 3 (AUTOMATIC1111) refuses to launch when the WebUI runs with
    # --no-gradio-queue and any event passes queue=True: the Detection preview
    # and Run buttons did, so the whole WebUI failed to start.
    root = _UI_PATH.parents[1]
    forced = []
    for path in [*(root / "aaaaaa").glob("*.py"), *(root / "scripts").glob("*.py")]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        forced.extend(
            f"{path.name}:{node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            for k in node.keywords
            if k.arg == "queue"
            and isinstance(k.value, ast.Constant)
            and k.value.value is True
        )
    assert forced == []


# The events of Gradio 3.41 and 4.40, and what chains or joins them.
_EVENTS = {
    "blur", "change", "click", "delete", "edit", "focus", "input", "key_up", "like",
    "load", "on", "pause", "pause_recording", "play", "release", "select",
    "start_recording", "stop", "stop_recording", "stream", "submit", "success",
    "then", "tick", "unload", "upload",
}
# "clear", "end" and "apply" are Gradio events too, but also methods of dicts,
# regular expression matches and other objects: such a call counts when it has
# arguments. dict.clear() and re.Match.end() take none here; the one other call
# with arguments, the WebUI's FilenameGenerator.apply() (namegen), is left out
# by name.
_LISTENER_ARGS = {"fn", "inputs", "outputs"}
_PLAIN_RECEIVERS = {"namegen"}


def _event_name(node):
    # w.button.click(...) or getattr(w.button, "click")(...)
    if isinstance(node.func, ast.Attribute):
        return node.func.attr, getattr(node.func.value, "id", "")
    if (
        isinstance(node.func, ast.Call)
        and getattr(node.func.func, "id", "") == "getattr"
        and len(node.func.args) >= 2
        and isinstance(node.func.args[1], ast.Constant)
    ):
        return node.func.args[1].value, ""
    return None, ""


def _is_listener_call(node):
    name, receiver = _event_name(node)
    if name is None:
        return False
    if name == "load" and not (node.args or node.keywords):
        return False  # Pillow's im.load()
    if name in _EVENTS or any(k.arg in _LISTENER_ARGS for k in node.keywords):
        return True
    if name in ("clear", "end", "apply") and receiver not in _PLAIN_RECEIVERS:
        return bool(node.args or node.keywords)
    return False


def _listener_calls(source):
    return [
        f"{node.lineno}:{_event_name(node)[0]}"
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and _is_listener_call(node)
    ]


@pytest.mark.parametrize(
    ("relpath", "expected"), [("aaaaaa/ui.py", 29), ("scripts/!adetailer.py", 1)]
)
def test_no_new_gradio_event_listener(relpath, expected):
    # Forge numbers the event handlers (fn_index) in registration order, so a
    # new listener shifts the WebUI's own handlers: the project adds none
    # without a live check of the gallery on AUTOMATIC1111 and Forge Neo
    # (Send to, Save, a full page reload). The 28th is the detector menu's
    # 🔄 .click (_wire_model_refresh, plus.9 beta 3, issue #8). The 29th is
    # the .click of the subject guide's "Fill the tabs" button
    # (_wire_subject_guide, plus.10 beta 2): one per side, registered last
    # in adui(), after every other listener of the panel, so those keep
    # their order.
    # This counts the registration calls in the source (the project's grep
    # also counts a comment in ui.py, hence its 30); a call inside a loop,
    # such as the per-setting .change of ALL_ARGS, counts once here, which is
    # why tests/test_args.py pins ALL_ARGS too.
    calls = _listener_calls((_UI_PATH.parents[1] / relpath).read_text(encoding="utf-8"))
    assert len(calls) == expected, calls


@pytest.mark.parametrize(
    "event",
    [
        "blur", "change", "click", "delete", "edit", "focus", "input", "key_up",
        "like", "load", "on", "pause", "pause_recording", "play", "release", "select",
        "start_recording", "stop", "stop_recording", "stream", "submit", "success",
        "then", "tick", "unload", "upload",
    ],
)
def test_the_listener_count_sees_every_gradio_event(event):
    # A listener of a kind the project does not use yet shifts fn_index all
    # the same.
    assert len(_listener_calls(f"w.ad_model.{event}(fn=None)")) == 1
    assert len(_listener_calls(f"w.ad_model.{event}(print, None, None)")) == 1


@pytest.mark.parametrize(
    "source",
    [
        "w.ad_model.clear(fn=None)",
        "w.ad_model.end(inputs=[])",
        "w.ad_model.apply(outputs=[])",
        "gr.on(triggers=[w.ad_model.change], fn=None)",
        # The same events with the handler given by position or inside **.
        "w.ad_preview.clear(print, None, None)",
        "w.ad_preview.clear(queue=False, **wiring)",
        "w.ad_preview.clear(_js='f')",
        "w.ad_model.end(print, None, None)",
        "w.ad_model.apply(print, w.ad_model, None)",
        "w.ad_preview.end(print)",
        "w.ad_preview.apply(print)",
        "w.ad_preview.end(*wiring)",
        'getattr(w.ad_preview, "click")(print, None, None)',
    ],
)
def test_the_listener_count_sees_a_call_with_the_arguments_of_a_listener(source):
    assert len(_listener_calls(source)) == 1


def test_the_listener_count_sees_each_link_of_a_chain():
    assert len(_listener_calls("w.button.click(fn=None).then(fn=None).success(fn=None)")) == 3


@pytest.mark.parametrize(
    "source",
    [
        "names.clear()", "word.end()", "copy.copy(data)", "namegen.apply(text)",
        "x.sort(key=len)", 'inspect.signature(getattr(button, "click"))',
    ],
)
def test_the_listener_count_leaves_out_the_plain_methods_of_the_same_name(source):
    assert _listener_calls(source) == []


def _wired_apply(monkeypatch, script, upright=False, attrs=("ad_model",)):
    """Execute the actual callback wiring, omitting only WebUI import side effects.
    `upright`: with the real _apply_exif_orientation and _gray16_to_8bit, not
    two that do nothing. `attrs`: the tab's fields."""
    args_module = ModuleType("adetailer.args")
    args_module.ADetailerArgs = SimpleNamespace
    monkeypatch.setitem(sys.modules, "adetailer.args", args_module)
    tree = ast.parse(_UI_PATH.read_text(encoding="utf-8"))
    body = ast.parse("from __future__ import annotations").body
    names = {"_wire_detection_previews", "_emptied_value"}
    if upright:
        names |= {"_apply_exif_orientation", "_gray16_to_8bit"}
    body.extend(
        node for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", "") == "_EMPTIED_DROPDOWNS"
        )
    )
    namespace = {
        "md_plain": adetailer.subject_guide.md_plain,
        "ALL_ARGS": SimpleNamespace(attrs=attrs),
        "_apply_exif_orientation": lambda image: image,
        "_gray16_to_8bit": lambda image: image,
        "on_cn_model_update": lambda model: {"value": f"default of {model}"},
        "wrap_adetailer_job": wrap_adetailer_job,
        "wrap_adetailer_detection": wrap_adetailer_detection,
    }
    module = ast.Module(body=body, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(_UI_PATH), "exec"), namespace)

    class Widget:
        def __init__(self):
            self.ad_preview_btn = SimpleNamespace(click=lambda **_kwargs: None)
            self.ad_apply_btn = SimpleNamespace(click=self.capture)
            self.callback = None

        def __getattr__(self, name):
            return name

        def tolist(self):
            return ["model component"]

        def capture(self, **kwargs):
            self.callback = kwargs["fn"]

    widget = Widget()
    namespace["_wire_detection_previews"](
        [widget], SimpleNamespace(model_mapping={}), 1, script
    )
    return widget.callback


@pytest.mark.parametrize("folder", [False, True])
def test_a_run_on_an_image_reads_an_emptied_dropdown_as_its_off_choice(
    host, monkeypatch, tmp_path, folder
):
    # AUTOMATIC1111 (Gradio 3) sends None for a dropdown left with a search
    # text in it: "Couldn't read this tab's settings", also with the option off.
    image = Image.new("RGB", (8, 8), "white")
    image.save(tmp_path / "a.png")
    got = []

    def detail(picture, args, save, tab=0):
        got.append(vars(args))
        return picture, "✅ ADetailer pass complete."

    attrs = (
        "ad_model", "ad_prompt", "ad_sampler", "ad_scheduler",
        "ad_controlnet_model", "ad_controlnet_module",
    )
    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail), attrs=attrs)
    detector = ("face.pt", "", "", False, 0.3)
    where = (None, str(tmp_path)) if folder else (image, "")
    callback(*where, False, False, *detector, "face.pt", "smile", None, None, "openpose", None)
    callback(*where, False, False, *detector, "face.pt", "smile", "Euler", "Karras", None, None)

    base = {"ad_model": "face.pt", "ad_prompt": "smile", "is_api": ()}
    assert got == [
        {
            **base, "ad_sampler": "Use same sampler", "ad_scheduler": "Use same scheduler",
            "ad_controlnet_model": "openpose", "ad_controlnet_module": "default of openpose",
        },
        {
            **base, "ad_sampler": "Euler", "ad_scheduler": "Karras",
            "ad_controlnet_model": "None", "ad_controlnet_module": "default of None",
        },
    ]


@pytest.mark.parametrize("empty", [None, "", "None"])
@pytest.mark.parametrize("where", ["photo", "folder", "same folder"])
def test_a_run_without_a_detector_asks_for_one(host, monkeypatch, tmp_path, where, empty):
    # The detector's dropdown left empty by a search text sends None too: the
    # answer was a validation error, "Couldn't read this tab's settings".
    # The real ADetailerArgs: the stand-in of _wired_apply takes any value.
    import adetailer.args as real_args

    image = Image.new("RGB", (8, 8), "white")
    image.save(tmp_path / "a.png")
    runs = []
    script = SimpleNamespace(run_detailer_on_image=lambda *args, **_kw: runs.append(args))
    callback = _wired_apply(monkeypatch, script, attrs=("ad_model", "ad_prompt"))
    monkeypatch.setitem(sys.modules, "adetailer.args", real_args)

    gallery, status = callback(
        *((image, "") if where == "photo" else (None, str(tmp_path))),
        where == "same folder", True, empty, "", "", False, 0.3, empty, "smile",
    )

    assert status == "⚠️ Pick a detector model first."
    assert not gallery
    assert runs == []
    assert [f.name for f in tmp_path.iterdir()] == ["a.png"]


@pytest.mark.parametrize("cancel_after_first", [False, True])
def test_wired_folder_restarts_after_cancel_and_preserves_new_interrupt(
    host, monkeypatch, tmp_path, cancel_after_first
):
    for name in ("a.png", "b.png"):
        Image.new("RGB", (8, 8), "white").save(tmp_path / name)
    calls = []

    def detail(image, _args, save, tab=0):
        assert not host.state.interrupted
        assert not host.state.skipped
        assert save
        calls.append(image)
        if cancel_after_first:
            host.state.interrupted = True
        return image, "✅ ADetailer pass complete."

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    gallery, status = callback(
        None, str(tmp_path), False, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert len(calls) == (1 if cancel_after_first else 2)
    assert len(gallery) == len(calls)
    assert ("Batch interrupted" if cancel_after_first else "Batch done") in status
    assert host.events == ["begin", "end"]
    assert not host.state.interrupted


def test_wired_folder_stops_before_next_file_when_host_requests_stop(
    host, monkeypatch, tmp_path
):
    # AUTOMATIC1111's Interrupt button calls stop_generating() instead of
    # interrupt() once job_count > 1 (its default "interrupt after current"
    # option). That sets only stopping_generation. The folder must finish the
    # current file and stop, not run every remaining file for nothing.
    for name in ("a.png", "b.png", "c.png"):
        Image.new("RGB", (8, 8), "white").save(tmp_path / name)
    calls = []

    def detail(image, _args, save, tab=0):
        # Record, don't assert: an exception here would be swallowed by the
        # folder loop as "unreadable" and hide a missing stop check.
        calls.append(host.state.stopping_generation)
        host.state.stopping_generation = True
        return image, "✅ ADetailer pass complete."

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    _gallery, status = callback(
        None, str(tmp_path), False, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert calls == [False]
    assert "Batch interrupted" in status
    assert "unreadable" not in status
    assert host.events == ["begin", "end"]
    assert not host.state.stopping_generation


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_lists_cancelled_files_separately(
    host, monkeypatch, tmp_path, same_folder
):
    # A file whose pass was cancelled did have detections: the summary must not
    # call it "nothing detected", and it must not be written anywhere.
    for name in ("a.png", "b.png"):
        Image.new("RGB", (8, 8), "white").save(tmp_path / name)
    calls = []

    def detail(image, _args, save, tab=0):
        calls.append(save)
        host.state.interrupted = True
        return image, "ℹ️ Cancelled — image unchanged."

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    _gallery, status = callback(
        None, str(tmp_path), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert calls == [not same_folder]
    assert "Batch interrupted" in status
    assert "1 cancelled" in status
    assert "nothing detected" not in status
    assert "nothing to inpaint" not in status
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.png", "b.png"]


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_without_detector_says_so(
    host, monkeypatch, tmp_path, same_folder
):
    # A tab without a detector used to report "Batch done ... 2 skipped
    # (unreadable)" for perfectly readable images.
    for name in ("a.png", "b.png"):
        Image.new("RGB", (8, 8), "white").save(tmp_path / name)
    calls = []

    def detail(image, _args, save, tab=0):
        calls.append(save)
        return image, "✅ ADetailer pass complete."

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    gallery, status = callback(
        None, str(tmp_path), same_folder, True,
        "None", "", "", False, 0.3, "None",
    )

    assert calls == []
    assert gallery is None
    assert status == "⚠️ Pick a detector model first."
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.png", "b.png"]


@pytest.mark.parametrize("same_folder", [False, True])
@pytest.mark.parametrize("readable", [True, False])
def test_wired_folder_without_detector_and_an_unreadable_file(
    host, monkeypatch, tmp_path, same_folder, readable
):
    # What the README says: a missing detector stops the batch at the first
    # image that opens, with only its message; when no image opens, the batch
    # is reported as failed, with every file skipped as unreadable.
    (tmp_path / "a.png").write_bytes(b"not an image")
    names = ["a.png"]
    if readable:
        Image.new("RGB", (8, 8), "white").save(tmp_path / "b.png")
        names.append("b.png")
    calls = []

    def detail(image, _args, save, tab=0):
        calls.append(save)
        return image, "✅ ADetailer pass complete."

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    gallery, status = callback(
        None, str(tmp_path), same_folder, True,
        "None", "", "", False, 0.3, "None",
    )

    assert calls == []
    assert gallery is None
    if readable:
        assert status == "⚠️ Pick a detector model first."
    else:
        assert status.startswith("⚠️ Batch failed")
        assert "1 skipped (unreadable)" in status
        assert "Pick a detector" not in status
    assert sorted(f.name for f in tmp_path.iterdir()) == names


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_reports_failed_runs_with_their_reason(
    host, monkeypatch, tmp_path, same_folder
):
    for name in ("a.png", "b.png"):
        Image.new("RGB", (8, 8), "white").save(tmp_path / name)
    calls = []

    def detail(image, _args, save, tab=0):
        calls.append(save)
        return None, "⚠️ ADetailer run failed: CUDA out of memory."

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    _gallery, status = callback(
        None, str(tmp_path), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert len(calls) == 2
    assert status.startswith("⚠️ Batch failed")
    assert "2 failed (ADetailer run failed: CUDA out of memory — see console)" in status
    assert "unreadable" not in status


@pytest.mark.parametrize("tag", [1, 3, 6, 8])
@pytest.mark.parametrize("kind", ["tif", "jpg", "png", "png and xmp"])
def test_wired_folder_turns_a_rotated_photo_upright_once(
    host, monkeypatch, tmp_path, kind, tag
):
    # Pillow 9.5 (AUTOMATIC1111) turns a TIFF itself and keeps the tag: the
    # photo was turned a second time, for the detector and in the saved copy. So
    # was a PNG with the orientation in its XMP data too.
    from PIL import PngImagePlugin

    upright = Image.new("RGB", (24, 40))
    upright.paste("white", (0, 0, 8, 16))  # a mark in the top left corner
    turn = Image.Transpose
    stored = {
        1: upright, 3: upright.transpose(turn.ROTATE_180),
        6: upright.transpose(turn.ROTATE_90), 8: upright.transpose(turn.ROTATE_270),
    }[tag]
    ext = kind.split()[0]
    if ext == "tif":
        options = {"tiffinfo": {274: tag}}
    else:
        options = {"exif": Image.Exif()}
        options["exif"][274] = tag
    if kind == "png and xmp":
        options["pnginfo"] = PngImagePlugin.PngInfo()
        options["pnginfo"].add_itxt(
            "XML:com.adobe.xmp", f'<rdf:Description tiff:Orientation="{tag}"/>'
        )
    stored.save(tmp_path / f"a.{ext}", **options)
    seen = []

    def detail(image, _args, save, tab=0):
        seen.append(image)
        return image, "✅ ADetailer pass complete."

    callback = _wired_apply(
        monkeypatch, SimpleNamespace(run_detailer_on_image=detail), upright=True
    )
    callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    with Image.open(tmp_path / f"a-ad.{ext}") as copy:
        for image in (seen[0], copy):
            assert image.size == (24, 40)
            marks = image.convert("L").point(lambda v: 255 * (v > 127))
            assert marks.getbbox() == (0, 0, 8, 16)


class _Unsavable:
    def save(self, *_args, **_kwargs):
        msg = "disk full"
        raise OSError(msg)


def test_wired_same_folder_keeps_a_result_whose_name_would_be_too_long(
    host, monkeypatch, tmp_path, capsys
):
    # The name fits, the one with "-ad" does not: the finished result was
    # thrown away and the photo counted as unreadable, without a word.
    name = "x" * 249 + ".png"
    try:
        Image.new("RGB", (8, 8), "white").save(tmp_path / name)
    except OSError:
        pytest.skip("this file system does not take such a name")
    # Newer Pythons answer False here, and the save itself then fails.
    exists = Path.exists

    def strict(self):
        if len(self.name) > 255:
            raise OSError(36, "File name too long", str(self))
        return exists(self)

    monkeypatch.setattr(Path, "exists", strict)
    script = SimpleNamespace(
        run_detailer_on_image=lambda image, _args, save, tab=0: (
            image, "✅ ADetailer pass complete."
        )
    )
    callback = _wired_apply(monkeypatch, script)
    gallery, status = callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert len(gallery) == 1
    assert "1 detailed but not saved (see console)" in status
    assert "unreadable" not in status
    console = "".join(capsys.readouterr())
    assert "couldn't save the result for xxx" in console
    assert "File name too long" in console


@pytest.mark.parametrize("reason", ["save fails", "no free name"])
def test_wired_same_folder_explains_unsaved_results_in_the_console(
    host, monkeypatch, tmp_path, capsys, reason
):
    # The status says "detailed but not saved (see console)"; the console
    # must then say why.
    Image.new("RGB", (8, 8), "white").save(tmp_path / "a.png")
    result = Image.new("RGB", (8, 8), "black")
    if reason == "save fails":
        result = _Unsavable()
    else:
        exists = Path.exists
        monkeypatch.setattr(
            Path, "exists", lambda self: "-ad" in self.stem or exists(self)
        )

    def detail(_image, _args, save, tab=0):
        return result, "✅ ADetailer pass complete."

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    _gallery, status = callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert "1 detailed but not saved (see console)" in status
    console = "".join(capsys.readouterr())
    if reason == "save fails":
        assert "a-ad.png" in console
        assert "disk full" in console
    else:
        assert "a.png" in console
        assert "no free" in console
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.png"]


@pytest.mark.parametrize("reason", ["save fails", "no free name"])
def test_wired_same_folder_console_line_prints_on_a_legacy_code_page(
    host, monkeypatch, tmp_path, reason
):
    # With the output redirected to a file in a legacy code page, a path with
    # characters that page lacks made the console line itself raise: the file
    # was counted a second time as unreadable and left out of the gallery, and
    # the console said nothing although the status said "see console".
    folder = tmp_path / "写真"
    folder.mkdir()
    name = "a.png" if reason == "save fails" else "顔.png"
    Image.new("RGB", (8, 8), "white").save(folder / name)
    result = Image.new("RGB", (8, 8), "black")
    if reason == "save fails":
        result = _Unsavable()
    else:
        exists = Path.exists
        monkeypatch.setattr(
            Path, "exists", lambda self: "-ad" in self.stem or exists(self)
        )

    def detail(_image, _args, save, tab=0):
        return result, "✅ ADetailer pass complete."

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    buffer = io.BytesIO()
    monkeypatch.setattr(
        sys, "stdout",
        io.TextIOWrapper(buffer, encoding="cp1252", errors="strict", write_through=True),
    )
    gallery, status = callback(
        None, str(folder), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert "1 detailed but not saved (see console)" in status
    assert "unreadable" not in status
    assert gallery is not None
    assert len(gallery) == 1
    console = buffer.getvalue()
    if reason == "save fails":
        assert b"\\u5199\\u771f" in console
        assert b"a-ad.png (disk full)." in console
    else:
        assert b"\\u9854.png: no free '-ad' file name left." in console


_HIDDEN_DIRS = "⚠️ Folder batch is disabled: the WebUI was started with --hide-ui-dir-config."


def _hide_dirs(hidden):
    sys.modules["modules.shared"].cmd_opts = SimpleNamespace(hide_ui_dir_config=hidden)


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_is_refused_with_hide_ui_dir_config(
    host, monkeypatch, tmp_path, same_folder
):
    # The WebUI blocks its own folder batches with this flag, the one a shared
    # WebUI is started with: a guest must not read or write a server folder here.
    Image.new("RGB", (8, 8), "white").save(tmp_path / "private.png")
    _hide_dirs(True)
    calls = []

    def detail(image, _args, save, tab=0):
        calls.append(image)
        return image, "✅ ADetailer pass complete."

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    tab = ("face.pt", "", "", False, 0.3, "face.pt")

    assert callback(None, str(tmp_path), same_folder, True, *tab) == (None, _HIDDEN_DIRS)
    # The folder wins over a dropped image, as it does without the flag.
    dropped = Image.new("RGB", (8, 8), "white")
    assert callback(dropped, f'"{tmp_path}"', same_folder, True, *tab) == (None, _HIDDEN_DIRS)
    assert calls == []
    assert [f.name for f in tmp_path.iterdir()] == ["private.png"]


def test_hide_ui_dir_config_does_not_tell_whether_a_folder_exists(
    host, monkeypatch, tmp_path
):
    _hide_dirs(True)
    callback = _wired_apply(monkeypatch, SimpleNamespace())
    tab = ("face.pt", "", "", False, 0.3, "face.pt")

    missing = callback(None, str(tmp_path / "missing"), False, True, *tab)
    assert missing == callback(None, str(tmp_path), False, True, *tab)
    assert missing == (None, _HIDDEN_DIRS)


def test_hide_ui_dir_config_keeps_the_single_image_run(host, monkeypatch):
    _hide_dirs(True)
    calls = []

    def detail(image, _args, save, tab=0):
        calls.append(save)
        return image, "✅ ADetailer pass complete."

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    image = Image.new("RGB", (8, 8), "white")
    gallery, status = callback(image, "", False, True, "face.pt", "", "", False, 0.3, "face.pt")

    assert calls == [True]
    assert gallery is not None
    assert len(gallery) == 1
    assert status == "✅ ADetailer pass complete."


@pytest.mark.parametrize(
    "cmd_opts",
    [SimpleNamespace(hide_ui_dir_config=False), SimpleNamespace(), None, "absent"],
    ids=["flag off", "host without the flag", "no cmd_opts value", "no cmd_opts"],
)
def test_wired_folder_runs_without_hide_ui_dir_config(
    host, monkeypatch, tmp_path, cmd_opts
):
    Image.new("RGB", (8, 8), "white").save(tmp_path / "a.png")
    if cmd_opts != "absent":
        sys.modules["modules.shared"].cmd_opts = cmd_opts
    calls = []

    def detail(image, _args, save, tab=0):
        calls.append(save)
        return image, "✅ ADetailer pass complete."

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    tab = ("face.pt", "", "", False, 0.3, "face.pt")
    gallery, status = callback(None, str(tmp_path), False, True, *tab)

    assert calls == [True]
    assert len(gallery) == 1
    assert status.startswith("✅ Batch done — 1 image(s): 1 detailed")
    missing = tmp_path / "missing"
    gallery, status = callback(None, str(missing), False, True, *tab)
    assert gallery is None
    assert html.unescape(status) == f"⚠️ Folder not found: {missing}"


@pytest.mark.parametrize("problem", ["missing", "invalid", "unreadable"])
def test_a_folder_named_in_the_status_is_shown_as_typed(host, monkeypatch, problem):
    # The status is Markdown: the folder "pics\\_export" was shown as
    # "pics_export", another path than the one typed.
    folder = "pics\\_export\\(old)"
    error = OSError(13, "Access is denied", folder)

    def is_dir(_self):
        if problem == "invalid":
            raise ValueError
        return problem == "unreadable"

    def iterdir(_self):
        raise error

    monkeypatch.setattr(Path, "is_dir", is_dir)
    monkeypatch.setattr(Path, "iterdir", iterdir)
    callback = _wired_apply(monkeypatch, SimpleNamespace())
    tab = ("face.pt", "", "", False, 0.3, "face.pt")
    gallery, status = callback(None, folder, False, True, *tab)
    assert gallery is None
    assert "\\" not in status
    assert html.unescape(status) == {
        "missing": f"⚠️ Folder not found: {folder}",
        "invalid": f"⚠️ Invalid folder path: {folder}",
        "unreadable": f"⚠️ Couldn't read the folder: {error}",
    }[problem]


def _wired_preview(monkeypatch, predict, script=None, **extra):
    """The real two-tab Detection preview wiring, with a stub detector."""
    detector = ModuleType("adetailer.ultralytics")
    detector.ultralytics_predict = predict
    monkeypatch.setitem(sys.modules, "adetailer.ultralytics", detector)
    helper = ModuleType("aaaaaa.helper")
    helper.disable_safe_unpickle = nullcontext
    monkeypatch.setitem(sys.modules, "aaaaaa.helper", helper)
    tree = ast.parse(_UI_PATH.read_text(encoding="utf-8"))
    body = ast.parse("from __future__ import annotations").body
    body.extend(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_wire_detection_previews", "_chip_spot"}
    )
    namespace = {
        "ALL_ARGS": SimpleNamespace(attrs=("ad_model",)),
        "_apply_exif_orientation": lambda image: image,
        "wrap_adetailer_job": wrap_adetailer_job,
        "wrap_adetailer_detection": wrap_adetailer_detection,
        **extra,
    }
    module = ast.Module(body=body, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(_UI_PATH), "exec"), namespace)

    class Widget:
        def __init__(self):
            self.ad_preview_btn = SimpleNamespace(click=self.capture)
            self.ad_apply_btn = SimpleNamespace(click=lambda **_kwargs: None)
            self.callback = None

        def __getattr__(self, name):
            return name

        def tolist(self):
            return ["model component"]

        def capture(self, **kwargs):
            self.callback = kwargs["fn"]

    widgets = [Widget(), Widget()]
    mapping = {"face.pt": "models/face.pt", "hand.pt": "models/hand.pt"}
    namespace["_wire_detection_previews"](
        widgets, SimpleNamespace(model_mapping=mapping), 2, script
    )
    return widgets[0].callback


@pytest.mark.parametrize("combine", [False, True])
@pytest.mark.parametrize(
    ("script", "device"),
    [(SimpleNamespace(ultralytics_device="cpu"), "cpu"), (None, "")],
)
def test_preview_detects_on_the_device_generation_uses(
    host, monkeypatch, combine, script, device
):
    # With --use-cpu adetailer, --lowvram or --medvram generation and "Run
    # ADetailer on an image" detect on the CPU, but the Detection preview
    # always asked for the default device (the GPU when there is one).
    devices = []

    def predict(_path, **kwargs):
        devices.append(kwargs["device"])
        return SimpleNamespace(bboxes=[], confidences=[], masks=[], preview=None)

    callback = _wired_preview(monkeypatch, predict, script)
    callback(
        Image.new("RGB", (8, 8), "white"), combine,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    assert devices == [device] * (2 if combine else 1)


def test_preview_loads_the_detector_with_the_safe_unpickle_check_off(host, monkeypatch):
    active, seen = [], []

    @contextmanager
    def allowed():
        active.append(True)
        try:
            yield
        finally:
            active.pop()

    def predict(_path, **_kwargs):
        seen.append(bool(active))
        return SimpleNamespace(bboxes=[], confidences=[], masks=[], preview=None)

    callback = _wired_preview(monkeypatch, predict)
    sys.modules["aaaaaa.helper"].disable_safe_unpickle = allowed
    callback(
        Image.new("RGB", (8, 8), "white"), True,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    assert seen == [True, True]
    assert active == []


@pytest.mark.parametrize("excluding", [False, True])
@pytest.mark.parametrize("combine", [False, True])
@pytest.mark.parametrize(
    "detectors",
    [("face.pt", "mediapipe_face_features"), ("mediapipe_face_features", "face.pt")],
)
def test_preview_filters_the_classes_like_generation(
    host, monkeypatch, detectors, combine, excluding
):
    # The numbers of the preview are the ones to type in "Inpaint only these
    # detections", so it must leave out the classes generation leaves out: the
    # excluded ones count only with "Exclude selected (NOT)" ticked.
    seen = []

    def seen_by(name):
        def predict(*_args, **kwargs):
            seen.append((name, kwargs["classes"], kwargs["exclude_classes"]))
            return SimpleNamespace(bboxes=[], confidences=[], masks=[], preview=None)

        return predict

    mediapipe = ModuleType("adetailer.mediapipe")
    mediapipe.mediapipe_predict = seen_by("mediapipe_face_features")
    monkeypatch.setitem(sys.modules, "adetailer.mediapipe", mediapipe)
    callback = _wired_preview(monkeypatch, seen_by("face.pt"))
    # The two tabs have other classes, and NOT ticked in one only.
    callback(
        Image.new("RGB", (8, 8), "white"), combine,
        detectors[0], "eyes", "hand", excluding, 0.3,
        detectors[1], "nose", "mouth", not excluding, 0.3, detectors[0],
    )

    expected = [
        (detectors[0], "eyes", "hand" if excluding else ""),
        (detectors[1], "nose", "" if excluding else "mouth"),
    ]
    assert seen == expected[: 2 if combine else 1]


@pytest.mark.parametrize("combine", [False, True])
@pytest.mark.parametrize(
    "detectors",
    [("face.pt", "mediapipe_face_features"), ("mediapipe_face_features", "face.pt")],
)
def test_preview_detects_with_the_confidence_and_resolution_of_the_tab(
    host, monkeypatch, detectors, combine
):
    # Each tab has its own confidence. The resolution is the one of the tab of
    # the button; "Combine all tabs" has none, on purpose.
    seen = []

    def yolo(_path, **kwargs):
        seen.append(("face.pt", kwargs["confidence"], kwargs["imgsz"]))
        return SimpleNamespace(bboxes=[], confidences=[], masks=[], preview=None)

    def mediapipe_predict(name, _image, confidence, **_kwargs):
        seen.append((name, confidence))
        return SimpleNamespace(bboxes=[], confidences=[], masks=[], preview=None)

    mediapipe = ModuleType("adetailer.mediapipe")
    mediapipe.mediapipe_predict = mediapipe_predict
    monkeypatch.setitem(sys.modules, "adetailer.mediapipe", mediapipe)
    callback = _wired_preview(
        monkeypatch, yolo,
        ALL_ARGS=SimpleNamespace(attrs=("ad_model", "ad_detection_resolution")),
    )
    callback(
        Image.new("RGB", (8, 8), "white"), combine,
        detectors[0], "", "", False, 0.45,
        detectors[1], "", "", False, 0.6, detectors[0], 1024,
    )

    expected = [
        (name, confidence, 0 if combine else 1024) if name == "face.pt" else (name, confidence)
        for name, confidence in zip(detectors, (0.45, 0.6))
    ]
    assert seen == expected[: 2 if combine else 1]


def test_combined_preview_tints_the_shape_of_the_masks(host, monkeypatch):
    # With "Combine all tabs" the colour of the tab fills the mask and not the
    # box around it. A mask that cannot be drawn is skipped without a message.
    def predict(path, **_kwargs):
        top = 0 if path == "models/face.pt" else 200
        mask = Image.new("L", (400, 400))
        mask.paste(255, (180, top + 60, 260, top + 140))
        return SimpleNamespace(
            bboxes=[[80, top + 20, 360, top + 180]], confidences=[0.9],
            masks=[mask], preview=None,
        )

    callback = _wired_preview(monkeypatch, predict, _plain_picture=lambda *_args: None)
    image, status, _boxes = callback(
        Image.new("RGB", (400, 400), "white"), True,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    assert "Tab1: 1" in status
    assert "Tab2: 1" in status
    # Inside each mask: red for the 1st tab, green for the 2nd.
    red, green, blue = image.getpixel((220, 100))
    assert red > max(green, blue)
    red, green, blue = image.getpixel((220, 300))
    assert green > max(red, blue)
    # Inside each box, outside its mask.
    assert image.getpixel((320, 100)) == (255, 255, 255)
    assert image.getpixel((320, 300)) == (255, 255, 255)


@pytest.mark.parametrize("second_tab_runs", [False, True])
def test_combined_preview_reports_a_failed_detector(host, monkeypatch, second_tab_runs):
    # With "Combine all tabs", a tab whose detector failed (a model file removed
    # or corrupt, out of memory) showed only "ERR", and when every tab failed
    # the status said "No detections" with the plain image. The single-tab
    # preview reports "Preview failed" and the reason.
    def predict(path, **_kwargs):
        if path == "models/face.pt" or not second_tab_runs:
            msg = "simulated detector failure"
            raise RuntimeError(msg)
        return SimpleNamespace(bboxes=[], confidences=[], masks=[], preview=None)

    callback = _wired_preview(monkeypatch, predict)
    image, status, _boxes = callback(
        Image.new("RGB", (8, 8), "white"), True,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    assert "Tab1: ERR (simulated detector failure)" in status
    if second_tab_runs:
        # One detector ran and found nothing: that is still "No detections".
        assert image is not None
        assert status.startswith("ℹ️ No detections across tabs")
        assert "Tab2: 0" in status
    else:
        assert image is None
        assert status.startswith("⚠️ Preview failed")
        assert "Tab2: ERR (simulated detector failure)" in status
        assert "No detections" not in status


@pytest.mark.parametrize("combine", [False, True])
def test_preview_says_why_a_detector_could_not_be_used(
    host, monkeypatch, capsys, combine
):
    # A model that is not a detector (an OBB or classification model) gives
    # an empty result with a note: the preview answered with the detector's
    # own error, or would say "No detections". The note is the answer, with
    # one ASCII line in the console.
    note = (
        "the detector 'planes-ü.pt' is an OBB model (rotated boxes); ADetailer "
        "needs a detection or segmentation model."
    )

    def predict(path, **_kwargs):
        return SimpleNamespace(
            bboxes=[], confidences=[], masks=[], preview=None,
            note=note if path == "models/face.pt" else "",
        )

    callback = _wired_preview(monkeypatch, predict)
    image, status, _boxes = callback(
        Image.new("RGB", (8, 8), "white"), combine,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    if combine:
        # The other tab ran and found nothing.
        assert status == f"ℹ️ No detections across tabs — Tab1: ERR ({note}) | Tab2: 0"
    else:
        assert image is None
        assert status == f"⚠️ Preview failed: {note}"
    err = capsys.readouterr().err
    assert err.splitlines() == [
        "[-] ADetailer: the detector 'planes-\\xfc.pt' is an OBB model (rotated "
        "boxes); ADetailer needs a detection or segmentation model."
    ]


@pytest.mark.parametrize(
    ("combine", "found", "fails"),
    [(True, True, False), (False, False, False), (False, True, True)],
)
def test_only_a_single_tab_preview_with_detections_gives_clickable_boxes(
    host, monkeypatch, combine, found, fails
):
    # picker.js makes the boxes clickable from the third output. With "Combine
    # all tabs" each number belongs to its own tab, so there is nothing to
    # pick; with no detection or a failed detector there are no boxes. Every
    # such answer clears the boxes of an earlier preview.
    def predict(_path, **_kwargs):
        if fails:
            msg = "simulated detector failure"
            raise RuntimeError(msg)
        boxes = [[1, 2, 5, 6]] if found else []
        return SimpleNamespace(
            bboxes=boxes, confidences=[0.9] * len(boxes), masks=[],
            preview=Image.new("RGB", (8, 8)) if found else None,
            class_names=["face"] * len(boxes),
        )

    callback = _wired_preview(monkeypatch, predict)
    _image, status, boxes = callback(
        Image.new("RGB", (8, 8), "white"), combine,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    if combine:
        # Only the picture without labels, for "Show labels": no boxes.
        assert "boxes" not in json.loads(boxes)
    else:
        assert boxes == ""
    assert "Click the boxes" not in status


def _plain_of(boxes_json):
    import base64

    url = json.loads(boxes_json)["plain"]
    head, data = url.split(",", 1)
    assert head == "data:image/jpeg;base64"
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


@pytest.mark.parametrize("has_plain", [True, False])
def test_single_tab_preview_sends_the_picture_without_labels(
    host, monkeypatch, has_plain
):
    # "Show labels" off shows the detector's picture drawn without names and
    # scores; it travels in the hidden boxes field, so no output is added.
    asked = []
    plain = Image.new("RGB", (64, 32), (0, 0, 255))

    def predict(_path, **kwargs):
        asked.append(kwargs.get("plain_preview"))
        return SimpleNamespace(
            bboxes=[[1, 2, 30, 20]], confidences=[0.9], masks=[],
            preview=Image.new("RGB", (64, 32), (255, 0, 0)), class_names=["face"],
            **({"preview_plain": plain} if has_plain else {}),
        )

    callback = _wired_preview(
        monkeypatch, predict, _draw_detection_numbers=lambda img, *_a: img
    )
    image, _status, boxes = callback(
        Image.new("RGB", (64, 32), "white"), False,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    assert asked == [True]
    data = json.loads(boxes)
    assert (data["w"], data["h"]) == (64, 32)
    assert data["boxes"] == [[1, 2, 30, 20]]
    if not has_plain:
        assert "plain" not in data
        return
    got = _plain_of(boxes)
    assert got.size == image.size
    r, g, b = got.getpixel((10, 10))
    assert b > 200 and r < 50  # the plain picture, not the labelled one


def test_single_tab_plain_picture_of_another_size_is_left_out(host, monkeypatch):
    def predict(_path, **_kwargs):
        return SimpleNamespace(
            bboxes=[[1, 2, 30, 20]], confidences=[0.9], masks=[],
            preview=Image.new("RGB", (64, 32)), class_names=["face"],
            preview_plain=Image.new("RGB", (32, 32)),
        )

    callback = _wired_preview(
        monkeypatch, predict, _draw_detection_numbers=lambda img, *_a: img
    )
    _image, _status, boxes = callback(
        Image.new("RGB", (64, 32), "white"), False,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )
    assert "plain" not in json.loads(boxes)


def test_mediapipe_plain_picture_is_drawn_without_class_names(host, monkeypatch):
    # mediapipe_face_features writes each part's name on its preview; the
    # picture without labels is drawn again with the same boxes and masks only.
    pred = SimpleNamespace(
        bboxes=[[0, 0, 10, 10]], confidences=[1.0], masks=["mask"],
        preview=Image.new("RGB", (16, 16)), class_names=["eyes"],
    )
    drawn = []

    def draw_preview(img, bboxes, masks, class_names=None):
        drawn.append((img.size, bboxes, masks, class_names))
        return Image.new("RGB", img.size, (0, 255, 0))

    mediapipe = ModuleType("adetailer.mediapipe")
    mediapipe.mediapipe_predict = lambda *_args, **_kwargs: pred
    mediapipe.draw_preview = draw_preview
    monkeypatch.setitem(sys.modules, "adetailer.mediapipe", mediapipe)
    callback = _wired_preview(
        monkeypatch, lambda *_a, **_k: None, _draw_detection_numbers=lambda img, *_a: img
    )
    _image, _status, boxes = callback(
        Image.new("RGB", (16, 16), "white"), False,
        "mediapipe_face_features", "", "", False, 0.3, "hand.pt", "", "", False, 0.3,
        "mediapipe_face_features",
    )

    assert drawn == [((16, 16), [[0, 0, 10, 10]], ["mask"], None)]
    r, g, b = _plain_of(boxes).getpixel((8, 8))
    assert g > 200 and r < 50 and b < 50


def test_combined_preview_sends_its_picture_without_labels(host, monkeypatch):
    # Combine all tabs: the copy has the tints and outlines but none of the
    # label chips; it differs from the labelled preview only where they are.
    from PIL import ImageChops, ImageDraw

    chips = []
    rectangle = ImageDraw.ImageDraw.rectangle

    def record(self, xy, *args, **kwargs):
        if kwargs.get("fill") is not None:
            chips.append(list(xy))
        return rectangle(self, xy, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "rectangle", record)

    def predict(path, **_kwargs):
        found = [[40, 90, 160, 200]] if "face" in path else [[180, 30, 240, 80]]
        return SimpleNamespace(
            bboxes=found, confidences=[0.9], masks=[], preview=None,
            class_names=["face" if "face" in path else "hand"],
        )

    callback = _wired_preview(monkeypatch, predict)
    image, _status, boxes = callback(
        Image.new("RGB", (256, 256), "white"), True,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    assert "boxes" not in json.loads(boxes)
    plain = _plain_of(boxes)
    assert plain.size == image.size
    diff = ImageChops.difference(image, plain).convert("L").point(lambda v: 255 * (v > 80))
    changed = [
        (x, y) for y in range(256) for x in range(256) if diff.getpixel((x, y))
    ]
    assert len(chips) == 2 and changed
    # Every changed pixel lies on a label chip; the outlines are the same.
    assert all(
        any(c[0] <= x <= c[2] and c[1] <= y <= c[3] for c in chips) for x, y in changed
    )
    assert plain.getpixel((40, 150))[0] > 180  # the face tab's red outline
    assert plain.getpixel((40, 150))[1] < 120


def test_the_preview_boxes_field_has_no_label_and_no_listener():
    # The boxes go out as a third output of the preview button's existing
    # .click, into a field with no listener of its own (fn_index stays put)
    # and no label, so the WebUI keeps nothing of it in ui-config.json.
    tree = ast.parse(_UI_PATH.read_text(encoding="utf-8"))
    made = [
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(getattr(t, "attr", None) == "ad_preview_boxes" for t in node.targets)
    ]
    assert len(made) == 1
    assert made[0].func.attr == "Textbox"
    assert "label" not in {k.arg for k in made[0].keywords}
    clicks = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "click"
        and getattr(getattr(node.func, "value", None), "attr", None) == "ad_preview_btn"
    ]
    assert len(clicks) == 1
    outputs = next(k.value for k in clicks[0].keywords if k.arg == "outputs")
    assert [e.attr for e in outputs.elts] == [
        "ad_preview_output", "ad_preview_status", "ad_preview_boxes",
    ]


def _load_draw_detection_numbers():
    tree = ast.parse(_UI_PATH.read_text(encoding="utf-8"))
    body = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_draw_detection_numbers", "_chip_spot"}
    ]
    namespace = {}
    module = ast.Module(body=body, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(_UI_PATH), "exec"), namespace)
    return namespace["_draw_detection_numbers"]


@pytest.mark.parametrize(
    ("names", "labels"),
    [
        (["eyes", "nose"], ["#1 eyes 6.8%", "#2 nose 9.1%"]),
        (["eyes"], ["#1 eyes 6.8%", "#2 9.1%"]),
        (["", "nose"], ["#1 6.8%", "#2 nose 9.1%"]),
        ([], ["#1 6.8%", "#2 9.1%"]),
        (None, ["#1 6.8%", "#2 9.1%"]),
    ],
)
def test_detection_number_chips_name_the_class(monkeypatch, names, labels):
    # mediapipe_face_features writes each part's name at the top-left corner of
    # its box, where the number chip covered it: the five overlapping boxes of
    # a face showed only #1 to #5, so the number to type was a guess. Every
    # chip ends with the box's share of the picture.
    from PIL import ImageDraw

    draw_numbers = _load_draw_detection_numbers()
    image = Image.new("RGB", (256, 256), "gray")
    bboxes = [[10, 10, 100, 60], [20, 70, 120, 130]]
    plain = draw_numbers(image, bboxes)
    drawn = []
    text = ImageDraw.ImageDraw.text

    def record(self, xy, label, *args, **kwargs):
        drawn.append(label)
        return text(self, xy, label, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    out = draw_numbers(image, bboxes, names)

    assert drawn == labels
    # Without a name the chips are drawn as before.
    assert (out.tobytes() == plain.tobytes()) is (labels == ["#1 6.8%", "#2 9.1%"])


@pytest.mark.parametrize(
    ("names", "labels"),
    [
        (["顔", "hand"], ["#1 6.8%", "#2 hand 9.1%"]),
        (["hand", "łapa"], ["#1 hand 6.8%", "#2 9.1%"]),
    ],
)
def test_detection_number_chips_keep_the_number_with_a_bitmap_font(
    monkeypatch, names, labels
):
    # With no TrueType font found (macOS / minimal Linux) Pillow < 10.1 falls
    # back to its Latin-1 bitmap font: one class name outside Latin-1 made the
    # label measurement raise, and the preview lost every number chip.
    from PIL import ImageDraw, ImageFont

    draw_numbers = _load_draw_detection_numbers()
    bitmap = getattr(ImageFont, "load_default_imagefont", ImageFont.load_default)()

    def no_truetype(*_args, **_kwargs):
        raise OSError("cannot open resource")

    # No `size` argument, as on Pillow < 10.1.
    monkeypatch.setattr(ImageFont, "truetype", no_truetype)
    monkeypatch.setattr(ImageFont, "load_default", lambda: bitmap)
    drawn = []
    text = ImageDraw.ImageDraw.text

    def record(self, xy, label, *args, **kwargs):
        drawn.append(label)
        return text(self, xy, label, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    image = Image.new("RGB", (256, 256), "gray")
    out = draw_numbers(image, [[10, 10, 100, 60], [20, 70, 120, 130]], names)

    assert drawn == labels
    assert out.tobytes() != image.tobytes()


def _drawn_labels(monkeypatch):
    """Every text drawn on a picture from now on, in drawing order."""
    from PIL import ImageDraw

    drawn = []
    text = ImageDraw.ImageDraw.text

    def record(self, xy, label, *args, **kwargs):
        drawn.append(label)
        return text(self, xy, label, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    return drawn


def _upright(boxes, size):
    """``boxes`` given for a wide picture, turned for a tall one."""
    if size[0] >= size[1]:
        return [list(b) for b in boxes]
    return [[y1, x1, y2, x2] for x1, y1, x2, y2 in boxes]


_AREA_BOXES = [[0, 0, 400, 200], [0, 0, 200, 120], [100, 100, 120, 116], [10, 10, 14, 13]]


@pytest.mark.parametrize("size", [(400, 200), (200, 400)])
def test_detection_number_chips_end_with_the_share_of_the_picture(monkeypatch, size):
    # "Mask min area ratio" and "Mask max area ratio" compare a box's share of
    # the whole image, but the preview gave no value to set them to. Each chip
    # ends with that share: a box as large as the picture, a large one, one
    # under 1% (a decimal) and one too small for a step of the sliders, on a
    # wide and on a tall picture.
    from adetailer.mask import filter_by_ratio

    draw_numbers = _load_draw_detection_numbers()
    image = Image.new("RGB", size, "gray")
    boxes = _upright(_AREA_BOXES, size)
    drawn = _drawn_labels(monkeypatch)
    out = draw_numbers(image, boxes, ["face", "", "eyes"])

    assert drawn == ["#1 face 100%", "#2 30.0%", "#3 eyes 0.4%", "#4 <0.1%"]
    assert out.tobytes() != image.tobytes()
    # The same value as the filter: 30.0% read here is 0.3 on the sliders.
    pred = SimpleNamespace(
        bboxes=_upright(_AREA_BOXES, size), masks=list("abcd"),
        confidences=[0.9] * 4, class_names=[], preview=image,
    )
    assert filter_by_ratio(pred, 0.3, 1.0).masks == ["a", "b"]


def test_detection_number_chips_are_drawn_without_the_area_helper(monkeypatch):
    # The area is an extra: when it cannot be worked out the chips are drawn
    # with the number and the name, as before.
    monkeypatch.setitem(sys.modules, "adetailer.mask", ModuleType("adetailer.mask"))
    draw_numbers = _load_draw_detection_numbers()
    image = Image.new("RGB", (256, 256), "gray")
    drawn = _drawn_labels(monkeypatch)
    out = draw_numbers(image, [[10, 10, 100, 60], [20, 70, 120, 130]], ["eyes"])

    assert drawn == ["#1 eyes", "#2"]
    assert out.tobytes() != image.tobytes()


def test_detection_number_chips_skip_the_area_of_a_broken_box(monkeypatch):
    draw_numbers = _load_draw_detection_numbers()
    image = Image.new("RGB", (100, 100), "gray")
    drawn = _drawn_labels(monkeypatch)
    draw_numbers(image, [[10, 10, 60, 60], [70, 5, 40, 30], "bad"], None)

    # A box turned inside out has no share; one that cannot be read, no chip.
    assert drawn == ["#1 25.0%", "#2"]


def test_single_tab_preview_writes_the_share_of_the_preview_picture(host, monkeypatch):
    # Through the real wiring: the share is worked out on the detector's
    # preview picture, the one filter_by_ratio measures, and neither the
    # status nor the boxes sent to picker.js change.
    def predict(_path, **_kwargs):
        return SimpleNamespace(
            bboxes=[[10, 20, 300, 200], [0, 0, 640, 320]], confidences=[0.9, 0.8],
            masks=[], preview=Image.new("RGB", (640, 320)), class_names=["face", "face"],
        )

    callback = _wired_preview(
        monkeypatch, predict, _draw_detection_numbers=_load_draw_detection_numbers()
    )
    drawn = _drawn_labels(monkeypatch)
    _image, status, boxes = callback(
        Image.new("RGB", (640, 320), "white"), False,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    # (A picture wide enough for its labels: on a narrower one they are cut.)
    assert drawn == ["#1 face 25.4%", "#2 face 100%"]
    assert status == "\u2705 2 detection(s). Click the boxes to choose which to inpaint."
    assert json.loads(boxes) == {
        "w": 640, "h": 320, "boxes": [[10, 20, 300, 200], [0, 0, 640, 320]],
    }


@pytest.mark.parametrize("size", [(400, 200), (200, 400)])
def test_combined_preview_labels_end_with_the_share_of_the_picture(
    host, monkeypatch, size
):
    def predict(path, **_kwargs):
        face = "face" in path
        found = _AREA_BOXES[1:2] if face else _AREA_BOXES[2:] + _AREA_BOXES[:1]
        found = _upright(found, size)
        return SimpleNamespace(
            bboxes=found, confidences=[0.9] * len(found), masks=[], preview=None,
            class_names=["face" if face else "hand"] * len(found),
        )

    callback = _wired_preview(monkeypatch, predict)
    drawn = _drawn_labels(monkeypatch)
    image, status, _boxes = callback(
        Image.new("RGB", size, "white"), True,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    assert image is not None
    assert status.startswith("\u2705 4 detection(s) across 2 tab(s)")
    assert drawn == [
        "#1 1:face 0.90 30.0%", "#1 2:hand 0.90 0.4%", "#2 2:hand 0.90 <0.1%",
        "#3 2:hand 0.90 100%",
    ]


def test_combined_preview_labels_are_drawn_without_the_area_helper(host, monkeypatch):
    monkeypatch.setitem(sys.modules, "adetailer.mask", ModuleType("adetailer.mask"))

    def predict(_path, **_kwargs):
        return SimpleNamespace(
            bboxes=[[10, 20, 60, 70]], confidences=[0.9], masks=[], preview=None,
            class_names=["face"],
        )

    callback = _wired_preview(monkeypatch, predict)
    drawn = _drawn_labels(monkeypatch)
    image, _status, _boxes = callback(
        # Wide enough for the whole label also with a font wider than Arial.
        Image.new("RGB", (512, 128), "white"), True,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    assert image is not None
    assert drawn == ["#1 1:face 0.90", "#1 2:face 0.90"]


@pytest.mark.parametrize(
    ("names", "confidences", "labels"),
    [
        (["hand"], [0.9], ["#1 1:hand 0.90 15.2%", "#1 2:hand 0.90 15.2%"]),
        (["visage"], [0.9], ["#1 1:visage 0.90 15.2%", "#1 2:visage 0.90 15.2%"]),
        (["顔"], [0.9], ["#1 1 0.90 15.2%", "#1 2 0.90 15.2%"]),
        (["łapa"], [], ["#1 1 15.2%", "#1 2 15.2%"]),
        ([], [0.9], ["#1 1:T1 0.90 15.2%", "#1 2:T2 0.90 15.2%"]),
    ],
)
def test_combined_preview_keeps_its_labels_with_a_bitmap_font(
    host, monkeypatch, names, confidences, labels
):
    # The same Latin-1 bitmap font fallback as above: with "Combine all tabs"
    # one class name outside Latin-1 (a YOLO-World word, a custom model's
    # class) raised from the label measurement and the preview failed.
    from PIL import ImageDraw, ImageFont

    bitmap = getattr(ImageFont, "load_default_imagefont", ImageFont.load_default)()

    def no_truetype(*_args, **_kwargs):
        raise OSError("cannot open resource")

    # No `size` argument, as on Pillow < 10.1.
    monkeypatch.setattr(ImageFont, "truetype", no_truetype)
    monkeypatch.setattr(ImageFont, "load_default", lambda: bitmap)
    drawn = []
    text = ImageDraw.ImageDraw.text

    def record(self, xy, label, *args, **kwargs):
        drawn.append(label)
        return text(self, xy, label, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)

    def predict(_path, **_kwargs):
        return SimpleNamespace(
            bboxes=[[10, 20, 110, 120]], confidences=confidences, masks=[],
            preview=None, class_names=names,
        )

    # A picture wide enough for its labels: on a narrower one they are cut.
    callback = _wired_preview(monkeypatch, predict)
    image, status, _boxes = callback(
        Image.new("RGB", (256, 256), "white"), True,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    assert image is not None
    assert status.startswith("✅ 2 detection(s) across 2 tab(s)")
    assert drawn == labels


def _two_tab_combined_preview(monkeypatch):
    """Run "Combine all tabs" on a white 256x256 image with the boxes given for
    the face.pt tab and the hand.pt tab; returns the preview and its label
    chips ([x0, y0, x1, y1], colour) in drawing order."""
    from PIL import ImageDraw

    chips = []
    rectangle = ImageDraw.ImageDraw.rectangle

    def record(self, xy, *args, **kwargs):
        if kwargs.get("fill") is not None:
            chips.append((list(xy), kwargs["fill"]))
        return rectangle(self, xy, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "rectangle", record)
    boxes = {}

    def predict(path, **_kwargs):
        found = boxes[path]
        name = "face" if "face" in path else "hand"
        return SimpleNamespace(
            bboxes=found, confidences=[0.9] * len(found), masks=[],
            preview=None, class_names=[name] * len(found),
        )

    callback = _wired_preview(monkeypatch, predict)

    def run(face_boxes, hand_boxes):
        boxes.update({"models/face.pt": face_boxes, "models/hand.pt": hand_boxes})
        chips.clear()
        image, status, _boxes = callback(
            Image.new("RGB", (256, 256), "white"), True,
            "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
        )
        assert status.startswith("✅"), status
        return image, list(chips)

    return run


def test_combined_preview_draws_every_label_over_the_outlines(host, monkeypatch):
    # With "Combine all tabs" each box's outline was drawn together with its
    # label, so the outline of a box drawn later (3 px or wider) cut through
    # the labels drawn before it: here the hand box of tab 2 runs across the
    # label above the face found by tab 1.
    run = _two_tab_combined_preview(monkeypatch)
    image, chips = run([[20, 60, 70, 110]], [[30, 0, 200, 250]])

    (face_chip, _face_colour), (_hand_chip, hand_colour) = chips
    left, top, right, bottom = face_chip
    # The face label sits above its box, and the hand box's left edge runs
    # down through it.
    assert left < 30 < right
    assert 0 < top < bottom <= 60
    label = image.crop((left, top, right + 1, bottom + 1))
    colours = {c for _n, c in label.getcolors(label.width * label.height)}
    assert hand_colour not in colours
    # The hand box's outline is still drawn, below the label.
    assert image.getpixel((31, 200)) == hand_colour


def test_combined_preview_draws_boxes_apart_as_on_their_own(host, monkeypatch):
    # Drawing the labels after every outline changes only the pixels where an
    # outline crosses a label: boxes apart from each other look exactly as
    # each one does on its own, as before.
    from PIL import ImageChops

    run = _two_tab_combined_preview(monkeypatch)
    face, hand = [[20, 60, 70, 110]], [[150, 150, 220, 220]]
    both, _ = run(face, hand)
    face_only, _ = run(face, [])
    hand_only, _ = run([], hand)

    white = Image.new("RGB", both.size, "white")
    drawn = ImageChops.difference(face_only, white).convert("L")
    expected = Image.composite(face_only, hand_only, drawn.point(lambda v: 255 * bool(v)))
    assert both.tobytes() == expected.tobytes()


@pytest.mark.parametrize("model", ["mediapipe_face_features", "face.pt"])
def test_single_tab_preview_chips_get_the_class_names(host, monkeypatch, model):
    pred = SimpleNamespace(
        bboxes=[[0, 0, 10, 10], [2, 2, 12, 12]], confidences=[0.9, 0.8], masks=[],
        preview=Image.new("RGB", (16, 16)), class_names=["eyes", "nose"],
    )
    mediapipe = ModuleType("adetailer.mediapipe")
    mediapipe.mediapipe_predict = lambda *_args, **_kwargs: pred
    monkeypatch.setitem(sys.modules, "adetailer.mediapipe", mediapipe)
    calls = []

    def draw(img, bboxes, *names):
        calls.append((bboxes, *names))
        return img

    callback = _wired_preview(
        monkeypatch, lambda _path, **_kwargs: pred, _draw_detection_numbers=draw
    )
    _image, status, boxes = callback(
        Image.new("RGB", (16, 16), "white"), False,
        model, "", "", False, 0.3, "hand.pt", "", "", False, 0.3, model,
    )

    assert status == "✅ 2 detection(s). Click the boxes to choose which to inpaint."
    assert calls == [(pred.bboxes, ["eyes", "nose"])]
    # The boxes picker.js makes clickable: the picture's size and each box, in
    # the order of the numbers drawn on it.
    assert json.loads(boxes) == {
        "w": 16, "h": 16, "boxes": [[0, 0, 10, 10], [2, 2, 12, 12]],
    }


def test_wired_folder_still_skips_an_unreadable_file(host, monkeypatch, tmp_path):
    Image.new("RGB", (8, 8), "white").save(tmp_path / "a.png")
    (tmp_path / "b.png").write_bytes(b"not an image")

    def detail(image, _args, save, tab=0):
        return image, "✅ ADetailer pass complete."

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    _gallery, status = callback(
        None, str(tmp_path), False, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done")
    assert "1 detailed" in status
    assert "1 skipped (unreadable)" in status
    assert "failed" not in status


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_counts_files_with_nothing_to_inpaint(
    host, monkeypatch, tmp_path, same_folder
):
    # A file whose detections were all left out (detection numbers, mask
    # filters or [SKIP]) was counted as "nothing detected".
    Image.new("RGB", (8, 8), "white").save(tmp_path / "a.png")

    def detail(image, _args, save, tab=0):
        return image, (
            "ℹ️ Detections found, but the detection numbers, mask filters or "
            "[SKIP] left none to inpaint — image unchanged."
        )

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    _gallery, status = callback(
        None, str(tmp_path), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert "1 left unchanged (nothing to inpaint)" in status
    assert "nothing detected" not in status
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.png"]


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_gives_each_picture_its_own_saved_prompt(
    host, monkeypatch, tmp_path, capsys, same_folder
):
    # Settings > ADetailer "Run ADetailer on an image uses the prompt saved
    # in the image": in a folder of mixed pictures each one is detailed with
    # the prompts it was made with, read from the file; one without saved
    # parameters keeps an empty main prompt, and the status counts it.
    from tests.test_pipeline import _prompt_runtime, _saved_picture_bytes

    pictures = {"a.png": "png", "b.jpg": "JPEG", "c.png": "plain", "d.webp": "WEBP"}
    for name, kind in pictures.items():
        text = (
            f"{name} prompt\nNegative prompt: {name} negative\n"
            "Steps: 20, Seed: 1, Size: 64x64"
        )
        (tmp_path / name).write_bytes(_saved_picture_bytes(kind, text))
    out = tmp_path / "out"
    script, shells, _reads = _prompt_runtime(out, on=True)
    out.mkdir()
    callback = _wired_apply(monkeypatch, script)

    _gallery, status = callback(
        None, str(tmp_path), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert [(p.prompt, p.negative_prompt) for p in shells] == [
        ("a.png prompt", "a.png negative"),
        ("b.jpg prompt", "b.jpg negative"),
        ("", ""),
        ("d.webp prompt", "d.webp negative"),
    ]
    assert ", 1 without a saved prompt that could be read (main prompt left empty)" in status
    assert capsys.readouterr().err.count("no saved prompt") == 1


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_says_once_how_many_pictures_have_no_saved_prompt(
    host, monkeypatch, tmp_path, capsys, same_folder
):
    # A folder of photos without parameters printed the same "no saved
    # prompt" line once for every photo: one line now, at the end, with the
    # count and no file name. A single image still gets its own line.
    from tests.test_pipeline import _prompt_runtime, _saved_picture_bytes

    src = tmp_path / "photos"
    src.mkdir()
    for k in range(3):
        (src / f"photo{k}.png").write_bytes(_saved_picture_bytes("plain"))
    out = tmp_path / "out"
    script, _shells, _reads = _prompt_runtime(out, on=True)
    out.mkdir()
    callback = _wired_apply(monkeypatch, script)

    _gallery, status = callback(
        None, str(src), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert ", 3 without a saved prompt that could be read" in status
    lines = [
        line for line in capsys.readouterr().err.splitlines()
        if "no saved prompt" in line
    ]
    assert lines == [
        "[-] ADetailer: 3 image(s) of the folder had no saved prompt that could "
        "be read; their main prompt was empty."
    ]

    script.run_detailer_on_image(
        Image.open(src / "photo0.png"), SimpleNamespace(), save=False
    )
    assert capsys.readouterr().err.count("the image has no saved prompt") == 1


@pytest.mark.parametrize("ends", ["done", "error"])
def test_wired_folder_warns_once_about_a_tab_checkpoint_of_another_family(
    host, monkeypatch, tmp_path, capsys, ends
):
    # Forge / Forge Neo: a tab's own checkpoint of another model family that
    # keeps the main model's files. Each picture of a folder gets a new p, so
    # the console said it once for every picture: once for the folder now,
    # and the next folder (also after one that ended with an error) and a
    # single image say it again.
    from tests.test_pipeline import (
        _OWN, _SDXL, _engine, _family_runtime, _own_tab, _prompt_runtime,
    )

    family, data = _family_runtime()
    family._main_model_family()  # the main model was loaded
    data.load(_engine(**_SDXL), as_settings_ask=False)  # the tab's checkpoint
    src = tmp_path / "photos"
    src.mkdir()
    for k in range(3):
        Image.new("RGB", (8, 8), "white").save(src / f"photo{k}.png")
    out = tmp_path / "out"
    out.mkdir()
    script, shells, _reads = _prompt_runtime(out, on=None)

    class Stop(BaseException):
        pass

    def inner(p, _pp, _args, n=0):
        shells.append(p)
        note = family._warn_other_family_modules(p, _own_tab(), n, _OWN)
        if note:
            script._ad_family_note = note
        if ends == "error" and script._ad_folder_run and len(shells) == 2:
            raise Stop
        return True

    script._postprocess_image_inner = inner
    callback = _wired_apply(monkeypatch, script)
    tab = ("face.pt", "", "", False, 0.3, "face.pt")

    def run_folder():
        if ends == "error":
            with pytest.raises(Stop):
                callback(None, str(src), False, True, *tab)
        else:
            callback(None, str(src), False, True, *tab)
        return capsys.readouterr().err.count("[-] ADetailer: tab 1 uses checkpoint")

    assert run_folder() == 1
    assert len({id(p) for p in shells}) == len(shells) > 1  # a new p per picture
    shells.clear()
    assert run_folder() == 1
    assert not getattr(script, "_ad_folder_run", False)
    script.run_detailer_on_image(Image.new("RGB", (8, 8)), SimpleNamespace(), save=False)
    script.run_detailer_on_image(Image.new("RGB", (8, 8)), SimpleNamespace(), save=False)
    assert capsys.readouterr().err.count("[-] ADetailer: tab 1 uses checkpoint") == 2


def test_wired_folder_says_once_why_its_detector_could_not_be_used(
    host, monkeypatch, tmp_path, capsys
):
    # A folder run with a model that is not a detector: every picture has a
    # new p, so the console would say it once for every picture, and the
    # summary would count them all as "left unchanged (nothing to inpaint)".
    # One line for the folder, the files counted as failed with the reason;
    # the next folder and a single image say it again.
    from tests.test_pipeline import _UNUSABLE_DETECTOR, _detector_note_runtime

    src = tmp_path / "photos"
    src.mkdir()
    for k in range(3):
        Image.new("RGB", (8, 8), "white").save(src / f"photo{k}.png")
    out = tmp_path / "out"
    out.mkdir()
    pred = SimpleNamespace(preview=None, note=_UNUSABLE_DETECTOR)
    script, args = _detector_note_runtime(out, pred)
    real_pass = script._postprocess_image_inner
    # The wiring builds the tab's settings from its own fields: the pass
    # gets complete ones.
    script._postprocess_image_inner = lambda p, pp, _args, n=0: real_pass(
        p, pp, args, n=n
    )
    callback = _wired_apply(monkeypatch, script)
    tab = ("face.pt", "", "", False, 0.3, "face.pt")
    said = "[-] ADetailer: tab 1 inpaints nothing: the detector"

    for _folder in range(2):
        _gallery, status = callback(None, str(src), False, True, *tab)
        assert status.startswith("⚠️ Batch failed — 3 image(s): 0 detailed")
        assert "3 failed (ADetailer run failed: the detector 'planes-ü.pt' is" in status
        assert "left unchanged" not in status
        assert capsys.readouterr().err.count(said) == 1

    image = Image.new("RGB", (8, 8))
    script.run_detailer_on_image(image, args, save=False)
    script.run_detailer_on_image(image, args, save=False)
    assert capsys.readouterr().err.count(said) == 2


@pytest.mark.parametrize("ends", ["done", "error"])
def test_wired_folder_says_once_a_lora_its_pass_names_twice(
    host, monkeypatch, tmp_path, capsys, ends
):
    # Each picture of a folder gets a new p, where the "already said" memory
    # of the line lived: the console said it once for every picture. Once for
    # the folder, tab and LoRA now; the next folder (also after one that
    # ended with an error) and a single image say it again.
    from tests.test_pipeline import _lora_note_runtime, _prompt_runtime, _region

    note = _lora_note_runtime(monkeypatch)
    src = tmp_path / "photos"
    src.mkdir()
    for k in range(4):
        Image.new("RGB", (8, 8), "white").save(src / f"photo{k}.png")
    out = tmp_path / "out"
    out.mkdir()
    script, shells, _reads = _prompt_runtime(out, on=None)
    twice = "<lora:detail:1> face <lora:detail:0.5>"

    class Stop(BaseException):
        pass

    def inner(p, _pp, _args, n=0):
        shells.append(p)
        # Two regions, then another tab; from the third picture on the first
        # tab's prompt names a second LoRA twice as well.
        note._repeated_lora_note(p, _region(twice), n)
        note._repeated_lora_note(p, _region(twice), n)
        note._repeated_lora_note(p, _region(twice), n + 1)
        if len(shells) > 2:
            note._repeated_lora_note(p, _region("<lora:skin:1> <lora:skin:1>"), n)
        if ends == "error" and script._ad_folder_run and len(shells) == 3:
            raise Stop
        return True

    script._postprocess_image_inner = inner
    callback = _wired_apply(monkeypatch, script)
    tab = ("face.pt", "", "", False, 0.3, "face.pt")

    def run_folder():
        if ends == "error":
            with pytest.raises(Stop):
                callback(None, str(src), False, True, *tab)
        else:
            callback(None, str(src), False, True, *tab)
        said = capsys.readouterr().out
        return [
            said.count("tab 1 names the same LoRA more than once"),
            said.count("tab 2 names the same LoRA more than once"),
            said.count("'detail' (2 times)"),
            said.count("'skin' (2 times)"),
        ]

    assert run_folder() == [2, 1, 2, 1]
    assert len({id(p) for p in shells}) == len(shells) > 2  # a new p per picture
    shells.clear()
    assert run_folder() == [2, 1, 2, 1]
    assert not getattr(script, "_ad_folder_run", False)
    shells.clear()
    script.run_detailer_on_image(Image.new("RGB", (8, 8)), SimpleNamespace(), save=False)
    script.run_detailer_on_image(Image.new("RGB", (8, 8)), SimpleNamespace(), save=False)
    assert capsys.readouterr().out.count("names the same LoRA more than once") == 4


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_counts_a_camera_comment_with_pairs_as_no_saved_prompt(
    host, monkeypatch, tmp_path, capsys, same_folder
):
    # A camera's EXIF comment with three "Name: value" pairs passed as the
    # WebUI's parameters with an empty prompt: the folder didn't count it.
    from tests.test_pipeline import (
        _CAMERA_PAIRS_COMMENT,
        _prompt_runtime,
        _saved_picture_bytes,
    )

    src = tmp_path / "photos"
    src.mkdir()
    (src / "a.jpg").write_bytes(_saved_picture_bytes("JPEG", _CAMERA_PAIRS_COMMENT))
    (src / "b.jpg").write_bytes(
        _saved_picture_bytes("JPEG", "a cat\nSteps: 20, Seed: 1, Size: 64x64")
    )
    out = tmp_path / "out"
    script, shells, _reads = _prompt_runtime(out, on=True)
    out.mkdir()
    callback = _wired_apply(monkeypatch, script)

    _gallery, status = callback(
        None, str(src), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert [p.prompt for p in shells] == ["", "a cat"]
    assert ", 1 without a saved prompt that could be read" in status
    assert capsys.readouterr().err.count("no saved prompt") == 1


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_says_once_how_many_saved_prompts_couldnt_be_read(
    host, monkeypatch, tmp_path, capsys, same_folder
):
    # A folder whose pictures' saved prompt couldn't be read printed one
    # "couldn't read" line for every picture, plus the count at its end: only
    # the count now. A single image still gets its own line. (The reader
    # fails, and the pictures' EXIF can't be read without it either.)
    from tests.test_pipeline import _prompt_runtime

    def unreadable(_image):
        msg = "bad EXIF data"
        raise ValueError(msg)

    src = tmp_path / "photos"
    src.mkdir()
    for k in range(3):
        Image.new("RGB", (8, 8), "white").save(
            src / f"photo{k}.png", exif=b"Exif\x00\x00garbage"
        )
    out = tmp_path / "out"
    script, _shells, _reads = _prompt_runtime(out, on=True, reader=unreadable)
    out.mkdir()
    callback = _wired_apply(monkeypatch, script)

    _gallery, status = callback(
        None, str(src), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert ", 3 without a saved prompt that could be read" in status
    lines = [
        line for line in capsys.readouterr().err.splitlines() if "prompt" in line
    ]
    assert lines == [
        "[-] ADetailer: 3 image(s) of the folder had no saved prompt that could "
        "be read; their main prompt was empty."
    ]

    script.run_detailer_on_image(
        Image.open(src / "photo0.png"), SimpleNamespace(), save=False
    )
    assert capsys.readouterr().err.count(
        "couldn't read the prompt saved in the image (bad EXIF data)"
    ) == 1


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_reads_the_prompt_of_jpegs_turned_upright(
    host, monkeypatch, tmp_path, capsys, same_folder
):
    # The folder batch turns a rotated JPEG upright before the pass reads it:
    # the WebUI's reader stopped on the EXIF comment Pillow wrote back, so a
    # camera photo with a blank comment counted as "couldn't be read" and a
    # WebUI picture rotated in a viewer lost its prompt.
    from tests.test_pipeline import (
        _BLANK_CAMERA_COMMENT,
        _CAMERA_COMMENT,
        _SAVED_PROMPTS,
        _WEBUI_UNICODE_COMMENT,
        _prompt_runtime,
        _rotated_jpeg_bytes,
        _webui_reader_with_piexif,
    )

    src = tmp_path / "photos"
    src.mkdir()
    (src / "a.jpg").write_bytes(_rotated_jpeg_bytes(_WEBUI_UNICODE_COMMENT, 6))
    (src / "b.jpg").write_bytes(_rotated_jpeg_bytes(_BLANK_CAMERA_COMMENT, 8))
    (src / "c.jpg").write_bytes(_rotated_jpeg_bytes(_CAMERA_COMMENT, 6))
    out = tmp_path / "out"
    script, shells, reads = _prompt_runtime(
        out, on=True, reader=_webui_reader_with_piexif
    )
    out.mkdir()
    callback = _wired_apply(monkeypatch, script, upright=True)

    _gallery, status = callback(
        None, str(src), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert [image.size for image in reads] == [(32, 64)] * 3  # turned upright
    assert [(p.prompt, p.negative_prompt) for p in shells] == [
        _SAVED_PROMPTS, ("", ""), ("", "")
    ]
    assert ", 2 without a saved prompt that could be read" in status
    err = capsys.readouterr().err
    assert "couldn't read" not in err
    assert "tuple" not in err


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_counts_pictures_without_a_saved_prompt_that_fail_or_are_cancelled(
    host, monkeypatch, tmp_path, capsys, same_folder
):
    # A folder leaves out each picture's own "no saved prompt" line and counts
    # them at its end from the pass's answers: a picture whose pass then
    # failed (NaN, an error) or was cancelled was neither written nor counted.
    from tests.test_pipeline import _prompt_runtime, _saved_picture_bytes

    src = tmp_path / "photos"
    src.mkdir()
    for k in range(4):
        (src / f"photo{k}.png").write_bytes(_saved_picture_bytes("plain"))
    out = tmp_path / "out"
    script, shells, _reads = _prompt_runtime(out, on=True)
    out.mkdir()
    state = script.run_detailer_on_image.__globals__["state"]

    def inner(p, _pp, _args, n=0):
        shells.append(p)
        k = len(shells) - 1
        if k == 0:
            script._ad_nan_regions = 1
        elif k == 1:
            script._ad_error_regions = 1
            script._ad_first_region_error = "CUDA error"
        elif k == 2:
            msg = "out of memory"
            raise RuntimeError(msg)
        else:
            state.interrupted = True
        return False

    script._postprocess_image_inner = inner
    callback = _wired_apply(monkeypatch, script)

    _gallery, status = callback(
        None, str(src), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert len(shells) == 4
    assert ", 3 failed (ADetailer run failed: NaN error while inpainting — see console)" in status
    assert ", 1 cancelled" in status
    assert ", 4 without a saved prompt that could be read (main prompt left empty)" in status
    lines = [
        line for line in capsys.readouterr().err.splitlines()
        if "no saved prompt" in line
    ]
    assert lines == [
        "[-] ADetailer: 4 image(s) of the folder had no saved prompt that could "
        "be read; their main prompt was empty."
    ]


@pytest.mark.parametrize("same_folder", [False, True])
@pytest.mark.parametrize("saved_prompt", ["none", "unreadable", "option off"])
@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        # The tab skipped because its checkpoint cannot be loaded.
        (
            "skipped",
            "ADetailer did not run. ⚠️ The tab was skipped: its checkpoint cannot "
            "be loaded with the main model's VAE file",
        ),
        # A failed region, with the warning about the tab's checkpoint.
        (
            "nan",
            "ADetailer run failed: NaN error while inpainting. ⚠️ The tab's "
            "checkpoint could not be loaded while the pass kept the main model's",
        ),
        # A detector that cannot be used: said before the note, always kept.
        ("detector", "ADetailer run failed: 'cls.pt' is not a detection model — see console)"),
    ],
    ids=["skipped", "nan", "detector"],
)
def test_wired_folder_gives_the_reason_written_after_the_saved_prompt_note(  # noqa: PLR0913
    host, monkeypatch, tmp_path, same_folder, saved_prompt, failure, reason
):
    # The pass's answer puts the "no saved prompt" note before the reason a
    # tab was skipped: the folder's summary cut the answer at the note, and
    # said only "ADetailer did not run".
    from tests.test_pipeline import _prompt_runtime, _saved_picture_bytes

    def unreadable(_image):
        msg = "bad EXIF data"
        raise ValueError(msg)

    src = tmp_path / "photos"
    src.mkdir()
    for k in range(2):
        if saved_prompt == "unreadable":
            Image.new("RGB", (8, 8), "white").save(
                src / f"photo{k}.png", exif=b"Exif\x00\x00garbage"
            )
        else:
            (src / f"photo{k}.png").write_bytes(_saved_picture_bytes("plain"))
    out = tmp_path / "out"
    reader = {"reader": unreadable} if saved_prompt == "unreadable" else {}
    script, shells, _reads = _prompt_runtime(out, on=saved_prompt != "option off", **reader)
    out.mkdir()

    def inner(p, _pp, _args, n=0):
        shells.append(p)
        if failure == "skipped":
            script._ad_family_note = (
                "[-] ADetailer: tab 1 skipped: its checkpoint 'xl.safetensors' "
                "(SDXL) cannot be loaded with the main model's VAE file."
            )
        elif failure == "nan":
            script._ad_nan_regions = 1
            script._ad_family_note = (
                "[-] ADetailer: tab 1's checkpoint could not be loaded."
            )
        else:
            script._ad_detector_note = "'cls.pt' is not a detection model"
        return False

    script._postprocess_image_inner = inner
    callback = _wired_apply(monkeypatch, script)

    _gallery, status = callback(
        None, str(src), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert len(shells) == 2
    assert f", 2 failed ({reason}" in status
    # The note itself is counted, not repeated in the reason.
    assert "so the main prompt was empty" not in status
    counted = ", 2 without a saved prompt that could be read" in status
    assert counted == (saved_prompt != "option off")


@pytest.mark.parametrize("same_folder", [False, True])
@pytest.mark.parametrize(
    ("note", "error_regions", "reason"),
    [
        (
            "[-] ADetailer: tab 1 skipped: its checkpoint 'xl.safetensors' (SDXL) "
            "cannot be loaded with the main model's (Flux) VAE file (ae.safetensors), "
            "which the pass would keep. Give the tab its own: 'Use separate VAE' "
            "with Automatic.",
            0,
            "ADetailer did not run. ⚠️ The tab was skipped: its checkpoint cannot be "
            "loaded with the main model's VAE file, which the pass would keep. Give "
            "the tab its own: Use separate VAE with Automatic — see console)",
        ),
        (
            "[-] ADetailer: tab 1 skipped: its checkpoint 'xl.safetensors' (SDXL) "
            "cannot be loaded with the VAE file chosen in the tab (ae.safetensors).",
            0,
            "ADetailer did not run. ⚠️ The tab was skipped: its checkpoint cannot be "
            "loaded with the VAE file chosen in the tab. Choose another one in Use "
            "separate VAE — see console)",
        ),
        (
            "[-] ADetailer: tab 1 skipped: its checkpoint 'flux.safetensors' (Flux) "
            "cannot be loaded with the main model's (SDXL) VAE file (xl.safetensors).",
            0,
            "ADetailer did not run. ⚠️ The tab was skipped: its checkpoint cannot be "
            "loaded with the main model's VAE file, which the pass would keep. Pick "
            "a VAE file of the checkpoint's family in the tab's Use separate VAE — "
            "see console)",
        ),
        # A failed region without its error's text, then the checkpoint warning.
        (
            "[-] ADetailer: tab 1's checkpoint 'xl.safetensors' could not be loaded.",
            1,
            "ADetailer run failed: error while inpainting. ⚠️ The tab's checkpoint "
            "could not be loaded while the pass kept the main model's VAE / text "
            "encoder files: if it is of another model family, give the tab its own "
            "— see console)",
        ),
        ("", 1, "ADetailer run failed: error while inpainting — see console)"),
    ],
    ids=["skipped", "skipped-tab-vae", "skipped-flux", "error-and-warning", "error"],
)
def test_wired_folder_says_see_console_once_in_the_reason_of_the_failed_files(  # noqa: PLR0913
    host, monkeypatch, tmp_path, same_folder, note, error_regions, reason
):
    # The pass's answer already ends with "(see console).": the folder's
    # summary said "...with Automatic (see console) — see console)".
    from tests.test_pipeline import _prompt_runtime, _saved_picture_bytes

    src = tmp_path / "photos"
    src.mkdir()
    for k in range(2):
        (src / f"photo{k}.png").write_bytes(_saved_picture_bytes("plain"))
    out = tmp_path / "out"
    script, shells, _reads = _prompt_runtime(out, on=False)
    out.mkdir()

    def inner(p, _pp, _args, n=0):
        shells.append(p)
        script._ad_family_note = note
        script._ad_error_regions = error_regions
        return False

    script._postprocess_image_inner = inner
    callback = _wired_apply(monkeypatch, script)

    _gallery, status = callback(
        None, str(src), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert len(shells) == 2
    assert f", 2 failed ({reason}." in status
    assert status.count("see console") == 1


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_results_record_each_pictures_own_prompts(
    host, monkeypatch, tmp_path, same_folder
):
    # With "...uses the prompt saved in the image" on, each result recorded
    # the face tab's prompt as its main prompt (the WebUI writes the region
    # pass's): a folder of results run again with the hand tab redrew the
    # hands with it. Saved beside the source or to ADetailer-Inpaint.
    from tests.test_pipeline import (
        _REGION_PARAMETERS_LINE,
        _region_pass_runtime,
        _saved_picture_bytes,
    )

    src = tmp_path / "src"
    src.mkdir()
    for name in ("a.png", "b.png"):
        text = (
            f"{name} prompt\nNegative prompt: {name} negative\n"
            "Steps: 20, Seed: 1, Size: 64x64"
        )
        (src / name).write_bytes(_saved_picture_bytes("png", text))
    saved = []
    script, _shells = _region_pass_runtime(tmp_path, on=True, saved=saved)
    callback = _wired_apply(monkeypatch, script)

    _gallery, status = callback(
        None, str(src), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done — 2 image(s): 2 detailed")
    if same_folder:
        recorded = [_read_parameters(src / n) for n in ("a-ad.png", "b-ad.png")]
    else:
        recorded = [kwargs["info"] for kwargs in saved]
    assert recorded == [
        f"{name} prompt\nNegative prompt: {name} negative\n{_REGION_PARAMETERS_LINE}"
        for name in ("a.png", "b.png")
    ]


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_that_wrote_nothing_is_headed_failed(
    host, monkeypatch, tmp_path, same_folder
):
    # Every file was detailed but none could be written (a full disk or a
    # folder you cannot write to): the batch said "Batch done".
    for name in ("a.png", "b.png"):
        Image.new("RGB", (8, 8), "white").save(tmp_path / name)

    def detail(image, _args, save, tab=0):
        if same_folder:
            return _Unsavable(), "✅ ADetailer pass complete."
        return image, "✅ ADetailer pass complete. (couldn't save — see console)"

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    _gallery, status = callback(
        None, str(tmp_path), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("⚠️ Batch failed")
    assert "2 detailed but not saved" in status
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.png", "b.png"]


@pytest.mark.parametrize("same_folder", [False, True])
@pytest.mark.parametrize("kind", ["not saved", "failed"])
def test_wired_folder_that_saved_none_beside_unchanged_files_is_headed_failed(
    host, monkeypatch, tmp_path, same_folder, kind
):
    # One file with nothing to inpaint made a run whose every detailed
    # result failed or could not be saved "Batch done", although nothing
    # was written.
    for name in ("a.png", "b.png", "c.png"):
        Image.new("RGB", (8, 8), "white").save(tmp_path / name)
    calls = []

    def detail(image, _args, save, tab=0):
        calls.append(save)
        if len(calls) == 1:
            return image, "ℹ️ Nothing detected — image unchanged."
        if kind == "failed":
            return None, "⚠️ ADetailer run failed: CUDA out of memory."
        if same_folder:
            return _Unsavable(), "✅ ADetailer pass complete."
        return image, "✅ ADetailer pass complete. (couldn't save — see console)"

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    _gallery, status = callback(
        None, str(tmp_path), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert len(calls) == 3
    assert status.startswith("⚠️ Batch failed")
    assert "1 left unchanged (nothing to inpaint)" in status
    assert ("2 failed" if kind == "failed" else "2 detailed but not saved") in status
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.png", "b.png", "c.png"]


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_details_tif_images(host, monkeypatch, tmp_path, same_folder):
    # Only the ".tiff" spelling was accepted: a folder of scans saved as
    # ".tif" had "No images", and in a mixed folder they were left out.
    Image.new("RGB", (8, 8), "white").save(tmp_path / "a.png")
    Image.new("RGB", (8, 8), "white").save(tmp_path / "scan.tif")
    calls = []

    def detail(image, _args, save, tab=0):
        calls.append(save)
        return image, "✅ ADetailer pass complete."

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    _gallery, status = callback(
        None, str(tmp_path), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert calls == [not same_folder] * 2
    assert status.startswith("✅ Batch done — 2 image(s): 2 detailed")
    if same_folder:
        assert sorted(f.name for f in tmp_path.iterdir()) == [
            "a-ad.png", "a.png", "scan-ad.tif", "scan.tif",
        ]
        with Image.open(tmp_path / "scan-ad.tif") as result:
            assert result.format == "TIFF"


@pytest.mark.parametrize("same_folder", [False, True])
def test_wired_folder_reads_a_16_bit_grayscale_scan(host, monkeypatch, tmp_path, same_folder):
    # Pillow's convert cuts every value over 255: such a scan reached the
    # detector almost white, and its copy was saved like that.
    ramp = np.tile(np.arange(256, dtype="uint8"), (8, 1))
    wide = ramp.astype("uint16") * 257
    Image.fromarray(ramp).save(tmp_path / "a8.png")
    text = PngInfo()
    text.add_text("parameters", "a face")
    Image.fromarray(wide).save(tmp_path / "b16.png", pnginfo=text)
    Image.fromarray(wide).save(tmp_path / "c16.tif")
    # What Pillow 9.5 (AUTOMATIC1111) makes of a 16-bit PNG: mode "I".
    Image.fromarray(wide.astype("int32")).save(tmp_path / "d32.tif")
    # Values up to 255 only: already right, and black if scaled.
    Image.fromarray(ramp.astype("uint16")).save(tmp_path / "e16.png")
    seen = []

    def detail(image, _args, save, tab=0):
        assert image.mode == "RGB"
        seen.append((np.asarray(image)[..., 0], image.info.get("parameters")))
        return image, "✅ ADetailer pass complete."

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail), True)
    _gallery, status = callback(
        None, str(tmp_path), same_folder, True, "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done — 5 image(s): 5 detailed")
    assert len(seen) == 5
    for pixels, _parameters in seen:
        assert (pixels == ramp).all()
    # The prompt saved in the picture is still read.
    assert [parameters for _pixels, parameters in seen] == [None, "a face", None, None, None]
    if same_folder:
        for name in ("b16-ad.png", "c16-ad.tif"):
            with Image.open(tmp_path / name) as copy:
                assert (np.asarray(copy.convert("L")) == ramp).all()


def test_a_16_bit_scan_keeps_its_transparent_colour(host, monkeypatch, tmp_path):
    wide = np.full((8, 8), 30000, dtype="uint16")
    wide[:, 4:] = 65535
    buffer = io.BytesIO()
    Image.fromarray(wide).save(buffer, "PNG")
    # The PNG chunk with the transparent colour, after the 33 bytes of the
    # header (Pillow 9.5 does not write it for a 16-bit picture).
    data, body = buffer.getvalue(), b"tRNS" + (65535).to_bytes(2, "big")
    chunk = (2).to_bytes(4, "big") + body + zlib.crc32(body).to_bytes(4, "big")
    (tmp_path / "a.png").write_bytes(data[:33] + chunk + data[33:])
    seen = []

    def detail(image, _args, save, tab=0):
        seen.append(image)
        return image, "✅ ADetailer pass complete."

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail), True)
    callback(None, str(tmp_path), False, True, "face.pt", "", "", False, 0.3, "face.pt")

    assert [image.mode for image in seen] == ["RGBA"]
    assert seen[0].getpixel((0, 0)) == (117, 117, 117, 255)
    assert seen[0].getpixel((7, 0))[3] == 0


def test_wired_same_folder_counts_files_skipped_as_earlier_results(
    host, monkeypatch, tmp_path
):
    # In same-folder mode a file named like an earlier result (name-ad or
    # name-ad-<n>, in any case) is skipped, but the status did not count it,
    # and a folder of only such files reported "No images found".
    for name in ("banner-ad-1.png", "summer-AD.jpg"):
        Image.new("RGB", (8, 8), "white").save(tmp_path / name)
    calls = []

    def detail(image, _args, save, tab=0):
        calls.append(save)
        return image, "✅ ADetailer pass complete."

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    tab = ("face.pt", "", "", False, 0.3, "face.pt")
    _gallery, status = callback(None, str(tmp_path), True, True, *tab)
    assert calls == []
    assert status.startswith("ℹ️ No images to detail: the 2 image(s)")
    assert "<" not in status  # shown as Markdown

    Image.new("RGB", (8, 8), "white").save(tmp_path / "photo.png")
    _gallery, status = callback(None, str(tmp_path), True, True, *tab)
    assert calls == [False]
    assert status.startswith("✅ Batch done — 1 image(s): 1 detailed")
    assert status.endswith(", 2 skipped as earlier results (name ending in -ad, -ad-1, -ad-2…).")
    assert sorted(f.name for f in tmp_path.iterdir()) == [
        "banner-ad-1.png", "photo-ad.png", "photo.png", "summer-AD.jpg",
    ]

    # Without the option every image is detailed and nothing is skipped.
    calls.clear()
    _gallery, status = callback(None, str(tmp_path), False, True, *tab)
    assert calls == [True] * 4
    assert status.startswith("✅ Batch done — 4 image(s): 4 detailed")
    assert "skipped" not in status


@pytest.mark.parametrize("same_folder", [False, True])
@pytest.mark.parametrize("files", [1, 3])
def test_wired_folder_cancelled_on_its_last_file_is_headed_interrupted(
    host, monkeypatch, tmp_path, same_folder, files
):
    # The loop checks for a stop only before each file, so a cancel during the
    # last (or only) file ended the batch as "Batch done".
    for i in range(files):
        Image.new("RGB", (8, 8), "white").save(tmp_path / f"{i}.png")
    calls = []

    def detail(image, _args, save, tab=0):
        calls.append(save)
        if len(calls) < files:
            return image, "ℹ️ Nothing detected — image unchanged."
        host.state.interrupted = True
        return image, "ℹ️ Cancelled — image unchanged."

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    _gallery, status = callback(
        None, str(tmp_path), same_folder, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert len(calls) == files
    assert status.startswith(f"⏹️ Batch interrupted — {files}/{files} image(s)")
    assert "1 cancelled" in status


def test_wired_folder_interrupted_count_includes_failed_files(
    host, monkeypatch, tmp_path
):
    # The "done/total" figure of an interrupted batch left out the files that
    # failed: "0/3" after one failed run.
    for name in ("a.png", "b.png", "c.png"):
        Image.new("RGB", (8, 8), "white").save(tmp_path / name)

    def detail(image, _args, save, tab=0):
        host.state.interrupted = True
        return None, "⚠️ ADetailer run failed: CUDA out of memory."

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    _gallery, status = callback(
        None, str(tmp_path), False, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("⏹️ Batch interrupted — 1/3 image(s)")
    assert "1 failed" in status


def test_wired_folder_with_nothing_to_inpaint_is_still_done(
    host, monkeypatch, tmp_path
):
    # Files left unchanged are a success: with an unreadable file beside
    # them the batch is still "done", not "failed".
    Image.new("RGB", (8, 8), "white").save(tmp_path / "a.png")
    (tmp_path / "b.png").write_bytes(b"not an image")

    def detail(image, _args, save, tab=0):
        return image, "ℹ️ Nothing detected — image unchanged."

    script = SimpleNamespace(run_detailer_on_image=detail)
    callback = _wired_apply(monkeypatch, script)
    _gallery, status = callback(
        None, str(tmp_path), False, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done")
    assert "1 left unchanged" in status
    assert "1 skipped (unreadable)" in status


def test_wired_folder_keeps_the_transparency_of_a_cut_out(host, monkeypatch, tmp_path):
    # A folder run opened every file as RGB, which drops the alpha channel: the
    # transparent parts reached the pass black, or in the colour stored under
    # them, and the pass could not fill them like the WebUI's img2img.
    cutout = Image.new("RGBA", (8, 8), (10, 200, 10, 0))
    cutout.paste((200, 30, 30, 255), (2, 2, 6, 6))
    cutout.save(tmp_path / "a.png")
    palette = Image.new("P", (8, 8), 0)
    palette.putpalette([10, 200, 10, 200, 30, 30] + [0] * 762)
    palette.paste(1, (2, 2, 6, 6))
    palette.save(tmp_path / "b.png", transparency=0)
    Image.new("LA", (8, 8), (40, 0)).save(tmp_path / "c.png")
    Image.new("RGB", (8, 8), (10, 20, 30)).save(tmp_path / "d.png")
    Image.new("RGB", (8, 8), (10, 20, 30)).save(tmp_path / "e.jpg")
    seen = []

    def detail(image, _args, save, tab=0):
        seen.append((image.mode, image.getpixel((0, 0))))
        return image, "✅ ADetailer pass complete."

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    _gallery, status = callback(
        None, str(tmp_path), False, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done — 5 image(s): 5 detailed")
    assert seen[:4] == [
        ("RGBA", (10, 200, 10, 0)),
        ("RGBA", (10, 200, 10, 0)),
        ("RGBA", (40, 40, 40, 0)),
        # Without transparency: RGB, as before.
        ("RGB", (10, 20, 30)),
    ]
    assert seen[4][0] == "RGB"


def _transparent_result(image):
    """What the pass gives with Settings > ADetailer "...keep the
    transparency of the picture" on: an RGBA result for a cut-out."""
    result = Image.new("RGBA", image.size, (0, 0, 255, 0))
    result.paste((0, 0, 255, 255), (2, 2, 6, 6))
    return result


def test_wired_same_folder_copy_keeps_the_transparency_its_format_can_hold(
    host, monkeypatch, tmp_path, capsys
):
    # The copy saved beside each source keeps the source's file format: a
    # PNG, WebP or TIFF holds the transparency of the result; a picture with
    # transparency named .jpg (a PNG inside) is written filled as
    # with the option off, instead of failing, and the folder says once how
    # many were saved without it.
    cutout = _transparent_result(Image.new("RGB", (8, 8)))
    for name in ("a.png", "b.webp", "c.tif"):
        cutout.save(tmp_path / name)
    cutout.save(tmp_path / "d.jpg", format="PNG")
    Image.new("RGB", (8, 8), (10, 20, 30)).save(tmp_path / "f.jpg")

    def detail(image, _args, save, tab=0):
        if image.mode == "RGBA":
            return _transparent_result(image), "✅ ADetailer pass complete."
        return image.copy(), "✅ ADetailer pass complete."

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    _gallery, status = callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done — 5 image(s): 5 detailed")
    assert ", 1 saved without their transparency (their file format has none)" in status
    for name, mode in (
        ("a-ad.png", "RGBA"), ("b-ad.webp", "RGBA"), ("c-ad.tif", "RGBA"),
        ("d-ad.jpg", "RGB"), ("f-ad.jpg", "RGB"),
    ):
        with Image.open(tmp_path / name) as result:
            assert result.mode == mode, name
            if mode == "RGBA":
                assert result.getpixel((0, 0))[3] == 0
                assert result.getpixel((3, 3)) == (0, 0, 255, 255)
    err = capsys.readouterr().err
    assert err.count("without their transparency") == 1
    assert "1 image(s) of the folder" in err


def test_wired_same_folder_copy_without_transparency_is_filled_like_the_webui(
    host, monkeypatch, tmp_path
):
    # The result of a picture with see-through pixels carries their own
    # colours under the alpha. A copy in a file format without transparency
    # is filled with the WebUI's img2img background colour, as img2img fills
    # a picture, instead of dropping the alpha: a soft shadow stays a soft
    # grey, not a black patch. Without the WebUI's filling: as before.
    def flatten(img, bgcolor):
        # The WebUI's images.flatten (AUTOMATIC1111 and Forge Neo).
        if img.mode == "RGBA":
            background = Image.new("RGBA", img.size, bgcolor)
            background.paste(img, mask=img)
            img = background
        return img.convert("RGB")

    result = Image.new("RGBA", (8, 8), (255, 255, 255, 0))
    result.paste((0, 0, 0, 128), (2, 2, 6, 6))
    result.save(tmp_path / "a.jpg", format="PNG")

    def detail(_image, _args, save, tab=0):
        return result.copy(), "✅ ADetailer pass complete."

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    colours = []
    for filled in (True, False):
        if filled:
            monkeypatch.setattr(sys.modules["modules"], "images", SimpleNamespace(flatten=flatten), raising=False)
            sys.modules["modules"].shared.opts = SimpleNamespace(img2img_background_color="#808080")
        else:
            monkeypatch.delattr(sys.modules["modules"], "images")
        for old in tmp_path.glob("a-ad*"):
            old.unlink()
        _gallery, status = callback(
            None, str(tmp_path), True, False,
            "face.pt", "", "", False, 0.3, "face.pt",
        )
        assert "1 saved without their transparency" in status
        with Image.open(tmp_path / "a-ad.jpg") as copy:
            colours.append(copy.convert("RGB").getpixel((3, 3)))

    shown, before = colours
    assert all(abs(c - 64) <= 3 for c in shown)
    assert all(c <= 3 for c in before)


def test_wired_folder_counts_results_saved_without_transparency_once(
    host, monkeypatch, tmp_path, capsys
):
    # Saved to the ADetailer-Inpaint folder in the WebUI's format: the pass
    # says it of each picture, the folder once, with the count.
    for name in ("a.png", "b.png", "c.png"):
        Image.new("RGB", (8, 8), (10, 20, 30)).save(tmp_path / name)
    answers = iter([
        "✅ ADetailer pass complete. Saved to the 'ADetailer-Inpaint' folder. "
        "The saved file has no transparency: the WebUI writes 'jpg' files without it.",
        "✅ ADetailer pass complete. Saved to the 'ADetailer-Inpaint' folder.",
        "✅ ADetailer pass complete. Saved to the 'ADetailer-Inpaint' folder. "
        "The saved file has no transparency: the WebUI writes 'jpg' files without it.",
    ])

    def detail(image, _args, save, tab=0):
        return image, next(answers)

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    _gallery, status = callback(
        None, str(tmp_path), False, True,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status == (
        "✅ Batch done — 3 image(s): 3 detailed and saved to the "
        "'ADetailer-Inpaint' folder, 2 saved without their transparency "
        "(their file format has none)."
    )
    err = capsys.readouterr().err
    assert err.count("without their transparency") == 1
    assert "2 image(s) of the folder" in err


def test_run_on_an_image_input_keeps_transparency():
    # Gradio's default image_mode, "RGB", dropped a dropped cut-out's alpha
    # channel before the pass could fill it. The Detection preview fills it
    # with the same colour, so that its numbers are the ones of the run.
    tree = ast.parse(_UI_PATH.read_text(encoding="utf-8"))
    modes = {}
    for node in ast.walk(tree):
        target = node.targets[0] if isinstance(node, ast.Assign) else None
        if (
            isinstance(target, ast.Attribute)
            and target.attr in ("ad_apply_input", "ad_preview_input")
            and isinstance(node.value, ast.Call)
        ):
            keywords = {k.arg: k.value for k in node.value.keywords}
            modes[target.attr] = tuple(
                ast.literal_eval(keywords[k]) if k in keywords else None
                for k in ("type", "image_mode")
            )
    assert modes == {"ad_apply_input": ("pil", "RGBA"), "ad_preview_input": ("pil", "RGBA")}


@pytest.mark.parametrize("combine", [False, True])
@pytest.mark.parametrize("fill", ["host", "no flatten", "no modules"])
def test_the_preview_sees_a_cut_out_as_the_run_does(host, monkeypatch, combine, fill):
    # The colours left under the see-through part of a PNG: the preview found
    # a face there that "Run ADetailer on an image", which fills them with the
    # img2img background colour, does not, and the numbers no longer matched.
    def flatten(img, colour):  # as both hosts write it
        filled = Image.new("RGB", img.size, colour)
        filled.paste(img, mask=img)
        return filled

    modules = ModuleType("modules")
    modules.images = SimpleNamespace(flatten=flatten)
    modules.shared = SimpleNamespace(opts=SimpleNamespace(img2img_background_color="#ff0000"))
    if fill == "no flatten":
        del modules.images.flatten
    if fill == "no modules":
        del modules.images, modules.shared
    monkeypatch.setitem(sys.modules, "modules", modules)
    seen = []

    def predict(_path, image=None, **_kwargs):
        seen.append(image)
        return SimpleNamespace(bboxes=[], confidences=[], masks=[], preview=None)

    callback = _wired_preview(monkeypatch, predict)
    detectors = ("face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt")
    cut_out = Image.new("RGBA", (8, 8), (10, 20, 30, 0))
    cut_out.putpixel((0, 0), (1, 2, 3, 255))
    plain = Image.new("RGB", (8, 8), (10, 20, 30))
    for image in (cut_out, plain.convert("RGBA"), plain):
        callback(image, combine, *detectors)

    per_run = 2 if combine else 1
    assert len(seen) == 3 * per_run
    assert {image.mode for image in seen} == {"RGB"}
    for image in seen[:per_run]:
        # Without the host's function, the colours of the file as before.
        assert image.getpixel((4, 4)) == ((255, 0, 0) if fill == "host" else (10, 20, 30))
        assert image.getpixel((0, 0)) == (1, 2, 3)
    assert {image.tobytes() for image in seen[per_run:]} == {plain.tobytes()}
    # The picture itself goes on to the run with its transparency.
    assert cut_out.mode == "RGBA"


def test_a_run_gets_the_cut_out_with_its_transparency(host, monkeypatch):
    # Filled only for the preview: the setting that keeps the transparency
    # needs the picture as it is.
    got = []

    def detail(image, _args, save, tab=0):
        got.append(image)
        return image, "✅ ADetailer pass complete."

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    cut_out = Image.new("RGBA", (8, 8), (10, 20, 30, 0))
    callback(cut_out, "", False, False, "face.pt", "", "", False, 0.3, "face.pt")
    assert [(image.mode, image.tobytes()) for image in got] == [("RGBA", cut_out.tobytes())]


# An ICC header names its colour space at bytes 16 to 19; Pillow stores the
# profile as it is, so no colour management is needed to write one.
def _icc(space):
    return bytes(16) + space + bytes(108)


@pytest.mark.parametrize("ext", [".jpg", ".png", ".webp", ".tif"])
def test_wired_same_folder_copy_keeps_the_colour_profile(
    host, monkeypatch, tmp_path, ext
):
    # The copy saved beside the source had no colour profile: a wide-gamut
    # photo (Display P3, Adobe RGB) then looked duller than its original in a
    # colour-managed viewer.
    Image.new("RGB", (8, 8), "red").save(tmp_path / f"a{ext}", icc_profile=_icc(b"RGB "))
    Image.new("RGB", (8, 8), "red").save(tmp_path / f"b{ext}")

    def detail(image, _args, save, tab=0):
        # Like the host's pass: a new image, without the source's info.
        return (
            Image.frombytes(image.mode, image.size, image.tobytes()),
            "✅ ADetailer pass complete.",
        )

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    _gallery, status = callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done — 2 image(s): 2 detailed")
    with Image.open(tmp_path / f"a-ad{ext}") as result:
        assert result.info.get("icc_profile") == _icc(b"RGB ")
    # A source without a profile gives a copy without one, as before.
    with Image.open(tmp_path / f"b-ad{ext}") as result:
        assert not result.info.get("icc_profile")


def _webp_bitstream(data):
    """The fourcc of a WebP file's image chunk: b"VP8L" (lossless) or b"VP8 "."""
    pos = 12
    while pos + 8 <= len(data):
        fourcc, size = data[pos : pos + 4], int.from_bytes(data[pos + 4 : pos + 8], "little")
        if fourcc in (b"VP8 ", b"VP8L"):
            return fourcc
        pos += 8 + size + (size & 1)
    return None


@pytest.mark.parametrize(
    ("mode", "icc", "lossless"),
    [
        ("RGB", None, True),
        ("RGB", _icc(b"RGB "), True),  # extended file: VP8X and ICCP first
        ("RGBA", None, True),
        ("RGB", None, False),
    ],
    ids=["lossless", "lossless-profile", "lossless-alpha", "lossy"],
)
def test_wired_same_folder_webp_copy_keeps_a_lossless_source_lossless(
    host, monkeypatch, tmp_path, mode, icc, lossless
):
    # Pillow writes WebP lossy at quality 80 unless told otherwise: the copy of
    # a lossless WebP saved beside it lost detail all over the image, not only
    # in the detailed regions.
    import random

    rng = random.Random(0)
    noise = bytes(rng.randrange(1, 256) for _ in range(16 * 16 * len(mode)))
    extra = {"icc_profile": icc} if icc else {}
    Image.frombytes(mode, (16, 16), noise).save(
        tmp_path / "a.webp", lossless=lossless, **extra
    )
    assert _webp_bitstream((tmp_path / "a.webp").read_bytes()) == (
        b"VP8L" if lossless else b"VP8 "
    )
    with Image.open(tmp_path / "a.webp") as source:
        pixels = source.convert(mode).tobytes()

    def detail(image, _args, save, tab=0):
        return (
            Image.frombytes(image.mode, image.size, image.tobytes()),
            "✅ ADetailer pass complete.",
        )

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    _gallery, status = callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done — 1 image(s): 1 detailed")
    data = (tmp_path / "a-ad.webp").read_bytes()
    # A lossy source stays lossy, so its copy does not grow several times.
    assert _webp_bitstream(data) == (b"VP8L" if lossless else b"VP8 ")
    with Image.open(tmp_path / "a-ad.webp") as result:
        assert (result.info.get("icc_profile") or None) == icc
        if lossless:
            assert result.convert(mode).tobytes() == pixels
    if not lossless:
        # At the JPEG copy's quality (95), not Pillow's default 80.
        default = io.BytesIO()
        Image.frombytes(mode, (16, 16), pixels).save(default, "WEBP")
        assert len(data) > len(default.getvalue())


@pytest.mark.parametrize(("mode", "space"), [("L", b"GRAY"), ("CMYK", b"CMYK")])
def test_wired_same_folder_copy_leaves_out_a_profile_for_other_colours(
    host, monkeypatch, tmp_path, mode, space
):
    # The copy is always RGB: a grey or CMYK profile would not fit it.
    Image.new(mode, (8, 8)).save(tmp_path / "a.jpg", icc_profile=_icc(space))

    def detail(image, _args, save, tab=0):
        return (
            Image.frombytes(image.mode, image.size, image.tobytes()),
            "✅ ADetailer pass complete.",
        )

    callback = _wired_apply(monkeypatch, SimpleNamespace(run_detailer_on_image=detail))
    callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    with Image.open(tmp_path / "a-ad.jpg") as result:
        assert result.mode == "RGB"
        assert not result.info.get("icc_profile")


def _load_chip_spot():
    tree = ast.parse(_UI_PATH.read_text(encoding="utf-8"))
    body = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_chip_spot"
    ]
    namespace = {}
    module = ast.Module(body=body, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(_UI_PATH), "exec"), namespace)
    return namespace["_chip_spot"]


def _overlap(a, b):
    """Whether two [x0, y0, x1, y1] rectangles share some area."""
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def test_a_chip_keeps_its_spot_when_it_is_free():
    chip_spot = _load_chip_spot()
    taken = [[0, 0, 50, 20]]

    assert chip_spot((102, 102), (100, 100, 300, 300), (80, 30), (512, 512), taken) == (102, 102)
    assert taken[-1] == [102, 102, 182, 132]
    # A chip that only touches another one keeps its spot too.
    assert chip_spot((50, 0), (48, 0, 90, 60), (40, 20), (512, 512), taken) == (50, 0)


@pytest.mark.parametrize(
    ("taken", "expected"),
    [
        ([[100, 100, 200, 130]], (100, 70)),  # just above the box
        ([[100, 70, 200, 130]], (102, 268)),  # inside the bottom-left corner
        ([[100, 70, 200, 130], [100, 268, 200, 300]], (100, 302)),  # just below
        ([[100, 0, 200, 512]], (218, 102)),  # inside the top-right corner
    ],
)
def test_a_chip_moves_off_an_earlier_chip(taken, expected):
    chip_spot = _load_chip_spot()
    spot = chip_spot((102, 102), (100, 100, 300, 300), (80, 30), (512, 512), taken)

    assert spot == expected
    assert not any(_overlap(taken[-1], r) for r in taken[:-1])


def test_a_chip_slides_past_the_chip_in_its_way():
    chip_spot = _load_chip_spot()
    taken = [
        [100, 100, 300, 300],  # every corner inside the box
        [90, 60, 170, 100], [260, 60, 330, 100],  # both ends above it
        [0, 300, 512, 340],  # below it
        [0, 100, 100, 512], [300, 100, 512, 300],  # beside it
    ]

    spot = chip_spot((102, 102), (100, 100, 300, 300), (80, 30), (512, 512), taken)

    assert spot == (171, 70)  # above the box, just past the first chip


def test_a_chip_stays_inside_the_image():
    chip_spot = _load_chip_spot()

    # Cut by the right and bottom edges: moved inside.
    assert chip_spot((482, 502), (480, 500, 512, 512), (80, 30), (512, 512), []) == (432, 482)
    # The combined preview's spot above a box at the top edge.
    assert chip_spot((0, -20), (0, 10, 50, 50), (80, 30), (512, 512), []) == (0, 0)
    # A chip larger than the image still starts inside it.
    for taken in ([], [[0, 0, 40, 40]]):
        x, y = chip_spot((7, 7), (5, 5, 15, 15), (60, 22), (20, 20), taken)
        assert 0 <= x < 20
        assert 0 <= y < 20


def test_a_chip_larger_than_the_image_starts_at_its_edge():
    # A chip wider than the image started wherever its box was, up to the last
    # pixel of the row, so on a narrow picture its number could be the only
    # part left, or nothing: it starts at the left edge, where the number is.
    chip_spot = _load_chip_spot()
    box = (309, 1024, 460, 1228)
    for taken in ([], [[0, 0, 40, 40]], [[0, 1000, 512, 1100]]):
        assert chip_spot((311, 1026), box, (517, 54), (512, 2048), taken)[0] == 0
    # Taller than the image: at its top edge.
    assert chip_spot((7, 7), (5, 5, 15, 15), (10, 60), (40, 20), []) == (7, 0)
    # A chip that fits is moved left only as far as it takes.
    assert chip_spot((311, 1026), box, (512, 54), (512, 2048), []) == (0, 1026)
    assert chip_spot((311, 1026), box, (300, 54), (512, 2048), []) == (212, 1026)
    assert chip_spot((111, 1026), box, (300, 54), (512, 2048), []) == (111, 1026)


def test_a_chip_with_no_free_spot_covers_the_least():
    chip_spot = _load_chip_spot()
    taken = [[0, 0, 512, 512]]
    spot = chip_spot((102, 102), (100, 100, 300, 300), (80, 30), (512, 512), taken)

    assert spot == (102, 102)  # every spot covers the same: the usual one
    taken = [[0, 0, 512, 260], [0, 300, 512, 512]]  # a free band at y 260-300
    chip_spot((102, 102), (100, 100, 300, 300), (80, 30), (512, 512), taken)
    assert taken[-1] == [102, 268, 182, 298]


def _chip_spot_every_chip(first, box, size, image_size, taken):
    """The same search as _chip_spot, against every chip drawn so far."""
    w, h = size
    img_w, img_h = image_size
    x1, y1, x2, y2 = box
    spots = [
        first,
        (x1, y1 - h), (x1 + 2, y1 + 2), (x1 + 2, y2 - h - 2), (x1, y2 + 2),
        (x2 - w - 2, y1 + 2), (x2 - w, y1 - h), (x2 - w, y2 + 2),
        (x1 - w - 2, y1), (x2 + 2, y1),
    ]
    for y in (y1 - h, y2 + 2):
        for r in taken:
            if r[1] < y + h and y < r[3]:
                spots += [(x, y) for x in (r[2] + 1, r[0] - w - 1) if x1 - w < x < x2]
    best = None
    for sx, sy in spots:
        x = max(0, min(sx, img_w - w))
        y = max(0, min(sy, img_h - h))
        cover = sum(
            max(0, min(x + w, r[2]) - max(x, r[0])) * max(0, min(y + h, r[3]) - max(y, r[1]))
            for r in taken
        )
        if best is None or cover < best[0]:
            best = (cover, x, y)
        if not cover:
            break
    taken.append([best[1], best[2], best[1] + w, best[2] + h])
    return best[1], best[2]


def test_a_chip_spot_is_the_one_a_search_of_every_chip_gives():
    # Only the chips near the box are compared, to keep a preview with
    # hundreds of boxes quick; with up to 41 chips the spots stay the same.
    import random

    chip_spot = _load_chip_spot()
    rng = random.Random(7)
    moved = 0
    for _layout in range(100):
        image_size = (rng.choice([40, 256, 512]), rng.choice([40, 256, 768]))
        crowd = rng.random() < 0.4  # boxes around one spot, else anywhere
        taken, every = [], []
        for _box in range(rng.randint(1, 41)):
            if crowd:
                x1, y1 = 120 + rng.randint(-50, 50), 120 + rng.randint(-50, 50)
            else:
                x1 = rng.randint(-10, image_size[0])
                y1 = rng.randint(-10, image_size[1])
            box = (x1, y1, x1 + rng.randint(0, 200), y1 + rng.randint(0, 200))
            size = (rng.randint(10, 160), rng.randint(10, 40))
            first = rng.choice([(x1 + 2, y1 + 2), (x1, y1 - size[1])])
            spot = chip_spot(first, box, size, image_size, taken)
            assert spot == _chip_spot_every_chip(first, box, size, image_size, every)
            # With no chip drawn, the usual spot moved inside the image.
            moved += spot != _chip_spot_every_chip(first, box, size, image_size, [])
    assert moved > 1000  # premise: many chips moved off another one


def test_a_chip_among_too_many_keeps_its_usual_spot():
    # With more than 40 chips near its box (hundreds of boxes, as at a
    # confidence near 0) a chip is not moved: the search would take seconds.
    chip_spot = _load_chip_spot()
    box, size, image_size = (100, 100, 300, 300), (80, 30), (512, 512)
    on_the_usual_spot = [100, 100, 200, 130]

    taken = [on_the_usual_spot] * 40
    assert chip_spot((102, 102), box, size, image_size, taken) == (100, 70)
    taken = [on_the_usual_spot] * 41
    assert chip_spot((102, 102), box, size, image_size, taken) == (102, 102)
    assert taken[-1] == [102, 102, 182, 132]
    # Chips far from the box do not count.
    taken = [[400, 450, 480, 480]] * 100 + [on_the_usual_spot]
    assert chip_spot((102, 102), box, size, image_size, taken) == (100, 70)
    # A chip that keeps its usual spot is still moved inside the image.
    taken = [[0, 0, 80, 30]] * 41
    assert chip_spot((-5, -9), (0, 0, 60, 60), size, image_size, taken) == (0, 0)


def test_hundreds_of_chips_are_placed_quickly():
    # At a confidence of 0 a detector finds up to 300 boxes, here around one
    # face, and "Combine all tabs" with two tabs on the same detector draws
    # each of them twice: placing the 600 labels took about 15 seconds.
    import random
    import time

    chip_spot = _load_chip_spot()
    rng = random.Random(3)
    boxes = []
    for _ in range(300):
        x1, y1 = 390 + rng.randint(-40, 40), 490 + rng.randint(-40, 40)
        side = 220 + rng.randint(-40, 40)
        boxes.append((x1, y1, x1 + side, y1 + side * 6 // 5))
    for layout in (boxes, [(400, 500, 620, 760)] * 300):
        taken = []
        start = time.perf_counter()
        for _tab in range(2):
            for x1, y1, x2, y2 in layout:
                spot = chip_spot((x1, y1 - 33), (x1, y1, x2, y2), (280, 33), (1024, 1536), taken)
                assert 0 <= spot[0] <= 1024 - 280
                assert 0 <= spot[1] <= 1536 - 33
        assert time.perf_counter() - start < 1
        assert len(taken) == 600


def _chip_rects(monkeypatch, draw, *args):
    """The filled rectangles (the chips) that ``draw(*args)`` paints."""
    from PIL import ImageDraw

    rects = []
    rectangle = ImageDraw.ImageDraw.rectangle

    def record(self, xy, *a, **kw):
        if kw.get("fill") is not None:
            rects.append(list(xy))
        return rectangle(self, xy, *a, **kw)

    monkeypatch.setattr(ImageDraw.ImageDraw, "rectangle", record)
    draw(*args)
    return rects


@pytest.mark.parametrize("small_font", [False, True])
@pytest.mark.parametrize("names", [["eyes", "mouth", "nose", "eyebrows", "face"], None])
def test_detection_number_chips_do_not_cover_each_other(monkeypatch, names, small_font):
    # The five boxes of mediapipe_face_features: "#4 eyebrows" and "#3 nose"
    # were drawn over the "#1 eyes" chip, hiding its class name.
    if small_font:
        # No TrueType font found, as on macOS with Pillow < 10.1: the small
        # Latin-1 bitmap font.
        from PIL import ImageFont

        bitmap = getattr(ImageFont, "load_default_imagefont", ImageFont.load_default)()

        def no_truetype(*_args, **_kwargs):
            raise OSError("cannot open resource")

        # No `size` argument, as on Pillow < 10.1.
        monkeypatch.setattr(ImageFont, "truetype", no_truetype)
        monkeypatch.setattr(ImageFont, "load_default", lambda: bitmap)
    draw_numbers = _load_draw_detection_numbers()
    # The eyebrows box starts 10 pixels above the eyes box, so at their usual
    # spots chip #4 covers chip #1 with any font.
    face = [
        [400, 520, 620, 560], [456, 660, 568, 700], [480, 524, 544, 628],
        [392, 510, 628, 524], [360, 400, 660, 780],
    ]
    image = Image.new("RGB", (1024, 1024), "gray")
    rects = _chip_rects(monkeypatch, draw_numbers, image, face, names)
    usual = [
        [b[0] + 2, b[1] + 2, b[0] + 2 + r[2] - r[0], b[1] + 2 + r[3] - r[1]]
        for b, r in zip(face, rects)
    ]

    assert len(rects) == 5
    # Premise: at their usual spots the chips cover each other.
    assert any(_overlap(usual[a], usual[b]) for a in range(5) for b in range(a))
    assert rects[0] == usual[0]  # the first chip keeps its spot
    assert not any(
        _overlap(rects[a], rects[b]) for a in range(5) for b in range(a)
    )


def test_detection_number_chips_far_apart_keep_their_spots(monkeypatch):
    draw_numbers = _load_draw_detection_numbers()
    image = Image.new("RGB", (512, 512), "gray")
    boxes = [[10, 10, 200, 200], [300, 300, 500, 500]]
    rects = _chip_rects(monkeypatch, draw_numbers, image, boxes, ["face", "hand"])

    assert [r[:2] for r in rects] == [[12, 12], [302, 302]]


def test_combined_preview_labels_do_not_cover_each_other(host, monkeypatch):
    # Two tabs that find the same face drew their labels on the same spot.
    def predict(_path, **_kwargs):
        return SimpleNamespace(
            bboxes=[[40, 60, 120, 140]], confidences=[0.9], masks=[],
            preview=None, class_names=["face"],
        )

    callback = _wired_preview(monkeypatch, predict)
    rects = _chip_rects(
        monkeypatch, callback, Image.new("RGB", (256, 256), "white"), True,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    assert len(rects) == 2
    # The first label stays where it was: on the box's left edge, just above it.
    assert (rects[0][0], rects[0][3]) == (40, 60)
    assert not _overlap(rects[0], rects[1])


def _bitmap_font_only(monkeypatch):
    """No TrueType font found, as on macOS with Pillow < 10.1: the small
    Latin-1 bitmap font."""
    from PIL import ImageFont

    bitmap = getattr(ImageFont, "load_default_imagefont", ImageFont.load_default)()

    def no_truetype(*_args, **_kwargs):
        raise OSError("cannot open resource")

    # No `size` argument, as on Pillow < 10.1.
    monkeypatch.setattr(ImageFont, "truetype", no_truetype)
    monkeypatch.setattr(ImageFont, "load_default", lambda: bitmap)


def _chips_with_labels(monkeypatch, draw, *args):
    """The chips ``draw(*args)`` paints, each with its text and font."""
    from PIL import ImageDraw

    texts = []
    text = ImageDraw.ImageDraw.text

    def record(self, xy, label, *a, **kw):
        texts.append((label, kw.get("font")))
        return text(self, xy, label, *a, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(ImageDraw.ImageDraw, "text", record)
        rects = _chip_rects(patch, draw, *args)
    assert len(rects) == len(texts)
    return [(rect, label, font) for rect, (label, font) in zip(rects, texts)]


def _chip_width(label, font):
    from PIL import ImageDraw

    box = ImageDraw.Draw(Image.new("RGB", (8, 8))).textbbox((0, 0), label, font=font)
    return box[2] - box[0] + 8


def _first_that_fits(labels, font, width):
    """(label, its place in ``labels``): the first one whose chip is no wider
    than ``width``, the last one when none is."""
    for place, label in enumerate(labels):
        if _chip_width(label, font) <= width:
            return label, place
    return labels[-1], len(labels) - 1


_NARROW_SIZES = [
    (1024, 1024),  # wide enough for the whole label
    (512, 2048), (384, 2304), (256, 2048), (160, 512), (128, 128), (96, 96), (80, 80),
]


@pytest.mark.parametrize("small_font", [False, True])
@pytest.mark.parametrize("name", ["left_eyebrow", "a person holding an umbrella"])
def test_a_detection_number_chip_wider_than_the_picture_is_shortened(
    monkeypatch, name, small_font
):
    # The font follows the picture's height, so on a narrow, tall picture
    # (512x2048) a chip with a long class name was wider than the picture: it
    # started at its box and ran past the right edge, and the share of the
    # picture at its end could not be read. The name is cut, then left out,
    # until the chip fits; the number and the share stay.
    from adetailer.mask import bbox_ratio_label

    if small_font:
        _bitmap_font_only(monkeypatch)
    draw_numbers = _load_draw_detection_numbers()
    kinds = set()
    for width, height in _NARROW_SIZES:
        box = [width * 0.6, height * 0.5, width * 0.9, height * 0.6]
        share = bbox_ratio_label(box, (width, height))
        image = Image.new("RGB", (width, height), "gray")
        ((chip, label, font),) = _chips_with_labels(
            monkeypatch, draw_numbers, image, [box], [name]
        )
        choices = [f"#1 {name} {share}"]
        choices += [
            f"#1 {name[:cut].rstrip()}... {share}" for cut in range(len(name) - 1, 0, -1)
        ]
        choices += [f"#1 {share}"]
        expected, place = _first_that_fits(choices, font, width)

        assert share.endswith("%")
        assert label == expected, (width, height)
        assert chip[2] - chip[0] == _chip_width(label, font)
        if _chip_width(label, font) <= width:
            # Whole inside the picture.
            assert 0 <= chip[0] and chip[2] <= width, (width, height)
        else:
            # Too narrow even for the number and the share: from the left edge.
            assert chip[0] == 0
        assert 0 <= chip[1] and chip[3] <= height
        kinds.add("whole" if place == 0 else "no name" if expected == choices[-1] else "cut")
    # Premise: some pictures take the whole label, some a cut name.
    assert {"whole", "cut"} <= kinds


@pytest.mark.parametrize("small_font", [False, True])
def test_a_combined_preview_label_wider_than_the_picture_is_shortened(
    host, monkeypatch, small_font
):
    # The same with "Combine all tabs": the class name is cut, then left out,
    # then the confidence; the detection number, the tab and the share stay.
    from adetailer.mask import bbox_ratio_label

    if small_font:
        _bitmap_font_only(monkeypatch)
    name = "left_eyebrow"
    kinds = set()
    for width, height in _NARROW_SIZES:
        box = [width * 0.6, height * 0.5, width * 0.9, height * 0.6]
        share = bbox_ratio_label(box, (width, height))

        def predict(_path, box=box, **_kwargs):
            return SimpleNamespace(
                bboxes=[box], confidences=[0.9], masks=[], preview=None,
                class_names=[name],
            )

        callback = _wired_preview(monkeypatch, predict)
        chips = _chips_with_labels(
            monkeypatch, callback, Image.new("RGB", (width, height), "white"), True,
            "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
        )

        assert len(chips) == 2
        for tab, (chip, label, font) in enumerate(chips, 1):
            choices = [f"#1 {tab}:{name} 0.90 {share}"]
            choices += [
                f"#1 {tab}:{name[:cut]}... 0.90 {share}"
                for cut in range(len(name) - 1, 0, -1)
            ]
            choices += [f"#1 {tab} 0.90 {share}", f"#1 {tab} {share}"]
            expected, place = _first_that_fits(choices, font, width)

            assert label == expected, (width, height)
            if _chip_width(label, font) <= width:
                assert 0 <= chip[0] and chip[2] <= width, (width, height)
            else:
                assert chip[0] == 0
            kinds.add(
                "whole" if place == 0
                else "no confidence" if expected == choices[-1]
                else "no name" if expected == choices[-2]
                else "cut"
            )
    # Premise: the whole label, a cut name and a label without confidence.
    assert {"whole", "cut", "no confidence"} <= kinds


def test_a_combined_preview_label_of_a_class_without_a_name_is_shortened(
    host, monkeypatch
):
    # A class whose name is "" on a picture narrower than its label: the
    # search for the letters of the name that fit had no end, and the preview
    # never came back. The label goes without the name, then without the
    # confidence, as for any other class.
    import threading

    from adetailer.mask import bbox_ratio_label

    width, height = 80, 600
    box = [10, 100, 60, 300]
    share = bbox_ratio_label(box, (width, height))

    def predict(_path, **_kwargs):
        return SimpleNamespace(
            bboxes=[box], confidences=[0.9], masks=[], preview=None, class_names=[""]
        )

    callback = _wired_preview(monkeypatch, predict)
    found = []

    def run():
        found.extend(
            _chips_with_labels(
                monkeypatch, callback, Image.new("RGB", (width, height), "white"),
                True, "face.pt", "", "", False, 0.3, "None", "", "", False, 0.3,
                "face.pt",
            )
        )

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(30)

    assert not worker.is_alive(), "the preview never came back"
    ((chip, label, font),) = found
    choices = [f"#1 1: 0.90 {share}", f"#1 1 0.90 {share}", f"#1 1 {share}"]
    expected, place = _first_that_fits(choices, font, width)
    # Premise: the whole label is wider than the picture.
    assert place > 0
    assert label == expected


def _chips_and_texts(monkeypatch, draw, *args):
    """What ``draw(*args)`` returns, its label chips and, for the text of each,
    the box it covers as its own font measures it where it is drawn, with the
    font's offset at (0, 0) and whether it is a TrueType (FreeType) font."""
    from PIL import ImageDraw, ImageFont

    texts = []
    text = ImageDraw.ImageDraw.text

    def record(self, xy, label, *a, **kw):
        font = kw.get("font")
        texts.append((
            list(self.textbbox(xy, label, font=font)),
            self.textbbox((0, 0), label, font=font)[:2],
            isinstance(font, ImageFont.FreeTypeFont),
        ))
        return text(self, xy, label, *a, **kw)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    result = []
    rects = _chip_rects(monkeypatch, lambda *a: result.append(draw(*a)), *args)
    return result[0], rects, texts


def _text_inside(text_box, chip):
    """Whether a text box (its right and bottom ends excluded) lies inside a
    chip (its right and bottom ends painted too) with a pixel to spare."""
    left, top, right, bottom = text_box
    x0, y0, x1, y1 = chip
    return x0 <= left and y0 <= top and right <= x1 and bottom <= y1


@pytest.mark.parametrize("height", [256, 2048, 4096])
def test_detection_number_text_sits_inside_its_chip(monkeypatch, height):
    # The text was drawn 4 and 3 pixels from the chip's corner, but a font
    # draws its letters lower than the point it is given, by its top offset
    # (the top of textbbox), which grows with the font size, and the size
    # grows with the picture's height: the number hung about 6 pixels below
    # its dark chip on a picture 2048 pixels high, and about 16 at 4096.
    draw_numbers = _load_draw_detection_numbers()
    image = Image.new("RGB", (640, height), "gray")
    boxes = [[40, 60, 400, 220], [100, height - 200, 600, height - 20]]

    out, rects, texts = _chips_and_texts(
        monkeypatch, draw_numbers, image, boxes, ["eyes", "face"]
    )

    assert len(rects) == len(texts) == 2
    for (box, _offset, _truetype), chip in zip(texts, rects):
        assert _text_inside(box, chip), (box, chip)
    # Every pixel outside the chips is the picture's own: no text hangs out.
    restored = out.copy()
    for x0, y0, x1, y1 in rects:
        restored.paste(image.crop((x0, y0, x1 + 1, y1 + 1)), (x0, y0))
    assert restored.tobytes() == image.tobytes()
    if height == 4096:
        # Premise: a TrueType font draws this text well below the point it
        # is given (a bitmap font, used without one, draws it from there).
        assert all(offset[1] > 4 for _box, offset, truetype in texts if truetype)


@pytest.mark.parametrize("height", [256, 2048, 4096])
def test_combined_preview_label_text_sits_inside_its_label(host, monkeypatch, height):
    # The same top offset with "Combine all tabs": the label text hung about
    # 5 pixels below its coloured label on a picture 2048 pixels high.
    def predict(path, **_kwargs):
        face = "face" in path
        box = [40, height // 4, 300, height // 2] if face else [320, height // 2, 600, height - 20]
        return SimpleNamespace(
            bboxes=[box], confidences=[0.9], masks=[], preview=None,
            class_names=["face" if face else "hand"],
        )

    callback = _wired_preview(monkeypatch, predict)
    (image, status, _boxes), rects, texts = _chips_and_texts(
        monkeypatch, callback, Image.new("RGB", (640, height), "white"), True,
        "face.pt", "", "", False, 0.3, "hand.pt", "", "", False, 0.3, "face.pt",
    )

    assert image is not None
    assert status.startswith("✅ 2 detection(s) across 2 tab(s)")
    assert len(rects) == len(texts) == 2
    for (box, _offset, _truetype), chip in zip(texts, rects):
        assert _text_inside(box, chip), (box, chip)
    if height == 4096:
        assert all(offset[1] > 4 for _box, offset, truetype in texts if truetype)


_PARAMETERS = (
    "visage détaillé, 顔\nNegative prompt: blurry\n"
    "Steps: 28, Sampler: DPM++ 2M, CFG scale: 7, Seed: 1, Size: 64x64, "
    "Denoising strength: 0.4, ADetailer model: face_yolov8n.pt, "
    "ADetailer confidence: 0.3, ADetailer version: test"
)


def _detail_with(parameters):
    def detail(image, _args, save, tab=0):
        # Like the host's pass: a new image that carries only the pass's
        # parameters (set by the WebUI with "Write infotext to metadata" on).
        result = Image.frombytes(image.mode, image.size, image.tobytes())
        if parameters is not None:
            result.info["parameters"] = parameters
        return result, "✅ ADetailer pass complete."

    return detail


def _read_parameters(path):
    """The parameters as the WebUI's PNG Info reads them (images.py
    read_info_from_image): the PNG text chunk, or a JPEG / WebP EXIF comment."""
    with Image.open(path) as image:
        info = dict(image.info)
    if "exif" not in info:
        return info.get("parameters")
    import piexif
    import piexif.helper

    comment = piexif.load(info["exif"]).get("Exif", {}).get(
        piexif.ExifIFD.UserComment, b""
    )
    return piexif.helper.UserComment.load(comment) or info.get("parameters")


@pytest.mark.parametrize(
    ("name", "icc"),
    [("a.png", None), ("a.png", _icc(b"RGB ")), ("A.PNG", None)],
    ids=["plain", "profile", "upper-case"],
)
def test_wired_same_folder_png_copy_records_the_results_parameters(
    host, monkeypatch, tmp_path, name, icc
):
    # A copy saved beside its source had no parameters at all: PNG Info and
    # Send to found nothing, unlike the same result saved to ADetailer-Inpaint.
    # An upper-case extension, as some cameras and phones write it, too.
    stem, ext = name.rsplit(".", 1)
    extra = {"icc_profile": icc} if icc else {}
    Image.new("RGB", (8, 8), "red").save(tmp_path / name, **extra)
    source = (tmp_path / name).read_bytes()

    callback = _wired_apply(
        monkeypatch, SimpleNamespace(run_detailer_on_image=_detail_with(_PARAMETERS))
    )
    _gallery, status = callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done — 1 image(s): 1 detailed")
    copy = tmp_path / f"{stem}-ad.{ext}"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([name, copy.name])
    assert _read_parameters(copy) == _PARAMETERS
    with Image.open(copy) as result:
        assert result.info.get("icc_profile") == icc
    assert (tmp_path / name).read_bytes() == source  # never touched


@pytest.mark.parametrize(
    ("ext", "lossless"),
    [
        (".jpg", False), (".jpeg", False), (".JPG", False),
        (".webp", True), (".webp", False),
    ],
    ids=[
        "jpeg", "jpeg-long-extension", "jpeg-upper-case",
        "webp-lossless", "webp-lossy",
    ],
)
def test_wired_same_folder_jpeg_and_webp_copies_record_the_parameters(
    host, monkeypatch, tmp_path, ext, lossless
):
    # As the WebUI writes its own JPEG and WebP: an EXIF comment, read back by
    # PNG Info. The copy keeps its colour profile and lossless WebP stays
    # lossless; the EXIF is a new one, without the source's orientation: a run
    # turns the pixels upright, so a viewer would turn them a second time (the
    # wiring helper leaves the pixels as they are, so lossless ones still match).
    # The same for ".jpeg" and for an upper-case extension, as cameras write it.
    pytest.importorskip("piexif")  # shipped by AUTOMATIC1111 and Forge Neo
    import random

    rng = random.Random(0)
    noise = bytes(rng.randrange(1, 256) for _ in range(16 * 16 * 3))
    kwargs = {"lossless": True} if lossless else {}
    exif = Image.Exif()
    exif[0x0112] = 6  # as a phone stores a portrait photo: shown turned 90 degrees
    Image.frombytes("RGB", (16, 16), noise).save(
        tmp_path / f"a{ext}", icc_profile=_icc(b"RGB "), exif=exif.tobytes(), **kwargs
    )
    with Image.open(tmp_path / f"a{ext}") as original:
        assert original.getexif().get(0x0112) == 6  # an orientation to carry over
    source = (tmp_path / f"a{ext}").read_bytes()

    callback = _wired_apply(
        monkeypatch, SimpleNamespace(run_detailer_on_image=_detail_with(_PARAMETERS))
    )
    _gallery, status = callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done — 1 image(s): 1 detailed")
    copy = tmp_path / f"a-ad{ext}"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([f"a{ext}", copy.name])
    assert _read_parameters(copy) == _PARAMETERS
    with Image.open(copy) as result:
        assert result.info.get("icc_profile") == _icc(b"RGB ")
        assert 0x0112 not in result.getexif()  # no orientation tag
        if lossless:
            assert result.convert("RGB").tobytes() == noise
    if ext == ".webp":
        assert _webp_bitstream(copy.read_bytes()) == (b"VP8L" if lossless else b"VP8 ")
    assert (tmp_path / f"a{ext}").read_bytes() == source


@pytest.mark.parametrize("ext", [".png", ".jpg", ".webp", ".bmp", ".tif"])
def test_wired_same_folder_copy_records_no_parameters_without_them(
    host, monkeypatch, tmp_path, ext
):
    # "Write infotext to metadata" off: the WebUI puts no parameters on the
    # result, and none goes into the copy (BMP and TIFF never get any, as
    # from the WebUI's own writer).
    Image.new("RGB", (8, 8), "red").save(tmp_path / f"a{ext}")
    parameters = _PARAMETERS if ext in {".bmp", ".tif"} else None

    callback = _wired_apply(
        monkeypatch, SimpleNamespace(run_detailer_on_image=_detail_with(parameters))
    )
    _gallery, status = callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done — 1 image(s): 1 detailed")
    with Image.open(tmp_path / f"a-ad{ext}") as result:
        assert "parameters" not in result.info
        assert "exif" not in result.info


def test_wired_same_folder_copy_follows_write_infotext_off(host, monkeypatch, tmp_path):
    # A result that still carries parameters is copied without them when the
    # WebUI's "Write infotext to metadata" setting is off.
    monkeypatch.setattr(
        sys.modules["modules.shared"], "opts",
        SimpleNamespace(enable_pnginfo=False), raising=False,
    )
    Image.new("RGB", (8, 8), "red").save(tmp_path / "a.png")

    callback = _wired_apply(
        monkeypatch, SimpleNamespace(run_detailer_on_image=_detail_with(_PARAMETERS))
    )
    callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    with Image.open(tmp_path / "a-ad.png") as result:
        assert "parameters" not in result.info


@pytest.mark.parametrize("ext", [".jpg", ".webp"])
def test_wired_same_folder_copy_is_kept_when_its_parameters_cannot_be_written(
    host, monkeypatch, tmp_path, capsys, ext
):
    # Without piexif (no known WebUI lacks it) the copy is still saved and
    # counted, as before, and the console says it has no parameters.
    monkeypatch.setitem(sys.modules, "piexif", None)
    Image.new("RGB", (8, 8), "red").save(tmp_path / f"a{ext}")

    callback = _wired_apply(
        monkeypatch, SimpleNamespace(run_detailer_on_image=_detail_with(_PARAMETERS))
    )
    _gallery, status = callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done — 1 image(s): 1 detailed")
    with Image.open(tmp_path / f"a-ad{ext}") as result:
        result.load()
        assert "exif" not in result.info
    assert f"saved a-ad{ext} without its parameters" in capsys.readouterr().out


def test_wired_jpeg_copy_too_long_for_exif_is_kept(host, monkeypatch, tmp_path, capsys):
    # A JPEG's EXIF block holds at most 64 KB (about 32,000 characters of
    # parameters): longer ones are left out, the copy is kept.
    pytest.importorskip("piexif")
    Image.new("RGB", (8, 8), "red").save(tmp_path / "a.jpg")

    callback = _wired_apply(
        monkeypatch,
        SimpleNamespace(run_detailer_on_image=_detail_with("face, " * 7000)),
    )
    _gallery, status = callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done — 1 image(s): 1 detailed")
    with Image.open(tmp_path / "a-ad.jpg") as result:
        result.load()
        assert result.size == (8, 8)
    assert "saved a-ad.jpg without its parameters" in capsys.readouterr().out


@pytest.mark.parametrize("ext", [".jpg", ".webp"])
def test_wired_same_folder_copy_stays_whole_when_its_parameters_fail_to_write(
    host, monkeypatch, tmp_path, capsys, ext
):
    # The drive fills up (or a network share drops) right after the copy is
    # written: every later write into the folder stops after a few bytes.
    # Writing the parameters into the copy itself emptied it first, so the
    # copy was left cut off, yet counted and reported as saved.
    pytest.importorskip("piexif")
    import builtins
    import errno

    Image.new("RGB", (8, 8), "red").save(tmp_path / f"a{ext}")
    real_open = builtins.open
    writes = []

    class CutOff:
        def __init__(self, fh):
            self._fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._fh.close()

        def write(self, data):
            self._fh.write(data[:10])
            self._fh.flush()
            raise OSError(errno.ENOSPC, "No space left on device")

        def __getattr__(self, name):
            return getattr(self._fh, name)

    def drive_that_fills_up(file, mode="r", *args, **kwargs):
        fh = real_open(file, mode, *args, **kwargs)
        if isinstance(file, (str, Path)) and Path(file).parent == tmp_path and (
            set(mode) & set("wxa+")
        ):
            writes.append(Path(file).name)
            if len(writes) > 1:
                return CutOff(fh)
        return fh

    callback = _wired_apply(
        monkeypatch, SimpleNamespace(run_detailer_on_image=_detail_with(_PARAMETERS))
    )
    monkeypatch.setattr(builtins, "open", drive_that_fills_up)
    _gallery, status = callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )
    monkeypatch.setattr(builtins, "open", real_open)

    assert len(writes) == 2  # the copy, then its parameters (which failed)
    assert status.startswith("✅ Batch done — 1 image(s): 1 detailed")
    copy = tmp_path / f"a-ad{ext}"
    with Image.open(copy) as result:
        result.load()
        assert result.size == (8, 8)
    assert _read_parameters(copy) is None
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([f"a{ext}", copy.name])
    out = capsys.readouterr().out
    assert f"saved a-ad{ext} without its parameters" in out
    assert "No space left on device" in out


def test_wired_same_folder_copy_leaves_a_file_named_like_its_temporary_file_alone(
    host, monkeypatch, tmp_path, capsys
):
    # The parameters go into a new "<copy>.tmp" file that then replaces the
    # copy. A file of that name already in the folder is never written over
    # or removed: the copy is kept without its parameters.
    pytest.importorskip("piexif")
    Image.new("RGB", (8, 8), "red").save(tmp_path / "a.jpg")
    (tmp_path / "a-ad.jpg.tmp").write_bytes(b"not ours")

    callback = _wired_apply(
        monkeypatch, SimpleNamespace(run_detailer_on_image=_detail_with(_PARAMETERS))
    )
    _gallery, status = callback(
        None, str(tmp_path), True, False,
        "face.pt", "", "", False, 0.3, "face.pt",
    )

    assert status.startswith("✅ Batch done — 1 image(s): 1 detailed")
    assert (tmp_path / "a-ad.jpg.tmp").read_bytes() == b"not ours"
    with Image.open(tmp_path / "a-ad.jpg") as result:
        result.load()
        assert result.size == (8, 8)
    assert _read_parameters(tmp_path / "a-ad.jpg") is None
    assert "saved a-ad.jpg without its parameters" in capsys.readouterr().out


def test_wired_run_names_its_tab(host, monkeypatch, tmp_path):
    # The run of the 2nd tab writes the 2nd tab's keys: it tells the script
    # which tab it is, for the image and for a folder.
    args_module = ModuleType("adetailer.args")
    args_module.ADetailerArgs = SimpleNamespace
    monkeypatch.setitem(sys.modules, "adetailer.args", args_module)
    tree = ast.parse(_UI_PATH.read_text(encoding="utf-8"))
    body = ast.parse("from __future__ import annotations").body
    body.extend(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_wire_detection_previews"
    )
    namespace = {
        "ALL_ARGS": SimpleNamespace(attrs=("ad_model",)),
        "_apply_exif_orientation": lambda image: image,
        "_gray16_to_8bit": lambda image: image,
        "wrap_adetailer_job": wrap_adetailer_job,
        "wrap_adetailer_detection": wrap_adetailer_detection,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(_UI_PATH), "exec"), namespace)

    class Widget:
        def __init__(self):
            self.ad_preview_btn = SimpleNamespace(click=lambda **_kwargs: None)
            self.ad_apply_btn = SimpleNamespace(click=self.capture)

        def __getattr__(self, name):
            return name

        def tolist(self):
            return ["model component"]

        def capture(self, **kwargs):
            self.callback = kwargs["fn"]

    widgets = [Widget(), Widget()]
    tabs = []

    def detail(image, _args, save, tab=0):
        tabs.append(tab)
        return image, "✅ ADetailer pass complete."

    namespace["_wire_detection_previews"](
        widgets, SimpleNamespace(model_mapping={}), 2,
        SimpleNamespace(run_detailer_on_image=detail),
    )
    Image.new("RGB", (8, 8), "red").save(tmp_path / "a.png")
    fields = ("face.pt", "", "", False, 0.3) * 2
    widgets[1].callback(Image.new("RGB", (8, 8)), "", False, False, *fields, "face.pt")
    widgets[1].callback(None, str(tmp_path), False, False, *fields, "face.pt")
    widgets[0].callback(Image.new("RGB", (8, 8)), "", False, False, *fields, "face.pt")

    assert tabs == [1, 1, 0]
