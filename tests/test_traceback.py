"""The error report built by rich_traceback; no WebUI is needed."""

import io
import re
import sys
from traceback import format_exception
from types import ModuleType, SimpleNamespace

import pytest
from rich.console import Console

from aaaaaa import traceback as ad_traceback


def test_error_report_keeps_the_error_when_a_prompt_has_class_blocks(monkeypatch):
    # rich parsed every table cell as markup: the documented "[/CLASS]" is a
    # closing tag with no opening one, so building the report raised a
    # MarkupError that replaced the real error.
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(ad_traceback, "sys_info", lambda: {"Platform": "test"})
    monkeypatch.setattr(ad_traceback, "processing", lambda *args: {})

    @ad_traceback.rich_traceback
    def process(p, *args):
        msg = "CUDA out of memory"
        raise RuntimeError(msg)

    tab = {
        "ad_model": "face_yolov8n.pt",
        "ad_prompt": "[CLASS=hand] [SKIP] [/CLASS]",
        "ad_negative_prompt": "[CLASS=hand]extra fingers[/CLASS]",
    }
    with pytest.raises(RuntimeError, match="CUDA out of memory") as exc:
        process(object(), True, False, tab)
    assert "[CLASS=hand] [SKIP] [/CLASS]" in str(exc.value)
    assert "[CLASS=hand]extra fingers[/CLASS]" in str(exc.value)


class _Txt2Img:
    pass


class _Img2Img:
    pass


@pytest.mark.parametrize("kind", [_Txt2Img, _Img2Img])
def test_error_report_shows_the_inputs_of_the_generation(monkeypatch, kind):
    # The table is built while the real error is handled: an error of its own
    # in there would take the place of the panel people paste in a report.
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(ad_traceback, "sys_info", lambda: {"Platform": "test"})
    shared = SimpleNamespace(
        opts=SimpleNamespace(sd_model_checkpoint="model_a.safetensors", sd_vae="vae_b.pt")
    )
    processing = ModuleType("modules.processing")
    processing.StableDiffusionProcessingTxt2Img = _Txt2Img
    processing.StableDiffusionProcessingImg2Img = _Img2Img
    modules = ModuleType("modules")
    modules.processing, modules.shared = processing, shared
    monkeypatch.setitem(sys.modules, "modules", modules)
    monkeypatch.setitem(sys.modules, "modules.processing", processing)
    monkeypatch.setitem(sys.modules, "modules.shared", shared)
    inputs = {
        "prompt": "a cat, [CLASS=face]smile[/CLASS]",
        "negative_prompt": "blurry",
        "n_iter": 3,
        "batch_size": 2,
        "width": 832,
        "height": 1216,
        "sampler_name": "Euler a",
    }
    p = kind()
    vars(p).update(inputs)
    hires = {"enable_hr": False, "hr_upscaler": ""}  # img2img has neither
    if kind is _Txt2Img:
        hires = {"enable_hr": True, "hr_upscaler": "Latent"}
        vars(p).update(hires)

    @ad_traceback.rich_traceback
    def postprocess_image(self, p, pp):
        msg = "CUDA out of memory"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="CUDA out of memory") as exc:
        postprocess_image(object(), p, object())

    text = str(exc.value)
    assert "Inputs" in text
    rows = [[c.strip() for c in re.split("[\u2502|]", line)] for line in text.splitlines()]
    shown = {row[2]: row[3] for row in rows if len(row) > 4}
    models = {"checkpoint": "model_a.safetensors", "vae": "vae_b.pt", "unet": "------"}
    expected = {**inputs, **hires, **models}
    assert {key: shown.get(key) for key in expected} == {
        key: str(value) for key, value in expected.items()
    }


def test_error_report_shows_prompts_as_typed():
    # Also no emoji codes: ":dog:" in "[cat:dog:0.5]" became an emoji.
    data = {"ad_prompt": "[class=hand]five fingers[/class]", "prompt": "[cat:dog:0.5]"}
    out = io.StringIO()
    Console(file=out, width=200, color_system=None).print(
        ad_traceback.get_table("ADetailer", data)
    )
    assert "[class=hand]five fingers[/class]" in out.getvalue()
    assert "[cat:dog:0.5]" in out.getvalue()


@pytest.mark.parametrize(
    ("argv", "shown"),
    [
        (["--api-auth", "admin:S3cret"], "['--api-auth', '<hidden>']"),
        (["--gradio-auth", "u:S3cret,v:S3cret"], "['--gradio-auth', '<hidden>']"),
        (["--ngrok", "S3cret"], "['--ngrok', '<hidden>']"),
        (
            ["--ngrok-options", '{"basic_auth":"u:S3cret"}'],
            "['--ngrok-options', '<hidden>']",
        ),
        # The other form, which the WebUIs do not hide themselves.
        (["--api-auth=admin:S3cret"], "['--api-auth=<hidden>']"),
        (["--gradio-auth=u:S3cret=x"], "['--gradio-auth=<hidden>']"),
        # Several at once, and the value missing at the end.
        (
            ["--gradio-auth", "u:S3cret", "--api", "--api-auth", "a:S3cret", "--ngrok"],
            "['--gradio-auth', '<hidden>', '--api', '--api-auth', '<hidden>', '--ngrok']",
        ),
        # Options that hold no secret stay readable, also the ones whose name
        # starts like one that does.
        (
            ["--api", "--gradio-auth-path", "auth.txt", "--ngrok-region=eu", "--xformers"],
            "['--api', '--gradio-auth-path', 'auth.txt', '--ngrok-region=eu', '--xformers']",
        ),
        ([], "[]"),
    ],
)
def test_error_report_hides_the_passwords_of_the_launch_arguments(monkeypatch, argv, shown):
    # The panel becomes the text of the error, which AUTOMATIC1111 and Forge
    # Neo write in the "Exceptions" of the file of Settings > Sysinfo: they
    # hide these values in its "Commandline", and the panel showed them.
    monkeypatch.setenv("COLUMNS", "400")
    monkeypatch.setattr(ad_traceback, "library_version", dict)
    launched = ["launch.py", *argv]
    monkeypatch.setattr(sys, "argv", list(launched))

    @ad_traceback.rich_traceback
    def process(p):
        msg = "CUDA out of memory"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="CUDA out of memory") as exc:
        process(object())

    text = str(exc.value)
    assert "S3cret" not in text
    expected = shown.replace("[", "['launch.py', ", 1) if argv else "['launch.py']"
    assert expected in text
    # The WebUI's own arguments are not touched.
    assert sys.argv == launched


def test_error_report_takes_any_launch_arguments(monkeypatch):
    # Never an error of its own in place of the real one.
    monkeypatch.setattr(sys, "argv", [None, "--api-auth", 5, b"x"])
    assert ad_traceback.sys_info()["Commandline"] == [None, "--api-auth", "<hidden>", b"x"]


@pytest.mark.parametrize(
    ("functions", "version", "commit"),
    [
        # AUTOMATIC1111 has both, Forge Neo only the first one: the error of
        # the missing one also threw away the version already read.
        ({"git_tag": "v1.10.1", "commit_hash": "82a973c0"}, "v1.10.1", "82a973c0"),
        ({"git_tag": "neo 2.34"}, "neo 2.34", "Unknown"),
        ({"commit_hash": "82a973c0"}, "Unknown (too old or vladmandic)", "82a973c0"),
        ({}, "Unknown (too old or vladmandic)", "Unknown"),
    ],
)
def test_error_report_names_the_version_the_webui_gives(monkeypatch, functions, version, commit):
    launch = ModuleType("launch")
    for name, value in functions.items():
        setattr(launch, name, lambda value=value: value)
    monkeypatch.setitem(sys.modules, "launch", launch)
    monkeypatch.setattr(ad_traceback, "library_version", dict)

    info = ad_traceback.sys_info()

    assert (info["Version"], info["Commit"]) == (version, commit)


class _MissingEntry(KeyError):
    pass


class _HidesItsText(Exception):
    def __str__(self):
        return "hidden"


@pytest.mark.parametrize(
    ("raised", "line", "kind"),
    [
        # Python shows the text of a KeyError as a repr: the panel came out as
        # one line of thousands of characters, with "\\n" written in it.
        (KeyError("missing_key"), "KeyError: 'missing_key'", RuntimeError),
        (_MissingEntry("missing_key"), "_MissingEntry: 'missing_key'", RuntimeError),
        # Any other class whose text is not the one it was made with.
        (_HidesItsText("x"), "_HidesItsText: hidden", RuntimeError),
        # The others keep their type, or the RuntimeError of a class that
        # cannot be made with one text.
        (ValueError("bad value"), "ValueError: bad value", ValueError),
        (FileNotFoundError("no file"), "FileNotFoundError: no file", FileNotFoundError),
        (
            UnicodeDecodeError("utf-8", b"x", 0, 1, "bad byte"),
            "UnicodeDecodeError: 'utf-8' codec",
            RuntimeError,
        ),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, Exception) else None,
)
def test_error_report_is_a_readable_panel_for_every_error(monkeypatch, raised, line, kind):
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(ad_traceback, "sys_info", lambda: {"Platform": "test"})
    monkeypatch.setattr(ad_traceback, "processing", lambda *args: {})

    @ad_traceback.rich_traceback
    def process(p):
        raise raised

    with pytest.raises(kind) as exc:
        process(object())

    # What the WebUIs print: traceback.format_exc().
    printed = "".join(format_exception(exc.type, exc.value, exc.tb))
    assert type(exc.value) is kind
    assert len(str(exc.value).splitlines()) > 5
    assert line in printed
    assert "\\n" not in printed.split("System info", 1)[1]
