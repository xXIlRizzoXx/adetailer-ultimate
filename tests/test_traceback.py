"""The error report built by rich_traceback; no WebUI is needed."""

import io
import sys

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
