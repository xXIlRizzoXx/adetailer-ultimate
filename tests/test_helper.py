"""aaaaaa.helper regressions, loaded through AST without torch or a WebUI."""

from __future__ import annotations

import ast
import os
import threading
from contextlib import contextmanager, nullcontext
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

_HELPER_PATH = Path(__file__).resolve().parents[1] / "aaaaaa" / "helper.py"


def _pause_total_tqdm(data: dict, defaults: dict | None = None, **shared):
    tree = ast.parse(_HELPER_PATH.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name == "pause_total_tqdm")
        or (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", "") == "_AD_OVERRIDE_KEYS" for t in node.targets)
        )
    ]
    opts = SimpleNamespace(data=data)
    if defaults is not None:
        opts.get_default = defaults.get
    namespace = {
        "contextmanager": contextmanager,
        "patch": patch,
        "opts": opts,
        "shared": SimpleNamespace(**shared),
    }
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(_HELPER_PATH), "exec"), namespace)
    return namespace["pause_total_tqdm"]


@pytest.mark.parametrize("fails", [False, True])
def test_pause_total_tqdm_keeps_settings_changed_during_the_pass(fails):
    # The whole opts.data was put back after every ADetailer pass, so a
    # setting changed from the UI meanwhile (Clip skip, the checkpoint, any
    # other option) was silently undone.
    data = {
        "multiple_tqdm": True,
        "CLIP_stop_at_last_layers": 1,
        "sd_model_checkpoint": "base.safetensors",
    }
    pause = _pause_total_tqdm(data)

    def change_settings():
        data["CLIP_stop_at_last_layers"] = 2
        data["sd_model_checkpoint"] = "other.safetensors"
        data["samples_format"] = "jpg"

    with pytest.raises(RuntimeError) if fails else nullcontext(), pause():
        thread = threading.Thread(target=change_settings)
        thread.start()
        thread.join()
        if fails:
            msg = "simulated pass failure"
            raise RuntimeError(msg)

    assert data == {
        "multiple_tqdm": True,
        "CLIP_stop_at_last_layers": 2,
        "sd_model_checkpoint": "other.safetensors",
        "samples_format": "jpg",
    }


class _TotalTQDM:
    """The WebUI's modules/shared_total_tqdm.py, counting instead of drawing."""

    def __init__(self, data):
        self.data, self.steps, self.total = data, 0, None

    def update(self):
        if self.data.get("multiple_tqdm", True):
            self.steps += 1

    def updateTotal(self, new_total):  # noqa: N802
        if self.data.get("multiple_tqdm", True):
            self.total = new_total


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("saved", [{"multiple_tqdm": True}, {"multiple_tqdm": False}, {}])
def test_settings_saved_during_the_pass_keep_the_total_progress_bar(saved, fails):
    # The bar was stopped by switching its option off in opts.data. Settings
    # saved meanwhile (a quicksetting, Forge Neo's Refiner on every pass)
    # wrote that to config.json: no bar after the next start.
    data = {"samples_format": "png", **saved}
    bar = _TotalTQDM(data)
    on = saved.get("multiple_tqdm", True)
    config = []

    with (
        pytest.raises(RuntimeError) if fails else nullcontext(),
        _pause_total_tqdm(data, total_tqdm=bar)(),
    ):
        bar.updateTotal(40)
        bar.update()
        config.append(dict(data))  # opts.save()
        if fails:
            msg = "simulated pass failure"
            raise RuntimeError(msg)

    assert config == [{"samples_format": "png", **saved}]
    assert data == {"samples_format": "png", **saved}
    # The pass's own steps are not counted, the main generation's are again.
    assert (bar.steps, bar.total) == (0, None)
    bar.updateTotal(20)
    bar.update()
    assert (bar.steps, bar.total) == ((1, 20) if on else (0, None))
    assert set(vars(bar)) == {"data", "steps", "total"}


@pytest.mark.parametrize("host", [{}, {"total_tqdm": None}, {"total_tqdm": object()}])
def test_a_webui_without_the_total_progress_bar_runs_the_pass(host):
    data = {"CLIP_stop_at_last_layers": 1}
    with _pause_total_tqdm(data, **host)():
        pass
    assert data == {"CLIP_stop_at_last_layers": 1}


def test_pause_total_tqdm_drops_override_options_the_host_does_not_put_back():
    # The host restores an override option only if it was already in
    # opts.data; one it added for the detailer pass must not stay behind.
    data = {"multiple_tqdm": True, "sd_model_checkpoint": "base.safetensors"}
    with _pause_total_tqdm(data)():
        data["CLIP_stop_at_last_layers"] = 3
        data["forge_additional_modules"] = ["detail-vae.safetensors"]
    assert data == {"multiple_tqdm": True, "sd_model_checkpoint": "base.safetensors"}


_DEFAULTS = {
    "CLIP_stop_at_last_layers": 1,
    "sd_vae": "Automatic",
    "sd_model_checkpoint": "base.safetensors",
    "forge_additional_modules": [],
}
# AUTOMATIC1111 does not register Forge's module list: no default for it.
_A1111_DEFAULTS = {k: v for k, v in _DEFAULTS.items() if k != "forge_additional_modules"}


class _Host:
    """AUTOMATIC1111's process_images: an override is put back afterwards only
    if the option was already in opts.data, and applying or putting back
    sd_vae reloads the VAE."""

    def __init__(self, data):
        self.data = data
        self.loaded_vae = "base.vae"

    def setting(self, key):
        return self.data.get(key, _DEFAULTS[key])

    def reload_vae(self):
        vae = self.setting("sd_vae")
        self.loaded_vae = "base.vae" if vae == "Automatic" else vae

    def process(self, override):
        stored = {k: self.data[k] for k in override if k in self.data}
        for key, value in override.items():
            self.data[key] = value
            if key == "sd_vae":
                self.reload_vae()
        seen = (self.setting("CLIP_stop_at_last_layers"), self.loaded_vae)
        for key, value in stored.items():
            self.data[key] = value
            if key == "sd_vae":
                self.reload_vae()
        return seen


def test_pause_total_tqdm_lets_the_host_put_tab_overrides_back():
    # With Clip skip and the VAE never saved in config.json (the case until
    # Settings > Apply is clicked), the host kept a tab's own values after its
    # pass: the next tabs ran with them, and the detailer VAE stayed loaded
    # for the next images and later generations.
    data = {"multiple_tqdm": True}
    host = _Host(data)
    with _pause_total_tqdm(data, _A1111_DEFAULTS)():
        # The checkpoint is not filled in, nor Forge's module list where the
        # option does not exist: whether it is in opts.data tells ADetailer
        # which WebUI it runs on.
        assert "sd_model_checkpoint" not in data
        assert "forge_additional_modules" not in data
        first = host.process({"CLIP_stop_at_last_layers": 2, "sd_vae": "detail.vae"})
        second = host.process({})
        third = host.process({"CLIP_stop_at_last_layers": 3})
    assert first == (2, "detail.vae")
    assert second == (1, "base.vae")
    assert third == (3, "base.vae")
    assert host.loaded_vae == "base.vae"
    assert data == {"multiple_tqdm": True}


def test_pause_total_tqdm_keeps_a_first_change_of_a_missing_option():
    # A missing option changed for the first time from the UI during the pass
    # (Clip skip in the quicksettings) was removed again when the pass ended.
    data = {"multiple_tqdm": True}

    def change_settings():
        data["CLIP_stop_at_last_layers"] = 3

    with _pause_total_tqdm(data, _DEFAULTS)():
        thread = threading.Thread(target=change_settings)
        thread.start()
        thread.join()
    assert data == {"multiple_tqdm": True, "CLIP_stop_at_last_layers": 3}


class _ForgeHost:
    """Forge Neo's process_images: an override is put back afterwards only if
    the option was already in opts.data, and a new module list sets the
    modules the model is loaded with until the list changes again."""

    def __init__(self, data):
        self.data = data
        self.loaded = []

    def _set(self, key, value):
        self.data[key] = value
        if key == "forge_additional_modules":
            self.loaded = list(value)

    def process(self, override):
        stored = {k: self.data[k] for k in override if k in self.data}
        for key, value in override.items():
            self._set(key, value)
        seen = list(self.loaded)
        for key, value in stored.items():
            self._set(key, value)
        return seen


def test_pause_total_tqdm_lets_forge_put_the_module_list_back():
    # Forge writes its VAE / text-encoder list to opts.data only once a
    # module is picked at the top of the page. Until then the host kept a
    # tab's separate text encoder or VAE loaded after its pass, for the next
    # tabs and later generations, and ADetailer, not seeing the list, sent a
    # separate VAE as sd_vae, which Forge Neo cannot load.
    data = {"multiple_tqdm": True}
    host = _ForgeHost(data)
    detail = ["/models/text_encoder/detail-te.safetensors"]
    with _pause_total_tqdm(data, _DEFAULTS)():
        assert data.get("forge_additional_modules") == []
        # A copy: the option's own default list is never handed out.
        assert data["forge_additional_modules"] is not _DEFAULTS["forge_additional_modules"]
        first = host.process({"forge_additional_modules": detail})
        second = host.process({})
    assert first == detail
    assert second == []
    assert host.loaded == []
    assert data == {"multiple_tqdm": True}
    assert _DEFAULTS["forge_additional_modules"] == []

    # Unchanged: a list saved before is left to the host, and one changed
    # from the UI during the pass is kept.
    data = {"multiple_tqdm": True, "forge_additional_modules": ["/models/VAE/base.vae"]}
    with _pause_total_tqdm(data, _DEFAULTS)():
        pass
    assert data == {"multiple_tqdm": True, "forge_additional_modules": ["/models/VAE/base.vae"]}
    data = {"multiple_tqdm": True}
    with _pause_total_tqdm(data, _DEFAULTS)():
        data["forge_additional_modules"] = ["/models/VAE/picked.vae"]
    assert data == {"multiple_tqdm": True, "forge_additional_modules": ["/models/VAE/picked.vae"]}


@pytest.mark.parametrize(("default", "saved"), [(None, False), ("None", False), (None, True)])
def test_pause_total_tqdm_puts_the_webui_upscaler_back_after_the_pass(default, saved):
    # Settings > ADetailer "Upscaler for ADetailer's inpaint area" sets the host's
    # "Upscaler for img2img" for the pass. The host puts an option back only
    # if it was in opts.data, and AUTOMATIC1111's default is None: never
    # saved, the chosen upscaler stayed the WebUI's one after the pass.
    key = "upscaler_for_img2img"
    data = {"multiple_tqdm": True}
    if saved:
        data[key] = "Lanczos"
    pause = _pause_total_tqdm(data, {key: default})
    pause.__wrapped__.__globals__["opts"].data_labels = {key: object()}
    with pause():
        stored = {k: data[k] for k in (key,) if k in data}
        data[key] = "R-ESRGAN 4x+"  # the pass
        assert data[key] == "R-ESRGAN 4x+"
        data.update(stored)  # the host after the pass
        # Between passes, the WebUI's own value is back.
        assert data[key] == ("Lanczos" if saved else default)
    assert data == ({"multiple_tqdm": True, key: "Lanczos"} if saved else {"multiple_tqdm": True})


def _helper_function(name: str, **host):
    body = ast.parse("from __future__ import annotations").body
    body += [
        node
        for node in ast.parse(_HELPER_PATH.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    namespace = {
        "contextmanager": contextmanager, "copy": copy, "os": os, "patch": patch, **host
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(_HELPER_PATH), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("variable", [None, "0"])
@pytest.mark.parametrize(
    "attributes",
    [{}, {"disable_safe_unpickle": False}, {"disable_safe_unpickle": True}],
    ids=["host without the option", "off", "on"],
)
def test_detectors_load_with_the_safe_unpickle_check_off(
    monkeypatch, attributes, variable, fails
):
    # AUTOMATIC1111 refuses a YOLO .pt unless the option is on while it loads.
    # Afterwards the option and the PyTorch variable are as before, also
    # after an error.
    name = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    if variable is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, variable)
    cmd_opts = SimpleNamespace(**attributes)
    allowed = _helper_function("disable_safe_unpickle", cmd_opts=cmd_opts)

    with pytest.raises(RuntimeError) if fails else nullcontext(), allowed():
        assert cmd_opts.disable_safe_unpickle is True
        assert os.environ[name] == "1"
        if fails:
            msg = "simulated load failure"
            raise RuntimeError(msg)

    assert vars(cmd_opts) == attributes
    assert os.environ.get(name) == variable


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("in_place", [False, True])
def test_preserve_prompts_puts_the_prompts_of_the_job_back(in_place, fails):
    # The other scripts get copy(p): a list they change in place is p's own.
    p = SimpleNamespace(
        all_prompts=["a face", "a hand"], all_negative_prompts=["blurry", "lowres"]
    )
    preserve = _helper_function("preserve_prompts")

    with pytest.raises(RuntimeError) if fails else nullcontext(), preserve(p):
        if in_place:
            given = copy(p)
            given.all_prompts[1] = given.all_negative_prompts[1] = "changed"
        else:
            p.all_prompts, p.all_negative_prompts = ["changed"], ["changed"]
        if fails:
            msg = "simulated script failure"
            raise RuntimeError(msg)

    assert p.all_prompts == ["a face", "a hand"]
    assert p.all_negative_prompts == ["blurry", "lowres"]


def test_copy_extra_params_leaves_out_only_the_callables():
    # AUTOMATIC1111 keeps "Hires prompt" as a function that reads txt2img
    # fields: the pass, an img2img job, must not get it.
    params = {"Hires prompt": lambda _params: "a face", "Hires upscale": 2, "Empty": None}
    before = dict(params)

    copied = _helper_function("copy_extra_params")(params)

    assert copied == {"Hires upscale": 2, "Empty": None}
    copied["ADetailer model"] = "face_yolov8n.pt"
    assert params == before
