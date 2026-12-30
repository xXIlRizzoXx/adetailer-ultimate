"""The standard (sd-webui-controlnet) backend picks the preprocessor a model needs.

controlnet_ext/controlnet_ext.py imports the WebUI's modules, so they are
replaced by small stand-ins here.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_CN_DIR = Path(__file__).resolve().parents[1] / "controlnet_ext"
_PACKAGE = "_adetailer_cn_standard_test"


def _load_backend(monkeypatch, extensions=(), models_path=".", data=None, **cmd_opts):
    modules = ModuleType("modules")
    modules.extensions = SimpleNamespace(active=lambda: list(extensions))
    modules.sd_models = SimpleNamespace(model_hash=lambda _path: "0000")
    modules.shared = SimpleNamespace(
        opts=SimpleNamespace(data=data or {}), cmd_opts=SimpleNamespace(**cmd_opts)
    )
    paths = ModuleType("modules.paths")
    paths.extensions_builtin_dir = paths.extensions_dir = "."
    paths.models_path = str(models_path)
    package = ModuleType(_PACKAGE)
    package.__path__ = [str(_CN_DIR)]
    for name, module in {
        "modules": modules, "modules.paths": paths, _PACKAGE: package
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    loaded = {}
    for stem in ("common", "controlnet_ext"):
        spec = importlib.util.spec_from_file_location(
            f"{_PACKAGE}.{stem}", _CN_DIR / f"{stem}.py"
        )
        loaded[stem] = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, loaded[stem])
        spec.loader.exec_module(loaded[stem])
    return loaded["controlnet_ext"]


def _module_sent(monkeypatch, model: str, module: str | None) -> str | None:
    backend = _load_backend(monkeypatch)
    ext = backend.ControlNetExt()
    ext.cn_available = True
    sent = []
    ext.external_cn = SimpleNamespace(
        ControlNetUnit=lambda **kwargs: kwargs,
        ControlMode=SimpleNamespace(BALANCED="Balanced"),
        update_cn_script_in_processing=lambda _p, units: sent.extend(units),
    )
    ext.update_scripts_args(SimpleNamespace(), model, module, 1.0, 0.0, 1.0)
    (unit,) = sent
    assert unit["model"] == model  # the name itself is passed on unchanged
    return unit["module"]


@pytest.mark.parametrize(
    ("model", "module", "expected"),
    [
        # Listed by cn_model_regex in any case, so matched in any case too:
        # these got module None, so no preprocessor ran.
        ("OpenPoseXL2 [9a0c1e]", "None", "openpose_full"),
        ("Controlnet_Tile_Realistic_v2_fp16 [abcd]", None, "tile_resample"),
        ("controlnetxlCNXL_sdxlDepth [1234]", "None", "depth_midas"),
        # Its map is a depth map, as in the panel and on Forge.
        ("control_sd15_inpaint_depth_hand_fp16 [09456e54]", "None", "depth_midas"),
        ("control_sd15_inpaint_depth_hand_fp16 [09456e54]", None, "depth_midas"),
        # As before.
        ("control_v11p_sd15_openpose [cab727d4]", "None", "openpose_full"),
        ("control_v11p_sd15_inpaint [ebff9138]", None, "inpaint_global_harmonious"),
        ("OpenPoseXL2 [9a0c1e]", "dw_openpose_full", "dw_openpose_full"),
        # The panel's and the Forges' default, as for an X/Y/Z model axis.
        ("controlnet_union_sdxl [5678]", "None", "inpaint_global_harmonious"),
    ],
)
def test_standard_backend_picks_the_preprocessor_in_any_case(
    monkeypatch, model, module, expected
):
    assert _module_sent(monkeypatch, model, module) == expected


def _files(folder: Path, *names: str) -> Path:
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    return folder


def _listed_models(monkeypatch, tmp_path, name_filter=None, *, enabled=True, folders=True):
    """The menu "ControlNet model" with a model in each folder it is read from."""
    extension = _files(
        tmp_path / "extensions" / "sd-webui-controlnet-main",
        "models/control_v11p_sd15_openpose.pth",
    )
    models = _files(
        tmp_path / "models", "ControlNet/control_v11f1e_sd15_tile.pth",
        "ControlNet/xl/controlnet_depth_xl.safetensors",
        # Not a model file, and a model for nothing ADetailer redraws with.
        "ControlNet/control_v11p_sd15_inpaint.yaml", "ControlNet/t2ia_color.pth",
    )
    data = {"control_net_models_path": ""}
    cmd_opts = {}
    if folders:
        data["control_net_models_path"] = str(
            _files(tmp_path / "settings", "control_v11p_sd15_inpaint.ckpt")
        )
        cmd_opts["controlnet_dir"] = str(
            _files(tmp_path / "start option", "Lineart_XL.pt")
        )
    if name_filter is not None:
        data["control_net_models_name_filter"] = name_filter
    # The import adds the extensions' parent folder to sys.path.
    monkeypatch.setattr(sys, "path", list(sys.path))
    active = [
        SimpleNamespace(name="another-extension", path=str(tmp_path), enabled=True),
        SimpleNamespace(
            name="sd-webui-controlnet-main", path=str(extension), enabled=enabled
        ),
    ]
    backend = _load_backend(monkeypatch, active, models, data, **cmd_opts)
    return backend.get_cn_models()


def test_standard_backend_lists_the_models_of_every_folder(monkeypatch, tmp_path):
    # models/ControlNet with its sub-folders, the extension's own folder, the
    # one of the ControlNet settings and --controlnet-dir, by file name.
    assert _listed_models(monkeypatch, tmp_path) == [
        "Lineart_XL [0000]",
        "control_v11f1e_sd15_tile [0000]",
        "control_v11p_sd15_inpaint [0000]",
        "control_v11p_sd15_openpose [0000]",
        "controlnet_depth_xl [0000]",
    ]


@pytest.mark.parametrize(
    ("name_filter", "expected"),
    [
        (" TILE ", ["control_v11f1e_sd15_tile [0000]"]),
        ("lineart", ["Lineart_XL [0000]"]),
        ("nothing of the kind", []),
    ],
)
def test_standard_backend_follows_the_controlnet_name_filter(
    monkeypatch, tmp_path, name_filter, expected
):
    assert _listed_models(monkeypatch, tmp_path, name_filter) == expected


def test_standard_backend_lists_models_without_the_extra_folders(monkeypatch, tmp_path):
    assert _listed_models(monkeypatch, tmp_path, folders=False) == [
        "control_v11f1e_sd15_tile [0000]",
        "control_v11p_sd15_openpose [0000]",
        "controlnet_depth_xl [0000]",
    ]


def test_standard_backend_skips_a_folder_that_is_not_there(monkeypatch, tmp_path):
    models = _files(tmp_path / "models", "ControlNet/control_v11p_sd15_openpose.pth")
    data = {"control_net_models_path": str(tmp_path / "moved")}
    monkeypatch.setattr(sys, "path", list(sys.path))
    active = [
        SimpleNamespace(
            name="sd-webui-controlnet", path=str(tmp_path / "gone"), enabled=True
        )
    ]
    backend = _load_backend(monkeypatch, active, models, data)
    assert backend.get_cn_models() == ["control_v11p_sd15_openpose [0000]"]


@pytest.mark.parametrize("locked", ["folder", "file", "listing", "hash"])
def test_a_controlnet_folder_that_cannot_be_read_is_skipped(
    monkeypatch, tmp_path, capsys, locked
):
    # The error came out where the panel is built, and txt2img and img2img
    # had no ADetailer at all. One line names what is skipped, without the
    # path, which can show the user name.
    models = _files(tmp_path / "models", "ControlNet/control_v11p_sd15_openpose.pth")
    private = _files(tmp_path / "private", "control_v11f1e_sd15_tile.pth")
    refused = private if locked in ("folder", "listing") else private / "control_v11f1e_sd15_tile.pth"
    monkeypatch.setattr(sys, "path", list(sys.path))
    active = [
        SimpleNamespace(name="sd-webui-controlnet", path=str(tmp_path / "gone"), enabled=True)
    ]
    backend = _load_backend(
        monkeypatch, active, models, {"control_net_models_path": str(private)}
    )

    def refuse(function):
        def call(path, *args):
            if Path(path) == refused:
                raise PermissionError(13, "Permission denied", str(path))
            return function(path, *args)

        return call

    if locked == "hash":
        host = backend.sd_models
        monkeypatch.setattr(host, "model_hash", refuse(host.model_hash))
    else:
        method = {"folder": "exists", "file": "is_file", "listing": "rglob"}[locked]
        monkeypatch.setattr(Path, method, refuse(getattr(Path, method)))

    assert backend.get_cn_models() == ["control_v11p_sd15_openpose [0000]"]
    said = capsys.readouterr().err
    assert said.count("\n") == 1
    assert repr(refused.name) in said
    assert "Permission denied" in said
    assert str(tmp_path) not in said


def test_standard_backend_lists_nothing_without_controlnet(monkeypatch, tmp_path):
    # The extension switched off in the WebUI: its models cannot be used.
    assert _listed_models(monkeypatch, tmp_path, enabled=False) == []


# controlnet_ext/restore.py: what a detailer pass changes in the WebUI and
# puts back. ControlNet's names start with "__": written as strings.
_KEPT_IMAGES = "__controlnet_original_process_images_inner"
_KEPT_BATCH = "__controlnet_original_process_batch"
_ALLOW = "control_net_allow_script_control"


def _load_restore(monkeypatch, data=None, *, hooked=True, img2img=True):
    modules = ModuleType("modules")
    modules.processing = SimpleNamespace(process_images_inner="controlnet's")
    modules.shared = SimpleNamespace(opts=SimpleNamespace(data={} if data is None else data))
    if img2img:
        modules.img2img = SimpleNamespace(process_batch="controlnet's batch")
    if hooked:
        setattr(modules.processing, _KEPT_IMAGES, "the WebUI's")
        if img2img:
            setattr(modules.img2img, _KEPT_BATCH, "the WebUI's batch")
    monkeypatch.setitem(sys.modules, "modules", modules)
    monkeypatch.delitem(sys.modules, "modules.img2img", raising=False)
    spec = importlib.util.spec_from_file_location(f"{_PACKAGE}_restore", _CN_DIR / "restore.py")
    restore = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(restore)
    return restore, modules


class _PassFailedError(Exception):
    pass


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("img2img", [True, False])
def test_controlnet_hooks_are_off_during_the_pass_and_back_after(monkeypatch, img2img, fails):
    # A WebUI without modules.img2img (Forge Neo) has only the first of them.
    restore, modules = _load_restore(monkeypatch, img2img=img2img)

    def hooks():
        batch = getattr(getattr(modules, "img2img", None), "process_batch", None)
        return modules.processing.process_images_inner, batch

    before = hooks()
    assert before == ("controlnet's", "controlnet's batch" if img2img else None)
    during = []
    try:
        with restore.CNHijackRestore():
            during.append(hooks())
            if fails:
                raise _PassFailedError
    except _PassFailedError:
        assert fails
    assert during == [("the WebUI's", "the WebUI's batch" if img2img else None)]
    assert hooks() == before


def test_a_webui_without_controlnet_hooks_is_left_alone(monkeypatch):
    restore, modules = _load_restore(monkeypatch, hooked=False)
    before = dict(vars(modules.processing)), dict(vars(modules.img2img))
    with restore.CNHijackRestore():
        assert (vars(modules.processing), vars(modules.img2img)) == before
    assert (vars(modules.processing), vars(modules.img2img)) == before


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("saved", [{_ALLOW: False}, {_ALLOW: True}, {}])
def test_script_control_is_allowed_only_during_the_pass(monkeypatch, saved, fails):
    data = {"another option": 1, **saved}
    restore, _modules = _load_restore(monkeypatch, data)
    during = []
    try:
        with restore.cn_allow_script_control():
            during.append(dict(data))
            if fails:
                raise _PassFailedError
    except _PassFailedError:
        assert fails
    # Never created on a WebUI whose ControlNet does not have the option.
    allowed = {_ALLOW: True} if saved else {}
    assert during == [{"another option": 1, **allowed}]
    assert data == {"another option": 1, **saved}


def test_settings_saved_during_the_pass_keep_the_users_script_control(monkeypatch):
    # config.json kept the option on for good.
    class Options:
        def __init__(self):
            self.data, self.saved = {_ALLOW: False}, []

        def save(self, _filename):
            self.saved.append(dict(self.data))

    restore, modules = _load_restore(monkeypatch)
    modules.shared.opts = opts = Options()
    with restore.cn_allow_script_control():
        with restore.cn_allow_script_control():
            opts.save("config.json")
        opts.save("config.json")
        assert opts.data == {_ALLOW: True}
    opts.save("config.json")
    assert opts.saved == [{_ALLOW: False}] * 3
    assert "save" not in vars(opts)
    # Switched off in the page during the pass: it stays so.
    opts.data[_ALLOW] = True
    with restore.cn_allow_script_control():
        opts.data[_ALLOW] = False
    assert opts.data == {_ALLOW: False}


# "Run ADetailer on an image" and its folder batch start the pass from a p
# without a script runner, and AUTOMATIC1111 runs no script on such a pass.
_OPENPOSE = "control_v11p_sd15_openpose [cab727d4]"


class _Script:
    def __init__(self, title, args_from, args_to):
        self._title, self.args_from, self.args_to = title, args_from, args_to
        self.filename = f"{title.lower()}.py"

    def title(self):
        return self._title


def _update_cn_script(p, units, unit_count=3):
    """What sd-webui-controlnet's update_cn_script_in_processing does: nothing
    without its script, else its units, filled up to the number in Settings,
    and the places of the scripts after it moved along."""
    runner = p.scripts
    args = list(p.script_args_value)
    script = next(
        (s for s in getattr(runner, "alwayson_scripts", ()) if s.title() == "ControlNet"),
        None,
    )
    if script is not None and len(args) >= script.args_from:
        units = units + ["off"] * (unit_count - len(units))
        moved = script.args_from + len(units) - script.args_to
        args[script.args_from : script.args_to] = units
        script.args_to += moved
        listed = runner.alwayson_scripts
        for after in listed[listed.index(script) + 1 :]:
            after.args_from += moved
            after.args_to += moved
    p.script_args = args


def _run_on_image(monkeypatch, scripts_img2img, unit_count=3, only_selected=True, **tab):
    """The ControlNet backend and get_i2i_p as in Run ADetailer on an image."""
    from collections.abc import Sequence
    from copy import copy
    from typing import Any

    from PIL import Image

    from adetailer.args import BUILTIN_SCRIPT, SCRIPT_DEFAULT, ADetailerArgs
    from tests.test_pipeline import _A1111I2I, _i2i_script, _standalone_shell

    class Img2Img(_A1111I2I):
        # AUTOMATIC1111 keeps the list under both names.
        @property
        def script_args(self):
            return self.script_args_value

        @script_args.setter
        def script_args(self, value):
            self.script_args_value = value

    backend = _load_backend(monkeypatch)
    sys.modules["modules"].scripts = SimpleNamespace(
        scripts_img2img=scripts_img2img,
        **({"scripts_txt2img": tab["scripts_txt2img"]} if "scripts_txt2img" in tab else {}),
    )
    ext = backend.ControlNetExt()
    ext.cn_available = True
    ext.external_cn = SimpleNamespace(
        ControlNetUnit=lambda **kwargs: kwargs,
        ControlMode=SimpleNamespace(BALANCED="Balanced"),
        update_cn_script_in_processing=lambda p, units: _update_cn_script(
            p, units, unit_count
        ),
    )
    script = _i2i_script(
        Img2Img,
        methods={
            "disable_controlnet_units", "script_filter", "script_args_copy",
            "update_controlnet_args",
        },
        controlnet_type="standard",
        opts=SimpleNamespace(data={"ad_only_selected_scripts": only_selected}),
        copy=copy, Sequence=Sequence, Any=Any, Path=Path,
        SCRIPT_DEFAULT=SCRIPT_DEFAULT, BUILTIN_SCRIPT=BUILTIN_SCRIPT,
    )
    del script.script_filter  # the real one
    script.controlnet_ext = ext
    if "is_img2img" in tab:
        script.is_img2img = tab["is_img2img"]  # set by the WebUI

    def i2i(model, p=None):
        args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_controlnet_model=model)
        return script.get_i2i_p(
            p or _standalone_shell(), args, Image.new("RGB", (64, 64))
        )

    return i2i


def _main_runner():
    scripts = [_Script("Seed", 0, 2), _Script("ControlNet", 2, 5), _Script("Other", 5, 6)]
    return SimpleNamespace(alwayson_scripts=scripts, callback_map={"script_process": (3, [])})


@pytest.mark.parametrize("unit_count", [1, 3, 5])  # also changed without a restart
def test_run_on_an_image_uses_the_controlnet_model_of_the_tab(monkeypatch, capsys, unit_count):
    main = _main_runner()
    listed, cache = list(main.alwayson_scripts), dict(main.callback_map)
    i2i = _run_on_image(monkeypatch, main, unit_count)

    for _ in range(2):  # two tabs, or two files of a folder
        pass_p = i2i(_OPENPOSE)
        controlnet = listed[1]
        # The WebUI's own script, as in a generation, and no other one.
        assert pass_p.scripts.alwayson_scripts == [controlnet]
        assert pass_p.scripts.callback_map == {}
        units = pass_p.script_args[controlnet.args_from : controlnet.args_to]
        assert units[0]["model"] == _OPENPOSE
        assert units[0]["enabled"] is True
        assert units[0]["module"] == "openpose_full"
        assert all(unit == "off" for unit in units[1:])
        # The main generation's runner and the places of its scripts stay.
        assert main.alwayson_scripts == listed
        assert main.callback_map == cache
        assert [(s.args_from, s.args_to) for s in listed] == [(0, 2), (2, 5), (5, 6)]
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("model", ["None", "Passthrough"])
def test_run_on_an_image_without_a_controlnet_model_runs_no_script(monkeypatch, capsys, model):
    pass_p = _run_on_image(monkeypatch, _main_runner())(model)
    assert pass_p.scripts is None
    assert pass_p.script_args == []
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "main",
    [
        None,
        SimpleNamespace(alwayson_scripts=[_Script("Seed", 0, 2)], callback_map={}),
        # A panel that was never built: the script has no place yet.
        SimpleNamespace(alwayson_scripts=[_Script("ControlNet", None, None)], callback_map={}),
    ],
)
def test_run_on_an_image_says_that_the_controlnet_script_is_missing(monkeypatch, capsys, main):
    pass_p = _run_on_image(monkeypatch, main)(_OPENPOSE)
    assert pass_p.scripts is None
    assert f"without the ControlNet model {_OPENPOSE!r}" in capsys.readouterr().err


def _txt2img_runner():
    scripts = [_Script("ControlNet", 4, 7), _Script("Other", 7, 8)]
    return SimpleNamespace(alwayson_scripts=scripts, callback_map={})


@pytest.mark.parametrize("is_img2img", [False, True])
def test_run_on_an_image_uses_the_controlnet_script_of_its_own_tab(monkeypatch, is_img2img):
    # The WebUI has one ControlNet script in txt2img and one in img2img, and
    # the hook that a failed pass leaves on the model is taken off only by the
    # one that put it. With img2img's one in every run, the txt2img pictures
    # after an error in a Run from txt2img kept the control map of the face.
    img2img, txt2img = _main_runner(), _txt2img_runner()
    i2i = _run_on_image(monkeypatch, img2img, scripts_txt2img=txt2img, is_img2img=is_img2img)

    pass_p = i2i(_OPENPOSE)

    own = img2img.alwayson_scripts[1] if is_img2img else txt2img.alwayson_scripts[0]
    assert pass_p.scripts.alwayson_scripts == [own]
    assert (own.args_from, own.args_to) == ((2, 5) if is_img2img else (4, 7))
    units = pass_p.script_args[own.args_from : own.args_to]
    assert units[0]["model"] == _OPENPOSE
    assert units[1:] == ["off", "off"]


@pytest.mark.parametrize("own_tab", [None, "without ControlNet", "never built"])
@pytest.mark.parametrize("is_img2img", [False, True])
def test_run_on_an_image_falls_back_to_the_other_tabs_controlnet_script(
    monkeypatch, capsys, is_img2img, own_tab
):
    own = {
        None: None,
        "without ControlNet": SimpleNamespace(alwayson_scripts=[_Script("Seed", 0, 2)]),
        "never built": SimpleNamespace(alwayson_scripts=[_Script("ControlNet", None, None)]),
    }[own_tab]
    other = _txt2img_runner()
    img2img, txt2img = (own, other) if is_img2img else (other, own)
    i2i = _run_on_image(monkeypatch, img2img, scripts_txt2img=txt2img, is_img2img=is_img2img)

    pass_p = i2i(_OPENPOSE)

    assert pass_p.scripts.alwayson_scripts == other.alwayson_scripts[:1]
    assert pass_p.script_args[4]["model"] == _OPENPOSE
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("unit_count", [1, 3, 5])
def test_a_pass_keeps_the_places_of_the_generations_scripts(monkeypatch, unit_count, fails):
    # The number of units changed in Settings without Reload UI: ControlNet
    # moved the places of the scripts, which are the main generation's too.
    # Its next pictures lost units, or read other scripts' values as units.
    from tests.test_pipeline import _txt2img_p

    listed = [_Script("Seed", 0, 1), _Script("ControlNet", 1, 4), _Script("Other", 4, 5)]
    runner = SimpleNamespace(alwayson_scripts=listed, callback_map={})
    units = [{"module": f"unit {n}", "enabled": True} for n in (1, 2, 3)]
    p = _txt2img_p(scripts=runner, script_args=["seed", *units, "other"])
    places = [(0, 1), (1, 4), (4, 5)]
    i2i = _run_on_image(monkeypatch, _main_runner(), unit_count, only_selected=False)
    if fails:
        update = _update_cn_script

        def failing(*args):
            update(*args)
            raise RuntimeError

        monkeypatch.setitem(globals(), "_update_cn_script", failing)
        with pytest.raises(RuntimeError):
            i2i(_OPENPOSE, p)
        assert [(s.args_from, s.args_to) for s in listed] == places
        return

    for _ in range(2):
        pass_p = i2i(_OPENPOSE, p)
        assert [(s.args_from, s.args_to) for s in listed] == places
        # In the pass every script finds its own values there.
        seed, controlnet, other = (pass_p.script_args[a:b] for a, b in places)
        assert (seed, other) == (["seed"], ["other"])
        assert controlnet[0]["model"] == _OPENPOSE
        assert len(controlnet) == 3
        assert not any(u != "off" and u["enabled"] for u in controlnet[1:])
    assert p.script_args == ["seed", *units, "other"]
    assert all(unit["enabled"] for unit in units)


@pytest.mark.parametrize("model", ["None", _OPENPOSE, "Passthrough"])
def test_an_api_unit_without_a_preprocessor_is_off_in_the_pass(monkeypatch, model):
    # "module" is optional in a request: a unit with a ready-made map leaves it
    # out, and the pass ran it with the map of the whole picture on the crop.
    from tests.test_pipeline import _txt2img_p

    listed = [_Script("Seed", 0, 1), _Script("ControlNet", 1, 4), _Script("Other", 4, 5)]
    runner = SimpleNamespace(alwayson_scripts=listed, callback_map={})
    unit = {"image": "a pose", "model": _OPENPOSE}
    other = {"image": "not a unit"}
    p = _txt2img_p(scripts=runner, script_args=["seed", unit, dict(unit), None, other])

    pass_p = _run_on_image(monkeypatch, _main_runner(), only_selected=False)(model, p)

    units = pass_p.script_args[1:4]
    if model == "None":
        off = {**unit, "enabled": False}
        assert units == [off, off, None]
    elif model == "Passthrough":
        assert units == [unit, unit, None]
    else:
        assert units[0]["enabled"] is True
        assert unit not in units
    # The other scripts' values and the main generation's units stay.
    assert pass_p.script_args[0] == "seed"
    assert pass_p.script_args[4] == other
    assert unit == {"image": "a pose", "model": _OPENPOSE}


def test_a_generation_keeps_its_own_script_runner_for_controlnet(monkeypatch):
    from tests.test_pipeline import _txt2img_p

    listed = [_Script("ControlNet", 1, 4)]
    runner = SimpleNamespace(alwayson_scripts=listed, callback_map={})
    p = _txt2img_p(scripts=runner, script_args=["seed", None, None, None])

    # img2img's runner has other places: only Run ADetailer on an image uses it.
    pass_p = _run_on_image(monkeypatch, _main_runner())(_OPENPOSE, p)

    assert pass_p.scripts.alwayson_scripts == listed
    assert pass_p.script_args[0] == "seed"
    assert pass_p.script_args[1]["model"] == _OPENPOSE
    assert pass_p.script_args[2:] == ["off", "off"]
