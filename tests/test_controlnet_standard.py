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
        # As before.
        ("control_v11p_sd15_openpose [cab727d4]", "None", "openpose_full"),
        ("control_v11p_sd15_inpaint [ebff9138]", None, "inpaint_global_harmonious"),
        ("OpenPoseXL2 [9a0c1e]", "dw_openpose_full", "dw_openpose_full"),
        ("controlnet_union_sdxl [5678]", "None", None),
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
