from __future__ import annotations

import builtins
import importlib
import sys
from copy import copy
from functools import lru_cache
from pathlib import Path

from modules import extensions, sd_models, shared
from modules.paths import extensions_builtin_dir, extensions_dir, models_path

from .common import anytest_name, cn_model_module, cn_model_regex

ext_path = Path(extensions_dir)
ext_builtin_path = Path(extensions_builtin_dir)
controlnet_exists = False
controlnet_type = "standard"
controlnet_path = None
cn_base_path = ""

for extension in extensions.active():
    if not extension.enabled:
        continue
    # For cases like sd-webui-controlnet-master
    if "sd-webui-controlnet" in extension.name:
        controlnet_exists = True
        controlnet_path = Path(extension.path)
        cn_base_path = ".".join(controlnet_path.parts[-2:])
        break

if controlnet_path is not None:
    sd_webui_controlnet_path = controlnet_path.resolve().parent
    if sd_webui_controlnet_path.stem in ("extensions", "extensions-builtin"):
        target_path = str(sd_webui_controlnet_path.parent)
        if target_path not in sys.path:
            sys.path.append(target_path)


def _give_controlnet_runner(p):
    """Give a pass without a script runner ("Run ADetailer on an image" and its
    folder batch) one with the ControlNet script only, as Forge's backend does:
    the WebUI runs no script on a pass without a runner. Returns the script, or
    None when the WebUI has no ControlNet script."""
    from modules import scripts

    # The one of the tab the run starts from (update_controlnet_args says which),
    # and the script itself, not a copy, as in a generation of that tab: it keeps
    # the hook it puts on the model, and only it takes the hook off, at its next
    # run after an error. The other tab's when that one has none.
    names = ["scripts_img2img", "scripts_txt2img"]
    if not getattr(p, "_ad_img2img_tab", True):
        names.reverse()
    for name in names:
        main = getattr(scripts, name, None)
        for script in getattr(main, "alwayson_scripts", None) or []:
            if script.title().lower() == "controlnet" and script.args_to is not None:
                runner = copy(main)
                runner.callback_map = {}
                runner.alwayson_scripts = [script]
                p.scripts = runner
                # Its units go in the places it has in the WebUI's list of
                # arguments.
                p.script_args_value = [None] * script.args_to
                return script
    return None


class ControlNetExt:
    def __init__(self):
        self.cn_models = ["None"]
        self.cn_available = False
        self.external_cn = None

    def init_controlnet(self):
        import_path = cn_base_path + ".scripts.external_code"

        self.external_cn = importlib.import_module(import_path, "external_code")
        self.cn_available = True
        models = self.external_cn.get_models()
        self.cn_models.extend(m for m in models if cn_model_regex.search(m))

    def update_scripts_args(  # noqa: PLR0913
        self,
        p,
        model: str,
        module: str | None,
        weight: float,
        guidance_start: float,
        guidance_end: float,
    ):
        if (not self.cn_available) or model == "None":
            return

        if module == "None":
            module = None
        if module is None:
            name = anytest_name(model).replace("inpaint_depth", "depth")
            for m, v in cn_model_module.items():
                if m == "anytest" and "union" in name:
                    continue  # a union model, as in the UI
                if m in name:  # listed in any case (cn_model_regex)
                    module = v
                    break
            else:
                if "union" in name:
                    # As the panel and the Forges: the first of its list.
                    module = cn_model_module["inpaint"]

        cn_units = [
            self.external_cn.ControlNetUnit(
                model=model,
                weight=weight,
                control_mode=self.external_cn.ControlMode.BALANCED,
                module=module,
                guidance_start=guidance_start,
                guidance_end=guidance_end,
                pixel_perfect=True,
                enabled=True,
            )
        ]

        script = None
        if getattr(p, "scripts", True) is None:
            script = _give_controlnet_runner(p)
            if script is None:
                print(
                    "[-] ADetailer: the WebUI's ControlNet script was not found: "
                    f"this pass runs without the ControlNet model {model!r}.",
                    file=sys.stderr,
                )
                return

        # ControlNet writes in the scripts how many units it was given, and
        # moves the places of the ones after it. They are the main generation's
        # scripts too: with another number of units in Settings than when the
        # page was built, its next pictures read the wrong arguments.
        places = [
            (s, s.args_from, s.args_to)
            for s in getattr(getattr(p, "scripts", None), "alwayson_scripts", None) or []
            if getattr(s, "args_from", None) is not None
            and getattr(s, "args_to", None) is not None
        ]
        before = list(getattr(p, "script_args_value", None) or [])

        try:
            self.external_cn.update_cn_script_in_processing(p, cn_units)
        except AttributeError as e:
            if "script_args_value" not in str(e):
                raise
            msg = "[-] Adetailer: ControlNet option not available in WEBUI version lower than 1.6.0 due to updates in ControlNet"
            raise RuntimeError(msg) from e
        else:
            if script is None:
                # The units in the places the page has for them.
                for s, start, end in places:
                    if s.args_to - s.args_from != end - start:
                        units = p.script_args_value[start : s.args_to][: end - start]
                        before[start : start + len(units)] = units
                        p.script_args_value = before
        finally:
            for s, start, end in places:
                s.args_from, s.args_to = start, end


def get_cn_model_dirs() -> list[Path]:
    cn_model_dir = Path(models_path, "ControlNet")
    if controlnet_path is not None:
        cn_model_dir_old = controlnet_path.joinpath("models")
    else:
        cn_model_dir_old = None
    ext_dir1 = shared.opts.data.get("control_net_models_path", "")
    ext_dir2 = getattr(shared.cmd_opts, "controlnet_dir", "")

    dirs = [cn_model_dir]
    dirs += [
        Path(ext_dir) for ext_dir in [cn_model_dir_old, ext_dir1, ext_dir2] if ext_dir
    ]

    return dirs


def _say_unreadable(path: Path, error: OSError) -> None:
    """One console line for a ControlNet folder or file that is skipped. Its
    name only: the full path, which the error's own text holds too, can show
    the user name."""
    try:
        reason = error.strerror or type(error).__name__
        msg = (
            f"[-] ADetailer: the ControlNet folder or file {path.name or '/'!r}"
            f" cannot be read ({reason}), so it is skipped."
        )
        builtins.print(
            msg.encode("ascii", "backslashreplace").decode("ascii"), file=sys.stderr
        )
    except Exception:  # noqa: BLE001
        pass


@lru_cache
def _get_cn_models() -> list[str]:
    """
    Since we can't import ControlNet, we use a function that does something like
    controlnet's `list(global_state.cn_models_names.values())`.
    """
    cn_model_exts = (".pt", ".pth", ".ckpt", ".safetensors")
    dirs = get_cn_model_dirs()
    name_filter = shared.opts.data.get("control_net_models_name_filter") or ""
    name_filter = name_filter.strip(" ").lower()

    model_paths = []

    # A folder or a file that the system does not let be read is skipped: an
    # error here would leave the WebUI without the ADetailer panel.
    for base in dirs:
        try:
            if not base.exists():
                continue

            for p in base.rglob("*"):
                if p.suffix not in cn_model_exts or not cn_model_regex.search(p.name):
                    continue
                if name_filter and name_filter not in p.name.lower():
                    continue
                try:
                    if p.is_file():
                        model_paths.append(p)
                except OSError as e:
                    _say_unreadable(p, e)
        except OSError as e:
            _say_unreadable(base, e)
    model_paths.sort(key=lambda p: p.name)

    models = []
    for p in model_paths:
        try:
            model_hash = sd_models.model_hash(p)
        except OSError as e:
            _say_unreadable(p, e)
            continue
        name = f"{p.stem} [{model_hash}]"
        models.append(name)
    return models


def get_cn_models(fresh: bool = False) -> list[str]:
    """``fresh``: reads the folders again, for a model added since."""
    if controlnet_exists:
        if fresh:
            _get_cn_models.cache_clear()
        return _get_cn_models()
    return []
