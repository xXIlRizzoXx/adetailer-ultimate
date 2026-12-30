"""The whole panel built with the real Gradio of the WebUI.

The other tests run the functions of aaaaaa/ui.py one by one with a fake
Gradio: a wrong name, or an argument one Gradio version does not know, would
only show in a running WebUI, without ADetailer. It starts from ui() of the
script, as the WebUI does. Skipped without Gradio.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from adetailer.args import ALL_ARGS, ADetailerArgs

ROOT = Path(__file__).resolve().parents[1]

# In a process of its own: Gradio, aaaaaa.ui and the fake WebUI modules do not
# stay loaded for the other tests.
BUILD = r"""
import ast
import json
import re
import symtable
import sys
import warnings
from pathlib import Path
from types import ModuleType, SimpleNamespace

root, scratch = map(Path, sys.argv[1:])
sys.path.insert(0, str(root))

import gradio as gr


def fake(name, **values):
    module = ModuleType(name)
    vars(module).update(values)
    sys.modules[name] = module


def accordion(value=False, label="", **kwargs):
    return gr.Accordion(label=label, **kwargs)


fake("modules", __path__=[])
fake("modules.processing", create_binary_mask=lambda mask: mask)
fake("modules.ui_components", InputAccordion=accordion)
fake("modules.sd_schedulers", schedulers=[])
fake(
    "controlnet_ext", __path__=[str(root / "controlnet_ext")],
    controlnet_exists=True, controlnet_type="standard",
    get_cn_models=lambda: ["control_inpaint [abc]", "control_openpose [def]"],
)

from adetailer import persistence, presets
from adetailer.args import ALL_ARGS

# Not the presets and the settings remembered in this folder.
persistence._STATE_FILE = scratch / "user_state.json"
presets._PRESETS_FILE = scratch / "user_presets.json"

from aaaaaa import ui

# Every tab's widgets: one_ui_group gives them first.
tabs = {}
one_ui_group = ui.one_ui_group


def spy(**kwargs):
    group = one_ui_group(**kwargs)
    tabs["img2img" if kwargs["is_img2img"] else "txt2img", kwargs["n"]] = group[0]
    return group


ui.one_ui_group = spy

# The names given to the buttons that load a preset and paste a tab.
handed = {}


def watch(name):
    wire = getattr(ui, name)

    def spy_wire(*args, **kwargs):
        handed[name] = kwargs
        return wire(*args, **kwargs)

    setattr(ui, name, spy_wire)


watch("_wire_presets")
watch("_wire_copy_paste")


def load_names():
    given = handed["_wire_presets"]
    return {
        **given, "model_mapping": list(given["model_mapping"]),
        "refresh_models": given["refresh_models"](),
        "panel_choices": given["panel_choices"](),
    }


def offered(choices):
    # Gradio 4: (name, value).
    return [c[1] if isinstance(c, (list, tuple)) else c for c in choices]


def menus(widgets):
    # The choices of each menu that a list of the WebUI fills.
    return {
        attr: offered(getattr(widgets, attr).choices)
        for attr in (
            "ad_model", "ad_checkpoint", "ad_vae", "ad_text_encoder", "ad_sampler",
            "ad_scheduler",
        )
    }


def wiring(demo, config, components):
    # What changes and saves each tab's state: the component each function
    # listens to, the ones it reads, its fixed arguments and the tab whose
    # state it reads and writes.
    names = {c["id"]: c["props"].get("elem_id") for c in config["components"]}
    checkboxes = {c["id"] for c in config["components"] if c["type"] == "checkbox"}
    states = [c._id for c in components[2:]]
    found = {"on_generate_click": [], "on_widget_change": [], "checkboxes": []}
    for i, dep in enumerate(config["dependencies"]):
        fn = demo.fns[dep.get("id", i)].fn
        name = getattr(getattr(fn, "func", None), "__name__", "")
        # Gradio 3: [id]; Gradio 4: [[id, event]].
        targets = [t[0] if isinstance(t, (list, tuple)) else t for t in dep["targets"]]
        if targets and targets == dep["inputs"] and checkboxes.issuperset(targets):
            # A checkbox that only reads itself: "Use separate ..." and the
            # like, which lock and unlock their own fields.
            gives = [fn(on) for on in (True, False)]
            found["checkboxes"].append({
                "box": names[targets[0]],
                "fields": [names[o] for o in dep["outputs"]],
                "editable": [
                    [u["interactive"] for u in (g if isinstance(g, tuple) else (g,))]
                    for g in gives
                ],
            })
        if name not in found:
            continue
        state, *values = dep["inputs"]
        found[name].append({
            **fn.keywords,
            "targets": [names[t] for t in targets],
            "values": [names[v] for v in values],
            "state": states.index(state),
            "writes": [states.index(o) for o in dep["outputs"]],
            **({} if name == "on_generate_click" else {
                "gives": fn({"is_api": (), "other": 1}, "new"),
            }),
        })
    return found


models = [
    "face_yolov8n.pt", "yolov8x-worldv2.pt", "mediapipe_face_full", "hand_yolov8n.pt",
]


# AfterDetailerScript.ui, which the WebUI calls for the panel: the script itself
# needs the whole WebUI, so its function runs with a stand-in for each name.
source = (root / "scripts" / "!adetailer.py").read_text(encoding="utf-8")
script_class = next(
    n for n in ast.parse(source).body if getattr(n, "name", "") == "AfterDetailerScript"
)
script_ui = next(n for n in script_class.body if getattr(n, "name", "") == "ui")
script_choices = next(
    n for n in ast.parse(source).body if getattr(n, "name", "") == "_panel_choices"
)
script_ui = compile(
    ast.Module(body=[script_choices, script_ui], type_ignores=[]), "!adetailer.py", "exec"
)
script_names = {
    s.get_name() for s in symtable.symtable(source, "!adetailer.py", "exec").get_symbols()
    if s.is_assigned() or s.is_imported()
}


def named(attr, *names):
    return [SimpleNamespace(**{attr: name}) for name in names]


def script_globals(is_img2img):
    def checkpoint_tiles(use_short=False):
        return ["model", "detail"]

    return {
        "WebuiInfo": ui.WebuiInfo,
        "adui": ui.adui,
        "_max_tabs": lambda: 2,
        "_TABS_BUILT": [],
        "model_mapping": dict.fromkeys(models, ""),
        "all_samplers": named("name", "Euler a", "Euler", "Heun"),
        "schedulers": named("label", "Karras", "Simple"),
        "modules": SimpleNamespace(
            sd_models=SimpleNamespace(
                # An old WebUI's has no use_short.
                checkpoint_tiles=(lambda: ["model", "detail"]) if is_img2img else checkpoint_tiles
            ),
            shared_items=SimpleNamespace(sd_vae_items=lambda: ["Automatic", "sharp"]),
        ),
        "txt2img_submit_button": gr.Button("txt2img", elem_id="txt2img_generate"),
        "img2img_submit_button": gr.Button("img2img", elem_id="img2img_generate"),
        "txt2img_prompt_box": gr.Textbox(elem_id="txt2img_prompt"),
        "img2img_prompt_box": gr.Textbox(elem_id="img2img_prompt"),
        "refresh_model_mapping": lambda: models,
        "_get_forge_text_encoders": lambda: ["one", "two"],
        "_scheduler_endings": lambda: [["Karras"], ["Simple"]],
        "_lora_names": lambda: ["one_lora", "other_lora"],
        "_lora_aliases": lambda: {},
        "_reads_lyco_tags": lambda: False,
        "_sort_order_settings": lambda: ("None", "None"),
        "_strip_host_comments": lambda text: text,
    }


def build():
    panels = []
    for is_img2img in (False, True):
        with gr.Blocks() as demo:
            names = script_globals(is_img2img)
            # A name the script no longer has must not live on in this list.
            assert set(names) <= script_names, set(names) - script_names
            exec(script_ui, names)
            script = SimpleNamespace()
            components = names["ui"](script, is_img2img)
        config = demo.get_config_file()
        ids = [c["props"].get("elem_id") for c in config["components"]]
        panels.append({
            "components": len(components),
            "infotext": len(script.infotext_fields),
            "ids": [i for i in ids if i],
            "listeners": len(config["dependencies"]),
            "wiring": wiring(demo, config, components),
            "menus": [
                menus(tabs["img2img" if is_img2img else "txt2img", n]) for n in range(2)
            ],
            "guide menus": [
                offered(c["props"]["choices"]) for c in config["components"]
                if re.fullmatch(r"Subject \d LoRA", str(c["props"].get("label")))
            ],
            "load": load_names(),
            "paste": list(handed["_wire_copy_paste"]["model_mapping"]),
        })
    return panels


# Two values of each field that has only a few: which of them the tabs get.
# The two tabs of a panel differ, and so does a tab from the other panel's.
PICK = (0, 1, 1, 0)


def remembered(i, attr, widget, k):
    # A value for field number i in tab number k (0-3) that the panel keeps.
    if attr == "ad_model":
        return ["hand_yolov8n.pt", "face_yolov8n.pt"][PICK[k]]
    if attr in ("ad_controlnet_model", "ad_controlnet_module"):
        kind = ["openpose", "inpaint"][PICK[k]]
        if attr == "ad_controlnet_model":
            return next(m for m in ui.get_cn_models() if kind in m)
        return ui.cn_module_choices[kind][-1]
    if isinstance(widget, gr.Checkbox):
        return bool(PICK[k]) if boxes.index(attr) % 2 else not PICK[k]
    if isinstance(widget, gr.Slider):
        steps = round((widget.maximum - widget.minimum) / widget.step)
        value = widget.minimum + widget.step * ((i + (3 * k if steps > 9 else k)) % (steps + 1))
        return round(value, 4)
    choices = getattr(widget, "choices", None)
    if choices:
        choices = [c[1] if isinstance(c, (list, tuple)) else c for c in choices]
        return choices[-1 - PICK[k]]
    return f"{attr} {k}"


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    panels = build()
    boxes = [
        attr for attr in ALL_ARGS.attrs
        if isinstance(getattr(tabs["txt2img", 0], attr), gr.Checkbox)
    ]
    saved = {
        f"{mode}:{n}": {
            attr: remembered(i, attr, getattr(w, attr), k)
            for i, attr in enumerate(ALL_ARGS.attrs)
        }
        for k, ((mode, n), w) in enumerate(tabs.items())
    }
    factory = {
        f"{mode}:{n}": {attr: getattr(w, attr).value for attr in ALL_ARGS.attrs}
        for (mode, n), w in tabs.items()
    }
    persistence._STATE_FILE.write_text(json.dumps(saved), encoding="utf-8")
    build()
    restored = {
        f"{mode}:{n}": {attr: getattr(w, attr).value for attr in ALL_ARGS.attrs}
        for (mode, n), w in tabs.items()
    }
    unflagged = [
        [mode, n, attr]
        for (mode, n), w in tabs.items()
        for attr in (*ALL_ARGS.attrs, "ad_model_classes_dropdown")
        if getattr(getattr(w, attr), "do_not_save_to_config", False) is not True
    ]
    # A second start, for the checkboxes: the first one tells only the odd ones
    # from the even ones. Each tab gets one binary digit of the box's number.
    saved_again = {
        tab: {**values, **{attr: bool(n >> k + 1 & 1) for n, attr in enumerate(boxes)}}
        for k, (tab, values) in enumerate(saved.items())
    }
    persistence._STATE_FILE.write_text(json.dumps(saved_again), encoding="utf-8")
    build()
    restored_again = {
        f"{mode}:{n}": {attr: getattr(w, attr).value for attr in ALL_ARGS.attrs}
        for (mode, n), w in tabs.items()
    }
    # Valid JSON with something else in place of the text of the classes.
    kept = {"ad_model": "face_yolov8n.pt", "ad_prompt": "kept"}
    persistence._STATE_FILE.write_text(json.dumps({
        "txt2img:0": {**kept, "ad_model_classes": ["face", "eyes"]},
        "txt2img:1": {
            **kept, "ad_model_classes_exclude": True, "ad_model_classes_excluded": ["face"],
        },
        "img2img:0": {
            **kept, "ad_model": "yolov8x-worldv2.pt", "ad_model_classes": {"face": 1},
        },
        "img2img:1": {**kept, "ad_model_classes": "face, eyes"},
    }), encoding="utf-8")
    build()
    classes_not_text = {
        f"{mode}:{n}": [
            getattr(w, attr).value
            for attr in (
                "ad_model_classes", "ad_model_classes_excluded", "ad_model_classes_dropdown",
                "ad_model", "ad_prompt",
            )
        ]
        for (mode, n), w in tabs.items()
    }
    persistence._STATE_FILE.unlink()
guide = ui.build_guide_blocks()
print("RESULT" + json.dumps({
    "panels": panels,
    "saved": saved,
    "factory": factory,
    "restored": restored,
    "saved again": saved_again,
    "restored again": restored_again,
    "unflagged": unflagged,
    "classes not text": classes_not_text,
    "guide": isinstance(guide, gr.Blocks),
    # Gradio 3 only warns about an argument it does not know; Gradio 4 stops.
    "unknown arguments": [
        str(w.message) for w in caught
        if w.category.__name__ == "GradioUnusedKwargWarning"
    ],
}))
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if importlib.util.find_spec("gradio") is None:
        pytest.skip("Gradio is not installed")
    tmp_path = tmp_path_factory.mktemp("panel")
    env = {
        **os.environ,
        "GRADIO_ANALYTICS_ENABLED": "False",
        "GRADIO_TEMP_DIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    # Some antivirus programs set it: importing Gradio then closes the whole
    # process ("OPENSSL_Uplink") with the Python of some WebUIs.
    env.pop("SSLKEYLOGFILE", None)
    result = subprocess.run(
        [sys.executable, "-c", BUILD, str(ROOT), str(tmp_path)],
        capture_output=True, encoding="utf-8", errors="replace", env=env,
        cwd=tmp_path, timeout=300, check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return json.loads(result.stdout.split("RESULT")[1])


def test_the_panel_builds_with_the_gradio_of_the_webui(built):
    txt2img, img2img = built["panels"]
    for panel in (txt2img, img2img):
        assert panel["components"] == 2 + 2  # Enable, Skip img2img, the two tabs
        assert panel["infotext"] > 100
        assert len(panel["ids"]) > 100
        assert len(panel["ids"]) == len(set(panel["ids"]))
    assert txt2img["listeners"] == img2img["listeners"] > 0
    assert built["guide"]
    assert built["unknown arguments"] == []


def _field(mode, tab, attr):
    return f"script_{mode}_adetailer_{attr}" + ("" if tab == 0 else "_2nd")


@pytest.mark.parametrize(("panel", "mode"), [(0, "txt2img"), (1, "img2img")])
def test_every_field_of_a_tab_reaches_its_own_generation(built, panel, mode):
    # Nothing looked at where the panel's listeners lead: with the fields in
    # another order, or the tabs on the other Generate button, every test
    # passed and each option took another one's value.
    wired = built["panels"][panel]["wiring"]

    assert wired["on_generate_click"] == [
        {
            "mode": mode, "tab_index": tab, "targets": [f"{mode}_generate"],
            "values": [_field(mode, tab, attr) for attr in ALL_ARGS.attrs],
            "state": tab, "writes": [tab],
        }
        for tab in range(2)
    ]
    assert wired["on_widget_change"] == [
        {
            "attr": attr, "targets": [_field(mode, tab, attr)],
            "values": [_field(mode, tab, attr)], "state": tab, "writes": [tab],
            "gives": {"other": 1, attr: "new"},
        }
        for tab in range(2) for attr in ALL_ARGS.attrs
    ]


@pytest.mark.parametrize("panel", [0, 1])
def test_each_list_of_the_webui_fills_its_own_menu(built, panel):
    # Nothing looked at the choices: with the VAEs in the checkpoint menu, or
    # with no text encoders, every test passed.
    models = ["face_yolov8n.pt", "yolov8x-worldv2.pt", "mediapipe_face_full", "hand_yolov8n.pt"]
    menus = {
        "ad_checkpoint": ["Use same checkpoint", "model", "detail"],
        "ad_vae": ["Use same VAE", "Automatic", "sharp"],
        "ad_text_encoder": [
            "Use same text encoder", "None (use detailer checkpoint's own)", "one", "two",
        ],
        "ad_sampler": ["Use same sampler", "Euler a", "Euler", "Heun"],
        "ad_scheduler": ["Use same scheduler", "Karras", "Simple"],
    }
    assert built["panels"][panel]["menus"] == [
        {"ad_model": [*models, "None"], **menus}, {"ad_model": ["None", *models], **menus},
    ]
    assert built["panels"][panel]["guide menus"] == [["None", "one_lora", "other_lora"]] * 4
    # Load preset checks the names of a preset against the same lists, and
    # Paste gives the pasted detector its classes.
    assert built["panels"][panel]["paste"] == models
    assert built["panels"][panel]["load"] == {
        "model_mapping": models,
        "refresh_models": models,
        "first_sampler": "Euler a",
        "sampler_names": ["Euler a", "Euler", "Heun"],
        "scheduler_names": ["Karras", "Simple"],
        "scheduler_endings": [],  # from the WebUI's own list, empty here
        "checkpoint_names": ["model", "detail"],
        "vae_names": ["Automatic", "sharp"],
        "text_encoder_names": ["one", "two"],
        "cn_model_names": ["control_inpaint [abc]", "control_openpose [def]"],
        # Read again by Load, for a model added since.
        "panel_choices": {
            "checkpoint": ["model", "detail"],
            "VAE": ["Automatic", "sharp"],
            "text encoder": ["one", "two"],
            "scheduler": ["Karras", "Simple"],
        },
    }


@pytest.mark.parametrize(("panel", "mode"), [(0, "txt2img"), (1, "img2img")])
def test_a_use_separate_checkbox_unlocks_its_own_fields(built, panel, mode):
    # Nothing looked at which fields a checkbox locks: with the CFG scale one
    # leading to the steps, every test passed. "Use separate checkpoint", "VAE"
    # and "text encoder" lock nothing, on purpose.
    fields = {
        "ad_inpaint_only_masked": ["ad_inpaint_only_masked_padding"],
        "ad_use_inpaint_width_height": ["ad_inpaint_width", "ad_inpaint_height"],
        "ad_use_resolution_scale": ["ad_resolution_scale"],
        "ad_use_steps": ["ad_steps"],
        "ad_use_cfg_scale": ["ad_cfg_scale"],
        "ad_use_sampler": ["ad_sampler", "ad_scheduler"],
        "ad_use_noise_multiplier": ["ad_noise_multiplier"],
        "ad_use_clip_skip": ["ad_clip_skip"],
    }
    assert built["panels"][panel]["wiring"]["checkboxes"] == [
        {
            "box": _field(mode, tab, box),
            "fields": [_field(mode, tab, attr) for attr in attrs],
            "editable": [[True] * len(attrs), [False] * len(attrs)],
        }
        for tab in range(2) for box, attrs in fields.items()
    ]


def test_the_factory_values_of_the_panel_are_the_ones_of_the_api(built):
    # Written twice, in aaaaaa/ui.py and in adetailer/args.py: a new
    # installation and an API request must start from the same values.
    defaults = ADetailerArgs()
    # The only ones that differ, on purpose.
    panel_only = {
        "ad_checkpoint": "Use same checkpoint",
        "ad_vae": "Use same VAE",
        "ad_text_encoder": "Use same text encoder",
        "ad_sampler": "Euler a",  # the first one of the WebUI
    }
    first = {**panel_only, "ad_model": "face_yolov8n.pt"}
    second = {**panel_only, "ad_tab_enable": False}
    assert {
        tab: {
            attr: value for attr, value in values.items()
            if value != getattr(defaults, attr)
        }
        for tab, values in built["factory"].items()
    } == {
        "txt2img:0": first, "txt2img:1": second,
        "img2img:0": first, "img2img:1": second,
    }


def test_remembered_settings_come_back_in_their_own_field_tab_and_panel(built):
    saved, restored = built["saved"], built["restored"]
    assert list(saved) == ["txt2img:0", "txt2img:1", "img2img:0", "img2img:1"]
    for attr in ALL_ARGS.attrs:
        a, b, c, d = (tab[attr] for tab in saved.values())
        # A value of another tab, of the other panel or the factory one shows.
        assert a != b
        assert (a, b) != (c, d)
        assert a != c
        assert b != d
        assert [tab[attr] for tab in built["factory"].values()] != [a, b, c, d]
    for mask in (saved, restored):
        assert all(t["ad_mask_min_ratio"] != t["ad_mask_max_ratio"] for t in mask.values())
    assert restored == saved
    # Two fields with the same values everywhere could take each other's place:
    # "Use separate VAE" showing what "Use separate checkpoint" had, unseen.
    again = built["saved again"]
    kept = [
        str([tab[attr] for tab in (*saved.values(), *again.values())])
        for attr in ALL_ARGS.attrs
    ]
    assert len(set(kept)) == len(kept)
    assert built["restored again"] == again


def test_remembered_classes_that_are_not_text_do_not_stop_the_panel(built):
    # A list in a user_state.json edited by hand: at every start the WebUI had
    # no ADetailer panel, with only an error in the console.
    assert built["classes not text"] == {
        "txt2img:0": ["", "", [], "face_yolov8n.pt", "kept"],
        "txt2img:1": ["", "", [], "face_yolov8n.pt", "kept"],
        "img2img:0": ["", "", [], "yolov8x-worldv2.pt", "kept"],
        "img2img:1": ["face, eyes", "", ["face", "eyes"], "face_yolov8n.pt", "kept"],
    }


def test_the_webui_never_freezes_a_remembered_field(built):
    # Without the flag the WebUI's ui-config.json puts its own values over the
    # remembered ones at every start.
    assert built["unflagged"] == []


# What the script gives the panel, without Gradio.
@pytest.mark.parametrize("old_webui", [False, True])
@pytest.mark.parametrize("is_img2img", [False, True])
def test_the_script_hands_the_panel_each_list_box_and_function_in_its_place(
    is_img2img, old_webui
):
    # Two of them swapped, or one left out, passed every test: the panel works
    # without most of them, only with the wrong names or with less in it.
    path = ROOT / "scripts" / "!adetailer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    script_class = next(n for n in tree.body if getattr(n, "name", "") == "AfterDetailerScript")
    script_ui = next(n for n in script_class.body if getattr(n, "name", "") == "ui")
    given = []

    def adui(num_models, is_img2img, webui_info, script=None):
        given.append((num_models, is_img2img, vars(webui_info), script))
        return ["component"], ["infotext field"]

    def checkpoint_tiles(use_short=False):
        return ["short checkpoint" if use_short else "checkpoint"]

    # Each one is given as it is: a name stands for the object.
    as_they_are = (
        "txt2img_submit_button", "img2img_submit_button", "txt2img_prompt_box",
        "img2img_prompt_box", "refresh_model_mapping", "_lora_names", "_lora_aliases",
        "_reads_lyco_tags", "_sort_order_settings", "_strip_host_comments",
    )
    names = {
        "WebuiInfo": SimpleNamespace,
        "adui": adui,
        "_max_tabs": lambda: 3,
        "_TABS_BUILT": [],
        "model_mapping": {"detector": "its path"},
        "all_samplers": [SimpleNamespace(name="sampler", label="not this one")],
        "schedulers": [SimpleNamespace(label="scheduler", name="not this one")],
        "modules": SimpleNamespace(
            sd_models=SimpleNamespace(
                checkpoint_tiles=(lambda: ["checkpoint"]) if old_webui else checkpoint_tiles
            ),
            shared_items=SimpleNamespace(sd_vae_items=lambda: ["vae"]),
        ),
        "_get_forge_text_encoders": lambda: ["text encoder"],
        "_scheduler_endings": lambda: [["ending"]],
        **{name: name for name in as_they_are},
    }
    choices = next(n for n in tree.body if getattr(n, "name", "") == "_panel_choices")
    body = ast.Module(body=[choices, script_ui], type_ignores=[])
    exec(compile(body, str(path), "exec"), names)
    script = SimpleNamespace()

    assert names["ui"](script, is_img2img) == ["component"]
    assert script.infotext_fields == ["infotext field"]
    # A paste compares the names of a picture with what the menus offer.
    assert names["_panel_choices"]() == {
        "checkpoint": ["checkpoint" if old_webui else "short checkpoint"],
        "VAE": ["vae"], "text encoder": ["text encoder"], "scheduler": ["scheduler"],
    }
    ((num_models, side, info, given_script),) = given
    assert (num_models, side) == (3, is_img2img)
    assert given_script is script
    assert info == {
        "ad_model_list": ["detector"],
        "model_mapping": {"detector": "its path"},
        "refresh_models": "refresh_model_mapping",
        "sampler_names": ["sampler"],
        "scheduler_names": ["scheduler"],
        "scheduler_endings": [["ending"]],
        "checkpoints_list": ["checkpoint" if old_webui else "short checkpoint"],
        "vae_list": ["vae"],
        "text_encoders_list": ["text encoder"],
        "t2i_button": "txt2img_submit_button",
        "i2i_button": "img2img_submit_button",
        "main_prompt": "img2img_prompt_box" if is_img2img else "txt2img_prompt_box",
        "lora_names": "_lora_names",
        "lora_aliases": "_lora_aliases",
        "reads_lyco": "_reads_lyco_tags",
        "sort_order": "_sort_order_settings",
        "strip_comments": "_strip_host_comments",
        "panel_choices": names["_panel_choices"],
    }


# The two steps in between, without Gradio.
def test_a_changed_field_is_written_in_the_state_and_the_fields_keep_their_order():
    path = ROOT / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [
        node for node in tree.body
        if getattr(node, "name", "") in ("on_widget_change", "Widgets", "_state_copy")
    ]
    assert len(nodes) == 3
    namespace = {
        "ALL_ARGS": ALL_ARGS, "SimpleNamespace": SimpleNamespace,
        "_STATE_COPIES": {}, "_STATE_COPIES_LOCK": nullcontext(),
    }
    module = ast.Module(body=[tree.body[0], *nodes], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)

    given = {"is_api": (), "ad_prompt": "old", "ad_confidence": 0.3}
    state = namespace["on_widget_change"](given, "smile", attr="ad_prompt")
    assert state == {"ad_prompt": "smile", "ad_confidence": 0.3}
    assert given == {"is_api": (), "ad_prompt": "old", "ad_confidence": 0.3}

    w = namespace["Widgets"](**{attr: attr for attr in reversed(ALL_ARGS.attrs)}, other=1)
    assert w.tolist() == list(ALL_ARGS.attrs)
