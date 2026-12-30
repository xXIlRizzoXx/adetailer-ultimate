"""Callback-level regressions; these do not start a live Gradio/WebUI server."""

import ast
import gc
import html
import sys
import tempfile
import threading
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from adetailer.args import ALL_ARGS, INPAINT_MASKED_CONTENT
from adetailer.classes import MEDIAPIPE_FACE_FEATURES_MODEL, is_yoloe_model
from adetailer.subject_guide import md_plain


def _default_cn_module():
    """controlnet_ext/common.py's default_cn_module (it only imports re)."""
    path = Path(__file__).resolve().parents[1] / "controlnet_ext" / "common.py"
    namespace = {}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    return namespace["default_cn_module"]


class Component:
    def click(self, fn, **kwargs):
        self.callback = fn
        self.inputs = kwargs.get("inputs")
        self.outputs = kwargs.get("outputs")
        return self


@pytest.fixture
def callbacks():
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    names = {
        "ordinal", "_copyable_attrs", "_wire_copy_paste", "_wire_presets",
        "_restored_tab_updates", "_sync_class_dropdown", "on_ad_model_update",
        "_do_import", "suffix", "_class_filter_infotext_fields",
        "_skipped_infotext_keys", "_tab_infotext_fields", "on_cn_model_update",
        "_do_export", "_do_export_status", "_format_preset_preview",
        "_sync_preset_choices", "_model_choices", "_sync_model_choices", "_set_startup_value",
        "_added_model_update", "_ModelInfotextKey", "_md_safe", "_without_hash", "_same_model",
        "on_widget_change", "on_generate_click", "_emptied_value",
        "_choices_now", "_ChoiceInfotextKey", "_drop_refused_values",
        "_state_copy", "_built_choices", "_menu_update",
    }
    functions = [
        node for node in ast.walk(source)
        if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names)
        or (
            isinstance(node, (ast.Assign, ast.AnnAssign))
            and any(
                getattr(t, "id", "") in {
                    "_CLASS_FILTER_DEFAULTS", "_PRESET_DROPDOWNS", "_MODEL_DROPDOWNS",
                    "_PREVIEW_TEXTS", "_EMPTIED_DROPDOWNS", "_GROWING_DROPDOWNS",
                    "_STATE_COPIES", "_STATE_COPIES_LOCK", "_GROWN_MENUS",
                }
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
            )
        )
    ]
    module = ast.Module(
        body=[source.body[0], *functions], type_ignores=[]
    )
    namespace = {
        "gr": SimpleNamespace(update=lambda **kwargs: kwargs),
        "Path": Path,
        "weakref": weakref,
        "threading": threading,
        "md_plain": md_plain,
        "ALL_ARGS": ALL_ARGS,
        "MEDIAPIPE_FACE_FEATURES_MODEL": MEDIAPIPE_FACE_FEATURES_MODEL,
        "is_yoloe_model": is_yoloe_model,
        "_COPY_EXCLUDE_ATTRS": frozenset(),
        "PRESET_NONE": "(none)",
        "get_model_class_names": lambda path: {
            "faces.pt": ["face", "hand"],
            "animals.pt": ["cat", "dog"],
            MEDIAPIPE_FACE_FEATURES_MODEL: ["eyes", "mouth", "nose"],
        }.get(path, []),
        "get_preset_names": lambda: ["saved"],
        "take_recovery_note": lambda: "",
        "export_presets_json": lambda: '{"saved": {}}',
        "library_unreadable": lambda: False,
        "save_tab_state": lambda _mode, _tab, _state: False,
        "cn_module_choices": {
            "inpaint": ["inpaint_global_harmonious", "inpaint_only", "inpaint_only+lama"],
            "openpose": ["openpose", "openpose_face", "openpose_full"],
        },
        "default_cn_module": _default_cn_module(),
        "get_cn_models": lambda fresh=False: [],
    }
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def widgets():
    return SimpleNamespace(
        **{attr: Component() for attr in ALL_ARGS.attrs},
        ad_model_classes_dropdown=Component(),
    )


def _paste_tab(result, tab, tabs, statuses=0):
    """Tab `tab`'s argument updates plus its classes dropdown update, out of a
    Paste answer: clipboard, Paste buttons, statuses, then every tab's
    arguments (tab-major) and every tab's classes dropdown."""
    count = len(ALL_ARGS.attrs)
    base = 1 + tabs + statuses
    return [
        *result[base + tab * count: base + (tab + 1) * count],
        result[base + tabs * count + tab],
    ]


def _wired_paste(callbacks, tabs, mapping=None):
    all_widgets = [widgets() for _ in range(tabs)]
    paste_buttons = [Component() for _ in range(tabs)]
    options = [(Component(), Component()) for _ in range(tabs)]
    statuses = [Component() for _ in range(tabs)]
    callbacks["_wire_copy_paste"](
        all_widgets, [Component() for _ in range(tabs)], paste_buttons,
        Component(), tabs, mapping,
        all_paste_options=options, all_status_mds=statuses,
    )
    return all_widgets, paste_buttons, options, statuses


def _snapshot(model, prompt, enable):
    return {
        a: {"ad_model": model, "ad_prompt": prompt, "ad_tab_enable": enable}.get(a)
        for a in ALL_ARGS.attrs
    }


def test_paste_reads_its_scope_checkboxes_and_this_tabs_values(callbacks):
    tabs = 3
    all_widgets, paste_buttons, options, statuses = _wired_paste(callbacks, tabs)
    btn = paste_buttons[1]
    attrs = list(ALL_ARGS.attrs)
    assert btn.inputs[1:3] == list(options[1])
    assert btn.inputs[3:] == [getattr(all_widgets[1], a) for a in attrs]
    # Outputs span every tab, like "Reset every tab": clipboard, Paste
    # buttons, statuses, every tab's arguments and classes dropdowns.
    assert len(btn.outputs) == 1 + 2 * tabs + tabs * len(attrs) + tabs
    assert btn.outputs[1 + tabs: 1 + 2 * tabs] == statuses
    assert btn.outputs[-tabs:] == [w.ad_model_classes_dropdown for w in all_widgets]


def test_plain_paste_still_changes_only_this_tab(callbacks):
    tabs = 3
    _, paste_buttons, _, _ = _wired_paste(callbacks, tabs)
    source = _snapshot("faces.pt", "a face", True)
    current = list(_snapshot("animals.pt", "a dog", False).values())
    result = paste_buttons[2].callback((0, list(source.values())), False, False, *current)
    # Clipboard, labels, status: only this tab's status, emptied.
    assert result[: 1 + 2 * tabs] == [{}] * (2 * tabs) + [""]
    pasted = dict(zip(ALL_ARGS.attrs, _paste_tab(result, 2, tabs, tabs)))
    assert pasted["ad_model"]["value"] == "faces.pt"
    for t in (0, 1):
        assert all(u == {} for u in _paste_tab(result, t, tabs, tabs))


def test_copy_then_paste_carries_every_setting_of_the_tab(callbacks):
    # The Copy button itself: the other tests write the clipboard by hand.
    tabs = 3
    all_widgets = [widgets() for _ in range(tabs)]
    copy_buttons = [Component() for _ in range(tabs)]
    paste_buttons = [Component() for _ in range(tabs)]
    clipboard = Component()
    callbacks["_wire_copy_paste"](
        all_widgets, copy_buttons, paste_buttons, clipboard, tabs,
        {"faces.pt": "faces.pt"},
    )
    attrs = callbacks["_copyable_attrs"]()
    for tab, button in enumerate(copy_buttons):
        assert button.inputs == [getattr(all_widgets[tab], a) for a in attrs]
        assert button.outputs == [clipboard, *paste_buttons]

    # A different value for each setting, so a swapped pair would show. The
    # detector and its classes go through the class menu: values it knows.
    copied = {attr: f"value of {attr}" for attr in attrs}
    copied.update(
        ad_model="faces.pt", ad_model_classes="hand", ad_model_classes_exclude=False,
        ad_model_classes_excluded="",
    )
    clip, *labels = copy_buttons[0].callback(*copied.values())

    assert clip == (0, list(copied.values()))
    from_first = {"value": "\U0001F4E5 Paste from 1st tab", "interactive": True}
    assert labels == [
        {"value": "\U0001F4E5 Paste settings", "interactive": False}, from_first, from_first
    ]
    *pasted, classes = _paste_tab(paste_buttons[1].callback(clip), 1, tabs)
    assert {a: update["value"] for a, update in zip(attrs, pasted)} == copied
    assert classes["value"] == ["hand"]


def test_swap_exchanges_the_two_tabs_and_empties_the_clipboard(callbacks):
    tabs = 3
    _, paste_buttons, _, _ = _wired_paste(
        callbacks, tabs, {"faces.pt": "faces.pt", "custom-world.pt": "custom-world.pt"}
    )
    copied = _snapshot("faces.pt", "a face", True)
    copied["ad_model_classes"] = "face"
    here = _snapshot("custom-world.pt", "a red hat", False)
    here["ad_model_classes"] = "red hat"
    result = paste_buttons[2].callback(
        (0, list(copied.values())), True, False, *here.values()
    )
    assert result[0] == (-1, [])  # the copy matches neither tab any more
    assert result[1: 1 + tabs] == [
        {"value": "\U0001F4E5 Paste settings", "interactive": False}
    ] * tabs
    status = result[1 + tabs: 1 + 2 * tabs]
    assert status == [
        "\U0001F501 Swapped with the 3rd tab.", {}, "\U0001F501 Swapped with the 1st tab."
    ]
    dst = dict(zip(ALL_ARGS.attrs, _paste_tab(result, 2, tabs, tabs)))
    src = dict(zip(ALL_ARGS.attrs, _paste_tab(result, 0, tabs, tabs)))
    assert (dst["ad_model"]["value"], dst["ad_prompt"]["value"]) == ("faces.pt", "a face")
    assert dst["ad_tab_enable"]["value"] is True
    assert (src["ad_model"]["value"], src["ad_prompt"]["value"]) == (
        "custom-world.pt", "a red hat"
    )
    assert src["ad_tab_enable"]["value"] is False
    # Each detector's class UI travels with it: YOLO-World keeps its typed
    # vocabulary in the free-text field, the fixed-class detector its pick.
    assert src["ad_model_classes"] == {"value": "red hat", "visible": True}
    assert _paste_tab(result, 0, tabs, tabs)[-1]["choices"] == []
    assert dst["ad_model_classes"]["visible"] is False
    assert _paste_tab(result, 2, tabs, tabs)[-1]["value"] == ["face"]
    assert all(u == {} for u in _paste_tab(result, 1, tabs, tabs))


def test_paste_into_every_tab_gives_each_tab_its_own_updates(callbacks):
    # As with "Reset every tab": Gradio 4 pops "value" out of each update in
    # place, so tabs sharing one update object would be left unchanged.
    tabs = 4
    _, paste_buttons, _, _ = _wired_paste(callbacks, tabs)
    copied = _snapshot("faces.pt", "a face", True)
    current = list(_snapshot("animals.pt", "a dog", False).values())
    result = paste_buttons[0].callback((1, list(copied.values())), False, True, *current)
    assert result[0] == {}  # the copy is still valid: kept
    assert result[1: 1 + tabs] == [{}] * tabs
    assert result[1 + tabs] == "\U0001F4E5 Pasted into every tab."
    per_tab = [_paste_tab(result, t, tabs, tabs) for t in range(tabs)]
    assert all(u == {} for u in per_tab[1])  # the copied tab is left alone
    reached = [u for t in (0, 2, 3) for u in per_tab[t]]
    assert len({id(u) for u in reached}) == len(reached)
    for t in (0, 2, 3):
        pasted = dict(zip(ALL_ARGS.attrs, per_tab[t]))
        assert pasted["ad_model"].pop("value") == "faces.pt"
        assert pasted["ad_tab_enable"]["value"] is True


@pytest.mark.parametrize(
    ("clipboard", "swap", "to_all"),
    [
        ((-1, []), True, False),  # nothing copied yet
        ((-1, []), False, True),
        ((1, "same tab"), True, False),  # the copied tab itself
        ((5, "gone"), True, False),  # a tab that no longer exists
        ((5, "gone"), False, True),
        ((0, "copied"), True, True),  # both ticked: ambiguous
    ],
)
def test_paste_that_cannot_apply_changes_no_tab(callbacks, clipboard, swap, to_all):
    tabs = 3
    _, paste_buttons, _, _ = _wired_paste(callbacks, tabs)
    values = list(_snapshot("faces.pt", "a face", True).values())
    source = clipboard[0]
    result = paste_buttons[1].callback(
        (source, values if source >= 0 else []), swap, to_all, *values
    )
    assert result[0] == {}
    assert result[1: 1 + tabs] == [{}] * tabs
    assert all(
        u == {} for t in range(tabs) for u in _paste_tab(result, t, tabs, tabs)
    )
    status = result[1 + tabs: 1 + 2 * tabs]
    if swap and to_all:
        assert status[1].startswith("Tick only one")
        assert status[0] == status[2] == {}
    else:
        assert status == [{}] * tabs


def test_paste_scope_checkboxes_are_transient_interface_only():
    # Like "Reset every tab": never frozen on by ui-config.json, and not tab
    # settings (ALL_ARGS, presets, infotext, API, remembered settings).
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    group = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "one_ui_group"
    )
    boxes = {
        ast.unparse(k.value): node
        for node in ast.walk(group)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "gr.Checkbox"
        for k in node.keywords
        if k.arg == "elem_id"
    }
    for key, label in (
        ("ad_paste_swap", "Swap with the copied tab"),
        ("ad_paste_all", "Paste into every tab"),
    ):
        box = boxes[f"eid('{key}')"]
        kw = {k.arg: ast.unparse(k.value) for k in box.keywords}
        assert kw["label"] == repr(label)
        assert kw["value"] == "False"
        assert key not in ALL_ARGS.attrs
    source = ast.unparse(group)
    assert "for _transient in (paste_swap, paste_all):" in source
    assert "_transient.do_not_save_to_config = True" in source


@pytest.mark.parametrize("action", ["load", "paste"])
@pytest.mark.parametrize(
    "scenario",
    [
        ("animals.pt", "cat", False, "", ["cat"], False),
        ("animals.pt", "", True, "dog", ["dog"], False),
        ("custom-world.pt", "red hat,glasses", False, "", [], True),
    ],
)
def test_restore_changes_detector_and_keeps_class_filter(
    callbacks, action, scenario
):
    model, include, exclude, excluded, selected, visible = scenario
    state = {
        "ad_model": model,
        "ad_model_classes": include,
        "ad_model_classes_exclude": exclude,
        "ad_model_classes_excluded": excluded,
    }
    attrs = list(ALL_ARGS.attrs)
    all_widgets = [widgets(), widgets()]
    mapping = {
        "faces.pt": "faces.pt", "animals.pt": "animals.pt",
        "custom-world.pt": "custom-world.pt",
    }
    if action == "paste":
        copy_buttons = [Component(), Component()]
        paste_buttons = [Component(), Component()]
        callbacks["_wire_copy_paste"](
            all_widgets, copy_buttons, paste_buttons, Component(), 2, mapping
        )
        result = _paste_tab(
            paste_buttons[1].callback((0, [state.get(a) for a in attrs])), 1, 2
        )
    else:
        callbacks["get_preset"] = lambda name: state
        preset_widgets = [tuple(Component() for _ in range(10)) for _ in range(2)]
        callbacks["_wire_presets"](
            all_widgets, preset_widgets, [Component(), Component()], Component(), 2,
            mapping,
        )
        result = preset_widgets[1][1].callback("saved")[1:]

    restored = dict(zip(attrs, result[:-1]))
    assert restored["ad_model"]["value"] == model
    assert restored["ad_model_classes"]["value"] == include
    assert restored["ad_model_classes"]["visible"] is visible
    assert restored["ad_model_classes_exclude"]["value"] is exclude
    assert restored["ad_model_classes_excluded"]["value"] == excluded
    assert result[-1]["value"] == selected
    assert result[-1]["choices"] == ([] if visible else ["cat", "dog"])
    # The existing follow-up class-sync callback must agree with the
    # restored values, including World where it must leave free text alone.
    sync = callbacks["_sync_class_dropdown"](selected, exclude, model)
    assert sync == (({}, {}) if visible else (include, excluded))
    # Gradio .change runs after a programmatic detector update. A selection
    # left from the prior detector must not overwrite the new backing CSV.
    after_change = callbacks["on_ad_model_update"](
        model, ["face"], mapping, current_include=include,
        current_exclude=exclude, current_excluded=excluded,
    )
    assert after_change[0]["value"] == include
    assert after_change[0]["visible"] is visible
    assert after_change[1]["value"] == selected
    assert after_change[2]["value"] is exclude
    assert after_change[3]["value"] == excluded


def test_reset_hides_previous_world_vocabulary_field(callbacks):
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1
    )
    result = preset_widgets[0][6].callback(False)
    # status, preset choice, name, clipboard and paste button precede args.
    restored = dict(zip(ALL_ARGS.attrs, result[5:-1]))
    assert restored["ad_model_classes"]["value"] == ""
    assert restored["ad_model_classes"]["visible"] is False
    assert result[-1]["value"] == []


def test_reset_every_tab_gives_each_tab_its_own_updates(callbacks):
    # Gradio 4 pops "value" out of an update dict while post-processing it, in
    # place. An update object shared by two tabs therefore reaches the second
    # tab empty, and that tab is silently left unchanged. Every target tab must
    # receive its own update objects, as it did before plus.8.
    tabs = 3
    preset_widgets = [tuple(Component() for _ in range(10)) for _ in range(tabs)]
    callbacks["_wire_presets"](
        [widgets() for _ in range(tabs)], preset_widgets,
        [Component() for _ in range(tabs)], Component(), tabs,
    )
    result = preset_widgets[0][6].callback(True)
    count = len(ALL_ARGS.attrs)
    base = 4 * tabs + 1  # status, preset, name and paste per tab + clipboard
    per_tab = [result[base + t * count: base + (t + 1) * count] for t in range(tabs)]
    classes = result[base + tabs * count:]
    assert len(classes) == tabs

    restored = [*(u for tab in per_tab for u in tab), *classes]
    assert len({id(u) for u in restored}) == len(restored)

    # Consume the outputs in order the way Gradio 4 does.
    values = [[u.pop("value", "<missing>") for u in tab] for tab in per_tab]
    class_values = [c.pop("value", "<missing>") for c in classes]
    # Every tab gets the same values, except "Enable this tab" (only the
    # first tab starts enabled, as on a fresh setup).
    enable = ALL_ARGS.attrs.index("ad_tab_enable")
    assert [tab.pop(enable) for tab in values] == [True, False, False]
    assert values[1] == values[0]
    assert values[2] == values[0]
    assert values[0][ALL_ARGS.attrs.index("ad_model")] != "<missing>"
    assert class_values == [[], [], []]


@pytest.mark.parametrize("reset_all", [False, True])
@pytest.mark.parametrize("tab", [0, 1])
def test_reset_answers_every_output_and_only_the_reset_tabs_lose_their_preset(
    callbacks, tab, reset_all
):
    tabs = 3
    preset_widgets = [tuple(Component() for _ in range(10)) for _ in range(tabs)]
    all_widgets = [widgets() for _ in range(tabs)]
    paste_buttons = [Component() for _ in range(tabs)]
    clipboard = Component()
    callbacks["_wire_presets"](
        all_widgets, preset_widgets, paste_buttons, clipboard, tabs
    )
    button = preset_widgets[tab][6]
    # Where each value goes: with two of the lists swapped, "(none)" went into
    # the name box and the preset dropdown was emptied.
    assert button.inputs == [preset_widgets[tab][8]]  # this tab's "Reset every tab"
    assert button.outputs == [
        *(p[7] for p in preset_widgets),  # status
        *(p[0] for p in preset_widgets),  # preset
        *(p[4] for p in preset_widgets),  # name
        clipboard,
        *paste_buttons,
        *(getattr(w, attr) for w in all_widgets for attr in ALL_ARGS.attrs),
        *(w.ad_model_classes_dropdown for w in all_widgets),
    ]

    result = button.callback(reset_all)

    # With fewer values than outputs Gradio stops with an error and the button
    # does nothing.
    assert len(result) == len(button.outputs)
    note = f"\U0001F195 {'All tabs' if reset_all else 'Tab'} reset to defaults."

    def only_reset_tabs(value):
        return [value if reset_all or t == tab else {} for t in range(tabs)]

    assert result[:tabs] == only_reset_tabs(note)
    assert result[tabs : 2 * tabs] == only_reset_tabs({"value": "(none)"})
    assert result[2 * tabs : 3 * tabs] == only_reset_tabs("")  # the name box
    # The clipboard is one for all the tabs.
    assert result[3 * tabs] == (-1, [])
    assert result[3 * tabs + 1 : 4 * tabs + 1] == [
        {"value": "\U0001F4E5 Paste settings", "interactive": False}
    ] * tabs


def test_reset_leaves_extra_tabs_disabled_like_a_fresh_setup(callbacks):
    # A fresh build starts only the first tab enabled. Reset used the schema
    # default (enabled) for every tab, so all extra tabs came back ticked.
    tabs = 3
    preset_widgets = [tuple(Component() for _ in range(10)) for _ in range(tabs)]
    callbacks["_wire_presets"](
        [widgets() for _ in range(tabs)], preset_widgets,
        [Component() for _ in range(tabs)], Component(), tabs,
    )
    count = len(ALL_ARGS.attrs)
    base = 4 * tabs + 1  # status, preset, name and paste per tab + clipboard
    enable = ALL_ARGS.attrs.index("ad_tab_enable")

    def enabled(result):
        return [result[base + t * count + enable].get("value") for t in range(tabs)]

    assert enabled(preset_widgets[0][6].callback(True)) == [True, False, False]
    # Resetting the second tab alone turns it off and leaves the others.
    assert enabled(preset_widgets[1][6].callback(False)) == [None, False, None]


@pytest.mark.parametrize("reset_all", [False, True])
def test_reset_puts_override_dropdowns_back_on_their_first_choice(callbacks, reset_all):
    # Their schema default is None, which is not one of their choices, so
    # Reset left the separate checkpoint, VAE and text encoder dropdowns blank.
    # The sampler's schema default "DPM++ 2M Karras" is no sampler name on
    # WebUI 1.9+ (the scheduler is a setting of its own): Gradio 4 showed the
    # dropdown blank. A fresh build shows the first sampler.
    tabs = 2
    preset_widgets = [tuple(Component() for _ in range(10)) for _ in range(tabs)]
    callbacks["_wire_presets"](
        [widgets() for _ in range(tabs)], preset_widgets,
        [Component() for _ in range(tabs)], Component(), tabs,
        first_sampler="DPM++ 2M",
    )
    result = preset_widgets[0][6].callback(reset_all)
    count = len(ALL_ARGS.attrs)
    base = 4 * tabs + 1  # status, preset, name and paste per tab + clipboard
    first = {
        "ad_checkpoint": "Use same checkpoint",
        "ad_vae": "Use same VAE",
        "ad_text_encoder": "Use same text encoder",
        "ad_sampler": "DPM++ 2M",
    }
    for t in range(tabs if reset_all else 1):
        restored = dict(zip(ALL_ARGS.attrs, result[base + t * count : base + (t + 1) * count]))
        for attr, value in first.items():
            assert restored[attr]["value"] == value
        assert restored["ad_use_checkpoint"]["value"] is False
        assert restored["ad_use_sampler"]["value"] is False
        assert restored["ad_scheduler"]["value"] == "Use same scheduler"
    if not reset_all:
        # The tab this reset leaves out is untouched.
        assert result[base + count + ALL_ARGS.attrs.index("ad_sampler")] == {}
    assert not any(isinstance(u, dict) and u.get("value", "") is None for u in result)
    # These are the first choices a fresh build gives the three dropdowns.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    lists = {
        node.targets[0].id: node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.List)
        and getattr(node.targets[0], "id", "") in ("ckpts", "vaes", "tes")
    }
    assert [ast.literal_eval(lists[n].elts[0]) for n in ("ckpts", "vaes", "tes")] == [
        first[a] for a in ("ad_checkpoint", "ad_vae", "ad_text_encoder")
    ]


def test_reset_is_given_the_sampler_a_fresh_build_shows():
    # The fixture never runs adui: check that it hands _wire_presets the first
    # real sampler, the one the tab's sampler dropdown shows on a fresh build.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    adui = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "adui"
    )
    call = next(
        node for node in ast.walk(adui)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_wire_presets"
    )
    first = next(k.value for k in call.keywords if k.arg == "first_sampler")
    for sampler_names, expected in ((["DPM++ 2M", "Euler a"], "DPM++ 2M"), ([], None)):
        webui_info = SimpleNamespace(sampler_names=sampler_names)
        assert eval(compile(ast.Expression(first), str(path), "eval"), {"webui_info": webui_info}) == expected
    built = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "inpainting"
    )
    built = ast.unparse(built).replace("'", '"')
    assert '["Use same sampler", *webui_info.sampler_names]' in built
    assert 'sv("ad_sampler", sampler_names[1])' in built


def test_mediapipe_face_feature_selection_has_choices(callbacks):
    result = callbacks["on_ad_model_update"](
        MEDIAPIPE_FACE_FEATURES_MODEL, ["eyes"], {}
    )
    assert result[1]["choices"] == ["eyes", "mouth", "nose"]
    assert result[1]["value"] == ["eyes"]


@pytest.mark.parametrize(
    "scenario",
    [
        ("animals.pt", "cat", False, "", ["cat"]),
        ("animals.pt", "", True, "dog", ["dog"]),
        ("custom-world.pt", "red hat,glasses", False, "", []),
    ],
)
def test_png_style_programmatic_values_restore_without_preset_helper(
    callbacks, scenario
):
    model, include, exclude, excluded, selected = scenario
    result = callbacks["on_ad_model_update"](
        model, ["face"], {"animals.pt": "animals.pt"},
        current_include=include, current_exclude=exclude,
        current_excluded=excluded,
    )
    assert result[0]["value"] == include
    assert result[0]["visible"] is ("-world" in model)
    assert result[1]["value"] == selected
    assert result[2]["value"] is exclude
    assert result[3]["value"] == excluded


@pytest.mark.parametrize("upload_kind", ["path", "named_string", "file_wrapper"])
def test_import_accepts_gradio_3_and_4_upload_values(callbacks, tmp_path, upload_kind):
    payload = '{"saved":{"ad_model":"animals.pt"}}'
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=tmp_path, delete=False
    ) as uploaded_file:
        uploaded_file.write(payload)

    class NamedString(str):
        @property
        def name(self):
            return str(self)

    uploaded = {
        "path": uploaded_file.name,
        "named_string": NamedString(uploaded_file.name),
        "file_wrapper": uploaded_file,
    }[upload_kind]
    received = []

    def import_payload(value, *, overwrite):
        received.append((value, overwrite))
        return 1, 0, []

    callbacks["import_presets_json"] = import_payload
    choices, status, _preview = callbacks["_do_import"](uploaded, True)
    assert received == [(payload, True)]
    assert choices["choices"] == ["(none)", "saved"]
    assert "added" in status


def test_import_accepts_a_file_with_a_byte_order_mark(callbacks, tmp_path):
    # Windows editors and PowerShell 5.1 can save UTF-8 with a byte-order
    # mark; the library reader accepts it, so Import must too.
    payload = '{"saved":{"ad_model":"animals.pt"}}'
    uploaded = tmp_path / "presets.json"
    uploaded.write_bytes(b"\xef\xbb\xbf" + payload.encode("utf-8"))
    received = []

    def import_payload(value, *, overwrite):
        received.append(value)
        return 1, 0, []

    callbacks["import_presets_json"] = import_payload
    _choices, status, _preview = callbacks["_do_import"](str(uploaded), False)
    assert received == [payload]
    assert "added" in status


def test_export_on_gradio_3_keeps_the_button_label(callbacks, tmp_path, monkeypatch):
    # Gradio 3 has no DownloadButton: a returned path became the plain
    # Button's label and "Exported" was reported although nothing downloaded.
    # Without a front-end step to save a file, the status still says so.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    callbacks["_DownloadButton"] = None
    callbacks["_export_js_key"] = None
    label, status = callbacks["_do_export"]()
    assert label == {}
    assert list(tmp_path.iterdir()) == []
    assert "Exported" not in status
    assert "Gradio 4" in status


def test_export_on_gradio_3_sends_the_library_to_save_in_the_browser(
    callbacks, tmp_path, monkeypatch
):
    # On AUTOMATIC1111 (Gradio 3) Export downloaded nothing. The click now
    # sends the library in the status, hidden in a comment, for the front-end
    # step to save; the button keeps its label and no file is written.
    import base64
    import re

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    callbacks["_DownloadButton"] = None
    callbacks["_export_js_key"] = "_js"
    callbacks["_EXPORT_MARK"] = "adetailer-export:"
    callbacks["export_presets_json"] = lambda: '{"saved": {"prompt": "caf\\u00e9 -->"}}'
    label, status = callbacks["_do_export"]()
    assert label == {}
    assert list(tmp_path.iterdir()) == []
    match = re.fullmatch(
        r"(✅ Exported \*\*1\*\* preset\(s\)\.)\n\n<!-- adetailer-export:([A-Za-z0-9+/=]*) -->",
        status,
    )
    assert match, status
    assert base64.b64decode(match.group(2)).decode("utf-8") == (
        '{"saved": {"prompt": "caf\\u00e9 -->"}}'
    )


def _presets_file(monkeypatch, tmp_path, case):
    """The real preset library in a folder of its own, in the state `case`."""
    from adetailer import presets

    path = tmp_path / "library" / "user_presets.json"
    path.parent.mkdir()
    monkeypatch.setattr(presets, "_PRESETS_FILE", path)
    if case != "missing":
        path.write_text('{"faces": {"ad_prompt": "smiling"}}', encoding="utf-8")
    if case == "damaged":
        path.write_text('{"faces": {"ad_prompt": "smiling"} "hands": {}}', encoding="utf-8")
    if case == "locked":
        def locked(_self):
            raise PermissionError(13, "used by another program")

        monkeypatch.setattr(Path, "read_bytes", locked)
    return {
        name: getattr(presets, name)
        for name in ("export_presets_json", "get_preset_names", "get_preset", "library_unreadable")
        if hasattr(presets, name)
    }


@pytest.mark.parametrize("gradio_4", [True, False])
@pytest.mark.parametrize("case", ["damaged", "locked", "missing", "good"])
def test_export_never_gives_an_empty_backup_of_a_library_it_cannot_read(
    callbacks, tmp_path, monkeypatch, gradio_4, case
):
    # "✅ Exported 0 preset(s)" and a file with only {} in it, as if the
    # presets were gone, while the file was there and could not be read.
    callbacks.update(_presets_file(monkeypatch, tmp_path, case))
    out = tmp_path / "temp"
    out.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(out))
    callbacks["_DownloadButton"] = object if gradio_4 else None
    callbacks["_export_js_key"] = None if gradio_4 else "_js"
    callbacks["_EXPORT_MARK"] = "adetailer-export:"

    button, status = callbacks["_do_export"]()

    if case in ("damaged", "locked"):
        assert button == {}  # nothing to download
        assert "Exported" not in status
        assert "adetailer-export:" not in status
        assert "nothing was exported" in status
        assert "user_presets.json" in status
        assert list(out.iterdir()) == []
        return
    count = 1 if case == "good" else 0
    assert f"✅ Exported **{count}** preset(s)." in status
    assert ("adetailer-export:" in status) is not gradio_4
    assert len(list(out.iterdir())) == gradio_4


@pytest.mark.parametrize("case", ["damaged", "locked", "missing", "good"])
def test_load_says_when_the_library_cannot_be_read(callbacks, tmp_path, monkeypatch, case):
    callbacks.update(_presets_file(monkeypatch, tmp_path, case))
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1, {"faces.pt": "faces.pt"},
    )

    status, *updates = preset_widgets[0][1].callback("faces")

    assert ("could not be read" in status) is (case in ("damaged", "locked"))
    assert ("not found" in status) is (case == "missing")
    if case != "good":
        assert updates == [{}] * (len(ALL_ARGS.attrs) + 1)


@pytest.mark.parametrize("case", ["damaged", "locked"])
def test_a_library_that_cannot_be_read_does_not_empty_the_preset_menus(
    callbacks, tmp_path, monkeypatch, case
):
    # Rename, Delete, Import, or just Save without a name, emptied the menu of
    # every tab, also after a browser reload, and said "not found".
    from adetailer import presets

    callbacks.update(_presets_file(monkeypatch, tmp_path, case))
    for name in ("delete_preset", "rename_preset", "save_preset", "import_presets_json", "is_valid_name"):
        callbacks[name] = getattr(presets, name)
    monkeypatch.setattr(presets, "set_aside", lambda _path: None)
    rows = [tuple(Component() for _ in range(10)) for _ in range(2)]
    for row in rows:
        row[0].choices = ["(none)", "faces"]
    callbacks["_wire_presets"](
        [widgets(), widgets()], rows, [Component(), Component()], Component(), 2,
    )
    values = [None] * len(ALL_ARGS.attrs)
    kept = [{}, {}]

    status, *menus = rows[0][2].callback("eyes", "faces", "faces")
    assert "could not be read, so nothing was renamed" in status
    assert menus == kept
    status, *menus = rows[0][3].callback("faces", "faces")
    assert "could not be read, so nothing was deleted" in status
    assert menus == kept
    status, *updates = rows[0][5].callback("", *values, "faces", "faces")
    assert "Enter a preset name" in status
    assert updates == [*kept, {}, {}]
    status, *updates = rows[0][5].callback("eyes", *values, "faces", "faces")
    assert "could not be read, so nothing was saved" in status
    assert updates == [*kept, {}, {}]
    preview = callbacks["_format_preset_preview"]("faces")
    assert "could not be read" in preview["value"]
    monkeypatch.undo()  # the uploaded file itself can be read
    monkeypatch.setitem(callbacks, "library_unreadable", lambda: True)
    monkeypatch.setitem(callbacks, "get_preset_names", list)
    monkeypatch.setitem(
        callbacks, "import_presets_json", lambda _value, *, overwrite: (0, 0, ["eyes"])
    )
    uploaded = tmp_path / "presets.json"
    uploaded.write_text('{"eyes": {}}', encoding="utf-8")
    menu, status, preview = callbacks["_do_import"](str(uploaded), False, "faces")
    assert "could not be read, so nothing was imported" in status
    assert menu == preview == {}
    assert [row[0].choices for row in rows] == [["(none)", "faces"]] * 2


def test_only_a_gradio_3_export_button_that_cannot_save_is_marked():
    # The tooltip promised a JSON download that a Gradio 3 fallback button
    # without a front-end step cannot give; button-tooltips.js tells it apart
    # by this class. With the step it downloads, and keeps the usual tooltip.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    branch = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "_DownloadButton is not None"
        and any("ad_preset_export_btn" in ast.unparse(n) for n in node.body)
    )
    for nodes in (branch.body, branch.orelse):
        call = next(
            n for s in nodes for n in ast.walk(s)
            if isinstance(n, ast.Call) and "ad_preset_export_btn" in ast.unparse(n)
        )
        assert "elem_classes" not in {k.arg for k in call.keywords}
    marked = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "_DownloadButton is None and _export_js_key is None"
        and "ad-export-unavailable" in ast.unparse(node)
    )
    assert ast.unparse(marked.body[0]) == (
        "preset_export_btn.elem_classes = ['ad-export-unavailable']"
    )


@pytest.mark.parametrize("gradio", ["3", "4", "none"])
def test_front_end_step_parameter_follows_the_gradio_version(gradio):
    # Gradio 3 names an event's front-end step `_js`, Gradio 4 `js`.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    func = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_front_end_js_key"
    )
    namespace = {"Any": object}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(path), "exec"), namespace)

    class Gradio3Event:  # Gradio 3.41: a callable object
        def __call__(self, fn, inputs=None, outputs=None, queue=None, _js=None):
            pass

    def gradio4_click(fn=None, inputs=None, outputs=None, js=None, queue=None):
        pass

    button = SimpleNamespace(
        click={"3": Gradio3Event(), "4": gradio4_click, "none": object()}[gradio]
    )
    assert namespace["_front_end_js_key"](button) == {
        "3": "_js", "4": "js", "none": None
    }[gradio]


def test_hires_only_help_says_the_tab_is_skipped_without_hires_fix():
    # The help text said the option has no effect when hires.fix is off, but
    # the tab is then skipped; it also named a pre-hires call no WebUI makes.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    call = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and any(
            k.arg == "elem_id" and "ad_apply_on_hires_only" in ast.unparse(k.value)
            for k in node.keywords
        )
    )
    info = ast.literal_eval(next(k.value for k in call.keywords if k.arg == "info"))
    assert "skipped" in info
    assert "when hires.fix is off" not in info
    assert "pre-hires" not in info
    assert not any(mark in info for mark in ("**", "`", "["))


def test_manual_mode_help_points_to_run_adetailer_on_an_image():
    # The Settings help text only offered Detection preview plus a round trip
    # through img2img with the option turned off, although "Run ADetailer on
    # an image" details a finished image while manual mode is on.
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "scripts" / "!adetailer.py").read_text(encoding="utf-8"))
    option = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_option"
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "ad_manual_mode"
    )
    assert option.args[1].func.attr == "info"
    info = ast.literal_eval(option.args[1].args[0])
    assert "'Run ADetailer on an image'" in info
    assert "Detection preview" not in info
    assert not any(mark in info for mark in ("**", "`", "["))
    # The section the text names still exists.
    ui = (root / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    assert '"Run ADetailer on an image",' in ui


def test_export_on_gradio_4_still_serves_the_file(callbacks, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    callbacks["_DownloadButton"] = object
    path, status = callbacks["_do_export"]()
    out = Path(path)
    assert out.name == "adetailer-ultimate-presets.json"
    assert tmp_path in out.parents  # Gradio serves what is under the temp folder
    assert out.read_text(encoding="utf-8") == '{"saved": {}}'
    assert "Exported" in status


def test_export_works_beside_another_users_file(callbacks, tmp_path, monkeypatch):
    # Two users of one computer: the file in /tmp belonged to the first one,
    # and every Export of the other stopped with an error.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    callbacks["_DownloadButton"] = object
    (tmp_path / "adetailer-ultimate-presets.json").mkdir()  # cannot be written
    path, status = callbacks["_do_export"]()
    assert Path(path).read_text(encoding="utf-8") == '{"saved": {}}'
    assert "Exported" in status

    # No temporary folder to write in: said, with nothing to download.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "missing"))
    button, status = callbacks["_do_export"]()
    assert button == {}
    assert "✅" not in status
    assert "Nothing was exported" in status


@pytest.mark.parametrize("gradio_4", [True, False])
def test_export_downloads_the_file_its_click_wrote(gradio_4):
    # Gradio 4's DownloadButton downloads the value it holds when clicked,
    # before the server has written this click's file: the first Export got
    # nothing (while the status said it worked) and later ones the previous
    # file. A front-end step now downloads the new value and clears it.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    click = next(
        node for node in calls
        if node.func.attr == "click"
        and getattr(node.func.value, "id", "") == "preset_export_btn"
    )
    then = next(
        node for node in calls if node.func.attr == "then" and node.func.value is click
    )
    outputs = next(k.value for k in click.keywords if k.arg == "outputs")
    assert [e.id for e in outputs.elts] == ["preset_export_btn", "preset_io_status"]
    assert [ast.unparse(k) for k in then.keywords] == [
        "queue=False", "**_export_then"
    ]
    assign = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "_export_then"
    )
    namespace = {
        "preset_export_btn": "button",
        "preset_io_status": "status",
        "_EXPORT_JS": "js",
        "_EXPORT_BLOB_JS": "blob-js",
        "_DownloadButton": object if gradio_4 else None,
        "_export_js_key": None if gradio_4 else "_js",
    }
    kwargs = eval(compile(ast.Expression(assign.value), str(path), "eval"), namespace)
    if gradio_4:
        assert kwargs == {
            "fn": None, "inputs": "button", "outputs": "button", "js": "js"
        }
    else:
        # Gradio 3 names it `_js` and rejects `js`; the step saves the file
        # the click sent in the status, and takes it out of the status.
        assert kwargs == {
            "fn": None, "inputs": "status", "outputs": "status", "_js": "blob-js"
        }
        # Without a front-end step, the same two registrations, doing nothing.
        namespace["_export_js_key"] = None
        kwargs = eval(compile(ast.Expression(assign.value), str(path), "eval"), namespace)
        assert kwargs == {"fn": None}


CN_INPAINT = "control_v11p_sd15_inpaint [ebff9138]"


@pytest.mark.parametrize(
    ("model", "module", "expected"),
    [
        # Load / Paste / infotext paste set model and module together; the
        # model's change handler runs afterwards and must keep the module.
        (CN_INPAINT, "inpaint_only+lama", "inpaint_only+lama"),
        # A module that does not fit the new model falls back to the first.
        ("control_v11p_sd15_openpose [cab727d4]", "inpaint_only+lama", "openpose"),
        (CN_INPAINT, None, "inpaint_global_harmonious"),
    ],
)
def test_controlnet_model_change_keeps_a_fitting_module(
    callbacks, model, module, expected
):
    update = callbacks["on_cn_model_update"](model, module)
    assert update["visible"] is True
    assert update["value"] == expected


_FORGE_INPAINT = ["None", "inpaint_global_harmonious", "inpaint_only", "inpaint_only+lama"]
_FORGE_OPENPOSE = ["None", "dw_openpose_full", "openpose", "openpose_full"]


@pytest.mark.parametrize(
    ("model", "module", "expected"),
    [
        # A new model on a tab without one: its default, not "None".
        (CN_INPAINT, "None", "inpaint_global_harmonious"),
        ("control_v11p_sd15_openpose [cab727d4]", "None", "openpose_full"),
        # A module that fits is kept; one that does not falls back to the default.
        (CN_INPAINT, "inpaint_only", "inpaint_only"),
        ("control_v11p_sd15_openpose [cab727d4]", "inpaint_only", "openpose_full"),
    ],
)
def test_a_forge_controlnet_model_gets_its_default_preprocessor(
    callbacks, model, module, expected
):
    # Forge, Forge Neo and reForge list "None" (the picture as it is) first:
    # choosing a model set "None", so pose, depth or inpaint models ran
    # without their preprocessor.
    choices = callbacks["cn_module_choices"]
    choices["inpaint"], choices["openpose"] = _FORGE_INPAINT, _FORGE_OPENPOSE

    update = callbacks["on_cn_model_update"](model, module)

    assert (update["visible"], update["value"]) == (True, expected)
    # "None" picked on purpose and remembered: a restart keeps it.
    kept = callbacks["on_cn_model_update"](model, "None", keep_none=True)
    assert kept["value"] == "None"


def test_controlnet_model_none_hides_the_module(callbacks):
    update = callbacks["on_cn_model_update"]("None", "inpaint_only")
    assert (update["visible"], update["value"]) == (False, "None")


@pytest.mark.parametrize(
    ("model", "module", "expected"),
    [
        ("OpenPoseXL2 [9a0c1e]", None, "openpose"),
        ("OpenPoseXL2 [9a0c1e]", "openpose_full", "openpose_full"),
        ("controlnetxlCNXL_sdxlOpenpose", "None", "openpose"),
        ("Controlnet_Tile_Realistic_v2_fp16", None, "tile_resample"),
        ("control_sd15_Inpaint_Depth_Hand_fp16", None, "depth_midas"),
        ("control_sd15_inpaint_depth_hand_fp16", None, "depth_midas"),
        ("Anime_Inpaint", "inpaint_only", "inpaint_only"),
        ("Passthrough", "openpose", "None"),
    ],
)
def test_controlnet_model_matches_its_type_in_any_case(
    callbacks, model, module, expected
):
    # The model list accepts a capitalised type (OpenPoseXL2, ..._Tile_...)
    # in any case, but the preprocessor was matched case-sensitively: the
    # module dropdown was hidden on "None", so the model got the raw crop.
    choices = callbacks["cn_module_choices"]
    choices["tile"] = ["tile_resample", "tile_colorfix"]
    choices["depth"] = ["depth_midas", "depth_hand_refiner"]
    update = callbacks["on_cn_model_update"](model, module)
    assert update["value"] == expected
    assert update["visible"] is (expected != "None")


def test_controlnet_model_change_reads_the_current_module():
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "change"
        and node.args
        and getattr(node.args[0], "id", "") == "on_cn_model_update"
    ]
    assert len(calls) == 1
    inputs = next(k.value for k in calls[0].keywords if k.arg == "inputs")
    assert isinstance(inputs, ast.List)
    assert [e.attr for e in inputs.elts] == [
        "ad_controlnet_model", "ad_controlnet_module"
    ]


class Block:
    """A Gradio block that records its settings; also a no-op layout."""

    def __init__(self, *_args, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def change(self, *_args, **_kwargs):
        return self


@pytest.mark.parametrize(
    ("saved", "expected"),
    [
        # A restored model shows its module with the saved choice.
        (
            {"ad_controlnet_model": CN_INPAINT, "ad_controlnet_module": "inpaint_only+lama"},
            (True, "inpaint_only+lama"),
        ),
        # A saved module that does not fit falls back to the model's first.
        (
            {"ad_controlnet_model": CN_INPAINT, "ad_controlnet_module": "openpose"},
            (True, "inpaint_global_harmonious"),
        ),
        # No model, or one that is gone: hidden as before, value untouched.
        ({"ad_controlnet_model": "None", "ad_controlnet_module": "inpaint_only"},
         (False, "inpaint_only")),
        ({"ad_controlnet_model": "deleted_model", "ad_controlnet_module": "x"},
         (False, "x")),
    ],
)
def test_restored_controlnet_model_shows_its_module_at_startup(saved, expected):
    # .change does not fire at the first render, so after a restart the
    # restored model's module dropdown stayed hidden with only "None" in it.
    from functools import partial

    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    names = {"controlnet", "on_cn_model_update", "elem_id", "_sv", "suffix", "ordinal"}
    nodes = [
        node for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    choices = ["inpaint_global_harmonious", "inpaint_only", "inpaint_only+lama"]
    namespace = {
        "gr": SimpleNamespace(
            update=lambda **kwargs: kwargs, Row=Block, Column=Block,
            Dropdown=Block, Slider=Block,
        ),
        "partial": partial,
        "get_cn_models": lambda: [CN_INPAINT],
        "controlnet_exists": True,
        "cn_module_choices": {"inpaint": choices},
        "default_cn_module": _default_cn_module(),
    }
    module = ast.Module(body=[source.body[0], *nodes], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    w = SimpleNamespace()

    namespace["controlnet"](w, 0, False, saved)

    visible, value = expected
    dropdown = w.ad_controlnet_module.kwargs
    assert (dropdown["visible"], dropdown["value"]) == (visible, value)
    assert dropdown["choices"] == (choices if visible else ["None"])


@pytest.mark.parametrize(
    ("saved", "schedulers", "expected"),
    [
        # A ticked old name is split as Load splits it: the WebUI ran it as
        # the sampler plus that scheduler, and a restart must keep it so.
        ((True, "DPM++ 2M Karras", "Use same scheduler"), None, ("DPM++ 2M", "Karras")),
        ((True, "DPM++ 2M SDE Exponential", "Uniform"), None,
         ("DPM++ 2M SDE", "Exponential")),
        # Everything else is restored as before.
        ((False, "DPM++ 2M Karras", "Use same scheduler"), None,
         ("DPM++ 2M", "Use same scheduler")),
        ((True, "Euler a", "Karras"), None, ("Euler a", "Karras")),
        ((True, "Use same sampler", "Karras"), None, ("Use same sampler", "Karras")),
        # Another WebUI's sampler: the first sampler, as Load shows it, with
        # the scheduler the name ended with.
        ((True, "Res Multistep", "Karras"), None, ("DPM++ 2M", "Karras")),
        ((True, "Foo Karras", "Use same scheduler"), None, ("DPM++ 2M", "Karras")),
        # As Load, a scheduler's other names are split too.
        ((True, "DPM++ 2M karras", "Uniform"), None, ("DPM++ 2M", "Karras")),
        ((True, "Euler a SGMUniform", "Uniform"), None, ("Euler a", "SGM Uniform")),
        # WebUI < 1.9 has no schedulers: nothing to split.
        ((True, "DPM++ 2M Karras", "Use same scheduler"), [],
         ("DPM++ 2M", "Use same scheduler")),
    ],
)
def test_restart_splits_a_ticked_old_sampler_name(saved, schedulers, expected, capsys):
    # Remembered settings could hold a ticked "DPM++ 2M Karras" (an older
    # preset or Reset, a pasted image). At the next start the name is not a
    # choice and fell back to the first sampler with the saved scheduler:
    # the tab silently ran DPM++ 2M with the main pass's scheduler.
    from functools import partial

    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    names = {
        "inpainting", "elem_id", "_sv", "suffix", "ordinal", "gr_interactive",
        "split_sampler_name", "_without_hash", "_same_model",
    }
    nodes = [
        node for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace = {
        "gr": SimpleNamespace(
            update=lambda **kwargs: kwargs, Row=Block, Column=Block, Group=Block,
            Dropdown=Block, Slider=Block, Checkbox=Block, Radio=Block,
        ),
        "partial": partial,
        "INPAINT_MASKED_CONTENT": INPAINT_MASKED_CONTENT,
    }
    module = ast.Module(body=[source.body[0], *nodes], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    webui_info = SimpleNamespace(
        sampler_names=["DPM++ 2M", "DPM++ 2M SDE", "Euler a"],
        scheduler_names=(
            ["Automatic", "Uniform", "Karras", "Exponential", "SGM Uniform"]
            if schedulers is None
            else schedulers
        ),
        # The label, name and aliases, as the script builds them.
        scheduler_endings=(
            [
                ["Automatic", "automatic"], ["Uniform", "uniform"],
                ["Karras", "karras"], ["Exponential", "exponential"],
                ["SGM Uniform", "sgm_uniform", "SGMUniform"],
            ]
            if schedulers is None
            else []
        ),
        checkpoints_list=[], vae_list=[], text_encoders_list=[],
    )
    use, sampler, scheduler = saved
    w = SimpleNamespace()

    namespace["inpainting"](
        w, 0, False, webui_info,
        {"ad_use_sampler": use, "ad_sampler": sampler, "ad_scheduler": scheduler},
    )

    assert (w.ad_sampler.kwargs["value"], w.ad_scheduler.kwargs["value"]) == expected
    # A ticked sampler this WebUI does not have is named in the console, as
    # Load names it in its status.
    out = capsys.readouterr().out
    # (Below WebUI 1.9 "DPM++ 2M Karras" is a sampler, missing in this list.)
    if use and (sampler in ("Res Multistep", "Foo Karras") or schedulers == []):
        assert out == (
            f"[-] ADetailer: tab 1 - saved sampler {sampler!r} is NOT in this "
            f"WebUI's samplers; uses {expected[0]!r} instead.\n"
        )
    else:
        assert "saved sampler" not in out


def _built_inpainting(saved, checkpoints=()):
    """inpainting() of aaaaaa/ui.py with Gradio blocks that record their settings."""
    from functools import partial

    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    names = {
        "inpainting", "elem_id", "_sv", "suffix", "ordinal", "gr_interactive",
        "split_sampler_name", "_without_hash", "_same_model",
    }
    nodes = [
        node for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace = {
        "gr": SimpleNamespace(
            update=lambda **kwargs: kwargs, Row=Block, Column=Block, Group=Block,
            Dropdown=Block, Slider=Block, Checkbox=Block, Radio=Block,
        ),
        "partial": partial,
        "INPAINT_MASKED_CONTENT": INPAINT_MASKED_CONTENT,
    }
    module = ast.Module(body=[source.body[0], *nodes], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    webui_info = SimpleNamespace(
        sampler_names=["Euler a"], scheduler_names=[], scheduler_endings=[],
        checkpoints_list=list(checkpoints), vae_list=[], text_encoders_list=[],
    )
    w = SimpleNamespace()
    namespace["inpainting"](w, 1, False, webui_info, saved)
    return w


@pytest.mark.parametrize(
    ("saved", "checkpoints", "expected"),
    [
        # Picked before its first load, the name had no hash yet.
        ("detail", ["main [aaaaaaaaaa]", "detail [abc1234567]"], "detail [abc1234567]"),
        # The other way round: the file was replaced or the hash cache lost.
        ("detail [abc1234567]", ["main [aaaaaaaaaa]", "detail"], "detail"),
        # In the list as saved: nothing to look for.
        ("detail", ["detail", "detail [abc1234567]"], "detail"),
        ("Use same checkpoint", ["detail"], "Use same checkpoint"),
        # Another file with the same name, or two that fit: not guessed.
        ("detail [abc1234567]", ["detail [0123456789]"], "Use same checkpoint"),
        ("detail", ["detail [abc1234567]", "detail [0123456789]"], "Use same checkpoint"),
        # Gone, or a damaged file of remembered settings.
        ("detail", ["detail v2 [abc1234567]"], "Use same checkpoint"),
        ("detail", [], "Use same checkpoint"),
        (None, ["detail"], "Use same checkpoint"),
        (5, ["detail"], "Use same checkpoint"),
    ],
)
def test_restart_finds_the_remembered_checkpoint_with_or_without_its_hash(
    saved, checkpoints, expected
):
    # The WebUI adds " [hash]" to a checkpoint's name once it first loads the
    # file: after a restart the tab silently went back to "Use same
    # checkpoint", with "Use separate checkpoint" still ticked. Load already
    # finds the file.
    w = _built_inpainting({"ad_use_checkpoint": True, "ad_checkpoint": saved}, checkpoints)

    assert w.ad_checkpoint.kwargs["value"] == expected
    assert w.ad_checkpoint.kwargs["choices"] == ["Use same checkpoint", *checkpoints]
    assert w.ad_use_checkpoint.kwargs["value"] is True


@pytest.mark.parametrize(
    ("saved", "expected"),
    [({}, "original"), ({"ad_inpaint_masked_content": "latent noise"}, "latent noise")],
)
def test_masked_content_choices_and_restart(saved, expected):
    # The WebUI's own "Masked content", in its order (the position is the
    # number the img2img pass takes); a restart keeps the remembered choice.
    w = _built_inpainting(saved)

    radio = w.ad_inpaint_masked_content.kwargs
    assert radio["choices"] == ["fill", "original", "latent noise", "latent nothing"]
    assert radio["value"] == expected
    assert radio["label"] == "Masked content 2nd"
    assert radio["elem_id"] == "script_txt2img_adetailer_ad_inpaint_masked_content_2nd"
    # One plain block of text, for the translation extensions.
    assert not any(c in radio["info"] for c in "*`[]_")


def test_masked_content_sits_between_dynamic_denoise_and_inpaint_only_masked():
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    func = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "inpainting"
    )
    order = [
        node.targets[0].attr
        for node in ast.walk(func)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Attribute)
        and getattr(node.targets[0].value, "id", "") == "w"
    ]
    order.sort(key=lambda attr: next(
        node.lineno for node in ast.walk(func)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Attribute)
        and node.targets[0].attr == attr
    ))
    at = order.index("ad_inpaint_masked_content")
    assert order[at - 1] == "ad_dynamic_denoise_power"
    assert order[at + 1] == "ad_inpaint_only_masked"


def _paste(fields, params):
    """AUTOMATIC1111's paste loop for callable infotext keys."""
    out = {}
    for component, key in fields:
        value = key(params)
        out[component] = value
    return out


@pytest.mark.parametrize(
    ("tab", "params", "expected"),
    [
        # NOT mode image pasted onto the same detector: nothing else would
        # update the visible selection, so the paste must.
        (
            0,
            {"ADetailer model": "faces.pt", "ADetailer classes exclude": "True",
             "ADetailer model classes excluded": "hand"},
            ("", True, "hand", ["hand"], ["face", "hand"]),
        ),
        # Include-mode image: its missing exclude key means include mode.
        (
            0,
            {"ADetailer model": "faces.pt", "ADetailer model classes": "face"},
            ("face", False, "", ["face"], ["face", "hand"]),
        ),
        # No class filter at all: every field goes back to its default.
        (
            1,
            {"ADetailer model 2nd": "animals.pt"},
            ("", False, "", [], ["cat", "dog"]),
        ),
        # World vocabulary lives in the free-text field, never the selection.
        (
            0,
            {"ADetailer model": "custom-world.pt",
             "ADetailer model classes": "red hat,glasses"},
            ("red hat,glasses", False, "", [], []),
        ),
    ],
)
def test_png_info_paste_restores_class_filter_and_selection(
    callbacks, tab, params, expected
):
    w = widgets()
    fields = callbacks["_class_filter_infotext_fields"](
        w, tab, {"faces.pt": "faces.pt", "animals.pt": "animals.pt"}
    )
    assert [c for c, _ in fields] == [
        w.ad_model_classes, w.ad_model_classes_exclude,
        w.ad_model_classes_excluded, w.ad_model_classes_dropdown,
    ]
    pasted = _paste(fields, params)
    include, exclude, excluded, selected, choices = expected
    assert pasted[w.ad_model_classes] == include
    assert pasted[w.ad_model_classes_exclude] is exclude
    assert pasted[w.ad_model_classes_excluded] == excluded
    assert pasted[w.ad_model_classes_dropdown]["value"] == selected
    assert pasted[w.ad_model_classes_dropdown]["choices"] == choices


@pytest.mark.parametrize("tab", [0, 1])
def test_png_info_paste_lists_a_detector_added_after_the_menu_was_built(callbacks, tab):
    # Gradio 4 shows a value that is not a choice empty; Generate used it.
    paste = callbacks["_ModelInfotextKey"](tab, {"new.pt": "folder/new.pt"})
    key = "ADetailer model" + (" 2nd" if tab else "")
    # The WebUI's "Disregard fields from pasted infotext" lists only strings.
    assert isinstance(paste, str) and paste == key

    assert paste({key: "new.pt"}) == {
        "choices": ["None", "new.pt"] if tab else ["new.pt", "None"], "value": "new.pt",
    }
    # Unknown here, "None" and an image without this tab: as before.
    assert paste({key: "missing.pt"}) == "missing.pt"
    assert paste({key: "None"}) == "None"
    assert paste({}) is None


def test_png_info_paste_lists_a_checkpoint_added_after_the_menu_was_built(callbacks):
    # Also one whose name got its hash since: Gradio 4 showed the menu empty.
    now = ["m1 [1234567890]", "new"]
    paste = callbacks["_ChoiceInfotextKey"](
        "ad_checkpoint", 1, ["Use same checkpoint", "m1"], lambda: {"checkpoint": now}
    )
    key = "ADetailer checkpoint 2nd"
    assert isinstance(paste, str) and paste == key

    assert paste({key: "m1 [1234567890]"}) == {
        "choices": ["Use same checkpoint", *now], "value": "m1 [1234567890]",
    }
    # The menu no longer has the old name: Gradio 4 showed it empty.
    assert paste({key: "m1"}) == {
        "choices": ["Use same checkpoint", *now, "m1"], "value": "m1",
    }
    assert paste({key: "missing"}) == "missing"
    assert paste({}) is None
    broken = callbacks["_ChoiceInfotextKey"]("ad_vae", 0, [], None)
    assert broken({"ADetailer VAE": "a.pt"}) == "a.pt"


@pytest.mark.parametrize(
    ("attr", "value", "kept"),
    [("ad_checkpoint", "added", "added"), ("ad_checkpoint", "m1", "m1 [1234567890]"),
     ("ad_controlnet_model", "cn_new", "cn_new")],
)
def test_load_finds_a_model_added_after_the_menu_was_built(callbacks, attr, value, kept):
    # "This WebUI does not have its checkpoint", and the main one was used.
    now = {"checkpoint": ["m1 [1234567890]", "added"]}
    callbacks["get_cn_models"] = lambda fresh=False: ["cn_new"] if fresh else []
    status, restored = _load_with_lists(
        callbacks, {"ad_model": "faces.pt", attr: value}, panel_choices=lambda: now
    )
    assert status == "✅ Loaded 'saved'."
    assert restored[attr]["value"] == kept
    assert kept in restored[attr]["choices"]


def test_a_remembered_tab_drops_the_values_the_pass_refuses(callbacks, capsys):
    saved = {
        "ad_model": "faces.pt", "ad_confidence": 50, "ad_checkpoint": None,
        "ad_denoising_strength": "0.3", "ad_prompt": "face", "later": [1],
    }
    callbacks["_drop_refused_values"](saved, 1)
    assert saved == {
        "ad_model": "faces.pt", "ad_denoising_strength": 0.3, "ad_prompt": "face",
        "later": [1],
    }
    assert "tab 2 - saved values that are not valid, the defaults are used: ad_confidence" in (
        capsys.readouterr().out
    )


def test_png_info_without_this_tab_leaves_its_class_filter_alone(callbacks):
    w = widgets()
    fields = callbacks["_class_filter_infotext_fields"](w, 1, {})
    pasted = _paste(fields, {"ADetailer model": "faces.pt"})
    assert set(pasted.values()) == {None}


def test_png_info_paste_leaves_fields_the_user_disregards(callbacks, monkeypatch):
    # "Disregard fields from pasted infotext" removes keys before the paste
    # handlers run; those fields must stay as they are, not reset to defaults.
    modules = ModuleType("modules")
    modules.shared = SimpleNamespace(
        opts=SimpleNamespace(infotext_skip_pasting=["ADetailer classes exclude"])
    )
    monkeypatch.setitem(sys.modules, "modules", modules)
    w = widgets()
    fields = callbacks["_class_filter_infotext_fields"](w, 0, {"faces.pt": "faces.pt"})
    pasted = _paste(
        fields, {"ADetailer model": "faces.pt", "ADetailer model classes": "face"}
    )
    assert pasted[w.ad_model_classes] == "face"
    assert pasted[w.ad_model_classes_exclude] is None
    assert pasted[w.ad_model_classes_excluded] == ""
    assert pasted[w.ad_model_classes_dropdown] is None


def test_each_tab_registers_the_class_filter_paste_handlers():
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    group = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "one_ui_group"
    )
    calls = {
        node.func.id
        for node in ast.walk(group)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "_class_filter_infotext_fields" in calls
    assert "_tab_infotext_fields" in calls
    source = ast.get_source_segment(path.read_text(encoding="utf-8"), group)
    assert "if attr not in _CLASS_FILTER_DEFAULTS" in source
    # Each widget is pasted once: by its callable handler, not its label too.
    assert "and attr not in _TAB_PASTE_ATTRS" in source
    attrs = next(
        node.value for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", "") == "_TAB_PASTE_ATTRS" for t in node.targets)
    )
    assert ast.literal_eval(attrs) == ("ad_tab_enable", "ad_inpaint_indices")


@pytest.mark.parametrize(
    ("tab", "params", "expected"),
    [
        # Tab 2 is in the image: it was enabled, and no indices means none.
        (1, {"ADetailer model": "face.pt", "ADetailer model 2nd": "hand.pt"}, (True, "")),
        (
            1,
            {"ADetailer model 2nd": "hand.pt", "ADetailer inpaint indices 2nd": "1,3"},
            (True, "1,3"),
        ),
        (0, {"ADetailer model": "face.pt"}, (True, "")),
        # Tab 3 is not in the image: leave it as it is.
        (2, {"ADetailer model": "face.pt", "ADetailer model 2nd": "hand.pt"}, (None, None)),
        (1, {"ADetailer model": "face.pt"}, (None, None)),
        # An image made with ADetailer lists every tab that ran: a tab that
        # is not in it did not run, so it is switched off.
        (1, {"ADetailer model": "face.pt", "ADetailer version": "26.3.0"}, (False, None)),
        (
            0,
            {"ADetailer model 2nd": "hand.pt", "ADetailer version": "26.3.0"},
            (False, None),
        ),
        # Parameters without ADetailer leave every tab as it is.
        (1, {"Steps": "20"}, (None, None)),
    ],
)
def test_png_info_paste_enables_the_tab_and_clears_old_indices(
    callbacks, tab, params, expected
):
    w = widgets()
    fields = callbacks["_tab_infotext_fields"](w, tab)
    assert [c for c, _ in fields] == [w.ad_tab_enable, w.ad_inpaint_indices]
    pasted = _paste(fields, params)
    assert (pasted[w.ad_tab_enable], pasted[w.ad_inpaint_indices]) == expected


def test_png_info_paste_of_a_two_tab_image_runs_the_second_pass(callbacks):
    # Real infotext for an image made with two enabled tabs. It never lists
    # "tab enable" and leaves out empty indices, and the WebUI keeps a field
    # whose key is missing, so tab 2 (off by default) stayed off and an old
    # "2" in its indices field stayed in place.
    from adetailer.args import ADetailerArgs

    params = {
        **ADetailerArgs(ad_model="face.pt").extra_params(),
        **ADetailerArgs(ad_model="hand.pt", ad_prompt="detailed hand").extra_params(
            suffix=" 2nd"
        ),
    }
    params = {k: str(v) for k, v in params.items()}  # parsed from text
    assert "ADetailer tab enable 2nd" not in params
    assert "ADetailer inpaint indices 2nd" not in params

    w = widgets()
    fields = [
        (getattr(w, attr), name + " 2nd")
        for attr, name in ALL_ARGS
        if attr in ("ad_model", "ad_prompt")
    ]
    fields.extend(callbacks["_tab_infotext_fields"](w, 1))
    pasted = _paste(
        [(c, k if callable(k) else (lambda p, k=k: p.get(k))) for c, k in fields],
        params,
    )
    tab = {"ad_tab_enable": False, "ad_inpaint_indices": "2"}  # before pasting
    tab.update(
        (attr, pasted[getattr(w, attr)])
        for attr in ("ad_model", "ad_prompt", "ad_tab_enable", "ad_inpaint_indices")
        if pasted[getattr(w, attr)] is not None
    )
    args = ADetailerArgs(**tab)
    assert args.ad_model == "hand.pt"
    assert not args.need_skip()
    assert args.ad_inpaint_indices == ""


def test_png_info_paste_leaves_tab_fields_the_user_disregards(callbacks, monkeypatch):
    modules = ModuleType("modules")
    modules.shared = SimpleNamespace(
        opts=SimpleNamespace(infotext_skip_pasting=["ADetailer inpaint indices 2nd"])
    )
    monkeypatch.setitem(sys.modules, "modules", modules)
    w = widgets()
    pasted = _paste(
        callbacks["_tab_infotext_fields"](w, 1), {"ADetailer model 2nd": "hand.pt"}
    )
    assert pasted[w.ad_tab_enable] is True
    assert pasted[w.ad_inpaint_indices] is None


@pytest.mark.parametrize(
    "skipped", [["ADetailer model 2nd"], ["ADetailer tab enable 2nd"]]
)
def test_png_info_paste_keeps_a_tab_whose_detector_the_user_disregards(
    callbacks, monkeypatch, skipped
):
    # A disregarded detector key is removed before pasting: its absence does
    # not mean that the tab did not run.
    modules = ModuleType("modules")
    modules.shared = SimpleNamespace(
        opts=SimpleNamespace(infotext_skip_pasting=skipped)
    )
    monkeypatch.setitem(sys.modules, "modules", modules)
    w = widgets()
    pasted = _paste(
        callbacks["_tab_infotext_fields"](w, 1),
        {"ADetailer model": "face.pt", "ADetailer version": "26.3.0"},
    )
    assert pasted[w.ad_tab_enable] is None


def test_the_master_switch_is_pasted_from_its_own_key():
    # The infotext_pasted callback in scripts/!adetailer.py adds "ADetailer
    # enable" to parameters with a detector; the switch must keep reading it
    # (a string key also keeps it in "Disregard fields from pasted infotext").
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    source = path.read_text(encoding="utf-8")
    assert 'infotext_fields.append((ad_enable, "ADetailer enable"))' in source


# YOLO-World detects the typed classes and has no NOT mode: its "Exclude
# selected (NOT)" checkbox must be hidden and off, never a visible promise of
# an inversion that does not happen. Other detectors keep NOT mode.
_WORLD_NOT = {
    "ad_model": "custom-world.pt",
    "ad_model_classes": "person",
    "ad_model_classes_exclude": True,
    "ad_model_classes_excluded": "hand",
}
# A YOLOE detector with text prompts is handled like YOLO-World.
_YOLOE_NOT = {**_WORLD_NOT, "ad_model": "yoloe-11s-seg.pt"}
_FIXED_NOT = {
    "ad_model": "animals.pt",
    "ad_model_classes": "",
    "ad_model_classes_exclude": True,
    "ad_model_classes_excluded": "dog",
}


@pytest.mark.parametrize(
    ("state", "shown"),
    [(_WORLD_NOT, False), (_YOLOE_NOT, False), (_FIXED_NOT, True)],
)
def test_detector_change_hides_not_mode_for_yolo_world(callbacks, state, shown):
    result = callbacks["on_ad_model_update"](
        state["ad_model"], [], {"animals.pt": "animals.pt"},
        current_include=state["ad_model_classes"],
        current_exclude=True,
        current_excluded=state["ad_model_classes_excluded"],
    )
    assert result[2] == {"visible": shown, "value": shown}
    # With NOT mode off, a kept excluded list went into the image's
    # parameters ("classes excluded: hand") and the preset preview.
    assert result[3]["value"] == (state["ad_model_classes_excluded"] if shown else "")
    if not shown:
        assert result[0]["value"] == "person"  # the typed vocabulary is kept


@pytest.mark.parametrize(
    ("state", "shown"),
    [(_WORLD_NOT, False), (_YOLOE_NOT, False), (_FIXED_NOT, True)],
)
def test_load_and_paste_hide_not_mode_for_yolo_world(callbacks, state, shown):
    attrs = list(ALL_ARGS.attrs)
    restored = dict(
        zip(
            attrs,
            callbacks["_restored_tab_updates"](
                state, attrs, {"animals.pt": "animals.pt"}
            )[:-1],
        )
    )
    assert restored["ad_model_classes_exclude"] == {"visible": shown, "value": shown}
    assert restored["ad_model_classes_excluded"] == {
        "value": state["ad_model_classes_excluded"] if shown else ""
    }


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("custom-world.pt", False),
        ("yoloe-11s-seg.pt", False),
        ("yoloe-11s-seg-pf.pt", True),
        ("animals.pt", True),
    ],
)
def test_png_info_paste_leaves_not_mode_off_for_yolo_world(callbacks, model, expected):
    w = widgets()
    fields = callbacks["_class_filter_infotext_fields"](w, 0, {"animals.pt": "animals.pt"})
    pasted = _paste(
        fields,
        {"ADetailer model": model, "ADetailer classes exclude": "True",
         "ADetailer model classes": "person",
         "ADetailer model classes excluded": "hand"},
    )
    assert pasted[w.ad_model_classes_exclude] is expected
    assert pasted[w.ad_model_classes_excluded] == ("hand" if expected else "")


def test_yolo_world_switch_leaves_no_excluded_classes_in_the_parameters(callbacks):
    from adetailer.args import ADetailerArgs

    result = callbacks["on_ad_model_update"](
        "custom-world.pt", ["hand"], {},
        current_include="", current_exclude=True, current_excluded="hand",
    )
    args = ADetailerArgs(
        ad_model="custom-world.pt", ad_model_classes="person,cat",
        ad_model_classes_exclude=result[2]["value"],
        ad_model_classes_excluded=result[3]["value"],
    )
    assert args.extra_params()["ADetailer model classes"] == "person,cat"
    assert "ADetailer model classes excluded" not in args.extra_params()


@pytest.mark.parametrize(("world", "shown"), [(True, False), (False, True)])
def test_saved_yolo_world_tab_starts_with_not_mode_hidden(world, shown):
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    checkbox = next(
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "attr", "") == "ad_model_classes_exclude"
    )
    keywords = {k.arg: k.value for k in checkbox.keywords}
    namespace = {"sv": lambda attr, default: True, "_is_world_saved": world}

    def evaluate(node):
        return eval(compile(ast.Expression(node), str(path), "eval"), namespace)

    assert evaluate(keywords["visible"]) is shown
    assert evaluate(keywords["value"]) is shown


@pytest.mark.parametrize(("world", "expected"), [(True, ""), (False, "hand")])
def test_saved_yolo_world_tab_starts_without_excluded_classes(world, expected):
    # Like its hidden NOT checkbox: an excluded list saved with a YOLO-World
    # detector would otherwise go into the next image's parameters.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    textbox = next(
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "attr", "") == "ad_model_classes_excluded"
    )
    keywords = {k.arg: k.value for k in textbox.keywords}
    namespace = {"sv": lambda attr, default: "hand", "_is_world_saved": world}
    value = eval(compile(ast.Expression(keywords["value"]), str(path), "eval"), namespace)
    assert value == expected


def test_load_resets_settings_an_older_preset_does_not_have(callbacks):
    # A preset saved by an older version lacks the settings added since. They
    # kept the tab's current values, so a leftover detection-number filter
    # ("2") inpainted only that detection after loading the preset.
    callbacks["get_preset"] = lambda name: {
        "ad_model": "faces.pt", "ad_prompt": "old preset", "ad_model_classes": "face",
    }
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"},
    )
    result = preset_widgets[0][1].callback("saved")[1:]
    restored = dict(zip(ALL_ARGS.attrs, result[:-1]))
    assert restored["ad_inpaint_indices"]["value"] == ""
    assert restored["ad_inpaint_masked_content"]["value"] == "original"
    assert restored["ad_detection_resolution"]["value"] == 0
    assert restored["ad_class_guard"]["value"] is False
    assert restored["ad_confidence"]["value"] == 0.3
    assert restored["ad_prompt"]["value"] == "old preset"
    assert restored["ad_model_classes"]["value"] == "face"
    assert result[-1]["value"] == ["face"]
    # "Enable this tab" is not in the preset, so it is left as it is.
    assert "value" not in restored["ad_tab_enable"]


def test_load_keeps_an_override_choice_an_older_preset_does_not_have(callbacks):
    # Presets saved before the per-pass text encoder existed have no
    # ad_text_encoder. Its schema default is None, which is not one of the
    # dropdown's choices, so Load left the dropdown blank.
    callbacks["get_preset"] = lambda name: {
        "ad_model": "faces.pt",
        "ad_checkpoint": "Use same checkpoint",
        "ad_vae": "Use same VAE",
    }
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"},
    )
    result = preset_widgets[0][1].callback("saved")[1:]
    restored = dict(zip(ALL_ARGS.attrs, result[:-1]))
    assert "value" not in restored["ad_text_encoder"]  # the tab keeps its choice
    assert restored["ad_use_text_encoder"]["value"] is False
    assert restored["ad_checkpoint"]["value"] == "Use same checkpoint"
    assert not any(
        "value" in u and u["value"] is None for u in result if isinstance(u, dict)
    )


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        ({"ad_model": "faces.pt", "ad_prompt": "old preset"}, "DPM++ 2M"),
        ({"ad_model": "faces.pt", "ad_sampler": "Euler a"}, "Euler a"),
    ],
)
def test_load_gives_a_preset_without_a_sampler_the_first_sampler(
    callbacks, preset, expected
):
    # The sampler's schema default ("DPM++ 2M Karras") is not a sampler name
    # since the WebUI split out the scheduler, so a preset without a sampler
    # left the dropdown on a choice that does not exist. A preset that names
    # its sampler keeps it.
    callbacks["get_preset"] = lambda name: dict(preset)
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"}, first_sampler="DPM++ 2M",
    )
    result = preset_widgets[0][1].callback("saved")[1:]
    restored = dict(zip(ALL_ARGS.attrs, result[:-1]))
    assert restored["ad_sampler"]["value"] == expected
    assert restored["ad_use_sampler"]["value"] is False


@pytest.mark.parametrize(
    ("sampler", "use_sampler", "names", "expected"),
    [
        # What Reset set in plus.7.x and beta 1: no sampler on WebUI 1.9+.
        ("DPM++ 2M Karras", False, ["DPM++ 2M", "Euler a"], "DPM++ 2M"),
        ("Euler a", False, ["DPM++ 2M", "Euler a"], "Euler a"),
        ("Use same sampler", False, ["DPM++ 2M", "Euler a"], "Use same sampler"),
        # A real sampler on a WebUI before 1.9.
        ("DPM++ 2M Karras", False, ["Euler a", "DPM++ 2M Karras"], "DPM++ 2M Karras"),
        # Used: the WebUI runs it as DPM++ 2M with the Karras scheduler.
        ("DPM++ 2M Karras", True, ["DPM++ 2M", "Euler a"], "DPM++ 2M Karras"),
    ],
)
def test_load_shows_a_preset_saved_after_an_older_reset_as_a_fresh_setup(
    callbacks, sampler, use_sampler, names, expected
):
    # Reset in plus.7.x and beta 1 set the schema defaults, and a preset saved
    # right afterwards kept them: Load then blanked the separate checkpoint,
    # VAE and text encoder dropdowns and put the sampler on a non-choice.
    callbacks["get_preset"] = lambda name: {
        "ad_model": "faces.pt",
        "ad_use_checkpoint": False,
        "ad_checkpoint": None,
        "ad_use_vae": False,
        "ad_vae": None,
        "ad_use_text_encoder": False,
        "ad_text_encoder": None,
        "ad_use_sampler": use_sampler,
        "ad_sampler": sampler,
    }
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"}, first_sampler=names[0], sampler_names=names,
    )
    result = preset_widgets[0][1].callback("saved")[1:]
    restored = dict(zip(ALL_ARGS.attrs, result[:-1]))
    assert restored["ad_sampler"]["value"] == expected
    assert restored["ad_use_sampler"]["value"] is use_sampler
    assert restored["ad_checkpoint"]["value"] == "Use same checkpoint"
    assert restored["ad_vae"]["value"] == "Use same VAE"
    assert restored["ad_text_encoder"]["value"] == "Use same text encoder"
    assert not any(
        "value" in u and u["value"] is None for u in result if isinstance(u, dict)
    )


_SCHEDULERS = ["Automatic", "Uniform", "Karras", "Exponential", "SGM Uniform"]


@pytest.mark.parametrize(
    ("sampler", "use_sampler", "schedulers", "expected"),
    [
        # Ticked: shown as the sampler and scheduler the WebUI runs it as.
        ("DPM++ 2M Karras", True, _SCHEDULERS, ("DPM++ 2M", "Karras")),
        ("DPM++ 2M SDE Exponential", True, _SCHEDULERS, ("DPM++ 2M SDE", "Exponential")),
        # No split into two choices: the WebUI runs its first sampler with the
        # scheduler the name ends with. Without a scheduler list: kept.
        ("Foo Karras", True, _SCHEDULERS, ("DPM++ 2M", "Karras")),
        ("DPM++ 2M Karras", True, None, ("DPM++ 2M Karras", "Use same scheduler")),
        # The WebUI takes "Uniform" off the name first, which leaves no
        # sampler ("Euler SGM"): not split as "SGM Uniform".
        ("Euler SGM Uniform", True, _SCHEDULERS, ("DPM++ 2M", "Uniform")),
        # Unchanged: a real choice, "Use same sampler", or the box unticked.
        ("Euler a", True, _SCHEDULERS, ("Euler a", "Use same scheduler")),
        ("Use same sampler", True, _SCHEDULERS, ("Use same sampler", "Use same scheduler")),
        ("DPM++ 2M Karras", False, _SCHEDULERS, ("DPM++ 2M", "Use same scheduler")),
    ],
)
def test_load_shows_a_ticked_old_sampler_name_as_sampler_and_scheduler(
    callbacks, sampler, use_sampler, schedulers, expected
):
    # With "Use separate sampler" ticked, Load kept "DPM++ 2M Karras": Gradio 4
    # WebUIs showed the dropdown empty, and after Generate and a restart the
    # tab ran DPM++ 2M with the main pass's scheduler instead of Karras.
    callbacks["get_preset"] = lambda name: {
        "ad_model": "faces.pt",
        "ad_use_sampler": use_sampler,
        "ad_sampler": sampler,
        "ad_scheduler": "Use same scheduler",
    }
    names = ["DPM++ 2M", "DPM++ 2M SDE", "Euler", "Euler a"]
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"}, first_sampler=names[0], sampler_names=names,
        scheduler_names=schedulers,
    )
    result = preset_widgets[0][1].callback("saved")[1:]
    restored = dict(zip(ALL_ARGS.attrs, result[:-1]))
    assert (restored["ad_sampler"]["value"], restored["ad_scheduler"]["value"]) == expected
    assert restored["ad_use_sampler"]["value"] is use_sampler


def _scheduler(label, name, aliases=None):
    return SimpleNamespace(label=label, name=name, aliases=aliases)


# Some schedulers of AUTOMATIC1111 1.10 and of Forge Neo, in each one's order,
# with the label, name and aliases the WebUI takes off a sampler name.
_WEBUI_SCHEDULERS = {
    "automatic1111": [
        _scheduler("Automatic", "automatic"), _scheduler("Uniform", "uniform"),
        _scheduler("Karras", "karras"), _scheduler("Exponential", "exponential"),
        _scheduler("SGM Uniform", "sgm_uniform", ["SGMUniform"]),
        _scheduler("DDIM", "ddim"), _scheduler("Beta", "beta"),
    ],
    "forge-neo": [
        _scheduler("Automatic", "automatic"), _scheduler("Karras", "karras"),
        _scheduler("Exponential", "exponential"), _scheduler("Uniform", "uniform"),
        _scheduler("SGM Uniform", "sgm_uniform", ["SGMUniform"]),
        _scheduler("DDIM", "ddim"), _scheduler("Beta", "beta"),
    ],
}
_WEBUI_SAMPLERS = ["DPM++ 2M", "DPM++ 2M SDE", "Euler", "Euler a", "DDIM", "LCM"]


def _wire_sampler_load(callbacks, schedulers):
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"}, first_sampler=_WEBUI_SAMPLERS[0],
        sampler_names=_WEBUI_SAMPLERS, scheduler_names=[x.label for x in schedulers],
        scheduler_endings=[[x.label, x.name, *(x.aliases or ())] for x in schedulers],
    )

    def load(preset):
        callbacks["get_preset"] = lambda name: {"ad_model": "faces.pt", **preset}
        status, *result = preset_widgets[0][1].callback("saved")
        restored = dict(zip(ALL_ARGS.attrs, result[:-1]))
        return status, restored["ad_sampler"]["value"], restored["ad_scheduler"]["value"]

    return load


@pytest.mark.parametrize(
    ("sampler", "use_sampler", "expected", "missing"),
    [
        # Another WebUI's sampler, an alias or a lower-case name: the WebUI
        # looks samplers up by their exact name and runs its first one.
        ("Res Multistep", True, ("DPM++ 2M", "Beta"), True),
        ("k_euler_a", True, ("DPM++ 2M", "Beta"), True),
        ("euler a", True, ("DPM++ 2M", "Beta"), True),
        (None, True, ("DPM++ 2M", "Beta"), True),
        ("Foo Karras", True, ("DPM++ 2M", "Karras"), True),
        # Names the WebUI runs: a scheduler's label, name or alias taken off.
        ("DPM++ 2M Karras", True, ("DPM++ 2M", "Karras"), False),
        ("DPM++ 2M karras", True, ("DPM++ 2M", "Karras"), False),
        ("Euler a SGMUniform", True, ("Euler a", "SGM Uniform"), False),
        ("Euler sgm_uniform", True, ("Euler", "SGM Uniform"), False),
        # One after the other, in the WebUI's order: the last one counts.
        ("DPM++ 2M SDE Exponential Karras", True, ("DPM++ 2M SDE", "Exponential"), False),
        # Unchanged: a real choice, "Use same sampler", or the box unticked.
        ("Euler a", True, ("Euler a", "Beta"), False),
        ("DDIM", True, ("DDIM", "Beta"), False),
        ("Use same sampler", True, ("Use same sampler", "Beta"), False),
        ("Res Multistep", False, ("DPM++ 2M", "Beta"), False),
    ],
)
def test_load_puts_a_ticked_sampler_this_webui_does_not_have_on_the_first_sampler(
    callbacks, sampler, use_sampler, expected, missing
):
    # A preset from another WebUI (for example "Res Multistep" from Forge Neo
    # on AUTOMATIC1111) said "Loaded" with "Use separate sampler" ticked and
    # set a sampler the dropdown does not have (Forge and Forge Neo showed it
    # empty): Generate ran the first sampler with only a console warning,
    # while the image's parameters named the missing one.
    load = _wire_sampler_load(callbacks, _WEBUI_SCHEDULERS["automatic1111"])
    status, *shown = load(
        {"ad_use_sampler": use_sampler, "ad_sampler": sampler, "ad_scheduler": "Beta"}
    )
    assert tuple(shown) == expected
    if missing:
        assert status == (
            f"⚠️ Loaded 'saved', but this WebUI does not have its sampler "
            f"'{sampler}': the tab uses \"DPM++ 2M\" there instead."
        )
    else:
        assert status == "✅ Loaded 'saved'."


def test_load_names_a_missing_sampler_with_the_other_missing_settings(callbacks):
    status, restored = _load_with_lists(callbacks, {
        "ad_model": "faces.pt", "ad_use_sampler": True, "ad_sampler": "Res Multistep",
        "ad_use_checkpoint": True, "ad_checkpoint": "not-here.safetensors",
    })
    assert status == (
        "⚠️ Loaded 'saved', but this WebUI does not have its sampler 'Res Multistep', "
        "checkpoint 'not-here.safetensors': the tab uses \"DPM++ 2M\", "
        "\"Use same …\" or \"None\" there instead."
    )
    assert restored["ad_sampler"]["value"] == "DPM++ 2M"
    assert restored["ad_checkpoint"]["value"] == "Use same checkpoint"
    # Without the sampler the text is the one of the other settings alone.
    status, _ = _load_with_lists(callbacks, {
        "ad_model": "faces.pt", "ad_checkpoint": "not-here.safetensors",
    })
    assert status.endswith("the tab uses \"Use same …\" or \"None\" there instead.")
    # A detector that is not installed comes first.
    status, restored = _load_with_lists(callbacks, {
        "ad_model": "eyes.pt", "ad_use_sampler": True, "ad_sampler": "Res Multistep",
    })
    assert status == (
        "⚠️ Loaded 'saved', but its detector 'eyes.pt' is not installed: the tab "
        "keeps its detector and classes. This WebUI also does not have its sampler "
        "'Res Multistep': the tab uses \"DPM++ 2M\" there instead."
    )
    assert restored["ad_sampler"]["value"] == "DPM++ 2M"


def _webui_runs(sampler, scheduler, schedulers):
    # modules/sd_samplers.py get_sampler_and_scheduler(convert_automatic=False)
    # of AUTOMATIC1111 1.10 and Forge Neo, which Generate runs on the pass.
    by_label = {**{x.name: x for x in schedulers}, **{x.label: x for x in schedulers}}
    found = by_label.get(scheduler, schedulers[0])
    name = sampler or _WEBUI_SAMPLERS[0]
    for x in schedulers:
        for option in [x.label, x.name, *(x.aliases or [])]:
            if name.endswith(" " + option):
                found = x
                name = name[0:-(len(option) + 1)]
                break
    known = name in _WEBUI_SAMPLERS
    return (name if known else _WEBUI_SAMPLERS[0]), found.label, known


@pytest.mark.parametrize("webui", sorted(_WEBUI_SCHEDULERS))
def test_load_shows_the_sampler_and_scheduler_the_webui_runs(callbacks, webui):
    # Every name Load accepts is one the WebUI runs as it is shown, and every
    # name it replaces is one the WebUI replaces with its first sampler.
    schedulers = _WEBUI_SCHEDULERS[webui]
    load = _wire_sampler_load(callbacks, schedulers)
    endings = [e for x in schedulers for e in (x.label, x.name, *(x.aliases or ()))]
    bases = [*_WEBUI_SAMPLERS, "Res Multistep", "k_euler_a", "Foo", "Euler SGM", "DPM++"]
    names = [
        " ".join((base, *tail))
        for base in bases
        for tail in [(), *((e,) for e in endings), *((e, f) for e in endings for f in endings)]
    ]
    kept = replaced = 0
    for name in names:
        status, *shown = load(
            {"ad_use_sampler": True, "ad_sampler": name, "ad_scheduler": "Beta"}
        )
        runs = _webui_runs(name, "Beta", schedulers)
        assert tuple(shown) == runs[:2], name
        assert status.startswith("✅" if runs[2] else "⚠️"), name
        kept += runs[2]
        replaced += not runs[2]
    # Both kinds of names are there.
    assert kept > 100
    assert replaced > 100


def test_load_is_given_the_endings_the_webui_takes_off_a_sampler_name():
    # The fixture never runs adui: check that it hands _wire_presets each
    # scheduler's label, name and aliases, from the list the WebUI uses.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert any(
        isinstance(node, ast.ImportFrom) and node.module == "aaaaaa.conditional"
        and "schedulers" in {a.name for a in node.names}
        for node in tree.body
    )
    adui = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "adui"
    )
    call = next(
        node for node in ast.walk(adui)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_wire_presets"
    )
    endings = next(k.value for k in call.keywords if k.arg == "scheduler_endings")
    schedulers = [
        _scheduler("Karras", "karras"),
        _scheduler("SGM Uniform", "sgm_uniform", ["SGMUniform"]),
        SimpleNamespace(label="Beta"),  # a WebUI whose schedulers have a label only
    ]
    value = eval(compile(ast.Expression(endings), str(path), "eval"), {"schedulers": schedulers})
    assert value == [["Karras", "karras"], ["SGM Uniform", "sgm_uniform", "SGMUniform"], ["Beta", None]]


def test_restart_and_pasting_split_a_sampler_with_the_load_rule():
    # Load, a restart and pasting all split a ticked sampler name with the
    # same rule (split_sampler_name, as the WebUI does at Generate); in beta 2
    # a restart and pasting split a scheduler's label only and kept or
    # replaced a missing sampler silently, as its known issues still say.
    root = Path(__file__).resolve().parents[1]
    texts = {
        name: (root / name).read_text(encoding="utf-8")
        for name in ("CHANGELOG.md", "aaaaaa/ui.py", "scripts/!adetailer.py")
    }
    assert texts["aaaaaa/ui.py"].count("split_sampler_name(") == 2  # def + restart
    assert texts["scripts/!adetailer.py"].count("split_sampler_name(") == 1  # paste
    for name in ("aaaaaa/ui.py", "scripts/!adetailer.py"):
        assert "Unlike Load" not in texts[name], name
    beta2 = next(
        section for section in texts["CHANGELOG.md"].split("\n## ")
        if section.startswith("v26.2.0+plus.8.beta.2")
    )
    known = beta2.split("**Known issues in this beta**")[1]
    assert "Res Multistep" in known
    assert "DPM++ 2M karras" in known


def test_load_keeps_the_override_choices_a_preset_names(callbacks):
    callbacks["get_preset"] = lambda name: {
        "ad_model": "faces.pt",
        "ad_checkpoint": "detail.safetensors",
        "ad_vae": "detail.vae.pt",
        "ad_text_encoder": "None (use detailer checkpoint's own)",
        "ad_sampler": "Euler a",
    }
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"}, first_sampler="DPM++ 2M",
        sampler_names=["DPM++ 2M", "Euler a"],
    )
    result = preset_widgets[0][1].callback("saved")[1:]
    restored = dict(zip(ALL_ARGS.attrs, result[:-1]))
    assert restored["ad_checkpoint"]["value"] == "detail.safetensors"
    assert restored["ad_vae"]["value"] == "detail.vae.pt"
    assert restored["ad_text_encoder"]["value"] == "None (use detailer checkpoint's own)"
    assert restored["ad_sampler"]["value"] == "Euler a"


@pytest.mark.parametrize("model", ["eyes.pt", 5])
def test_load_keeps_the_detector_when_the_preset_names_one_not_installed(
    callbacks, model
):
    # A preset moved with Export/Import, or whose model was deleted or
    # renamed, said "Loaded" and set a detector the dropdown does not have:
    # Generate then failed that tab and every tab after it.
    callbacks["get_preset"] = lambda name: {
        "ad_model": model, "ad_model_classes": "eyes", "ad_prompt": "detailed eyes",
    }
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"},
    )
    status, *result = preset_widgets[0][1].callback("saved")
    restored = dict(zip(ALL_ARGS.attrs, result[:-1]))

    assert status.startswith("⚠️ Loaded 'saved'")
    assert f"'{model}' is not installed" in status
    for attr in ("ad_model", "ad_model_classes", "ad_model_classes_exclude",
                 "ad_model_classes_excluded"):
        assert restored[attr] == {}
    assert result[-1] == {}  # the CLASSES selection is left alone too
    assert restored["ad_prompt"]["value"] == "detailed eyes"


@pytest.mark.parametrize("tab", [0, 1])
def test_load_reads_the_detector_folders_again_for_a_detector_added_since_the_start(
    callbacks, tab
):
    # A detector copied into the folder while the WebUI runs, before any 🔄:
    # Generate, API requests and pasted parameters found it, but Load said
    # "not installed" and left out the preset's detector and classes.
    callbacks["get_preset"] = lambda name: {
        "ad_model": "new.pt", "ad_model_classes": "face", "ad_prompt": "detailed",
    }
    mapping = {"faces.pt": "faces.pt"}
    calls = []

    def refresh():
        calls.append(1)
        mapping["new.pt"] = "faces.pt"  # in place, as refresh_model_mapping
        return list(mapping)

    dropdown = type("Dropdown", (), {})()  # weakly referenced, as a component
    dropdown.choices = ["faces.pt", "None"]
    callbacks["_MODEL_DROPDOWNS"][:] = [weakref.ref(dropdown)]
    preset_widgets = [tuple(Component() for _ in range(10)) for _ in range(2)]
    callbacks["_wire_presets"](
        [widgets(), widgets()], preset_widgets, [Component(), Component()],
        Component(), 2, mapping, refresh_models=refresh,
    )
    status, *result = preset_widgets[tab][1].callback("saved")
    restored = dict(zip(ALL_ARGS.attrs, result[:-1]))

    assert status == "✅ Loaded 'saved'."
    assert calls == [1]
    # Listed in the menu (Gradio 4 shows a value that is not a choice empty).
    names = ["faces.pt", "new.pt"]
    assert restored["ad_model"] == {
        "choices": [*names, "None"] if tab == 0 else ["None", *names],
        "value": "new.pt",
    }
    assert restored["ad_model_classes"]["value"] == "face"
    assert result[-1]["value"] == ["face"]
    assert dropdown.choices == [*names, "None"]  # and after a browser reload


@pytest.mark.parametrize("fails", [False, True])
def test_load_still_says_not_installed_when_the_folders_do_not_have_it(
    callbacks, fails
):
    callbacks["get_preset"] = lambda name: {"ad_model": "eyes.pt"}
    calls = []

    def refresh():
        calls.append(1)
        if fails:
            raise OSError("no folder")
        return ["faces.pt"]

    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"}, refresh_models=refresh,
    )
    status, *result = preset_widgets[0][1].callback("saved")

    assert "its detector 'eyes.pt' is not installed" in status
    assert calls == [1]
    assert dict(zip(ALL_ARGS.attrs, result[:-1]))["ad_model"] == {}


@pytest.mark.parametrize("model", ["faces.pt", "None"])
def test_load_does_not_read_the_folders_for_a_detector_it_knows(callbacks, model):
    callbacks["get_preset"] = lambda name: {"ad_model": model}
    calls = []
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"}, refresh_models=lambda: calls.append(1) or [],
    )
    status, *result = preset_widgets[0][1].callback("saved")

    assert status == "✅ Loaded 'saved'."
    assert calls == []
    assert dict(zip(ALL_ARGS.attrs, result[:-1]))["ad_model"] == (
        {"value": model} if model == "None"
        else {"choices": ["faces.pt", "None"], "value": model}
    )


def test_a_second_load_lists_a_detector_found_since_the_start(callbacks):
    # The first Load found new.pt and listed it in its own tab's menu; the
    # same preset loaded in the second tab sent only the value, which Gradio 4
    # (Forge, Forge Neo) shows empty in a menu built without it.
    callbacks["get_preset"] = lambda name: {"ad_model": "new.pt", "ad_prompt": "x"}
    mapping = {"faces.pt": "faces.pt"}
    calls = []

    def refresh():
        calls.append(1)
        mapping["new.pt"] = "new.pt"
        return list(mapping)

    dropdown = type("Dropdown", (), {})()
    dropdown.choices = ["faces.pt", "None"]
    callbacks["_MODEL_DROPDOWNS"][:] = [weakref.ref(dropdown)]
    preset_widgets = [tuple(Component() for _ in range(10)) for _ in range(2)]
    callbacks["_wire_presets"](
        [widgets(), widgets()], preset_widgets, [Component(), Component()],
        Component(), 2, mapping, refresh_models=refresh,
    )
    names = ["faces.pt", "new.pt"]
    for tab, choices in ((0, [*names, "None"]), (1, ["None", *names])):
        status, *result = preset_widgets[tab][1].callback("saved")
        assert status == "✅ Loaded 'saved'."
        assert dict(zip(ALL_ARGS.attrs, result[:-1]))["ad_model"] == {
            "choices": choices, "value": "new.pt",
        }
    assert calls == [1]  # the second Load knew it already


@pytest.mark.parametrize("model", ["new.pt", "faces.pt", "None"])
def test_load_lists_a_detector_generate_found_since_the_start(callbacks, model):
    # Generate, an API request or a paste found new.pt (model_mapping is
    # updated in place) before the Load: the menu still lacks it. A detector
    # the menus were built with gets the same list; "None" only its value.
    callbacks["get_preset"] = lambda name: {"ad_model": model}
    mapping = {"faces.pt": "faces.pt"}
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1, mapping,
        refresh_models=lambda: list(mapping),
    )
    mapping["new.pt"] = "new.pt"
    status, *result = preset_widgets[0][1].callback("saved")
    restored = dict(zip(ALL_ARGS.attrs, result[:-1]))

    assert status == "✅ Loaded 'saved'."
    if model != "None":
        assert restored["ad_model"] == {
            "choices": ["faces.pt", "new.pt", "None"], "value": model,
        }
    else:
        assert restored["ad_model"] == {"value": model}


@pytest.mark.parametrize(("swap", "to_all"), [(False, False), (True, False), (False, True)])
def test_paste_lists_a_detector_found_since_the_start(callbacks, swap, to_all):
    # A tab whose Load (or 🔄) listed new.pt copied to another tab, whose
    # menu was built without it: Paste, Swap and Paste into every tab list it.
    tabs = 3
    mapping = {"faces.pt": "faces.pt"}
    _, paste_buttons, _, _ = _wired_paste(callbacks, tabs, mapping)
    mapping["new.pt"] = "new.pt"
    copied = _snapshot("new.pt", "a face", True)
    here = _snapshot("faces.pt", "a hand", False)
    result = paste_buttons[2].callback(
        (0, list(copied.values())), swap, to_all, *here.values()
    )
    names = ["faces.pt", "new.pt"]
    for tab in (1, 2) if to_all else (2,):
        pasted = dict(zip(ALL_ARGS.attrs, _paste_tab(result, tab, tabs, tabs)))
        assert pasted["ad_model"] == {"choices": ["None", *names], "value": "new.pt"}
    if swap:  # the copied tab gets this tab's detector, one it was built with
        swapped = dict(zip(ALL_ARGS.attrs, _paste_tab(result, 0, tabs, tabs)))
        assert swapped["ad_model"] == {"choices": [*names, "None"], "value": "faces.pt"}


def test_load_and_paste_list_a_startup_detector_removed_and_put_back(callbacks):
    # back.pt was there at startup; its file was moved out and 🔄 rebuilt the
    # menus without it, then the file was put back. The first Load read the
    # folders and listed it in its own tab only: a second Load, or a Paste,
    # in another tab sent only the value (the detector was in the startup
    # list), which Gradio 4 (Forge, Forge Neo) shows empty in that menu.
    tabs = 3
    mapping = {"faces.pt": "faces.pt", "back.pt": "back.pt"}
    disk = ["faces.pt"]

    def refresh():
        mapping.clear()
        mapping.update({name: name for name in disk})
        return list(mapping)

    callbacks["get_preset"] = lambda name: {"ad_model": "back.pt"}
    preset_widgets = [tuple(Component() for _ in range(10)) for _ in range(tabs)]
    callbacks["_wire_presets"](
        [widgets() for _ in range(tabs)], preset_widgets,
        [Component() for _ in range(tabs)], Component(), tabs, mapping,
        refresh_models=refresh,
    )
    _, paste_buttons, _, _ = _wired_paste(callbacks, tabs, mapping)
    refresh()  # 🔄 with the file moved out
    disk.append("back.pt")  # and put back
    names = ["faces.pt", "back.pt"]
    expected = {"choices": ["None", *names], "value": "back.pt"}
    for tab in (1, 2):  # the 1st Load reads the folders, the 2nd knows it
        status, *result = preset_widgets[tab][1].callback("saved")
        assert status == "✅ Loaded 'saved'."
        assert dict(zip(ALL_ARGS.attrs, result[:-1]))["ad_model"] == expected

    copied = _snapshot("back.pt", "a face", True)
    here = _snapshot("faces.pt", "a hand", False)
    result = paste_buttons[2].callback(
        (1, list(copied.values())), False, False, *here.values()
    )
    pasted = dict(zip(ALL_ARGS.attrs, _paste_tab(result, 2, tabs, tabs)))
    assert pasted["ad_model"] == expected


@pytest.mark.parametrize(("swap", "to_all"), [(False, False), (True, False), (False, True)])
def test_paste_keeps_the_tabs_detector_when_the_copied_one_was_removed(
    callbacks, swap, to_all
):
    # Copy, then the detector file is removed and 🔄 reads the folders again:
    # the copy still names it, and Paste put it in the tab without a word, so
    # Generate failed that tab and the ones after it. As Load does, the tab
    # keeps its detector and class filter and the status says why.
    tabs = 3
    mapping = {"faces.pt": "faces.pt", "gone.pt": "gone.pt"}
    _, paste_buttons, _, _ = _wired_paste(callbacks, tabs, mapping)
    copied = _snapshot("gone.pt", "a face", True)
    copied["ad_model_classes"] = "face"
    del mapping["gone.pt"]
    here = _snapshot("faces.pt", "a hand", False)

    result = paste_buttons[2].callback(
        (0, list(copied.values())), swap, to_all, *here.values()
    )

    statuses = result[1 + tabs: 1 + 2 * tabs]
    for tab in (1, 2) if to_all else (2,):
        pasted = dict(zip(ALL_ARGS.attrs, _paste_tab(result, tab, tabs, tabs)))
        assert "value" not in pasted["ad_model"]
        assert "value" not in pasted["ad_model_classes"]
        # The rest of the copy is pasted.
        assert pasted["ad_prompt"] == {"value": "a face"}
    assert "not installed" in statuses[2]
    assert "'gone.pt'" in statuses[2]
    if swap:  # the copied tab still gets this tab's values
        swapped = dict(zip(ALL_ARGS.attrs, _paste_tab(result, 0, tabs, tabs)))
        assert swapped["ad_model"] == {"choices": ["faces.pt", "None"], "value": "faces.pt"}
        assert swapped["ad_prompt"] == {"value": "a hand"}
        assert statuses[0] == "\U0001F501 Swapped with the 3rd tab."
    # The copy itself is left as it was, for the next Paste.
    assert copied["ad_model"] == "gone.pt"


@pytest.mark.parametrize(("model", "mapping"), [
    ("None", {"faces.pt": "faces.pt"}),
    ("faces.pt", {"faces.pt": "faces.pt"}),
    # No detector list at all: nothing to check against, pasted as before.
    ("gone.pt", {}),
])
def test_paste_still_pastes_an_installed_detector_or_none(callbacks, model, mapping):
    tabs = 2
    _, paste_buttons, _, _ = _wired_paste(callbacks, tabs, mapping)
    copied = _snapshot(model, "a face", True)
    here = _snapshot("faces.pt", "a hand", False)

    result = paste_buttons[1].callback(
        (0, list(copied.values())), False, False, *here.values()
    )

    pasted = dict(zip(ALL_ARGS.attrs, _paste_tab(result, 1, tabs, tabs)))
    assert pasted["ad_model"] == (
        {"choices": ["None", *mapping], "value": model} if model in mapping
        else {"value": model}
    )
    assert "not installed" not in str(result[1 + tabs: 1 + 2 * tabs])


def test_the_preset_load_is_given_the_folder_read():
    # adui hands _wire_presets the same refresh as the 🔄 button.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    calls = [
        node for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_wire_presets"
    ]
    assert len(calls) == 1
    given = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert given.get("refresh_models") == "webui_info.refresh_models"


@pytest.mark.parametrize("wire", ["_wire_copy_paste", "_wire_presets"])
def test_paste_and_load_are_given_the_detector_list(wire):
    # adui hands Paste settings and Load the same dict the 🔄 button updates:
    # without it they paste a removed detector and miss one found since.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    calls = [
        node for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == wire
    ]
    assert len(calls) == 1
    given = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert given.get("model_mapping") == "webui_info.model_mapping"


_OVERRIDE_LISTS = {
    "checkpoint_names": ["detail [abc1234567]"],
    "vae_names": ["Automatic", "None", "detail.vae.pt"],
    "text_encoder_names": ["clip_l.safetensors"],
    "cn_model_names": ["control_v11p_sd15_inpaint [ebff9138]"],
}


def _load_with_lists(callbacks, preset, **lists):
    callbacks["get_preset"] = lambda name: dict(preset)
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"}, first_sampler="DPM++ 2M",
        sampler_names=["DPM++ 2M", "Euler a"], scheduler_names=["Automatic", "Karras"],
        **{**_OVERRIDE_LISTS, **lists},
    )
    status, *result = preset_widgets[0][1].callback("saved")
    return status, dict(zip(ALL_ARGS.attrs, result[:-1]))


@pytest.mark.parametrize(
    ("module", "loaded", "said"),
    [
        ("depth_hand_refiner", "openpose_full", True),  # only on another WebUI
        ("none", "openpose_full", False),  # AUTOMATIC1111's "no preprocessor"
        ("openpose_face", "openpose_face", False),
        ("None", "None", False),  # Forge's own: a choice of the menu
    ],
)
def test_load_puts_a_preprocessor_this_webui_does_not_have_on_the_models_own(
    callbacks, module, loaded, said
):
    # With the ControlNet model the tab already had, its .change did not run:
    # "Loaded", an empty menu, and Forge redrew the region without ControlNet.
    callbacks["cn_module_choices"] = {
        "openpose": ["None", "openpose_face", "openpose_full"],
    }
    model = "control_v11p_sd15_openpose [cab727d4]"
    status, restored = _load_with_lists(
        callbacks,
        {"ad_model": "faces.pt", "ad_controlnet_model": model, "ad_controlnet_module": module},
        cn_model_names=[model],
    )

    assert restored["ad_controlnet_model"]["value"] == model
    assert restored["ad_controlnet_module"]["value"] == loaded
    if said:
        assert status.startswith("⚠️ Loaded 'saved', but ")
        assert "ControlNet module 'depth_hand_refiner'" in status
        assert "'openpose_full'" in status
    else:
        assert status == "✅ Loaded 'saved'."


@pytest.mark.parametrize("detector", ["faces.pt", "eyes.pt"])
def test_load_puts_an_override_this_webui_does_not_have_on_its_first_choice(
    callbacks, detector
):
    # A preset moved with Export / Import named a checkpoint, VAE, text
    # encoder, scheduler and ControlNet model this WebUI does not have: Load
    # said "Loaded" and set them (Forge and Forge Neo showed the dropdowns
    # empty), Generate swapped them for the WebUI's own without a word, and
    # the image's parameters still named them.
    status, restored = _load_with_lists(callbacks, {
        "ad_model": detector, "ad_prompt": "detailed face",
        "ad_use_checkpoint": True, "ad_checkpoint": "not-here.safetensors",
        "ad_use_vae": True, "ad_vae": "not-here.vae.pt",
        "ad_use_text_encoder": True, "ad_text_encoder": "not-here-te.safetensors",
        "ad_use_sampler": True, "ad_sampler": "Euler a", "ad_scheduler": "Not A Scheduler",
        "ad_controlnet_model": "control_missing [0000]",
        "ad_controlnet_module": "openpose_full",
    })

    names = [
        "checkpoint 'not-here.safetensors'", "VAE 'not-here.vae.pt'",
        "text encoder 'not-here-te.safetensors'", "scheduler 'Not A Scheduler'",
        "ControlNet model 'control_missing [0000]'",
    ]
    assert status.startswith("⚠️ Loaded 'saved', but ")
    assert all(name in status for name in names)
    if detector == "eyes.pt":  # both warnings, the detector's first
        assert "its detector 'eyes.pt' is not installed" in status
        assert status.index("eyes.pt") < status.index("not-here.safetensors")
        assert restored["ad_model"] == {}
    else:
        assert restored["ad_model"]["value"] == "faces.pt"
    first = {
        "ad_checkpoint": "Use same checkpoint", "ad_vae": "Use same VAE",
        "ad_text_encoder": "Use same text encoder", "ad_scheduler": "Use same scheduler",
        "ad_controlnet_model": "None", "ad_controlnet_module": "None",
    }
    for attr, value in first.items():
        assert restored[attr]["value"] == value
    # The rest of the preset is applied, its "Use separate …" boxes included.
    assert restored["ad_prompt"]["value"] == "detailed face"
    assert restored["ad_use_checkpoint"]["value"] is True
    assert restored["ad_use_vae"]["value"] is True
    assert restored["ad_sampler"]["value"] == "Euler a"


@pytest.mark.parametrize(
    ("attr", "saved", "lists", "expected"),
    [
        # A checkpoint's short name gains " [hash]" once the WebUI first loads
        # it: the name saved before that is the same checkpoint, and back.
        ("ad_checkpoint", "detail", {}, "detail [abc1234567]"),
        ("ad_checkpoint", "detail [abc1234567]", {"checkpoint_names": ["detail"]}, "detail"),
        ("ad_checkpoint", "detail [abc1234567]", {}, "detail [abc1234567]"),
        # AUTOMATIC1111's ControlNet names carry a hash, Forge's do not.
        ("ad_controlnet_model", "control_v11p_sd15_inpaint", {}, "control_v11p_sd15_inpaint [ebff9138]"),
        (
            "ad_controlnet_model", "control_v11p_sd15_inpaint [ebff9138]",
            {"cn_model_names": ["control_v11p_sd15_inpaint"]}, "control_v11p_sd15_inpaint",
        ),
        # Two checkpoints of that name: left to the WebUI, as before.
        (
            "ad_checkpoint", "detail",
            {"checkpoint_names": ["detail [abc1234567]", "detail [0123456789]"]}, "detail",
        ),
        # The first choices are always there, also with nothing installed.
        ("ad_checkpoint", "Use same checkpoint", {"checkpoint_names": []}, "Use same checkpoint"),
        ("ad_vae", "None", {}, "None"),
        ("ad_vae", "detail.vae.pt", {}, "detail.vae.pt"),
        (
            "ad_text_encoder", "None (use detailer checkpoint's own)",
            {"text_encoder_names": []}, "None (use detailer checkpoint's own)",
        ),
        ("ad_scheduler", "Karras", {}, "Karras"),
        ("ad_controlnet_model", "Passthrough", {"cn_model_names": []}, "Passthrough"),
    ],
)
def test_load_keeps_an_override_this_webui_has(callbacks, attr, saved, lists, expected):
    status, restored = _load_with_lists(
        callbacks,
        {"ad_model": "faces.pt", attr: saved, "ad_controlnet_module": "inpaint_only"},
        **lists,
    )
    assert status == "✅ Loaded 'saved'."
    assert restored[attr]["value"] == expected
    assert restored["ad_controlnet_module"]["value"] == "inpaint_only"


_CLASSES_NOTE = " Without its class filter, the tab details every class."


@pytest.mark.parametrize(
    ("wrong", "named", "expected"),
    [
        ({"ad_confidence": 50}, "ad_confidence", {"ad_confidence": 0.3}),
        (
            {"ad_steps": 0, "ad_mask_merge_invert": "Join"},
            "ad_mask_merge_invert, ad_steps", {"ad_steps": 28, "ad_mask_merge_invert": "None"},
        ),
        ({"ad_prompt": ["smile"]}, "ad_prompt", {"ad_prompt": ""}),
        ({"ad_use_steps": "maybe"}, "ad_use_steps", {"ad_use_steps": False}),
        # The class filter: the menu next to it is emptied too.
        ({"ad_model_classes": ["face"]}, "ad_model_classes", {"ad_model_classes": ""}),
        (
            {"ad_model_classes_exclude": True, "ad_model_classes_excluded": {"a": 1}},
            "ad_model_classes_excluded", {"ad_model_classes_excluded": ""},
        ),
    ],
)
def test_load_leaves_out_the_values_that_are_not_valid(callbacks, wrong, named, expected):
    # A preset file written by hand: Load stopped with an error, or said
    # "Loaded" and Generate skipped the tab.
    from adetailer.args import ADetailerArgs

    status, restored = _load_with_lists(
        callbacks, {"ad_model": "faces.pt", "ad_negative_prompt": "blurry", **wrong}
    )

    assert status == (
        f"⚠️ Loaded 'saved', but left out its values that are not valid: {named}."
        + (_CLASSES_NOTE if "classes" in named else "")
    )
    values = {attr: update["value"] for attr, update in restored.items() if "value" in update}
    assert {attr: values[attr] for attr in expected} == expected
    assert values["ad_negative_prompt"] == "blurry"
    # Generate runs the tab: the browser gives the override lists' own texts.
    assert ADetailerArgs(**values).ad_model == "faces.pt"


def test_load_leaves_enable_this_tab_as_it_is_when_its_value_is_wrong(callbacks):
    status, restored = _load_with_lists(
        callbacks, {"ad_model": "faces.pt", "ad_tab_enable": "maybe"}
    )
    assert status.endswith("left out its values that are not valid: ad_tab_enable.")
    assert "value" not in restored["ad_tab_enable"]


def test_load_takes_an_empty_value_as_a_missing_one(callbacks):
    status, restored = _load_with_lists(
        callbacks,
        {"ad_model": "faces.pt", "ad_prompt": None, "ad_steps": None,
         "ad_controlnet_module": None, "ad_tab_enable": None},
    )
    assert status == "✅ Loaded 'saved'."
    assert restored["ad_prompt"]["value"] == ""
    assert restored["ad_steps"]["value"] == 28
    assert restored["ad_controlnet_module"]["value"] == "None"
    assert "value" not in restored["ad_tab_enable"]


def test_load_reads_a_value_as_generate_does(callbacks):
    # Accepted by the pass, but not of the control's own type.
    status, restored = _load_with_lists(
        callbacks,
        {"ad_model": "faces.pt", "ad_model_classes": 0, "ad_confidence": "0.5",
         "ad_model_classes_exclude": "no", "ad_inpaint_masked_content": "Fill",
         "a_key_of_a_later_version": [1]},
    )
    assert status == "✅ Loaded 'saved'."
    assert restored["ad_model_classes"]["value"] == "0"
    assert restored["ad_model_classes_exclude"]["value"] is False
    assert restored["ad_confidence"]["value"] == 0.5
    assert restored["ad_inpaint_masked_content"]["value"] == "fill"


def test_load_names_wrong_values_after_what_this_webui_does_not_have(callbacks):
    wrong = {"ad_confidence": 50, "ad_model_classes": ["face"]}
    status, restored = _load_with_lists(
        callbacks, {"ad_model": "faces.pt", "ad_vae": "gone.pt", **wrong}
    )
    assert status.startswith("⚠️ Loaded 'saved', but this WebUI does not have its VAE 'gone.pt'")
    assert status.endswith(
        " It also left out the preset's values that are not valid: "
        "ad_model_classes, ad_confidence." + _CLASSES_NOTE
    )
    # A detector that is not installed: the tab keeps its own class filter.
    status, restored = _load_with_lists(callbacks, {"ad_model": "gone.pt", **wrong})
    assert "'gone.pt' is not installed" in status
    assert status.endswith(" the preset's values that are not valid: ad_confidence.")
    assert "value" not in restored["ad_model_classes"]


@pytest.mark.parametrize(
    ("preset", "shown"),
    [
        ({"ad_prompt": None, "ad_negative_prompt": "blurry [SEP]"}, "blurry `[SEP]`"),
        ({"ad_prompt": "smile", "ad_model_classes": ["face"]}, "smile"),
        ({"ad_prompt": 5, "ad_class_prompts": {"face": "smile"}}, "**Prompt:** 5"),
        ({"ad_model": ["faces.pt"], "ad_model_classes_excluded": 7}, "**Classes (exclude):** 7"),
    ],
)
def test_the_preview_shows_a_preset_with_values_of_another_type(
    callbacks, monkeypatch, preset, shown
):
    monkeypatch.setattr("adetailer.presets.get_preset", lambda _name: dict(preset))
    preview = callbacks["_format_preset_preview"]("saved")
    assert preview["visible"] is True
    assert shown in html.unescape(preview["value"])


def test_load_does_not_take_another_file_of_the_same_name(callbacks):
    # Two different hashes are two different files: the WebUI would not run
    # the one the preset names either.
    status, restored = _load_with_lists(
        callbacks, {"ad_model": "faces.pt", "ad_checkpoint": "detail [0123456789]"}
    )
    assert status.startswith("⚠️ Loaded 'saved', but this WebUI does not have its ")
    assert "checkpoint 'detail [0123456789]'" in status
    assert restored["ad_checkpoint"]["value"] == "Use same checkpoint"


@pytest.mark.parametrize("model", ["faces.pt", "None"])
def test_load_still_sets_an_installed_detector_or_none(callbacks, model):
    callbacks["get_preset"] = lambda name: {"ad_model": model}
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"},
    )
    status, *result = preset_widgets[0][1].callback("saved")

    assert status == "✅ Loaded 'saved'."
    assert dict(zip(ALL_ARGS.attrs, result))["ad_model"] == (
        {"value": model} if model == "None"
        else {"choices": ["faces.pt", "None"], "value": model}
    )


def test_load_is_given_the_sampler_choices_a_fresh_build_shows():
    # The fixture never runs adui: check that it hands _wire_presets the real
    # samplers, the choices of the tab's sampler dropdown besides "Use same".
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    adui = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "adui"
    )
    call = next(
        node for node in ast.walk(adui)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_wire_presets"
    )
    names = next(k.value for k in call.keywords if k.arg == "sampler_names")
    webui_info = SimpleNamespace(
        sampler_names=["DPM++ 2M", "Euler a"], scheduler_names=["Automatic", "Karras"]
    )
    value = eval(compile(ast.Expression(names), str(path), "eval"), {"webui_info": webui_info})
    assert value == ["DPM++ 2M", "Euler a"]
    # And the schedulers, the choices of its scheduler dropdown besides "Use same".
    names = next(k.value for k in call.keywords if k.arg == "scheduler_names")
    value = eval(compile(ast.Expression(names), str(path), "eval"), {"webui_info": webui_info})
    assert value == ["Automatic", "Karras"]


def test_load_is_given_the_override_choices_a_fresh_build_shows():
    # The fixture never runs adui: check that it hands _wire_presets the lists
    # the checkpoint, VAE, text encoder and ControlNet dropdowns are built from.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    call = next(
        node for node in ast.walk(functions["adui"])
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_wire_presets"
    )
    keywords = {k.arg: ast.unparse(k.value) for k in call.keywords}
    assert keywords["checkpoint_names"] == "webui_info.checkpoints_list"
    assert keywords["vae_names"] == "webui_info.vae_list"
    assert keywords["text_encoder_names"] == "webui_info.text_encoders_list"
    assert keywords["cn_model_names"] == "_cn_models"
    adui = ast.unparse(functions["adui"])
    assert "_cn_models = get_cn_models()" in adui
    built = ast.unparse(functions["inpainting"]).replace("'", '"')
    assert '["Use same checkpoint", *webui_info.checkpoints_list]' in built
    assert '["Use same VAE", *webui_info.vae_list]' in built
    assert "*webui_info.text_encoders_list" in built
    built = ast.unparse(functions["controlnet"]).replace("'", '"')
    assert '["None", "Passthrough", *get_cn_models()]' in built


@pytest.mark.parametrize("exclude", [False, True])
def test_detector_change_keeps_a_class_name_in_another_case(callbacks, exclude):
    # Pasted parameters or a preset may hold "Face" for the model's "face".
    # The engine matches it, but the detector change that follows a paste or
    # Load dropped it, so every class was inpainted (in NOT mode, none excluded).
    result = callbacks["on_ad_model_update"](
        "faces.pt", ["Face"], {"faces.pt": "faces.pt"},
        current_include="" if exclude else "Face",
        current_exclude=exclude,
        current_excluded="Face" if exclude else "",
    )
    assert result[1]["value"] == ["face"]
    assert result[1]["choices"] == ["face", "hand"]
    assert result[0]["value"] == ("" if exclude else "face")
    assert result[3]["value"] == ("face" if exclude else "")


def test_detector_change_drops_an_ambiguous_or_unknown_class_name(callbacks):
    # As in the engine: an exact match wins, a name matching several classes
    # in another case and a name the model does not have are dropped.
    result = callbacks["on_ad_model_update"](
        "faces.pt", [], {"faces.pt": "faces.pt"}, current_include="Face,face,HAND",
    )
    assert result[0]["value"] == "face,hand"  # listed once
    callbacks["get_model_class_names"] = lambda path: ["Face", "face", "hand"]
    result = callbacks["on_ad_model_update"](
        "faces.pt", [], {"faces.pt": "faces.pt"},
        current_include="FACE,Face,cat,HAND",
    )
    assert result[0]["value"] == "Face,hand"
    # Without class names every requested name is kept, as before.
    callbacks["get_model_class_names"] = lambda path: []
    result = callbacks["on_ad_model_update"](
        "faces.pt", [], {"faces.pt": "faces.pt"}, current_include="Face",
    )
    assert result[0]["value"] == "Face"


@pytest.mark.parametrize("exclude", [False, True])
def test_detector_change_keeps_a_name_that_two_classes_have(callbacks, exclude):
    # As in the engine: "Hand" is every class named "hand", and the last
    # class keeps its number.
    callbacks["get_model_class_names"] = lambda path: ["hand", "face", "hand"]
    csv = "Hand,2,3"
    result = callbacks["on_ad_model_update"](
        "faces.pt", [], {"faces.pt": "faces.pt"},
        current_include="" if exclude else csv,
        current_exclude=exclude,
        current_excluded=csv if exclude else "",
    )
    assert result[1]["value"] == ["hand", "2"]
    assert result[1]["choices"] == ["hand", "face", "2"]
    assert result[0]["value"] == ("" if exclude else "hand,2")
    assert result[3]["value"] == ("hand,2" if exclude else "")


@pytest.mark.parametrize("exclude", [False, True])
def test_detector_change_keeps_a_numeric_class_id(callbacks, exclude):
    # The API may send a class id ("1" is the 2nd class, hand) and detection
    # accepts it, but the detector change that follows a paste or Load dropped
    # it, so every class was inpainted (in NOT mode, none excluded). An id the
    # detector does not have (7) is dropped, as detection drops it, and a
    # superscript digit is only an unknown name.
    csv = "1,Face,7,²"
    result = callbacks["on_ad_model_update"](
        "faces.pt", [], {"faces.pt": "faces.pt"},
        current_include="" if exclude else csv,
        current_exclude=exclude,
        current_excluded=csv if exclude else "",
    )
    assert result[1]["value"] == ["1", "face"]
    assert result[1]["choices"] == ["face", "hand", "1"]
    assert result[0]["value"] == ("" if exclude else "1,face")
    assert result[3]["value"] == ("1,face" if exclude else "")
    # The MediaPipe face features match names only: an id stays dropped.
    result = callbacks["on_ad_model_update"](
        MEDIAPIPE_FACE_FEATURES_MODEL, [], {},
        current_include="" if exclude else "1,eyes",
        current_exclude=exclude,
        current_excluded="1,eyes" if exclude else "",
    )
    assert result[1]["value"] == ["eyes"]
    assert result[0]["value"] == ("" if exclude else "eyes")
    assert result[3]["value"] == ("eyes" if exclude else "")


@pytest.mark.parametrize("exclude", [False, True])
def test_detector_change_drops_a_class_id_that_cannot_be_converted(callbacks, exclude):
    # A number that cannot be converted is dropped like an unknown name. A
    # zero-padded id is still kept as written.
    csv = "face,001," + "9" * 5000
    result = callbacks["on_ad_model_update"](
        "faces.pt", [], {"faces.pt": "faces.pt"},
        current_include="" if exclude else csv,
        current_exclude=exclude,
        current_excluded=csv if exclude else "",
    )
    assert result[1]["value"] == ["face", "001"]
    assert result[0]["value"] == ("" if exclude else "face,001")
    assert result[3]["value"] == ("face,001" if exclude else "")


def test_folder_box_is_never_saved_as_a_startup_default():
    # Settings -> Defaults -> Apply saved a path typed in "Or batch a whole
    # folder" to ui-config.json, and after a restart every single-image run
    # became a folder batch. The host skips a component with this flag.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body, i = next(
        (node.body, i)
        for node in ast.walk(tree)
        if isinstance(getattr(node, "body", None), list)
        for i, stmt in enumerate(node.body)
        if isinstance(stmt, ast.Assign)
        and ast.unparse(stmt.targets[0]) == "w.ad_apply_folder"
    )
    namespace = {
        "gr": SimpleNamespace(
            Textbox=lambda **kw: SimpleNamespace(**kw),
            Checkbox=lambda **kw: SimpleNamespace(**kw),
        ),
        "w": SimpleNamespace(),
        "eid": str,
    }
    module = ast.Module(body=body[i : i + 2], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    assert getattr(namespace["w"].ad_apply_folder, "do_not_save_to_config", False)
    # The checkboxes beside it keep the startup defaults the README documents.
    flagged = {
        ast.unparse(node.targets[0])
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]).endswith(".do_not_save_to_config")
    }
    assert "w.ad_apply_same_folder.do_not_save_to_config" not in flagged
    assert "w.ad_apply_save.do_not_save_to_config" not in flagged


def test_the_selected_preset_is_never_saved_as_a_startup_default():
    # Settings -> Defaults -> Apply saved the preset selected in the list too:
    # every start then showed one the tab had not loaded, and Delete would
    # have removed it. "Overwrite on conflict" keeps its documented default.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    group = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "one_ui_group"
    )
    body, i = next(
        (node.body, i)
        for node in ast.walk(group)
        if isinstance(getattr(node, "body", None), list)
        for i, stmt in enumerate(node.body)
        if isinstance(stmt, ast.Assign)
        and ast.unparse(stmt.targets[0]) == "preset_dropdown"
    )
    namespace = {
        "gr": SimpleNamespace(
            Dropdown=lambda **kw: SimpleNamespace(**kw), Button=lambda **kw: SimpleNamespace(**kw)
        ),
        "eid": str, "suffix": str, "n": 0, "PRESET_NONE": "(none)", "initial_presets": [],
    }
    exec(compile(ast.Module(body=body[i : i + 2], type_ignores=[]), str(path), "exec"), namespace)
    assert getattr(namespace["preset_dropdown"], "do_not_save_to_config", False) is True
    assert "preset_import_overwrite.do_not_save_to_config" not in ast.unparse(tree)


# AUTOMATIC1111 (Gradio 3): a click outside a dropdown with a search text in
# it empties the menu, and None comes in place of its value.
_EMPTIED = {
    "ad_sampler": "Use same sampler",
    "ad_scheduler": "Use same scheduler",
    "ad_controlnet_model": "None",
    "ad_controlnet_module": "openpose",  # the model's default
}


@pytest.mark.parametrize("emptied", [*_EMPTIED, "all"])
@pytest.mark.parametrize("by", ["change", "generate"])
@pytest.mark.parametrize("ticked", [False, True])
def test_a_dropdown_emptied_by_a_search_does_not_cost_the_tab(callbacks, emptied, by, ticked):
    # The whole tab was skipped, also with "Use separate sampler" off.
    from adetailer.args import ADetailerArgs

    values = {
        attr: field.default for attr, field in ADetailerArgs.__fields__.items()
        if attr in ALL_ARGS.attrs
    }
    values.update(
        ad_model="face_yolov8n.pt", ad_use_sampler=ticked, ad_sampler="Euler a",
        ad_scheduler="Karras", ad_controlnet_model="control_openpose [abc]",
        ad_controlnet_module="openpose_face",
    )
    gone = list(_EMPTIED) if emptied == "all" else [emptied]
    state = dict(values)
    if by == "change":
        for attr in gone:
            state = callbacks["on_widget_change"](state, None, attr=attr)
    else:
        given = {**values, **dict.fromkeys(gone)}
        state = callbacks["on_generate_click"]({}, *(given[a] for a in ALL_ARGS.attrs))

    args = ADetailerArgs(**state)
    assert not args.need_skip()
    expected = {**values, **{attr: _EMPTIED[attr] for attr in gone}}
    if "ad_controlnet_model" in gone and "ad_controlnet_module" in gone:
        expected["ad_controlnet_module"] = "None"  # no model, no preprocessor
    assert {attr: getattr(args, attr) for attr in _EMPTIED} == {
        attr: expected[attr] for attr in _EMPTIED
    }


def test_an_emptied_detector_menu_counts_as_none(callbacks):
    # With null the tab was left out of the list, and the next tab's settings
    # were written in the parameters as this one's.
    assert callbacks["on_widget_change"]({}, None, attr="ad_model") == {"ad_model": "None"}
    # Only the dropdowns above have a choice that means "as without it".
    for attr in ("ad_prompt", "ad_checkpoint"):
        assert callbacks["on_widget_change"]({}, None, attr=attr) == {attr: None}


def test_the_preprocessor_menu_is_hidden_when_the_controlnet_model_is_emptied(callbacks):
    update = callbacks["on_cn_model_update"](None, "openpose_full")
    assert update == {"visible": False, "choices": ["None"], "value": "None"}


def test_preset_save_delete_rename_keep_other_tabs_selection(callbacks, monkeypatch):
    # Save, Delete and Rename refresh every tab's list of presets, but they
    # also moved every tab's selection to the acting tab's preset (or to
    # "(none)" on an error), so a Delete in another tab removed the wrong one.
    disk = {"hands": {}, "eyes": {}}
    # Save also refreshes the preview of tabs showing the saved preset.
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: {})

    def rename(old, new):
        disk[new] = disk.pop(old)
        return True, ""

    callbacks.update(
        get_preset_names=lambda: sorted(disk),
        is_valid_name=lambda name: "/" not in name,
        save_preset=lambda name, state: disk.__setitem__(name, state) is None,
        delete_preset=lambda name: disk.pop(name, None) is not None,
        rename_preset=rename,
    )
    tabs = 3
    preset_widgets = [tuple(Component() for _ in range(10)) for _ in range(tabs)]
    callbacks["_wire_presets"](
        [widgets() for _ in range(tabs)], preset_widgets,
        [Component() for _ in range(tabs)], Component(), tabs,
    )
    dropdowns = [p[0] for p in preset_widgets]
    for button in (2, 3, 5):  # Rename, Delete, Save read every dropdown
        assert preset_widgets[0][button].inputs[-tabs:] == dropdowns
    values = [None] * len(ALL_ARGS.attrs)

    def chosen(result):
        return [u["value"] for u in result[1 : 1 + tabs]]

    save = preset_widgets[0][5].callback
    assert chosen(save("faces", *values, "(none)", "hands", "eyes")) == [
        "faces", "hands", "eyes",
    ]
    assert "faces" in disk
    for name in ("", "bad/name"):
        assert chosen(save(name, *values, "eyes", "hands", "(none)")) == [
            "eyes", "hands", "(none)",
        ]
    # Nothing picked in tab 2: no tab changes.
    delete = preset_widgets[1][3].callback
    assert chosen(delete("eyes", "(none)", "hands")) == ["eyes", "(none)", "hands"]
    # Deleting "eyes" in tab 2 clears it there and in tab 1, which showed it.
    result = delete("eyes", "eyes", "hands")
    assert "Deleted 'eyes'" in result[0]
    assert chosen(result) == ["(none)", "(none)", "hands"]
    assert "eyes" not in disk
    # The file cannot be written: said, and no tab changes.
    callbacks["delete_preset"] = lambda _name: False
    result = delete("faces", "hands", "hands")
    assert "Could not delete preset 'hands'" in result[0]
    assert chosen(result) == ["faces", "hands", "hands"]
    # Every tab that showed the renamed preset follows its new name.
    rename_cb = preset_widgets[1][2].callback
    assert chosen(rename_cb("hand", "hands", "hands", "faces")) == [
        "hand", "hand", "faces",
    ]
    assert chosen(rename_cb("", "faces", "hand", "hand")) == ["faces", "hand", "hand"]
    result = save("faces", *values, "(none)", "hand", "faces")
    assert len({id(u) for u in result[1 : 1 + tabs]}) == tabs
    assert all(u["choices"] == ["(none)", "faces", "hand"] for u in result[1 : 1 + tabs])


def test_a_preset_saved_with_an_emptied_menu_keeps_what_generate_uses(callbacks):
    # The preset kept null, and Load picked the first sampler of the list
    # where Generate had used the main one.
    disk = {}
    callbacks.update(
        get_preset_names=lambda: sorted(disk),
        is_valid_name=lambda _name: True,
        save_preset=lambda name, state: disk.__setitem__(name, state) is None,
    )
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"]([widgets()], preset_widgets, [Component()], Component(), 1)
    values = {
        **dict.fromkeys(ALL_ARGS.attrs, "kept"),
        **dict.fromkeys(_EMPTIED),
        "ad_model": None, "ad_controlnet_model": "control_openpose [abc]",
    }
    preset_widgets[0][5].callback("mine", *(values[a] for a in ALL_ARGS.attrs), "(none)")
    assert disk["mine"] == {
        **values, **_EMPTIED,
        "ad_model": "None", "ad_controlnet_model": "control_openpose [abc]",
    }


def test_save_over_the_selected_preset_refreshes_its_preview(callbacks, monkeypatch):
    # Saving over the preset a tab shows keeps the dropdown's value, so its
    # .change never rebuilt the preview, which kept the old contents.
    disk = {"faces": {"ad_prompt": "old face prompt", "ad_negative_prompt": ""}, "hands": {}}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    callbacks.update(
        get_preset_names=lambda: sorted(disk),
        is_valid_name=lambda name: True,
        save_preset=lambda name, state: disk.__setitem__(name, state) is None,
    )
    tabs = 3
    preset_widgets = [tuple(Component() for _ in range(10)) for _ in range(tabs)]
    callbacks["_wire_presets"](
        [widgets() for _ in range(tabs)], preset_widgets,
        [Component() for _ in range(tabs)], Component(), tabs,
    )
    save = preset_widgets[0][5]
    assert save.outputs[1 + tabs :] == [p[9] for p in preset_widgets]
    values = dict.fromkeys(ALL_ARGS.attrs)
    values.update(ad_prompt="new face prompt", ad_negative_prompt="")

    result = save.callback("faces", *values.values(), "faces", "faces", "hands")

    assert len(result) == 1 + 2 * tabs
    previews = result[1 + tabs :]
    for preview in previews[:2]:  # the acting tab and another showing "faces"
        assert preview["visible"] is True
        assert "new face prompt" in preview["value"]
        assert "old face prompt" not in preview["value"]
    assert previews[0] is not previews[1]
    assert previews[2] == {}
    # A save that fails changes no preview.
    result = save.callback("", *values.values(), "faces", "faces", "hands")
    assert result[1 + tabs :] == [{}, {}, {}]
    # The tuple built by one_ui_group ends with the preview.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    built = next(
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "preset_widgets"
    )
    assert [ast.unparse(e) for e in built.elts][9:] == ["preset_preview"]


def test_import_replacing_the_selected_preset_refreshes_its_preview(
    callbacks, monkeypatch, tmp_path
):
    # An import with "Overwrite on conflict" replaced the selected preset but
    # kept the dropdown's value, so the preview kept the old contents.
    disk = {"faces": {"ad_prompt": "old face prompt", "ad_negative_prompt": ""}}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))

    def import_payload(_value, *, overwrite):
        disk["faces"] = {"ad_prompt": "imported face prompt", "ad_negative_prompt": ""}
        return 0, 1, []

    callbacks["import_presets_json"] = import_payload
    uploaded = tmp_path / "presets.json"
    uploaded.write_text('{"faces": {}}', encoding="utf-8")

    _choices, status, preview = callbacks["_do_import"](str(uploaded), True, "faces")

    assert "replaced" in status
    assert preview["visible"] is True
    assert "imported face prompt" in preview["value"]
    # With no preset selected the preview stays hidden; an unreadable file
    # changes nothing.
    assert callbacks["_do_import"](str(uploaded), True, "(none)")[2] == {
        "value": "", "visible": False,
    }
    assert callbacks["_do_import"](str(tmp_path / "missing.json"), True, "faces")[2] == {}
    # A preview that fails does not cost the import its status.
    def broken(_name):
        raise TypeError

    monkeypatch.setitem(callbacks, "_format_preset_preview", broken)
    _choices, status, preview = callbacks["_do_import"](str(uploaded), True, "faces")
    assert "replaced" in status
    assert preview == {}
    # The upload reads the tab's dropdown and updates its preview.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    upload = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "preset_import_btn.upload"
    )
    kw = {k.arg: ast.unparse(k.value) for k in upload.keywords}
    assert kw["inputs"].endswith("preset_dropdown]")
    assert kw["outputs"].endswith("preset_preview]")


def test_guide_describes_source_folder_batches_and_the_export_fallback():
    # The Guide said folder-batch results always go to ADetailer-Inpaint and
    # that the library can be exported as a file, which is wrong with "Save
    # results in the source folder instead" and on AUTOMATIC1111 (Gradio 3).
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(
        node for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and getattr(node.target, "id", "") == "_GUIDE_SECTIONS"
    )
    sections = dict(ast.literal_eval(node.value))
    tools = next(body for title, body in sections.items() if "run-on-image" in title)
    presets = next(body for title, body in sections.items() if "Presets" in title)
    assert "always saved to the `ADetailer-Inpaint` folder" not in tools
    assert "Save results in the source folder instead" in tools
    assert "`name-ad`" in tools
    where = next(line for line in presets.splitlines() if "Where files go" in line)
    assert "Save results in the source folder instead" in where
    library = next(line for line in presets.splitlines() if "Preset library" in line)
    # Export now downloads on Gradio 3 too (AUTOMATIC1111, reForge's main
    # branch): the Guide no longer sends the user to back up the file by hand.
    assert "**export / import** the library as a file" in library
    assert "cannot download" not in library
    assert "user_presets.json" not in library


def test_guide_says_merge_joins_every_mask():
    # The Guide said Merge combines overlapping masks, but it joins every
    # mask into one region, also far-apart faces (as README and the hint say).
    from PIL import Image

    from adetailer.mask import mask_merge_invert

    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(
        node for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and getattr(node.target, "id", "") == "_GUIDE_SECTIONS"
    )
    sections = dict(ast.literal_eval(node.value))
    masks = next(body for title, body in sections.items() if "Mask preprocessing" in title)
    line = next(line for line in masks.splitlines() if "Mask merge mode" in line)
    assert "overlapping" not in line
    assert "Merge: merge all masks into one" in line
    assert "None: inpaint each mask separately" in line
    # What the Guide now says: two masks that do not touch become one.
    a = Image.new("L", (64, 64))
    a.paste(255, (2, 2, 12, 12))
    b = Image.new("L", (64, 64))
    b.paste(255, (40, 40, 60, 60))
    merged = mask_merge_invert([a, b], "Merge")
    assert len(merged) == 1
    assert merged[0].getbbox() == (2, 2, 60, 60)
    assert len(mask_merge_invert([a, b], "None")) == 2


def _guide_sections():
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(
        node for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and getattr(node.target, "id", "") == "_GUIDE_SECTIONS"
    )
    return tree, dict(ast.literal_eval(node.value))


def test_detection_resolution_help_names_the_detectors_own_size():
    # 0 runs a detector at the size stored in its checkpoint: 640 for the
    # bundled models, 1024 for some community ones. The help said 0 was a fixed
    # 640, so on a 1024 model a "higher" 768 lowered the resolution.
    tree, sections = _guide_sections()
    slider = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "Slider"
        and any(
            k.arg == "elem_id" and "ad_detection_resolution" in ast.unparse(k.value)
            for k in node.keywords
        )
    )
    info = ast.literal_eval(next(k.value for k in slider.keywords if k.arg == "info"))
    assert "(640)" not in info
    assert "own size" in info
    assert "1024" in info
    lines = [
        line for body in sections.values() for line in body.splitlines()
        if line.startswith(("- **Detection resolution", "- **Small or distant"))
    ]
    assert len(lines) == 2
    assert all("own size" in line and "default 640" not in line for line in lines)
    root = Path(__file__).resolve().parents[1]
    readme = "".join(
        (root / name).read_text(encoding="utf-8")
        for name in ("README.md", "docs/WHATS-NEW-OLDER.md")
    )
    for old in ("default inference size of 640px", "640 default", "stays at the default 640"):
        assert old not in readme


def test_guide_has_the_reference_face_and_own_prompt_recipes():
    # Two recipes with options that already exist: the same face from a
    # reference picture (Passthrough), and many pictures each with its own
    # prompt (img2img Batch + PNG info + Skip img2img), since "Run ADetailer
    # on an image" starts with an empty prompt. Plain text, as the newer lines.
    # From plus.10 beta 2 the own-prompt line names first the Settings option
    # that makes "Run ADetailer on an image" use the prompt saved in each
    # picture, and keeps the img2img Batch recipe as the other way.
    _tree, sections = _guide_sections()
    problems = next(body for title, body in sections.items() if "Fixing" in title)
    tools = next(body for title, body in sections.items() if "run-on-image" in title)
    face = next(
        line for line in problems.splitlines()
        if line.startswith("- Same face from a reference picture")
    )
    for words in ("IP-Adapter", "Passthrough", "Skip img2img", "sd-webui-controlnet"):
        assert words in face
    own = next(
        line for line in tools.splitlines()
        if line.startswith("- Many pictures, each with its own prompt")
    )
    for words in ("empty prompt", "Append png info to prompts", "Append PNG Info", "Skip img2img"):
        assert words in own
    option = "Run ADetailer on an image uses the prompt saved in the image"
    assert option in own
    assert own.index(option) < own.index("img2img → Batch")
    # Plain English: "run Run ADetailer on an image on a folder" read badly.
    assert "use Run ADetailer on an image with a folder path" in own
    assert "run Run ADetailer" not in own
    for line in (face, own):
        assert "**" not in line
        assert "`" not in line


def test_guide_says_combine_all_tabs_detects_at_each_detectors_own_size():
    # The combined preview passes no detection resolution, so every detector
    # runs at the size stored in its own file, not at a fixed default.
    _tree, sections = _guide_sections()
    lines = [
        line for body in sections.values() for line in body.splitlines()
        if line.startswith("- **Detection preview**") and "Combine all tabs" in line
    ]
    assert len(lines) == 1
    assert "default resolution" not in lines[0]
    assert "each detector's own size" in lines[0]


def test_guide_out_of_memory_line_names_max_inpaint_size():
    # The README's "CUDA out of memory" answer names "Max inpaint size": the
    # Guide tab's line must say the same.
    _tree, sections = _guide_sections()
    lines = [
        line for body in sections.values() for line in body.splitlines()
        if line.startswith("- **CUDA out of memory**")
    ]
    assert len(lines) == 1
    assert "**Max inpaint size**" in lines[0]


def test_guide_names_show_labels_and_the_gallery_previews():
    # The Guide tab names the "Show labels" switch next to the Detection
    # preview and the "Show detection previews in the results gallery"
    # setting next to the other saving options, in plain text, with the
    # same cap on the previews as the script.
    import re

    _tree, sections = _guide_sections()
    tools = next(body for title, body in sections.items() if "run-on-image" in title)
    presets = next(body for title, body in sections.items() if "Presets" in title)
    labels = [line for line in tools.splitlines() if line.startswith("- Show labels")]
    assert len(labels) == 1
    assert "Run detection preview" in labels[0]
    assert "with the labels" in labels[0]
    gallery = [
        line for line in presets.splitlines()
        if line.startswith("- Show detection previews in the results gallery")
    ]
    assert len(gallery) == 1
    for line in labels + gallery:
        assert "**" not in line and "`" not in line
    script = (
        Path(__file__).resolve().parents[1] / "scripts" / "!adetailer.py"
    ).read_text(encoding="utf-8")
    cap = re.search(r"^_GALLERY_PREVIEWS_MAX = (\d+)$", script, re.M)
    assert cap
    assert f"up to {cap.group(1)} per generation" in gallery[0]


def test_guide_says_the_preview_labels_end_with_the_share_of_the_image():
    # From plus.10 beta 1 each label of the Detection preview ends with the
    # share of the picture its box takes, the value to set on "Mask min area
    # ratio" and "Mask max area ratio". One plain line next to "Show labels",
    # with examples that are what the label helper writes.
    from adetailer.mask import bbox_ratio_label

    _tree, sections = _guide_sections()
    tools = next(body for title, body in sections.items() if "run-on-image" in title)
    lines = [
        line for line in tools.splitlines()
        if line.startswith("- Share of the image on the labels")
    ]
    assert len(lines) == 1
    line = lines[0]
    for words in (
        "#1 face 12.3%", "#1 1:face 0.90 12.3%", "Mask min area ratio",
        "Mask max area ratio", "12.3% is 0.123", "0.4% is 0.004",
        "a box at 11.68% reads 11.6%", "never rounded up",
        "as the maximum, set one step more (11.6% is 0.117)", "Show labels",
    ):
        assert words in line
    assert "**" not in line
    assert "`" not in line
    assert tools.index("- Show labels") < tools.index(line)
    assert bbox_ratio_label([0, 0, 410, 300], (1000, 1000)) == "12.3%"
    assert bbox_ratio_label([0, 0, 80, 50], (1000, 1000)) == "0.4%"
    assert bbox_ratio_label([0, 0, 400, 292], (1000, 1000)) == "11.6%"


def test_guide_names_masked_content_in_the_inpainting_section():
    _tree, sections = _guide_sections()
    inpainting = next(body for title, body in sections.items() if "Inpainting" in title)
    lines = [
        line for line in inpainting.splitlines() if line.startswith("- Masked content")
    ]
    assert len(lines) == 1
    for choice in ("Original", "fill", "latent noise", "latent nothing", "0.8"):
        assert choice in lines[0]
    assert "**" not in lines[0]
    assert "`" not in lines[0]


def test_guide_per_face_prompts_mention_more_sort_orders():
    # "More sort orders" overrides "Sort bounding boxes by" when it is not
    # Off, so the per-face [SEP] guide has to say to leave it on Off (or to
    # pick the order there).
    _tree, sections = _guide_sections()
    lines = [
        line for body in sections.values() for line in body.splitlines()
        if line.startswith("- **A different prompt or LoRA for each face**")
    ]
    assert len(lines) == 1
    assert "Position (left to right)" in lines[0]
    assert "More sort orders* on Off" in lines[0]

def test_guide_says_the_mediapipe_detectors_download_their_model_files():
    # The Guide said they work "without a model file": since plus.7 they need
    # MediaPipe's own files, downloaded on first use, so an offline machine
    # found nothing.
    from adetailer.mediapipe import _FACE_LANDMARKER_ASSET, _MODEL_DIR

    _tree, sections = _guide_sections()
    body = next(body for title, body in sections.items() if "Choosing a detector" in title)
    line = next(line for line in body.splitlines() if "`mediapipe_face_mesh`" in line)
    assert "without a model file" not in line
    assert f"adetailer/{_MODEL_DIR.name}/" in line
    assert _FACE_LANDMARKER_ASSET[0] in line
    assert "offline" in line


def test_guide_places_the_detection_tools_after_the_detection_section():
    # The Guide put them inside the Detection section, as the README did
    # before; they are separate accordions right after it.
    tree, sections = _guide_sections()
    body = next(body for title, body in sections.items() if "run-on-image" in title)
    first = body.strip().splitlines()[0]
    assert "inside each tab's" not in first
    assert "right after each tab's **Detection** section" in first
    assert "above Mask preprocessing" in first

    def title(node):
        call = node.items[0].context_expr if isinstance(node, ast.With) else None
        if (
            isinstance(call, ast.Call)
            and getattr(call.func, "attr", "") == "Accordion"
            and call.args
            and isinstance(call.args[0], ast.Constant)
        ):
            return call.args[0].value
        return None

    detection = next(node for node in ast.walk(tree) if title(node) == "Detection")
    nested = [title(node) for node in ast.walk(detection) if node is not detection]
    assert not {"Detection preview", "Run ADetailer on an image"} & set(nested)
    parent = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.With) and detection in node.body
    )
    order = [
        title(node) or [title(inner) for inner in node.body]
        for node in parent.body
        if isinstance(node, ast.With)
    ]
    assert order[:3] == [
        "Detection", ["Detection preview", "Run ADetailer on an image"], "Mask Preprocessing"
    ]


def test_guide_answers_the_beta2_questions_with_existing_options():
    # Five frequent questions are answered with what already exists: the
    # WebUI's callback order and img2img step option, model file safety, the
    # Quicksettings list and the area-ratio filters.
    tree, sections = _guide_sections()
    lines = [line for body in sections.values() for line in body.splitlines()]

    def line(start):
        found = [x for x in lines if x.startswith(start)]
        assert len(found) == 1, start
        return found[0]

    order = line("- **ADetailer and a face-swap extension")
    assert "Settings → Callbacks" in order
    assert "script_postprocess_image callback priority" in order
    assert "!adetailer.py/script_postprocess_image/AfterDetailerScript" in order
    assert "restart" in order
    steps = line("- **Why the detail pass runs fewer steps**")
    assert "steps × denoising strength" in steps
    assert "With img2img, do exactly the amount of steps the slider specifies" in steps
    assert "During img2img, do exactly the number of Steps the slider specifies" in steps
    safety = line("- **Model file safety**")
    assert "safe-unpickle" in safety and ".names.json" in safety
    assert "Bingsu/adetailer" in safety
    quick = line("- **Save images before ADetailer**")
    assert "Quicksettings list" in quick and "`ad_save_images_before`" in quick
    assert "`-ad-before`" in quick
    small = line("- **Small, distant or background faces")
    assert "Mask min area ratio" in small and "0.05 = 5%" in small
    assert "0.25, not 0.5" in small
    assert "Mask only the top k" in small and "Inpaint only these detections" in small

    # The names quoted from this extension match its code.
    script = (Path(__file__).resolve().parents[1] / "scripts" / "!adetailer.py").read_text(
        encoding="utf-8"
    )
    assert "class AfterDetailerScript(" in script
    assert 'suffix="-ad-before"' in script
    assert '"ad_save_images_before"' in script
    assert 'label="Save images before ADetailer"' in script
    ui = (Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py").read_text(
        encoding="utf-8"
    )
    for label in ("Mask min area ratio", "Mask only the top k", "Inpaint only these detections"):
        assert f'label="{label}' in ui
    # The ratio is the box area over the whole image area.
    from adetailer.mask import is_in_ratio

    assert is_in_ratio([0, 0, 50, 50], 0.25, 0.25, 100 * 100)
    assert not is_in_ratio([0, 0, 50, 50], 0.5, 1.0, 100 * 100)


def test_guide_getting_started_places_the_detector_and_names_enable_this_tab():
    # It called the detector "the first dropdown at the top of each tab" (that
    # is the Saved presets dropdown) and never named "Enable this tab", which
    # tabs 2 and later start without: its own "tab 2 = hands" did nothing.
    tree, sections = _guide_sections()
    body = next(body for title, body in sections.items() if "Getting started" in title)
    assert "first dropdown" not in body
    detector = next(line for line in body.splitlines() if "**ADetailer detector**" in line)
    assert "below the Preset library" in detector
    enable = next(line for line in body.splitlines() if "**Enable this tab**" in line)
    assert "only the 1st tab is switched on" in enable
    assert "skipped" in enable

    group = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "one_ui_group"
    )

    def widget(fragment):
        return next(
            node for node in ast.walk(group)
            if isinstance(node, ast.Call)
            and any(
                k.arg == "elem_id" and fragment == ast.unparse(k.value)
                for k in node.keywords
            )
        )

    tab_enable = widget("eid('ad_tab_enable')")
    value = next(k.value for k in tab_enable.keywords if k.arg == "value")
    assert ast.unparse(value) == "sv('ad_tab_enable', n == 0)"
    label = next(k.value for k in tab_enable.keywords if k.arg == "label")
    assert "Enable this tab" in ast.unparse(label)
    presets = widget("eid('ad_preset_dropdown')")
    paste = widget("eid('ad_paste_settings')")
    detector_dd = widget("eid('ad_model')")
    assert tab_enable.lineno < presets.lineno < paste.lineno < detector_dd.lineno


@pytest.mark.parametrize("gradio4", [False, True])
def test_saved_presets_reach_the_page_a_browser_reload_is_served(
    callbacks, monkeypatch, gradio4
):
    # A browser reload (F5) is served the page config Gradio built at startup,
    # which holds each dropdown's own choices list: a preset saved, deleted or
    # renamed afterwards was missing (or back) after F5 until a restart.
    # Gradio 3 keeps plain strings, Gradio 4 (label, value) pairs.
    def listed(*names):
        return [(n, n) for n in names] if gradio4 else list(names)

    def preset_row():
        dropdown = Component()
        dropdown.choices = listed("(none)", "saved")
        return (dropdown, *(Component() for _ in range(9)))

    disk = ["saved"]
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: {})
    callbacks["get_preset_names"] = lambda: sorted(disk)
    callbacks["is_valid_name"] = lambda name: True
    callbacks["save_preset"] = lambda name, state: disk.append(name) or True
    callbacks["delete_preset"] = lambda name: disk.remove(name) or True

    def rename(old, new):
        disk[disk.index(old)] = new
        return True, ""

    callbacks["rename_preset"] = rename
    # txt2img and img2img each wire their own tabs; a reload shows both.
    modes = []
    for _mode in ("txt2img", "img2img"):
        rows = [preset_row(), preset_row()]
        callbacks["_wire_presets"](
            [widgets(), widgets()], rows, [Component(), Component()], Component(), 2
        )
        modes.append(rows)
    dropdowns = [row[0] for rows in modes for row in rows]
    served = [dd.choices for dd in dropdowns]

    # A UI built and dropped before (the host's API builds one at startup,
    # "Reload UI" another) is not kept alive and does not break a save.
    dropped = [preset_row()]
    callbacks["_wire_presets"]([widgets()], dropped, [Component()], Component(), 1)
    probe = weakref.ref(dropped[0][0])
    del dropped
    gc.collect()
    assert probe() is None

    def check(*names):
        assert [dd.choices for dd in dropdowns] == [listed(*names)] * 4
        assert all(dd.choices is before for dd, before in zip(dropdowns, served))

    values = [None] * len(ALL_ARGS.attrs)
    modes[0][0][5].callback("faces-2", *values, "(none)", "saved")
    check("(none)", "faces-2", "saved")
    modes[1][1][2].callback("faces-3", "(none)", "faces-2")
    check("(none)", "faces-3", "saved")
    modes[1][0][3].callback("saved", "(none)")
    check("(none)", "faces-3")
    assert len(callbacks["_PRESET_DROPDOWNS"]) == 4


def test_import_reaches_the_page_a_browser_reload_is_served(callbacks, tmp_path):
    dropdown = Component()
    dropdown.choices = before = ["(none)", "saved"]
    callbacks["_wire_presets"](
        [widgets()], [(dropdown, *(Component() for _ in range(9)))],
        [Component()], Component(), 1,
    )
    callbacks["get_preset_names"] = lambda: ["imported", "saved"]
    callbacks["import_presets_json"] = lambda _value, *, overwrite: (1, 0, [])
    uploaded = tmp_path / "presets.json"
    uploaded.write_text('{"imported": {}}', encoding="utf-8")

    choices, status, _preview = callbacks["_do_import"](str(uploaded), False)

    assert "added" in status
    assert choices["choices"] == ["(none)", "imported", "saved"]
    assert dropdown.choices is before
    assert before == ["(none)", "imported", "saved"]


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-be", "utf-32"])
def test_import_accepts_a_utf16_file(callbacks, tmp_path, encoding):
    # Windows PowerShell 5.1 (">", Out-File) and Notepad's "Unicode" save
    # UTF-16; class-name sidecars were read in it, preset files were not.
    payload = '{"saved":{"ad_model":"animals.pt"}}'
    uploaded = tmp_path / "presets.json"
    uploaded.write_bytes(payload.encode(encoding))
    received = []

    def import_payload(value, *, overwrite):
        received.append(value)
        return 1, 0, []

    callbacks["import_presets_json"] = import_payload
    _choices, status, _preview = callbacks["_do_import"](str(uploaded), False)
    assert received == [payload]
    assert "added" in status


def test_import_refuses_a_file_in_another_encoding(callbacks, tmp_path):
    uploaded = tmp_path / "presets.json"
    uploaded.write_bytes('{"caf\xe9": {}}'.encode("cp1252"))
    received = []
    callbacks["import_presets_json"] = lambda value, *, overwrite: received.append(value)

    choices, status, preview = callbacks["_do_import"](str(uploaded), False)

    assert "could not read file" in status
    assert received == []
    assert (choices, preview) == ({}, {})


def test_api_default_of_a_tab_is_not_its_remembered_settings():
    # The host's API reads each script input's .value once at startup as the
    # default for a tab a request leaves out. With remembered settings, a
    # request that sent only the 1st tab (the upstream REST-API format) also
    # ran a remembered, enabled 2nd tab: a hand pass it never asked for.
    from adetailer.args import ADetailerArgs

    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    group = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "one_ui_group"
    )
    at = next(
        i for i, node in enumerate(group.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "state"
    )
    code = compile(ast.Module(body=group.body[at : at + 2], type_ignores=[]), str(path), "exec")

    class State:
        # Gradio 3.41 and 4.40: a callable value is called once for .value (what
        # the API reads) and attached as a page-load event (what the UI gets).
        def __init__(self, value):
            self.load_fn = value
            self.value = value()

    remembered = [
        {"ad_model": "face_yolov8n.pt", "ad_tab_enable": True, "ad_prompt": "smile"},
        {"ad_model": "hand_yolov8n.pt", "ad_tab_enable": True, "ad_prompt": "hand"},
    ]
    models = ["face_yolov8n.pt", "hand_yolov8n.pt"]

    def build(n, saved):
        namespace = {
            "gr": SimpleNamespace(State=State),
            "state_init": lambda _w: dict(remembered[n]),
            "w": None,
            "n": n,
            "saved": saved,
            "model_choices": [*models, "None"] if n == 0 else ["None", *models],
        }
        exec(code, namespace)
        return namespace["state"]

    states = [build(n, remembered[n]) for n in range(2)]
    # A page load still gives the UI the restored settings.
    assert [s.load_fn() for s in states] == remembered
    # The host fills what the request leaves out with each input's .value.
    request = [True, False, {"ad_model": "face_yolov8n.pt"}]
    args = [*request, *[False, False, *(s.value for s in states)][len(request) :]]
    tabs = [ADetailerArgs(**a) for a in args if isinstance(a, dict)]
    assert [t.ad_model for t in tabs if not t.need_skip()] == ["face_yolov8n.pt"]
    # A request with no tab at all runs a fresh setup's 1st tab.
    first = ADetailerArgs(**states[0].value)
    assert (first.ad_model, first.ad_tab_enable, first.ad_prompt) == ("face_yolov8n.pt", True, "")
    # With nothing remembered, the fresh build's own values, as before.
    assert build(1, {}).value == remembered[1]


@pytest.mark.parametrize(
    ("field", "low", "high", "default"),
    [
        ("ad_x_offset", -512, 512, 0),
        ("ad_y_offset", -512, 512, 0),
        ("ad_dilate_erode", -256, 256, 4),
        ("ad_mask_blur", 0, 256, 4),
        ("ad_inpaint_only_masked_padding", 0, 512, 32),
    ],
)
def test_mask_sliders_reach_the_higher_limits(field, low, high, default):
    # The offsets stopped at 200, erosion / dilation at 128, the blur at 64 and
    # the padding at 256: too little on large pictures.
    from adetailer.args import ADetailerArgs

    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    sliders = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "Slider"
        and any(
            k.arg == "elem_id" and f"'{field}'" in ast.unparse(k.value)
            for k in node.keywords
        )
    ]
    assert len(sliders) == 1
    kw = {k.arg: k.value for k in sliders[0].keywords}
    step = ast.literal_eval(kw["step"])
    assert (ast.literal_eval(kw["minimum"]), ast.literal_eval(kw["maximum"])) == (low, high)
    # Both ends sit on the slider's step, and the default is unchanged.
    assert low % step == 0
    assert high % step == 0
    assert ast.literal_eval(kw["value"].args[1]) == default
    assert getattr(ADetailerArgs(ad_model="face_yolov8n.pt"), field) == default
    # A tab's values, from the sliders, the API, a pasted image, a preset or
    # remembered settings, are checked by ADetailerArgs when it runs: it takes
    # the whole new range.
    for value in (low, high):
        tab = ADetailerArgs(ad_model="face_yolov8n.pt", **{field: value})
        assert getattr(tab, field) == value


def test_the_export_button_is_spelled_export():
    # The button read "Esport", a typo, on every WebUI. Both branches (Gradio
    # 4's DownloadButton and Gradio 3's Button) now read "Export".
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    labels = [
        kw.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and "ad_preset_export_btn" in ast.unparse(node)
        for kw in node.keywords
        if kw.arg in {"label", "value"} and isinstance(kw.value, ast.Constant)
    ]
    assert labels == ["\U0001F4E4 Export", "\U0001F4E4 Export"]


def test_guide_explains_the_prompt_token_with_words():
    _tree, sections = _guide_sections()
    tokens = next(body for title, body in sections.items() if "Special tokens" in title)
    line = next(line for line in tokens.splitlines() if line.startswith("- [PROMPT=eyes,hair]"))
    for words in ("[PROMPT=-dress]", "underscore", "LoRAs", "no part matches"):
        assert words in line
    # Plain text: no new inline markdown and no tag the renderer would eat.
    assert not any(mark in line for mark in ("**", "`", "<", "_"))


def test_guide_says_the_script_menu_hides_the_gallery_previews():
    _tree, sections = _guide_sections()
    line = next(
        line
        for body in sections.values()
        for line in body.splitlines()
        if line.startswith("- Show detection previews in the results gallery")
    )
    assert "not shown while a script of the Script menu" in line
    assert not any(mark in line for mark in ("**", "`"))


def test_preset_preview_flags_the_prompt_token_with_words(callbacks, monkeypatch):
    disk = {"eyes": {"ad_prompt": "close-up, [PROMPT=eyes,-dress]", "ad_negative_prompt": ""}}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    value = callbacks["_format_preset_preview"]("eyes")["value"]
    assert "close-up, `[PROMPT=eyes,-dress]`" in value
    assert "tokens will be expanded" in value


def test_the_panel_uses_a_preset_name_with_spaces_as_it_is(callbacks, monkeypatch):
    # From a file written by hand: the preview said "not found on disk", and
    # Delete asked for a name without the spaces.
    disk = {" face ": {"ad_prompt": "smiling"}}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    assert "smiling" in callbacks["_format_preset_preview"](" face ")["value"]
    callbacks["get_preset_names"] = lambda: sorted(disk)
    callbacks["delete_preset"] = lambda name: disk.pop(name, None) is not None
    rows = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"]([widgets()], rows, [Component()], Component(), 1)
    assert "Deleted" in rows[0][3].callback(" face ")[0]
    assert disk == {}


def test_preset_preview_says_nothing_of_an_unclosed_prompt_token(callbacks, monkeypatch):
    # "[PROMPT=eyes" with no "]" is plain text at generation time.
    disk = {"eyes": {"ad_prompt": "close-up, [PROMPT=eyes", "ad_negative_prompt": ""}}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    value = callbacks["_format_preset_preview"]("eyes")["value"]
    assert "close-up, [PROMPT=eyes" in html.unescape(value)
    assert "`" not in value
    assert "will be expanded" not in value


@pytest.mark.parametrize(
    "key", ["ad_prompt", "ad_negative_prompt", "ad_model", "ad_model_classes",
            "ad_model_classes_excluded"],
)
@pytest.mark.parametrize(
    "text",
    ["![x](https://example.com/p.gif)", "a\n![x][r]\n\n[r]: https://example.com/p.gif",
     "<img src=https://example.com/q.gif>", "<style>body{display:none}</style>",
     "![SEP](https://example.com/p.gif)", "[PROMPT=<img src=x>]"],
)
def test_preset_preview_shows_a_preset_s_markup_as_text(callbacks, monkeypatch, key, text):
    # A preset can come from someone else's library, and Gradio's sanitizer
    # keeps images: the browser called that server as soon as the preset was
    # picked in the menu, before Load.
    disk = {"eyes": {key: text}}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    value = callbacks["_format_preset_preview"]("eyes")["value"]
    assert "<" not in value and ">" not in value
    assert "![" not in value


def test_preset_preview_shows_the_class_of_a_class_prompt_as_text(callbacks, monkeypatch):
    disk = {"eyes": {"ad_class_prompts": "<img src=x>:blue eyes\n![a](b):red eyes"}}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    value = callbacks["_format_preset_preview"]("eyes")["value"]
    assert "![" not in value and "<" not in value
    assert "- **Class-specific prompts:** <img src=x>, ![a](b)" in html.unescape(value)


def test_preset_preview_shows_the_name_of_a_preset_as_text(callbacks, monkeypatch):
    # "!", "[", "]", "(" and ")" are all allowed in a preset name.
    disk = {"a![x](y.gif)": {"ad_model": "face_yolov8n.pt"}}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    assert "![" not in callbacks["_format_preset_preview"]("a![x](y.gif)")["value"]
    assert "![" not in callbacks["_format_preset_preview"]("b![x](y.gif)")["value"]


def test_preset_preview_keeps_the_text_of_an_ordinary_preset(callbacks, monkeypatch):
    disk = {"eyes": {
        "ad_model": "face_yolov8n.pt", "ad_model_classes": "face,hand",
        "ad_prompt": "[SEP] detailed eyes, <lora:eyes:0.8>!",
        "ad_negative_prompt": "[PROMPT=eyes], blurry",
    }}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    assert callbacks["_format_preset_preview"]("eyes")["value"].splitlines() == [
        "**Preview — eyes**",
        # "_" is written as its character reference, which shows as "_".
        "- **Detector:** face&#95;yolov8n.pt",
        "- **Classes (include):** face,hand",
        # Shown as typed (the preview dropped the LoRA's angle brackets).
        "- **Prompt:** `[SEP]` detailed eyes, &lt;lora:eyes:0.8&gt;!",
        "- **Negative:** `[PROMPT=eyes]`, blurry",
        "- _`[SEP]` / `[PROMPT]` tokens will be expanded against the main prompt"
        " at generation time._",
    ]


def test_preset_preview_shows_a_token_with_a_lora_as_typed(callbacks, monkeypatch):
    # Between backticks the escaped < and > would show as "&lt;" and "&gt;".
    disk = {"eyes": {"ad_prompt": "[PROMPT=<lora:eyes:1>], [PROMPT=hair]"}}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    value = callbacks["_format_preset_preview"]("eyes")["value"]
    assert "&lt;lora:eyes:1&gt;" in value
    assert (
        "- **Prompt:** [PROMPT=<lora:eyes:1>], `[PROMPT=hair]`\n" in html.unescape(value)
    )
    assert "tokens will be expanded" in value


# What a prompt can hold that Markdown reads as markup: a wildcard, protected
# parentheses, a comment line, a list, emphasis, code, a formula, a reference.
_MARKUP_PROMPTS = [
    "close-up, __eyecolor__ eyes, miku \\(vocaloid\\)",
    "blue eyes\n# note for me\nsmile",
    "blue eyes\n\n- one\n1. two\n---\n> three",
    "*soft* light, ~~old~~, `code`, a|b, &amp; &#95;",
    "{2$$red|blue}, {3$$green|grey}, $a$",
]


@pytest.mark.parametrize("text", _MARKUP_PROMPTS)
@pytest.mark.parametrize(
    ("key", "title"),
    [
        ("ad_prompt", "Prompt"), ("ad_negative_prompt", "Negative"),
        ("ad_model", "Detector"), ("ad_model_classes", "Classes (include)"),
        ("ad_model_classes_excluded", "Classes (exclude)"),
    ],
)
def test_preset_preview_shows_a_value_as_typed(callbacks, monkeypatch, key, title, text):
    # The preview is Markdown: "__eyecolor__" was shown in bold without its
    # underscores, "\\(" without its backslash, and a "#" line as a title that
    # cut the list, as if the preset did not hold them.
    disk = {"eyes": {"ad_model": "faces.pt", key: text}}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    lines = callbacks["_format_preset_preview"]("eyes")["value"].split("\n")
    assert all(line.startswith(("**Preview", "- **")) for line in lines)
    (line,) = [line for line in lines if line.startswith(f"- **{title}:** ")]
    value = line[len(f"- **{title}:** "):]
    assert not any(mark in value for mark in "\\`*_|~$<>")
    # On one line, each character as typed.
    assert html.unescape(value) == text.replace("\n", " ")


def test_preset_preview_flags_the_tokens_next_to_markup(callbacks, monkeypatch):
    # A token keeps its box and is written as it is inside it, where a
    # character reference would be shown as such.
    disk = {"eyes": {
        "ad_prompt": "__eye__ [SEP] \\(a\\) [PROMPT=blue_eyes,-dress]\n# b [PROMPT][SEP]",
    }}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    value = callbacks["_format_preset_preview"]("eyes")["value"]
    assert (
        "- **Prompt:** &#95;&#95;eye&#95;&#95; `[SEP]` &#92;(a&#92;)"
        " `[PROMPT=blue_eyes,-dress]` # b `[PROMPT][SEP]`\n"
    ) in value


def test_preset_preview_shows_the_name_and_the_classes_of_the_lines_as_typed(
    callbacks, monkeypatch
):
    disk = {"_mine_": {"ad_class_prompts": "_left_ eye: blue\n*: red"}}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    first, *_, last = callbacks["_format_preset_preview"]("_mine_")["value"].split("\n")
    assert first == "**Preview — &#95;mine&#95;**"
    assert last == "- **Class-specific prompts:** &#95;left&#95; eye, &#42;"
    assert "'&#95;gone&#95;'" in callbacks["_format_preset_preview"]("_gone_")["value"]


def test_preset_preview_shortens_a_long_prompt_before_it_is_protected(
    callbacks, monkeypatch
):
    # 140 characters of the prompt, not of the character references.
    disk = {"eyes": {"ad_prompt": "_" * 200}}
    monkeypatch.setattr("adetailer.presets.get_preset", lambda name: disk.get(name, {}))
    value = callbacks["_format_preset_preview"]("eyes")["value"]
    assert html.unescape(value).endswith("- **Prompt:** " + "_" * 139 + "…")


def test_load_status_shows_a_preset_s_markup_as_text(callbacks):
    # The status under the preset is Markdown too, and names what the WebUI
    # does not have: the detector, the sampler, the checkpoint.
    status, _ = _load_with_lists(callbacks, {
        "ad_model": "<img src=https://example.com/q.gif>",
        "ad_use_sampler": True, "ad_sampler": "![s](https://example.com/s.gif)",
        "ad_checkpoint": "![c](https://example.com/c.gif)",
    })
    assert "detector '&lt;img src=https://example.com/q.gif&gt;' is not installed" in status
    assert "sampler '!\\[s](https://example.com/s.gif)'" in status
    assert "checkpoint '!\\[c](https://example.com/c.gif)'" in status
    assert "<" not in status and ">" not in status and "![" not in status


def test_guide_says_which_loras_the_prompt_token_brings():
    _tree, sections = _guide_sections()
    tokens = next(body for title, body in sections.items() if "Special tokens" in title)
    line = next(line for line in tokens.splitlines() if line.startswith("- [PROMPT=eyes,hair]"))
    for words in (
        "new lines, BREAK and AND",
        "the numbers of the weights are not searched",
        "With plain words it never brings the main prompt's LoRAs (Use LoRAs from main prompt adds them)",
        "with only minus words it keeps them (Strip LoRAs from the detailer prompt removes them)",
        "[PROMPT=] brings the whole main prompt, like [PROMPT].",
    ):
        assert words in line


@pytest.mark.parametrize(
    ("model", "typed"),
    [
        ("yoloe-11s-seg.pt", True),
        ("YOLOE-v8l-seg.pt (pack)", True),
        ("custom-world.pt", True),
        ("yoloe-11s-seg-pf.pt", False),
        ("faces.pt", False),
    ],
)
def test_yoloe_detector_shows_the_typed_classes_field(callbacks, model, typed):
    # A YOLOE detector with text prompts takes typed words like YOLO-World:
    # the free-text field is shown, and the classes dropdown (empty for it)
    # never writes over the typed words.
    mapping = {"faces.pt": "faces.pt"}
    result = callbacks["on_ad_model_update"](
        model, [], mapping, current_include="face,hand",
        current_exclude=False, current_excluded="",
    )
    assert result[0]["visible"] is typed
    sync = callbacks["_sync_class_dropdown"]([], False, model)
    assert sync == (({}, {}) if typed else ("", ""))
    restored = callbacks["_restored_tab_updates"](
        {"ad_model": model, "ad_model_classes": "face,hand"},
        list(ALL_ARGS.attrs), mapping,
    )
    fields = dict(zip(ALL_ARGS.attrs, restored[:-1]))
    assert fields["ad_model_classes"] == {"value": "face,hand", "visible": typed}


@pytest.mark.parametrize("model", ["yoloe-11s-seg.pt", "custom-world.pt"])
def test_typed_classes_field_texts_name_yoloe_too(callbacks, model):
    # The typed classes field serves YOLO-World and YOLOE: its label, example
    # and tooltip said "YOLO-World" only and "default: COCO 80 classes",
    # while an empty field makes a YOLOE look for the classes saved in it.
    root = Path(__file__).resolve().parents[1]
    result = callbacks["on_ad_model_update"](
        model, [], {}, current_include="", current_exclude=False, current_excluded="",
    )
    placeholder = result[0]["placeholder"]
    assert "YOLO-World looks for its 80 COCO classes" in placeholder
    assert "YOLOE for the classes saved in the model" in placeholder
    ui = (root / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    assert 'label="ADetailer detector CLASSES (YOLO-World / YOLOE)"' in ui
    tooltips = (root / "javascript" / "option-tooltips.js").read_text(encoding="utf-8")
    tip = next(
        line for line in tooltips.splitlines() if line.strip().startswith('"YOLO-World')
    )
    assert "YOLO-World and YOLOE only" in tip
    assert "YOLOE for the classes saved in the model" in tip
    # No old text is left in the code that builds or describes the field.
    for path in [
        root / "aaaaaa" / "ui.py",
        root / "scripts" / "!adetailer.py",
        *sorted((root / "javascript").glob("*.js")),
    ]:
        text = path.read_text(encoding="utf-8")
        for old in (
            "default: COCO 80 classes",
            'CLASSES (YOLO-World)"',
            '"YOLO-World only:',
        ):
            assert old not in text, (path.name, old)
    # Translatable texts: one plain block, no inline markdown.
    for text in (placeholder, tip):
        assert not any(mark in text for mark in ("**", "`", "]("))


def test_the_changes_after_a_generation_share_one_copy_of_the_state(callbacks):
    # Load changes many fields, each with a call of its own that got the state
    # the generation uses: a copy each, and only the last one stayed.
    change = callbacks["on_widget_change"]
    used = {"is_api": (), "ad_model": "None", "ad_prompt": "old", "ad_steps": 20}
    before = dict(used)
    first = change(used, "face.pt", attr="ad_model")
    second = change(used, "smile", attr="ad_prompt")
    assert first is second
    assert second == {"ad_model": "face.pt", "ad_prompt": "smile", "ad_steps": 20}
    assert used == before

    # The next generation uses that copy: a late call gets the next one.
    second["is_api"] = ()
    third = change(used, 30, attr="ad_steps")
    assert third == {"ad_model": "face.pt", "ad_prompt": "smile", "ad_steps": 30}
    assert second["ad_steps"] == 20
    # Another tab, or another page, has a copy of its own.
    assert change(dict(before), "x", attr="ad_prompt") is not third
    for k in range(300):
        change({"is_api": (), "ad_steps": k}, 1, attr="ad_steps")
    assert len(callbacks["_STATE_COPIES"]) <= 100


def test_paste_brings_the_choices_of_a_model_added_later(callbacks):
    all_widgets = [widgets() for _ in range(2)]
    for w in all_widgets:
        w.ad_checkpoint.choices = [("Use same checkpoint", "Use same checkpoint"), ("a", "a")]
        w.ad_vae.choices = ["Use same VAE", "v"]
    paste_buttons = [Component() for _ in range(2)]
    callbacks["_wire_copy_paste"](
        all_widgets, [Component() for _ in range(2)], paste_buttons, Component(), 2,
        panel_choices=lambda: {
            "checkpoint": ["a", "new"], "VAE": ["v"], "text encoder": [],
        },
    )
    source = {**_snapshot("faces.pt", "a face", True), "ad_checkpoint": "new", "ad_vae": "v"}
    result = paste_buttons[1].callback((0, list(source.values())))
    pasted = dict(zip(ALL_ARGS.attrs, _paste_tab(result, 1, 2)))
    assert pasted["ad_checkpoint"] == {
        "choices": ["Use same checkpoint", "a", "new"], "value": "new",
    }
    assert pasted["ad_vae"] == {"value": "v"}


def test_copy_of_an_emptied_detector_menu_pastes_none(callbacks):
    # It said "the detector 'None' is not installed".
    tabs = 2
    _, paste_buttons, _, _ = _wired_paste(callbacks, tabs, {"faces.pt": "faces.pt"})
    source = {**_snapshot(None, "a face", True), "ad_sampler": None}
    result = paste_buttons[1].callback((0, list(source.values())), False, False)
    pasted = dict(zip(ALL_ARGS.attrs, _paste_tab(result, 1, tabs, tabs)))
    assert pasted["ad_model"]["value"] == "None"
    assert pasted["ad_sampler"] == {"value": "Use same sampler"}
    assert result[1 + tabs: 1 + 2 * tabs] == [{}, ""]


def test_load_after_the_menu_got_new_choices_brings_them_again(callbacks):
    # On Gradio 4 the menu of the panel no longer had the name as it was built.
    lists = {
        "checkpoint_names": ["m1"],
        "panel_choices": lambda: {"checkpoint": ["m1 [1234567890]", "added"]},
    }
    _load_with_lists(callbacks, {"ad_model": "faces.pt", "ad_checkpoint": "added"}, **lists)
    _status, restored = _load_with_lists(
        callbacks, {"ad_model": "faces.pt", "ad_checkpoint": "m1"}, **lists
    )
    assert restored["ad_checkpoint"]["value"] == "m1"
    assert "m1" in restored["ad_checkpoint"]["choices"]


def test_load_with_a_ticked_override_without_its_name_does_not_keep_the_tabs(callbacks):
    preset = {
        "ad_model": "faces.pt", "ad_use_checkpoint": True, "ad_use_vae": True,
        "ad_use_text_encoder": True,
    }
    _status, restored = _load_with_lists(callbacks, preset)
    assert restored["ad_checkpoint"]["value"] == "Use same checkpoint"
    assert restored["ad_vae"]["value"] == "Use same VAE"
    assert restored["ad_text_encoder"]["value"] == "Use same text encoder"


def test_preset_names_are_shown_as_typed(callbacks):
    # "__hands__" came out as bold "hands", without its underscores.
    callbacks["get_preset"] = lambda _name: {"ad_model": "faces.pt"}
    preset_widgets = [tuple(Component() for _ in range(10))]
    callbacks["_wire_presets"](
        [widgets()], preset_widgets, [Component()], Component(), 1,
        {"faces.pt": "faces.pt"}, first_sampler="DPM++ 2M",
        sampler_names=["DPM++ 2M"], scheduler_names=["Automatic"], **_OVERRIDE_LISTS,
    )
    status, *_rest = preset_widgets[0][1].callback("__hands__")
    assert status == f"✅ Loaded '{md_plain('__hands__')}'."
    assert "__hands__" not in status


def test_a_null_detector_that_plus11_saved_is_none(callbacks):
    # A menu left empty on Gradio 3: the tab did not run.
    saved = {"ad_model": None, "ad_model_classes": "hand"}
    callbacks["_drop_refused_values"](saved, 0)
    assert saved == {"ad_model": "None", "ad_model_classes": "hand"}


def test_a_name_that_got_its_hash_since_brings_the_menu(callbacks):
    # Added while the WebUI ran and loaded since: pasted in another tab, its
    # menu was empty (Gradio 4).
    lists = {"checkpoint_names": ["m1"]}
    names = ["m1", "added"]
    lists["panel_choices"] = lambda: {"checkpoint": names}
    _load_with_lists(callbacks, {"ad_model": "faces.pt", "ad_checkpoint": "added"}, **lists)
    names[1] = "added [abc1234567]"
    update = callbacks["_menu_update"](
        "ad_checkpoint", "added", ["Use same checkpoint", "m1"], lists["panel_choices"]
    )
    assert update["value"] == "added"
    assert "added" in update["choices"]
