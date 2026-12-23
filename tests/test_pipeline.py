"""Isolated runtime regressions without starting a WebUI or loading a model.

The host script imports WebUI-only modules and downloads detectors at import
time. Extract its actual function bodies through AST and provide the small host
surface needed by each test. These tests cover control flow and override values;
they do not replace an end-to-end generation test in A1111 / Forge.
"""

from __future__ import annotations

import ast
import io
import random
import re
import sys
import time
from collections import OrderedDict
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image, ImageFilter

from aaaaaa.p_method import (
    add_model_hashes,
    drop_resolved_prompts,
    end_resolved_prompts,
    keep_resolved_prompts,
    merge_network_hashes,
    note_used_prompts,
    restore_network_hashes,
    start_resolved_prompts,
)
from adetailer.classes import is_yoloe_model

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "!adetailer.py"

# Pure helpers the script imports: every loaded method may reach them.
_NETWORK_HASHES = {
    "merge_network_hashes": merge_network_hashes,
    "restore_network_hashes": restore_network_hashes,
    # The "ADetailer resolved prompt" parameters.
    "drop_resolved_prompts": drop_resolved_prompts,
    "end_resolved_prompts": end_resolved_prompts,
    "keep_resolved_prompts": keep_resolved_prompts,
    "note_used_prompts": note_used_prompts,
    "start_resolved_prompts": start_resolved_prompts,
    # The "ADetailer model hash" and "ADetailer checkpoint hash" parameters.
    "add_model_hashes": add_model_hashes,
}

# The pass gives a tab's __name__ wildcards the main prompt's values.
_MAIN_WILDCARD_FUNCTIONS = {
    "_main_wildcard_picks", "_put_wildcard_values", "_main_wildcard_values",
    "_match_wildcard_template", "_wildcard_template_parts", "_strip_host_comments",
    "_ad_verbose", "_vprint",
}


# The pass warns when a tab's own checkpoint kept another family's files.
_FAMILY_WARNING_FUNCTIONS = {
    "_main_model_family", "_warn_other_family_modules", "_model_family",
    "_own_checkpoint",
    # And skips a tab whose checkpoint cannot be loaded with those files.
    "_unloadable_tab_checkpoint", "_model_file_facts", "_family_status_note",
    # The main model's files no choice of the tab takes out, in both.
    "_main_file_folder", "_stuck_main_files",
}
_FAMILY_WARNING_ASSIGNS = {
    "_CLIP_FAMILIES", "_FAMILY_NAMES", "_MAIN_FAMILY_SEEN",
    "_VAE_CHANNELS", "_FILE_FACTS_SEEN", "_PREFIXED_VAES",
    "_MOVE_MAIN_VAE", "_NO_CHOICE_TAKES_OUT_VAE",
}


def _load_runtime(**host_globals):
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    selected = ast.parse("from __future__ import annotations").body
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in {
            "_forge_wanted_modules", "_parse_class_prompts", "_class_prompt_for",
            "_empty_prompt_note", "_strip_host_comments", "_without_dynamic_prompts",
            "_repeated_lora_note", "_unapplied_lora_note", "_pass_model",
            "_anima_reference_off", "_anima_reference_restore",
            "_forge_other_model_pending", "_save_references", "_restore_references",
            "_drop_waiting_crop",
            *(_MAIN_WILDCARD_FUNCTIONS - set(host_globals)),
            *(_FAMILY_WARNING_FUNCTIONS - set(host_globals)),
        }:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
            getattr(target, "id", "")
            in ("_PROMPT_TOKEN_RE", "_WILDCARD_TOKEN_RE", "_DYNAMIC_PROMPTS_MARKS",
                "_LORA_NAME_RE", "_MODEL_OVERRIDES", "_REFERENCE_STATE",
                *_FAMILY_WARNING_ASSIGNS)
            for target in node.targets
        ):
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "AfterDetailerScript":
            node.bases = []
            node.body = [
                method
                for method in node.body
                if isinstance(method, ast.FunctionDef)
                and method.name in {
                    "process", "set_skip_img2img", "_postprocess_image_inner",
                    "_drop_api_default_tab",
                }
            ]
            for method in node.body:
                method.decorator_list = []
            selected.append(node)
    namespace = {"Path": Path, "sys": sys, "re": re, **_NETWORK_HASHES, **host_globals}
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(_SCRIPT_PATH), "exec"), namespace)
    return SimpleNamespace(**namespace)


@pytest.mark.parametrize("manual_mode", [True, False])
def test_manual_mode_preserves_generation_with_skip_img2img(manual_mode):
    runtime = _load_runtime(
        opts=SimpleNamespace(data={"ad_manual_mode": manual_mode}),
        is_img2img_inpaint=lambda _p: False,
        SkipImg2ImgOrig=SimpleNamespace,
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.get_args = lambda *_args: []
    script.extra_params = lambda _args: {}
    p = SimpleNamespace(
        init_images=[object()],
        width=1024,
        height=768,
        steps=30,
        sampler_name="DPM++ 2M",
        extra_generation_params={},
    )

    script.process(p, True, True, {})

    if manual_mode:
        assert (p.width, p.height, p.steps, p.sampler_name) == (
            1024, 768, 30, "DPM++ 2M"
        )
        assert p._ad_disabled
        assert not hasattr(p, "_ad_skip_img2img")
    else:
        assert (p.width, p.height, p.steps, p.sampler_name) == (128, 128, 1, "Euler")
        assert p._ad_skip_img2img
        assert (p._ad_orig.width, p._ad_orig.height, p._ad_orig.steps) == (1024, 768, 30)


@pytest.fixture
def forge_runtime(monkeypatch):
    forge = ModuleType("modules_forge")
    entry = ModuleType("modules_forge.main_entry")
    entry.module_list = {
        "new-te.safetensors": "/models/text_encoder/new-te.safetensors",
        "new-vae.safetensors": "/models/VAE/new-vae.safetensors",
    }
    forge.main_entry = entry
    monkeypatch.setitem(sys.modules, "modules_forge", forge)
    monkeypatch.setitem(sys.modules, "modules_forge.main_entry", entry)
    base = [
        "/models/text_encoder/base-te.safetensors",
        "/models/VAE/base-vae.safetensors",
    ]
    runtime = _load_runtime(
        shared=SimpleNamespace(opts=SimpleNamespace(forge_additional_modules=base))
    )
    return runtime, base


@pytest.mark.parametrize(
    ("text_encoder", "vae", "expected"),
    [
        ("missing-te.safetensors", None, None),
        (None, "missing-vae.safetensors", None),
        ("missing-te.safetensors", "missing-vae.safetensors", None),
        ("/models/text_encoder/missing-te.safetensors", None, None),
        (None, "/models/VAE/missing-vae.safetensors", None),
        (
            "/models/text_encoder/new-te.safetensors",
            None,
            ["/models/VAE/base-vae.safetensors", "/models/text_encoder/new-te.safetensors"],
        ),
        (
            None,
            "/models/VAE/new-vae.safetensors",
            ["/models/text_encoder/base-te.safetensors", "/models/VAE/new-vae.safetensors"],
        ),
        (
            "new-te.safetensors",
            "missing-vae.safetensors",
            ["/models/VAE/base-vae.safetensors", "/models/text_encoder/new-te.safetensors"],
        ),
        (
            "missing-te.safetensors",
            "new-vae.safetensors",
            ["/models/text_encoder/base-te.safetensors", "/models/VAE/new-vae.safetensors"],
        ),
        (
            "new-te.safetensors",
            "new-vae.safetensors",
            ["/models/text_encoder/new-te.safetensors", "/models/VAE/new-vae.safetensors"],
        ),
        ("None (remove text encoder)", None, ["/models/VAE/base-vae.safetensors"]),
        ("Use same text encoder", "Use same VAE", None),
        # "Automatic" is a dropdown choice, not a missing file: the detailer
        # checkpoint uses its own VAE, so the base VAE is dropped.
        (None, "Automatic", ["/models/text_encoder/base-te.safetensors"]),
        ("None (remove text encoder)", "Automatic", []),
    ],
)
def test_forge_preserves_modules_when_preset_choice_is_missing(
    forge_runtime, text_encoder, vae, expected
):
    runtime, base = forge_runtime
    before = list(base)
    args = SimpleNamespace(
        ad_use_text_encoder=text_encoder is not None,
        ad_text_encoder=text_encoder,
        ad_use_vae=vae is not None,
        ad_vae=vae,
    )

    result = runtime._forge_wanted_modules(args)

    assert result == expected
    assert base == before


@pytest.mark.parametrize("cancel_flag", ["skipped", "interrupted"])
def test_sequential_cancel_stops_next_mask_before_host_can_clear_skip(cancel_flag):
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    before = Image.new("RGB", (8, 8), "white")
    partial_result = Image.new("RGB", (8, 8), "red")
    pp = SimpleNamespace(image=before)
    calls = []

    def process_images(_p):
        # Both hosts clear Skip when a fresh process_images iteration starts.
        # Calling this again would therefore erase the user's cancellation.
        state.skipped = False
        calls.append(_p)
        if len(calls) == 1:
            setattr(state, cancel_flag, True)
        return SimpleNamespace(images=[partial_result])

    pred = SimpleNamespace(preview=before)
    runtime = _load_runtime(
        state=state, shared=SimpleNamespace(state=state),
        re=re, time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda image, _mode: image,
        process_images=process_images,
        NansException=type("NansException", (Exception,), {}),
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[pp.image], prompt="face", close=lambda: None
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [before, before]
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    class Args(SimpleNamespace):
        def copy(self, update):
            return Args(**{**vars(self), **update})

    args = Args(
        ad_classes_sequential=True, ad_model_classes="face,hand",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
    )

    processed = script._postprocess_image_inner(
        SimpleNamespace(extra_generation_params={}), pp, args
    )

    assert len(calls) == 1
    assert processed is False
    assert pp.image.tobytes() == before.tobytes()
    assert getattr(state, cancel_flag)


@pytest.mark.parametrize("cancel_flag", ["skipped", "interrupted"])
@pytest.mark.parametrize(
    ("n_masks", "cancel_at"),
    [(1, 0), (2, 0), (2, 1)],
    ids=["only-region", "first-of-two", "last-of-two"],
)
def test_cancel_in_ordinary_flow_discards_the_half_finished_pass(
    cancel_flag, n_masks, cancel_at
):
    # One tab, not sequential. The user cancels while a region is being
    # inpainted: the host still hands back its half-denoised image. That must
    # not reach the final picture (nor a standalone/folder save) whichever
    # region was cancelled, including the last or only one.
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    before = Image.new("RGB", (8, 8), "white")
    partial_result = Image.new("RGB", (8, 8), "red")
    pp = SimpleNamespace(image=before)
    calls = []

    def process_images(_p):
        state.skipped = False
        calls.append(_p)
        if len(calls) - 1 == cancel_at:
            setattr(state, cancel_flag, True)  # cancelled during this region
        return SimpleNamespace(images=[partial_result])

    pred = SimpleNamespace(preview=before)
    runtime = _load_runtime(
        state=state, shared=SimpleNamespace(state=state),
        re=re, time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda image, _mode: image,
        process_images=process_images,
        NansException=type("NansException", (Exception,), {}),
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[pp.image], prompt="face", close=lambda: None
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [before] * n_masks
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    class Args(SimpleNamespace):
        def copy(self, update):
            return Args(**{**vars(self), **update})

    args = Args(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
    )

    processed = script._postprocess_image_inner(
        SimpleNamespace(extra_generation_params={}), pp, args
    )

    assert len(calls) == cancel_at + 1
    assert processed is False
    assert pp.image.tobytes() == before.tobytes()
    assert getattr(state, cancel_flag)


@pytest.mark.parametrize("cancel_flag", ["skipped", "interrupted"])
def test_cancel_with_nan_on_the_last_region_discards_the_pass(cancel_flag):
    # A NansException makes the loop `continue` past the per-region cancel
    # check. If that happens on the last region after the user cancelled, the
    # cancelled pass must still be discarded rather than kept as complete.
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    before = Image.new("RGB", (8, 8), "white")
    first_result = Image.new("RGB", (8, 8), "red")
    pp = SimpleNamespace(image=before)
    nans = type("NansException", (Exception,), {})
    calls = []

    def process_images(_p):
        state.skipped = False
        calls.append(_p)
        if len(calls) == 2:
            setattr(state, cancel_flag, True)
            raise nans("NaN in the last region")
        return SimpleNamespace(images=[first_result])

    pred = SimpleNamespace(preview=before)
    runtime = _load_runtime(
        state=state, shared=SimpleNamespace(state=state),
        re=re, time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda image, _mode: image,
        process_images=process_images,
        NansException=nans,
        ordinal=str,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[pp.image], prompt="face", close=lambda: None,
        denoising_strength=0.4, width=512, height=512,
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [before, before]
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    class Args(SimpleNamespace):
        def copy(self, update):
            return Args(**{**vars(self), **update})

    args = Args(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
    )

    processed = script._postprocess_image_inner(
        SimpleNamespace(extra_generation_params={}), pp, args
    )

    assert len(calls) == 2
    assert processed is False
    assert pp.image.tobytes() == before.tobytes()


def _detailer(state, process_images, n_masks, **host_globals):
    before = Image.new("RGB", (8, 8), "white")
    pred = SimpleNamespace(preview=before)
    runtime = _load_runtime(
        state=state, shared=SimpleNamespace(state=state),
        re=re, time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda image, _mode: image,
        process_images=process_images,
        NansException=type("NansException", (Exception,), {}),
        **host_globals,
    )
    script = runtime.AfterDetailerScript()
    pp = SimpleNamespace(image=before)
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[pp.image], prompt="face", close=lambda: None
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [before] * n_masks
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    class Args(SimpleNamespace):
        def copy(self, update):
            return Args(**{**vars(self), **update})

    def run(classes="", sequential=False):
        args = Args(
            ad_classes_sequential=sequential, ad_model_classes=classes,
            ad_model_classes_exclude=False, ad_class_prompts="",
            ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
            ad_detection_resolution=0, is_mediapipe=lambda: False,
        )
        return script._postprocess_image_inner(
            SimpleNamespace(extra_generation_params={}), pp, args
        )

    return run, pp, before


@pytest.mark.parametrize(
    ("stop_at", "n_calls", "kept"),
    [(1, 2, False), (2, 2, False), (3, 4, False), (4, 4, True)],
    ids=[
        "first-class-first-region", "first-class-last-region",
        "last-class-first-region", "last-class-last-region",
    ],
)
def test_sequential_pass_honours_stop_after_current_image(stop_at, n_calls, kept):
    # AUTOMATIC1111's default Interrupt only sets stopping_generation. The host
    # finishes the region in progress, then returns no images for any later
    # region. A sequential tab cut short must roll back instead of keeping the
    # classes done so far as a complete result; one that finished is kept.
    state = SimpleNamespace(
        interrupted=False, skipped=False, stopping_generation=False,
        job_count=0, assign_current_image=lambda _image: None,
    )
    result = Image.new("RGB", (8, 8), "red")
    calls = []

    def process_images(_p):
        calls.append(_p)
        if state.stopping_generation:
            return SimpleNamespace(images=[])
        if len(calls) == stop_at:
            state.stopping_generation = True
        return SimpleNamespace(images=[result])

    run, pp, before = _detailer(state, process_images, n_masks=2)
    processed = run(classes="face,hand", sequential=True)

    assert len(calls) == n_calls
    assert processed is kept
    expected = result if kept else before
    assert pp.image.tobytes() == expected.tobytes()


@pytest.mark.parametrize("cancel_flag", ["skipped", "interrupted", None])
def test_host_error_after_a_cancel_counts_as_the_cancel(cancel_flag):
    # Forge Neo hands back no latent when a cancel lands before the first
    # sampling step, and then fails on it. That is the user's cancel, not a
    # failure. Any other error fails only its region: with every region
    # failed the pass is not kept, and nothing is raised to the caller.
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )

    def process_images(_p):
        if cancel_flag:
            setattr(state, cancel_flag, True)
        msg = "unsupported operand type(s) for *: 'NoneType' and 'Tensor'"
        raise TypeError(msg)

    run, pp, before = _detailer(state, process_images, n_masks=2)
    assert run() is False
    assert pp.image.tobytes() == before.tobytes()


@pytest.mark.parametrize(("start", "expected"), [(-1, 2), (0, 2), (3, 5)])
def test_region_count_is_added_to_the_host_job_count(start, expected):
    # A standalone job begins at the host's "not counted yet" value, -1.
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=start,
        assign_current_image=lambda _image: None,
    )
    result = Image.new("RGB", (8, 8), "red")
    run, _pp, _before = _detailer(
        state, lambda _p: SimpleNamespace(images=[result]), n_masks=2
    )
    assert run() is True
    assert state.job_count == expected


# Final debugging pass: generation pipeline, prompts and docs.


def _load_script(methods=(), functions=(), assigns=(), **host_globals):
    """Like _load_runtime, for any methods and module-level names.

    Keeps ``@staticmethod`` (the methods call each other through ``self``)
    and drops the other decorators.
    """
    # The methods that read the tabs drop the host's default tab of a short
    # API request through this helper: load it with them.
    if {"process", "postprocess_image", "is_ad_enabled", "get_args"} & set(methods):
        methods = {*methods, "_drop_api_default_tab"}
    # And those that set host options for a pass skip the frozen ones.
    if "get_override_settings" in methods or "_crop_upscaler_usable" in functions:
        functions = {*functions, "_setting_frozen"}
        assigns = {*assigns, "_FROZEN_REPORTED"}
    # And the checkpoint of the pass: the tab's own, or the hires fix one.
    if "get_override_settings" in methods:
        functions = {*functions, "_own_checkpoint", "_hires_checkpoint", "_hires_modules"}
    if "get_i2i_p" in methods:
        functions = {*functions, "_own_checkpoint"}
    # And those that read Settings > ADetailer "Max inpaint size".
    if {"fix_p2", "extra_params"} & set(methods):
        functions = {*functions, "_max_inpaint_side", "_cap_inpaint_size"}
    # And fix_p2, which gives the pass the multiple of pixels its VAE needs.
    if "fix_p2" in methods:
        functions = {
            *functions, "_vae_size_multiple", "_fit_vae_size", "_forge_other_model_pending",
        }
        assigns = {*assigns, "_MODEL_OVERRIDES", "_VAE_SIZE_REPORTED"}
    # And the parameters line of the "1 megapixel" bbox size matching.
    if "extra_params" in methods:
        from adetailer.args import InpaintBBoxMatchMode

        functions = {*functions, "_megapixel_match_on"}
        host_globals.setdefault("InpaintBBoxMatchMode", InpaintBBoxMatchMode)
    # And the pass, which says when [PROMPT=words] left a prompt empty.
    if "_postprocess_image_inner" in methods:
        functions = {*functions, "_empty_prompt_note", "_strip_host_comments"}
        assigns = {*assigns, "_PROMPT_TOKEN_RE"}
        # And gives the tab's wildcards the main prompt's values.
        functions = {*functions, *(_MAIN_WILDCARD_FUNCTIONS - set(host_globals))}
        assigns = {*assigns, "_WILDCARD_TOKEN_RE"}
        # And leaves Dynamic Prompts out of a region with nothing to draw.
        functions = {*functions, "_without_dynamic_prompts"}
        assigns = {*assigns, "_DYNAMIC_PROMPTS_MARKS"}
        # And warns about a tab's checkpoint of another model family.
        functions = {*functions, *(_FAMILY_WARNING_FUNCTIONS - set(host_globals))}
        assigns = {*assigns, *_FAMILY_WARNING_ASSIGNS}
        # And says when a region's final prompt names a LoRA more than once,
        # or names one that the WebUI did not apply.
        functions = {*functions, "_repeated_lora_note", "_unapplied_lora_note", "_pass_model"}
        assigns = {*assigns, "_LORA_NAME_RE", "_MODEL_OVERRIDES"}
        # And turns Forge Neo's "[Anima] Enable Reference" off for the pass.
        functions = {
            *functions, "_anima_reference_off", "_anima_reference_restore",
            "_forge_other_model_pending",
        }
        # And gives the main generation its reference pictures back.
        functions = {
            *functions, "_save_references", "_restore_references", "_drop_waiting_crop",
        }
        assigns = {*assigns, "_REFERENCE_STATE"}
    # And the hook of the next batch, which looks at what the passes changed.
    if "before_process_batch" in methods:
        functions = {*functions, "_restore_references", "_rebind_img2img_sampler"}
        assigns = {*assigns, "_REFERENCE_STATE"}
    # And the hook that learns the main model's family when the generation starts.
    if "process" in methods:
        functions = {*functions, *(_FAMILY_WARNING_FUNCTIONS - set(host_globals))}
        assigns = {*assigns, *_FAMILY_WARNING_ASSIGNS}
    # And the "applied ad_prompt" line, which ignores the removed comments.
    if "compare_prompt" in methods:
        functions = {*functions, "_strip_host_comments"}
    # And what looks a detector up, which reads the detector folders again.
    if "get_ad_model" in methods or "_clear_missing_class_prompts" in functions:
        functions = {*functions, "_known_model", "refresh_model_mapping"}
        assigns = {*assigns, "_XYZ_MODEL_LIST"}
    if "make_axis_on_xyz_grid" in functions:
        assigns = {*assigns, "_XYZ_MODEL_LIST"}
    # And the standalone run, which can read the prompts saved in the picture.
    if "run_detailer_on_image" in methods:
        functions = {
            *functions, "_prompts_saved_in_image", "_with_prompts_saved_in_image",
            "_family_status_note", "_strip_host_comments", "_lora_status_note",
        }
        # And can give the result the picture's transparency back.
        functions = {
            *functions, "_transparency_of", "_with_transparency",
            "_host_format_keeps_transparency",
        }
        host_globals.setdefault("Image", Image)
        # And gives the model the img2img values of its preset (Flux, Flux's
        # anyway), and says in its status the values the pass used.
        functions = {
            *functions, "_img2img_preset_values", "_used_values_note",
            *({"_standalone_family"} - set(host_globals)),
            # Which leaves out a tab checkpoint the pass does not use.
            *({"_setting_frozen"} - set(host_globals)),
        }
        assigns = {*assigns, "_FLUX_STANDALONE", "_NEO_PRESETS", "_PRESET_I2I_OPTIONS"}
        host_globals.setdefault("schedulers", [])
        # And learns the main model's family after the pass, which may have
        # loaded it.
        functions = {*functions, *({"_main_model_family", "_model_family"} - set(host_globals))}
        assigns = {*assigns, "_MAIN_FAMILY_SEEN"}
    # And the Skip img2img hooks, which can give the result the init image's
    # transparency back too.
    if {"get_i2i_init_image", "postprocess_image_after_composite"} & set(methods):
        functions = {
            *functions, "_transparency_of", "_with_transparency",
            "_host_format_keeps_transparency",
        }
        host_globals.setdefault("Image", Image)
        # The WebUI's options, which the script always has: here without any.
        host_globals.setdefault("opts", SimpleNamespace())
    # And the reading of the prompts, which reads the EXIF comment itself
    # when the WebUI's reader fails.
    if "_prompts_saved_in_image" in functions:
        functions = {*functions, "_exif_comment_saved_in_image"}
    # And the hook that gives Soft Inpainting back the main image's overlay.
    if "postprocess_image" in methods:
        functions = {*functions, "_save_soft_inpaint_state", "_restore_soft_inpaint_state"}
        assigns = {*assigns, "_SOFT_INPAINT_STATE"}
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    selected = ast.parse("from __future__ import annotations").body
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
            getattr(target, "id", "") in assigns for target in node.targets
        ):
            selected.append(node)
        elif isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") in assigns:
            selected.append(node)
        elif (
            isinstance(node, ast.ClassDef)
            and node.name == "AfterDetailerScript"
            and methods
        ):
            node.bases = []
            node.body = [
                method
                for method in node.body
                if isinstance(method, ast.FunctionDef) and method.name in methods
            ]
            for method in node.body:
                method.decorator_list = [
                    d for d in method.decorator_list
                    if getattr(d, "id", "") == "staticmethod"
                ]
            selected.append(node)
    namespace = {"Path": Path, "sys": sys, "re": re, **_NETWORK_HASHES, **host_globals}
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(_SCRIPT_PATH), "exec"), namespace)
    return SimpleNamespace(**namespace)


# What ultralytics_predict answers for a detector it cannot use at all.
_UNUSABLE_DETECTOR = (
    "the detector 'planes-ü.pt' is an OBB model (rotated boxes); ADetailer "
    "needs a detection or segmentation model."
)


class _PassArgs(SimpleNamespace):
    def copy(self, update):
        return _PassArgs(**{**vars(self), **update})


def _detector_note_runtime(tmp_path, pred, data=None):
    """The real pass and the real standalone run of a tab whose detector
    answers `pred`: (script, the tab's args). No detector and no WebUI.
    ``data``: the host's saved options."""
    state = SimpleNamespace(
        interrupted=False, skipped=False, stopping_generation=False,
        job_count=0, assign_current_image=lambda _image: None,
    )
    runtime = _load_script(
        methods={
            "_postprocess_image_inner", "run_detailer_on_image",
            "read_params_txt", "write_params_txt", "get_seed", "get_each_tab_seed",
        },
        paths=SimpleNamespace(data_path=str(tmp_path)),
        PARAMS_TXT="params.txt",
        shared=SimpleNamespace(
            sd_model=None, state=state,
            opts=SimpleNamespace(data={"ad_same_seed_for_each_tab": False}),
        ),
        state=state, all_samplers=[], images=None,
        opts=SimpleNamespace(
            samples_format="png", **({} if data is None else {"data": data})
        ),
        pause_total_tqdm=nullcontext,
        ensure_pil_image=lambda image, _mode: image,
        AD_APPLY_SUBDIR="ADetailer-Inpaint",
        time=time, copy=copy, get_i=lambda _p: 0, ordinal=str,
        parse_csv=lambda text: [c for c in text.split(",") if c],
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(close=lambda: None)
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "planes-ü.pt"
    args = _PassArgs(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="", ad_prompt="",
        ad_model="planes-ü.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
    )
    return script, args


def test_a_detector_that_cannot_be_used_is_said_once_per_tab_and_generation(
    tmp_path, capsys
):
    # A model that is not a detector (or a YOLO-World / YOLOE that could not
    # take its typed classes) gives an empty result with a note: the console
    # says it instead of "nothing detected", once per tab and generation, in
    # ASCII, and the generation goes on.
    pred = SimpleNamespace(preview=None, note=_UNUSABLE_DETECTOR)
    script, args = _detector_note_runtime(tmp_path, pred)
    pp = SimpleNamespace(image=Image.new("RGB", (8, 8)))
    line = (
        "[-] ADetailer: tab {} inpaints nothing: the detector 'planes-\\xfc.pt' is "
        "an OBB model (rotated boxes); ADetailer needs a detection or "
        "segmentation model."
    )

    p = SimpleNamespace(extra_generation_params={})
    # Two images of one generation, then another tab of it.
    results = [
        script._postprocess_image_inner(p, pp, args, n=n) for n in (0, 0, 2, 0)
    ]

    assert results == [False] * 4
    said = capsys.readouterr()
    assert said.err.splitlines() == [line.format(1), line.format(3)]
    assert said.err.isascii()
    assert "nothing detected" not in said.out
    assert script._ad_detector_note == _UNUSABLE_DETECTOR

    # The next generation says it again.
    script._postprocess_image_inner(
        SimpleNamespace(extra_generation_params={}), pp, args, n=0
    )
    assert capsys.readouterr().err.splitlines() == [line.format(1)]


@pytest.mark.parametrize("pred", [SimpleNamespace(preview=None), None])
def test_a_detector_that_found_nothing_still_says_nothing_detected(
    tmp_path, capsys, pred
):
    # Without a note (also a result of before, which has none): as before.
    from adetailer.common import PredictOutput

    script, args = _detector_note_runtime(tmp_path, pred or PredictOutput())
    pp = SimpleNamespace(image=Image.new("RGB", (8, 8)))

    assert script._postprocess_image_inner(SimpleNamespace(), pp, args, n=1) is False

    said = capsys.readouterr()
    assert "nothing detected on image 1 with 2 settings" in said.out
    assert said.err == ""
    assert not getattr(script, "_ad_detector_note", "")


def test_standalone_run_says_why_its_detector_could_not_be_used(tmp_path, capsys):
    # "Run ADetailer on an image" answered "Nothing detected - image
    # unchanged" (or failed with the detector's own error): the answer now
    # gives the reason, with no image, like any other failed run.
    pred = SimpleNamespace(preview=None, note=_UNUSABLE_DETECTOR)
    script, args = _detector_note_runtime(tmp_path, pred)

    image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), args, save=False, tab=1
    )

    assert image is None
    assert status == "⚠️ ADetailer run failed: " + _UNUSABLE_DETECTOR
    err = capsys.readouterr().err
    assert err.count("[-] ADetailer: tab 2 inpaints nothing: the detector") == 1

    # A run that detects nothing afterwards does not repeat the reason.
    pred.note = ""
    image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), args, save=False
    )
    assert image is not None
    assert status == "ℹ️ Nothing detected — image unchanged."


def test_the_missing_clip_note_ends_its_sentence_before_the_next_one_of_the_status(
    tmp_path, capsys
):
    # The note ended with the install command's address, and the status went
    # on right after it: "...CLIP.git The prompt saved in the image...".
    from adetailer.ultralytics import _typed_classes_note

    note = _typed_classes_note(
        "YOLO-World", "yolov8s-worldv2.pt",
        ModuleNotFoundError("No module named 'clip'", name="clip"),
    )
    command = "python -m pip install git+https://github.com/ultralytics/CLIP.git"
    pred = SimpleNamespace(preview=None, note=note)
    script, args = _detector_note_runtime(
        tmp_path, pred, data={"ad_apply_prompt_from_image": True}
    )

    image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), args, save=False
    )

    assert image is None
    assert status == (
        "⚠️ ADetailer run failed: the YOLO-World detector 'yolov8s-worldv2.pt' "
        "could not take the typed classes: the Python package 'clip' is missing "
        "and Ultralytics could not install it by itself (ModuleNotFoundError: No "
        f"module named 'clip'). Run {command} with the WebUI's Python (its "
        "virtual environment). The prompt saved in the image couldn't be read, "
        "so the main prompt was empty."
    )
    # In the console too the command has a space on both sides.
    assert f" {command} with the WebUI's Python" in capsys.readouterr().err


def test_forge_automatic_vae_prints_no_missing_module_warning(forge_runtime, capsys):
    runtime, _base = forge_runtime
    args = SimpleNamespace(
        ad_use_text_encoder=False, ad_text_encoder=None,
        ad_use_vae=True, ad_vae="Automatic",
    )

    runtime._forge_wanted_modules(args)

    assert "not found" not in capsys.readouterr().err


def test_region_after_a_nan_error_gets_its_own_dynamic_denoise():
    # A region that raises NansException leaves p2 in place for the next
    # region. fix_p2 derives the denoising strength and the inpaint size from
    # p2's own values, so the next region must not start from the failed
    # region's adjusted ones.
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    nans = type("NansException", (Exception,), {})
    image = Image.new("RGB", (1000, 1000), "white")
    mask = Image.new("L", (1000, 1000), 0)
    pred = SimpleNamespace(
        preview=image,
        bboxes=[[0, 0, 316, 316], [500, 500, 816, 816]],
        class_names=[],
    )
    seen = []

    def process_images(p2):
        seen.append((round(p2.denoising_strength, 4), p2.width, p2.height))
        if len(seen) == 1:
            raise nans("NaN in the first region")
        return SimpleNamespace(images=[image])

    runtime = _load_script(
        methods={
            "_postprocess_image_inner", "fix_p2", "get_dynamic_denoise_strength",
            "get_optimal_crop_image_size", "get_seed", "get_each_tab_seed",
        },
        state=state,
        shared=SimpleNamespace(
            state=state, opts=SimpleNamespace(data={}), sd_model=None
        ),
        opts=SimpleNamespace(
            data={
                "ad_dynamic_denoise_power": 2,
                "ad_match_inpaint_bbox_size": InpaintBBoxMatchMode.OFF.value,
            }
        ),
        time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda im, _mode: im,
        process_images=process_images,
        NansException=nans,
        ordinal=str,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[image], prompt="face", negative_prompt="",
        close=lambda: None, denoising_strength=0.4, width=512, height=512,
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [mask, mask]
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None
    p = SimpleNamespace(
        extra_generation_params={}, seed=1, subseed=1, all_seeds=[1], all_subseeds=[1]
    )

    processed = script._postprocess_image_inner(
        p, SimpleNamespace(image=image), ADetailerArgs(ad_model="face_yolov8n.pt")
    )

    assert processed is True
    assert seen == [(0.3241, 512, 512), (0.3241, 512, 512)]


def test_skip_img2img_keeps_the_users_sampler_and_infotext():
    from adetailer.args import ADetailerArgs, SkipImg2ImgOrig

    runtime = _load_script(
        methods={"process", "set_skip_img2img", "get_sampler"},
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        SkipImg2ImgOrig=SkipImg2ImgOrig,
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.get_args = lambda *_args: []
    script.extra_params = lambda _args: {}
    p = SimpleNamespace(
        init_images=[object()], width=1024, height=768, steps=30,
        sampler_name="DPM++ 2M", extra_generation_params={},
    )

    script.process(p, True, True, {})

    same = ADetailerArgs(ad_use_sampler=True, ad_sampler="Use same sampler")
    assert script.get_sampler(p, same) == "DPM++ 2M"
    assert script.get_sampler(SimpleNamespace(sampler_name="Euler a"), same) == "Euler a"
    # The host builds the saved image's infotext from p and merges its extra
    # params after its own keys.
    infotext = {
        "Steps": p.steps,
        "Sampler": p.sampler_name,
        "Size": f"{p.width}x{p.height}",
        **p.extra_generation_params,
    }
    # Pasted back, the last key ticks Skip img2img again.
    assert infotext == {
        "Steps": 30, "Sampler": "DPM++ 2M", "Size": "1024x768",
        "ADetailer skip img2img": True,
    }
    # The throwaway pass, and later batch iterations, keep their values.
    assert (p.steps, p.sampler_name, p.width, p.height) == (1, "Euler", 128, 128)


def _skip_img2img_paste_key():
    """The second item of the Skip img2img paste field of aaaaaa/ui.py."""
    ui_path = _SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py"
    source = ast.parse(ui_path.read_text(encoding="utf-8"))
    key = next(
        node.args[0].elts[1]
        for node in ast.walk(source)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "append"
        and getattr(node.func.value, "id", "") == "infotext_fields"
        and isinstance(node.args[0], ast.Tuple)
        and getattr(node.args[0].elts[0], "id", "") == "ad_skip_img2img"
    )
    classes = [
        node for node in source.body
        if isinstance(node, ast.ClassDef) and node.name.endswith("InfotextKey")
    ]
    namespace = {"Any": object}
    exec(compile(ast.Module(body=classes, type_ignores=[]), "ui.py", "exec"), namespace)
    return eval(compile(ast.Expression(key), "ui.py", "eval"), namespace)


def _host_paste_field(key):
    """The two attributes of the WebUI's PasteField (modules/infotext_utils.py)."""
    return (
        key if isinstance(key, str) else None,
        key if callable(key) else None,
    )


def _host_api_value(key, params):
    """Api.apply_infotext (get_field_value, modules/api/api.py) for a script
    input: the type of the component turns the value into the script's."""
    label, function = _host_paste_field(key)
    value = function(params) if function else params.get(label)
    if value is not None and not isinstance(value, bool):
        value = bool(value)
    return value


def _host_pasted_value(key, params):
    """connect_paste (modules/infotext_utils.py) for a checkbox: None leaves
    the box as it is."""
    value = key(params) if callable(key) else params.get(key)
    if value is None:
        return None
    return False if value == "False" else bool(value)


@pytest.mark.parametrize("skip", [True, False])
def test_api_infotext_keeps_skip_img2img_as_saved(skip):
    # The API turned the text of the field into its type with bool(), and
    # bool("False") is True. An img2img request with the infotext of a picture
    # made without Skip img2img and the short form of the arguments (nothing
    # overwrites that index) then skipped the img2img pass.
    from adetailer.args import SkipImg2ImgOrig

    key = _skip_img2img_paste_key()
    value = _host_api_value(key, {"ADetailer skip img2img": str(skip)})
    assert value is skip

    runtime = _load_script(
        methods={"process", "set_skip_img2img"},
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        SkipImg2ImgOrig=SkipImg2ImgOrig,
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.get_args = lambda *_args: []
    script.extra_params = lambda _args: {}
    p = SimpleNamespace(
        init_images=[object()], width=1024, height=768, steps=30,
        sampler_name="DPM++ 2M", extra_generation_params={},
    )
    script.process(p, {"ad_model": "face_yolov8n.pt"}, value, {"ad_model": "None"})

    assert (p.steps, p.width, p.height) == ((1, 128, 128) if skip else (30, 1024, 768))
    assert p.extra_generation_params["ADetailer skip img2img"] is skip


def test_skip_img2img_paste_field_still_works_as_a_key():
    key = _skip_img2img_paste_key()
    # Pasting from the page: unchanged.
    for params, expected in (
        ({"ADetailer skip img2img": "True"}, True),
        ({"ADetailer skip img2img": "False"}, False),
        ({"ADetailer skip img2img": True}, True),
        ({"ADetailer skip img2img": False}, False),
        ({}, None),  # a txt2img picture, or the key among the disregarded ones
    ):
        assert _host_pasted_value(key, params) is expected
        assert _host_api_value(key, params) is expected
    # "Disregard fields from pasted infotext" lists the keys that are strings,
    # and an override setting skips the handled keys by name.
    label, function = _host_paste_field(key)
    assert isinstance(label, str)
    assert function is key
    assert label == "ADetailer skip img2img"
    assert "ADetailer skip img2img" in {key: 1}
    assert "ADetailer skip img2img" in [key]


@pytest.mark.parametrize("skip", [True, False])
def test_pasted_parameters_tick_skip_img2img_again(skip):
    # PNG Info and Send to left Skip img2img as it was: the infotext never
    # wrote the key of its paste field.
    from adetailer.args import SkipImg2ImgOrig

    key = str(_skip_img2img_paste_key())
    runtime = _load_script(
        methods={"process", "set_skip_img2img"},
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        SkipImg2ImgOrig=SkipImg2ImgOrig,
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.get_args = lambda *_args: []
    script.extra_params = lambda _args: {"ADetailer model": "face_yolov8n.pt"}
    p = SimpleNamespace(
        init_images=[object()], width=1024, height=768, steps=30,
        sampler_name="DPM++ 2M", extra_generation_params={},
    )

    script.process(p, True, skip, {})

    written = p.extra_generation_params.get(key)
    # Also False for an img2img picture made without it: pasting it unticks a
    # ticked box (only the True case was written, and the box stayed ticked).
    assert written is skip
    # The WebUI pastes a checkbox's text "True" / "False" as True / False.
    assert str(written) == ("True" if skip else "False")

    # A txt2img picture writes no key, so pasting it leaves the box alone.
    t2i = SimpleNamespace(
        width=1024, height=768, steps=30,
        sampler_name="DPM++ 2M", extra_generation_params={},
    )
    script.process(t2i, True, False, {})
    assert key not in t2i.extra_generation_params


@pytest.mark.parametrize(
    ("second_file", "expected"),
    [
        # img2img Batch tab, "Resize by": the host sets each file's own size.
        ({"width": 1216, "height": 832}, (30, "DPM++ 2M", 1216, 832)),
        # "Append png info": also that file's own steps and sampler.
        (
            {"width": 1216, "height": 832, "steps": 40, "sampler_name": "DDIM"},
            (40, "DDIM", 1216, 832),
        ),
        # A file of its own made with Euler, or with one step, keeps it: the
        # host puts back steps and sampler together.
        ({"steps": 25, "sampler_name": "Euler"}, (25, "Euler", 832, 1216)),
        ({"steps": 1, "sampler_name": "Euler a"}, (1, "Euler a", 832, 1216)),
        # Batch count, loopback, "Resize to": p keeps the throwaway values.
        ({}, (30, "DPM++ 2M", 832, 1216)),
    ],
)
def test_skip_img2img_records_each_batch_files_own_settings(second_file, expected):
    # The host reuses p for every file of the Batch tab; the first file's
    # size, steps and sampler were recorded for all of them, and the later
    # files' throwaway pass ran at full size.
    from adetailer.args import ADetailerArgs, SkipImg2ImgOrig

    runtime = _load_script(
        methods={"process", "set_skip_img2img", "get_width_height"},
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        SkipImg2ImgOrig=SkipImg2ImgOrig,
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.get_args = lambda *_args: []
    script.extra_params = lambda _args: {}
    p = SimpleNamespace(
        init_images=[object()], width=832, height=1216, steps=30,
        sampler_name="DPM++ 2M", extra_generation_params={},
    )
    script.process(p, True, True, {})

    p.init_images = [object()]
    for key, value in second_file.items():
        setattr(p, key, value)
    script.process(p, True, True, {})

    steps, sampler, width, height = expected
    infotext = {
        "Steps": p.steps,
        "Sampler": p.sampler_name,
        "Size": f"{p.width}x{p.height}",
        **p.extra_generation_params,
    }
    assert infotext == {
        "Steps": steps, "Sampler": sampler, "Size": f"{width}x{height}",
        "ADetailer skip img2img": True,
    }
    assert (p.steps, p.sampler_name, p.width, p.height) == (1, "Euler", 128, 128)
    whole = ADetailerArgs(ad_inpaint_only_masked=False)
    assert script.get_width_height(p, whole) == (width, height)


def _standalone_runtime(tmp_path, **host_globals):
    state = SimpleNamespace(
        interrupted=False, skipped=False, stopping_generation=False
    )
    host_globals.setdefault("pause_total_tqdm", nullcontext)
    host_globals.setdefault("opts", SimpleNamespace(samples_format="png"))
    host_globals.setdefault("images", None)
    host_globals.setdefault("all_samplers", [])
    return _load_script(
        methods={
            "run_detailer_on_image", "read_params_txt", "write_params_txt",
            "get_seed", "get_each_tab_seed",
        },
        paths=SimpleNamespace(data_path=str(tmp_path)),
        PARAMS_TXT="params.txt",
        shared=SimpleNamespace(
            sd_model=None,
            opts=SimpleNamespace(data={"ad_same_seed_for_each_tab": False}),
        ),
        state=state,
        ensure_pil_image=lambda image, _mode: image,
        AD_APPLY_SUBDIR="ADetailer-Inpaint",
        get_i=lambda _p: 0,
        **host_globals,
    )


@pytest.mark.parametrize("outcome", ["detailed", "nothing", "error"])
def test_standalone_run_keeps_the_last_generation_in_params_txt(tmp_path, outcome):
    # With an empty prompt the paste button reads params.txt, which the host
    # rewrites for the inner detailer pass.
    params_txt = tmp_path / "params.txt"
    params_txt.write_text("user generation", encoding="utf-8")
    script = _standalone_runtime(tmp_path).AfterDetailerScript()

    def inner(_p, _pp, _args, n=0):
        params_txt.write_text("inner pass", encoding="utf-8")
        if outcome == "error":
            raise RuntimeError("CUDA out of memory")
        return outcome == "detailed"

    script._postprocess_image_inner = inner

    image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )

    assert params_txt.read_text(encoding="utf-8") == "user generation"
    if outcome == "error":
        assert image is None
        assert "failed" in status
    else:
        assert image is not None


@pytest.mark.parametrize("tab", [0, 1, 3])
def test_standalone_run_names_the_tab_it_was_started_from(tmp_path, tab):
    # "Run ADetailer on an image" and folder runs from the 2nd tab or a later
    # one ran their inner pass as the 1st tab (n=0): its console lines and
    # its -ad-preview / -ad-step files named the 1st tab.
    script = _standalone_runtime(tmp_path).AfterDetailerScript()
    tabs = []

    def inner(_p, _pp, _args, n=0):
        tabs.append(n)
        return True

    script._postprocess_image_inner = inner

    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False, tab=tab
    )

    assert status == "✅ ADetailer pass complete."
    assert tabs == [tab]


def _standalone_base_values(tmp_path, family, opts=None, samplers=None, scheds=None):
    """The base values the pass of "Run ADetailer on an image" gets, with the
    model of `family`: (steps, cfg scale, sampler, scheduler, distilled cfg)."""
    names = ["DPM++ 2M", "Euler a", "Euler"] if samplers is None else samplers
    labels = ["Automatic", "Simple", "Beta"] if scheds is None else scheds
    script = _standalone_runtime(
        tmp_path,
        _standalone_family=lambda _args: family,
        all_samplers=[SimpleNamespace(name=name) for name in names],
        schedulers=[SimpleNamespace(label=label) for label in labels],
        opts=opts or SimpleNamespace(samples_format="png"),
    ).AfterDetailerScript()
    seen = []

    def inner(p, _pp, _args, n=0):
        seen.append(p)
        return True

    script._postprocess_image_inner = inner
    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )
    assert status == "✅ ADetailer pass complete."
    p = seen[0]
    return (
        p.steps, p.cfg_scale, p.sampler_name, p.scheduler,
        getattr(p, "distilled_cfg_scale", None),
    )


@pytest.mark.parametrize("family", [None, "sdxl", "sd1", "chroma", "zimage", "sd2"])
def test_standalone_run_keeps_its_base_values_for_other_models(tmp_path, family):
    # Not a Flux model (or not known), and no preset to read (AUTOMATIC1111,
    # reForge): CFG 7, 28 steps and the WebUI's first sampler, as before.
    assert _standalone_base_values(tmp_path, family) == (
        28, 7.0, "DPM++ 2M", "Automatic", None,
    )


# Classic Forge's own Settings > "UI defaults 'sd'", "'xl'" and "'flux'"
# (modules/processing_scripts/sampler.py and modules_forge/main_entry.py),
# with their values out of the box: img2img sampler, scheduler and CFG, no
# steps, and the Distilled CFG under another name (flux_i2i_d_cfg).
_CLASSIC_FORGE_UI_DEFAULTS = {
    "sd_i2i_sampler": "Euler a", "sd_i2i_scheduler": "Automatic", "sd_i2i_cfg": 7,
    "xl_i2i_sampler": "DPM++ 2M SDE", "xl_i2i_scheduler": "Karras", "xl_i2i_cfg": 5,
    "flux_i2i_sampler": "Euler", "flux_i2i_scheduler": "Simple", "flux_i2i_cfg": 1,
    "flux_i2i_d_cfg": 3.5,
}


@pytest.mark.parametrize(
    ("family", "expected"),
    [
        ("sdxl", (28, 5.0, "DPM++ 2M SDE", "Karras", None)),
        ("sd1", (28, 7.0, "Euler a", "Automatic", None)),
        ("flux", (20, 1.0, "Euler", "Simple", None)),
        ("chroma", (28, 7.0, "DPM++ 2M", "Automatic", None)),
    ],
)
def test_standalone_run_on_classic_forge_takes_its_ui_defaults(tmp_path, family, expected):
    # Classic Forge keeps img2img values for SD 1.5, SDXL and Flux under the
    # same option names as Forge Neo's presets: the run takes its sampler,
    # scheduler and CFG, as classic Forge's img2img tab does, with 28 steps
    # (20 for Flux). The README and the CHANGELOG say so.
    opts = SimpleNamespace(samples_format="png", **_CLASSIC_FORGE_UI_DEFAULTS)
    samplers = ["DPM++ 2M", "Euler a", "Euler", "DPM++ 2M SDE"]
    scheds = ["Automatic", "Simple", "Karras"]
    assert _standalone_base_values(tmp_path, family, opts, samplers, scheds) == expected

    said = (
        'On classic Forge (not tested live), which keeps img2img values for SD 1.5, '
        'SDXL and Flux in Settings under "UI defaults", the run takes their '
        "img2img sampler, scheduler and CFG scale"
    )
    docs = _public_docs()
    beta3 = next(
        s for s in docs["CHANGELOG.md"].split("\n## ")[1:]
        if s.startswith("v26.2.0+plus.10.beta.3 ")
    )
    for text in (docs["README.md"], beta3):
        assert said in text
        assert "on classic Forge a Flux model keeps the values of the entry above" not in text
        assert "on classic Forge 20 steps, CFG scale 1, Euler and the Simple scheduler" not in text
        assert "such as classic Forge (not tested live), it uses 20 steps" not in text
        assert "such as classic Forge (not tested live), uses 20 steps" not in text


def test_the_code_comments_say_classic_forge_has_img2img_values_to_read():
    # The comments of the run's base values said that classic Forge has no
    # Flux img2img values to read and named only Forge Neo's presets, while
    # the run reads classic Forge's "UI defaults" too (the test above).
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    lines = source.splitlines()

    def comment_above(code):
        end = next(i for i, line in enumerate(lines) if line.strip().startswith(code))
        start = end
        while lines[start - 1].strip().startswith("#"):
            start -= 1
        return " ".join(line.strip().lstrip("#").strip() for line in lines[start:end])

    tree = ast.parse(source)
    doc = ast.get_docstring(next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_img2img_preset_values"
    ))
    flux = comment_above("_FLUX_STANDALONE = ")
    base = comment_above('steps, cfg_scale, scheduler = 28, 7.0, "Automatic"')
    assert "preset to read (Forge)" not in flux
    for text in (flux, " ".join(doc.split()), base):
        assert "classic Forge's UI defaults" in text
        assert "Forge Neo's preset" in text
    assert "empty for any other model or WebUI" not in " ".join(doc.split())


@pytest.mark.parametrize(
    ("family", "preset"),
    [
        ("sdxl", "xl"), ("sd1", "sd"), ("flux2", "klein"), ("zimage", "zit"),
        ("qwen", "qwen"), ("qwen21", "qwen21"), ("lumina", "lumina"),
        ("wan", "wan"), ("anima", "anima"), ("pid", "pid"), ("krea", "krea"),
        ("moss_image", "moss"),
    ],
)
def test_standalone_run_reads_forge_neos_img2img_preset_of_every_model(tmp_path, family, preset):
    # Forge Neo keeps img2img values for each model family in its presets;
    # the run takes those of the family of its model, as Neo's img2img tab.
    opts = SimpleNamespace(
        samples_format="png",
        **{
            f"{preset}_i2i_sampler": "Euler", f"{preset}_i2i_scheduler": "Beta",
            f"{preset}_i2i_step": 9, f"{preset}_i2i_cfg": 1.0, f"{preset}_i2i_dcfg": 3.0,
        },
    )
    assert _standalone_base_values(tmp_path, family, opts) == (9, 1.0, "Euler", "Beta", 3.0)


def test_standalone_run_reads_only_the_preset_of_its_model(tmp_path):
    # An SDXL model takes the XL preset, not Flux's or another family's.
    opts = SimpleNamespace(
        samples_format="png", flux_i2i_step=20, flux_i2i_cfg=1.0,
        xl_i2i_step=24, xl_i2i_cfg=4.5, xl_i2i_sampler="Euler a",
        xl_i2i_scheduler="Automatic",
    )
    assert _standalone_base_values(tmp_path, "sdxl", opts) == (
        24, 4.5, "Euler a", "Automatic", None,
    )
    # A family without a preset (Chroma) keeps the base values.
    assert _standalone_base_values(tmp_path, "chroma", opts) == (
        28, 7.0, "DPM++ 2M", "Automatic", None,
    )


@pytest.mark.parametrize(
    ("parameters", "note"),
    [
        (
            "a face\nSteps: 20, Sampler: Euler, Schedule type: Beta, CFG scale: 1.0, "
            "Seed: 1, Size: 832x1024, Denoising strength: 0.6, Version: neo-2.33",
            " Used: denoise 0.6, 20 steps, CFG scale 1, Euler (Beta).",
        ),
        (
            "a face\nNegative prompt: blurry\nSteps: 28, Sampler: DPM++ 2M, "
            "Schedule type: Automatic, CFG scale: 7, Denoising strength: 0.4",
            " Used: denoise 0.4, 28 steps, CFG scale 7, DPM++ 2M.",
        ),
        ("Steps: 12, Sampler: Euler a, CFG scale: 4.5", " Used: 12 steps, CFG scale 4.5, Euler a."),
        ("", ""),
        ("just a prompt", ""),
    ],
)
def test_used_values_note_reads_the_values_the_pass_ran_with(parameters, note):
    runtime = _load_script(functions={"_used_values_note"})
    image = Image.new("RGB", (8, 8))
    if parameters:
        image.info["parameters"] = parameters
    assert runtime._used_values_note(image) == note
    assert runtime._used_values_note(None) == ""
    # A result that still has the parameters of the picture it started from
    # was not given the pass's: its values are not the pass's.
    assert runtime._used_values_note(image, parameters or None) == ""


def test_standalone_run_says_the_values_it_used(tmp_path):
    # Issue #9: the status said only "pass complete", so a denoise too low
    # to change a face, or the CFG 7 that burnt a Flux one, stayed unseen.
    script = _standalone_runtime(tmp_path).AfterDetailerScript()

    def inner(_p, pp, _args, n=0):
        result = pp.image.copy()
        result.info["parameters"] = (
            "a face\nSteps: 20, Sampler: Euler, Schedule type: Beta, "
            "CFG scale: 1.0, Denoising strength: 0.6"
        )
        pp.image = result
        return True

    script._postprocess_image_inner = inner
    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )
    assert status == (
        "✅ ADetailer pass complete. Used: denoise 0.6, 20 steps, CFG scale 1, Euler (Beta)."
    )


def test_standalone_run_gives_a_flux_model_flux_values(tmp_path):
    # Issue #9: with Flux dev the pass ran a real CFG 7 (burnt, twice as slow).
    # Without Forge Neo's FLUX preset: Forge's own values for Flux.
    assert _standalone_base_values(tmp_path, "flux") == (
        20, 1.0, "Euler", "Simple", None,
    )


def test_standalone_run_reads_forge_neos_flux_img2img_preset(tmp_path):
    # Settings > presets > FLUX on Forge Neo: what its img2img tab gets.
    opts = SimpleNamespace(
        samples_format="png", flux_i2i_sampler="Euler a",
        flux_i2i_scheduler="Beta", flux_i2i_step=12, flux_i2i_cfg=1.5,
        flux_i2i_dcfg=3.0,
    )
    assert _standalone_base_values(tmp_path, "flux", opts) == (
        12, 1.5, "Euler a", "Beta", 3.0,
    )


def test_standalone_run_keeps_flux_values_for_a_preset_set_to_keep(tmp_path):
    # In the preset 0 means "keep" (the img2img tab skips it); not a value.
    opts = SimpleNamespace(
        samples_format="png", flux_i2i_step=0, flux_i2i_cfg=0.0,
        flux_i2i_sampler="", flux_i2i_dcfg=0,
    )
    assert _standalone_base_values(tmp_path, "flux", opts) == (
        20, 1.0, "Euler", "Simple", None,
    )


def test_standalone_run_with_flux_keeps_a_sampler_the_webui_lacks(tmp_path):
    # A sampler or scheduler the WebUI does not have is not passed on.
    assert _standalone_base_values(
        tmp_path, "flux", samplers=["DPM++ 2M"], scheds=[]
    ) == (20, 1.0, "DPM++ 2M", "Automatic", None)


def test_standalone_run_still_lets_the_tab_choose(tmp_path):
    # The tab's own "Use separate ..." values still win over the Flux ones:
    # the pass reads them through get_steps / get_cfg_scale / get_sampler.
    script = _load_script(methods={"get_steps", "get_cfg_scale", "get_sampler"})
    tab = SimpleNamespace(
        ad_use_steps=True, ad_steps=8, ad_use_cfg_scale=True, ad_cfg_scale=3.5,
        ad_use_sampler=True, ad_sampler="DDIM",
    )
    p = SimpleNamespace(steps=20, cfg_scale=1.0, sampler_name="Euler")
    s = script.AfterDetailerScript()
    assert (s.get_steps(p, tab), s.get_cfg_scale(p, tab), s.get_sampler(p, tab)) == (
        8, 3.5, "DDIM",
    )


@pytest.mark.parametrize(
    ("own", "files", "main", "expected"),
    [
        # The main model, learnt while loaded.
        (None, {}, "flux", "flux"),
        # Not loaded yet (just started, or picked since): its file's header,
        # not the model still loaded (live on Forge Neo: an SDXL main model
        # picked after Flux ran with Flux's values).
        (None, {"main-file": ("sdxl", None)}, None, "sdxl"),
        (None, {"main-file": ("flux", None)}, None, "flux"),
        (None, {}, None, None),
        # The tab's own checkpoint, from its file.
        ("flux1-dev.safetensors", {"tab-file": ("flux", None)}, "sdxl", "flux"),
        ("sdxl.safetensors", {"tab-file": ("sdxl", None)}, "flux", "sdxl"),
        ("unreadable.gguf", {}, "flux", None),
    ],
)
def test_standalone_family_is_the_family_of_the_model_that_runs(own, files, main, expected):
    runtime = _load_script(
        functions={"_standalone_family"},
        _own_checkpoint=lambda _args: own,
        _model_file_facts=lambda path: files.get(path),
        _main_model_family=lambda: main,
        _setting_frozen=lambda _key: False,
        modules=SimpleNamespace(
            sd_models=SimpleNamespace(
                checkpoint_aliases={own: SimpleNamespace(filename="tab-file")},
                model_data=SimpleNamespace(
                    forge_loading_parameters={
                        "checkpoint_info": SimpleNamespace(filename="main-file")
                    }
                ),
            )
        ),
    )
    assert runtime._standalone_family(SimpleNamespace()) == expected


@pytest.mark.parametrize(
    ("listed", "frozen", "main", "files", "expected"),
    [
        # A tab checkpoint the WebUI does not list (an old preset, pasted
        # parameters, a renamed file): the WebUI drops it and the main model
        # runs, so the main model's family, not "unknown" (CFG 7 on Flux).
        (False, False, "flux", {}, "flux"),
        (False, False, None, {"main-file": ("flux", None)}, "flux"),
        # Settings frozen: the pass leaves the checkpoint out, the main runs.
        (True, True, "flux", {"tab-file": ("sdxl", None)}, "flux"),
        # Listed and not frozen: the tab's own checkpoint runs.
        (True, False, "flux", {"tab-file": ("sdxl", None)}, "sdxl"),
    ],
)
def test_standalone_family_of_a_tab_checkpoint_the_pass_does_not_use_is_the_main_one(
    listed, frozen, main, files, expected
):
    asked = []

    def setting_frozen(key):
        asked.append(key)
        return frozen

    runtime = _load_script(
        functions={"_standalone_family"},
        _own_checkpoint=lambda _args: "sdxl.safetensors",
        _model_file_facts=lambda path: files.get(path),
        _main_model_family=lambda: main,
        _setting_frozen=setting_frozen,
        modules=SimpleNamespace(
            sd_models=SimpleNamespace(
                checkpoint_aliases=(
                    {"sdxl.safetensors": SimpleNamespace(filename="tab-file")}
                    if listed
                    else {}
                ),
                model_data=SimpleNamespace(
                    forge_loading_parameters={
                        "checkpoint_info": SimpleNamespace(filename="main-file")
                    }
                ),
            )
        ),
    )
    assert runtime._standalone_family(SimpleNamespace()) == expected
    assert set(asked) <= {"sd_model_checkpoint"}


def test_standalone_family_is_unknown_when_the_webui_lacks_it():
    runtime = _load_script(
        functions={"_standalone_family"},
        _own_checkpoint=lambda _args: "x.safetensors",
        modules=SimpleNamespace(),
    )
    assert runtime._standalone_family(SimpleNamespace()) is None


def test_standalone_family_of_a_main_model_not_loaded_yet_comes_from_the_header_alone(tmp_path):
    # Forge Neo loads the main model only in a generation. Until then its
    # family is read from its file's header, which tells only SD 1.5, SDXL
    # and Flux apart: a Z-Image main model stays unknown (base values) until
    # a generation loaded it. A limit the README and the CHANGELOG state.
    facts, _data = _family_runtime()
    facts._FILE_FACTS_SEEN.clear()
    zimage = _header_file(
        tmp_path / "zimage.safetensors",
        {"cap_embedder.1.weight": (3840, 2560), "x_embedder.weight": (3840, 64)},
    )

    def family(main):
        runtime = _load_script(
            functions={"_standalone_family"},
            _own_checkpoint=lambda _args: None,
            _model_file_facts=facts._model_file_facts,
            _main_model_family=lambda: main,
            modules=SimpleNamespace(
                sd_models=SimpleNamespace(
                    model_data=SimpleNamespace(
                        forge_loading_parameters={
                            "checkpoint_info": SimpleNamespace(filename=zimage)
                        }
                    ),
                )
            ),
        )
        return runtime._standalone_family(SimpleNamespace())

    assert family(None) is None
    assert family("zimage") == "zimage"


def test_the_docs_say_which_main_models_not_loaded_yet_the_header_tells():
    # README and CHANGELOG said a main model not loaded yet is read from its
    # file's header, but the header knows only some families: the others
    # (Z-Image, ...) keep the base values until a generation loaded them.
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))

    def assigned(name):
        return ast.literal_eval(next(
            node.value for node in tree.body
            if isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", "") == name
        ))

    names, presets = assigned("_FAMILY_NAMES"), assigned("_NEO_PRESETS")
    facts = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_model_file_facts"
    )
    told = {
        node.value for node in ast.walk(facts)
        if isinstance(node, ast.Constant) and node.value in names
    }
    shown = [names[key] for key in names if key in told]
    assert len(shown) >= 2
    phrase = f"The header tells only {', '.join(shown[:-1])} and {shown[-1]} apart"
    others = [names[key] for key in presets if key in names and key not in told]
    assert others
    docs = _public_docs()
    beta3 = next(
        s for s in docs["CHANGELOG.md"].split("\n## ")[1:]
        if s.startswith("v26.2.0+plus.10.beta.3 ")
    )
    bullet = next(
        line for line in beta3.splitlines()
        if line.startswith('- **"Run ADetailer on an image" takes Forge Neo')
    )
    section = _readme_section("### Run ADetailer on an image", "### Manual mode")
    # The family of such a model is known when it is the model loaded at the
    # click, or when ADetailer has seen it loaded before in the session (a
    # generation with ADetailer on, an earlier run): not after any generation
    # (ADetailer off, then another model), and also right after picking it.
    rule = (
        "the model loaded at the click", "has already seen it loaded", "ADetailer on",
        # Any earlier run that found it loaded, at its click or after its
        # pass, also with one region (after beta 3).
        "at the click or after the pass of an earlier run",
    )
    wrong = (
        "once the WebUI has loaded it", "picking that model", "or in an earlier run",
        # A run started while that model is loaded learns it at the click,
        # and keeps it after another model.
        "counts only as long as that model is still the one loaded",
    )
    for text in (section, bullet):
        assert phrase in text
        sentence = text[text.index(phrase):].split(". ")[0]
        for name in others:
            assert name in sentence
        assert all(words in sentence for words in rule)
        assert not any(words in sentence for words in wrong)
    assert "until the WebUI has loaded it" not in section
    assert "the WebUI has not loaded yet and whose family" not in section
    # A pass with the tab's own VAE or text encoder loads the main model with
    # other files: the WebUI's own check fails, so nothing is learnt.
    for text in (section, bullet):
        assert "the tab's own VAE or text encoder" in text
    # The notes made after beta 3 tell the same rule, not the old ones.
    development = _after_beta3_changelog_section(docs["CHANGELOG.md"])
    for words in ("until the WebUI has loaded it", "in an earlier run"):
        assert words not in development
    changed = _readme_section("#### Changed in plus.10 beta 3", "\n\n### ")
    assert all(words in changed for words in rule)
    assert not any(words in changed for words in wrong)

    # The rule the sentences tell, as the code has it.
    runtime, data = _family_runtime(main=_ZIMAGE)
    assert runtime._main_model_family() == "zimage"  # loaded at the click
    data.load(_engine(**_SDXL), as_settings_ask=False)  # another model, then back
    assert runtime._main_model_family() == "zimage"  # seen before: its preset
    runtime, data = _family_runtime(main=_ZIMAGE)
    data.load(_engine(**_SDXL), as_settings_ask=False)  # loaded with ADetailer off
    assert runtime._main_model_family() is None  # never seen: the base values
    runtime, data = _family_runtime(main=_ZIMAGE)
    data.load(_engine(**_ZIMAGE), as_settings_ask=False)  # with the tab's own VAE
    assert runtime._main_model_family() is None  # other files: not counted


def test_the_docs_say_that_reload_ui_forgets_the_models_seen_loaded():
    # On Forge and Forge Neo (both on AUTOMATIC1111's base) "Reload UI" runs
    # initialize_rest -> load_scripts, which executes the script file again:
    # _MAIN_FAMILY_SEEN, a module-level dict, starts empty, while the model
    # the WebUI loaded stays loaded. The docs said "in this session" without
    # telling that a Reload UI starts one, and then named only Forge Neo.
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    seen = next(
        node for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "_MAIN_FAMILY_SEEN"
    )
    assert isinstance(seen.value, ast.Dict) and not seen.value.keys
    data = _ForgeModels(_engine(**_ZIMAGE))
    host = {
        "modules": SimpleNamespace(sd_models=SimpleNamespace(model_data=data)),
        "shared": SimpleNamespace(opts=SimpleNamespace(forge_additional_modules=list(_MAIN_FILES))),
    }
    runtime = _load_script(functions=_FAMILY_WARNING_FUNCTIONS, assigns=_FAMILY_WARNING_ASSIGNS, **host)
    runtime._MAIN_FAMILY_SEEN.clear()
    assert runtime._main_model_family() == "zimage"  # loaded at the click
    data.load(_engine(**_SDXL), as_settings_ask=False)  # another model, then back
    assert runtime._main_model_family() == "zimage"  # seen before: its preset
    # Reload UI: the script file runs again, on the same WebUI data.
    reloaded = _load_script(functions=_FAMILY_WARNING_FUNCTIONS, assigns=_FAMILY_WARNING_ASSIGNS, **host)
    assert reloaded._main_model_family() is None  # forgotten, as after a start
    data.load(_engine(**_ZIMAGE))  # the model loaded at the click
    assert reloaded._main_model_family() == "zimage"  # still counts

    # Classic Forge: its "UI defaults" give img2img values for SD 1.5, SDXL
    # and Flux, so an SDXL main model whose file has no header to read (a
    # .ckpt, or a file not found) gets them only once ADetailer has seen it
    # loaded, and a Reload UI forgets it there too.
    from adetailer.args import ADetailerArgs

    classic_data = _ForgeModels(_engine(**_SDXL))
    classic = {
        **host,
        "modules": SimpleNamespace(sd_models=SimpleNamespace(model_data=classic_data)),
        "opts": SimpleNamespace(**_CLASSIC_FORGE_UI_DEFAULTS),
    }
    names = {*_FAMILY_WARNING_FUNCTIONS, "_standalone_family", "_img2img_preset_values"}
    assigns = {*_FAMILY_WARNING_ASSIGNS, "_NEO_PRESETS", "_PRESET_I2I_OPTIONS", "_FLUX_STANDALONE"}
    tab = ADetailerArgs()
    forge = _load_script(functions=names, assigns=assigns, **classic)
    forge._MAIN_FAMILY_SEEN.clear()
    assert forge._img2img_preset_values(forge._standalone_family(tab))["cfg_scale"] == 5
    classic_data.load(_engine(**_FLUX), as_settings_ask=False)  # another model loaded
    assert forge._img2img_preset_values(forge._standalone_family(tab)) == {
        "sampler": "DPM++ 2M SDE", "scheduler": "Karras", "cfg_scale": 5.0,
    }
    forge = _load_script(functions=names, assigns=assigns, **classic)  # Reload UI
    assert forge._standalone_family(tab) is None  # 28 steps and CFG scale 7 again
    assert forge._img2img_preset_values(forge._standalone_family(tab)) == {}

    words = (
        '"Reload UI" in Settings starts a new session: ADetailer then forgets '
        "the models it had seen loaded, as after starting the WebUI, while the "
        "model loaded at the click still counts."
    )
    changelog = _public_docs()["CHANGELOG.md"]
    beta3 = next(s for s in changelog.split("\n## ")[1:] if s.startswith("v26.2.0+plus.10.beta.3 "))
    development = _after_beta3_changelog_section(changelog)
    texts = (
        _readme_section("### Run ADetailer on an image", "### Manual mode"),
        _readme_section("#### Changed in plus.10 beta 3", "\n\n### "),
        next(line for line in beta3.splitlines()
             if line.startswith('- **"Run ADetailer on an image" takes Forge Neo')),
        next(line for line in development.splitlines()
             if line.startswith('- **"Run ADetailer on an image" now remembers the family')),
    )
    for text in texts:
        assert words in text
        assert "On Forge and Forge Neo, " + words in text
        assert 'On Forge Neo, "Reload UI"' not in text
        assert "as after starting Forge Neo, while the model loaded at the click" not in text
        # "So does ..." after it would tie a GGUF or Nunchaku main model to
        # "still counts", the opposite of keeping the base values.
        assert words + " So does" not in text
    # In the beta 3 entry "So does" stays tied to the base values.
    assert "the run keeps 28 steps and CFG scale 7. So does a main model" in texts[2]


@pytest.mark.parametrize("pass_loads", ["main", "tab", "tab_files", "nothing"])
def test_a_run_learns_the_family_of_the_main_model_its_pass_loaded(tmp_path, pass_loads):
    # Forge Neo right after starting, or after picking a Z-Image main model
    # ADetailer had not seen loaded: its header does not tell the family, so
    # the run keeps the base values and its pass loads the model. A run with
    # one region asked for the family only before its pass loaded the model:
    # after another model and back, the next run kept the base values again,
    # while the README says that ADetailer has already seen it loaded in an
    # earlier run. The run now asks once more after its pass. A pass with the
    # tab's own checkpoint, or with the main one and the tab's own VAE or text
    # encoder (other files: the WebUI's own check fails), or no pass at all,
    # teaches nothing.
    family, data = _family_runtime(main=_ZIMAGE)
    data.load(None, as_settings_ask=False)  # not loaded yet
    script = _standalone_runtime(
        tmp_path,
        _main_model_family=family._main_model_family,
        _standalone_family=lambda _args: family._main_model_family(),
    ).AfterDetailerScript()

    def inner(_p, _pp, _args, n=0):
        family._main_model_family()  # the one region, before its pass
        if pass_loads == "main":
            data.load(_engine(**_ZIMAGE))  # the pass loads the main model
        elif pass_loads == "tab":
            data.load(_engine(**_SDXL), as_settings_ask=False)  # the tab's own
        elif pass_loads == "tab_files":
            data.load(_engine(**_ZIMAGE), as_settings_ask=False)  # other files
        return pass_loads != "nothing"

    script._postprocess_image_inner = inner
    script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )
    data.load(_engine(**_SDXL), as_settings_ask=False)  # another model, then back
    expected = "zimage" if pass_loads == "main" else None
    assert family._main_model_family() == expected


def test_a_gguf_main_model_not_loaded_yet_keeps_the_base_values_as_the_docs_say(tmp_path):
    # A Flux main model in GGUF, common on Forge Neo, has no .safetensors
    # header: until the WebUI loaded it (right after starting Forge Neo or
    # picking it), its family is unknown and the run keeps 28 steps, CFG 7
    # and the first sampler; in a folder batch only the first picture, since
    # the pass loads the model. A limit the README and the CHANGELOG state.
    facts, _data = _family_runtime()
    facts._FILE_FACTS_SEEN.clear()
    gguf = tmp_path / "flux1-dev-Q8_0.gguf"
    gguf.write_bytes(b"GGUF" + bytes(60))
    assert facts._model_file_facts(gguf) is None

    def family(main):
        runtime = _load_script(
            functions={"_standalone_family"},
            _own_checkpoint=lambda _args: None,
            _model_file_facts=facts._model_file_facts,
            _main_model_family=lambda: main,
            modules=SimpleNamespace(
                sd_models=SimpleNamespace(
                    model_data=SimpleNamespace(
                        forge_loading_parameters={
                            "checkpoint_info": SimpleNamespace(filename=str(gguf))
                        }
                    ),
                )
            ),
        )
        return runtime._standalone_family(SimpleNamespace())

    assert family(None) is None
    assert family("flux") == "flux"

    phrase = "a main model in another format than `.safetensors`, such as a flux model in gguf"
    section = _readme_section("### Run ADetailer on an image", "### Manual mode").lower()
    assert phrase in section
    assert "the first picture of a folder batch keeps the values above" in section
    assert "a folder batch uses the same settings." not in section
    changed = _readme_section("#### Changed in plus.10 beta 3", "\n\n### ").lower()
    assert phrase in changed
    assert "the first picture of a folder batch" in changed
    beta3 = next(
        s for s in _public_docs()["CHANGELOG.md"].split("\n## ")[1:]
        if s.startswith("v26.2.0+plus.10.beta.3 ")
    )
    bullet = next(
        line for line in beta3.splitlines()
        if line.startswith('- **"Run ADetailer on an image" takes Forge Neo')
    ).lower()
    assert phrase in bullet
    assert "the first picture of a folder batch keeps those values" in bullet


def test_a_nunchaku_flux_main_model_not_loaded_yet_keeps_the_base_values_as_the_docs_say(
    tmp_path,
):
    # A Flux model in Nunchaku (SVDQ) format is a .safetensors file, but with
    # the diffusers names of its quantized blocks, not the keys the header
    # check tells Flux by: until ADetailer has seen it loaded (Forge Neo
    # loads it with its Flux engine), the run keeps 28 steps, CFG 7 and the
    # first sampler, as with a GGUF file. The docs said that the header tells
    # Flux apart without this exception.
    facts, _data = _family_runtime()
    facts._FILE_FACTS_SEEN.clear()
    svdq = _header_file(
        tmp_path / "svdq-int4_r32-flux.1-dev.safetensors",
        {
            "x_embedder.weight": (3072, 64),
            "transformer_blocks.0.attn.to_qkv.qweight": (9216, 1536),
            "single_transformer_blocks.0.mlp_fc1.qweight": (12288, 1536),
            "time_text_embed.guidance_embedder.linear_1.weight": (3072, 256),
        },
    )
    assert facts._model_file_facts(svdq) == (None, None)

    def family(main):
        runtime = _load_script(
            functions={"_standalone_family"},
            _own_checkpoint=lambda _args: None,
            _model_file_facts=facts._model_file_facts,
            _main_model_family=lambda: main,
            modules=SimpleNamespace(
                sd_models=SimpleNamespace(
                    model_data=SimpleNamespace(
                        forge_loading_parameters={
                            "checkpoint_info": SimpleNamespace(filename=svdq)
                        }
                    ),
                )
            ),
        )
        return runtime._standalone_family(SimpleNamespace())

    assert family(None) is None
    assert family("flux") == "flux"

    phrase = "a flux model in nunchaku (svdq) format"
    section = _readme_section("### Run ADetailer on an image", "### Manual mode").lower()
    changed = _readme_section("#### Changed in plus.10 beta 3", "\n\n### ").lower()
    beta3 = next(
        s for s in _public_docs()["CHANGELOG.md"].split("\n## ")[1:]
        if s.startswith("v26.2.0+plus.10.beta.3 ")
    )
    bullet = next(
        line for line in beta3.splitlines()
        if line.startswith('- **"Run ADetailer on an image" takes Forge Neo')
    ).lower()
    alt = next(
        line for line in _public_docs()["README.md"].splitlines()
        if 'src="docs/img/cover-plus10.jpg"' in line
    ).lower()
    for text in (section, changed, bullet):
        assert phrase in text
    # The stable cover promises the preset only when ADetailer recognises
    # the family, which a Nunchaku main model not loaded yet is not.
    assert "when adetailer recognises the family" in alt
    assert "SVDQ: other engines" not in _SCRIPT_PATH.read_text(encoding="utf-8")


# A picture's parameters as the WebUI writes them, with a tab's own prompt in
# the last line.
_SAVED_PARAMETERS = (
    "a woman in a garden, smile\n"
    "detailed eyes\n"
    "Negative prompt: blurry, lowres\n"
    'Steps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1, Size: 64x64, '
    'ADetailer model: face_yolov8n.pt, ADetailer prompt: "detailed face, smile", '
    "ADetailer version: 26.2.0"
)


def _webui_info_reader(image):
    """The WebUI's images.read_info_from_image, with Pillow instead of
    piexif: the PNG "parameters" text, else the EXIF comment of a JPEG or
    WebP (its "UNICODE" form), else the picture's own comment (a JPEG's COM
    segment)."""
    items = dict(image.info or {})
    text = items.pop("parameters", None)
    if "exif" in items:
        exif = Image.Exif()
        exif.load(items["exif"])
        comment = exif.get_ifd(0x8769).get(0x9286, b"")
        if comment.startswith(b"UNICODE\x00"):
            comment = comment[8:].decode("utf-16-be")
        if comment:
            text = comment
    elif "comment" in items:
        comment = items["comment"]
        if isinstance(comment, bytes):
            comment = comment.decode("utf8", errors="ignore")
        text = comment
    return text, items


def _picture_with_parameters(kind, text=_SAVED_PARAMETERS, mode="RGB"):
    """A picture read back from the bytes of a file the WebUI saved."""
    return Image.open(io.BytesIO(_saved_picture_bytes(kind, text, mode)))


def _saved_picture_bytes(kind, text=_SAVED_PARAMETERS, mode="RGB"):
    """The file of a picture with its parameters saved as the WebUI saves
    them: a PNG text chunk, the EXIF comment of a JPEG or WebP; "plain" is a
    PNG without them."""
    from PIL import PngImagePlugin

    buf = io.BytesIO()
    image = Image.new(mode, (64, 64), "white")
    if kind == "png":
        info = PngImagePlugin.PngInfo()
        info.add_text("parameters", text)
        image.save(buf, "PNG", pnginfo=info)
    elif kind == "plain":
        image.save(buf, "PNG")
    else:
        exif = Image.Exif()
        exif[0x8769] = {0x9286: b"UNICODE\x00" + text.encode("utf-16-be")}
        image.save(buf, kind, exif=exif)
    return buf.getvalue()


def _prompt_runtime(tmp_path, *, on, reader=_webui_info_reader, **host):
    data = {"ad_apply_prompt_from_image": on} if on is not None else {}
    reads = []

    def read(image):
        reads.append(image)
        return reader(image)

    host.setdefault(
        "images", SimpleNamespace(read_info_from_image=read) if reader else None
    )
    host.setdefault("opts", SimpleNamespace(samples_format="png", data=data))
    script = _standalone_runtime(tmp_path, **host).AfterDetailerScript()
    shells = []

    def inner(p, _pp, _args, n=0):
        shells.append(p)
        return True

    script._postprocess_image_inner = inner
    return script, shells, reads


@pytest.mark.parametrize("on", [None, False])
def test_image_prompt_option_off_keeps_an_empty_main_prompt(tmp_path, capsys, on):
    # Off (or never saved): the pass is the one of before, and the picture's
    # parameters are not even read.
    script, shells, reads = _prompt_runtime(tmp_path, on=on)

    _image, status = script.run_detailer_on_image(
        _picture_with_parameters("png"), SimpleNamespace(), save=False
    )

    assert status == "✅ ADetailer pass complete."
    (p,) = shells
    assert (p.prompt, p.negative_prompt) == ("", "")
    assert (p.all_prompts, p.all_negative_prompts) == ([""], [""])
    assert reads == []
    assert "saved prompt" not in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["png", "JPEG", "WEBP"])
def test_image_prompt_option_takes_the_prompts_saved_in_the_picture(tmp_path, kind):
    # On: the main prompt and negative prompt are those of the picture, as in
    # the generation that made it, so an empty tab prompt or [PROMPT] reuses
    # them. The parameters line, with the tab's "ADetailer prompt", is not.
    script, shells, _reads = _prompt_runtime(tmp_path, on=True)

    _image, status = script.run_detailer_on_image(
        _picture_with_parameters(kind), SimpleNamespace(), save=False
    )

    assert status == "✅ ADetailer pass complete."
    (p,) = shells
    main = "a woman in a garden, smile\ndetailed eyes"
    assert (p.prompt, p.negative_prompt) == (main, "blurry, lowres")
    assert (p.all_prompts, p.all_negative_prompts) == ([main], ["blurry, lowres"])
    assert "ADetailer" not in p.prompt + p.negative_prompt


def test_image_prompt_option_reads_a_cut_out_before_its_background_is_filled(
    tmp_path,
):
    # The transparency is filled with a new picture, which has no parameters.
    filled, reads = [], []

    def flatten(image, _colour):
        filled.append(image)
        return Image.new("RGB", image.size, "white")

    def read(image):
        reads.append(image)
        return _webui_info_reader(image)

    script, shells, _reads = _prompt_runtime(
        tmp_path, on=True,
        images=SimpleNamespace(read_info_from_image=read, flatten=flatten),
        opts=SimpleNamespace(
            samples_format="png", img2img_background_color="#ffffff",
            data={"ad_apply_prompt_from_image": True},
        ),
    )
    cut_out = _picture_with_parameters("png", mode="RGBA").convert("RGBA")

    script.run_detailer_on_image(cut_out, SimpleNamespace(), save=False)

    assert filled
    assert len(reads) == 1
    assert reads[0] is cut_out
    assert shells[0].prompt == "a woman in a garden, smile\ndetailed eyes"


def test_image_prompt_option_without_saved_parameters_says_so(tmp_path, capsys):
    script, shells, _reads = _prompt_runtime(tmp_path, on=True)

    _image, status = script.run_detailer_on_image(
        _picture_with_parameters("plain"), SimpleNamespace(), save=False
    )

    (p,) = shells
    assert (p.prompt, p.negative_prompt, p.all_prompts) == ("", "", [""])
    assert status == (
        "✅ ADetailer pass complete. The image has no saved prompt, so the main "
        "prompt was empty."
    )
    assert "the image has no saved prompt" in capsys.readouterr().err

    # Also when the pass finds nothing to inpaint.
    script._postprocess_image_inner = lambda *_args, **_kwargs: False
    _image, status = script.run_detailer_on_image(
        _picture_with_parameters("plain"), SimpleNamespace(), save=False
    )
    assert status.startswith("ℹ️ Nothing detected")
    assert status.endswith("so the main prompt was empty.")


# What the WebUI writes on the result of a region's img2img pass: its first
# lines are the region's prompts, i.e. the tab's, not the picture's.
_REGION_PARAMETERS = (
    "detailed face\n"
    "Negative prompt: bad face\n"
    "Steps: 28, Sampler: Euler a, CFG scale: 7.0, Seed: 5, Size: 64x64, "
    "Denoising strength: 0.4, ADetailer model: face_yolov8n.pt, "
    'ADetailer prompt: "detailed face", ADetailer version: 26.2.0'
)
_REGION_PARAMETERS_LINE = _REGION_PARAMETERS.split("\n")[-1]


def _region_pass_runtime(tmp_path, *, on, saved=None, reader=_webui_info_reader):
    """_prompt_runtime whose inner pass returns, like the WebUI's, a new
    picture with the region pass's parameters; `saved` collects the
    keywords of each save to the ADetailer-Inpaint folder."""

    def save_image(_image, _path, _basename, **kwargs):
        saved.append(kwargs)

    script, shells, reads = _prompt_runtime(
        tmp_path, on=on,
        images=SimpleNamespace(
            read_info_from_image=reader, save_image=save_image
        ),
        opts=SimpleNamespace(
            samples_format="png", outdir_samples=str(tmp_path / "out"),
            data={"ad_apply_prompt_from_image": on} if on is not None else {},
        ),
    )
    script._standalone_infotext_p = lambda p: p

    def inner(p, pp, _args, n=0):
        shells.append(p)
        result = Image.new("RGB", (64, 64))
        result.info["parameters"] = _REGION_PARAMETERS  # set by the WebUI's pass
        pp.image = result
        return True

    script._postprocess_image_inner = inner
    return script, shells


@pytest.mark.parametrize("save", [False, True])
def test_image_prompt_option_gives_the_result_the_pictures_own_prompts(tmp_path, save):
    # The result recorded the region pass's prompt (the tab's) as its main
    # prompt: a second run on it, with the hand tab and an empty prompt or
    # [PROMPT], redrew the hands with the face tab's prompt.
    saved = []
    script, shells = _region_pass_runtime(tmp_path, on=True, saved=saved)

    result, status = script.run_detailer_on_image(
        _picture_with_parameters("png"), SimpleNamespace(), save=save
    )

    assert status.startswith("✅ ADetailer pass complete.")
    expected = (
        "a woman in a garden, smile\ndetailed eyes\n"
        "Negative prompt: blurry, lowres\n" + _REGION_PARAMETERS_LINE
    )
    assert result.info["parameters"] == expected
    assert [kwargs["info"] for kwargs in saved] == ([expected] if save else [])

    # The next run on the result starts from the picture's prompts.
    script.run_detailer_on_image(result, SimpleNamespace(), save=False)
    main = "a woman in a garden, smile\ndetailed eyes"
    assert (shells[1].prompt, shells[1].negative_prompt) == (main, "blurry, lowres")


_SAVED_WITH_COMMENTS = (
    "a woman # old try <lora:style:1>\nsmile /* note */\n"
    "Negative prompt: blurry // lowres\n" + _SAVED_PARAMETERS.split("\n")[-1]
)


@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize(
    ("strip", "data", "prompt", "negative"),
    [
        # Forge Neo with Save Raw Comments: the pass runs without its
        # Comments script, so the comments (and a LoRA in one) are taken out.
        ("_neo_strip_comments", {}, "a woman\nsmile ", "blurry"),
        # AUTOMATIC1111's syntax: "#" alone.
        ("_a1111_strip_comments", {}, "a woman \nsmile /* note */", "blurry // lowres"),
        # Prompt comments off, or a WebUI without the script: as saved.
        (
            "_neo_strip_comments", {"enable_prompt_comments": False},
            "a woman # old try <lora:style:1>\nsmile /* note */", "blurry // lowres",
        ),
        (None, {}, "a woman # old try <lora:style:1>\nsmile /* note */", "blurry // lowres"),
    ],
)
def test_image_prompt_option_takes_the_comments_out_of_the_pass_only(
    tmp_path, save, strip, data, prompt, negative
):
    saved = []
    strip = globals()[strip] if strip else None  # defined further down
    comments = SimpleNamespace(
        script_class=type("ScriptStripComments", (), {"__module__": "comments.py"}),
        module=SimpleNamespace(strip_comments=strip),
    )
    script, shells = _region_pass_runtime(tmp_path, on=True, saved=saved)
    _globals = script.run_detailer_on_image.__globals__
    _globals["scripts"] = SimpleNamespace(scripts_data=[comments] if strip else [])
    _globals["opts"].data.update(data)

    result, status = script.run_detailer_on_image(
        _picture_with_parameters("png", _SAVED_WITH_COMMENTS), SimpleNamespace(),
        save=save,
    )

    assert status.startswith("✅ ADetailer pass complete.")
    (p,) = shells
    assert (p.prompt, p.negative_prompt) == (prompt, negative)
    assert (p.all_prompts, p.all_negative_prompts) == ([prompt], [negative])
    # The result keeps the prompts saved in the picture, comments included.
    expected = (
        "a woman # old try <lora:style:1>\nsmile /* note */\n"
        "Negative prompt: blurry // lowres\n" + _REGION_PARAMETERS_LINE
    )
    assert result.info["parameters"] == expected
    assert [kwargs["info"] for kwargs in saved] == ([expected] if save else [])


@pytest.mark.parametrize(("on", "kind"), [(None, "png"), (False, "png")])
def test_image_prompt_option_off_or_unread_keeps_the_results_parameters(
    tmp_path, on, kind
):
    # Off: the result keeps the pass's parameters exactly as the WebUI wrote
    # them. (With the option on and no prompt read from the picture, it no
    # longer does: see the test below.)
    saved = []
    script, _shells = _region_pass_runtime(tmp_path, on=on, saved=saved)

    result, _status = script.run_detailer_on_image(
        _picture_with_parameters(kind), SimpleNamespace(), save=True
    )

    assert result.info["parameters"] == _REGION_PARAMETERS
    assert saved[0]["info"] == _REGION_PARAMETERS


def _unreadable(_image):
    msg = "bad EXIF data"
    raise ValueError(msg)


@pytest.mark.parametrize("reader", [_webui_info_reader, _unreadable], ids=["none", "unread"])
@pytest.mark.parametrize("save", [False, True])
def test_image_prompt_option_gives_a_result_without_a_read_prompt_an_empty_one(
    tmp_path, reader, save
):
    # On, a picture without saved parameters (a camera photo) or whose
    # parameters couldn't be read: the main prompt used was empty. The result
    # used to keep the pass's parameters, whose main prompt is the region's
    # img2img prompt, i.e. the face tab's: a second run on the result with
    # the hand tab and an empty prompt or [PROMPT] took "detailed face" as
    # the picture's own and redrew the hands with it. It records the empty
    # main prompts used, without a negative, and the parameters line.
    saved = []
    script, shells = _region_pass_runtime(
        tmp_path, on=True, saved=saved, reader=reader
    )

    result, status = script.run_detailer_on_image(
        _picture_with_parameters("plain"), SimpleNamespace(), save=save
    )

    assert status.startswith("✅ ADetailer pass complete.")
    assert "so the main prompt was empty" in status
    assert result.info["parameters"] == _REGION_PARAMETERS_LINE
    assert "ADetailer prompt" in result.info["parameters"]
    assert [kwargs["info"] for kwargs in saved] == (
        [_REGION_PARAMETERS_LINE] if save else []
    )

    # The next run on the result starts from the empty prompts, not the tab's.
    if reader is _webui_info_reader:
        script.run_detailer_on_image(result, SimpleNamespace(), save=False)
        assert (shells[1].prompt, shells[1].negative_prompt) == ("", "")


@pytest.mark.parametrize(
    ("prompts", "expected"),
    [
        (("a cat\nsitting", "blurry"), "a cat\nsitting\nNegative prompt: blurry\n"),
        (("a cat", ""), "a cat\n"),
        (("", "blurry"), "Negative prompt: blurry\n"),
        (("", ""), ""),
    ],
)
def test_result_parameters_take_the_pictures_prompts_as_the_webui_writes_them(
    prompts, expected
):
    runtime = _load_script(functions={"_with_prompts_saved_in_image"})

    text = runtime._with_prompts_saved_in_image(_REGION_PARAMETERS, *prompts)

    assert text == expected + _REGION_PARAMETERS_LINE


@pytest.mark.parametrize("images", [None, SimpleNamespace()])
def test_image_prompt_option_on_a_webui_without_the_reader(tmp_path, capsys, images):
    # No reader of the saved parameters: the pass runs as with the option
    # off, and the status says why the prompt is empty.
    script, shells, _reads = _prompt_runtime(tmp_path, on=True, images=images)

    image, status = script.run_detailer_on_image(
        _picture_with_parameters("png"), SimpleNamespace(), save=False
    )

    assert image is not None
    (p,) = shells
    assert (p.prompt, p.negative_prompt, p.all_prompts) == ("", "", [""])
    assert status == (
        "✅ ADetailer pass complete. The prompt saved in the image couldn't be "
        "read, so the main prompt was empty."
    )
    err = capsys.readouterr().err
    assert "couldn't read the prompt saved in the image" in err
    assert err.isascii()


def _picture_with_unreadable_exif():
    """A picture whose EXIF is not EXIF at all: Pillow can't read it."""
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, "PNG", exif=b"Exif\x00\x00garbage")
    return Image.open(io.BytesIO(buf.getvalue()))


def test_image_prompt_option_survives_a_reader_that_fails(tmp_path, capsys):
    # The reader fails and the EXIF can't be read without it either: the
    # pass runs with an empty main prompt, as before.
    def broken(_image):
        msg = "bad EXIF data"
        raise ValueError(msg)

    script, shells, _reads = _prompt_runtime(tmp_path, on=True, reader=broken)

    image, status = script.run_detailer_on_image(
        _picture_with_unreadable_exif(), SimpleNamespace(), save=False
    )

    assert image is not None
    assert shells[0].prompt == ""
    assert status.endswith("couldn't be read, so the main prompt was empty.")
    err = capsys.readouterr().err
    assert "couldn't read the prompt saved in the image (bad EXIF data)" in err
    assert err.isascii()


def test_image_prompt_option_reads_the_exif_comment_when_the_reader_fails(tmp_path):
    # The reader fails, but the EXIF comment can be read without it: the
    # picture's prompts are used. They used to be left out ("couldn't be
    # read").
    def broken(_image):
        msg = "bad EXIF data"
        raise ValueError(msg)

    script, shells, _reads = _prompt_runtime(tmp_path, on=True, reader=broken)

    _image, status = script.run_detailer_on_image(
        _picture_with_parameters("JPEG"), SimpleNamespace(), save=False
    )

    assert (shells[0].prompt, shells[0].negative_prompt) == (
        "a woman in a garden, smile\ndetailed eyes",
        "blurry, lowres",
    )
    assert status == "✅ ADetailer pass complete."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Only a prompt, no negative.
        ("a cat\nSteps: 20, Sampler: Euler a, CFG scale: 7", ("a cat", "")),
        # A negative prompt over two lines.
        (
            "a cat\nNegative prompt: blurry\nlowres\nSteps: 20, Seed: 1, Size: 64x64",
            ("a cat", "blurry\nlowres"),
        ),
        # A prompt over two lines.
        (
            "a cat,\nsitting on a sofa\nNegative prompt: blurry\n"
            "Steps: 20, Sampler: Euler a, CFG scale: 7",
            ("a cat,\nsitting on a sofa", "blurry"),
        ),
        # No parameters line: not the WebUI's parameters.
        ("a cat\nNegative prompt: blurry", None),
        # An empty prompt saved with its parameters.
        ("Negative prompt: blurry\nSteps: 20, Seed: 1, Size: 64x64", ("", "blurry")),
    ],
)
def test_image_prompt_is_split_as_the_webui_splits_it(text, expected):
    runtime = _load_script(
        functions={"_prompts_saved_in_image"},
        images=SimpleNamespace(read_info_from_image=lambda _image: (text, {})),
    )

    assert runtime._prompts_saved_in_image(object()) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A camera's blank EXIF comment, read back as NUL characters.
        ("\x00" * 264, None),
        ("\x00" * 8 + "  \n\x00", None),
        # Parameters padded with them.
        ("a cat\nSteps: 20, Seed: 1, Size: 64x64\x00\x00\x00", ("a cat", "")),
    ],
    ids=["blank", "blank-with-spaces", "padded"],
)
def test_image_prompt_leaves_out_the_nul_characters_of_a_blank_comment(text, expected):
    runtime = _load_script(
        functions={"_prompts_saved_in_image"},
        images=SimpleNamespace(read_info_from_image=lambda _image: (text, {})),
    )

    assert runtime._prompts_saved_in_image(object()) == expected


def test_image_prompt_option_counts_a_camera_photo_as_without_a_prompt(tmp_path, capsys):
    # The photo was taken as one with a prompt made of NUL characters: it was
    # not counted among those without one, and the NULs reached the result.
    script, shells, _reads = _prompt_runtime(
        tmp_path, on=True, reader=lambda _image: ("\x00" * 264, {})
    )

    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )

    assert (shells[0].prompt, shells[0].negative_prompt) == ("", "")
    assert status.endswith("The image has no saved prompt, so the main prompt was empty.")
    assert "the image has no saved prompt" in capsys.readouterr().err


_OTHER_PROGRAMS_COMMENTS = [
    "Created with GIMP",
    "CREATOR: gd-jpeg v1.0 (using IJG JPEG v62), quality = 90\n",
    "OLYMPUS DIGITAL CAMERA",
]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        *[(comment, None) for comment in _OTHER_PROGRAMS_COMMENTS],
        # The WebUI's own parameters, with and without a negative prompt.
        (
            "a cat\nNegative prompt: blurry\nSteps: 20, Sampler: Euler a, CFG scale: 7",
            ("a cat", "blurry"),
        ),
        ("a cat\nSteps: 20, Sampler: Euler a, CFG scale: 7", ("a cat", "")),
        # A prompt over more lines.
        (
            "a cat,\nsitting\non a sofa\nSteps: 20, Sampler: Euler a, CFG scale: 7",
            ("a cat,\nsitting\non a sofa", ""),
        ),
    ],
    ids=["gimp", "gd-jpeg", "camera", "webui", "webui-no-negative", "webui-lines"],
)
def test_image_prompt_takes_only_the_webuis_parameters(text, expected):
    # The WebUI's reader also gives back another program's comment: it was
    # taken as the picture's prompt.
    runtime = _load_script(
        functions={"_prompts_saved_in_image"},
        images=SimpleNamespace(read_info_from_image=lambda _image: (text, {})),
    )

    assert runtime._prompts_saved_in_image(object()) == expected


def _jpeg_with_comment(comment):
    """A JPEG without EXIF and with a COM comment, as GIMP or libgd save it."""
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, "JPEG", comment=comment.encode())
    return Image.open(io.BytesIO(buf.getvalue()))


@pytest.mark.parametrize(
    "picture",
    [
        lambda: _jpeg_with_comment(_OTHER_PROGRAMS_COMMENTS[0]),
        lambda: _jpeg_with_comment(_OTHER_PROGRAMS_COMMENTS[1]),
        lambda: _picture_with_parameters("JPEG", _OTHER_PROGRAMS_COMMENTS[2]),
    ],
    ids=["gimp", "gd-jpeg", "camera"],
)
def test_image_prompt_option_counts_another_programs_comment_as_no_prompt(
    tmp_path, capsys, picture
):
    # On and with an empty tab prompt, the pass inpainted with "Created with
    # GIMP" as its prompt, the result recorded it and a folder didn't count
    # the photo among those without a prompt.
    script, shells, reads = _prompt_runtime(tmp_path, on=True)

    _image, status = script.run_detailer_on_image(picture(), SimpleNamespace(), save=False)

    assert len(reads) == 1
    assert (shells[0].prompt, shells[0].negative_prompt) == ("", "")
    assert shells[0].all_prompts == [""]
    assert status.endswith("The image has no saved prompt, so the main prompt was empty.")
    assert "the image has no saved prompt" in capsys.readouterr().err


# A camera's EXIF comment with three "Name: value" pairs, as many as the
# WebUI's rule for its parameters line asks.
_CAMERA_PAIRS_COMMENT = "Make: Canon, Model: EOS, ISO: 100"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (_CAMERA_PAIRS_COMMENT, None),
        ("ab: b, cd: d, ef: f", None),
        ("a: b, c: d, e: f", None),
        # "Steps" is not the first pair: not a line the WebUI writes.
        ("Make: Canon, Steps: 3, ISO: 100", None),
        ("a cat\nMake: Canon, Model: EOS, ISO: 100", None),
        # The WebUI's own parameters, without and with Hires.
        (
            "a cat\nNegative prompt: blurry\n"
            "Steps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1, Size: 64x64",
            ("a cat", "blurry"),
        ),
        (
            "a cat\nNegative prompt: blurry\n"
            "Steps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1, Size: 64x64, "
            'Denoising strength: 0.5, Hires prompt: "a cat, detailed eyes", '
            "Hires upscale: 2, Hires steps: 10, Hires upscaler: Latent",
            ("a cat", "blurry"),
        ),
        # With the "Template:" of Dynamic Prompts.
        (
            "a red car\nNegative prompt: ugly\n"
            "Steps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1, Size: 64x64, "
            'Template: "a {red|blue} car", Negative Template: ugly',
            ("a red car", "ugly"),
        ),
        # A prompt that has pairs itself.
        (
            "a: b, c: d, e: f\nSteps: 20, Sampler: Euler a, CFG scale: 7",
            ("a: b, c: d, e: f", ""),
        ),
        # Only the parameters line: a picture made with an empty prompt.
        ("Steps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1", ("", "")),
        # A NovelAI picture, as Forge Neo's reader turns it into parameters
        # (lines indented).
        (
            "a cat\n    Negative prompt: blurry\n"
            "    Steps: 28, Sampler: Euler a, CFG scale: 5, Seed: 1, Size: 64x64",
            ("a cat", "blurry"),
        ),
    ],
    ids=[
        "camera", "two-letter-pairs", "one-letter-pairs", "steps-not-first",
        "camera-two-lines", "webui", "webui-hires", "dynamic-prompts-template",
        "prompt-with-pairs", "empty-prompt", "novelai-indented",
    ],
)
def test_image_prompt_needs_the_webuis_steps_first(text, expected):
    # A camera's comment with three "Name: value" pairs passed as the WebUI's
    # parameters with an empty prompt: the photo was not counted as one
    # without a saved prompt. The WebUI always writes "Steps" first.
    runtime = _load_script(
        functions={"_prompts_saved_in_image"},
        images=SimpleNamespace(read_info_from_image=lambda _image: (text, {})),
    )

    assert runtime._prompts_saved_in_image(object()) == expected


def test_image_prompt_option_counts_a_camera_comment_with_pairs_as_no_prompt(
    tmp_path, capsys
):
    script, shells, _reads = _prompt_runtime(tmp_path, on=True)

    _image, status = script.run_detailer_on_image(
        _picture_with_parameters("JPEG", _CAMERA_PAIRS_COMMENT),
        SimpleNamespace(),
        save=False,
    )

    assert (shells[0].prompt, shells[0].negative_prompt) == ("", "")
    assert status.endswith("The image has no saved prompt, so the main prompt was empty.")
    assert "the image has no saved prompt" in capsys.readouterr().err


def _webui_reader_of_any_exif_comment(image):
    """_webui_info_reader with the WebUI's (piexif's) reading of an EXIF
    comment in any form: "ASCII" text, "UNICODE" text, or, for any other
    form (a blank comment of zero bytes too), the bytes as UTF-8."""
    items = dict(image.info or {})
    text = items.pop("parameters", None)
    if "exif" in items:
        exif = Image.Exif()
        exif.load(items["exif"])
        comment = exif.get_ifd(0x8769).get(0x9286, b"")
        if comment.startswith(b"UNICODE\x00"):
            comment = comment[8:].decode("utf-16-be")
        elif comment.startswith(b"ASCII\x00\x00\x00"):
            comment = comment[8:].decode("ascii")
        else:
            comment = comment.decode("utf8", errors="ignore")
        if comment:
            text = comment
    return text, items


def _png_with_parameters_and_exif_comment(text, comment):
    """A PNG with the WebUI's "parameters" text and also an EXIF comment
    (`comment`, raw bytes), as a camera or another program leaves it."""
    from PIL import PngImagePlugin

    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", text)
    exif = Image.Exif()
    exif[0x8769] = {0x9286: comment}
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, "PNG", pnginfo=info, exif=exif)
    return Image.open(io.BytesIO(buf.getvalue()))


_EXIF_WEBUI_PARAMETERS = (
    "a dog\nNegative prompt: noisy\nSteps: 30, Sampler: Euler a, CFG scale: 5"
)


@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        # A camera's blank comment, read back as NUL characters.
        (b"\x00" * 16, ("a woman in a garden, smile\ndetailed eyes", "blurry, lowres")),
        (
            b"ASCII\x00\x00\x00OLYMPUS DIGITAL CAMERA",
            ("a woman in a garden, smile\ndetailed eyes", "blurry, lowres"),
        ),
        (
            b"ASCII\x00\x00\x00" + _CAMERA_PAIRS_COMMENT.encode(),
            ("a woman in a garden, smile\ndetailed eyes", "blurry, lowres"),
        ),
        # A comment that is the WebUI's parameters itself still comes first,
        # as for the WebUI's reader.
        (
            b"UNICODE\x00" + _EXIF_WEBUI_PARAMETERS.encode("utf-16-be"),
            ("a dog", "noisy"),
        ),
    ],
    ids=["blank-exif", "camera-exif", "camera-pairs-exif", "webui-exif"],
)
def test_image_prompt_reads_a_pngs_parameters_under_another_exif_comment(
    comment, expected
):
    # The WebUI's reader prefers any non-empty EXIF comment to a PNG's
    # "parameters": a blank or a camera's one hid them, and the picture
    # counted as one without a saved prompt.
    picture = _png_with_parameters_and_exif_comment(_SAVED_PARAMETERS, comment)
    assert "exif" in picture.info
    runtime = _load_script(
        functions={"_prompts_saved_in_image"},
        images=SimpleNamespace(read_info_from_image=_webui_reader_of_any_exif_comment),
    )

    assert runtime._prompts_saved_in_image(picture) == expected


@pytest.mark.parametrize(
    "parameters", [None, b"a cat\nSteps: 20, Seed: 1, Size: 64x64", "Created with GIMP"]
)
def test_image_prompt_takes_a_pngs_parameters_only_as_the_webuis_text(parameters):
    # Behind another program's comment, the "parameters" of the picture are
    # taken only when they are a text that passes the same rule.
    runtime = _load_script(
        functions={"_prompts_saved_in_image"},
        images=SimpleNamespace(
            read_info_from_image=lambda _image: ("OLYMPUS DIGITAL CAMERA", {})
        ),
    )

    picture = SimpleNamespace(info={"parameters": parameters})
    assert runtime._prompts_saved_in_image(picture) is None


def test_image_prompt_option_reads_a_png_under_a_blank_exif_comment(tmp_path, capsys):
    script, shells, _reads = _prompt_runtime(
        tmp_path, on=True, reader=_webui_reader_of_any_exif_comment
    )

    _image, status = script.run_detailer_on_image(
        _png_with_parameters_and_exif_comment(_SAVED_PARAMETERS, b"\x00" * 16),
        SimpleNamespace(),
        save=False,
    )

    assert (shells[0].prompt, shells[0].negative_prompt) == (
        "a woman in a garden, smile\ndetailed eyes",
        "blurry, lowres",
    )
    assert status == "✅ ADetailer pass complete."
    assert "saved prompt" not in capsys.readouterr().err


def _webui_exif(orientation, comment):
    """EXIF as the WebUI (piexif) or a camera writes it: the orientation and
    the comment (raw bytes), stored with the comment's own type, UNDEFINED."""
    import struct

    exif_ifd = 8 + 2 + 2 * 12 + 4
    data = exif_ifd + 2 + 12 + 4
    value = comment.ljust(4, b"\x00") if len(comment) <= 4 else struct.pack(">I", data)
    tiff = (
        b"MM\x00\x2a" + struct.pack(">I", 8)
        + struct.pack(">H", 2)
        + struct.pack(">HHIHH", 0x0112, 3, 1, orientation, 0)
        + struct.pack(">HHII", 0x8769, 4, 1, exif_ifd)
        + struct.pack(">I", 0)
        + struct.pack(">H", 1)
        + struct.pack(">HHI", 0x9286, 7, len(comment)) + value
        + struct.pack(">I", 0)
        + (comment if len(comment) > 4 else b"")
    )
    return b"Exif\x00\x00" + tiff


def _rotated_jpeg_bytes(comment, orientation=6):
    """A JPEG file whose EXIF says to turn it (a camera's portrait photo, or
    a picture rotated in a viewer), with an EXIF comment."""
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), "white").save(
        buf, "JPEG", exif=_webui_exif(orientation, comment)
    )
    return buf.getvalue()


def _upright(data):
    """The picture of a file turned upright, as Gradio does on upload."""
    from PIL import ImageOps

    return ImageOps.exif_transpose(Image.open(io.BytesIO(data)))


def _piexif_like_comment(data):
    """The EXIF comment as piexif gives it: bytes, or a tuple of numbers when
    it is stored as BYTE (as Pillow writes it back)."""
    from PIL import TiffImagePlugin, TiffTags

    fp = io.BytesIO(data[6:] if data.startswith(b"Exif\x00\x00") else data)
    head = fp.read(8)
    ifd = TiffImagePlugin.ImageFileDirectory_v2(head)
    ifd.load(fp)
    if 0x8769 not in ifd:
        return b""
    fp.seek(ifd[0x8769])
    exif_ifd = TiffImagePlugin.ImageFileDirectory_v2(head)
    exif_ifd.load(fp)
    if 0x9286 not in exif_ifd:
        return b""
    comment = exif_ifd[0x9286]
    return tuple(comment) if exif_ifd.tagtype[0x9286] == TiffTags.BYTE else comment


def _piexif_like_load(data):
    """piexif.helper.UserComment.load."""
    encoding = {b"ASCII\x00\x00\x00": "ascii", b"UNICODE\x00": "utf_16_be"}.get(
        data[:8]
    )
    if len(data) < 8 or encoding is None:
        msg = "unable to determine appropriate encoding"
        raise ValueError(msg)
    return data[8:].decode(encoding, errors="replace")


def _webui_reader_with_piexif(image):
    """The WebUI's images.read_info_from_image (AUTOMATIC1111, Forge Neo),
    with piexif when it is installed, else with piexif's types: on a JPEG
    turned upright it stops ("'tuple' object has no attribute 'decode'")."""
    items = dict(image.info or {})
    text = items.pop("parameters", None)
    if "exif" in items:
        try:
            import piexif
            import piexif.helper
        except ImportError:
            comment = _piexif_like_comment(items["exif"])
            load = _piexif_like_load
        else:
            try:
                exif = piexif.load(items["exif"])
            except OSError:
                exif = None
            comment = (exif or {}).get("Exif", {}).get(piexif.ExifIFD.UserComment, b"")
            load = piexif.helper.UserComment.load
        try:
            comment = load(comment)
        except ValueError:
            comment = comment.decode("utf8", errors="ignore")
        if comment:
            text = comment
    return text, items


# EXIF comments: the WebUI's parameters, and a camera's blank or own one.
_WEBUI_UNICODE_COMMENT = b"UNICODE\x00" + _SAVED_PARAMETERS.encode("utf-16-be")
_BLANK_CAMERA_COMMENT = b"\x00" * 64
_CAMERA_COMMENT = b"ASCII\x00\x00\x00OLYMPUS DIGITAL CAMERA         "
_SAVED_PROMPTS = ("a woman in a garden, smile\ndetailed eyes", "blurry, lowres")


@pytest.mark.parametrize("orientation", [6, 8])
@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        (_WEBUI_UNICODE_COMMENT, _SAVED_PROMPTS),
        (_BLANK_CAMERA_COMMENT, None),
        (_CAMERA_COMMENT, None),
    ],
    ids=["webui", "blank-camera", "camera"],
)
def test_image_prompt_option_reads_a_jpeg_turned_upright(
    tmp_path, capsys, orientation, comment, expected
):
    # A JPEG turned upright before it is read: Pillow writes its EXIF comment
    # back as another type, the WebUI's reader stopped on it, and the status
    # said "couldn't be read": a camera photo with a blank comment counted as
    # unreadable, and a WebUI picture rotated in a viewer lost its prompt.
    picture = _upright(_rotated_jpeg_bytes(comment, orientation))
    assert picture.size == (32, 64)
    with pytest.raises(AttributeError):
        _webui_reader_with_piexif(picture)  # the WebUI's reader stops on it
    script, shells, _reads = _prompt_runtime(
        tmp_path, on=True, reader=_webui_reader_with_piexif
    )

    _image, status = script.run_detailer_on_image(picture, SimpleNamespace(), save=False)

    err = capsys.readouterr().err
    assert "couldn't" not in status + err
    assert "tuple" not in err
    if expected is None:
        assert (shells[0].prompt, shells[0].negative_prompt) == ("", "")
        assert status.endswith("The image has no saved prompt, so the main prompt was empty.")
        assert "the image has no saved prompt" in err
    else:
        assert (shells[0].prompt, shells[0].negative_prompt) == expected
        assert status == "✅ ADetailer pass complete."


@pytest.mark.parametrize("piexif_installed", [True, False], ids=["as-installed", "no-piexif"])
@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        (_WEBUI_UNICODE_COMMENT, _SAVED_PROMPTS),
        (b"ASCII\x00\x00\x00" + _SAVED_PARAMETERS.encode(), _SAVED_PROMPTS),
        # Without a prefix: as UTF-8 text, as the WebUI's reader reads it.
        (_SAVED_PARAMETERS.encode(), _SAVED_PROMPTS),
        # Little-endian UTF-16 is not what piexif reads: as for the WebUI.
        (b"UNICODE\x00" + _SAVED_PARAMETERS.encode("utf-16-le"), None),
        (_BLANK_CAMERA_COMMENT, None),
        (_CAMERA_COMMENT, None),
        (b"ab", None),
    ],
    ids=["unicode", "ascii", "no-prefix", "unicode-le", "blank", "camera", "short"],
)
def test_image_prompt_reads_the_exif_comment_as_the_webui_when_its_reader_fails(
    monkeypatch, piexif_installed, comment, expected
):
    # With piexif (the WebUI's) or, on a WebUI without it, by piexif's rule.
    if not piexif_installed:
        monkeypatch.setitem(sys.modules, "piexif", None)
        monkeypatch.setitem(sys.modules, "piexif.helper", None)
    picture = _upright(_rotated_jpeg_bytes(comment))
    runtime = _load_script(
        functions={"_prompts_saved_in_image"},
        images=SimpleNamespace(read_info_from_image=_unreadable),
    )

    assert runtime._prompts_saved_in_image(picture) == expected


def test_image_prompt_option_is_a_settings_option_off_by_default():
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    option = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "add_option"
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "ad_apply_prompt_from_image"
    )
    info_call = option.args[1]
    assert info_call.func.attr == "info"
    info = ast.literal_eval(info_call.args[0])
    keywords = {k.arg: k.value for k in info_call.func.value.keywords}
    assert ast.literal_eval(keywords["default"]) is False
    assert ast.literal_eval(keywords["label"]) == (
        "Run ADetailer on an image uses the prompt saved in the image"
    )
    assert "'Run ADetailer on an image'" in info
    assert not any(mark in info for mark in ("**", "`", "]("))


def test_image_prompt_option_is_in_the_readme_and_the_changelog():
    # The README's Settings table lists the option in the order of the page,
    # right after Manual mode; its guide for many pictures with their own
    # prompts gives it before the img2img Batch recipe; and the newest
    # CHANGELOG section, the release that added it, names it.
    label = "Run ADetailer on an image uses the prompt saved in the image"
    docs = _public_docs()
    readme = docs["README.md"]
    names = [
        line.split(" | ")[0] for line in readme.splitlines() if line.startswith("| ")
    ]
    row = next(k for k, name in enumerate(names) if label in name)
    assert "Manual mode" in names[row - 1]
    guide = readme.split("### Many pictures, each with its own prompt\n")[1]
    guide = guide.split("\n### ")[0]
    assert label in guide
    assert guide.index(label) < guide.index("**With the img2img Batch tab:**")
    newest = _beta2_changelog_section()
    assert label in newest


def test_standalone_run_gives_every_region_a_random_seed(tmp_path, monkeypatch):
    values = iter([1000, 2000, 3000, 4000])
    monkeypatch.setattr(random, "randrange", lambda _stop: next(values))
    script = _standalone_runtime(tmp_path).AfterDetailerScript()
    shells = []

    def inner(p, _pp, _args, n=0):
        shells.append(p)
        return False

    script._postprocess_image_inner = inner

    for _ in range(2):
        script.run_detailer_on_image(Image.new("RGB", (64, 64)), SimpleNamespace())

    first = shells[0]
    assert (first.seed, first.all_seeds) == (1000, [1000])
    assert (first.subseed, first.all_subseeds) == (2000, [2000])
    # fix_p2 inpaints region j with seed + j.
    region_seeds = [
        [script.get_each_tab_seed(script.get_seed(p)[0], j) for j in range(3)]
        for p in shells
    ]
    assert region_seeds == [[1000, 1001, 1002], [3000, 3001, 3002]]


_FACE_BOXES = [(10, 10, 110, 110), (150, 10, 250, 110)]
_HAND_BOX = (300, 300, 400, 400)
_CLASS_PROMPT = "detailed, [CLASS=face]smile[/CLASS], [CLASS=hand]five fingers[/CLASS]"


def _class_prompt_script(opts_data=None):
    from adetailer.args import BBOX_SORTBY, BBOX_SORTBY_MORE
    from adetailer.classes import _has_token, build_class_guard
    from adetailer.mask import (
        filter_by_indices,
        filter_by_ratio,
        filter_k_by,
        filter_overlapping,
        mask_preprocess,
        parse_indices,
        sort_bboxes,
    )

    runtime = _load_script(
        methods={
            "pred_preprocessing", "_reindex_pred", "sort_bboxes",
            "_apply_auto_class_guard", "_apply_inline_class_prompts",
        },
        functions={
            "_parse_class_prompts", "_class_prompt_for", "_resolve_inline_class_prompt"
        },
        assigns={"_INLINE_CLASS_RE"},
        opts=SimpleNamespace(data=dict(opts_data or {})),
        BBOX_SORTBY=BBOX_SORTBY,
        BBOX_SORTBY_MORE=BBOX_SORTBY_MORE,
        filter_by_indices=filter_by_indices,
        filter_by_ratio=filter_by_ratio,
        filter_overlapping=filter_overlapping,
        filter_k_by=filter_k_by,
        mask_preprocess=mask_preprocess,
        parse_indices=parse_indices,
        sort_bboxes=sort_bboxes,
        is_img2img_inpaint=lambda _p: False,
        is_inpaint_only_masked=lambda _p: True,
        get_model_class_names=lambda _path: ["face", "hand"],
        build_class_guard=build_class_guard,
        _has_token=_has_token,
    )
    script = runtime.AfterDetailerScript()
    script.get_ad_model = lambda name: name
    return script


def _detections(classes, size=(512, 512)):
    from adetailer.common import PredictOutput

    faces = iter(_FACE_BOXES)
    bboxes, masks = [], []
    for name in classes:
        box = next(faces) if name == "face" else _HAND_BOX
        mask = Image.new("L", size, 0)
        mask.paste(255, box)
        bboxes.append(list(box))
        masks.append(mask)
    return PredictOutput(
        bboxes=bboxes,
        masks=masks,
        confidences=[0.9] * len(classes),
        preview=Image.new("RGB", size),
        class_names=list(classes),
    )


@pytest.mark.parametrize(
    ("mode", "classes", "prompt", "negative"),
    [
        # One merged mask holds a face and a hand: no single class applies.
        ("Merge", ["face", "hand"], "detailed, smile, five fingers", "blurry"),
        # The inverted mask is the background: no detected class applies.
        ("Merge and Invert", ["face"], "detailed", "blurry"),
        ("Merge and Invert", ["face", "hand"], "detailed", "blurry"),
        # Unchanged: two merged faces are still a face, and so is one region.
        ("Merge", ["face", "face"], "face, detailed, smile", "blurry, hand"),
        ("None", ["face"], "face, detailed, smile", "blurry, hand"),
    ],
)
def test_merged_and_inverted_masks_get_the_right_class_prompts(
    mode, classes, prompt, negative
):
    from adetailer.args import ADetailerArgs

    script = _class_prompt_script()
    pred = _detections(classes)
    args = ADetailerArgs(
        ad_model="faces.pt", ad_class_guard=True, ad_mask_merge_invert=mode
    )

    masks = script.pred_preprocessing(SimpleNamespace(), pred, args)
    p2 = SimpleNamespace(prompt=_CLASS_PROMPT, negative_prompt="blurry")
    script._apply_inline_class_prompts(
        p2, pred, 0, len(masks), mode == "Merge and Invert"
    )
    script._apply_auto_class_guard(p2, args, pred, 0, len(masks))

    assert (p2.prompt, p2.negative_prompt) == (prompt, negative)


@pytest.mark.parametrize(
    ("spec", "kept", "warned"),
    [
        # The label drawn on the Detection preview keeps only that detection.
        ("#2", [list(_FACE_BOXES[1])], False),
        # So does a full-width comma typed with a Chinese or Japanese IME.
        ("1\uff0c3", [list(_FACE_BOXES[0]), list(_HAND_BOX)], False),
        # No readable number keeps every detection, and the console says so.
        ("x", [list(_FACE_BOXES[0]), list(_FACE_BOXES[1]), list(_HAND_BOX)], True),
        # Also for non-Latin text, echoed as ASCII so no console code page
        # can fail to print it.
        ("\u4e8c", [list(_FACE_BOXES[0]), list(_FACE_BOXES[1]), list(_HAND_BOX)], True),
        # Numbers that match no detection keep none; that warning is ASCII
        # too, also next to non-Latin text.
        ("5", [], False),
        ("\u4e8c 5", [], False),
    ],
)
def test_inpaint_indices_accept_preview_labels_and_warn_when_unreadable(
    spec, kept, warned, capsys
):
    from adetailer.args import ADetailerArgs

    script = _class_prompt_script()
    pred = _detections(["face", "face", "hand"])
    args = ADetailerArgs(ad_model="faces.pt", ad_inpaint_indices=spec)

    masks = script.pred_preprocessing(SimpleNamespace(), pred, args)

    assert pred.bboxes == kept
    assert len(masks) == len(kept)
    out = capsys.readouterr().out
    assert ("has no usable number" in out) is warned
    assert ("matched none" in out) is (kept == [])
    assert out.isascii()


def _twice_found_face():
    # One face found twice (nearly the same box, the copy less confident)
    # plus another face.
    from adetailer.common import PredictOutput

    boxes = [(10, 10, 110, 110), (12, 10, 112, 110), (150, 10, 250, 110)]
    masks = []
    for box in boxes:
        mask = Image.new("L", (512, 512), 0)
        mask.paste(255, box)
        masks.append(mask)
    return PredictOutput(
        bboxes=[list(b) for b in boxes],
        masks=masks,
        confidences=[0.9, 0.6, 0.8],
        preview=Image.new("RGB", (512, 512)),
        class_names=["face", "face", "face"],
    )


@pytest.mark.parametrize("value", [None, 0, 0.0, "", "not a number", [1]])
def test_drop_overlapping_detections_off_keeps_every_detection(value, capsys):
    from adetailer.args import ADetailerArgs

    data = {} if value is None else {"ad_drop_overlapping_detections": value}
    script = _class_prompt_script(data)
    pred = _twice_found_face()

    masks = script.pred_preprocessing(SimpleNamespace(), pred, ADetailerArgs())

    assert len(masks) == 3
    assert len(pred.bboxes) == 3
    assert "overlapping" not in capsys.readouterr().out


def test_drop_overlapping_detections_inpaints_a_face_found_twice_once(capsys):
    from adetailer.args import ADetailerArgs

    script = _class_prompt_script({"ad_drop_overlapping_detections": 0.6})
    pred = _twice_found_face()

    masks = script.pred_preprocessing(SimpleNamespace(), pred, ADetailerArgs())

    assert pred.bboxes == [[10, 10, 110, 110], [150, 10, 250, 110]]
    assert pred.confidences == [0.9, 0.8]
    assert pred.class_names == ["face", "face"]
    assert len(masks) == 2
    out = capsys.readouterr().out
    assert "dropped 1 overlapping detection(s)" in out
    assert out.isascii()


def test_drop_overlapping_detections_runs_after_the_preview_numbers():
    # "#2" is the less confident copy on the numbered Detection preview. The
    # number must still pick that box: the overlap filter runs after it, and
    # with the stronger copy not picked there is nothing left to drop.
    from adetailer.args import ADetailerArgs

    script = _class_prompt_script({"ad_drop_overlapping_detections": 0.6})
    pred = _twice_found_face()
    args = ADetailerArgs(ad_inpaint_indices="2")

    masks = script.pred_preprocessing(SimpleNamespace(), pred, args)

    assert pred.bboxes == [[12, 10, 112, 110]]
    assert len(masks) == 1


def test_drop_overlapping_detections_is_an_option_off_by_default():
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    option = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "add_option"
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "ad_drop_overlapping_detections"
    )
    info = option.args[1]
    kwargs = {k.arg: k.value for k in info.func.value.keywords}
    assert ast.literal_eval(kwargs["default"]) == 0
    assert ast.unparse(kwargs["section"]) == "section"
    label = ast.literal_eval(kwargs["label"])
    for text in (label, ast.literal_eval(info.args[0])):
        assert not re.search(r"\*|`|\[[^\]]*\]\(|\n", text)


def test_console_messages_are_ascii():
    # A console in a legacy code page (output redirected to a file on a
    # Japanese or Korean system) cannot print a dash those code pages lack:
    # the print raised, and the tab-restore line then stopped the ADetailer
    # panel from being built at every start.
    root = Path(__file__).resolve().parents[1]
    paths = [
        *sorted(root.glob("aaaaaa/*.py")),
        *sorted(root.glob("adetailer/*.py")),
        *sorted(root.glob("controlnet_ext/*.py")),
        *sorted(root.glob("scripts/*.py")),
        root / "install.py",
        root / "preload.py",
    ]
    found = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = ast.unparse(node.func)
            if func not in ("print", "sys.stdout.write", "sys.stderr.write"):
                continue
            found.extend(
                f"{path.name}:{node.lineno}"
                for sub in ast.walk(node)
                if isinstance(sub, ast.Constant)
                and isinstance(sub.value, str)
                and not sub.value.isascii()
            )
    assert "!adetailer.py" in {p.name for p in paths}
    assert found == []


def test_ui_console_lines_print_names_as_ascii():
    # repr() keeps a non-Latin detector or class name as it is. On a console
    # in a legacy code page the saved-tab line then failed on every Generate,
    # and the restored-tab and missing-detector lines, which run while the
    # panel is built, kept the ADetailer panel from being built at every start.
    ui_path = _SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(ui_path.read_text(encoding="utf-8"))
    found = [
        sub.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "print"
        for sub in ast.walk(node)
        if isinstance(sub, ast.FormattedValue) and sub.conversion == ord("r")
    ]
    assert found == []


@pytest.mark.parametrize(
    ("model", "classes", "printed"),
    [
        ("face_yolov8n.pt", "顔", b"classes[include]='\\u9854'"),
        ("顔.pt", "face", b"detector='\\u9854.pt'"),
        # ASCII names print exactly as before.
        ("face_yolov8n.pt", "face", b"detector='face_yolov8n.pt', classes[include]='face'"),
    ],
)
def test_saved_tab_line_prints_on_a_legacy_code_page(monkeypatch, model, classes, printed):
    ui_path = _SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(ui_path.read_text(encoding="utf-8"))
    nodes = [
        tree.body[0],  # from __future__ import annotations
        *(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "on_generate_click"
        ),
    ]
    saved = []
    namespace = {
        "ALL_ARGS": SimpleNamespace(
            attrs=(
                "ad_model", "ad_model_classes", "ad_model_classes_exclude",
                "ad_model_classes_excluded",
            )
        ),
        "save_tab_state": lambda mode, tab, state: saved.append(dict(state)) or True,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ui_path), "exec"), namespace)
    buffer = io.BytesIO()
    monkeypatch.setattr(
        sys, "stdout",
        io.TextIOWrapper(buffer, encoding="cp1252", errors="strict", write_through=True),
    )

    state = namespace["on_generate_click"](
        {}, model, classes, False, "", mode="txt2img", tab_index=1
    )

    assert (state["ad_model"], state["ad_model_classes"]) == (model, classes)
    assert [s["ad_model"] for s in saved] == [model]
    assert b"saved tab 2 (txt2img)" in buffer.getvalue()
    assert printed in buffer.getvalue()


@pytest.mark.parametrize("remember", [True, False])
def test_saved_tab_line_only_when_the_tab_was_written(
    tmp_path, monkeypatch, capsys, remember
):
    # With Settings -> ADetailer -> "Remember last-used settings between
    # restarts" off, every Generate still printed "saved tab N" for each tab
    # with a detector, although nothing was written to user_state.json.
    from adetailer import persistence

    state_file = tmp_path / "user_state.json"
    monkeypatch.setattr(persistence, "_STATE_FILE", state_file)
    modules = ModuleType("modules")
    modules.shared = ModuleType("modules.shared")
    modules.shared.opts = SimpleNamespace(data={"ad_remember_last_settings": remember})
    monkeypatch.setitem(sys.modules, "modules", modules)
    monkeypatch.setitem(sys.modules, "modules.shared", modules.shared)
    ui_path = _SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(ui_path.read_text(encoding="utf-8"))
    nodes = [
        tree.body[0],  # from __future__ import annotations
        *(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "on_generate_click"
        ),
    ]
    namespace = {
        "ALL_ARGS": SimpleNamespace(
            attrs=(
                "ad_model", "ad_model_classes", "ad_model_classes_exclude",
                "ad_model_classes_excluded",
            )
        ),
        "save_tab_state": persistence.save_tab_state,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ui_path), "exec"), namespace)

    state = namespace["on_generate_click"](
        {}, "face_yolov8n.pt", "face", False, "", mode="txt2img", tab_index=0
    )

    assert (state["ad_model"], state["ad_model_classes"]) == ("face_yolov8n.pt", "face")
    assert state_file.exists() is remember
    assert ("saved tab 1 (txt2img)" in capsys.readouterr().out) is remember


def _start_up_class_filter(monkeypatch, saved):
    # Runs one_ui_group's own start-up code for the detector and its class
    # filter (the fallback for a detector that is gone, the class widgets'
    # starting values and the "tab N restored" / "fell back" line) on a
    # console in a legacy code page. Returns the console output and what the
    # class widgets start with.
    from functools import partial

    ui_path = _SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(ui_path.read_text(encoding="utf-8"))
    group = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "one_ui_group"
    )

    def assigned(node, name):
        return isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == name

    def index(body, name):
        return next(i for i, node in enumerate(body) if assigned(node, name))

    start = index(group.body, "_saved_model")
    detection = next(
        node for node in group.body[start:]
        if isinstance(node, ast.With) and any(assigned(s, "_is_world_saved") for s in node.body)
    )
    rows = [s for s in detection.body if isinstance(s, ast.With)]
    row = next(r for r in rows if any(assigned(s, "_saved_exclude") for s in r.body))
    first = index(row.body, "_saved_exclude")
    last = next(
        i for i, s in enumerate(row.body)
        if isinstance(s, ast.If) and "_saved_model_raw" in ast.unparse(s.test)
    )
    body = [
        tree.body[0],  # from __future__ import annotations
        *(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_sv"),
        group.body[index(group.body, "saved")],
        group.body[index(group.body, "sv")],
        *group.body[start : start + 2],  # a detector that is gone falls back
        detection.body[index(detection.body, "_is_world_saved")],
        *row.body[first : last + 1],
    ]
    widgets = {
        ast.unparse(s.targets[0]): {k.arg: k.value for k in s.value.keywords}
        for r in rows
        for s in r.body
        if isinstance(s, ast.Assign) and ast.unparse(s.targets[0]).startswith("w.ad_model")
    }
    namespace = {
        "partial": partial,
        "saved_tab_state": saved,
        "n": 0,
        "model_choices": ["animals.pt", "custom-world.pt", "yoloe-11s-seg.pt", "None"],
        "webui_info": SimpleNamespace(model_mapping={"animals.pt": "animals.pt"}),
        "MEDIAPIPE_FACE_FEATURES_MODEL": "mediapipe_face_features",
        "get_model_class_names": lambda path: {"animals.pt": ["cat", "dog"]}.get(path, []),
        "is_yoloe_model": is_yoloe_model,
    }
    buffer = io.BytesIO()
    monkeypatch.setattr(
        sys, "stdout",
        io.TextIOWrapper(buffer, encoding="cp1252", errors="strict", write_through=True),
    )
    exec(compile(ast.Module(body=body, type_ignores=[]), str(ui_path), "exec"), namespace)

    def value(name):
        node = widgets[f"w.{name}"]["value"]
        return eval(compile(ast.Expression(node), str(ui_path), "eval"), namespace)

    return buffer.getvalue(), {
        "classes": value("ad_model_classes"),
        "selection": value("ad_model_classes_dropdown"),
        "not": value("ad_model_classes_exclude"),
        "excluded": value("ad_model_classes_excluded"),
    }


@pytest.mark.parametrize(
    ("saved", "printed"),
    [
        # YOLO-World: the classes typed in its free-text box.
        (
            {"ad_model": "custom-world.pt", "ad_model_classes": "person,cat"},
            b"tab 1 restored - detector='custom-world.pt', classes[include]='person,cat'",
        ),
        # Saved in NOT mode by an older release: YOLO-World starts with NOT
        # mode off and detects its typed classes.
        (
            {
                "ad_model": "custom-world.pt", "ad_model_classes": "person",
                "ad_model_classes_exclude": True, "ad_model_classes_excluded": "hand",
            },
            b"detector='custom-world.pt', classes[include]='person'",
        ),
        ({"ad_model": "custom-world.pt", "ad_model_classes": "顔"},
         b"classes[include]='\\u9854'"),
        # A YOLOE detector with text prompts: the same, NOT mode off.
        (
            {
                "ad_model": "yoloe-11s-seg.pt", "ad_model_classes": "face,hand",
                "ad_model_classes_exclude": True, "ad_model_classes_excluded": "hand",
            },
            b"detector='yoloe-11s-seg.pt', classes[include]='face,hand'",
        ),
        # NOT mode says that the classes are excluded.
        (
            {
                "ad_model": "animals.pt", "ad_model_classes_exclude": True,
                "ad_model_classes_excluded": "dog",
            },
            b"detector='animals.pt', classes[NOT/exclude]=['dog']",
        ),
        ({"ad_model": "animals.pt", "ad_model_classes": "cat"},
         b"detector='animals.pt', classes[include]=['cat']"),
        ({"ad_model": "animals.pt"}, b"detector='animals.pt', classes[include]=[]"),
        # A saved detector that is gone: its saved filter, marked the same way.
        (
            {
                "ad_model": "gone.pt", "ad_model_classes_exclude": True,
                "ad_model_classes_excluded": "dog",
            },
            b"fell back to 'animals.pt'. (saved classes[NOT/exclude]: ['dog'])",
        ),
        ({"ad_model": "gone.pt", "ad_model_classes": "cat"},
         b"(saved classes[include]: ['cat'])"),
    ],
)
def test_start_up_line_names_the_class_filter_each_tab_restored(monkeypatch, saved, printed):
    # A tab with a YOLO-World detector printed "classes=[]" although its typed
    # classes were restored, and a tab in NOT mode listed its excluded classes
    # as "classes=[...]", without saying that they are excluded.
    output, shown = _start_up_class_filter(monkeypatch, saved)

    assert printed in output
    line = output.decode("cp1252").strip()
    assert "\n" not in line  # one line for the tab
    if " restored - " in line:
        # The line names what the class widgets really start with.
        assert ("[NOT/exclude]" in line) is shown["not"]
        world = "-world" in saved["ad_model"] or is_yoloe_model(saved["ad_model"])
        assert line.endswith(f"={(shown['classes'] if world else shown['selection'])!a}")
        if shown["not"]:
            assert ",".join(shown["selection"]) == shown["excluded"]


def test_class_skip_block_does_not_skip_the_inverted_background():
    script = _class_prompt_script()
    pred = _detections(["hand"])
    p2 = SimpleNamespace(
        prompt="detailed, [CLASS=hand] [SKIP] [/CLASS]", negative_prompt="blurry"
    )

    script._apply_inline_class_prompts(p2, pred, 0, 1, True)

    assert p2.prompt == "detailed"


@pytest.mark.parametrize(("seq_pass", "guarded"), [(False, True), (True, False)])
def test_class_prompt_line_suppresses_the_guard_only_where_it_applies(
    seq_pass, guarded
):
    # Class prompts are only applied by a sequential pass. Elsewhere a line for
    # the class must not switch the guard off with nothing in its place.
    from adetailer.args import ADetailerArgs

    script = _class_prompt_script()
    args = ADetailerArgs(
        ad_model="faces.pt", ad_class_guard=True,
        ad_class_prompts="face: detailed skin",
    )
    p2 = SimpleNamespace(prompt="detailed", negative_prompt="blurry")

    script._apply_auto_class_guard(
        p2, args, SimpleNamespace(class_names=["face"]), 0, 1, seq_pass
    )

    expected = ("face, detailed", "blurry, hand") if guarded else ("detailed", "blurry")
    assert (p2.prompt, p2.negative_prompt) == expected


@pytest.mark.parametrize(
    ("classes", "sequential", "flags"),
    [("", False, [False]), ("face,hand", True, [True, True])],
)
def test_the_guard_is_told_whether_the_pass_is_sequential(classes, sequential, flags):
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    image = Image.new("RGB", (8, 8), "white")
    pred = SimpleNamespace(preview=image)
    runtime = _load_runtime(
        state=state, shared=SimpleNamespace(state=state),
        re=re, time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda im, _mode: im,
        process_images=lambda _p: SimpleNamespace(images=[image]),
        NansException=type("NansException", (Exception,), {}),
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[image], prompt="face", close=lambda: None
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [image]
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None
    seen = []
    script._apply_auto_class_guard = lambda *call: seen.append(call[-1])

    class Args(SimpleNamespace):
        def copy(self, update):
            return Args(**{**vars(self), **update})

    args = Args(
        ad_classes_sequential=sequential, ad_model_classes=classes,
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
    )

    script._postprocess_image_inner(
        SimpleNamespace(extra_generation_params={}), SimpleNamespace(image=image), args
    )

    assert seen == flags


def _ui_suffix():
    ui_path = _SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(ui_path.read_text(encoding="utf-8"))
    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in {"ordinal", "suffix"}
    ]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ui_path), "exec"), namespace)
    return namespace["suffix"]


def test_empty_class_prompts_stay_out_of_the_infotext():
    # AUTOMATIC1111's infotext parser reads the first character of every
    # value, so an empty one printed "Error parsing" on every paste.
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods={"extra_params"}, suffix=_ui_suffix(), __version__="test"
    )
    params = runtime.AfterDetailerScript().extra_params(
        [
            ADetailerArgs(ad_model="face_yolov8n.pt"),
            ADetailerArgs(
                ad_model="hand_yolov8n.pt", ad_class_prompts="face: smile | frown"
            ),
            ADetailerArgs(ad_model="face_yolov8n.pt", ad_class_prompts="  "),
        ]
    )

    assert "ADetailer class prompts" not in params
    assert params["ADetailer class prompts 2nd"] == "face: smile | frown"
    assert "ADetailer class prompts 3rd" not in params
    assert "" not in params.values()


@pytest.mark.parametrize(
    ("params", "skipped", "added"),
    [
        ({"ADetailer model": "face_yolov8n.pt"}, [], {"ADetailer class prompts": ""}),
        (
            {"ADetailer model 2nd": "hand_yolov8n.pt"},
            [],
            {"ADetailer class prompts 2nd": ""},
        ),
        (
            {"ADetailer model": "face_yolov8n.pt", "ADetailer class prompts": "face: smile"},
            [],
            {},
        ),
        ({"ADetailer model": "face_yolov8n.pt"}, ["ADetailer class prompts"], {}),
        ({"ADetailer model classes": "face"}, [], {}),
        ({"Steps": "20"}, [], {}),
    ],
)
def test_pasting_parameters_clears_class_prompts_they_leave_out(
    params, skipped, added
):
    runtime = _paste_callback(skipped)
    pasted = dict(params)

    runtime._clear_missing_class_prompts("", pasted)

    assert {
        k: v for k, v in pasted.items() if "class prompts" in k or k in params
    } == {**params, **added}


def _ui_split_sampler_name():
    ui_path = _SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(ui_path.read_text(encoding="utf-8"))
    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "split_sampler_name"
    ]
    namespace = {}
    module = ast.Module(body=[tree.body[0], *nodes], type_ignores=[])
    exec(compile(module, str(ui_path), "exec"), namespace)
    return namespace["split_sampler_name"]


def _paste_callback(
    skipped=(), schedulers=("Automatic", "Uniform", "Karras", "Exponential"),
    model_mapping=None, samplers=("DPM++ 2M", "DPM++ 2M SDE", "Euler", "Euler a"),
    **host,
):
    # A detector not in model_mapping makes the paste read the detector
    # folders again: by default they hold the same detectors.
    host.setdefault("get_models", _detector_folders(list((model_mapping or {}).items()))[0])
    host.setdefault("adetailer_dir", Path("."))
    return _load_script(
        **host,
        functions={"_clear_missing_class_prompts", "_scheduler_endings"},
        assigns={
            "_INFOTEXT_MODEL_KEY",
            "_INFOTEXT_PASTE_DEFAULTS",
            "_INFOTEXT_PASTE_DEPENDENT_DEFAULTS",
        },
        # Empty: no installed-detector check, as for a WebUI without models.
        model_mapping=model_mapping or {},
        shared=SimpleNamespace(
            opts=SimpleNamespace(infotext_skip_pasting=list(skipped), data={})
        ),
        all_samplers=[SimpleNamespace(name=n) for n in samplers],
        # A label, or a scheduler with its name and aliases too.
        schedulers=[
            SimpleNamespace(label=x) if isinstance(x, str) else x for x in schedulers
        ],
        split_sampler_name=_ui_split_sampler_name(),
    )


def _infotext(*tabs):
    """Parsed parameters of an image made with these tabs, as the WebUI
    pastes them: every value is text, empty class prompts are left out."""
    suffix = _ui_suffix()
    params = {}
    for n, args in enumerate(tabs):
        params.update(args.extra_params(suffix=suffix(n)))
    params = {
        k: str(v) for k, v in params.items()
        if not (k.startswith("ADetailer class prompts") and not str(v).strip())
    }
    params["ADetailer version"] = "test"
    return params


# Pasted by handlers of their own in aaaaaa/ui.py, not by their key.
_UI_PASTED = {
    "ad_model_classes", "ad_model_classes_exclude", "ad_model_classes_excluded",
    "ad_tab_enable", "ad_inpaint_indices",
}


def _host_paste(params, before, suffix=""):
    """AUTOMATIC1111's and Forge Neo's paste of the string-keyed fields: a
    missing key leaves the field as it is, text is converted to its type."""
    from adetailer.args import ALL_ARGS

    state = dict(before)
    for attr, name in ALL_ARGS:
        value = params.get(name + suffix)
        if attr in _UI_PASTED or value is None:
            continue
        kind = type(before[attr])
        try:
            if kind is bool and value == "False":
                state[attr] = False
            elif kind is int:
                state[attr] = float(value)
            else:
                state[attr] = kind(value)
        except (TypeError, ValueError):
            continue  # the WebUI leaves the field as it is
    return state


_CN_INPAINT = "control_v11p_sd15_inpaint [ebff9138]"


@pytest.mark.parametrize(
    "image",
    [
        {},
        # A separate sampler leaves out "Use same scheduler".
        {"ad_use_sampler": True, "ad_sampler": "Euler a"},
        # A ControlNet model leaves out the "None" module and default weights.
        {"ad_controlnet_model": _CN_INPAINT, "ad_controlnet_module": "None"},
        # A masked content other than "original" is written and pasted back.
        {"ad_inpaint_masked_content": "latent nothing"},
    ],
)
def test_pasted_parameters_reproduce_the_image_tab(image):
    # The infotext leaves out every key at its default, and the WebUI keeps a
    # field whose key is missing: a stale prompt, separate steps, offset or
    # ControlNet setting of the tab used to stay and the next image differed.
    from adetailer.args import ADetailerArgs

    made = ADetailerArgs(ad_model="face_yolov8n.pt", **image)
    before = ADetailerArgs(
        ad_model="hand_yolov8n.pt", ad_prompt="detailed eyes",
        ad_negative_prompt="blurry", ad_prompt_append="smile",
        ad_negative_prompt_append="frown", ad_classes_sequential=True,
        ad_class_guard=True, ad_use_main_loras=True, ad_strip_loras=True,
        ad_detection_resolution=640, ad_mask_k=2, ad_mask_min_ratio=0.1,
        ad_mask_max_ratio=0.9, ad_x_offset=10, ad_y_offset=-5,
        ad_mask_merge_invert="Merge", ad_dynamic_denoise_power=1.5,
        ad_use_inpaint_width_height=True, ad_use_steps=True, ad_steps=50,
        ad_use_cfg_scale=True, ad_use_checkpoint=True, ad_checkpoint="other",
        ad_use_vae=True, ad_vae="vae", ad_use_text_encoder=True,
        ad_text_encoder="te", ad_use_sampler=True, ad_sampler="Euler",
        ad_scheduler="Karras", ad_use_noise_multiplier=True,
        ad_use_clip_skip=True, ad_restore_face=True,
        ad_controlnet_model="control_v11p_sd15_openpose [cab727d4]",
        ad_controlnet_module="inpaint_only+lama", ad_controlnet_weight=0.5,
        ad_controlnet_guidance_start=0.1, ad_controlnet_guidance_end=0.9,
        ad_inpaint_masked_content="latent noise",
    ).dict()
    params = _infotext(made)

    _paste_callback()._clear_missing_class_prompts("", params)
    after = ADetailerArgs(**_host_paste(params, before))

    assert after.extra_params() == made.extra_params()


def test_pasting_keeps_values_that_only_apply_with_their_toggle():
    from adetailer.args import ADetailerArgs

    params = _infotext(
        ADetailerArgs(ad_model="face_yolov8n.pt"),
        ADetailerArgs(
            ad_model="hand_yolov8n.pt", ad_prompt="hand detail", ad_use_steps=True,
            ad_steps=50,
        ),
    )
    image = dict(params)

    _paste_callback(["ADetailer x offset"])._clear_missing_class_prompts("", params)

    assert params["ADetailer prompt"] == ""
    assert params["ADetailer use separate steps"] == "False"
    assert params["ADetailer ControlNet model"] == "None"
    assert params["ADetailer x offset 2nd"] == "0"
    # Unused while their toggle is off: the tab keeps its own values.
    for name in ("ADetailer steps", "ADetailer sampler", "ADetailer checkpoint",
                 "ADetailer scheduler", "ADetailer ControlNet module"):
        assert name not in params
    assert "ADetailer x offset" not in params  # "Disregard fields ..."
    assert {k: params[k] for k in image} == image  # pasted values stay
    assert not any(k.endswith(" 3rd") for k in params)


def test_pasting_parameters_without_a_detector_adds_nothing():
    params = {"Steps": "20", "ADetailer version": "test"}

    _paste_callback()._clear_missing_class_prompts("", params)

    assert params == {"Steps": "20", "ADetailer version": "test"}


def test_paste_defaults_cover_every_key_the_infotext_leaves_out():
    from adetailer.args import ALL_ARGS, ADetailerArgs

    runtime = _paste_callback()
    defaults = {
        **runtime._INFOTEXT_PASTE_DEFAULTS,
        **{
            name: value
            for extra in runtime._INFOTEXT_PASTE_DEPENDENT_DEFAULTS.values()
            for name, value in extra.items()
        },
    }
    attrs = {name: attr for attr, name in ALL_ARGS}
    args = ADetailerArgs()
    for name, value in defaults.items():
        assert str(getattr(args, attrs[name])) == value, name

    # Used only while their toggle (itself filled) is on.
    dependent = {
        "ADetailer class guard weight", "ADetailer method to decide top k masks",
        "ADetailer inpaint padding", "ADetailer inpaint width",
        "ADetailer inpaint height", "ADetailer steps", "ADetailer CFG scale",
        "ADetailer checkpoint", "ADetailer VAE", "ADetailer text encoder",
        "ADetailer sampler", "ADetailer noise multiplier", "ADetailer CLIP skip",
    }
    ui_pasted = {dict(ALL_ARGS)[attr] for attr in _UI_PASTED}
    for made in (
        ADetailerArgs(ad_model="face_yolov8n.pt"),
        ADetailerArgs(ad_model="face_yolov8n.pt", ad_inpaint_only_masked=False),
        ADetailerArgs(ad_model="face_yolov8n.pt", ad_use_sampler=True),
        ADetailerArgs(ad_model="face_yolov8n.pt", ad_controlnet_model=_CN_INPAINT),
    ):
        left_out = set(ALL_ARGS.names) - set(made.extra_params())
        assert left_out <= set(defaults) | dependent | ui_pasted


@pytest.mark.parametrize("suffix", ["", " 2nd"])
@pytest.mark.parametrize(
    ("choices", "expected"),
    [
        # Forge / Forge Neo list "None" first: as on AUTOMATIC1111, a model
        # set with "None" gets its default (the change handler cannot tell a
        # pasted "None" from the empty tab's).
        (["None", "inpaint_global_harmonious", "inpaint_only", "inpaint_only+lama"],
         "inpaint_global_harmonious"),
        # AUTOMATIC1111 has no "None": the model's default, as when generating.
        (["inpaint_global_harmonious", "inpaint_only", "inpaint_only+lama"],
         "inpaint_global_harmonious"),
    ],
)
def test_pasted_controlnet_module_none_replaces_a_stale_module(
    suffix, choices, expected
):
    # The infotext leaves out the "None" preprocessor, and the model's change
    # handler kept the tab's old one because it fits the model.
    from adetailer.args import ADetailerArgs

    made = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_controlnet_model=_CN_INPAINT,
        ad_controlnet_module="None",
    )
    params = {k: str(v) for k, v in made.extra_params(suffix=suffix).items()}
    assert "ADetailer ControlNet module" + suffix not in params

    _paste_callback()._clear_missing_class_prompts("", params)
    # The module field keeps its value when its key is missing.
    module = params.get("ADetailer ControlNet module" + suffix, "inpaint_only+lama")

    ui_path = _SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(ui_path.read_text(encoding="utf-8"))
    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "on_cn_model_update"
    ]
    common = _SCRIPT_PATH.parents[1] / "controlnet_ext" / "common.py"
    namespace = {
        "gr": SimpleNamespace(update=lambda **kwargs: kwargs),
        "cn_module_choices": {"inpaint": choices},
    }
    exec(compile(common.read_text(encoding="utf-8"), str(common), "exec"), namespace)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ui_path), "exec"), namespace)

    assert namespace["on_cn_model_update"](_CN_INPAINT, module)["value"] == expected


@pytest.mark.parametrize(
    ("params", "skipped", "enabled"),
    [
        ({"ADetailer model": "face_yolov8n.pt"}, [], "True"),
        ({"ADetailer model 2nd": "hand_yolov8n.pt"}, [], "True"),
        ({"ADetailer model": "face_yolov8n.pt"}, ["ADetailer enable"], None),
        ({"ADetailer model": "None"}, [], None),
        ({"ADetailer model classes": "face"}, [], None),
        ({"Steps": "20"}, [], None),
        ({"ADetailer model": "face_yolov8n.pt", "ADetailer enable": "False"}, [],
         "False"),
    ],
)
def test_pasting_parameters_with_a_detector_switches_adetailer_on(
    params, skipped, enabled
):
    # "ADetailer enable" is never written, so PNG Info and Send to switched
    # the image's tabs on while ADetailer itself stayed off.
    pasted = dict(params)

    _paste_callback(skipped)._clear_missing_class_prompts("", pasted)

    assert pasted.get("ADetailer enable") == enabled


# Schedulers with the name and aliases the WebUI also takes off a sampler name.
_NAMED_SCHEDULERS = (
    SimpleNamespace(label="Automatic", name="automatic", aliases=None),
    SimpleNamespace(label="Karras", name="karras", aliases=None),
    SimpleNamespace(label="SGM Uniform", name="sgm_uniform", aliases=["SGMUniform"]),
)


def test_pasting_names_a_sampler_this_webui_does_not_have(capsys):
    # A ticked sampler from another WebUI (Res Multistep from Forge Neo on
    # AUTOMATIC1111) was pasted as it was: Forge showed the dropdown blank and
    # Generate ran the first sampler with only a console warning.
    params = {
        "ADetailer model": "face_yolov8n.pt",
        "ADetailer use separate sampler": "True",
        "ADetailer sampler": "Res Multistep",
        "ADetailer model 2nd": "hand_yolov8n.pt",
        "ADetailer use separate sampler 2nd": "True",
        "ADetailer sampler 2nd": "Euler a",
    }

    _paste_callback()._clear_missing_class_prompts("", params)

    assert params["ADetailer sampler"] == "DPM++ 2M"
    assert params["ADetailer sampler 2nd"] == "Euler a"
    out = capsys.readouterr().out
    assert out == (
        "[-] ADetailer: the sampler 'Res Multistep' of the pasted 1st tab is not "
        "in this WebUI: that tab uses 'DPM++ 2M' instead.\n"
    )
    out.encode("ascii")
    # Unticked, the sampler does not run: nothing is said or changed.
    params = {
        "ADetailer model": "face_yolov8n.pt",
        "ADetailer use separate sampler": "False",
        "ADetailer sampler": "Res Multistep",
    }
    _paste_callback()._clear_missing_class_prompts("", params)
    assert params["ADetailer sampler"] == "Res Multistep"
    assert capsys.readouterr().out == ""


def test_pasting_splits_a_sampler_name_as_load_does():
    # Every name: pasted, it shows the sampler and scheduler Load shows.
    from tests.test_ui_presets import _WEBUI_SAMPLERS, _WEBUI_SCHEDULERS, _webui_runs

    for webui, schedulers in _WEBUI_SCHEDULERS.items():
        callback = _paste_callback(schedulers=schedulers, samplers=_WEBUI_SAMPLERS)
        endings = [e for x in schedulers for e in (x.label, x.name, *(x.aliases or ()))]
        for base in [*_WEBUI_SAMPLERS, "Res Multistep", "Foo", "Euler SGM"]:
            for tail in [(), *((e,) for e in endings), *((e, f) for e in endings[:6] for f in endings)]:
                name = " ".join((base, *tail))
                params = {
                    "ADetailer model": "face_yolov8n.pt",
                    "ADetailer use separate sampler": "True",
                    "ADetailer sampler": name,
                    "ADetailer scheduler": "Beta",
                }
                callback._clear_missing_class_prompts("", params)
                runs = _webui_runs(name, "Beta", schedulers)
                shown = (params["ADetailer sampler"], params["ADetailer scheduler"])
                assert shown == runs[:2], (webui, name)


def test_a_restart_is_given_the_endings_the_webui_takes_off_a_sampler_name():
    # The restart test builds its own WebuiInfo: check that the script hands
    # it each scheduler's label, name and aliases, as the paste callback uses.
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    call = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "WebuiInfo"
    )
    value = next(k.value for k in call.keywords if k.arg == "scheduler_endings")
    assert ast.unparse(value) == "_scheduler_endings()"
    runtime = _load_script(
        functions={"_scheduler_endings"},
        schedulers=[
            SimpleNamespace(label="Karras", name="karras", aliases=None),
            SimpleNamespace(label="SGM Uniform", name="sgm_uniform", aliases=["SGMUniform"]),
            SimpleNamespace(label="Beta"),
        ],
    )
    assert runtime._scheduler_endings() == [
        ["Karras", "karras"], ["SGM Uniform", "sgm_uniform", "SGMUniform"], ["Beta", None],
    ]


def test_pasting_splits_an_old_combined_sampler_name():
    # An image from WebUI < 1.9, or from the API with the sampler left at its
    # default, names a sampler such as "DPM++ 2M Karras" that is no choice of
    # the dropdown: Gradio 4 showed it blank, and after a Generate and a
    # restart the tab ran the first sampler with the main pass's scheduler.
    from adetailer.args import ADetailerArgs

    params = _infotext(
        ADetailerArgs(
            ad_model="face_yolov8n.pt", ad_use_sampler=True,
            ad_sampler="DPM++ 2M SDE Karras",
        ),
        ADetailerArgs(ad_model="hand_yolov8n.pt", ad_use_sampler=True),
    )
    assert params["ADetailer sampler 2nd"] == "DPM++ 2M Karras"

    _paste_callback()._clear_missing_class_prompts("", params)

    assert (params["ADetailer sampler"], params["ADetailer scheduler"]) == (
        "DPM++ 2M SDE", "Karras"
    )
    assert (params["ADetailer sampler 2nd"], params["ADetailer scheduler 2nd"]) == (
        "DPM++ 2M", "Karras"
    )
    assert params["ADetailer enable"] == "True"


@pytest.mark.parametrize(
    ("pasted", "skipped", "schedulers", "expected"),
    [
        # The name's scheduler wins, as it does when the WebUI runs it.
        (("True", "DPM++ 2M Karras", "Exponential"), [], None, ("DPM++ 2M", "Karras")),
        # Left as they are:
        (("True", "Euler a", "Karras"), [], None, ("Euler a", "Karras")),
        (("True", "Use same sampler", None), [], None,
         ("Use same sampler", "Use same scheduler")),
        (("False", "DPM++ 2M Karras", None), [], None,
         ("DPM++ 2M Karras", "Use same scheduler")),
        # As Load: a scheduler's other names are split too.
        (("True", "DPM++ 2M karras", None), [], _NAMED_SCHEDULERS, ("DPM++ 2M", "Karras")),
        (("True", "Euler a sgm_uniform", None), [], _NAMED_SCHEDULERS,
         ("Euler a", "SGM Uniform")),
        # As Load: a sampler this WebUI does not have takes the first one, and
        # the scheduler the name ended with is kept.
        (("True", "Res Multistep", "Karras"), [], None, ("DPM++ 2M", "Karras")),
        (("True", "Foo Karras", None), [], None, ("DPM++ 2M", "Karras")),
        (("True", "k_euler_a", None), [], None, ("DPM++ 2M", "Use same scheduler")),
        (("True", "Res Multistep", "Karras"), ["ADetailer scheduler"], None,
         ("DPM++ 2M", "Karras")),
        # Not pasted, so not changed: the WebUI keeps the dropdown as it is.
        (("True", "Res Multistep", "Karras"), ["ADetailer sampler"], None,
         ("Res Multistep", "Karras")),
        # Splitting without the scheduler would lose Karras.
        (("True", "DPM++ 2M Karras", None), ["ADetailer scheduler"], None,
         ("DPM++ 2M Karras", None)),
        # WebUI < 1.9 has no schedulers: the combined name is a sampler there.
        (("True", "DPM++ 2M Karras", None), [], (), ("DPM++ 2M Karras", "Use same scheduler")),
    ],
)
def test_pasting_leaves_other_sampler_names_alone(pasted, skipped, schedulers, expected):
    use, sampler, scheduler = pasted
    params = {
        "ADetailer model": "face_yolov8n.pt",
        "ADetailer use separate sampler": use,
        "ADetailer sampler": sampler,
    }
    if scheduler is not None:
        params["ADetailer scheduler"] = scheduler
    if schedulers is None:
        callback = _paste_callback(skipped)
    elif schedulers == ():
        # WebUI < 1.9 lists the combined names as samplers.
        callback = _paste_callback(
            skipped, schedulers, samplers=("DPM++ 2M", "DPM++ 2M Karras", "Euler a")
        )
    else:
        callback = _paste_callback(skipped, schedulers)

    callback._clear_missing_class_prompts("", params)

    assert (params["ADetailer sampler"], params.get("ADetailer scheduler")) == expected
    assert params["ADetailer enable"] == "True"


def test_class_prompts_paste_callback_is_registered():
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    registered = [
        node.args[0].id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "on_infotext_pasted"
    ]
    assert registered == ["_clear_missing_class_prompts"]


def test_negative_denoise_power_on_a_full_frame_region_keeps_the_strength():
    from adetailer.opts import dynamic_denoise_strength

    runtime = _load_script(
        methods={"get_dynamic_denoise_strength"},
        opts=SimpleNamespace(data={"ad_dynamic_denoise_power": -2.0}),
        dynamic_denoise_strength=dynamic_denoise_strength,
    )
    strength = runtime.AfterDetailerScript.get_dynamic_denoise_strength
    per_tab_unset = SimpleNamespace(ad_dynamic_denoise_power=0.0)

    assert strength(0.4, [0.0, 0.0, 800.0, 600.0], (800, 600), per_tab_unset) == 0.4
    # A smaller region is unchanged: a negative power still raises the strength.
    assert strength(0.4, [0, 0, 400, 300], (800, 600), per_tab_unset) == pytest.approx(
        0.4 / 0.75**2
    )


@pytest.mark.parametrize(
    ("mode", "scale", "match", "size"),
    [
        ("Merge and Invert", 1.5, "Off", (1248, 1824)),
        ("Merge and Invert", None, "Free", (832, 1216)),
        # Unchanged: the other modes size the canvas from the detection box.
        ("None", 1.5, "Off", (224, 224)),
        ("Merge", None, "Free", (1216, 360)),
    ],
)
def test_merge_and_invert_sizes_the_inpaint_from_the_inverted_mask(
    mode, scale, match, size
):
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    runtime = _load_script(
        methods={
            "fix_p2", "get_dynamic_denoise_strength", "get_optimal_crop_image_size",
            "get_seed", "get_each_tab_seed",
        },
        opts=SimpleNamespace(
            data={"ad_match_inpaint_bbox_size": match, "ad_dynamic_denoise_power": 2}
        ),
        shared=SimpleNamespace(opts=SimpleNamespace(data={}), sd_model=None),
        get_i=lambda _p: 0,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    image = Image.new("RGB", (832, 1216))
    faces = [(100, 100, 250, 250), (500, 120, 640, 260)]
    if mode == "Merge and Invert":
        mask = Image.new("L", image.size, 255)
        for box in faces:
            mask.paste(0, box)
    else:
        mask = Image.new("L", image.size, 0)
        mask.paste(255, faces[0])
    bbox = [100, 100, 250, 250] if mode == "None" else [100, 100, 640, 260]
    p2 = SimpleNamespace(width=832, height=1216, denoising_strength=0.4, image_mask=mask)
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt",
        ad_mask_merge_invert=mode,
        ad_use_resolution_scale=scale is not None,
        ad_resolution_scale=scale or 1.5,
    )
    outer = SimpleNamespace(seed=1, subseed=1, all_seeds=[1], all_subseeds=[1])

    runtime.AfterDetailerScript().fix_p2(
        outer, p2, SimpleNamespace(image=image), args, SimpleNamespace(bboxes=[bbox]), 0
    )

    assert (p2.width, p2.height) == size
    # Dynamic denoise still follows the detections: a full-frame box would
    # give 0 and leave the background untouched.
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / (832 * 1216)
    assert p2.denoising_strength == pytest.approx(0.4 * (1 - area) ** 2)


def _reset_button_js():
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    factory = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_make_reset_settings_button"
    )
    clicks = [
        node for node in ast.walk(factory)
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "click"
    ]
    assert len(clicks) == 1
    keywords = {kw.arg: kw.value for kw in clicks[0].keywords}
    return ast.literal_eval(keywords["_js"])


def test_cancelling_the_settings_reset_does_not_return_a_value():
    # Gradio 3.41 and 4.40 send the request with whatever the JS callback
    # returns, so returning on Cancel still reset every option. Only a
    # rejected promise stops the request.
    js = _reset_button_js()
    cancel = js[js.index("if (!confirm(") : js.index("setTimeout")]

    assert "return" not in cancel
    assert "throw" in cancel
    # OK still reaches Python and reloads the page.
    assert js.rstrip().endswith("return [];}")
    assert "location.reload()" in js


def test_readme_sequential_note_matches_mediapipe_face_features():
    from adetailer.args import ADetailerArgs
    from adetailer.classes import MEDIAPIPE_FACE_FEATURES_MODEL, parse_csv

    runtime = _load_script(methods={"_will_run_sequential"}, parse_csv=parse_csv)
    will_run = runtime.AfterDetailerScript._will_run_sequential
    two_parts = {"ad_classes_sequential": True, "ad_model_classes": "eyes,mouth"}

    assert will_run(ADetailerArgs(ad_model=MEDIAPIPE_FACE_FEATURES_MODEL, **two_parts))
    assert not will_run(ADetailerArgs(ad_model="mediapipe_face_full", **two_parts))
    readme = (_SCRIPT_PATH.parents[1] / "README.md").read_text(encoding="utf-8")
    notes = [
        line for line in readme.splitlines()
        if "Sequential mode is **ignored** for MediaPipe" in line
    ]
    assert notes
    assert all(MEDIAPIPE_FACE_FEATURES_MODEL in line for line in notes)


# Final debugging pass, round 2: generation pipeline, prompts and docs.


@pytest.mark.parametrize(
    ("prompt", "negative", "expected"),
    [
        # No eyes in the region: the eyes blocks do not apply to it.
        ("detailed, [CLASS=eyes] [SKIP] [/CLASS]", "blurry", ("detailed", "blurry")),
        (
            "detailed, [CLASS=eyes]blue eyes[/CLASS]",
            "blurry, [CLASS=eyes]red eyes[/CLASS]",
            ("detailed", "blurry"),
        ),
        # The face in the region is not skipped for the hand's sake...
        ("detailed, [CLASS=hand] [SKIP] [/CLASS]", "blurry", ("detailed", "blurry")),
        # ...but the region is skipped when every class it holds is.
        ("detailed, [CLASS=face,hand] [SKIP] [/CLASS]", "blurry", ("[SKIP]", "blurry")),
        (
            "detailed, [CLASS=face] [SKIP] [/CLASS], [CLASS=hand] [SKIP] [/CLASS]",
            "blurry",
            ("[SKIP]", "blurry"),
        ),
    ],
)
def test_merged_mixed_region_follows_only_the_classes_it_holds(
    prompt, negative, expected
):
    from adetailer.args import ADetailerArgs

    script = _class_prompt_script()
    pred = _detections(["face", "hand"])
    args = ADetailerArgs(ad_model="faces.pt", ad_mask_merge_invert="Merge")

    masks = script.pred_preprocessing(SimpleNamespace(), pred, args)
    p2 = SimpleNamespace(prompt=prompt, negative_prompt=negative)
    script._apply_inline_class_prompts(p2, pred, 0, len(masks), False)

    assert len(masks) == 1
    assert (p2.prompt, p2.negative_prompt) == expected


def test_class_blocks_are_dropped_on_a_classless_inverted_background():
    # A class-less detector (the MediaPipe face models) reports no classes,
    # but its Merge and Invert region is still the background.
    script = _class_prompt_script()
    pred = _detections(["face"])
    pred.class_names = []
    p2 = SimpleNamespace(
        prompt="scenery, [CLASS=face] [SKIP] [/CLASS]",
        negative_prompt="blurry, [CLASS=face]ugly[/CLASS]",
    )

    script._apply_inline_class_prompts(p2, pred, 0, 1, True)

    assert (p2.prompt, p2.negative_prompt) == ("scenery", "blurry")
    # Unchanged elsewhere: a class-less region keeps every block.
    p2 = SimpleNamespace(prompt="scenery, [CLASS=face] [SKIP] [/CLASS]", negative_prompt="")
    script._apply_inline_class_prompts(p2, pred, 0, 1, False)
    assert p2.prompt == "[SKIP]"


class _A1111I2I:
    """The host's img2img processing class; like AUTOMATIC1111's dataclass it
    has no Distilled CFG Scale field and refuses an unknown keyword."""

    def __init__(self, **kwargs):
        if "distilled_cfg_scale" in kwargs:
            msg = "unexpected keyword argument 'distilled_cfg_scale'"
            raise TypeError(msg)
        self.__dict__.update(kwargs)


class _ForgeI2I(_A1111I2I):
    distilled_cfg_scale = 3.5  # the Forge / Forge Neo dataclass default


@pytest.mark.parametrize(
    ("host", "user_value", "expected"),
    [(_ForgeI2I, 2.0, 2.0), (_ForgeI2I, 9.0, 9.0), (_A1111I2I, None, None)],
)
def test_detailer_pass_keeps_the_distilled_cfg_scale(host, user_value, expected):
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods={"get_i2i_p"},
        StableDiffusionProcessingImg2Img=host,
        schedulers=None,
        controlnet_type="forge",
        copy_extra_params=dict,
        opts=SimpleNamespace(),  # the host's own options
    )
    script = runtime.AfterDetailerScript()
    script.get_seed = lambda _p: (1, 1)
    script.get_width_height = lambda *_args: (512, 512)
    script.get_steps = lambda *_args: 20
    script.get_cfg_scale = lambda *_args: 1.0
    script.get_initial_noise_multiplier = lambda *_args: None
    script.get_sampler = lambda *_args: "Euler"
    script.get_override_settings = lambda *_args: {}
    script.script_filter = lambda *_args: (None, [])
    p = SimpleNamespace(
        sd_model=None, outpath_samples="", outpath_grids="", styles=[],
        subseed_strength=0.0, seed_resize_from_h=0, seed_resize_from_w=0,
        tiling=False, extra_generation_params={},
    )
    if user_value is not None:
        p.distilled_cfg_scale = user_value

    i2i = script.get_i2i_p(p, ADetailerArgs(ad_model="face_yolov8n.pt"), None)

    assert getattr(i2i, "distilled_cfg_scale", None) == expected


@pytest.mark.parametrize(
    ("source", "canvas"),
    [
        ((96, 64), (64, 40)),  # capped standalone canvas: not a uniform scale
        ((48, 48), (32, 32)),  # Hires fix x1.5: a scale that is not a 0.25 step
        ((64, 64), (64, 64)),  # the canvas is the image: nothing changes
    ],
)
def test_whole_picture_inpaint_keeps_the_next_mask_on_the_image_grid(source, canvas):
    # With "Inpaint only masked" off the host returns each region at the
    # canvas size. Forge Neo refuses a mask whose scale to the image is not
    # uniform and a multiple of 0.25, which failed the second region.
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    image = Image.new("RGB", source, "white")
    masks = [Image.new("L", source, 255), Image.new("L", source, 255)]
    seen = []

    def process_images(p2):
        init, mask = p2.init_images[0], p2.image_mask
        seen.append((init.size, mask.size, any(mask is m for m in masks)))
        sx, sy = (a / b for a, b in zip(init.size, mask.size))
        assert sx == sy, "Only uniform Scaling is supported"
        assert sx % 0.25 == 0, "Inpaint only supports Scale divisible by 0.25"
        return SimpleNamespace(images=[init.resize((p2.width, p2.height))])

    run, pp, _before = _detailer(
        state, process_images, n_masks=2, Image=Image, ordinal=str
    )
    pp.image = image
    i2i = SimpleNamespace(
        init_images=[image], prompt="face", negative_prompt="",
        width=canvas[0], height=canvas[1], close=lambda: None,
    )
    _script_of(run).get_i2i_p = lambda *_args: i2i
    _script_of(run).pred_preprocessing = lambda *_args: masks

    assert run() is True
    assert [init for init, _mask, _same in seen] == [source, canvas]
    assert all(init == mask for init, mask, _same in seen)
    assert pp.image.size == canvas
    if source == canvas:
        assert all(same for _init, _mask, same in seen)


def _script_of(run):
    """The script instance a `_detailer` runner calls."""
    cells = dict(zip(run.__code__.co_freevars, run.__closure__))
    return cells["script"].cell_contents


_INLINE_PROMPT_METHODS = {
    "_get_prompt", "prompt_blank_replacement", "get_prompt",
    "i2i_prompts_replace", "_apply_inline_class_prompts",
}
_INLINE_PROMPT_FUNCTIONS = {
    "_resolve_inline_class_prompt", "_extract_lora_tags", "_extract_lora_triggers",
    "_merge_lora_tags", "_append_lora_triggers", "_strip_lora_tags",
    "_without_style_loras", "_strip_host_comments",
    "_filter_main_prompt", "_split_prompt_pieces", "_ad_verbose", "_vprint",
    "_drop_empty_tokens",
}
_INLINE_PROMPT_ASSIGNS = {
    "_INLINE_CLASS_RE", "_LORA_TAG_RE", "_LORA_TRIGGER_RE", "_PROMPT_TOKEN_RE",
}


@pytest.mark.parametrize(
    ("prompt", "negative", "append", "face", "hand"),
    [
        # The documented way to skip only the hands.
        (
            "[CLASS=hand] [SKIP] [/CLASS]", "", "",
            ("portrait, smiling", "blurry"), ("[SKIP]", "blurry"),
        ),
        # Only the region no block matches gets the main prompt (with the
        # append text); a matching block is kept alone, as before.
        (
            "[CLASS=hand]five fingers[/CLASS]", "[CLASS=hand]extra fingers[/CLASS]",
            "detailed",
            ("portrait, smiling, detailed", "blurry"),
            ("five fingers, detailed", "extra fingers"),
        ),
        (
            "[CLASS=face] detailed face [/CLASS] [CLASS=hand] detailed hand [/CLASS]",
            "[CLASS=face] ugly face [/CLASS] [CLASS=hand] extra fingers [/CLASS]", "",
            ("detailed face", "ugly face"), ("detailed hand", "extra fingers"),
        ),
        # [PROMPT] inside another class's block still leaves the hands without
        # text of their own.
        (
            "[CLASS=face] [PROMPT], smile [/CLASS]",
            "[CLASS=face] [PROMPT], bad teeth [/CLASS]", "",
            ("portrait, smiling, smile", "blurry, bad teeth"),
            ("portrait, smiling", "blurry"),
        ),
        (
            "[CLASS=hand] [SKIP] [/CLASS]", "", "masterpiece",
            ("portrait, smiling, masterpiece", "blurry"), ("[SKIP]", "blurry"),
        ),
        # Unchanged: text outside the blocks, and a prompt without blocks.
        (
            "detailed, [CLASS=hand] [SKIP] [/CLASS]", "", "",
            ("detailed", "blurry"), ("[SKIP]", "blurry"),
        ),
        (
            "[PROMPT], [CLASS=hand] five fingers [/CLASS]", "", "",
            ("portrait, smiling", "blurry"), ("portrait, smiling, five fingers", "blurry"),
        ),
        ("detailed face", "", "", ("detailed face", "blurry"), ("detailed face", "blurry")),
    ],
)
def test_a_prompt_of_only_class_blocks_keeps_the_main_prompt(
    prompt, negative, append, face, hand
):
    # A blank ADetailer prompt means the main prompt. A region that the
    # [CLASS=...] blocks leave with no text of its own used to be inpainted
    # with an empty prompt; a region with a matching block keeps only it.
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS,
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        get_i=lambda _p: 0,
    )
    script = runtime.AfterDetailerScript()
    p = SimpleNamespace(
        prompt="portrait, smiling", all_prompts=["portrait, smiling"],
        negative_prompt="blurry", all_negative_prompts=["blurry"],
    )
    args = ADetailerArgs(
        ad_model="faces.pt", ad_prompt=prompt, ad_negative_prompt=negative,
        ad_prompt_append=append,
    )
    prompts, negatives = script.get_prompt(p, args)
    pred = SimpleNamespace(class_names=["face", "hand"])

    regions = []
    for j in range(2):
        p2 = SimpleNamespace()
        script.i2i_prompts_replace(p2, prompts, negatives, j)
        script._apply_inline_class_prompts(p2, pred, j, 2, False, p, args)
        regions.append((p2.prompt, p2.negative_prompt))

    assert regions == [face, hand]


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        # A LoRA the tab prompt names at another weight keeps that weight.
        ("detailed face <lora:detail:0.3>", "detailed face <lora:detail:0.3> <lora:style:0.8>"),
        ("detailed face <lora:detail:1.0>", "detailed face <lora:detail:1.0> <lora:style:0.8>"),
        ("detailed face <lyco:detail:0.3>", "detailed face <lyco:detail:0.3> <lora:style:0.8>"),
        # Unchanged: another name (the host's lookup is case-sensitive), a
        # prompt without LoRAs and a blank prompt.
        (
            "detailed face <lora:Detail:0.3>",
            "detailed face <lora:Detail:0.3> <lora:detail:1> <lora:style:0.8>",
        ),
        ("detailed face,", "detailed face <lora:detail:1> <lora:style:0.8>"),
        ("", "portrait <lora:detail:1> <lora:style:0.8>"),
    ],
)
def test_main_prompt_loras_keep_the_weight_the_tab_prompt_gives(prompt, expected):
    # The main prompt's <lora:detail:1> was added next to the tab's
    # <lora:detail:0.3>, so the host applied that LoRA twice.
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS,
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        get_i=lambda _p: 0,
    )
    script = runtime.AfterDetailerScript()
    main = "portrait <lora:detail:1> <lora:style:0.8>"
    p = SimpleNamespace(
        prompt=main, all_prompts=[main], negative_prompt="",
        all_negative_prompts=[""],
    )
    args = ADetailerArgs(ad_model="faces.pt", ad_prompt=prompt, ad_use_main_loras=True)

    prompts, _negatives = script.get_prompt(p, args)

    assert prompts == [expected]


def test_a_merged_region_whose_only_block_is_skipped_keeps_the_main_prompt():
    # A merged face and hand is not skipped by the hands' [SKIP] block, and
    # the blocks leave it no text of its own.
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS,
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        get_i=lambda _p: 0,
    )
    script = runtime.AfterDetailerScript()
    p = SimpleNamespace(
        prompt="portrait, smiling", all_prompts=["portrait, smiling"],
        negative_prompt="blurry", all_negative_prompts=["blurry"],
    )
    args = ADetailerArgs(ad_model="faces.pt", ad_prompt="[CLASS=hand] [SKIP] [/CLASS]")
    prompts, negatives = script.get_prompt(p, args)
    pred = SimpleNamespace(class_names=[""], group_classes=[["face", "hand"]])
    p2 = SimpleNamespace()
    script.i2i_prompts_replace(p2, prompts, negatives, 0)

    script._apply_inline_class_prompts(p2, pred, 0, 1, False, p, args)

    assert (p2.prompt, p2.negative_prompt) == ("portrait, smiling", "blurry")


@pytest.mark.parametrize(
    ("scale", "match", "only_masked", "size"),
    [
        (1.5, "Off", False, (1024, 1536)),
        (None, "Free", False, (1024, 1536)),
        (None, "Strict (SDXL only)", False, (1024, 1536)),
        # Unchanged: with Inpaint only masked the canvas follows the box.
        (1.5, "Off", True, (240, 296)),
    ],
)
def test_whole_picture_inpaint_keeps_the_image_size(scale, match, only_masked, size):
    # The host resizes the whole image to the canvas in whole-picture mode:
    # a canvas sized from the box made the final image a small thumbnail or
    # changed its aspect ratio.
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    runtime = _load_script(
        methods={
            "fix_p2", "get_dynamic_denoise_strength", "get_optimal_crop_image_size",
            "get_seed", "get_each_tab_seed",
        },
        opts=SimpleNamespace(data={"ad_match_inpaint_bbox_size": match}),
        shared=SimpleNamespace(
            opts=SimpleNamespace(data={}), sd_model=SimpleNamespace(is_sdxl=True)
        ),
        get_i=lambda _p: 0,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    p2 = SimpleNamespace(width=1024, height=1536, denoising_strength=0.4, image_mask=None)
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt",
        ad_inpaint_only_masked=only_masked,
        ad_use_resolution_scale=scale is not None,
        ad_resolution_scale=scale or 1.5,
    )
    outer = SimpleNamespace(seed=1, subseed=1, all_seeds=[1], all_subseeds=[1])

    runtime.AfterDetailerScript().fix_p2(
        outer, p2, SimpleNamespace(image=Image.new("RGB", (1024, 1536))), args,
        SimpleNamespace(bboxes=[[400, 300, 560, 500]]), 0,
    )

    assert (p2.width, p2.height) == size


def test_readme_says_how_scale_inpaint_to_bbox_rounds_its_sizes():
    # The README said that the sizes are rounded down to a multiple of 8, but
    # fix_p2 first rounds the box's side times the scale to the nearest pixel:
    # a 114-pixel side at scale 1.4 (159.6 pixels) gives 160, not 152.
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    runtime = _load_script(
        methods={
            "fix_p2", "get_dynamic_denoise_strength", "get_optimal_crop_image_size",
            "get_seed", "get_each_tab_seed",
        },
        opts=SimpleNamespace(data={}),
        shared=SimpleNamespace(opts=SimpleNamespace(data={})),
        get_i=lambda _p: 0,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    outer = SimpleNamespace(seed=1, subseed=1, all_seeds=[1], all_subseeds=[1])

    def scaled(side, scale):
        p2 = SimpleNamespace(width=512, height=512, denoising_strength=0.4, image_mask=None)
        args = ADetailerArgs(
            ad_model="face_yolov8n.pt", ad_use_resolution_scale=True,
            ad_resolution_scale=scale,
        )
        runtime.AfterDetailerScript().fix_p2(
            outer, p2, SimpleNamespace(image=Image.new("RGB", (1024, 1024))), args,
            SimpleNamespace(bboxes=[[10, 10, 10 + side, 10 + side]]), 0,
        )
        return p2.width

    section = _readme_section("### Scale inpaint to bbox", "### Dynamic denoise by area")
    rule = next(
        flat for flat in map(_flat_doc_text, section.split("\n- "))
        if "multiple of 8" in flat
    )
    assert "nearest pixel, then down to a multiple of 8" in rule, rule
    assert "at least 64" in rule
    assert scaled(40, 1.0) == 64
    # The README's example is what the code gives, and shows the rounding
    # to the nearest pixel: rounded down at once, its side would be 152.
    side, scale, exact, result = re.search(
        r"(\d+)-pixel side at scale ([\d.]+) \(([\d.]+) pixels\) gives (\d+)", rule
    ).groups()
    assert float(exact) == pytest.approx(int(side) * float(scale))
    assert scaled(int(side), float(scale)) == int(result)
    assert int(float(exact)) // 8 * 8 != int(result)
    assert scaled(101.3, 1.5) == 152  # a fractional box: 151.95 pixels


def test_the_docs_say_that_scale_inpaint_to_bbox_does_not_count_the_padding():
    # The iris tip advised "Scale inpaint to bbox", and the README said that
    # small and large regions both get enough detail. But fix_p2 sizes the
    # canvas from the box alone, while the host crops the box plus the padding,
    # the dilation and the spread of the mask blur (its kernel reaches
    # int(2.5 * blur + 0.5) pixels on each side) and resizes that crop to the
    # canvas: at scale 1.5 a small box is redrawn smaller than it is in the
    # picture.
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    runtime = _load_script(
        methods={
            "fix_p2", "get_dynamic_denoise_strength", "get_optimal_crop_image_size",
            "get_seed", "get_each_tab_seed",
        },
        opts=SimpleNamespace(data={}),
        shared=SimpleNamespace(opts=SimpleNamespace(data={})),
        get_i=lambda _p: 0,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    outer = SimpleNamespace(seed=1, subseed=1, all_seeds=[1], all_subseeds=[1])

    def canvas(width, height, scale):
        p2 = SimpleNamespace(width=1024, height=1024, denoising_strength=0.4, image_mask=None)
        args = ADetailerArgs(
            ad_model="mediapipe_face_features", ad_use_resolution_scale=True,
            ad_resolution_scale=scale,
        )
        runtime.AfterDetailerScript().fix_p2(
            outer, p2, SimpleNamespace(image=Image.new("RGB", (1024, 1024))), args,
            SimpleNamespace(bboxes=[[10, 10, 10 + width, 10 + height]]), 0,
        )
        return p2.width, p2.height

    defaults = ADetailerArgs(ad_model="mediapipe_face_features")
    around = (
        2 * defaults.ad_inpaint_only_masked_padding
        + defaults.ad_dilate_erode
        + 2 * int(2.5 * defaults.ad_mask_blur + 0.5)
    )
    section = _readme_section("### Scale inpaint to bbox", "### Dynamic denoise by area")
    note = next(
        flat for flat in map(_flat_doc_text, section.split("\n- "))
        if "from the box alone" in flat
    )
    # The numbers of the note are what the code gives with the default values.
    assert '"Inpaint only masked padding, pixels"' in note
    assert '"Inpaint mask blur"' in note
    limit = int(re.search(r"under about (\d+) pixels", note).group(1))
    assert canvas(limit - 8, limit - 8, 1.5)[0] < limit - 8 + around
    assert canvas(limit + 8, limit + 8, 1.5)[0] >= limit + 8 + around
    width, height, canvas_w, canvas_h, crop_w, crop_h = map(int, re.search(
        r"a (\d+)x(\d+) box gets (\d+)x(\d+) for a crop of about (\d+)x(\d+)", note
    ).groups())
    assert canvas(width, height, 1.5) == (canvas_w, canvas_h)
    assert crop_w == crop_h == width + around
    assert canvas_w < crop_w
    scale, high_w, high_h = map(int, re.search(
        r"at scale (\d+) the same box gets (\d+)x(\d+)", note
    ).groups())
    assert canvas(width, height, scale) == (high_w, high_h)
    assert high_w > crop_w

    docs = _public_docs()
    assert "both get enough detail" not in docs["README.md"]
    assert section.count("the size follows the region") == 1
    summary = next(
        line for line in docs["README.md"].splitlines()
        if line.startswith("- 🟢 **Scale inpaint to bbox**")
    )
    assert "the size follows the region" in summary
    assert "(#scale-inpaint-to-bbox)" in summary
    # The tip of the iris, in the README and in the entry of beta 2 below.
    beta2 = docs["CHANGELOG.md"].split("## v26.2.0+plus.9.beta.2", 1)[1]
    tips = [
        sentence
        for text in (docs["README.md"], beta2.split("\n## ", 1)[0])
        for sentence in re.split(r"(?<=[.]) ", text)
        if "without moving the gaze" in sentence
    ]
    assert len(tips) == 2, tips
    for tip in tips:
        assert '"Scale inpaint to bbox" on' not in tip, tip
        assert "about 4 pixels" in tip
        assert "0.3 to 0.45" in tip
    assert 'leave "Scale inpaint to bbox" off' in tips[0]


def test_the_readme_says_the_boxes_can_be_clicked_only_on_the_single_tab_preview():
    # With "Show labels" off the README said that the boxes can still be
    # clicked also on "Combine all tabs", which has no boxes to click: its
    # notes on clicking say so, and _preview_boxes_json leaves them out.
    notes = [
        line for line in _public_docs()["README.md"].splitlines()
        if "can still be clicked" in line
    ]
    assert len(notes) == 2
    for line in notes:
        assert "Show labels" in line
        assert "Combine all tabs" in line  # the labels are hidden there too
        assert "single-tab preview, where the boxes can still be clicked" in line
        assert line.index("can still be clicked") < line.index("Combine all tabs")


@pytest.mark.parametrize(
    ("detected", "expected"),
    [
        # The face holds the other parts: none of them is negated there.
        ("face", ("face, detailed", "blurry")),
        # A part never gets "face", which surrounds it, in its negative.
        ("eyes", ("eyes, detailed", "blurry, mouth, nose, eyebrows")),
        ("mouth", ("mouth, detailed", "blurry, eyes, nose, eyebrows")),
        # The iris lies inside the eyes: neither is the other's negative, and
        # the opt-in iris is no other part's negative.
        ("iris", ("iris, detailed", "blurry, mouth, nose, eyebrows")),
    ],
)
def test_class_guard_of_face_features_never_negates_the_face_or_its_parts(
    detected, expected
):
    from adetailer.args import ADetailerArgs
    from adetailer.classes import (
        MEDIAPIPE_FACE_FEATURES_MODEL,
        _has_token,
        build_class_guard,
        get_model_class_names,
    )

    runtime = _load_script(
        methods={"_apply_auto_class_guard"},
        functions={"_parse_class_prompts", "_class_prompt_for"},
        get_model_class_names=get_model_class_names,
        build_class_guard=build_class_guard,
        _has_token=_has_token,
    )
    script = runtime.AfterDetailerScript()
    script.get_ad_model = lambda name: name
    args = ADetailerArgs(ad_model=MEDIAPIPE_FACE_FEATURES_MODEL, ad_class_guard=True)
    p2 = SimpleNamespace(prompt="detailed", negative_prompt="blurry")

    script._apply_auto_class_guard(
        p2, args, SimpleNamespace(class_names=[detected]), 0, 1
    )

    assert (p2.prompt, p2.negative_prompt) == expected
    assert len(get_model_class_names(MEDIAPIPE_FACE_FEATURES_MODEL)) == 6


def test_xyz_prompt_search_replace_writes_the_parameters_before_the_batch_starts():
    # The host sets p.batch_index only after the scripts' process() hook, and
    # the XYZ grid hands every cell a fresh copy of p. Reading the prompt for
    # the Prompt S/R axis there raised AttributeError, logged an error panel
    # for every cell and left the parameters out.
    from aaaaaa.p_method import get_i
    from adetailer.args import ADetailerArgs

    assert get_i(SimpleNamespace(iteration=0, batch_size=2)) == 0
    assert get_i(SimpleNamespace(iteration=2, batch_size=3, batch_index=1)) == 7

    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS | {"process", "extra_params", "_record_xyz_prompt_sr"},
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        get_i=get_i,
        suffix=_ui_suffix(),
        __version__="test",
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.set_skip_img2img = lambda *_args: None
    script.get_args = lambda *_args: [
        ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt="blue eyes")
    ]
    p = SimpleNamespace(
        iteration=0, batch_size=1, prompt="a photo", negative_prompt="",
        all_prompts=["a photo"], all_negative_prompts=[""],
        extra_generation_params={},
        _ad_xyz_prompt_sr=[SimpleNamespace(s="blue", r="red")],
    )

    script.process(p, True, False, {})

    assert p.extra_generation_params["ADetailer prompt"] == "red eyes"
    assert "ADetailer version" in p.extra_generation_params


def test_merged_face_boxes_past_the_frame_get_a_real_denoise_strength():
    # MediaPipe face boxes are not clipped to the image, so the union of two
    # merged faces can be larger than the frame.
    from adetailer.args import ADetailerArgs
    from adetailer.common import PredictOutput
    from adetailer.opts import dynamic_denoise_strength

    boxes = [[-100, -100, 300, 300], [250, 250, 650, 650]]
    masks = []
    for box in boxes:
        mask = Image.new("L", (512, 512), 0)
        mask.paste(255, [max(0, v) for v in box])
        masks.append(mask)
    pred = PredictOutput(
        bboxes=boxes, masks=masks, confidences=[0.9, 0.9],
        preview=Image.new("RGB", (512, 512)),
    )
    args = ADetailerArgs(
        ad_model="mediapipe_face_short", ad_mask_merge_invert="Merge",
        ad_dynamic_denoise_power=2.5,
    )

    _class_prompt_script().pred_preprocessing(SimpleNamespace(), pred, args)
    strength = _load_script(
        methods={"get_dynamic_denoise_strength"},
        opts=SimpleNamespace(data={}),
        dynamic_denoise_strength=dynamic_denoise_strength,
    ).AfterDetailerScript.get_dynamic_denoise_strength(
        0.4, pred.bboxes[0], (512, 512), args
    )

    assert pred.bboxes == [[-100, -100, 650, 650]]
    assert isinstance(strength, float)
    assert 0.0 <= strength <= 0.4


def _nan_standalone(tmp_path):
    """A standalone runner: run(["nan", "ok", ...]) detects one region per
    entry, which fails with a NaN error or succeeds; run(None) detects
    nothing."""
    state = SimpleNamespace(
        interrupted=False, skipped=False, stopping_generation=False,
        job_count=0, assign_current_image=lambda _image: None,
    )
    nans = type("NansException", (Exception,), {})
    image = Image.new("RGB", (64, 64), "white")
    result = Image.new("RGB", (64, 64), "red")
    todo = []

    def process_images(_p2):
        outcome = todo.pop(0)
        if outcome == "nan":
            raise nans("A tensor with NaNs was produced in Unet.")
        if outcome == "error":
            raise RuntimeError("CUDA out of memory.")
        return SimpleNamespace(images=[result])

    def predict(*_args, **_kwargs):
        return SimpleNamespace(preview=image if todo else None)

    runtime = _load_script(
        methods={
            "run_detailer_on_image", "read_params_txt", "write_params_txt",
            "_postprocess_image_inner",
        },
        paths=SimpleNamespace(data_path=str(tmp_path)),
        PARAMS_TXT="params.txt",
        shared=SimpleNamespace(
            sd_model=None, state=state, opts=SimpleNamespace(data={})
        ),
        state=state,
        opts=SimpleNamespace(samples_format="png"),
        all_samplers=[],
        images=None,
        AD_APPLY_SUBDIR="ADetailer-Inpaint",
        pause_total_tqdm=nullcontext,
        time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=predict,
        ensure_pil_image=lambda im, _mode: im,
        process_images=process_images,
        NansException=nans,
        ordinal=str,
        Image=Image,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda _p, _args, im: SimpleNamespace(
        init_images=[im], prompt="face", negative_prompt="", close=lambda: None,
        denoising_strength=0.4, width=64, height=64,
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [Image.new("L", (64, 64), 255)] * len(
        todo
    )
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    class Args(SimpleNamespace):
        def copy(self, update):
            return Args(**{**vars(self), **update})

    args = Args(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
    )

    def run(regions):
        todo[:] = list(regions or [])
        return script.run_detailer_on_image(image, args, save=False)

    return run, image


def test_standalone_run_reports_a_nan_error_instead_of_nothing_detected(tmp_path):
    # Every detected region failed with a NaN error: the image was detected
    # but not detailed, and a folder run must count it as failed.
    run, image = _nan_standalone(tmp_path)

    result, status = run(["nan", "nan"])
    assert result is None
    assert status.startswith("⚠️ ADetailer run failed")
    assert "NaN" in status

    # Unchanged, and nothing carried over from the failed run.
    assert run(None) == (image, "ℹ️ Nothing detected — image unchanged.")
    result, status = run(["nan", "ok"])
    assert result is not None
    assert status.startswith("✅ ADetailer pass complete.")


def test_readme_says_each_sequential_class_pass_saves_its_own_preview():
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    result = Image.new("RGB", (8, 8), "red")
    run, _pp, _before = _detailer(
        state, lambda _p: SimpleNamespace(images=[result]), n_masks=1
    )
    saved = []
    _script_of(run).save_image = lambda _p, _image, *, condition, suffix: saved.append(
        (condition, suffix)
    )

    assert run(classes="face,hand", sequential=True) is True
    assert [s for c, s in saved if c == "ad_save_previews"] == [
        "-ad-preview-1-1-face", "-ad-preview-1-2-hand",
    ]
    readme = (_SCRIPT_PATH.parents[1] / "README.md").read_text(encoding="utf-8")
    row = readme[readme.index("\n### Process classes sequentially"):]
    row = row[: row.index("\n### ", 1)]
    assert "first class only" not in readme
    assert "saves its own mask preview" in row


def test_readme_copy_and_preset_sections_match_the_ui():
    script_text = _SCRIPT_PATH.read_text(encoding="utf-8")
    option = script_text[script_text.index('"ad_max_models",'):]
    default = re.search(r"default=(\d+)", option).group(1)
    maximum = re.search(r'"maximum":\s*(\d+)', option).group(1)
    ui_text = (_SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    readme = (_SCRIPT_PATH.parents[1] / "README.md").read_text(encoding="utf-8")
    copy_section = readme[readme.index("## Copy Settings Between Tabs"):]
    copy_section = copy_section[: copy_section.index("## Preset Library")]
    presets = readme[readme.index("## Preset Library"):]

    max_tabs = next(line for line in copy_section.splitlines() if "**Max tabs**" in line)
    assert f"default {default}, up to {maximum}" in max_tabs
    assert 'f"\\U0001F4E5 Paste from {ordinal(idx + 1)} tab"' in ui_text
    assert "📥 Paste from Nth tab" in copy_section
    for escaped, label in [
        ("\\U0001F4C2 Load", "📂 Load"),
        ("✏️ Rename", "✏️ Rename"),
        ("\\U0001F5D1 Delete", "🗑 Delete"),
    ]:
        assert f'value="{escaped}"' in ui_text
        assert f"**{label}**" in presets
    for stale in ("Paste settings from Nth tab here", "**Load preset**",
                  "**Rename preset**", "**Delete preset**"):
        assert stale not in readme


def test_readme_describes_the_current_tab_layout():
    # The README placed the export / import accordion at the bottom and
    # Copy / Paste at the top of the tab, the other way round.
    ui_text = (_SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    readme = (_SCRIPT_PATH.parents[1] / "README.md").read_text(encoding="utf-8")
    order = [
        ui_text.index(anchor)
        for anchor in (
            'eid("ad_tab_enable")', '"Preset library export / import"',
            'eid("ad_preset_dropdown")', 'eid("ad_copy_settings")',
        )
    ]
    assert order == sorted(order)
    assert 'label="Overwrite on conflict"' in ui_text
    row = readme[readme.index("\n### Export and import presets"):]
    row = row[: row.index("\n### ", 1)]
    assert "at the top of every tab" in row
    assert '"Overwrite on conflict"' in row
    for stale in ("at the bottom of the preset area", "Overwrite existing on conflict",
                  "`Enable this tab` + `Copy settings` + `Paste settings` row"):
        assert stale not in readme


# Final debugging pass, round 3: generation pipeline, prompts and docs.


def _i2i_script(host=_A1111I2I, methods=(), **host_globals):
    """get_i2i_p with the host's img2img class and the other inputs stubbed."""
    from aaaaaa.p_method import is_skip_img2img

    host_globals.setdefault("is_skip_img2img", is_skip_img2img)
    host_globals.setdefault("opts", SimpleNamespace())  # a host's own options
    runtime = _load_script(
        methods={"get_i2i_p", "get_width_height", *methods},
        StableDiffusionProcessingImg2Img=host,
        schedulers=None,
        controlnet_type="forge",
        copy_extra_params=dict,
        **host_globals,
    )
    script = runtime.AfterDetailerScript()
    script.get_seed = lambda _p: (1, 1)
    script.get_steps = lambda *_args: 20
    script.get_cfg_scale = lambda *_args: 1.0
    script.get_initial_noise_multiplier = lambda *_args: None
    script.get_sampler = lambda *_args: "Euler"
    if "get_override_settings" not in methods:
        script.get_override_settings = lambda *_args: {}
    script.script_filter = lambda *_args: (None, [])
    return script


def _txt2img_p(**extra):
    return SimpleNamespace(
        sd_model=None, outpath_samples="", outpath_grids="", styles=[],
        subseed_strength=0.0, seed_resize_from_h=0, seed_resize_from_w=0,
        tiling=False, extra_generation_params={}, width=512, height=768, **extra,
    )


@pytest.mark.parametrize(
    ("only_masked", "enable_hr", "separate", "canvas"),
    [
        # Hires fix x2: the host keeps p.width/height at the first pass.
        (False, True, False, (1024, 1536)),
        # Unchanged: the crop resolution, a generation without Hires fix (and
        # the standalone run's capped canvas), and a separate size.
        (True, True, False, (512, 768)),
        (False, None, False, (512, 768)),
        (False, True, True, (640, 640)),
    ],
)
def test_whole_picture_inpaint_keeps_the_hires_fix_size(
    only_masked, enable_hr, separate, canvas
):
    # The host resizes the whole image to the canvas and returns it at that
    # size, so a 1024x1536 hires image came back at the 512x768 first pass.
    from adetailer.args import ADetailerArgs

    script = _i2i_script()
    p = _txt2img_p() if enable_hr is None else _txt2img_p(enable_hr=enable_hr)
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_inpaint_only_masked=only_masked,
        ad_use_inpaint_width_height=separate, ad_inpaint_width=640,
        ad_inpaint_height=640,
    )

    i2i = script.get_i2i_p(p, args, Image.new("RGB", (1024, 1536)))

    assert (i2i.width, i2i.height) == canvas


@pytest.mark.parametrize(
    ("only_masked", "separate", "canvas"),
    [
        # Whole picture: the init image's own size, not the sliders' 512x512.
        (False, False, (832, 1216)),
        # Unchanged: the crop resolution and a separate size.
        (True, False, (512, 512)),
        (False, True, (640, 640)),
    ],
)
def test_whole_picture_inpaint_keeps_the_skip_img2img_image_size(
    only_masked, separate, canvas
):
    # With Skip img2img the host resized the whole 832x1216 init image to the
    # img2img sliders, so the result came back squashed to 512x512.
    from adetailer.args import ADetailerArgs

    script = _i2i_script()
    p = _txt2img_p(
        _ad_skip_img2img=True,
        _ad_orig=SimpleNamespace(
            steps=20, sampler_name="Euler a", width=512, height=512
        ),
    )
    p.width = p.height = 128
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_inpaint_only_masked=only_masked,
        ad_use_inpaint_width_height=separate, ad_inpaint_width=640,
        ad_inpaint_height=640,
    )

    i2i = script.get_i2i_p(p, args, Image.new("RGB", (832, 1216)))

    assert (i2i.width, i2i.height) == canvas


@pytest.mark.parametrize(
    ("choice", "fill"),
    [
        (None, 1),  # not set: "original", the value the pass always used
        ("fill", 0),
        ("original", 1),
        ("latent noise", 2),
        ("latent nothing", 3),
    ],
)
def test_detailer_pass_uses_the_tabs_masked_content(choice, fill):
    # "Masked content" was fixed to "original" (inpainting_fill=1).
    from adetailer.args import ADetailerArgs

    script = _i2i_script()
    extra = {} if choice is None else {"ad_inpaint_masked_content": choice}
    args = ADetailerArgs(ad_model="face_yolov8n.pt", **extra)

    i2i = script.get_i2i_p(_txt2img_p(), args, Image.new("RGB", (512, 768)))

    assert i2i.inpainting_fill == fill


@pytest.mark.parametrize(
    ("use_checkpoint", "checkpoint", "expected"),
    [
        (True, "other.safetensors", 3.5),
        (True, "Use same checkpoint", 9.0),
        (False, "other.safetensors", 9.0),
    ],
)
def test_a_separate_detailer_checkpoint_keeps_the_host_distilled_cfg_scale(
    use_checkpoint, checkpoint, expected
):
    # Forge Neo's SDXL preset submits a hidden Shift of 9.0: a Flux detailer
    # checkpoint read it as guidance 9.0 instead of the host's 3.5.
    from adetailer.args import ADetailerArgs

    script = _i2i_script(
        _ForgeI2I,
        methods={"get_override_settings"},
        _is_forge_modules=lambda: True,
        _forge_wanted_modules=lambda _args: None,
    )
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_use_checkpoint=use_checkpoint,
        ad_checkpoint=checkpoint,
    )

    i2i = script.get_i2i_p(_txt2img_p(distilled_cfg_scale=9.0), args, None)

    assert i2i.distilled_cfg_scale == expected


@pytest.mark.parametrize(
    ("use_checkpoint", "checkpoint"),
    [
        (True, "flux1-dev.safetensors"),
        (True, "Use same checkpoint"),
        (False, "flux1-dev.safetensors"),
    ],
)
def test_run_on_an_image_passes_the_preset_distilled_cfg_scale_with_a_tab_checkpoint(
    use_checkpoint, checkpoint
):
    # "Run ADetailer on an image" reads the preset of the family of the
    # model that runs, the tab's own checkpoint included: its Distilled CFG
    # (Shift) is made for that model and reaches the pass. A generation's
    # value stays dropped (the test above).
    from adetailer.args import ADetailerArgs

    script = _i2i_script(
        _ForgeI2I,
        methods={"get_override_settings"},
        _is_forge_modules=lambda: True,
        _forge_wanted_modules=lambda _args: None,
    )
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_use_checkpoint=use_checkpoint,
        ad_checkpoint=checkpoint,
    )
    shell = _txt2img_p(distilled_cfg_scale=2.0, _ad_standalone=True)

    assert script.get_i2i_p(shell, args, None).distilled_cfg_scale == 2.0
    # No preset value (a family without one, or an unknown one): the
    # WebUI's own default stays.
    shell = _txt2img_p(_ad_standalone=True)
    assert script.get_i2i_p(shell, args, None).distilled_cfg_scale == 3.5


def test_saved_step_images_carry_their_own_seed_and_prompt():
    # The -ad-before / -ad-preview / -ad-step files of images 2 and later
    # carried image 1's seed and prompts, so PNG Info recreated image 1.
    from aaaaaa.p_method import get_i

    def create_infotext(
        p, all_prompts, all_seeds, _all_subseeds, _comments=None, iteration=0,
        position_in_batch=0,
    ):
        i = position_in_batch + iteration * p.batch_size
        return f"{all_prompts[i]}|{p.all_negative_prompts[i]}|Seed: {all_seeds[i]}"

    infotext = _load_script(
        methods={"infotext"}, create_infotext=create_infotext, get_i=get_i
    ).AfterDetailerScript.infotext
    p = SimpleNamespace(
        iteration=1, batch_size=2, batch_index=1,
        all_prompts=["p0", "p1", "p2", "p3"],
        all_negative_prompts=["n0", "n1", "n2", "n3"],
        all_seeds=[10, 11, 12, 13], all_subseeds=[20, 21, 22, 23],
    )

    assert infotext(p) == "p3|n3|Seed: 13"
    p.iteration, p.batch_index = 0, 0
    assert infotext(p) == "p0|n0|Seed: 10"


@pytest.mark.parametrize("fails", [True, False])
def test_an_error_in_a_tab_still_restarts_the_scripts_and_keeps_params_txt(
    tmp_path, fails
):
    # A tab that raised (a model that is not installed, out of memory) left
    # the inner pass in params.txt and never re-ran the other scripts'
    # before_process / process, so Forge Neo's ControlNet lost its units for
    # every later batch.
    from aaaaaa.p_method import need_call_postprocess, need_call_process

    params_txt = tmp_path / "params.txt"
    params_txt.write_text("user generation", encoding="utf-8")
    script = _load_script(
        methods={"postprocess_image", "read_params_txt", "write_params_txt"},
        paths=SimpleNamespace(data_path=str(tmp_path)),
        PARAMS_TXT="params.txt",
        opts=SimpleNamespace(data={}),
        ensure_pil_image=lambda image, _mode: image,
        copy=copy,
        _verbose_gen_header=lambda *_args: None,
        need_call_postprocess=need_call_postprocess,
        need_call_process=need_call_process,
        Processed=lambda *_args: "dummy",
        preserve_prompts=lambda _p: nullcontext(),
        CNHijackRestore=nullcontext,
        pause_total_tqdm=nullcontext,
        cn_allow_script_control=nullcontext,
        _should_skip_for_hires_only=lambda _p, _args: False,
        is_skip_img2img=lambda _p: False,
    ).AfterDetailerScript()
    tab = SimpleNamespace(need_skip=lambda: False)
    script.is_ad_enabled = lambda *_args: True
    script.get_i2i_init_image = lambda _p, pp: pp.image
    script.get_args = lambda *_args: [tab, tab]
    script._will_run_sequential = lambda _args: False
    script.save_image = lambda *_args, **_kwargs: None

    def inner(_p, _pp, _args, n=0):
        params_txt.write_text(f"inner pass {n}", encoding="utf-8")
        if fails and n == 1:
            msg = "Model 'missing.pt' not found"
            raise ValueError(msg)
        return True

    script._postprocess_image_inner = inner
    hooks = []
    runner = SimpleNamespace(
        postprocess=lambda *_args: hooks.append("postprocess"),
        before_process=lambda *_args: hooks.append("before_process"),
        process=lambda *_args: hooks.append("process"),
    )
    p = SimpleNamespace(
        batch_index=0, batch_size=1, seed=1, scripts=runner, extra_generation_params={}
    )
    pp = SimpleNamespace(image=Image.new("RGB", (8, 8)))

    if fails:
        with pytest.raises(ValueError, match="not found"):
            script.postprocess_image(p, pp, True)
    else:
        script.postprocess_image(p, pp, True)

    assert params_txt.read_text(encoding="utf-8") == "user generation"
    assert hooks == ["postprocess", "before_process", "process"]


def _soft_inpaint_postprocess_script(tmp_path, inner):
    from aaaaaa.p_method import need_call_postprocess, need_call_process

    script = _load_script(
        methods={"postprocess_image", "read_params_txt", "write_params_txt"},
        paths=SimpleNamespace(data_path=str(tmp_path)),
        PARAMS_TXT="params.txt",
        opts=SimpleNamespace(data={}),
        ensure_pil_image=lambda image, _mode: image,
        copy=copy,
        _verbose_gen_header=lambda *_args: None,
        need_call_postprocess=need_call_postprocess,
        need_call_process=need_call_process,
        Processed=lambda *_args: "dummy",
        preserve_prompts=lambda _p: nullcontext(),
        CNHijackRestore=nullcontext,
        pause_total_tqdm=nullcontext,
        cn_allow_script_control=nullcontext,
        _should_skip_for_hires_only=lambda _p, _args: False,
        is_skip_img2img=lambda _p: False,
    ).AfterDetailerScript()
    tab = SimpleNamespace(need_skip=lambda: False)
    script.is_ad_enabled = lambda *_args: True
    script.get_i2i_init_image = lambda _p, pp: pp.image
    script.get_args = lambda *_args: [tab, tab]
    script._will_run_sequential = lambda _args: False
    script.save_image = lambda *_args, **_kwargs: None
    script._postprocess_image_inner = inner
    return script


@pytest.mark.parametrize("fails", [True, False])
def test_the_detailer_pass_keeps_the_main_soft_inpainting_overlay(tmp_path, fails):
    # Soft Inpainting keeps the overlay and mask of the image it inpainted on
    # its script object, and the host applies them to the main image only
    # after postprocess_image. The detailer pass runs the same object and left
    # its own there: with "Only masked" (and with Ultimate SD Upscale) the main
    # image became a black picture the size of the crop.
    main_masks = [Image.new("L", (64, 64), 255), Image.new("L", (64, 64), 255)]
    main_overlays = [Image.new("RGBA", (64, 64)), Image.new("RGBA", (64, 64))]
    soft = SimpleNamespace(
        filename="extensions-builtin/soft-inpainting/scripts/soft_inpainting.py",
        masks_for_overlay=main_masks,
        overlay_images=main_overlays,
    )
    # Another script with the same names is not Soft Inpainting: left alone.
    other = SimpleNamespace(
        filename="extensions/other/scripts/other.py",
        masks_for_overlay=["main"],
        overlay_images=["main"],
    )

    def inner(_p, _pp, _args, n=0):
        # What the pass's own post_sample does to the shared objects.
        soft.masks_for_overlay = [Image.new("L", (16, 16), 255)]
        soft.overlay_images = [Image.new("RGBA", (16, 16))]
        other.masks_for_overlay = other.overlay_images = ["pass"]
        if fails and n == 1:
            msg = "Model 'missing.pt' not found"
            raise ValueError(msg)
        return True

    script = _soft_inpaint_postprocess_script(tmp_path, inner)
    runner = SimpleNamespace(
        alwayson_scripts=[other, soft],
        postprocess=lambda *_args: None,
        before_process=lambda *_args: None,
        process=lambda *_args: None,
    )
    p = SimpleNamespace(
        batch_index=0, batch_size=2, seed=1, scripts=runner, extra_generation_params={}
    )
    pp = SimpleNamespace(image=Image.new("RGB", (16, 16)))

    if fails:
        with pytest.raises(ValueError, match="not found"):
            script.postprocess_image(p, pp, True)
    else:
        script.postprocess_image(p, pp, True)

    # The host's postprocess_maskoverlay then reads the main image's, for
    # every image of the batch.
    assert soft.masks_for_overlay is main_masks
    assert soft.overlay_images is main_overlays
    assert other.masks_for_overlay == other.overlay_images == ["pass"]


@pytest.mark.parametrize(
    "p",
    [
        SimpleNamespace(),
        SimpleNamespace(scripts=None),
        SimpleNamespace(scripts=SimpleNamespace()),
        SimpleNamespace(scripts=SimpleNamespace(alwayson_scripts=None)),
        SimpleNamespace(
            scripts=SimpleNamespace(alwayson_scripts=[SimpleNamespace(filename=None)])
        ),
    ],
)
def test_soft_inpainting_state_without_the_script_is_left_alone(p):
    # A host or job without Soft Inpainting (txt2img, Run ADetailer on an
    # image, a WebUI without it): nothing to keep, no error, the pass runs.
    runtime = _load_script(
        functions={"_save_soft_inpaint_state", "_restore_soft_inpaint_state"},
        assigns={"_SOFT_INPAINT_STATE"},
    )
    saved = runtime._save_soft_inpaint_state(p)
    assert saved == []
    runtime._restore_soft_inpaint_state(saved)

    # A Soft Inpainting script of a host that has not run it yet keeps None.
    soft = SimpleNamespace(
        filename="soft_inpainting.py", masks_for_overlay=None, overlay_images=None
    )
    saved = runtime._save_soft_inpaint_state(
        SimpleNamespace(scripts=SimpleNamespace(alwayson_scripts=[soft]))
    )
    soft.masks_for_overlay, soft.overlay_images = ["pass"], ["pass"]
    runtime._restore_soft_inpaint_state(saved)
    assert soft.masks_for_overlay is None
    assert soft.overlay_images is None


@pytest.mark.parametrize("global_dir", [True, False])
def test_standalone_run_follows_the_global_output_directory(tmp_path, global_dir):
    # Settings > Paths "Output directory for images" holds every generation;
    # the standalone tool still wrote next to the img2img folder.
    img2img_dir = tmp_path / "webui" / "outputs" / "img2img-images"
    override = str(tmp_path / "other-drive" / "images") if global_dir else ""
    saved, shells, names = [], [], []
    script = _load_script(
        methods={
            "run_detailer_on_image", "read_params_txt", "write_params_txt",
            "_standalone_infotext_p",
        },
        paths=SimpleNamespace(data_path=str(tmp_path)),
        PARAMS_TXT="params.txt",
        shared=SimpleNamespace(sd_model=None),
        state=SimpleNamespace(interrupted=False, skipped=False),
        opts=SimpleNamespace(
            samples_format="png", outdir_samples=override,
            outdir_img2img_samples=str(img2img_dir),
        ),
        all_samplers=[],
        ensure_pil_image=lambda image, _mode: image,
        images=SimpleNamespace(
            save_image=lambda _image, path, _basename, **kwargs: saved.append(path)
            or names.append(kwargs["p"])
        ),
        AD_APPLY_SUBDIR="ADetailer-Inpaint",
        pause_total_tqdm=nullcontext,
    ).AfterDetailerScript()

    def inner(p, _pp, _args, n=0):
        shells.append(p)
        return True

    script._postprocess_image_inner = inner

    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=True
    )

    assert "Saved" in status
    # The result is named with the completed copy of the shell, as the
    # previews are: a [user] or [denoising] file-name token printed a
    # traceback for each result.
    assert names[0] is not shells[0]
    assert (names[0].user, names[0].denoising_strength) == (None, None)
    if global_dir:
        assert shells[0].outpath_samples == override
        assert saved == [str(Path(override) / "ADetailer-Inpaint")]
    else:
        assert shells[0].outpath_samples == str(img2img_dir)
        assert saved == [str(img2img_dir.resolve().parent / "ADetailer-Inpaint")]


@pytest.mark.parametrize(
    ("skip", "init_images", "attrs", "expected"),
    [
        # An API batch with one init image per batch position.
        (True, ["A", "B"], {"batch_index": 1}, "B"),
        (True, ["A", "B"], {"batch_index": 0}, "A"),
        # Unchanged: one init image, repeated by the host; no batch index.
        (True, ["A"], {"batch_index": 3}, "A"),
        (True, ["A", "B"], {}, "A"),
        (False, ["A", "B"], {"batch_index": 1}, "sample"),
    ],
)
def test_skip_img2img_details_each_batch_images_own_init_image(
    skip, init_images, attrs, expected
):
    get_init = _load_script(
        methods={"get_i2i_init_image"},
        is_skip_img2img=lambda p: getattr(p, "_ad_skip_img2img", False),
    ).AfterDetailerScript.get_i2i_init_image
    p = SimpleNamespace(_ad_skip_img2img=skip, init_images=init_images, **attrs)

    assert get_init(p, SimpleNamespace(image="sample")) == expected


@pytest.mark.parametrize("left_out_by", ["filters", "skip"])
def test_standalone_run_says_when_detections_were_left_out(tmp_path, left_out_by):
    # The detection numbers, the mask filters or [SKIP] can leave nothing to
    # inpaint; the tool said "Nothing detected", against the preview.
    run, image = _nan_standalone(tmp_path)
    script = _script_of(run)
    if left_out_by == "filters":
        script.pred_preprocessing = lambda *_args: []
    else:
        script._apply_inline_class_prompts = lambda p2, *_args: setattr(
            p2, "prompt", "[SKIP]"
        )

    result, status = run(["ok", "ok"])

    assert result is image
    assert status.startswith("ℹ️ Detections found")
    assert "Nothing detected" not in status
    # Nothing carried over to a run that detects nothing.
    assert run(None) == (image, "ℹ️ Nothing detected — image unchanged.")


@pytest.mark.parametrize(
    ("classes", "class_prompts"),
    [
        ("Face,Hand", "face: detailed skin\nhand: five fingers"),
        ("face,hand", "Face: detailed skin\nHand: five fingers"),
        # An exact match wins over one in another case.
        ("face,hand", "Face: other\nface: detailed skin\nhand: five fingers"),
    ],
)
def test_class_prompt_lines_match_the_class_regardless_of_case(classes, class_prompts):
    # The class filter matches regardless of case; its per-class prompt lines
    # did not, so each pass got the tab prompt without the line or the guard.
    from adetailer.args import ADetailerArgs

    runtime = _load_runtime(
        state=SimpleNamespace(interrupted=False, skipped=False),
        copy=copy, re=re,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
    )
    script = runtime.AfterDetailerScript()
    script.save_image = lambda *_args, **_kwargs: None
    passes = []

    def class_pass(_p, _pp, sub_args, **_kwargs):
        passes.append(sub_args.ad_prompt)
        return True

    script._postprocess_image_inner = class_pass  # each class's own pass
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_prompt="main", ad_model_classes=classes,
        ad_classes_sequential=True, ad_class_prompts=class_prompts,
    )

    assert runtime.AfterDetailerScript._postprocess_image_inner(
        script, SimpleNamespace(), SimpleNamespace(image=Image.new("RGB", (8, 8))), args
    )
    assert passes == ["detailed skin", "five fingers"]


@pytest.mark.parametrize(
    ("classes", "expected"),
    [
        # "hands" is not a class of the detector: its pass detected every
        # class and repainted the faces with the hands' prompt.
        ("face,hands", [("face", "main")]),
        ("Face,hand,hands", [("Face", "main"), ("hand", "five fingers")]),
        # No known name at all: one pass for every class with the tab prompt,
        # as in single-pass mode, instead of one full pass per name.
        ("faces,hands", [("faces,hands", "main")]),
        # Unchanged: known names.
        ("face,hand", [("face", "main"), ("hand", "five fingers")]),
    ],
)
def test_a_sequential_pass_runs_only_for_a_class_the_detector_has(
    classes, expected, tmp_path
):
    from adetailer.args import ADetailerArgs
    from adetailer.classes import get_model_class_names, resolve_class_ids

    model = tmp_path / "multi.pt"
    model.write_bytes(b"x")
    (tmp_path / "multi.names.json").write_bytes(b'["face","hand"]')
    runtime = _load_runtime(
        state=SimpleNamespace(interrupted=False, skipped=False),
        copy=copy, re=re,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        disable_safe_unpickle=nullcontext,
        get_model_class_names=get_model_class_names,
        resolve_class_ids=resolve_class_ids,
    )
    script = runtime.AfterDetailerScript()
    script.save_image = lambda *_args, **_kwargs: None
    script.get_ad_model = lambda _name: model
    passes = []

    def class_pass(_p, _pp, sub_args, **_kwargs):
        passes.append((sub_args.ad_model_classes, sub_args.ad_prompt))
        return True

    script._postprocess_image_inner = class_pass  # each class's own pass
    args = ADetailerArgs(
        ad_model="multi.pt", ad_prompt="main", ad_model_classes=classes,
        ad_classes_sequential=True,
        ad_class_prompts="hand: five fingers\nhands: five fingers",
    )

    assert runtime.AfterDetailerScript._postprocess_image_inner(
        script, SimpleNamespace(), SimpleNamespace(image=Image.new("RGB", (8, 8))), args
    )
    assert passes == expected


def test_an_unknown_non_latin_class_gets_no_sequential_pass_on_a_legacy_console(
    tmp_path, monkeypatch
):
    # A console pipe in a legacy code page (cp1252 here) could not print the
    # "class not found" line: the check that drops the name failed quietly,
    # and the name then got a pass of its own.
    monkeypatch.setattr(
        sys,
        "stdout",
        io.TextIOWrapper(
            io.BytesIO(), encoding="cp1252", errors="strict", write_through=True
        ),
    )
    test_a_sequential_pass_runs_only_for_a_class_the_detector_has(
        "face,\u9854", [("face", "main")], tmp_path
    )


def test_a_digit_class_that_int_rejects_gets_no_sequential_pass(tmp_path):
    # "\u00b2" is a digit to str.isdigit() but not to int(): the check that drops
    # unknown names raised, so "hands" kept its pass too, and the "\u00b2" pass of
    # its own stopped ADetailer for the image.
    test_a_sequential_pass_runs_only_for_a_class_the_detector_has(
        "face,\u00b2,hands", [("face", "main")], tmp_path
    )


def test_an_unconvertible_class_does_not_stop_a_sequential_run_with_no_names_known():
    # With no class names known (a YOLO-World detector, MediaPipe face
    # features) every class gets its pass, a number that cannot be
    # converted included.
    from adetailer.args import ADetailerArgs

    runtime = _load_runtime(
        state=SimpleNamespace(interrupted=False, skipped=False),
        copy=copy, re=re,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        disable_safe_unpickle=nullcontext,
        get_model_class_names=lambda _model: [],
        resolve_class_ids=lambda _model, _requested: [],
    )
    script = runtime.AfterDetailerScript()
    script.save_image = lambda *_args, **_kwargs: None
    script.get_ad_model = lambda _name: "multi.pt"
    passes = []

    def class_pass(_p, _pp, sub_args, **_kwargs):
        passes.append((sub_args.ad_model_classes, sub_args.ad_prompt))
        return True

    script._postprocess_image_inner = class_pass  # each class's own pass
    token = "1" * 5000
    args = ADetailerArgs(
        ad_model="multi.pt", ad_prompt="main", ad_model_classes="face," + token,
        ad_classes_sequential=True, ad_class_prompts="face: detailed skin",
    )

    assert runtime.AfterDetailerScript._postprocess_image_inner(
        script, SimpleNamespace(), SimpleNamespace(image=Image.new("RGB", (8, 8))), args
    )
    assert passes == [("face", "detailed skin"), (token, "main")]


def test_a_class_prompt_line_in_another_case_still_takes_priority_over_the_guard():
    from adetailer.args import ADetailerArgs

    script = _class_prompt_script()
    args = ADetailerArgs(
        ad_model="faces.pt", ad_class_guard=True,
        ad_class_prompts="Face: detailed skin",
    )
    p2 = SimpleNamespace(prompt="detailed", negative_prompt="blurry")

    script._apply_auto_class_guard(
        p2, args, SimpleNamespace(class_names=["face"]), 0, 1, True
    )

    assert (p2.prompt, p2.negative_prompt) == ("detailed", "blurry")


@pytest.mark.parametrize("suffix", ["", " 2nd"])
def test_pasting_an_upstream_image_resets_the_forks_own_toggles(suffix):
    # Upstream ADetailer never writes these keys, and this extension always
    # does: a pasted upstream image kept the tab's hires-only toggle (so
    # ADetailer was skipped without hires fix), bbox mask and scale.
    from adetailer.args import ADetailerArgs

    params = {
        name + suffix: value
        for name, value in {
            "ADetailer model": "face_yolov8n.pt",
            "ADetailer confidence": "0.3",
            "ADetailer dilate erode": "4",
            "ADetailer mask blur": "4",
            "ADetailer denoising strength": "0.4",
            "ADetailer inpaint only masked": "True",
            "ADetailer inpaint padding": "32",
        }.items()
    }
    params["ADetailer version"] = "24.11.1"
    before = ADetailerArgs(
        ad_model="hand_yolov8n.pt", ad_apply_on_hires_only=True,
        ad_use_bbox_mask=True, ad_use_resolution_scale=True,
        ad_resolution_scale=2.0, ad_use_main_loras=True, ad_use_lora_triggers=True,
    ).dict()

    _paste_callback()._clear_missing_class_prompts("", params)
    after = ADetailerArgs(**_host_paste(params, before, suffix))

    assert not after.ad_apply_on_hires_only
    assert not after.ad_use_bbox_mask
    assert not after.ad_use_resolution_scale
    assert not after.ad_use_main_loras
    # Only used while its toggle is on: the tab keeps its own value.
    assert after.ad_resolution_scale == 2.0
    assert after.ad_use_lora_triggers


def test_an_image_made_by_this_extension_keeps_its_own_toggles_on_paste():
    from adetailer.args import ADetailerArgs

    made = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_apply_on_hires_only=True, ad_use_bbox_mask=True
    )
    params = _infotext(made)
    skipped = dict(params)
    del skipped["ADetailer use bbox mask"]

    _paste_callback()._clear_missing_class_prompts("", params)
    _paste_callback(["ADetailer use bbox mask"])._clear_missing_class_prompts(
        "", skipped
    )

    assert params["ADetailer apply on hires only"] == "True"
    assert params["ADetailer use bbox mask"] == "True"
    assert "ADetailer use bbox mask" not in skipped  # "Disregard fields ..."


def _public_docs():
    root = _SCRIPT_PATH.parents[1]
    return {
        name: (root / name).read_text(encoding="utf-8")
        for name in ("README.md", "CHANGELOG.md")
    }


def test_public_docs_are_in_english():
    # Public text is English only; two older changelog passages were reworded.
    changelog = _public_docs()["CHANGELOG.md"]
    assert "Wrap-up of the 2026-05-18..2026-05-19 test session." in changelog
    assert "add a button in the settings that resets the extension's" in changelog


def test_public_docs_match_the_behaviour_of_this_beta():
    docs = _public_docs()
    readme, changelog = docs["README.md"], docs["CHANGELOG.md"]
    paste = next(
        line for line in readme.splitlines()
        if line.startswith("- Loading a preset or pasting a tab")
    )
    # Parameters without ADetailer leave its tabs as they are.
    assert "for an image made with ADetailer, switches off the tabs" in paste
    # Earlier releases never loaded MediaPipe models from such a path.
    assert "MediaPipe detectors work again" not in readme
    # AUTOMATIC1111 now softens the later regions' mask edge at canvas size.
    assert "its result does not change" not in changelog
    # That edge is narrower, not wider, on a canvas larger than the image.
    assert "slightly wider than before" not in changelog
    # The dictionaries lack the reworded tooltips and help text.
    l10n = next(
        line for line in readme.splitlines() if "translated into 10 locales" in line
    )
    assert "Copy settings and Reset tooltips" in l10n
    assert "stay English" in l10n
    # ... and the options added since plus.7 and the Gradio 3 Export tooltip,
    # while the README said every fork label was translated.
    assert not l10n.startswith("- 🟡 Every UI label")
    for name in ("Auto class-guard", "Inpaint only these detections",
                 "Reset every tab", "Verbose diagnostic log", "Export tooltip",
                 "Paste from Nth tab"):
        assert name in l10n
    # The label the other tabs' Paste button shows after a Copy is built at
    # run time and is in no dictionary; only "📥 Paste settings" is.
    ui_text = (_SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    assert 'Paste from {ordinal(idx + 1)} tab"' in ui_text
    assert "the Paste settings label follow the UI language" not in readme
    relabel = next(
        line for line in changelog.splitlines()
        if line.startswith("- **On a translated UI, the Paste settings button went back")
    )
    assert "Paste from Nth tab" in relabel
    tooltips = next(
        line for line in changelog.splitlines()
        if line.startswith("- **The button tooltips were always in English,**")
    )
    assert "Export tooltip" in tooltips


# Final debugging pass, round 5: generation pipeline, prompts and docs.


def test_readme_says_when_an_added_sidecar_needs_a_restart():
    # Once names were found for a detector (a generation reads them from the
    # .pt on AUTOMATIC1111), they are cached for the session: a sidecar added
    # afterwards is read only after a restart, which the README left out.
    readme = _public_docs()["README.md"]
    section = readme[readme.index("#### Custom class names via sidecar JSON"):]
    section = section[: section.index("#### Backwards compatibility")]

    assert "adding or changing this file" in section
    assert "still empty" in section
    assert "fills an empty CLASSES dropdown without a restart" in readme


def test_readme_says_presets_export_as_a_file_on_every_webui():
    # From plus.9 Export also saves the library as a file on Gradio 3 WebUIs
    # such as AUTOMATIC1111, but the comparison table and the Delete note
    # still said it does only on Forge and Forge Neo.
    ui_text = (_SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    assert "_EXPORT_BLOB_JS" in ui_text  # the Gradio 3 step that saves the file
    readme = _public_docs()["README.md"]
    row = next(
        line for line in readme.splitlines()
        if line.startswith("| Save a setup and use it again |")
    )
    assert "export as a file" in row
    for stale in ("export as a file on Forge and Forge Neo",
                  "it on Forge and Forge Neo, or copy"):
        assert stale not in readme


def test_the_stable_release_date_comes_after_the_beta_it_fixes():
    # The stable section was dated on the day of beta 3 although it adds the
    # fixes made after beta 3, and the README gave the same date.
    current = _current_version()
    if ".beta." in current:
        return
    docs = _public_docs()
    changelog = docs["CHANGELOG.md"]
    heading = _changelog_stable_heading(changelog, f"v{current}")
    assert heading is not None
    date = re.search(r"(\d{4}-\d{2}-\d{2})$", heading).group(1)
    section = changelog[changelog.index(heading):]
    section = section[: section.index("\n## ")]
    fixed = re.search(r"\*\*(?:Added|Changed|Fixed) since beta (\d+)(?::[^*]+)?\*\*", section)
    if fixed:
        beta = next(
            line for line in changelog.splitlines()
            if line.startswith(f"## v{current}.beta.{fixed.group(1)} ")
        )
        assert date > re.search(r"(\d{4}-\d{2}-\d{2})$", beta).group(1)
    assert f"**v{current}**, released on {date}," in docs["README.md"]


def test_readme_faq_names_the_font_ultralytics_may_download():
    # Every detection draws Ultralytics' own picture of the boxes; with
    # non-ASCII class names Ultralytics then looks for a Unicode font and,
    # when it has none, downloads it from GitHub, which the FAQ on what
    # ADetailer downloads left out.
    source = (_SCRIPT_PATH.parents[1] / "adetailer" / "ultralytics.py").read_text(encoding="utf-8")
    assert "pred[0].plot()" in source
    faq = _readme_section("### Does it upload my images?", "### Is a detector file safe?")
    sentence = next(s for s in faq.split(". ") if "Arial.Unicode.ttf" in s)
    assert "non-ASCII" in sentence
    assert "GitHub" in sentence
    # Ultralytics draws with the names stored in the detector file, not with
    # those of a <model>.names.json next to it, which only ADetailer reads.
    assert "stored in the detector file" in sentence
    assert "`.names.json`" in sentence
    classes = (_SCRIPT_PATH.parents[1] / "adetailer" / "classes.py").read_text(encoding="utf-8")
    assert ".names.json" in classes
    assert ".names.json" not in source


def test_the_upscaler_row_says_a_forge_controlnet_tab_uses_the_chosen_upscaler():
    # Without a script runner ("Run ADetailer on an image", folder runs) the
    # region is pasted back after the pass, with the WebUI's upscaler; on
    # Forge, Forge Neo and reForge a ControlNet model gives the pass a runner,
    # whose overlay step then runs inside the pass, with the chosen one.
    forge_cn = (_SCRIPT_PATH.parents[1] / "controlnet_ext" / "controlnet_ext_forge.py").read_text(
        encoding="utf-8"
    )
    assert "p.scripts = copy.copy(scripts.scripts_img2img)" in forge_cn
    readme = _public_docs()["README.md"]
    row = next(
        line for line in readme.splitlines()
        if line.startswith("| Upscaler for ADetailer's inpaint area")
    )
    assert "that last step uses the WebUI's own upscaler" in row
    assert "with a ControlNet model in the tab" in row
    changelog = _public_docs()["CHANGELOG.md"]
    fixed = changelog.split("**Fixed since beta 3**", 1)[1].split("**Known issues**", 1)[0]
    entry = next(line for line in fixed.splitlines() if "Overlay original for inpaint" in line)
    assert "Upscaler for ADetailer's inpaint area" in entry


def test_the_stable_intro_says_short_api_requests_run_one_pass_per_tab():
    # plus.9 drops the WebUI's default 1st tab from an API request that sends
    # only the tabs, so such a request made for plus.8 runs one pass less.
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    assert "def _drop_api_default_tab(" in source
    changelog = _public_docs()["CHANGELOG.md"]
    stable = changelog[: changelog.index("## v26.2.0+plus.9.beta.3")]
    intro = next(line for line in stable.splitlines() if "work as before" in line)
    assert "short form" in intro
    assert "one pass per tab it sends" in intro


def test_the_privacy_notes_name_the_commandline_row_of_the_error_panel():
    # The panel that ADetailer prints with an error lists the launch
    # arguments in the "Commandline" row of its "System info" table. The
    # values of --gradio-auth, --api-auth and --ngrok are hidden after plus.10
    # only, and another extension's key is still shown; the notes named only
    # the "Launching Web UI with arguments" line.
    root = _SCRIPT_PATH.parents[1]
    traceback_source = (root / "aaaaaa" / "traceback.py").read_text(encoding="utf-8")
    assert '"Commandline": _shown_argv()' in traceback_source
    assert '("System info", sys_info())' in traceback_source
    form = (root / ".github" / "ISSUE_TEMPLATE" / "bug_report.yaml").read_text(encoding="utf-8")
    readme = _public_docs()["README.md"]
    notes = [
        line for text in (form, readme) for line in text.splitlines()
        if 'token in the "Launching Web UI with arguments" line' in line
    ]
    assert len(notes) == 3
    for line in notes:
        assert 'and in the "Commandline" row of the "System info" table' in line
        # The panel is also in the file of the WebUI's Settings > Sysinfo, and
        # so are, as they are, the arguments of COMMANDLINE_ARGS.
        assert "Settings → Sysinfo" in line


def test_the_readme_credits_name_every_fork_plus9_took_an_idea_from():
    # The changelog of plus.9 names the fork each borrowed idea comes from,
    # but the Credits of the README named only two of them.
    changelog = _public_docs()["CHANGELOG.md"]
    plus9 = changelog[: changelog.index("## v26.2.0+plus.8 ")]
    forks = set(re.findall(r"[Ii]dea (?:from|comes from) the \[?([\w.-]+/[\w.-]+)", plus9))
    forks |= {
        f"{owner}/{repo}"
        for owner, repo in re.findall(r"[Ii]dea from ([\w.-]+)'s ([\w.-]+) fork", plus9)
    }
    assert len(forks) >= 7, forks
    credits = next(
        line for line in _readme_section("## Credits", "## See also").splitlines()
        if "plus.9 takes up ideas" in line
    )
    for fork in sorted(forks):
        assert f"[{fork}](https://github.com/{fork})" in credits, fork


def test_the_readme_credits_name_every_idea_plus10_beta1_took_from_a_fork():
    # The beta 1 notes name the fork and the commit of each borrowed idea,
    # but the Credits of the README named only one commit of one fork.
    changelog = _public_docs()["CHANGELOG.md"]
    beta1 = changelog[
        changelog.index("## v26.2.0+plus.10.beta.1 "): changelog.index("## v26.2.0+plus.9 ")
    ]
    forks = set(re.findall(r"[Ii]dea from the \[([\w.-]+/[\w.-]+)\]", beta1))
    forks |= set(re.findall(r"\) and from \[([\w.-]+/[\w.-]+)\]\(https://github\.com/", beta1))
    commits = set(re.findall(r"fork \(commit ([0-9a-f]{7})\)", beta1))
    assert {"IOSakaki/adetailer", "Haoming02/ADetailer-Neo"} <= forks, forks
    assert len(commits) >= 3, commits
    credits = next(
        line for line in _readme_section("## Credits", "## See also").splitlines()
        if line.startswith("- 🟢 plus.10 takes up ideas")
    )
    for fork in sorted(forks):
        assert f"[{fork}](https://github.com/{fork})" in credits, fork
    for commit in sorted(commits):
        assert commit in credits, commit


def test_the_readme_says_where_the_steps_of_a_run_with_the_saved_prompt_come_from():
    # With the prompt saved in the picture the tab's steps and sampler are
    # used only with "Use separate steps" and "Use separate sampler": without
    # them the run takes its base values, not the tab's sliders.
    script = _SCRIPT_PATH.read_text(encoding="utf-8")
    assert "if args.ad_use_steps:\n            return args.ad_steps" in script.replace("\r\n", "\n")
    assert "if args.ad_use_sampler:" in script
    section = _readme_section("### Many pictures, each with its own prompt", "\n### ")
    line = next(
        line for line in section.splitlines()
        if line.startswith("- Only the two prompts are taken")
    )
    assert "the steps and sampler come from the tab (" not in line
    assert '"Use separate steps"' in line
    assert '"Use separate sampler"' in line
    assert "(#run-adetailer-on-an-image)" in line
    assert "preset" in line


def test_the_beta3_notes_do_not_say_other_models_keep_the_old_values_on_forge_neo():
    # The Fixed entry of beta 3 (issue #9) said that the models other than
    # Flux keep 28 steps and CFG scale 7, while the Changed entry right below
    # it, and the code, give every family with a Forge Neo preset its values.
    changelog = _public_docs()["CHANGELOG.md"]
    beta3 = changelog[
        changelog.index("## v26.2.0+plus.10.beta.3 "): changelog.index("## v26.2.0+plus.10.beta.2 ")
    ]
    fixed = next(
        line for line in beta3.splitlines()
        if line.startswith('- **With a Flux model, "Run ADetailer on an image" used CFG scale 7')
    )
    assert "Other models (apart from" not in fixed
    assert "On Forge Neo the other model families with a preset get its values" in fixed
    assert "a tab checkpoint whose family cannot be read" in fixed
    assert "for every model family that has a preset, not only Flux" in beta3


def test_the_cover_text_does_not_promise_the_values_after_any_model_change():
    # Right after another main model is picked, only an SD 1.5, SDXL or Flux
    # model in .safetensors is read from the header of its file: the others
    # keep the base values until ADetailer has seen them loaded. The stable
    # cover sits at the top of the README; the plus.9 cover is gone.
    readme = _public_docs()["README.md"]
    covers = [line for line in readme.splitlines() if '<img src="docs/img/cover-' in line]
    assert 'src="docs/img/cover-plus10.jpg"' in covers[0]
    assert not any("cover-plus9.jpg" in line or "cover-beta.jpg" in line for line in covers)
    alt = covers[0]
    assert "right after a model change" not in alt
    assert "right after picking" not in alt
    assert "on Forge Neo when ADetailer recognises the family" in alt


def test_the_beta3_banner_and_title_say_only_the_families_with_a_preset():
    # Forge Neo has no preset for SD 2 and Chroma: those keep 28 steps and
    # CFG scale 7. The README banner and the title of the beta 3 Changed entry
    # said that the run takes the preset for every model family.
    script = _SCRIPT_PATH.read_text(encoding="utf-8")
    presets = script[script.index("\n_NEO_PRESETS = "):]
    presets = presets[: presets.index("\n}\n")]
    assert '"sdxl"' in presets
    assert '"chroma"' not in presets and '"sd2"' not in presets
    readme = _public_docs()["README.md"]
    banner = next(
        line for line in readme.splitlines()
        if line.startswith("🟢 **plus.10 is out** as the stable release v26.2.0+plus.10.")
    )
    assert "for every model family, and" not in banner
    assert "for every model family that has one, and its status says" in banner
    changelog = _public_docs()["CHANGELOG.md"]
    beta3 = changelog[
        changelog.index("## v26.2.0+plus.10.beta.3 "): changelog.index("## v26.2.0+plus.10.beta.2 ")
    ]
    assert "for every model family, not only Flux" not in beta3


def test_the_faq_names_yoloe_among_the_detectors_read_each_time():
    # A YOLOE detector with text prompts is never kept loaded, as YOLO-World,
    # also with its classes field empty; the FAQ on speed named only
    # YOLO-World among the detectors still read from their file each time.
    from adetailer.classes import is_open_vocab_model

    assert is_open_vocab_model("yoloe-26n-seg.pt")
    assert not is_open_vocab_model("yoloe-11s-seg-pf.pt")
    source = (_SCRIPT_PATH.parents[1] / "adetailer" / "ultralytics.py").read_text(encoding="utf-8")
    assert "if not keep or is_open_vocab_model(model_path):" in source
    faq = _readme_section("### Does ADetailer Ultimate slow generation down?", "\n### ")
    line = next(line for line in faq.splitlines() if "are read as before" in line)
    assert (
        "YOLO-World detectors, YOLOE detectors with text prompts (not the "
        "prompt-free `-pf` ones) and detectors that store no detection size "
        "of their own are read as before"
    ) in line


def test_the_docs_say_which_main_models_the_skip_reads_before_their_first_load(tmp_path, capsys):
    # Right after the WebUI started the main model's family is read from the
    # header of its file, which tells only SD 1.5, SDXL and Flux: with a
    # Chroma (or Z-Image, Lumina, SD 2, GGUF) main model nothing is skipped
    # until that model was loaded once. The README and the beta 2 notes said
    # that the skip works right after the start, for every main model.
    control, control_data, _files = _skip_runtime(tmp_path)
    _not_loaded_yet(
        control, control_data,
        _header_file(tmp_path / "Stable-diffusion" / "flux-main.safetensors", _FLUX_KEYS),
    )
    assert control._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, _OWN)
    capsys.readouterr()
    runtime, data, _files = _skip_runtime(tmp_path)
    chroma = {**_FLUX_KEYS, "distilled_guidance_layer.norms.0.scale": (5120,)}
    _not_loaded_yet(
        runtime, data,
        _header_file(tmp_path / "Stable-diffusion" / "chroma-main.safetensors", chroma),
    )
    assert runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, _OWN) == ""

    readme_line = next(
        line for line in _public_docs()["README.md"].splitlines()
        if line.startswith("- From plus.10, on Forge and Forge Neo, a tab whose checkpoint")
    )
    beta2_entry = next(
        line for line in _beta2_changelog_section().splitlines()
        if line.startswith("- **A tab whose checkpoint cannot be loaded with the VAE file of its pass is skipped")
    )
    for text in (readme_line, beta2_entry):
        assert "works also right after the WebUI started, before" not in text
        assert "also works right after the WebUI started, before" not in text
        assert (
            "Right after the WebUI started, before the main model was ever loaded, "
            "the first case is recognised only when the header of the main "
            "checkpoint's `.safetensors` file tells its family, SD 1.5, SDXL or Flux"
        ) in text
        assert "Chroma, Z-Image, Lumina, SD 2" in text
        assert "GGUF" in text
        # Before that first load the main model's files that the pass keeps
        # must be readable too, in both cases (the code below).
        assert (
            "Before that first load the files of the main model that the pass "
            "keeps (its VAE and text encoders) must also be readable "
            "`.safetensors` files, in both cases"
        ) in text
        assert "with a text encoder in GGUF, for example" in text
        assert (
            "and then only when the tab's checkpoint has another number of "
            "latent channels than the main model"
        ) in text
        # The text encoders are not checked as a cause of a failed load, but
        # one that is not readable stops the skip (the sentences above).
        assert (
            "Only the VAE file is checked as a cause of a failed load, not the "
            "text encoders (one that is not readable can only stop the skip, "
            "as said above)"
        ) in text
        assert "Only the VAE file is checked, not the text encoders" not in text
    # After "Reload UI" ADetailer has forgotten the main models it had seen
    # loaded (_MAIN_FAMILY_SEEN, the test of Reload UI above), as at a start.
    development = _after_beta3_changelog_section(_public_docs()["CHANGELOG.md"])
    dev_entry = next(
        line for line in development.splitlines()
        if line.startswith("- **The README and the beta 2 notes now say which main models the skip")
    )
    # The README, the beta 2 notes and the entry that fixed them say it alike.
    for text in (readme_line, beta2_entry, dev_entry):
        assert (
            'After "Reload UI" in Settings it is the same as right after the start, '
            "unless the main model with its files is still the one loaded: Reload "
            "UI makes ADetailer forget the main models it had seen loaded."
        ) in text
    assert "The same holds in both cases of the skip" in dev_entry
    assert "such as a text encoder in GGUF" in dev_entry
    # As the README says: after that first load, with such a file, only a
    # checkpoint with other latent channels than the main model is skipped.
    assert (
        "such as a text encoder in GGUF, common on Forge Neo; after that first "
        "load the tab is skipped only when its checkpoint has another number "
        "of latent channels than the main model."
    ) in dev_entry

    # A Flux .safetensors main model with a T5 text encoder in GGUF, common
    # on Forge Neo: its header tells Flux, but the GGUF file cannot be read.
    # Both cases: the tab's SDXL checkpoint keeping the main Flux VAE file,
    # and the same tab with a Flux VAE file chosen in its 'Use separate VAE'.
    files = _skip_files(tmp_path)
    gguf = tmp_path / "text_encoder" / "t5xxl-Q8_0.gguf"
    gguf.write_bytes(b"GGUF" + b"\0" * 32)
    own_vae = _header_file(tmp_path / "VAE" / "own-ae.safetensors", _FLUX_VAE_KEYS)
    flux_main = _header_file(tmp_path / "Stable-diffusion" / "flux-main.safetensors", _FLUX_KEYS)
    for override in (_OWN, {**_OWN, "forge_additional_modules": [str(gguf), own_vae]}):
        runtime, data, files = _skip_runtime(tmp_path, main_files=[files.flux_vae, str(gguf)])
        # Once the main model was loaded: skipped.
        assert runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, override)
        # Before its first load: not skipped, as the documents say.
        _not_loaded_yet(runtime, data, flux_main)
        assert runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, override) == ""
    # The control before the first load: the tab's own Flux VAE file with a
    # .safetensors T5 instead of the main model's GGUF one is skipped.
    readable = {**_OWN, "forge_additional_modules": [files.t5, own_vae]}
    assert runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, readable)
    # After the load, a tab whose checkpoint has the main model's channels
    # (the main Flux one, loaded again with an SDXL VAE file chosen in the
    # tab) is still not skipped with the GGUF file kept; with a .safetensors
    # T5 kept it is.
    from adetailer.args import ADetailerArgs

    no_own = ADetailerArgs(ad_model="face_yolov8n.pt", ad_use_vae=True, ad_vae="sdxl_vae.safetensors")
    for kept, expected in ((str(gguf), False), (files.t5, True)):
        runtime, data, files = _skip_runtime(tmp_path, main_files=[files.flux_vae, kept])
        data.forge_loading_parameters["checkpoint_info"] = SimpleNamespace(filename=flux_main)
        data.load(_engine(**_FLUX))
        assert runtime._main_model_family() == "flux"
        override = {"forge_additional_modules": [kept, files.sdxl_vae]}
        line = runtime._unloadable_tab_checkpoint(SimpleNamespace(), no_own, 0, override)
        assert bool(line) is expected


def test_the_users_requests_table_has_the_issue_fixed_in_beta_3():
    # Beta 3 fixes issue #9 and the legend above the table named beta 3, but
    # the table stopped at #8. From the stable plus.10 the row points at the
    # stable release, whose tag holds a "+" written as %2B in the link.
    readme = _public_docs()["README.md"]
    table = _readme_section("## 🙋 Requested by users", "### Also solved")
    assert "🟡 in testing in a beta (none right now)" in table
    assert "plus.10 beta 3" not in table
    row = next(
        line for line in readme.splitlines()
        if line.startswith("| [#9](https://github.com/xXIlRizzoXx/adetailer-ultimate/issues/9)")
    )
    assert (
        "🟢 [v26.2.0+plus.10](https://github.com/xXIlRizzoXx/adetailer-ultimate"
        "/releases/tag/v26.2.0%2Bplus.10)"
    ) in row
    assert "🟡" not in row and "beta" not in row
    assert "(#run-adetailer-on-an-image)" in row


def test_the_known_issues_say_pasted_parameters_can_show_an_empty_detector_menu():
    # Pasted parameters keep a detector added while the WebUI runs, but the
    # WebUI sends the menu only the value, which Gradio 4 shows empty in a
    # menu built without it; no event handler may be added to list it.
    ui = (_SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    assert "(getattr(w, attr), name + suffix(n))" in ui  # a plain paste key
    known = _readme_section("### Known issues", "More symptoms")
    changelog = _public_docs()["CHANGELOG.md"]
    stable = changelog[: changelog.index("## v26.2.0+plus.9.beta.3")]
    for text in (known, stable):
        line = next(s for s in text.splitlines() if "**Pasted parameters with a detector" in s)
        assert "Forge Neo" in line and "🔄" in line and "Generate uses it" in line
        # Only the 🔄 sends the menu its choices again (a reload shows the
        # startup config), and only Gradio 4 shows the value-only menu empty.
        assert "reload the page" not in line and "Gradio 4" in line


def test_the_docs_say_a_controlnet_tab_runs_only_controlnet_on_forge():
    # The Forge ControlNet backend gives the pass a runner with ControlNet only,
    # so reForge's Advanced Model Sampling does not "always" run there.
    source = (_SCRIPT_PATH.parents[1] / "controlnet_ext" / "controlnet_ext_forge.py").read_text(
        encoding="utf-8"
    )
    assert "p.scripts.alwayson_scripts = []" in source
    readme = _public_docs()["README.md"]
    for line in readme.splitlines():
        if "Advanced Model Sampling" in line and "always run" in line:
            assert "ControlNet model" in line, line[:80]
    known = _readme_section("### Known issues", "More symptoms")
    changelog = _public_docs()["CHANGELOG.md"]
    stable = changelog[: changelog.index("## v26.2.0+plus.9.beta.3")]
    for text in (known, stable):
        line = next(
            s for s in text.splitlines()
            if "the detailer pass runs only ControlNet" in s
        )
        assert "Advanced Model Sampling" in line and "reForge" in line


def test_the_docs_say_the_adetailer_prompt_comments_stay_in_the_parameters():
    # The WebUI leaves the main prompt's comments out of the saved parameters;
    # ADetailer saves its boxes as typed, so pasting brings them back: a note
    # typed there is shared with the picture, and the docs must say so.
    from adetailer.args import ADetailerArgs

    params = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_prompt="smiling face # note"
    ).extra_params()
    assert params["ADetailer prompt"] == "smiling face # note"
    readme = _public_docs()["README.md"]
    prompts = _readme_section("### Prompts", "\n## ")
    faq = _readme_section("### Does it upload my images?", "### Is a detector file safe?")
    upstream = next(s for s in readme.splitlines() if s.startswith("Prompt comments ("))
    for text in (prompts, faq, upstream):
        assert "private notes" in text and "image parameters" in text
    changelog = _public_docs()["CHANGELOG.md"]
    stable = changelog[: changelog.index("## v26.2.0+plus.9.beta.3")]
    assert "comments typed in the ADetailer prompt boxes stay in the image parameters" in stable


def test_the_docs_say_the_batch_ti_fix_covers_forge_too():
    # The main pass's values are put back on shared.sd_model on any WebUI,
    # and Forge keeps "TI" and "Emphasis" on the model as Forge Neo does,
    # so the docs of that fix must name Forge too, not Forge Neo only.
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    assert '_model = getattr(shared, "sd_model", None)' in source
    docs = _public_docs()
    changelog = docs["CHANGELOG.md"]
    stable = changelog[: changelog.index("## v26.2.0+plus.9.beta.3")]
    entry = next(s for s in stable.splitlines() if "With Batch count 2 or more" in s)
    assert "on Forge and Forge Neo they no longer get" in entry
    assert 'Forge and Forge Neo write no "TI hashes"' in entry
    readme = docs["README.md"].splitlines()
    summary = next(s for s in readme if s.startswith("**v26.2.0+plus.9**, released on"))
    assert 'on Forge and Forge Neo they no longer get the "TI" and "Emphasis"' in summary
    bullet = next(s for s in readme if s.startswith("- 🟢 A LoRA or an embedding used only"))
    assert "On Forge and Forge Neo, the later batches" in bullet


def test_the_docs_say_what_full_region_opacity_does():
    # At 100, the default, no blend is made and each region stays as
    # inpainted; at 0 the picture stays as it was before that region. The
    # docs said "at 100 the picture is not touched", unlike the Settings help.
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    assert "if region_opacity < 100 else None" in source
    assert "100 = the full result, as usual" in source
    docs = _public_docs()
    row = next(
        s for s in docs["README.md"].splitlines() if s.startswith("| Detailed region opacity")
    )
    entry = next(
        s for s in docs["CHANGELOG.md"].splitlines()
        if s.startswith('- **"Detailed region opacity"**')
    )
    for text in (row, entry):
        assert "not touched" not in text
        assert "kept as inpainted" in text and "at 0 the picture stays" in text


def test_the_docs_do_not_promise_that_the_mirror_never_gets_the_token():
    # In plus.9 only ADetailer's own mirror request had token=False: with
    # HF_ENDPOINT set to the mirror, the request to Hugging Face went there
    # with the user's token, so the plus.9 notes must not say the mirror never
    # received it. From plus.10 that request has token=False too.
    common = (_SCRIPT_PATH.parents[1] / "adetailer" / "common.py").read_text(encoding="utf-8")
    assert 'no_token = {"token": False} if _is_hf_mirror(hub) else {}\n' in common
    assert "path = _hub_fetch(repo_id, file, save_in, etag_timeout=1, **no_token)\n" in common
    docs = _public_docs()
    readme = docs["README.md"]
    assert "never receives your Hugging Face token" not in readme
    lines = readme.splitlines()
    summary = next(s for s in lines if s.startswith("**v26.2.0+plus.9**, released on"))
    builtin = next(s for s in lines if s.startswith("- The `.pt` detectors in this table"))
    faq = _readme_section("### Does it upload my images?", "### Is a detector file safe?")
    changelog = docs["CHANGELOG.md"]
    stable = changelog[
        changelog.index("## v26.2.0+plus.9 ") : changelog.index("## v26.2.0+plus.9.beta.3")
    ]
    entry = next(s for s in stable.splitlines() if s.startswith("- **") and "hf-mirror.com" in s)
    assert entry.startswith("- **ADetailer's own request to the hf-mirror.com mirror")
    assert "the Hugging Face library sends the token with it" in entry
    for text in (summary, builtin, faq, entry):
        assert "`HF_ENDPOINT`" in text
    # The stable plus.9 still sends it with HF_ENDPOINT on the mirror; from
    # plus.10 (its beta 1) hf-mirror.com does not get it, another host still does.
    for text in (builtin, faq):
        assert "in the stable plus.9 the Hugging Face library sends the token there" in text
        assert (
            "; from plus.10 the token is not sent to hf-mirror.com or its"
            " subdomains, and only another host set with `HF_ENDPOINT` still gets it"
        ) in text
    beta = changelog[
        changelog.index("## v26.2.0+plus.10.beta.1") : changelog.index("## v26.2.0+plus.9 ")
    ]
    fixed = next(
        s for s in beta.splitlines()
        if s.startswith("- **With `HF_ENDPOINT` set to hf-mirror.com,")
    )
    assert "your Hugging Face token is no longer sent to the mirror.**" in fixed
    assert "another mirror host set with `HF_ENDPOINT` still gets the token" in fixed
    assert "v26.2.0+plus.9 and earlier releases had the same problem." in fixed
    note = next(s for s in lines if s.startswith("- 🟢 With the `HF_ENDPOINT` variable set to"))
    assert "no longer sends your Hugging Face token to the mirror" in note
    assert "another mirror host set with `HF_ENDPOINT` still gets the token" in note


def test_the_docs_say_a_first_download_is_saved_in_the_model_folder():
    # From plus.10 beta 1 a built-in detector downloaded for the first time
    # is a file in models/adetailer, while the README still said that the
    # built-in detectors are never kept there. The ones already in the
    # Hugging Face cache stay there, which the notes must say too.
    common = (_SCRIPT_PATH.parents[1] / "adetailer" / "common.py").read_text(encoding="utf-8")
    assert 'return ", saved in models/adetailer"\n' in common
    assert "if (major, minor) < (0, 23):\n" in common
    docs = _public_docs()
    readme = docs["README.md"]
    assert "They are kept in the Hugging Face download folder" not in readme
    builtin = next(
        s for s in readme.splitlines() if s.startswith("- The `.pt` detectors in this table")
    )
    beta = docs["CHANGELOG.md"]
    beta = beta[beta.index("## v26.2.0+plus.10.beta.1") : beta.index("## v26.2.0+plus.9 ")]
    entry = next(
        s for s in beta.splitlines()
        if s.startswith("- **A built-in detector downloaded for the first time")
    )
    for text in (builtin, entry):
        assert "saved as a normal file in `models/adetailer`" in text
        assert 'ends with "saved in models/adetailer"' in text
        assert "stay there and are used from there" in text
        assert "huggingface_hub 0.23 or newer" in text
        assert "`.cache` subfolder" in text
    assert "In the stable plus.9 they are kept in the Hugging Face download folder" in builtin
    assert "Tested live with `hand_yolov8n.pt`" in entry
    assert "not tested live yet" not in entry


def test_the_docs_say_forge_removed_the_adetailer_prompt_comments_already():
    # Forge removes the comments while it applies the styles, also in the
    # detailer pass, so they never reached the model there: its problem was
    # what a comment took with it. The plus.8 note must not say otherwise.
    readme = _public_docs()["README.md"]
    note = next(
        s for s in readme.splitlines()
        if s.startswith("- **Prompt comments typed in the ADetailer prompts reach the model.**")
    )
    assert "(on Forge, in the stable plus.9)" not in note
    assert "Forge removes these comments itself" in note
    assert "not removed on AUTOMATIC1111, Forge Neo and reForge" in note
    feature = next(
        s for s in readme.splitlines()
        if s.startswith("- 🟢 **Comments left out of the ADetailer prompts**")
    )
    assert "In plus.8 they reach the model, except on Forge:" in feature
    prompts = next(
        s for s in readme.splitlines()
        if "In plus.8, comments typed in the ADetailer prompt boxes themselves" in s
    )
    assert (
        "are not removed on AUTOMATIC1111, Forge Neo and reForge"
        " (Forge removes them itself):"
    ) in prompts


def test_the_readme_says_the_controlnet_axis_ran_without_a_preprocessor():
    # On Forge, Forge Neo and reForge the axis ran each model without a
    # preprocessor; "So does", right after AUTOMATIC1111's default, read as
    # if the axis had used the default already in plus.8.
    readme = _public_docs()["README.md"]
    note = next(
        s for s in readme.splitlines()
        if s.startswith('- **On Forge, Forge Neo and reForge, choosing a ControlNet model')
    )
    assert "So does the X/Y/Z" not in note
    assert (
        'the X/Y/Z "[ADetailer] ControlNet model 1st" axis also ran each model'
        " without a preprocessor"
    ) in note


def test_the_docs_say_the_pid_picture_reaches_the_results():
    # The stand-in result of postprocess_image() took the PiD picture, so it
    # never stood next to the previews: the parameters the docs called mixed
    # up could not be, and the picture itself was what got lost.
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    assert "infotexts.insert(start + k, text)" in source
    docs = _public_docs()
    changelog = docs["CHANGELOG.md"]
    stable = changelog[: changelog.index("## v26.2.0+plus.9.beta.3")]
    entry = next(s for s in stable.splitlines() if s.startswith("- **") and "PiD Integrated" in s)
    assert 'the picture of "PiD Integrated" reaches the results' in entry
    assert "`-pid` suffix" in entry
    assert "mixed up" not in entry
    readme = docs["README.md"]
    bullet = next(
        s for s in readme.splitlines()
        if s.startswith("- 🟢 **Detection previews in the results gallery**") and "PiD" in s
    )
    assert "they were swapped" not in bullet
    assert "shifted by one place" not in bullet
    assert "mixed up" not in bullet
    assert "the PiD picture comes after them with its own parameters" in bullet


def test_the_known_issues_no_longer_list_a_style_on_the_line_of_a_comment():
    # Applied once from the stable release; plus.8 keeps the limit, marked.
    readme = _public_docs()["README.md"]
    current, plus8 = (
        line for line in readme.splitlines()
        if line.startswith("- **Styles can still be applied twice.**")
    )
    assert "comment" not in current
    assert "rewrites the main prompts" in current
    assert "fixed in the stable release of plus.9" in plus8


def test_the_changelog_does_not_call_the_controlnet_axis_new():
    # "[ADetailer] ControlNet model 1st" comes from the original ADetailer:
    # plus.9 added no ControlNet axis.
    changelog = _public_docs()["CHANGELOG.md"]
    stable = changelog[: changelog.index("## v26.2.0+plus.9.beta.3")]
    entry = next(s for s in stable.splitlines() if "works in every pass" in s)
    assert "axis of plus.9" not in entry
    assert "This was in earlier releases too." in entry


def test_the_style_comment_sentence_does_not_split_the_typed_comments_ones():
    # "this works" and "Those comments stay" speak of the comments typed in the
    # boxes: right after the sentence on Styles they read as said of those,
    # which Forge always removed and which are not in "ADetailer prompt".
    paragraph = next(
        s for s in _public_docs()["README.md"].splitlines()
        if s.startswith("Prompt comments (")
    )
    typed = paragraph.index("a box that holds only a comment counts as blank")
    forge = paragraph.index("On Forge, which removes the comments")
    stay = paragraph.index("Those comments stay in the image parameters")
    style = paragraph.index("a comment written in a selected Style")
    assert typed < forge < stay < style
    assert paragraph.index("In plus.8, comments typed") > style


def test_the_changelog_says_the_preset_preview_dropped_the_lora_brackets():
    # Markdown reads <lora:eyes:0.8> as a link, so its text stayed on the page:
    # only the angle brackets went, the LoRA never vanished.
    changelog = _public_docs()["CHANGELOG.md"]
    stable = changelog[: changelog.index("## v26.2.0+plus.9.beta.3")]
    entry = next(s for s in stable.splitlines() if "shown as text" in s and "preset" in s)
    assert "where it vanished" not in entry
    assert "the angle brackets of a `<lora:name:1>`, which the preview dropped" in entry


def test_the_changelog_says_the_rich_error_stopped_that_tab_and_the_later_ones():
    # The tabs run one after the other with no except around them: the tabs
    # before the one with the token were already applied to the image.
    changelog = _public_docs()["CHANGELOG.md"]
    stable = changelog[: changelog.index("## v26.2.0+plus.9.beta.3")]
    entry = next(s for s in stable.splitlines() if "rich raised an error" in s)
    assert "all its tabs included" not in entry
    assert "stopped ADetailer for that image from that tab on" in entry


def test_the_docs_quote_the_host_settings_by_the_label_each_host_shows():
    # Settings are found by their label: a quoted name must be one a host has,
    # with the Forge Neo label next to it where it differs. Two lists of topics
    # only mention the overlay setting by name, among other things.
    docs = _public_docs()
    readme, changelog = docs["README.md"], docs["CHANGELOG.md"]
    stable = changelog[: changelog.index("## v26.2.0+plus.9.beta.3")]
    assert '"img2img background colour"' not in readme
    topic_lists = (
        'pasted samplers and "Overlay original for inpaint"',
        'the two about "Overlay original for inpaint"',
    )
    for automatic, neo in (
        ("Disregard fields from pasted infotext", "Ignore fields when reading infotext"),
        ("Output directory for images", "Output Directory"),
        (
            "With img2img, fill transparent parts of the input image with this color",
            "For img2img, fill the transparent parts of the input image with this color",
        ),
        (
            "Overlay original for inpaint",
            "For inpainting, overlay the resulting image back onto the original image",
        ),
    ):
        lines = [
            s for s in (*readme.splitlines(), *stable.splitlines())
            if f'"{automatic}"' in s
            and not any(topic in s for topic in topic_lists)
        ]
        assert lines
        for line in lines:
            assert f'"{neo}"' in line


@pytest.mark.parametrize(
    ("main", "prompt", "options", "face", "hand"),
    [
        # A LoRA the face block names at another weight: the hands still get
        # the main prompt's one, the faces keep the block's weight.
        (
            "portrait <lora:style:1>",
            "[CLASS=face]<lora:style:0.5> smiling[/CLASS] detailed", {},
            "<lora:style:0.5> smiling detailed", "detailed <lora:style:1>",
        ),
        (
            "portrait <lora:style:1>",
            "[CLASS=face]<lora:style:1> smiling[/CLASS] detailed", {},
            "<lora:style:1> smiling detailed", "detailed <lora:style:1>",
        ),
        # A trigger phrase written only in the face block.
        (
            "portrait <lora:style (cool look):1>",
            "[CLASS=face]cool look, smiling[/CLASS] detailed",
            {"ad_use_lora_triggers": True},
            "cool look, smiling detailed <lora:style (cool look):1>",
            "detailed <lora:style (cool look):1>, cool look",
        ),
        # Unchanged: no LoRA in the blocks, one outside them, Strip LoRAs.
        (
            "portrait <lora:style:1>", "[CLASS=face]smiling[/CLASS] detailed", {},
            "smiling detailed <lora:style:1>", "detailed <lora:style:1>",
        ),
        (
            "portrait <lora:style:1>",
            "[CLASS=face]smiling[/CLASS] detailed <lora:style:0.5>", {},
            "smiling detailed <lora:style:0.5>", "detailed <lora:style:0.5>",
        ),
        (
            "portrait <lora:style:1>",
            "[CLASS=face]<lora:style:0.5> smiling[/CLASS] detailed",
            {"ad_strip_loras": True},
            "smiling detailed", "detailed",
        ),
    ],
)
def test_a_lora_named_in_another_class_block_still_reaches_the_region(
    main, prompt, options, face, hand
):
    # "Use LoRAs from main prompt" skipped a LoRA the tab prompt named
    # anywhere, also inside the face block the hand region drops, so the
    # hands were inpainted without it.
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS,
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        get_i=lambda _p: 0,
    )
    script = runtime.AfterDetailerScript()
    p = SimpleNamespace(
        prompt=main, all_prompts=[main], negative_prompt="",
        all_negative_prompts=[""],
    )
    args = ADetailerArgs(
        ad_model="faces.pt", ad_prompt=prompt, ad_use_main_loras=True, **options
    )
    prompts, negatives = script.get_prompt(p, args)
    pred = SimpleNamespace(class_names=["face", "hand"])

    regions = []
    for j, inverted in ((0, False), (1, False), (0, True)):
        p2 = SimpleNamespace()
        script.i2i_prompts_replace(p2, prompts, negatives, j)
        script._apply_inline_class_prompts(p2, pred, j, 2, inverted, p, args)
        regions.append(p2.prompt)

    # A Merge and Invert background drops every block, like the hands.
    assert regions == [face, hand, hand]


def test_whole_picture_skip_img2img_canvas_is_rounded_down_to_a_multiple_of_8():
    # The docs said the result keeps the init image's size; the WebUI needs a
    # multiple of 8, so a 1080x1350 image comes back at 1080x1344.
    from adetailer.args import ADetailerArgs

    script = _i2i_script()
    p = _txt2img_p(
        _ad_skip_img2img=True,
        _ad_orig=SimpleNamespace(
            steps=20, sampler_name="Euler a", width=512, height=512
        ),
    )
    p.width = p.height = 128
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_inpaint_only_masked=False)

    i2i = script.get_i2i_p(p, args, Image.new("RGB", (1080, 1350)))

    assert (i2i.width, i2i.height) == (1080, 1344)
    docs = _public_docs()
    row = next(
        line for line in docs["README.md"].splitlines()
        if line.startswith("| Skip img2img")
    )
    entry = next(
        line for line in docs["CHANGELOG.md"].splitlines()
        if line.startswith('- **With Skip img2img and "Inpaint only masked" off')
    )
    assert "multiple of 8" in row
    assert "multiple of 8" in entry


@pytest.mark.parametrize(
    ("field", "values", "key"),
    [
        ("ad_model", ["face_yolov8n.pt", "None"], "ADetailer model"),
        ("ad_prompt", ["smile", ""], "ADetailer prompt"),
        (
            "ad_controlnet_model", ["control_v11p_sd15_inpaint", "None"],
            "ADetailer ControlNet model",
        ),
    ],
)
def test_an_xyz_cell_does_not_keep_the_previous_cells_parameters(field, values, key):
    # Every X/Y/Z grid cell is a shallow copy of p sharing its parameters:
    # the second cell, which skips the tab or leaves the field at its
    # default, kept the first cell's ADetailer parameters in its images.
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods={
            "process", "is_ad_enabled", "set_skip_img2img", "get_args",
            "extra_params",
        },
        functions={"set_value"},
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        ADetailerArgs=ADetailerArgs,
        suffix=_ui_suffix(),
        __version__="test",
    )
    script = runtime.AfterDetailerScript()
    p = SimpleNamespace(
        prompt="a photo", negative_prompt="",
        extra_generation_params={"Hires upscale": 2},
    )
    tab = {
        "ad_model": "face_yolov8n.pt", "ad_prompt": "smiling face",
        "ad_controlnet_model": "control_v11p_sd15_inpaint",
    }

    cells = []
    for value in values:
        pc = copy(p)
        runtime.set_value(pc, value, values, field=field)
        script.process(pc, True, False, tab)
        cells.append(dict(pc.extra_generation_params))

    assert key in cells[0]
    assert key not in cells[1]
    assert cells[1]["Hires upscale"] == 2
    assert "ADetailer version" in cells[1]
    # Unchanged: running process again with the same settings (as the host's
    # re-run after the detailer pass does) keeps the keys and their order.
    single = SimpleNamespace(
        prompt="a photo", negative_prompt="",
        extra_generation_params={"Hires upscale": 2},
    )
    script.process(single, True, False, tab)
    single.extra_generation_params["Later"] = 1
    before = list(single.extra_generation_params.items())
    script.process(copy(single), True, False, tab)
    assert list(single.extra_generation_params.items()) == before


def test_an_empty_mask_in_an_inpaint_batch_does_not_stop_the_later_files():
    # The img2img Batch tab reuses p for every file: one empty mask switched
    # ADetailer off for every later file of the batch.
    from adetailer.mask import is_all_black

    runtime = _load_script(
        methods={"process", "postprocess_image"},
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda p: p.image_mask is not None,
        is_all_black=is_all_black,
    )
    script = runtime.AfterDetailerScript()
    script.get_image_mask = lambda p: p.image_mask
    script.is_ad_enabled = lambda *_args: True
    script.set_skip_img2img = lambda *_args: None
    script.get_args = lambda *_args: []
    script.extra_params = lambda _args: {"ADetailer model": "face_yolov8n.pt"}

    class Reached(Exception):
        pass

    def reached(*_args):
        raise Reached

    script.get_i2i_init_image = reached
    p = SimpleNamespace(image_mask=None, extra_generation_params={})

    ran = []
    for value in (0, 255, 0, 255):
        p.image_mask = Image.new("L", (64, 64), value)
        p.extra_generation_params = {}
        script.process(p, True, False, {})
        try:
            script.postprocess_image(p, SimpleNamespace(image=None), True, False, {})
        except Reached:
            ran.append(bool(p.extra_generation_params))
        else:
            ran.append(False)

    assert ran == [False, True, False, True]
    assert not getattr(p, "_ad_disabled", False)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # Prompt alternation: the "|" inside the brackets is not the separator.
        (
            "face: {smiling|laughing}, detailed face",
            ("{smiling|laughing}, detailed face", ""),
        ),
        (
            "face: [smiling|laughing], detailed face | blurry",
            ("[smiling|laughing], detailed face", "blurry"),
        ),
        ("face: smile | {blurry|ugly}", ("smile", "{blurry|ugly}")),
        # Unchanged: plain lines, a second "|", unbalanced or escaped brackets.
        ("face: detailed face | blurry, ugly", ("detailed face", "blurry, ugly")),
        ("face: a | b | c", ("a", "b | c")),
        ("face: (smile | frown", ("(smile", "frown")),
        ("face: \\(smile\\) | blurry", ("\\(smile\\)", "blurry")),
        ("face: detailed face", ("detailed face", "")),
    ],
)
def test_a_pipe_inside_brackets_stays_in_the_class_prompt(line, expected):
    # The line was split at the first "|", so "{smiling|laughing}" moved half
    # of the positive prompt into the negative one.
    runtime = _load_script(functions={"_parse_class_prompts"})

    assert runtime._parse_class_prompts(line) == {"face": expected}


# Final debugging pass, round 6: generation pipeline, prompts and docs.


@pytest.mark.parametrize(
    ("classes", "guarded"),
    [
        # No selected name is known: the one pass for every class uses the
        # tab prompt, so the per-class lines must not switch the guard off.
        (
            "faces,hands",
            [("face, main", "blurry, hand"), ("hand, main", "blurry, face")],
        ),
        # Unchanged: a known name's own line still wins over the guard.
        ("face,hands", [("detailed skin", "blurry")]),
        ("face,hand", [("detailed skin", "blurry"), ("five fingers", "blurry")]),
    ],
)
def test_a_filter_with_no_known_name_keeps_the_auto_class_guard(
    classes, guarded, tmp_path
):
    from adetailer.args import ADetailerArgs
    from adetailer.classes import get_model_class_names, resolve_class_ids

    model = tmp_path / "multi.pt"
    model.write_bytes(b"x")
    (tmp_path / "multi.names.json").write_bytes(b'["face","hand"]')
    runtime = _load_runtime(
        state=SimpleNamespace(interrupted=False, skipped=False),
        copy=copy, re=re,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        disable_safe_unpickle=nullcontext,
        get_model_class_names=get_model_class_names,
        resolve_class_ids=resolve_class_ids,
    )
    script = runtime.AfterDetailerScript()
    script.save_image = lambda *_args, **_kwargs: None
    script.get_ad_model = lambda _name: model
    passes = []

    def class_pass(_p, _pp, sub_args, **kwargs):
        passes.append((sub_args, kwargs["_seq_label"] is not None))
        return True

    script._postprocess_image_inner = class_pass  # each class's own pass
    args = ADetailerArgs(
        ad_model="multi.pt", ad_prompt="main", ad_negative_prompt="blurry",
        ad_model_classes=classes, ad_classes_sequential=True, ad_class_guard=True,
        ad_class_prompts="face: detailed skin\nhand: five fingers",
    )

    assert runtime.AfterDetailerScript._postprocess_image_inner(
        script, SimpleNamespace(), SimpleNamespace(image=Image.new("RGB", (8, 8))), args
    )

    # The pass with the whole filter finds a face and a hand, a class's own
    # pass only that class.
    guard = _class_prompt_script()
    regions = []
    for sub_args, seq_pass in passes:
        found = sub_args.ad_model_classes.split(",")
        found = ["face", "hand"] if len(found) > 1 else found
        for j in range(len(found)):
            p2 = SimpleNamespace(
                prompt=sub_args.ad_prompt, negative_prompt=sub_args.ad_negative_prompt
            )
            guard._apply_auto_class_guard(
                p2, sub_args, SimpleNamespace(class_names=found), j, len(found),
                seq_pass,
            )
            regions.append((p2.prompt, p2.negative_prompt))
    assert regions == guarded


def _manual_mode_script(data):
    from aaaaaa.p_method import is_skip_img2img, need_call_postprocess, need_call_process
    from adetailer.args import SkipImg2ImgOrig

    script = _load_script(
        methods={"process", "set_skip_img2img", "postprocess_image", "get_i2i_init_image"},
        opts=SimpleNamespace(data=data),
        is_img2img_inpaint=lambda _p: False,
        SkipImg2ImgOrig=SkipImg2ImgOrig,
        is_skip_img2img=is_skip_img2img,
        ensure_pil_image=lambda image, _mode: image,
        copy=copy,
        _verbose_gen_header=lambda *_args: None,
        need_call_postprocess=need_call_postprocess,
        need_call_process=need_call_process,
        Processed=lambda *_args: "dummy",
        preserve_prompts=lambda _p: nullcontext(),
        CNHijackRestore=nullcontext,
        pause_total_tqdm=nullcontext,
        cn_allow_script_control=nullcontext,
        _should_skip_for_hires_only=lambda _p, _args: False,
    ).AfterDetailerScript()
    tab = SimpleNamespace(need_skip=lambda: False)
    script.is_ad_enabled = lambda *_args: True
    script.get_args = lambda *_args: [tab]
    script.extra_params = lambda _args: {}
    script.read_params_txt = lambda: ""
    script.write_params_txt = lambda _content: None
    script._will_run_sequential = lambda _args: False
    script.save_image = lambda *_args, **_kwargs: None
    script._postprocess_image_inner = lambda _p, _pp, _args, n=0: True
    return script


def test_manual_mode_ticked_during_a_skip_img2img_job_keeps_the_init_image():
    # Manual mode ticked (Settings > Apply is not queue-locked) after the job
    # started: the later images kept the throwaway 128x128 one-step pass.
    data = {"ad_manual_mode": False}
    script = _manual_mode_script(data)
    init = Image.new("RGB", (1024, 768))
    p = SimpleNamespace(
        init_images=[init], width=1024, height=768, steps=30,
        sampler_name="DPM++ 2M", extra_generation_params={},
        batch_index=0, batch_size=1, seed=1, scripts=None,
    )
    script.process(p, True, True, {})
    assert (p.width, p.height) == (128, 128)

    data["ad_manual_mode"] = True
    pp = SimpleNamespace(image=Image.new("RGB", (128, 128)))
    script.postprocess_image(p, pp, True, True, {})

    assert pp.image.size == (1024, 768)


def test_manual_mode_ticked_during_a_batch_restarts_the_other_scripts():
    # Ticked while image 0 of a batch of 4 was detailed: image 0 had shut the
    # other scripts down, and the last image, which starts them again,
    # returned before doing so, so ControlNet stayed off for later batches.
    data = {"ad_manual_mode": False}
    script = _manual_mode_script(data)
    hooks = []
    runner = SimpleNamespace(
        postprocess=lambda *_args: hooks.append("postprocess"),
        before_process=lambda *_args: hooks.append("before_process"),
        process=lambda *_args: hooks.append("process"),
    )
    p = SimpleNamespace(extra_generation_params={}, batch_size=4, seed=1, scripts=runner)
    script.process(p, True, False, {})

    for index in range(4):
        p.batch_index = index
        script.postprocess_image(p, SimpleNamespace(image=Image.new("RGB", (8, 8))), True)
        data["ad_manual_mode"] = True

    assert hooks == ["postprocess", "before_process", "process"]


class _StyleDatabase:
    """The host's StyleDatabase with its merge rule: a style holding
    "{prompt}" wraps the prompt, any other one is appended to it."""

    styles = {"cinematic": ("cinematic still of {prompt}, 35mm film", "lowres, blurry")}

    @staticmethod
    def _merge(prompt, style):
        if "{prompt}" in style:
            return style.replace("{prompt}", prompt)
        return ", ".join(filter(None, (prompt.strip(), style.strip())))

    def apply_styles_to_prompt(self, prompt, styles):
        for name in styles:
            prompt = self._merge(prompt, self.styles[name][0])
        return prompt

    def apply_negative_styles_to_prompt(self, prompt, styles):
        for name in styles:
            prompt = self._merge(prompt, self.styles[name][1])
        return prompt


@pytest.mark.parametrize(
    ("prompt", "negative", "expected"),
    [
        # A blank prompt gives the region the main image's own prompts.
        (
            "", "",
            ("cinematic still of a woman in a park, 35mm film", "bad hands, lowres, blurry"),
        ),
        (
            "[PROMPT], detailed face", "",
            (
                "cinematic still of a woman in a park, detailed face, 35mm film",
                "bad hands, lowres, blurry",
            ),
        ),
        # Unchanged: a prompt of the tab's own is styled once, as before.
        (
            "detailed face", "ugly",
            ("cinematic still of detailed face, 35mm film", "ugly, lowres, blurry"),
        ),
        (
            "detailed face", "",
            ("cinematic still of detailed face, 35mm film", "bad hands, lowres, blurry"),
        ),
    ],
)
def test_the_selected_styles_reach_the_detailer_pass_once(prompt, negative, expected):
    # The host applies the styles to the main prompts and again to the
    # detailer pass, which took a blank or [PROMPT] segment from the styled
    # main prompt: "cinematic still of cinematic still of ...".
    from adetailer.args import ADetailerArgs

    db = _StyleDatabase()
    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS,
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        get_i=lambda _p: 0,
        shared=SimpleNamespace(prompt_styles=db),
    )
    script = runtime.AfterDetailerScript()
    styles = ["cinematic"]
    p = SimpleNamespace(
        prompt="a woman in a park", negative_prompt="bad hands", styles=styles,
        all_prompts=[db.apply_styles_to_prompt("a woman in a park", styles)],
        all_negative_prompts=[db.apply_negative_styles_to_prompt("bad hands", styles)],
    )
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_prompt=prompt, ad_negative_prompt=negative
    )

    prompts, negatives = script.get_prompt(p, args)
    # What the detailer pass gets once the host has applied the styles.
    assert (
        db.apply_styles_to_prompt(prompts[0], styles),
        db.apply_negative_styles_to_prompt(negatives[0], styles),
    ) == expected

    # Unchanged: without styles, or when another extension rewrote the main
    # prompts so that the styles no longer give them back, the main prompts
    # are used as they are.
    for selected, main in (([], p.all_prompts[0]), (styles, "a garden")):
        p.styles, p.all_prompts = selected, [main]
        assert script.get_prompt(p, args)[0] == [prompt.replace("[PROMPT]", main) or main]


class _MoreStyles(_StyleDatabase):
    styles = {
        "cinematic": ("cinematic still of {prompt}, 35mm film", "lowres, blurry"),
        "lit": ("soft light <lora:detail:0.5>", "grainy"),
        "negative only": ("", "watermark"),
        "noted": ("soft light # warm", "grainy"),
        "twice": ("{prompt}, close-up of {prompt}", ""),
        "drawn": ("{prompt}, __lighting__", ""),
        "framed": ("photo, {prompt}, photo", ""),
    }


def _rewritten_main(styles, typed, drawn, *, negative=("bad hands", None), strip=None):
    """A generation whose main prompt another extension changed after the
    host styled it: `typed` is what it left in p.prompt, `drawn` the image's
    prompt in p.all_prompts (the same for the negative pair; None: only
    styled). With the styles database and the script."""
    db = _MoreStyles()
    if strip is None:
        runtime = _load_script(
            methods=_INLINE_PROMPT_METHODS,
            functions=_INLINE_PROMPT_FUNCTIONS,
            assigns=_INLINE_PROMPT_ASSIGNS,
            get_i=lambda p: getattr(p, "batch_index", 0),
            shared=SimpleNamespace(prompt_styles=db),
        )
    else:
        runtime = _comments_runtime(db, strip)
    drawn_negative = negative[1]
    if drawn_negative is None:
        drawn_negative = db.apply_negative_styles_to_prompt(negative[0], styles)
    p = SimpleNamespace(
        prompt=typed, negative_prompt=negative[0], styles=list(styles),
        all_prompts=list(drawn) if isinstance(drawn, list) else [drawn],
        all_negative_prompts=[drawn_negative],
    )
    return db, runtime.AfterDetailerScript(), p


_REWRITTEN_MAINS = [
    # The "wildcards" extension: p.prompt as typed, the wildcard drawn in the
    # styled all_prompts. A style that wraps the prompt, one appended to it.
    (
        ["cinematic"], "a woman, __hair__",
        "cinematic still of a woman, long hair, 35mm film", "a woman, long hair",
    ),
    (
        ["lit"], "a woman, __hair__",
        "a woman, long hair, soft light <lora:detail:0.5>", "a woman, long hair",
    ),
    # Dynamic Prompts: p.prompt holds the styled text, with the wildcard...
    (
        ["cinematic"], "cinematic still of a woman, __hair__, 35mm film",
        "cinematic still of a woman, long hair, 35mm film", "a woman, long hair",
    ),
    # ...and also when the prompt has nothing for it to draw.
    (
        ["cinematic"], "cinematic still of a woman, 35mm film",
        "cinematic still of a woman, 35mm film", "a woman",
    ),
    (
        ["lit"], "a woman, soft light <lora:detail:0.5>",
        "a woman, soft light <lora:detail:0.5>", "a woman",
    ),
    # More styles at once, in both orders.
    (
        ["lit", "cinematic"], "a woman, __hair__",
        "cinematic still of a woman, long hair, soft light <lora:detail:0.5>, 35mm film",
        "a woman, long hair",
    ),
    (
        ["cinematic", "lit"], "a woman, __hair__",
        "cinematic still of a woman, long hair, 35mm film, soft light <lora:detail:0.5>",
        "a woman, long hair",
    ),
    # An empty main prompt: the style alone, which Dynamic Prompts leaves in
    # p.prompt.
    (["lit"], "soft light <lora:detail:0.5>", "soft light <lora:detail:0.5>", ""),
    (["cinematic"], "cinematic still of , 35mm film", "cinematic still of , 35mm film", ""),
    (
        ["lit", "cinematic"], "cinematic still of soft light <lora:detail:0.5>, 35mm film",
        "cinematic still of soft light <lora:detail:0.5>, 35mm film", "",
    ),
    # The drawn value ends like the style: only the style's own text goes.
    (
        ["lit"], "a woman, __light__",
        "a woman, soft light <lora:detail:0.5>, soft light <lora:detail:0.5>",
        "a woman, soft light <lora:detail:0.5>",
    ),
]


@pytest.mark.parametrize("ad_prompt", ["", "[PROMPT], detailed face", "[PROMPT=woman]"])
@pytest.mark.parametrize(("styles", "typed", "drawn", "plain"), _REWRITTEN_MAINS)
def test_the_styles_reach_the_pass_once_when_another_extension_changed_the_main_prompt(
    styles, typed, drawn, plain, ad_prompt
):
    # The styles gave the host's main prompt back only from the prompt as
    # typed: with a wildcard drawn by another extension, or with Dynamic
    # Prompts just enabled, a blank or [PROMPT] tab took the styled main
    # prompt and the host styled it again ("cinematic still of cinematic
    # still of ...", a style's LoRA twice).
    from adetailer.args import ADetailerArgs

    db, script, p = _rewritten_main(styles, typed, drawn)
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt=ad_prompt)

    prompts, negatives = script.get_prompt(p, args)

    if ad_prompt == "[PROMPT=woman]":
        # Only the main prompt's own parts are searched, not the style's.
        assert prompts == (["a woman"] if plain else [""])
        return
    assert prompts == [ad_prompt.replace("[PROMPT]", plain) or plain]
    # What the detailer pass gets once the host has applied the styles: for
    # a blank prompt, the image's own prompt.
    positive = db.apply_styles_to_prompt(prompts[0], styles)
    if not ad_prompt:
        assert positive == drawn
    for name in styles:
        for piece in db.styles[name][0].split("{prompt}"):
            if piece.strip(", ") and piece.strip(", ") not in plain:
                assert positive.count(piece.strip(", ")) == 1
    assert db.apply_negative_styles_to_prompt(negatives[0], styles) == (
        p.all_negative_prompts[0]
    )


def test_the_negative_styles_reach_the_pass_once_with_a_wildcard_in_the_negative_prompt():
    from adetailer.args import ADetailerArgs

    styles = ["cinematic", "negative only"]
    db, script, p = _rewritten_main(
        styles, "a woman", "cinematic still of a woman, 35mm film",
        negative=("bad hands, __flaw__", "bad hands, extra fingers, lowres, blurry, watermark"),
    )
    for ad_negative, expected in (
        ("", "bad hands, extra fingers"),
        ("[PROMPT], ugly", "bad hands, extra fingers, ugly"),
    ):
        args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_negative_prompt=ad_negative)
        prompts, negatives = script.get_prompt(p, args)
        assert negatives == [expected]
        styled = db.apply_negative_styles_to_prompt(negatives[0], styles)
        assert styled.count("lowres, blurry") == 1
        assert styled.count("watermark") == 1
        # The prompt, which no extension changed, as before.
        assert prompts == ["a woman"]


def test_each_image_of_a_batch_gets_its_own_drawn_prompt_without_the_styles():
    from adetailer.args import ADetailerArgs

    styles = ["cinematic"]
    drawn = [
        "cinematic still of a woman, long hair, 35mm film",
        "cinematic still of a woman, short hair, 35mm film",
        "cinematic still of a woman, red hair, 35mm film",
    ]
    db, script, p = _rewritten_main(styles, "a woman, __hair__", drawn)
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt="[PROMPT], detailed face")
    for index, hair in enumerate(("long", "short", "red")):
        p.batch_index = index
        prompts, _negatives = script.get_prompt(p, args)
        assert prompts == [f"a woman, {hair} hair, detailed face"]
        assert db.apply_styles_to_prompt(prompts[0], styles).count("cinematic still of") == 1


def test_a_style_with_a_comment_is_taken_off_a_main_prompt_another_extension_changed():
    # The WebUI removed the style's comment from the main prompt: the style
    # is looked for without it, and the pass (which applies such a style
    # itself, without the comment) gets the image's own prompt.
    from adetailer.args import ADetailerArgs

    styles = ["noted"]
    db, script, p = _rewritten_main(
        styles, "a woman, __hair__", "a woman, long hair, soft light",
        strip=_neo_strip_comments,
    )
    prompts, _negatives = script.get_prompt(p, ADetailerArgs(ad_model="face_yolov8n.pt"))
    assert prompts == ["a woman, long hair"]
    styled = _neo_strip_comments(db.apply_styles_to_prompt(prompts[0], styles))
    assert styled == p.all_prompts[0]


@pytest.mark.parametrize(
    ("styles", "typed", "drawn"),
    [
        # The main prompt no longer starts or ends with the style's text.
        (["cinematic"], "a woman, __hair__", "a woman, long hair"),
        (["cinematic"], "a woman, __hair__", "cinematic still of a woman, long hair"),
        (["cinematic"], "a woman, __hair__", "a woman, long hair, 35mm film"),
        (["cinematic"], "a woman, __hair__", "Cinematic still of a woman, 35mm film"),
        (["lit"], "a woman, __hair__", "a woman, long hair, soft light"),
        (["lit"], "a woman, __hair__", "a woman, long hair soft light <lora:detail:0.5>"),
        # Shorter than the two ends of the style together.
        (["framed"], "__all__", "photo, photo"),
        # The extension drew something in the style's own text.
        (["drawn"], "a woman, __hair__", "a woman, long hair, candle light"),
        # A style that holds the prompt twice.
        (["twice"], "a woman, __hair__", "a woman, long hair, close-up of a woman, red hair"),
        # A text the styles would not give back as it is.
        (["lit"], "a woman, __hair__", " a woman, long hair , soft light <lora:detail:0.5>"),
    ],
)
@pytest.mark.parametrize("ad_prompt", ["", "[PROMPT], detailed face"])
def test_a_main_prompt_the_styles_cannot_be_told_from_is_left_as_it_is(
    styles, typed, drawn, ad_prompt
):
    # Not sure: the main prompt is used whole, as before, and never cut.
    from adetailer.args import ADetailerArgs

    _db, script, p = _rewritten_main(styles, typed, drawn)
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt=ad_prompt)
    prompts, _negatives = script.get_prompt(p, args)
    assert prompts == [ad_prompt.replace("[PROMPT]", drawn) or drawn]


@pytest.mark.parametrize(
    ("styles", "typed"),
    [
        (["cinematic"], "a woman in a park"),
        (["lit"], "a woman in a park"),
        (["lit", "cinematic", "negative only"], "a woman in a park"),
        (["negative only"], "a woman in a park"),
        # Typed like the style itself: the typed text is kept whole.
        (["cinematic"], "cinematic still of a woman, 35mm film"),
        (["lit"], "a woman, soft light <lora:detail:0.5>"),
        (["cinematic"], ""),
        (["lit"], "  a woman  "),
    ],
)
@pytest.mark.parametrize("ad_prompt", ["", "[PROMPT], detailed face", "detailed face"])
def test_without_another_extension_the_pass_prompts_are_the_typed_ones_as_before(
    styles, typed, ad_prompt
):
    from adetailer.args import ADetailerArgs

    db = _MoreStyles()
    _db, script, p = _rewritten_main(styles, typed, db.apply_styles_to_prompt(typed, styles))
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt=ad_prompt)
    prompts, negatives = script.get_prompt(p, args)
    assert prompts == [ad_prompt.replace("[PROMPT]", typed) or typed]
    assert negatives == ["bad hands"]


@pytest.mark.parametrize(
    ("ad_prompt", "main", "sr", "fields", "record"),
    [
        (
            "[SKIP] [SEP] smiling face", "a photo", ("smiling", "laughing"),
            {
                "ad_prompt_append": "masterpiece", "ad_negative_prompt": "ugly",
                "ad_negative_prompt_append": "blurry",
            },
            "[SKIP] [SEP] laughing face",
        ),
        (
            "detailed smiling face", "a photo", ("smiling", "laughing"),
            {"ad_prompt_append": "masterpiece"}, "detailed laughing face",
        ),
        (
            "", "portrait smiling", ("smiling", "laughing"),
            {"ad_prompt_append": "masterpiece"}, "portrait laughing",
        ),
        # The S/R also changes the main prompt a blank prompt stands for.
        (
            "", "a photo, blue eyes <lora:detail:1>", ("blue", "red"),
            {"ad_strip_loras": True, "ad_use_main_loras": True},
            "a photo, red eyes <lora:detail:1>",
        ),
    ],
)
def test_an_xyz_prompt_search_replace_cell_pastes_back_the_same_prompts(
    ad_prompt, main, sr, fields, record
):
    # The saved "ADetailer prompt" was the first [SEP] segment with the append
    # text already in it: pasted back, the append text doubled and the other
    # segments, a [SKIP] included, were lost.
    from aaaaaa.p_method import get_i
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS | {"process", "extra_params", "_record_xyz_prompt_sr"},
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        get_i=get_i,
        suffix=_ui_suffix(),
        __version__="test",
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.set_skip_img2img = lambda *_args: None
    tab = {"ad_model": "face_yolov8n.pt", "ad_prompt": ad_prompt, **fields}
    script.get_args = lambda *_args: [ADetailerArgs(**tab)]

    def photo(**extra):
        return SimpleNamespace(
            iteration=0, batch_size=1, prompt=main, negative_prompt="",
            all_prompts=[main], all_negative_prompts=[""],
            extra_generation_params={}, **extra,
        )

    p = photo(_ad_xyz_prompt_sr=[SimpleNamespace(s=sr[0], r=sr[1])])
    script.process(p, True, False, {})

    params = p.extra_generation_params
    assert params["ADetailer prompt"] == record
    pasted = ADetailerArgs(
        **{
            **tab,
            "ad_prompt": params.get("ADetailer prompt", ""),
            "ad_negative_prompt": params.get("ADetailer negative prompt", ""),
        }
    )
    assert script.get_prompt(photo(), pasted) == script.get_prompt(p, ADetailerArgs(**tab))


def test_a_file_with_an_empty_mask_is_not_saved_with_the_previous_files_parameters():
    # The img2img Batch tab reuses p, and its parameters, for every file: a
    # file whose mask is empty, which ADetailer skips, kept the previous
    # file's ADetailer parameters and was saved as if detailed.
    from adetailer.args import ADetailerArgs
    from adetailer.mask import is_all_black

    runtime = _load_script(
        methods={
            "process", "is_ad_enabled", "set_skip_img2img", "get_args",
            "extra_params",
        },
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda p: p.image_mask is not None,
        is_all_black=is_all_black,
        ADetailerArgs=ADetailerArgs,
        suffix=_ui_suffix(),
        __version__="test",
    )
    script = runtime.AfterDetailerScript()
    script.get_image_mask = lambda p: p.image_mask
    p = SimpleNamespace(
        prompt="a photo", negative_prompt="", image_mask=None,
        extra_generation_params={"Mask blur": 4},
    )
    tab = {"ad_model": "face_yolov8n.pt", "ad_prompt": "detailed face"}

    files = []
    for value in (255, 0, 255):
        p.image_mask = Image.new("L", (64, 64), value)
        script.process(p, True, False, tab)
        files.append(dict(p.extra_generation_params))

    assert files[0]["ADetailer model"] == "face_yolov8n.pt"
    assert not [k for k in files[1] if k.startswith("ADetailer ")]
    assert files[1]["Mask blur"] == 4
    assert files[2]["ADetailer model"] == "face_yolov8n.pt"


@pytest.mark.parametrize(
    ("prompt", "negative", "append", "expected"),
    [
        # A box that looks empty (a stray newline or space) means the main
        # prompt, as the "If blank" placeholder says.
        ("\n", "\n", "", (["portrait, smiling"], ["blurry"])),
        (" ", " ", "masterpiece", (["portrait, smiling, masterpiece"], ["blurry"])),
        ("  \n ", "", "", (["portrait, smiling"], ["blurry"])),
        # Unchanged.
        ("detailed face", "", "", (["detailed face"], ["blurry"])),
        ("face [SEP] ", "", "", (["face", "portrait, smiling"], ["blurry"])),
        ("[SKIP]", "", "masterpiece", (["[SKIP]"], ["blurry"])),
        (",", "", "", ([","], ["blurry"])),
    ],
)
def test_a_prompt_of_only_spaces_means_the_main_prompt(prompt, negative, append, expected):
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS,
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        get_i=lambda _p: 0,
    )
    p = SimpleNamespace(
        prompt="portrait, smiling", all_prompts=["portrait, smiling"],
        negative_prompt="blurry", all_negative_prompts=["blurry"],
    )
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_prompt=prompt, ad_negative_prompt=negative,
        ad_prompt_append=append,
    )

    assert runtime.AfterDetailerScript().get_prompt(p, args) == expected


def test_readme_says_when_a_folder_run_reports_a_missing_detector():
    # The detector is checked on the first image that opens, not before any
    # file is opened.
    readme = _public_docs()["README.md"]
    assert "reported before any file is opened" not in readme
    assert "at the first image that opens" in readme


def _real_pause_total_tqdm(data, defaults=None):
    from contextlib import contextmanager

    helper = _SCRIPT_PATH.parents[1] / "aaaaaa" / "helper.py"
    tree = ast.parse(helper.read_text(encoding="utf-8"))
    nodes = [
        node for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name == "pause_total_tqdm")
        or (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", "") == "_AD_OVERRIDE_KEYS" for t in node.targets)
        )
    ]
    opts = SimpleNamespace(data=data)
    if defaults is not None:
        opts.get_default = defaults.get
    namespace = {"contextmanager": contextmanager, "opts": opts}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(helper), "exec"), namespace)
    return namespace["pause_total_tqdm"]


@pytest.mark.parametrize("saved", [False, True])
def test_standalone_run_leaves_no_override_option_behind(tmp_path, saved):
    # The host puts an override option back after the pass only if it was
    # already in opts.data: without the cleanup of normal generation, a tab's
    # Clip skip and VAE stayed set for every later generation.
    data = {"multiple_tqdm": True, "sd_model_checkpoint": "base.safetensors"}
    if saved:
        data["CLIP_stop_at_last_layers"] = 1
    before = dict(data)
    script = _standalone_runtime(
        tmp_path, pause_total_tqdm=_real_pause_total_tqdm(data)
    ).AfterDetailerScript()
    during = []

    def inner(_p, _pp, _args, n=0):
        override = {"CLIP_stop_at_last_layers": 2, "sd_vae": "detail-vae.safetensors"}
        stored = {k: data[k] for k in override if k in data}
        data.update(override)
        during.append(data["multiple_tqdm"])
        data.update(stored)
        return True

    script._postprocess_image_inner = inner

    image, _status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )

    assert image is not None
    assert during == [False]
    assert data == before


def test_the_applied_prompt_line_prints_on_a_legacy_console(monkeypatch):
    # The "applied ad_prompt" line went through rich with repr(): a prompt
    # with characters a legacy code page lacks made it raise, which dropped
    # the finished region and every later tab for the image. rich also read
    # "[cat:dog:0.5]" as markup and left it out.
    stdout = io.TextIOWrapper(
        io.BytesIO(), encoding="cp1252", errors="strict", write_through=True
    )
    monkeypatch.setattr(sys, "stdout", stdout)
    runtime = _load_script(methods={"compare_prompt"}, ordinal=str, suffix=_ui_suffix())

    runtime.AfterDetailerScript.compare_prompt(
        {"ADetailer prompt": "smile, 笑顔", "ADetailer negative prompt": "blurry"},
        SimpleNamespace(
            all_prompts=["smile, 笑顔, <lora:detail:1>"],
            all_negative_prompts=["blurry, [cat:dog:0.5], \U0001f600"],
        ),
    )

    out = stdout.buffer.getvalue().decode("ascii")
    assert "ad_prompt: 'smile, \\u7b11\\u9854, <lora:detail:1>'" in out
    assert "ad_negative_prompt: 'blurry, [cat:dog:0.5], \\U0001f600'" in out


@pytest.mark.parametrize("tab", [0, 1])
def test_a_standalone_run_prints_no_applied_prompt_line(tmp_path, capsys, tab):
    # From beta 3 the standalone pass carries the tab's "ADetailer ..."
    # parameters, and its inner pass, which ran as the 1st tab (n=0) until the
    # stable plus.8, compared their "ADetailer prompt" with the prompt used: a run from the
    # 1st tab printed "applied 1st ad_prompt: ...", while a run from the 2nd
    # tab, whose key is "ADetailer prompt 2nd", printed nothing. As in beta 2,
    # these runs print no such line; a generation still prints it.
    from adetailer.args import ADetailerArgs

    sfx = _ui_suffix()
    state = SimpleNamespace(
        interrupted=False, skipped=False, stopping_generation=False,
        job_count=0, assign_current_image=lambda _image: None,
    )
    image = Image.new("RGB", (64, 64), "white")
    result = Image.new("RGB", (64, 64), "red")
    runtime = _load_script(
        methods={
            "run_detailer_on_image", "read_params_txt", "write_params_txt",
            "_postprocess_image_inner", "compare_prompt", "extra_params",
        },
        paths=SimpleNamespace(data_path=str(tmp_path)),
        PARAMS_TXT="params.txt",
        shared=SimpleNamespace(
            sd_model=None, state=state, opts=SimpleNamespace(data={})
        ),
        state=state,
        opts=SimpleNamespace(samples_format="png"),
        all_samplers=[],
        images=None,
        AD_APPLY_SUBDIR="ADetailer-Inpaint",
        pause_total_tqdm=nullcontext,
        time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: SimpleNamespace(preview=image),
        ensure_pil_image=lambda im, _mode: im,
        process_images=lambda _p2: SimpleNamespace(
            images=[result], all_prompts=["detailed face, sharp eyes"],
            all_negative_prompts=["blurry"],
        ),
        NansException=type("NansException", (Exception,), {}),
        ordinal=sfx.__globals__["ordinal"],
        suffix=sfx,
        __version__="test",
        Image=Image,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    shells = []

    def get_i2i_p(p, _args, im):
        shells.append(p)
        return SimpleNamespace(
            init_images=[im], prompt="detailed face", negative_prompt="",
            close=lambda: None, denoising_strength=0.4, width=64, height=64,
        )

    script.get_i2i_p = get_i2i_p
    script.get_prompt = lambda *_args: (["detailed face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [Image.new("L", (64, 64), 255)]
    saved = []
    script.save_image = lambda *_args, **kwargs: saved.append(kwargs.get("suffix"))
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_prompt="detailed face",
        ad_negative_prompt="blurry, low quality",
    )

    _image, status = script.run_detailer_on_image(image, args, save=False, tab=tab)

    assert status == "✅ ADetailer pass complete."
    # The preview file names the tab the run was started from.
    assert saved == [f"-ad-preview-{tab + 1}"]
    # Premise: the pass carried the tab's prompts under the tab's own keys.
    params = shells[0].extra_generation_params
    assert params["ADetailer prompt" + sfx(tab)] == "detailed face"
    assert params["ADetailer negative prompt" + sfx(tab)] == "blurry, low quality"
    assert "applied" not in capsys.readouterr().out

    # A generation, here in its 2nd tab, prints it as before.
    generation = SimpleNamespace(extra_generation_params={
        "ADetailer prompt 2nd": "detailed face",
        "ADetailer negative prompt 2nd": "blurry, low quality",
    })
    assert script._postprocess_image_inner(
        generation, SimpleNamespace(image=image), args, n=1
    )
    out = capsys.readouterr().out
    assert "[-] ADetailer: applied 2nd ad_prompt: 'detailed face, sharp eyes'" in out
    assert "[-] ADetailer: applied 2nd ad_negative_prompt: 'blurry'" in out


@pytest.mark.parametrize("outcome", ["detailed", "nothing", "error", "no record"])
def test_standalone_run_leaves_no_params_txt_when_there_was_none(tmp_path, outcome):
    # Before the first generation there is no params.txt: the inner pass
    # created one, and the paste button then filled in its blank prompt,
    # 28 steps and random seed.
    params_txt = tmp_path / "params.txt"
    script = _standalone_runtime(tmp_path).AfterDetailerScript()

    def inner(_p, _pp, _args, n=0):
        if outcome != "no record":  # --no-prompt-history writes none
            params_txt.write_text("inner pass", encoding="utf-8")
        if outcome == "error":
            msg = "CUDA out of memory"
            raise RuntimeError(msg)
        return outcome != "nothing"

    script._postprocess_image_inner = inner

    image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )

    assert not params_txt.exists()
    assert ("failed" in status) == (outcome == "error")
    assert (image is None) == (outcome == "error")


@pytest.mark.parametrize("resets_size", [False, True])
@pytest.mark.parametrize("skip", [True, False])
def test_manual_mode_ticked_during_an_img2img_batch_keeps_detailing_its_files(
    skip, resets_size
):
    # The img2img Batch tab and Loopback reuse p and call process() for every
    # file: manual mode ticked after the first file switched ADetailer off for
    # the rest, and with Skip img2img they were saved as the one-step 128x128
    # throwaway pass (at the right size where the host puts it back per file).
    data = {"ad_manual_mode": False}
    script = _manual_mode_script(data)
    p = SimpleNamespace(
        init_images=None, width=1024, height=768, steps=30,
        sampler_name="DPM++ 2M", extra_generation_params={},
        batch_index=0, batch_size=1, seed=1, scripts=None,
    )
    for _file in range(3):
        if resets_size:
            p.width, p.height = 1024, 768
        p.init_images = [Image.new("RGB", (1024, 768))]
        script.process(p, True, skip, {})
        pp = SimpleNamespace(image=Image.new("RGB", (p.width, p.height)))
        script.postprocess_image(p, pp, True, skip, {})
        assert pp.image.size == (1024, 768)
        assert not getattr(p, "_ad_disabled", False)
        data["ad_manual_mode"] = True
    if skip:
        assert (p._ad_orig.steps, p._ad_orig.sampler_name) == (30, "DPM++ 2M")

    # Unchanged: the next job reads the setting again, before Skip img2img.
    job = SimpleNamespace(
        init_images=[Image.new("RGB", (1024, 768))], width=1024, height=768,
        steps=30, sampler_name="DPM++ 2M", extra_generation_params={},
    )
    script.process(job, True, skip, {})
    assert job._ad_disabled
    assert (job.width, job.height, job.steps) == (1024, 768, 30)


@pytest.mark.parametrize(
    ("hand_prompt", "hand_negative"),
    [("", ""), ("blue gloves", "blue nails"), ("[SKIP] [SEP] blue gloves", "")],
)
def test_an_xyz_prompt_search_replace_cell_pastes_back_every_tabs_prompts(
    hand_prompt, hand_negative
):
    # The Prompt S/R axis replaces the text in every tab's detailer prompt,
    # but only the 1st tab's replaced prompt was saved: pasted back, the
    # other tabs ran with the original text.
    from aaaaaa.p_method import get_i
    from adetailer.args import ADetailerArgs

    suffix = _ui_suffix()
    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS | {"process", "extra_params", "_record_xyz_prompt_sr"},
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        get_i=get_i,
        suffix=suffix,
        __version__="test",
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.set_skip_img2img = lambda *_args: None
    main = "a woman, blue eyes, blue dress"
    tabs = [
        {"ad_model": "face_yolov8n.pt", "ad_prompt_append": "masterpiece"},
        {
            "ad_model": "hand_yolov8n.pt", "ad_prompt": hand_prompt,
            "ad_negative_prompt": hand_negative, "ad_prompt_append": "detailed",
        },
        # Switched off: saves nothing, as before.
        {"ad_model": "None", "ad_prompt": "blue hat"},
    ]
    script.get_args = lambda *_args: [ADetailerArgs(**tab) for tab in tabs]

    def photo(**extra):
        return SimpleNamespace(
            iteration=0, batch_size=1, prompt=main, negative_prompt="",
            all_prompts=[main], all_negative_prompts=[""],
            extra_generation_params={}, **extra,
        )

    p = photo(_ad_xyz_prompt_sr=[SimpleNamespace(s="blue", r="green")])
    script.process(p, True, False, {})

    params = p.extra_generation_params
    for n, tab in enumerate(tabs[:2]):
        pasted = ADetailerArgs(
            **{
                **tab,
                "ad_prompt": params.get("ADetailer prompt" + suffix(n), ""),
                "ad_negative_prompt": params.get(
                    "ADetailer negative prompt" + suffix(n), ""
                ),
            }
        )
        generated = script.get_prompt(p, ADetailerArgs(**tab))
        assert "blue" not in " ".join(generated[0] + generated[1])
        assert script.get_prompt(photo(), pasted) == generated
    assert not [k for k in params if k.endswith(suffix(2))]


class _LoraStyleDatabase(_StyleDatabase):
    styles = {
        **_StyleDatabase.styles,
        "detail": ("<lora:detail_tweaker:1>, masterpiece", "<lora:blur:1>, lowres"),
    }


@pytest.mark.parametrize("nan_first", [False, True])
@pytest.mark.parametrize("strip", [True, False])
def test_strip_loras_also_strips_the_loras_of_the_selected_styles(strip, nan_first):
    # The host applies the selected styles to the detailer pass after
    # ADetailer's Strip LoRAs, so a style's <lora:...> reached every region.
    from adetailer.args import ADetailerArgs

    db = _LoraStyleDatabase()
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    image = Image.new("RGB", (8, 8), "white")
    mask = Image.new("L", (8, 8), 255)
    pred = SimpleNamespace(preview=image, bboxes=[], class_names=[])
    nans = type("NansException", (Exception,), {})
    sent = []

    def process_images(p2):
        # What the host generates with: the styles left on p2 applied.
        sent.append(
            (
                db.apply_styles_to_prompt(p2.prompt, p2.styles),
                db.apply_negative_styles_to_prompt(p2.negative_prompt, p2.styles),
            )
        )
        if nan_first and len(sent) == 1:
            raise nans("NaN in the first region")
        return SimpleNamespace(images=[image])

    runtime = _load_script(
        methods={"_postprocess_image_inner", "i2i_prompts_replace"},
        functions={"_strip_lora_tags"},
        assigns={"_LORA_TAG_RE"},
        state=state,
        shared=SimpleNamespace(state=state, prompt_styles=db),
        time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda im, _mode: im,
        process_images=process_images,
        NansException=nans,
        ordinal=str,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[image], prompt="", negative_prompt="", styles=["detail"],
        close=lambda: None, denoising_strength=0.4, width=512, height=512,
    )
    # A blank prompt resolves to the typed main prompt, its LoRA stripped.
    script.get_prompt = lambda *_args: (["a woman"], ["bad hands"])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [mask, mask]
    script.save_image = lambda *_args, **_kwargs: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    processed = script._postprocess_image_inner(
        SimpleNamespace(extra_generation_params={}),
        SimpleNamespace(image=image),
        ADetailerArgs(ad_model="face_yolov8n.pt", ad_strip_loras=strip),
    )

    assert processed is True
    if strip:
        expected = ("a woman, masterpiece", "bad hands, lowres")
    else:  # Unchanged: the host applies the styles, LoRAs included.
        expected = (
            "a woman, <lora:detail_tweaker:1>, masterpiece",
            "bad hands, <lora:blur:1>, lowres",
        )
    assert sent == [expected, expected]


@pytest.mark.parametrize("vae", ["sdxl_vae.safetensors", "Automatic"])
@pytest.mark.parametrize("forge", [True, False])
def test_a_separate_vae_on_forge_is_not_sent_as_sd_vae_before_the_list_is_saved(
    forge, vae
):
    # Forge writes its VAE / text-encoder list to opts.data only once a
    # module is picked at the top of the page. Until then ADetailer took the
    # host for AUTOMATIC1111 and sent the separate VAE as sd_vae, a bare name
    # Forge Neo fails to load.
    from adetailer.args import ADetailerArgs

    data = {"multiple_tqdm": True}
    defaults = {"CLIP_stop_at_last_layers": 1, "sd_vae": "Automatic"}
    if forge:
        defaults["forge_additional_modules"] = []
    runtime = _load_script(
        methods={"get_override_settings"},
        functions={"_is_forge_modules"},
        shared=SimpleNamespace(opts=SimpleNamespace(data=data)),
        opts=SimpleNamespace(data=data),
        _forge_wanted_modules=lambda _args: None,
    )
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_use_vae=True, ad_vae=vae)

    with _real_pause_total_tqdm(data, defaults)():
        override = runtime.AfterDetailerScript().get_override_settings(None, args)

    # Unchanged on AUTOMATIC1111, which has no such list.
    assert ("sd_vae" in override) is not forge
    assert data == {"multiple_tqdm": True}


def test_the_changelog_shows_the_backslash_escape_it_describes():
    # The beta 2 entry gave the raw character as its example of the escape
    # the console lines now write instead of it.
    changelog = _public_docs()["CHANGELOG.md"]
    beta2 = changelog.split("## v26.2.0+plus.8.beta.1", 1)[0]
    marker = "backslash escapes (for example `"
    line = next(text for text in beta2.splitlines() if marker in text)
    example = line.split(marker, 1)[1].split("`", 1)[0]
    assert example.isascii()
    assert example.startswith(chr(92) + "u")


def test_the_docs_say_what_a_folder_run_without_detector_reports():
    # The unreadable files before the first image that opens are not listed:
    # only "Pick a detector model first." is.
    docs = _public_docs()
    readme, changelog = docs["README.md"], docs["CHANGELOG.md"]
    assert "before it that cannot be opened are counted as unreadable" not in readme
    assert "cannot be opened before it are counted as unreadable" not in changelog
    assert "if no image in the folder can be opened" in readme


def test_the_readme_says_mediapipe_face_full_uses_the_short_range_model():
    # MediaPipe's tasks API has only the short-range face model, so
    # mediapipe_face_full gives the same result as mediapipe_face_short.
    readme = _public_docs()["README.md"]
    assert any(
        "`mediapipe_face_full`" in line and "short-range" in line
        for line in readme.splitlines()
    )


# Final debugging pass, round 8: generation pipeline, prompts and docs.


@pytest.mark.parametrize(
    ("only_masked", "registered", "saved", "forced"),
    [
        # "Overlay original for inpaint" unticked: the host returned only the
        # region's canvas, which replaced the picture and fed the next region.
        (True, True, {"overlay_inpaint": False}, True),
        # Unchanged: the option on or at its default, a whole-picture pass,
        # which comes back full size anyway, and a host without the option
        # (AUTOMATIC1111 before 1.8), which cannot set it, also when the
        # settings file keeps a value saved by a newer one.
        (True, True, {"overlay_inpaint": True}, False),
        (True, True, {}, False),
        (False, True, {"overlay_inpaint": False}, False),
        (True, False, {"overlay_inpaint": False}, False),
    ],
)
@pytest.mark.parametrize("with_scripts", [True, False])
def test_an_only_masked_pass_keeps_the_host_overlay_on(
    only_masked, registered, saved, forced, with_scripts
):
    from adetailer.args import ADetailerArgs

    data = dict(saved)
    labels = {"overlay_inpaint": object()} if registered else {}
    script = _i2i_script(
        methods={"get_override_settings"},
        functions={"_keep_host_overlay"},
        opts=SimpleNamespace(data=data, data_labels=labels),
        _is_forge_modules=lambda: False,
        _forge_wanted_modules=lambda _args: None,
    )
    host_step = lambda _p, _ppmo: None  # noqa: E731
    runner = SimpleNamespace(postprocess_maskoverlay=host_step)
    script.script_filter = lambda *_args: (runner if with_scripts else None, [])
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_inpaint_only_masked=only_masked)

    i2i = script.get_i2i_p(_txt2img_p(), args, Image.new("RGB", (512, 768)))

    # Setting the option for the pass left it on in the settings the WebUI
    # saved during the pass, and the host's opts.set stopped ADetailer with
    # frozen settings ("not possible to set 'overlay_inpaint'").
    assert "overlay_inpaint" not in i2i.override_settings
    assert data == saved
    # Instead the pass gets the host's overlay: through this pass's script
    # runner, or pasted back after the pass when it has none.
    wrapped = runner.postprocess_maskoverlay is not host_step
    assert wrapped is (forced and with_scripts)
    assert getattr(i2i, "_ad_paste_back", False) is (forced and not with_scripts)


@pytest.mark.parametrize(
    ("controlnet", "replaces", "with_scripts", "overlay_on"),
    [
        # Forge / Forge Neo / reForge: the ControlNet backend gives the pass a
        # fresh copy of the host's img2img runner.
        (True, True, True, False),
        (True, True, False, False),
        # Unchanged: AUTOMATIC1111's backend only changes the script args, no
        # ControlNet in the tab, the option on.
        (True, False, True, False),
        (False, True, True, False),
        (False, True, False, False),
        (True, True, True, True),
    ],
)
def test_the_overlay_step_is_on_the_runner_the_pass_uses(
    controlnet, replaces, with_scripts, overlay_on
):
    from adetailer.args import ADetailerArgs

    host_step = lambda _p, _ppmo: None  # noqa: E731
    first = SimpleNamespace(postprocess_maskoverlay=host_step)
    fresh = SimpleNamespace(postprocess_maskoverlay=host_step)

    class ControlNet:
        cn_available = True

        def update_scripts_args(self, p, **_kw):
            # controlnet_ext_forge: p.scripts = copy.copy(scripts.scripts_img2img)
            if replaces:
                p.scripts = fresh

    script = _i2i_script(
        methods={"get_override_settings", "update_controlnet_args"},
        functions={"_keep_host_overlay"},
        opts=SimpleNamespace(
            data={"overlay_inpaint": overlay_on},
            data_labels={"overlay_inpaint": object()},
        ),
        _is_forge_modules=lambda: False,
        _forge_wanted_modules=lambda _args: None,
    )
    script.controlnet_ext = ControlNet()
    script.script_filter = lambda *_args: (first if with_scripts else None, [])
    model = "control_v11p_sd15_inpaint [abc12345]" if controlnet else "None"
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt",
        ad_inpaint_only_masked=True,
        ad_controlnet_model=model,
    )

    i2i = script.get_i2i_p(_txt2img_p(), args, Image.new("RGB", (512, 768)))

    # With the option off the host returns the bare crop, which replaced the
    # whole picture: the runner the pass really uses needs the overlay step,
    # or the region is pasted back after the pass.
    runner = i2i.scripts
    wrapped = runner is not None and runner.postprocess_maskoverlay is not host_step
    pasted = getattr(i2i, "_ad_paste_back", False)
    if overlay_on:
        assert not wrapped
        assert not pasted
    else:
        assert wrapped or pasted
        assert pasted is (runner is None)
    # Only the pass's own copy is changed.
    if runner is not first:
        assert first.postprocess_maskoverlay is host_step


def test_the_overlay_step_adds_the_host_overlay_as_the_option_does():
    runtime = _load_script(functions={"_keep_host_overlay"})
    overlay, soft = object(), object()
    seen = []

    def host_step(p, ppmo):
        # The scripts run after the host chose the overlay: soft inpainting
        # puts its own.
        seen.append(ppmo.overlay_image)
        if getattr(p, "soft", False):
            ppmo.overlay_image = soft

    runner = SimpleNamespace(postprocess_maskoverlay=host_step)
    assert runtime._keep_host_overlay(runner) is True
    assert runtime._keep_host_overlay(None) is False
    assert runtime._keep_host_overlay(SimpleNamespace()) is False

    p = SimpleNamespace(overlay_images=[overlay])
    ppmo = SimpleNamespace(index=0, overlay_image=None)
    runner.postprocess_maskoverlay(p, ppmo)
    assert ppmo.overlay_image is overlay

    p.soft = True
    ppmo = SimpleNamespace(index=0, overlay_image=None)
    runner.postprocess_maskoverlay(p, ppmo)
    assert ppmo.overlay_image is soft
    assert seen == [overlay, overlay]

    # Unchanged: an overlay the host already chose, and a pass with none.
    chosen = object()
    ppmo = SimpleNamespace(index=0, overlay_image=chosen)
    runner.postprocess_maskoverlay(SimpleNamespace(overlay_images=[overlay]), ppmo)
    assert ppmo.overlay_image is chosen
    for q, index in ((SimpleNamespace(), 0), (SimpleNamespace(overlay_images=[overlay]), 1)):
        ppmo = SimpleNamespace(index=index, overlay_image=None)
        runner.postprocess_maskoverlay(q, ppmo)
        assert ppmo.overlay_image is None


def test_a_pass_without_scripts_pastes_the_region_back(monkeypatch):
    runtime = _load_script(functions={"_paste_region_back"})
    full = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    crop = Image.new("RGB", (32, 32), "red")
    crop.info["parameters"] = "face"
    calls = []

    def apply_overlay(image, paste_loc, overlay):
        calls.append((image, paste_loc, overlay))
        return Image.new("RGB", (overlay.width, overlay.height), "blue"), image

    processing = SimpleNamespace(apply_overlay=apply_overlay)
    monkeypatch.setitem(sys.modules, "modules.processing", processing)
    p2 = SimpleNamespace(overlay_images=[full], paste_to=(8, 8, 32, 32))

    pasted = runtime._paste_region_back(p2, crop)

    assert calls == [(crop, (8, 8, 32, 32), full)]
    assert pasted.size == (64, 64)
    assert pasted.info["parameters"] == "face"
    # As it came back without an overlay, or if the host step fails.
    assert runtime._paste_region_back(SimpleNamespace(), crop) is crop

    def broken(*_args):
        msg = "shape mismatch"
        raise ValueError(msg)

    monkeypatch.setattr(processing, "apply_overlay", broken)
    assert runtime._paste_region_back(p2, crop) is crop


def test_each_region_without_scripts_is_pasted_back_into_the_picture(monkeypatch):
    # "Run ADetailer on an image" has no script runner: with "Overlay
    # original for inpaint" off the host returned only the region's crop,
    # which then fed the next region and became the result.
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    image = Image.new("RGB", (1000, 1000), "white")
    mask = Image.new("L", (1000, 1000), 0)
    pred = SimpleNamespace(
        preview=image,
        bboxes=[[0, 0, 316, 316], [500, 500, 816, 816]],
        class_names=[],
    )
    inputs = []

    def process_images(p2):
        inputs.append(p2.init_images[0].size)
        return SimpleNamespace(images=[Image.new("RGB", (512, 512), "red")])

    def apply_overlay(region, _paste_loc, overlay):
        return Image.new("RGB", overlay.size, "blue"), region

    monkeypatch.setitem(
        sys.modules, "modules.processing", SimpleNamespace(apply_overlay=apply_overlay)
    )
    runtime = _load_script(
        methods={
            "_postprocess_image_inner", "fix_p2", "get_dynamic_denoise_strength",
            "get_optimal_crop_image_size", "get_seed", "get_each_tab_seed",
        },
        functions={"_paste_region_back"},
        state=state,
        shared=SimpleNamespace(
            state=state, opts=SimpleNamespace(data={}), sd_model=None
        ),
        opts=SimpleNamespace(
            data={
                "ad_dynamic_denoise_power": 0,
                "ad_match_inpaint_bbox_size": InpaintBBoxMatchMode.OFF.value,
            }
        ),
        time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda im, _mode: im,
        process_images=process_images,
        NansException=type("NansException", (Exception,), {}),
        ordinal=str,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[image], prompt="face", negative_prompt="",
        close=lambda: None, denoising_strength=0.4, width=512, height=512,
        _ad_paste_back=True, overlay_images=[image], paste_to=(0, 0, 316, 316),
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [mask, mask]
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None
    p = SimpleNamespace(
        extra_generation_params={}, seed=1, subseed=1, all_seeds=[1], all_subseeds=[1]
    )
    pp = SimpleNamespace(image=image)

    processed = script._postprocess_image_inner(
        p, pp, ADetailerArgs(ad_model="face_yolov8n.pt")
    )

    assert processed is True
    assert inputs == [(1000, 1000), (1000, 1000)]
    assert pp.image.size == (1000, 1000)


def test_region_after_a_nan_error_gets_its_own_color_correction():
    # With "Apply color correction to img2img results" the host builds the
    # correction from the region's crop only while p has none, and clears it
    # only after a pass that succeeds: after a NaN error the next region (a
    # hand, say) was matched to the colours of the failed region's crop.
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    nans = type("NansException", (Exception,), {})
    image = Image.new("RGB", (1000, 1000), "white")
    mask = Image.new("L", (1000, 1000), 0)
    pred = SimpleNamespace(
        preview=image,
        bboxes=[[0, 0, 316, 316], [500, 500, 816, 816]],
        class_names=[],
    )
    seen = []

    def process_images(p2):
        if p2.color_corrections is None:  # the host's init()
            p2.color_corrections = [f"region {len(seen) + 1}"]
        seen.append(p2.color_corrections[0])
        if len(seen) == 1:
            raise nans("NaN in the first region")
        p2.color_corrections = None  # after the host's batch loop
        return SimpleNamespace(images=[image])

    runtime = _load_script(
        methods={
            "_postprocess_image_inner", "fix_p2", "get_dynamic_denoise_strength",
            "get_optimal_crop_image_size", "get_seed", "get_each_tab_seed",
        },
        state=state,
        shared=SimpleNamespace(
            state=state, opts=SimpleNamespace(data={}), sd_model=None
        ),
        opts=SimpleNamespace(
            data={"ad_match_inpaint_bbox_size": InpaintBBoxMatchMode.OFF.value}
        ),
        time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda im, _mode: im,
        process_images=process_images,
        NansException=nans,
        ordinal=str,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[image], prompt="face", negative_prompt="",
        close=lambda: None, denoising_strength=0.4, width=512, height=512,
        color_corrections=None,
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [mask, mask]
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None
    p = SimpleNamespace(
        extra_generation_params={}, seed=1, subseed=1, all_seeds=[1], all_subseeds=[1]
    )

    processed = script._postprocess_image_inner(
        p, SimpleNamespace(image=image), ADetailerArgs(ad_model="face_yolov8n.pt")
    )

    assert processed is True
    assert seen == ["region 1", "region 2"]


@pytest.mark.parametrize("skip_img2img", [True, False])
def test_an_xyz_cell_switched_to_manual_mode_keeps_no_earlier_cells_parameters(
    skip_img2img,
):
    # Every X/Y/Z cell is a copy of p sharing its extra params. A cell that
    # finds manual mode ticked mid-grid returned before the cleanup: its image,
    # not detailed, was saved with the previous cell's ADetailer model and,
    # with Skip img2img, that cell's Steps, Sampler and Size.
    from adetailer.args import SkipImg2ImgOrig

    data = {"ad_manual_mode": False}
    runtime = _load_runtime(
        opts=SimpleNamespace(data=data),
        is_img2img_inpaint=lambda _p: False,
        SkipImg2ImgOrig=SkipImg2ImgOrig,
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.get_args = lambda p, *_args: [p._ad_cell_model]
    script.extra_params = lambda arg_list: {"ADetailer model": arg_list[0]}
    p = SimpleNamespace(
        init_images=[object()], steps=20, sampler_name="DPM++ 2M", width=832,
        height=1216, extra_generation_params={"Hires upscale": 2},
    )
    first = copy(p)
    first._ad_cell_model = "face_yolov8n.pt"
    script.process(first, True, skip_img2img, {})
    assert p.extra_generation_params["ADetailer model"] == "face_yolov8n.pt"
    assert ("Steps" in p.extra_generation_params) is skip_img2img

    data["ad_manual_mode"] = True  # ticked while the grid runs
    cell = copy(p)
    cell.steps = 40
    cell._ad_cell_model = "hand_yolov8n.pt"
    script.process(cell, True, skip_img2img, {})

    assert cell._ad_disabled
    assert (cell.steps, cell.width, cell.height) == (40, 832, 1216)
    # Other keys of the shared dict stay.
    assert cell.extra_generation_params == {"Hires upscale": 2}


def _host_flatten(img, bgcolor):
    """The WebUI's images.flatten (AUTOMATIC1111 and Forge Neo)."""
    if img.mode == "RGBA":
        background = Image.new("RGBA", img.size, bgcolor)
        background.paste(img, mask=img)
        img = background
    return img.convert("RGB")


@pytest.mark.parametrize(
    ("host", "corner"),
    [
        ({"images": SimpleNamespace(flatten=_host_flatten), "bg": "#ffffff"}, (255, 255, 255)),
        ({"images": SimpleNamespace(flatten=_host_flatten), "bg": "#808080"}, (128, 128, 128)),
        # A host without them: the alpha channel is dropped, as before.
        ({"images": SimpleNamespace(), "bg": "#ffffff"}, (0, 255, 0)),
        ({"images": SimpleNamespace(flatten=_host_flatten), "bg": None}, (0, 255, 0)),
    ],
)
def test_skip_img2img_fills_a_transparent_init_image_like_the_host(host, corner):
    # The host fills the transparent parts with its img2img background colour
    # (white on AUTOMATIC1111, grey on Forge Neo) only in a copy of its own;
    # with Skip img2img they came out in the colour stored under the alpha.
    from adetailer.common import ensure_pil_image

    opts = SimpleNamespace() if host["bg"] is None else SimpleNamespace(
        img2img_background_color=host["bg"]
    )
    get_init = _load_script(
        methods={"get_i2i_init_image"},
        is_skip_img2img=lambda p: getattr(p, "_ad_skip_img2img", False),
        images=host["images"],
        opts=opts,
    ).AfterDetailerScript.get_i2i_init_image
    cutout = Image.new("RGBA", (8, 8), (0, 255, 0, 0))
    cutout.paste((200, 30, 30, 255), (2, 2, 6, 6))
    p = SimpleNamespace(_ad_skip_img2img=True, init_images=[cutout])

    image = ensure_pil_image(get_init(p, SimpleNamespace(image="sample")), "RGB")

    assert image.getpixel((0, 0)) == corner
    assert image.getpixel((4, 4)) == (200, 30, 30)
    # The host reuses p.init_images for the next batches.
    assert p.init_images == [cutout]
    assert cutout.mode == "RGBA"
    # Unchanged: an image without transparency is the same object.
    rgb = Image.new("RGB", (8, 8), (10, 20, 30))
    assert get_init(SimpleNamespace(_ad_skip_img2img=True, init_images=[rgb]), None) is rgb


@pytest.mark.parametrize(
    ("host", "corner"),
    [
        ({"images": SimpleNamespace(flatten=_host_flatten), "bg": "#ffffff"}, (255, 255, 255)),
        ({"images": SimpleNamespace(flatten=_host_flatten), "bg": "#808080"}, (128, 128, 128)),
        # A host without them: the alpha channel is dropped, as before.
        ({"images": SimpleNamespace(), "bg": "#ffffff"}, (0, 255, 0)),
    ],
)
def test_standalone_run_fills_a_transparent_image_like_the_host(tmp_path, host, corner):
    # "Run ADetailer on an image" and folder runs dropped the alpha channel of
    # a cut-out: its transparent parts were detected and inpainted black, or in
    # the colour stored under them, instead of the img2img background colour.
    from adetailer.common import ensure_pil_image

    script = _load_script(
        methods={
            "run_detailer_on_image", "read_params_txt", "write_params_txt",
            "get_seed", "get_each_tab_seed",
        },
        paths=SimpleNamespace(data_path=str(tmp_path)),
        PARAMS_TXT="params.txt",
        shared=SimpleNamespace(
            sd_model=None,
            opts=SimpleNamespace(data={"ad_same_seed_for_each_tab": False}),
        ),
        state=SimpleNamespace(interrupted=False, skipped=False, stopping_generation=False),
        opts=SimpleNamespace(samples_format="png", img2img_background_color=host["bg"]),
        all_samplers=[],
        ensure_pil_image=ensure_pil_image,
        images=host["images"],
        AD_APPLY_SUBDIR="ADetailer-Inpaint",
        get_i=lambda _p: 0,
        pause_total_tqdm=nullcontext,
    ).AfterDetailerScript()
    seen = []

    def inner(_p, pp, _args, n=0):
        seen.append(pp.image)
        return False

    script._postprocess_image_inner = inner
    cutout = Image.new("RGBA", (64, 64), (0, 255, 0, 0))
    cutout.paste((200, 30, 30, 255), (16, 16, 48, 48))

    image, status = script.run_detailer_on_image(cutout, SimpleNamespace(), save=False)

    assert seen[0].mode == "RGB"
    assert seen[0].getpixel((0, 0)) == corner
    assert seen[0].getpixel((32, 32)) == (200, 30, 30)
    # Nothing detected: the image handed back is the filled one.
    assert status == "ℹ️ Nothing detected — image unchanged."
    assert image.getpixel((0, 0)) == corner
    # The input box gives an opaque image as RGBA: its pixels are unchanged,
    # and so are those of an RGB image.
    opaque = Image.new("RGB", (64, 64), (10, 20, 30))
    opaque.paste((250, 240, 5), (8, 8, 20, 20))
    for given in (opaque.convert("RGBA"), opaque):
        script.run_detailer_on_image(given, SimpleNamespace(), save=False)
        assert seen[-1].mode == "RGB"
        assert seen[-1].tobytes() == opaque.tobytes()


def _a1111_writer(image, geninfo, filename, extension):
    """AUTOMATIC1111's images.save_image_with_geninfo, without the EXIF: a
    JPEG and a WebP are written without the alpha channel."""
    image_format = Image.registered_extensions()[extension]
    if extension.lower() == ".png":
        from PIL import PngImagePlugin

        info = PngImagePlugin.PngInfo()
        info.add_text("parameters", str(geninfo))
        image.save(filename, format=image_format, pnginfo=info)
    elif extension.lower() in (".jpg", ".jpeg", ".webp"):
        if image.mode == "RGBA":
            image = image.convert("RGB")
        image.save(filename, format=image_format, quality=95)
    else:
        image.save(filename, format=image_format)


def _neo_writer(image, geninfo, filename, extension):
    """Forge Neo's: only a JPEG is written without the alpha channel."""
    if extension.lower() == ".webp":
        image.save(filename, format="WEBP", lossless=True)
    else:
        _a1111_writer(image, geninfo, filename, extension)


# A cut-out: transparent all around, half see-through at the top left, and
# opaque in the middle, where the pass draws.
def _cut_out(mode):
    if mode == "P":
        picture = Image.new("P", (64, 64), 0)
        picture.putpalette([0, 255, 0, 200, 30, 30] + [0] * 762)
        picture.paste(1, (8, 8, 56, 56))
        picture.info["transparency"] = 0
        return picture
    alpha = Image.new("L", (64, 64), 0)
    alpha.paste(255, (8, 8, 56, 56))
    alpha.paste(128, (8, 8, 16, 16))
    if mode == "LA":
        return Image.merge("LA", (Image.new("L", (64, 64), 90), alpha))
    picture = Image.new("RGB", (64, 64), (0, 255, 0))
    picture.paste((200, 30, 30), (8, 8, 56, 56))
    return Image.merge("RGBA", (*picture.split(), alpha))


_PASS_PARAMETERS = (
    "a person\nSteps: 28, Sampler: Euler a, CFG scale: 7.0, Seed: 5, "
    "Size: 64x64, ADetailer model: face_yolov8n.pt"
)
# What the status of a run whose result has those parameters says it used.
_PASS_USED = " Used: 28 steps, CFG scale 7, Euler a."


def _keep_transparency_runtime(
    tmp_path, *, on, fmt="png", writer=_a1111_writer, size=None, from_image=False
):
    """A standalone run whose inner pass, like the WebUI's, gives a new RGB
    picture with its parameters and a blue square where it drew; the save
    to the ADetailer-Inpaint folder writes a file with `writer`."""
    from adetailer.common import ensure_pil_image

    files, passes = [], []

    def save_image(image, path, _basename, extension, p=None, info=None):
        Path(path).mkdir(parents=True, exist_ok=True)
        name = Path(path, f"{len(files):05}.{extension}")
        writer(image, info, str(name), f".{extension}")
        files.append(name)

    data = {} if on is None else {"ad_apply_keep_transparency": on}
    if from_image:
        data["ad_apply_prompt_from_image"] = True
    script = _load_script(
        methods={
            "run_detailer_on_image", "read_params_txt", "write_params_txt",
            "get_seed", "get_each_tab_seed",
        },
        paths=SimpleNamespace(data_path=str(tmp_path)),
        PARAMS_TXT="params.txt",
        shared=SimpleNamespace(
            sd_model=None,
            opts=SimpleNamespace(data={"ad_same_seed_for_each_tab": False}),
        ),
        state=SimpleNamespace(interrupted=False, skipped=False, stopping_generation=False),
        opts=SimpleNamespace(
            samples_format=fmt, img2img_background_color="#ffffff",
            outdir_samples=str(tmp_path / "out"), enable_pnginfo=True, data=data,
        ),
        all_samplers=[],
        ensure_pil_image=ensure_pil_image,
        images=SimpleNamespace(
            flatten=_host_flatten, save_image=save_image,
            save_image_with_geninfo=writer, read_info_from_image=_webui_info_reader,
        ),
        AD_APPLY_SUBDIR="ADetailer-Inpaint",
        get_i=lambda _p: 0,
        pause_total_tqdm=nullcontext,
    ).AfterDetailerScript()
    script._standalone_infotext_p = lambda p: p

    def inner(_p, pp, _args, n=0):
        passes.append(pp.image)
        result = pp.image.copy().resize(size or pp.image.size)
        result.paste((0, 0, 255), (24, 24, 40, 40))
        result.info = {
            "parameters": _REGION_PARAMETERS if from_image else _PASS_PARAMETERS
        }
        pp.image = result
        return True

    script._postprocess_image_inner = inner
    return script, files, passes


def _alpha(picture):
    return picture.convert("RGBA").getchannel("A").tobytes()


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_keep_transparency_option_puts_the_pictures_alpha_on_the_result(
    tmp_path, capsys, mode
):
    # A cut-out run through "Run ADetailer on an image" came out filled with
    # the img2img background colour. With the option on, the result and the
    # PNG saved to the ADetailer-Inpaint folder have the picture's alpha
    # channel back; the pass still worked on the filled picture.
    script, files, passes = _keep_transparency_runtime(tmp_path, on=True)
    cut_out = _cut_out(mode)

    result, status = script.run_detailer_on_image(
        cut_out, SimpleNamespace(), save=True
    )

    assert passes[0].mode == "RGB"
    assert passes[0].getpixel((0, 0)) == (255, 255, 255)
    assert result.mode == "RGBA"
    assert _alpha(result) == _alpha(cut_out)
    assert result.getpixel((30, 30)) == (0, 0, 255, 255)
    # The parameters the pass gave the result stay as they were.
    assert result.info["parameters"] == _PASS_PARAMETERS
    assert status == (
        "✅ ADetailer pass complete." + _PASS_USED + " Saved to the 'ADetailer-Inpaint' folder."
    )
    (saved,) = files
    with Image.open(saved) as file:
        assert file.mode == "RGBA"
        assert _alpha(file) == _alpha(cut_out)
        assert file.info["parameters"] == _PASS_PARAMETERS
    assert "transparency" not in capsys.readouterr().err


@pytest.mark.parametrize("on", [None, False])
def test_keep_transparency_option_off_gives_the_filled_result_as_before(tmp_path, on):
    script, files, _passes = _keep_transparency_runtime(tmp_path, on=on)

    result, status = script.run_detailer_on_image(
        _cut_out("RGBA"), SimpleNamespace(), save=True
    )

    assert result.mode == "RGB"
    assert result.getpixel((0, 0)) == (255, 255, 255)
    assert status == (
        "✅ ADetailer pass complete." + _PASS_USED + " Saved to the 'ADetailer-Inpaint' folder."
    )
    with Image.open(files[0]) as file:
        assert file.mode == "RGB"


def test_keep_transparency_option_leaves_a_picture_without_transparency_as_before(
    tmp_path,
):
    # An RGB picture, and an opaque one as the input box gives it (RGBA):
    # the same result as with the option off.
    opaque = Image.new("RGB", (64, 64), (10, 20, 30))
    opaque.paste((250, 240, 5), (8, 8, 20, 20))
    results = []
    for on in (False, True):
        for given in (opaque, opaque.convert("RGBA")):
            script, files, _passes = _keep_transparency_runtime(
                tmp_path / f"{on}{given.mode}", on=on
            )
            result, status = script.run_detailer_on_image(
                given, SimpleNamespace(), save=True
            )
            with Image.open(files[0]) as file:
                results.append((result.mode, result.tobytes(), status, file.mode))
    assert results[0][0] == "RGB"
    assert results.count(results[0]) == 4


@pytest.mark.parametrize(
    ("fmt", "writer", "kept"),
    [
        ("jpg", _a1111_writer, False),
        ("jpg", _neo_writer, False),
        ("webp", _a1111_writer, False),
        ("webp", _neo_writer, True),
        ("png", _neo_writer, True),
    ],
)
def test_keep_transparency_option_says_when_the_file_format_has_none(
    tmp_path, capsys, fmt, writer, kept
):
    # The WebUI's file format is not changed: in a JPEG (and a WebP on
    # AUTOMATIC1111) the saved file has no transparency, and the answer and
    # the console say so. The result shown keeps it.
    script, files, _passes = _keep_transparency_runtime(
        tmp_path, on=True, fmt=fmt, writer=writer
    )

    result, status = script.run_detailer_on_image(
        _cut_out("RGBA"), SimpleNamespace(), save=True
    )

    assert result.mode == "RGBA"
    note = (
        " The saved file has no transparency: the WebUI writes "
        f"'{fmt}' files without it."
    )
    err = capsys.readouterr().err
    with Image.open(files[0]) as file:
        assert (file.mode == "RGBA") is kept
    if kept:
        assert status.endswith("folder.")
        assert "transparency" not in err
    else:
        assert status.endswith("folder." + note)
        assert err.count("saved without its transparency") == 1
        # Within a folder the folder says it once, with the count.
        script._ad_folder_run = True
        _result, status = script.run_detailer_on_image(
            _cut_out("RGBA"), SimpleNamespace(), save=True
        )
        assert status.endswith(note)
        assert "transparency" not in capsys.readouterr().err


def test_keep_transparency_option_stretches_the_alpha_to_a_smaller_result(tmp_path):
    # "Inpaint only masked" off: the whole picture is inpainted at a capped
    # size, which the pass stretched the picture to.
    script, _files, _passes = _keep_transparency_runtime(
        tmp_path, on=True, size=(32, 32)
    )

    result, status = script.run_detailer_on_image(
        _cut_out("RGBA"), SimpleNamespace(), save=False
    )

    assert status == "✅ ADetailer pass complete." + _PASS_USED
    assert (result.mode, result.size) == ("RGBA", (32, 32))
    assert result.getpixel((0, 0))[3] == 0
    assert result.getpixel((16, 16))[3] == 255


def test_keep_transparency_option_gives_an_unchanged_picture_its_transparency(
    tmp_path,
):
    script, _files, _passes = _keep_transparency_runtime(tmp_path, on=True)
    script._postprocess_image_inner = lambda *_args, **_kwargs: False
    cut_out = _cut_out("RGBA")

    image, status = script.run_detailer_on_image(cut_out, SimpleNamespace(), save=True)

    assert status == "ℹ️ Nothing detected — image unchanged."
    assert image.mode == "RGBA"
    assert _alpha(image) == _alpha(cut_out)


def _see_through_cut_out():
    """A cut-out with see-through pixels, as most real ones have: a soft
    edge (200, 30, 30, alpha 100) at the bottom and a soft shadow (0, 0, 0,
    alpha 128) on the right, far from where the pass draws."""
    picture = _cut_out("RGBA")
    picture.paste((200, 30, 30, 100), (8, 48, 56, 56))
    picture.paste((0, 0, 0, 128), (56, 8, 60, 56))
    return picture


def _visible_pixels(picture, skip=(24, 24, 40, 40)):
    """Every pixel that shows (alpha above 0), outside the square the pass
    drew on."""
    picture = picture.convert("RGBA")
    return [
        (x, y, picture.getpixel((x, y)))
        for y in range(picture.height)
        for x in range(picture.width)
        if picture.getpixel((x, y))[3] > 0
        and not (skip[0] <= x < skip[2] and skip[1] <= y < skip[3])
    ]


@pytest.mark.parametrize("detected", [False, True])
def test_keep_transparency_option_keeps_the_colour_of_see_through_pixels(
    tmp_path, detected
):
    # The pass works on the picture filled with the img2img background
    # colour, which mixes it into every see-through pixel; only the alpha
    # channel went back on the result, so soft edges and shadows came out
    # lighter (a light halo on a dark background), also when nothing was
    # detected and the status said "image unchanged". The pixels the pass
    # did not draw on now get the picture's own colours back, also in the
    # PNG saved to the ADetailer-Inpaint folder.
    script, files, _passes = _keep_transparency_runtime(tmp_path, on=True)
    if not detected:
        script._postprocess_image_inner = lambda *_args, **_kwargs: False
    cut_out = _see_through_cut_out()

    result, status = script.run_detailer_on_image(cut_out, SimpleNamespace(), save=True)

    assert result.mode == "RGBA"
    assert result.getpixel((30, 50)) == (200, 30, 30, 100)
    assert result.getpixel((57, 30)) == (0, 0, 0, 128)
    assert _visible_pixels(result) == _visible_pixels(cut_out)
    if detected:
        assert result.getpixel((30, 30)) == (0, 0, 255, 255)
        (saved,) = files
        with Image.open(saved) as file:
            assert _visible_pixels(file) == _visible_pixels(cut_out)
    else:
        assert status == "ℹ️ Nothing detected — image unchanged."
        # The whole picture, as it shows, is the one given.
        assert _visible_pixels(result, skip=(0, 0, 0, 0)) == _visible_pixels(
            cut_out, skip=(0, 0, 0, 0)
        )
    # Where the picture is fully transparent the filled colour stays under the
    # alpha, as before.
    assert result.getpixel((0, 0)) == (255, 255, 255, 0)


def test_keep_transparency_option_saved_without_it_keeps_the_filled_picture(tmp_path):
    # A file format without transparency (JPEG) drops the alpha channel of
    # the result: the saved file shows the picture filled, as with the option
    # off, and see-through pixels keep the colour mixed with the background.
    script, files, _passes = _keep_transparency_runtime(tmp_path, on=True, fmt="jpg")
    cut_out = _see_through_cut_out()

    result, status = script.run_detailer_on_image(cut_out, SimpleNamespace(), save=True)

    expected = _host_flatten(cut_out, "#ffffff")
    expected.paste((0, 0, 255), (24, 24, 40, 40))
    assert result.mode == "RGBA"
    assert _alpha(result) == _alpha(cut_out)
    assert result.convert("RGB").tobytes() == expected.tobytes()
    assert status.endswith("'jpg' files without it.")


def test_with_transparency_takes_the_background_out_of_drawn_see_through_pixels():
    # A see-through pixel the pass drew on was drawn on the filled picture:
    # the background colour mixed in is taken out, so the result shown on
    # that background looks as the pass drew it. Without the background (a
    # WebUI that could not fill the picture) only the alpha goes back.
    namespace = {"Image": Image}
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    (node,) = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_with_transparency"
    ]
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(_SCRIPT_PATH), "exec"), namespace)
    with_transparency = namespace["_with_transparency"]
    source = Image.new("RGBA", (4, 4), (200, 30, 30, 100))
    filled = _host_flatten(source, "#808080")
    drawn = filled.copy()
    drawn.putpixel((1, 1), (150, 110, 110))
    alpha = source.getchannel("A")

    result = with_transparency(drawn, alpha, source, filled, "#808080")

    assert result.getpixel((0, 0)) == (200, 30, 30, 100)
    red, green, blue, a = result.getpixel((1, 1))
    assert a == 100
    shown = _host_flatten(result, "#808080").getpixel((1, 1))
    assert all(abs(c - d) <= 1 for c, d in zip(shown, (150, 110, 110)))
    # A result of another size: the colour is taken out pixel by pixel.
    small = with_transparency(filled.resize((2, 2)), alpha, source, filled, "#808080")
    assert all(abs(c - d) <= 2 for c, d in zip(small.getpixel((0, 0)), (200, 30, 30, 100)))
    # Without the background colour: as before.
    plain = with_transparency(filled, alpha)
    assert plain.getpixel((0, 0)) == (*filled.getpixel((0, 0)), 100)


@pytest.mark.parametrize("on", [False, True])
def test_keep_transparency_option_keeps_the_parameters_of_the_prompt_option(
    tmp_path, on
):
    # With "...uses the prompt saved in the image" on too, the result and its
    # saved file record the picture's own prompts and the pass's parameters
    # line, with the transparency or without it.
    from PIL import PngImagePlugin

    script, files, passes = _keep_transparency_runtime(
        tmp_path, on=on, from_image=True
    )
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", _SAVED_PARAMETERS)
    buffer = io.BytesIO()
    _cut_out("RGBA").save(buffer, "PNG", pnginfo=info)
    cut_out = Image.open(io.BytesIO(buffer.getvalue()))

    result, status = script.run_detailer_on_image(cut_out, SimpleNamespace(), save=True)

    assert status.startswith("✅ ADetailer pass complete.")
    expected = (
        "a woman in a garden, smile\ndetailed eyes\n"
        "Negative prompt: blurry, lowres\n" + _REGION_PARAMETERS_LINE
    )
    assert result.mode == ("RGBA" if on else "RGB")
    assert result.info["parameters"] == expected
    with Image.open(files[0]) as file:
        assert file.info["parameters"] == expected
        assert file.mode == result.mode


def test_keep_transparency_option_is_a_settings_option_off_by_default():
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    option = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "add_option"
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "ad_apply_keep_transparency"
    )
    info_call = option.args[1]
    assert info_call.func.attr == "info"
    info = ast.literal_eval(info_call.args[0])
    keywords = {k.arg: k.value for k in info_call.func.value.keywords}
    assert ast.literal_eval(keywords["default"]) is False
    label = ast.literal_eval(keywords["label"])
    assert label == (
        "Run ADetailer on an image and Skip img2img keep the transparency of "
        "the picture"
    )
    assert "JPEG" in info
    # AUTOMATIC1111 writes a WebP without its transparency (see
    # _host_format_keeps_transparency): the help line names it too. Not the
    # folder: with Skip img2img the file goes to the img2img one.
    assert "AUTOMATIC1111 also saves WebP without it. Off =" in info
    assert "ADetailer-Inpaint" not in info
    # It says that the option also holds for Skip img2img, and the limit of
    # the Batch tab on Forge Neo: there the WebUI resizes a file whose sides
    # are not multiples of its Resolution Step and makes it RGB before
    # ADetailer sees it (modules/img2img.py process_batch, images.resize_image).
    limit = (
        "on Forge Neo, a Batch tab file whose sides are not multiples of the "
        "WebUI's Resolution Step setting"
    )
    assert (
        "The same in the img2img tab with ADetailer's Skip img2img ticked, "
        f"also in its Batch tab; {limit} (64 by default) is resized by the "
        "WebUI first and comes out without its transparency. ADetailer still "
        "works" in info
    )
    assert "also in its Batch tab." not in info  # not promised without the limit
    assert not any(mark in info for mark in ("**", "`", "]("))
    # The Guide names the option by its label and says the same.
    guide = (_SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    line = next(x for x in guide.splitlines() if x.startswith("- Keep the transparency"))
    assert f"Settings → ADetailer → {label}:" in line
    assert (
        f"in img2img with Skip img2img ticked (also in its Batch tab; {limit}, "
        "64 by default, is resized by the WebUI first and comes out without its "
        "transparency). The saved file" in line
    )
    assert "(also in its Batch tab)" not in line
    assert not any(mark in line for mark in ("**", "`", "]("))


def _skip_img2img_transparency_job(
    *, on, fmt="png", writer=_a1111_writer, size=None, inpaint=False
):
    """An img2img job with ADetailer's hooks, as the WebUI calls them for
    each image: process(), postprocess_image() on its own sample, then
    postprocess_image_after_composite() on the image it is about to save.
    The inner pass, like the WebUI's, gives a new RGB picture with a blue
    square where it drew. `run(p, skip)` returns what postprocess_image left
    and what the WebUI saves."""
    from aaaaaa.p_method import is_skip_img2img, need_call_postprocess, need_call_process
    from adetailer.args import SkipImg2ImgOrig
    from adetailer.common import ensure_pil_image

    data = {"ad_manual_mode": False}
    if on is not None:
        data["ad_apply_keep_transparency"] = on
    script = _load_script(
        methods={
            "process", "set_skip_img2img", "postprocess_image",
            "get_i2i_init_image", "postprocess_image_after_composite",
        },
        opts=SimpleNamespace(
            data=data, samples_format=fmt, img2img_background_color="#ffffff"
        ),
        images=SimpleNamespace(flatten=_host_flatten, save_image_with_geninfo=writer),
        is_img2img_inpaint=lambda _p: inpaint,
        is_all_black=lambda _mask: False,
        SkipImg2ImgOrig=SkipImg2ImgOrig,
        is_skip_img2img=is_skip_img2img,
        ensure_pil_image=ensure_pil_image,
        copy=copy,
        _verbose_gen_header=lambda *_args: None,
        need_call_postprocess=need_call_postprocess,
        need_call_process=need_call_process,
        Processed=lambda *_args: "dummy",
        preserve_prompts=lambda _p: nullcontext(),
        CNHijackRestore=nullcontext,
        pause_total_tqdm=nullcontext,
        cn_allow_script_control=nullcontext,
        _should_skip_for_hires_only=lambda _p, _args: False,
    ).AfterDetailerScript()
    tab = SimpleNamespace(need_skip=lambda: False)
    script.is_ad_enabled = lambda *_args: True
    script.get_args = lambda *_args: [tab]
    script.extra_params = lambda _args: {}
    script.read_params_txt = lambda: ""
    script.write_params_txt = lambda _content: None
    script._will_run_sequential = lambda _args: False
    script.save_image = lambda *_args, **_kwargs: None
    script.get_image_mask = lambda _p: "mask"
    passes = []

    def inner(_p, pp, _args, n=0):
        passes.append(pp.image)
        result = pp.image.copy().resize(size or pp.image.size)
        result.paste((0, 0, 255), (24, 24, 40, 40))
        pp.image = result
        return True

    script._postprocess_image_inner = inner

    def run(p, skip=True):
        script.process(p, True, skip, {})
        pp = SimpleNamespace(image=Image.new("RGB", (128, 128), (9, 9, 9)))
        script.postprocess_image(p, pp, True, skip, {})
        after = SimpleNamespace(image=pp.image)
        script.postprocess_image_after_composite(p, after, True, skip, {})
        return pp.image, after.image

    run.script = script
    return run, passes


def _img2img_p(*init_images, saved=True):
    """The WebUI's img2img job, with its notes under the results."""
    p = SimpleNamespace(
        init_images=list(init_images), width=64, height=64, steps=30,
        sampler_name="DPM++ 2M", extra_generation_params={},
        batch_index=0, batch_size=1, seed=1, scripts=None, comments={},
        save_samples=lambda: saved,
    )
    p.comment = lambda text: p.comments.__setitem__(text, 1)
    return p


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_keep_transparency_option_holds_for_skip_img2img(tmp_path, capsys, mode):
    # A cut-out detailed in img2img with Skip img2img came out filled with the
    # img2img background colour. With the option on, the image the WebUI
    # saves gets the init image's alpha channel back; the pass, and the
    # WebUI's own steps after ADetailer (colour correction), still get the
    # filled RGB picture.
    cut_out = _cut_out(mode)
    run, passes = _skip_img2img_transparency_job(on=True)
    p = _img2img_p(cut_out)

    detailed, saved = run(p)

    assert passes[0].mode == "RGB"
    assert passes[0].getpixel((0, 0)) == (255, 255, 255)
    assert detailed.mode == "RGB"
    assert (saved.mode, saved.size) == ("RGBA", (64, 64))
    assert _alpha(saved) == _alpha(cut_out)
    assert saved.getpixel((32, 32)) == (0, 0, 255, 255)
    # Under the alpha, the filled result where the picture is transparent or
    # opaque, and the picture's own colours where it is see-through (the
    # filled result had the background colour mixed in there).
    see_through = cut_out.convert("RGBA").getchannel("A").point(
        lambda v: 255 if 0 < v < 255 else 0
    )
    expected = detailed.copy()
    expected.paste(cut_out.convert("RGB"), mask=see_through)
    assert saved.convert("RGB").tobytes() == expected.tobytes()
    # The WebUI reuses the init image for the next batches.
    assert p.init_images == [cut_out]
    assert cut_out.mode == mode
    name = tmp_path / "saved.png"
    _a1111_writer(saved, "", str(name), ".png")
    with Image.open(name) as file:
        assert _alpha(file) == _alpha(cut_out)
    assert "transparency" not in capsys.readouterr().err
    assert p.comments == {}


@pytest.mark.parametrize(
    ("fmt", "saved_files", "own_colours"),
    [
        ("png", True, True),
        ("png", False, True),
        ("jpg", False, False),
        ("jpg", True, False),
    ],
)
def test_keep_transparency_option_keeps_see_through_colours_with_skip_img2img(
    fmt, saved_files, own_colours
):
    # With Skip img2img the see-through pixels (soft edges, shadows) came out
    # with the img2img background colour mixed in. They get the picture's own
    # colours back, unless the WebUI's file format has no transparency (JPEG):
    # the saved file, the API's answer and the gallery's Save button show the
    # picture filled, as with the option off, also when the job saves
    # nothing, so the colours under the alpha stay filled.
    cut_out = _see_through_cut_out()
    run, _passes = _skip_img2img_transparency_job(on=True, fmt=fmt)
    p = _img2img_p(cut_out, saved=saved_files)

    detailed, saved = run(p)

    assert saved.mode == "RGBA"
    assert _alpha(saved) == _alpha(cut_out)
    assert saved.getpixel((32, 32)) == (0, 0, 255, 255)
    if own_colours:
        assert saved.getpixel((57, 30)) == (0, 0, 0, 128)
        assert _visible_pixels(saved) == _visible_pixels(cut_out)
    else:
        assert saved.convert("RGB").tobytes() == detailed.tobytes()
    assert not getattr(p, "_ad_skip_fill", None)


@pytest.mark.parametrize(
    ("fmt", "writer", "lossy"),
    [
        ("jpg", _a1111_writer, True),
        ("webp", _a1111_writer, True),
        ("jpg", _neo_writer, True),
        ("webp", _neo_writer, False),
        ("png", _a1111_writer, False),
    ],
)
def test_keep_transparency_option_skip_img2img_unsaved_result_without_alpha_is_as_option_off(
    capsys, fmt, writer, lossy
):
    # The job saves nothing (an API request with save_images off, the
    # default; "Always save all generated images" off), but the WebUI still
    # writes the result in its file format: the API's answer
    # (encode_pil_to_base64) and the gallery's Save button drop the alpha
    # with convert("RGB") in a JPEG (and a WebP on AUTOMATIC1111). There a
    # soft shadow (0, 0, 0, alpha 128) came out as a black patch and a soft
    # edge as a hard one: the result shows the picture filled, as with the
    # option off. A format with transparency keeps the picture's colours.
    cut_out = _see_through_cut_out()
    off_run, _passes = _skip_img2img_transparency_job(on=False, fmt=fmt, writer=writer)
    _detailed, off = off_run(_img2img_p(cut_out, saved=False))
    run, _passes = _skip_img2img_transparency_job(on=True, fmt=fmt, writer=writer)
    p = _img2img_p(cut_out, saved=False)

    _detailed, kept = run(p)

    assert kept.mode == "RGBA"
    assert _alpha(kept) == _alpha(cut_out)
    # What the API's encoder and the Save button do in such a format.
    flat = kept.convert("RGB")
    if lossy:
        assert flat.tobytes() == off.convert("RGB").tobytes()
        assert flat.getpixel((57, 30)) == off.getpixel((57, 30)) != (0, 0, 0)
        assert flat.getpixel((30, 50)) == off.getpixel((30, 50)) != (200, 30, 30)
    else:
        assert kept.getpixel((57, 30)) == (0, 0, 0, 128)
        assert _visible_pixels(kept) == _visible_pixels(cut_out)
    # Nothing is saved: no note.
    assert "transparency" not in capsys.readouterr().err
    assert p.comments == {}


@pytest.mark.parametrize("on", [None, False])
def test_keep_transparency_option_off_leaves_skip_img2img_as_before(on):
    # Off (the default): the image the WebUI saves is the very one the pass
    # gave, filled, and nothing is kept on the job.
    cut_out = _cut_out("RGBA")
    run, _passes = _skip_img2img_transparency_job(on=on)
    p = _img2img_p(cut_out)

    detailed, saved = run(p)

    assert saved is detailed
    assert saved.mode == "RGB"
    expected = _host_flatten(cut_out, "#ffffff")
    expected.paste((0, 0, 255), (24, 24, 40, 40))
    assert saved.tobytes() == expected.tobytes()
    assert not hasattr(p, "_ad_skip_alpha")
    assert p.comments == {}


def test_keep_transparency_option_needs_skip_img2img_in_img2img():
    # A normal img2img job (Skip img2img not ticked) is not touched: the
    # WebUI made its image from the filled picture, which has no alpha.
    run, passes = _skip_img2img_transparency_job(on=True)
    p = _img2img_p(_cut_out("RGBA"))

    detailed, saved = run(p, skip=False)

    assert passes[0].size == (128, 128)
    assert saved is detailed
    assert saved.mode == "RGB"
    assert not hasattr(p, "_ad_skip_alpha")


def test_keep_transparency_option_is_not_for_skip_img2img_with_inpaint(capsys):
    # In the inpaint tabs Skip img2img switches ADetailer off for the job
    # (the WebUI's own inpaint runs): there is nothing to put back.
    run, passes = _skip_img2img_transparency_job(on=True, inpaint=True)
    p = _img2img_p(_cut_out("RGBA"))
    p.image_mask = "mask"

    detailed, saved = run(p)

    assert "skip img2img is not supported" in capsys.readouterr().out
    assert passes == []
    assert saved is detailed
    assert (saved.mode, saved.size) == ("RGB", (128, 128))
    assert not hasattr(p, "_ad_skip_alpha")


def test_keep_transparency_option_leaves_an_opaque_skip_img2img_image_rgb():
    # The img2img box gives every picture as RGBA: one without transparent
    # parts, and an RGB one, stay RGB.
    opaque = Image.new("RGB", (64, 64), (10, 20, 30))
    for given in (opaque.convert("RGBA"), opaque):
        run, _passes = _skip_img2img_transparency_job(on=True)
        p = _img2img_p(given)

        detailed, saved = run(p)

        assert saved is detailed
        assert saved.mode == "RGB"
        assert p._ad_skip_alpha is None


@pytest.mark.parametrize(
    ("fmt", "writer", "kept"),
    [
        ("jpg", _a1111_writer, False),
        ("webp", _a1111_writer, False),
        ("webp", _neo_writer, True),
        ("png", _a1111_writer, True),
    ],
)
def test_keep_transparency_option_says_when_skip_img2img_saves_without_it(
    tmp_path, capsys, fmt, writer, kept
):
    # The WebUI's file format is not changed: in a JPEG (and a WebP on
    # AUTOMATIC1111) the saved file has no transparency. The console and the
    # WebUI's notes under the results say so once for the job (the img2img
    # Batch tab runs every file on the same job).
    run, _passes = _skip_img2img_transparency_job(on=True, fmt=fmt, writer=writer)
    p = _img2img_p(_cut_out("RGBA"))

    for n in range(2):
        _detailed, saved = run(p)
        # The image shown in the results keeps it.
        assert saved.mode == "RGBA"
        name = tmp_path / f"{n}.{fmt}"
        writer(saved, "", str(name), f".{fmt}")
        with Image.open(name) as file:
            assert (file.mode == "RGBA") is kept

    err = capsys.readouterr().err
    note = (
        "ADetailer: the Skip img2img result is saved without its transparency: "
        f"the WebUI writes '{fmt}' files without it."
    )
    if kept:
        assert "transparency" not in err
        assert p.comments == {}
    else:
        assert err.count(f"[-] {note}\n") == 1
        assert err.count("transparency") == 1
        assert p.comments == {note: 1}


def test_keep_transparency_option_has_no_note_when_skip_img2img_saves_nothing(capsys):
    # "Always save all generated images" off: no file, no note.
    run, _passes = _skip_img2img_transparency_job(on=True, fmt="jpg")
    p = _img2img_p(_cut_out("RGBA"), saved=False)

    _detailed, saved = run(p)

    assert saved.mode == "RGBA"
    assert "transparency" not in capsys.readouterr().err
    assert p.comments == {}


def test_keep_transparency_option_stretches_the_alpha_to_a_skip_img2img_result():
    # "Inpaint only masked" off: the whole picture is inpainted at a size
    # rounded down to a multiple of 8, which the pass stretched the picture to.
    run, _passes = _skip_img2img_transparency_job(on=True, size=(32, 32))

    _detailed, saved = run(_img2img_p(_cut_out("RGBA")))

    assert (saved.mode, saved.size) == ("RGBA", (32, 32))
    assert saved.getpixel((0, 0))[3] == 0
    assert saved.getpixel((16, 16))[3] == 255


def test_keep_transparency_option_gives_each_skip_img2img_image_its_own_alpha():
    # The img2img Batch tab reuses the job for every file, and an API batch
    # passes one init image per batch position: each result gets the alpha of
    # its own init image, and a file without transparency none.
    first, second = _cut_out("RGBA"), _cut_out("RGBA")
    second.putalpha(Image.new("L", (64, 64), 77))
    run, _passes = _skip_img2img_transparency_job(on=True)
    p = _img2img_p(first, second)
    p.batch_size = 2

    _detailed, saved = run(p)
    assert _alpha(saved) == _alpha(first)
    p.batch_index = 1
    _detailed, saved = run(p)
    assert _alpha(saved) == _alpha(second)

    # The next file of a Batch tab job, without transparency.
    p.init_images = [Image.new("RGB", (64, 64), (10, 20, 30))] * 2
    for index in (0, 1):
        p.batch_index = index
        detailed, saved = run(p)
        assert saved is detailed
        assert saved.mode == "RGB"


def test_keep_transparency_option_never_costs_the_skip_img2img_result(capsys):
    # The alpha that can't be put back (here: no image to put it on) leaves
    # what the WebUI had, with a console line, and is not tried again.
    run, _passes = _skip_img2img_transparency_job(on=True)
    p = _img2img_p(_cut_out("RGBA"))
    run(p)
    hook = run.script.postprocess_image_after_composite
    p._ad_skip_alpha = Image.new("L", (64, 64), 0)
    pp = SimpleNamespace(image=None)

    hook(p, pp, True, True, {})

    assert pp.image is None
    assert p._ad_skip_alpha is None
    assert "couldn't put the transparency back on the result" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("classes", "class_prompts", "expected"),
    [
        # Class ids (from the API, pasted parameters or a preset): each pass
        # got the tab prompt, and the lines still switched the guard off.
        (
            "0,1",
            "face: detailed skin\nhand: five fingers",
            [("0", "detailed skin"), ("1", "five fingers")],
        ),
        ("1,face", "Face: detailed skin\nhand: five fingers",
         [("1", "five fingers"), ("face", "detailed skin")]),
        # Unchanged: a line written for the id itself wins, and names.
        (
            "0,1",
            "0: id line\nface: detailed skin\nhand: five fingers",
            [("0", "id line"), ("1", "five fingers")],
        ),
        (
            "face,hand",
            "face: detailed skin\nhand: five fingers",
            [("face", "detailed skin"), ("hand", "five fingers")],
        ),
    ],
)
def test_a_sequential_class_id_uses_the_line_of_its_class_name(
    classes, class_prompts, expected, tmp_path
):
    from adetailer.args import ADetailerArgs
    from adetailer.classes import get_model_class_names, resolve_class_ids

    model = tmp_path / "multi.pt"
    model.write_bytes(b"x")
    (tmp_path / "multi.names.json").write_bytes(b'["face","hand"]')
    runtime = _load_runtime(
        state=SimpleNamespace(interrupted=False, skipped=False),
        copy=copy, re=re,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        disable_safe_unpickle=nullcontext,
        get_model_class_names=get_model_class_names,
        resolve_class_ids=resolve_class_ids,
    )
    script = runtime.AfterDetailerScript()
    script.save_image = lambda *_args, **_kwargs: None
    script.get_ad_model = lambda _name: model
    passes = []

    def class_pass(_p, _pp, sub_args, **_kwargs):
        passes.append((sub_args.ad_model_classes, sub_args.ad_prompt))
        return True

    script._postprocess_image_inner = class_pass  # each class's own pass
    args = ADetailerArgs(
        ad_model="multi.pt", ad_prompt="main", ad_model_classes=classes,
        ad_classes_sequential=True, ad_class_prompts=class_prompts,
    )

    assert runtime.AfterDetailerScript._postprocess_image_inner(
        script, SimpleNamespace(), SimpleNamespace(image=Image.new("RGB", (8, 8))), args
    )
    assert passes == expected


def test_blank_prompts_stay_out_of_the_infotext():
    # A value of only spaces is written unquoted, and AUTOMATIC1111's parser
    # then reads an empty value and prints "Error parsing" on every paste.
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods={"extra_params"}, suffix=_ui_suffix(), __version__="test"
    )
    params = runtime.AfterDetailerScript().extra_params(
        [
            ADetailerArgs(
                ad_model="face_yolov8n.pt", ad_prompt="  ", ad_negative_prompt="\t",
                ad_prompt_append=" ", ad_negative_prompt_append="  ",
                ad_inpaint_indices="  ",
            ),
            ADetailerArgs(
                ad_model="hand_yolov8n.pt", ad_prompt="detailed hand",
                ad_negative_prompt="blurry", ad_prompt_append="five fingers",
                ad_inpaint_indices="1,3",
            ),
        ]
    )

    for name in (
        "ADetailer prompt", "ADetailer negative prompt", "ADetailer prompt append",
        "ADetailer negative prompt append", "ADetailer inpaint indices",
    ):
        assert name not in params
    assert params["ADetailer model"] == "face_yolov8n.pt"
    assert params["ADetailer prompt 2nd"] == "detailed hand"
    assert params["ADetailer negative prompt 2nd"] == "blurry"
    assert params["ADetailer prompt append 2nd"] == "five fingers"
    assert params["ADetailer inpaint indices 2nd"] == "1,3"
    assert all(str(v).strip() for v in params.values())


def test_blank_prompts_left_out_paste_back_blank():
    # A missing key pastes as empty, which a blank value means anyway.
    params = {"ADetailer model": "face_yolov8n.pt"}

    _paste_callback()._clear_missing_class_prompts("", params)

    for name in (
        "ADetailer prompt", "ADetailer negative prompt", "ADetailer prompt append",
        "ADetailer negative prompt append",
    ):
        assert params[name] == ""


def test_the_readme_says_what_the_face_features_do_with_an_unknown_name():
    # Unlike a YOLO model's, an unknown name of the MediaPipe face features is
    # not named in the console, and with no known name nothing is detected.
    readme = _public_docs()["README.md"].splitlines()
    single = next(line for line in readme if "A name the detector does not have" in line)
    sequential = next(
        line for line in readme
        if line.startswith("A class name the detector does not have")
        and "gets no pass of its own" in line
    )

    assert "MediaPipe face features are the exception" in single
    assert "nothing is detected" in single
    assert "With `mediapipe_face_features` such a name is not dropped" in sequential
    assert "nothing is inpainted" in sequential


def test_the_readme_says_the_detection_preview_ignores_mask_preprocessing():
    readme = _public_docs()["README.md"]
    section = readme.split("### Detection preview", 1)[1].split("\n### ", 1)[0]

    assert "mask preprocessing without burning" not in section
    assert "are not applied to it" in section
    for setting in ("erosion/dilation", "merge mode", "Use bbox as mask", "top k"):
        assert setting in section
    # The preview still runs the detector alone: nothing reshapes its masks.
    ui = (_SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    tree = ast.parse(ui)
    preview = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_wire_detection_previews"
    )
    called = {
        getattr(node.func, "id", getattr(node.func, "attr", ""))
        for node in ast.walk(preview) if isinstance(node, ast.Call)
    }
    assert not called & {"mask_preprocess", "filter_by_ratio", "filter_k_by"}


def test_the_readme_install_steps_name_the_forks_folder():
    # The WebUI names the folder after the last part of the URL, without
    # ".git": the fork installs into extensions/adetailer-ultimate.
    readme = _public_docs()["README.md"].splitlines()
    url_step = next(line for line in readme if "URL for extension's git repository" in line)
    url = re.search(r"`(https://[^`]+\.git)`", url_step).group(1)
    folder = url.rstrip("/").rsplit("/", 1)[1].replace(".git", "")
    message = next(line for line in readme if "Installed into" in line)

    assert folder == "adetailer-ultimate"
    assert f"extensions\\{folder}. Use Installed tab" in message


# Final debugging pass, round 9: generation pipeline, prompts and docs.


class _ScriptSetupI2I(_A1111I2I):
    """The host's img2img class with its `scripts` / `script_args` setters:
    once both are set, the always-on scripts' setup() runs on the pass."""

    scripts_value = None
    script_args_value = None
    scripts_setup_complete = False
    is_api = False  # ADetailer's own pass is never an API one

    def _setup(self):
        if self.scripts_value and self.script_args_value and not self.scripts_setup_complete:
            self.scripts_setup_complete = True
            self.scripts_value.setup_scrips(self, is_ui=not self.is_api)

    @property
    def scripts(self):
        return self.scripts_value

    @scripts.setter
    def scripts(self, value):
        self.scripts_value = value
        self._setup()

    @property
    def script_args(self):
        return self.script_args_value

    @script_args.setter
    def script_args(self, value):
        self.script_args_value = value
        self._setup()


class _SamplerScriptRunner:
    """The host's built-in Sampler script: its setup copies its slice of the
    script args (the main UI's, or the UI defaults for an API request) onto
    the processing object."""

    def setup_scrips(self, p, *, is_ui):
        if is_ui:
            for name, value in zip(("steps", "sampler_name", "scheduler"), p.script_args):
                setattr(p, name, value)


@pytest.mark.parametrize(
    ("schedulers", "fields", "script_args", "expected"),
    [
        # "Use separate steps" and "Use separate sampler".
        (
            ["karras"],
            {
                "ad_use_steps": True, "ad_steps": 75, "ad_use_sampler": True,
                "ad_sampler": "Euler a", "ad_scheduler": "Karras",
            },
            [20, "DPM++ 2M", "Automatic"],
            (75, "Euler a", "Karras"),
        ),
        # An API request: the Sampler script holds the UI defaults, not the
        # request's steps, sampler and scheduler.
        (["karras"], {}, [20, "DPM++ 2M", "Automatic"], (40, "Euler", "Simple")),
        # A host without schedulers gets no scheduler from ADetailer.
        (None, {"ad_use_steps": True, "ad_steps": 75}, [20, "DPM++ 2M"], (75, "Euler", None)),
    ],
)
def test_the_host_sampler_script_does_not_overwrite_the_detailer_steps_and_sampler(
    schedulers, fields, script_args, expected
):
    # With "Apply only selected scripts to ADetailer" off, assigning the
    # script args ran the built-in Sampler script's setup on the pass, which
    # replaced ADetailer's steps, sampler and scheduler with the main ones.
    from aaaaaa.p_method import is_skip_img2img
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods={
            "get_i2i_p", "get_width_height", "get_steps", "get_sampler",
            "get_scheduler",
        },
        StableDiffusionProcessingImg2Img=_ScriptSetupI2I,
        schedulers=schedulers,
        controlnet_type="forge",
        copy_extra_params=dict,
        is_skip_img2img=is_skip_img2img,
        opts=SimpleNamespace(),
    )
    script = runtime.AfterDetailerScript()
    script.get_seed = lambda _p: (1, 1)
    script.get_cfg_scale = lambda *_args: 7.0
    script.get_initial_noise_multiplier = lambda *_args: None
    script.get_override_settings = lambda *_args: {}
    script.script_filter = lambda *_args: (_SamplerScriptRunner(), list(script_args))
    p = _txt2img_p(steps=40, sampler_name="Euler", scheduler="Simple")
    args = ADetailerArgs(ad_model="face_yolov8n.pt", **fields)

    i2i = script.get_i2i_p(p, args, Image.new("RGB", (512, 768)))

    assert i2i.scripts_setup_complete
    steps, sampler, scheduler = expected
    assert (i2i.steps, i2i.sampler_name) == (steps, sampler)
    if scheduler is None:
        assert "scheduler" not in vars(i2i)
    else:
        assert i2i.scheduler == scheduler


def test_restarting_the_other_scripts_keeps_the_images_template():
    # The copy of p that ADetailer runs the other scripts' process() on shared
    # p's parameters: Dynamic Prompts wrote its "Template" there again, from
    # the prompts it had already resolved, and the images kept that instead
    # of the wildcard template.
    from contextlib import contextmanager

    from aaaaaa.p_method import need_call_postprocess, need_call_process

    @contextmanager
    def preserve_prompts(p):
        saved = (list(p.all_prompts), list(p.all_negative_prompts))
        try:
            yield
        finally:
            p.all_prompts, p.all_negative_prompts = saved

    script = _load_script(
        methods={"postprocess_image"},
        opts=SimpleNamespace(data={}),
        ensure_pil_image=lambda image, _mode: image,
        copy=copy,
        _verbose_gen_header=lambda *_args: None,
        need_call_postprocess=need_call_postprocess,
        need_call_process=need_call_process,
        Processed=lambda *_args: "dummy",
        preserve_prompts=preserve_prompts,
        CNHijackRestore=nullcontext,
        pause_total_tqdm=nullcontext,
        cn_allow_script_control=nullcontext,
        _should_skip_for_hires_only=lambda _p, _args: False,
        is_skip_img2img=lambda _p: False,
    ).AfterDetailerScript()
    tab = SimpleNamespace(need_skip=lambda: False)
    script.is_ad_enabled = lambda *_args: True
    script.get_i2i_init_image = lambda _p, pp: pp.image
    script.get_args = lambda *_args: [tab]
    script.read_params_txt = lambda: ""
    script.write_params_txt = lambda _content: None
    script._will_run_sequential = lambda _args: False
    script.save_image = lambda *_args, **_kwargs: None
    script._postprocess_image_inner = lambda *_args, **_kwargs: True

    def hires_prompt(_params):  # a host callable among the parameters
        return "a face"

    seen = []

    def process(q):
        # What Dynamic Prompts' process() does with "Save template to metadata".
        seen.append((
            q.extra_generation_params is p.extra_generation_params,
            q.extra_generation_params.get("Hires prompt"),
        ))
        q.extra_generation_params["Template"] = q.all_prompts[0]
        q.extra_generation_params["Negative Template"] = q.all_negative_prompts[0]
        q.all_prompts = ["resolved"]

    runner = SimpleNamespace(
        postprocess=lambda *_args: None, before_process=lambda *_args: None,
        process=process,
    )
    params = {
        "Template": "a photo of a face, {blue|green} eyes",
        "Negative Template": "{lowres|blurry}",
        "ADetailer model": "face_yolov8n.pt",
        "Hires prompt": hires_prompt,
    }
    p = SimpleNamespace(
        batch_index=0, batch_size=1, seed=1, scripts=runner,
        all_prompts=["a photo of a face, blue eyes"], all_negative_prompts=["lowres"],
        extra_generation_params=dict(params),
    )

    script.postprocess_image(p, SimpleNamespace(image=Image.new("RGB", (8, 8))), True)

    assert p.extra_generation_params == params
    # The scripts still ran, on parameters of their own that hold p's.
    assert seen == [(False, hires_prompt)]
    assert p.all_prompts == ["a photo of a face, blue eyes"]


def test_standalone_run_says_how_many_regions_failed_with_a_nan_error(tmp_path):
    # One region failed with a NaN error and another was detailed: the status
    # read only "pass complete", although a face was left undetailed.
    run, _image = _nan_standalone(tmp_path)

    for regions, failed in (
        (["nan", "ok"], 1), (["ok", "nan"], 1), (["nan", "nan", "ok"], 2),
    ):
        result, status = run(regions)
        assert result is not None
        assert status.startswith("✅ ADetailer pass complete.")
        assert f"{failed} region(s) failed with a NaN error" in status
        # A folder run still counts the file as detailed and saved.
        assert "couldn't save" not in status

    # A clean run has no note, and none is left over from the runs above.
    assert run(["ok", "ok"])[1] == "✅ ADetailer pass complete."


@pytest.mark.parametrize(
    ("lines", "sr", "record"),
    [
        (
            "face: smiling face\nhand: smiling hand", ("smiling", "laughing"),
            "face: laughing face\nhand: laughing hand",
        ),
        (
            "face: smiling face | smiling blur\nhand:  | smiling hand",
            ("smiling", "laughing"),
            "face: laughing face | laughing blur\nhand:  | laughing hand",
        ),
        # The class name stays as typed, and a line without ":" is left alone.
        (
            "face: detailed face, {smiling|sad}\nhand: open hand\nface detail",
            ("face", "eyes"),
            "face: detailed eyes, {smiling|sad}\nhand: open hand\nface detail",
        ),
    ],
)
def test_an_xyz_prompt_search_replace_cell_pastes_back_the_per_class_lines(
    lines, sr, record
):
    # In sequential mode each class pass uses its per-class line, with the
    # Prompt S/R applied, but the saved lines were the original ones: pasted
    # back, the passes ran with the text the cell had replaced.
    from aaaaaa.p_method import get_i
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS | {"process", "extra_params", "_record_xyz_prompt_sr"},
        functions=_INLINE_PROMPT_FUNCTIONS | {"_parse_class_prompts", "_class_prompt_for"},
        assigns=_INLINE_PROMPT_ASSIGNS,
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        get_i=get_i,
        suffix=_ui_suffix(),
        __version__="test",
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.set_skip_img2img = lambda *_args: None
    tab = {
        "ad_model": "face_yolov8n.pt", "ad_model_classes": "face,hand",
        "ad_classes_sequential": True, "ad_prompt": "detailed smiling face",
        "ad_class_prompts": lines,
    }
    script.get_args = lambda *_args: [ADetailerArgs(**tab)]
    main = "a smiling woman"

    def photo(**extra):
        return SimpleNamespace(
            iteration=0, batch_size=1, prompt=main, negative_prompt="",
            all_prompts=[main], all_negative_prompts=[""],
            extra_generation_params={}, **extra,
        )

    def class_pass(args, cls):
        # The per-class update of the sequential branch.
        entry = runtime._class_prompt_for(
            runtime._parse_class_prompts(args.ad_class_prompts), cls
        )
        update = {"ad_model_classes": cls, "ad_classes_sequential": False}
        if entry is not None:
            if entry[0]:
                update["ad_prompt"] = entry[0]
            if entry[1]:
                update["ad_negative_prompt"] = entry[1]
        return args.copy(update=update)

    p = photo(_ad_xyz_prompt_sr=[SimpleNamespace(s=sr[0], r=sr[1])])
    script.process(p, True, False, {})

    params = p.extra_generation_params
    assert params["ADetailer class prompts"] == record
    pasted = ADetailerArgs(
        **{
            **tab,
            "ad_prompt": params.get("ADetailer prompt", ""),
            "ad_negative_prompt": params.get("ADetailer negative prompt", ""),
            "ad_class_prompts": params.get("ADetailer class prompts", ""),
        }
    )
    for cls in ("face", "hand"):
        cell = script.get_prompt(p, class_pass(ADetailerArgs(**tab), cls))
        assert script.get_prompt(photo(), class_pass(pasted, cls)) == cell


def test_the_verbose_log_lists_masked_content_with_the_inpainting_settings():
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    sections = dict(
        next(
            ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.AnnAssign)
            and getattr(node.target, "id", "") == "_VERBOSE_SECTIONS"
        )
    )
    assert "ad_inpaint_masked_content" in sections["Inpainting"]


def _verbose_helpers():
    import textwrap

    from adetailer.args import ALL_ARGS

    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    sections = next(
        ast.literal_eval(node.value) for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and getattr(node.target, "id", "") == "_VERBOSE_SECTIONS"
    )
    return _load_script(
        functions={
            "_vprint", "_vfmt", "_vwrap", "_verbose_pass_header",
            "_verbose_pass_result",
        },
        assigns={"_V_LINE"},
        textwrap=textwrap,
        ALL_ARGS=ALL_ARGS,
        _VERBOSE_SECTIONS=sections,
        _ad_verbose=lambda: True,
        _vram_str=lambda: "n/a",
    )


@pytest.mark.parametrize(
    ("encoding", "errors"),
    [
        ("cp1252", "strict"), ("cp1252", "surrogateescape"),
        ("cp932", "strict"), ("cp932", "surrogateescape"), ("utf-8", "strict"),
    ],
)
def test_the_verbose_log_prints_on_a_console_in_a_legacy_code_page(
    monkeypatch, encoding, errors
):
    # Console output to a file or a pipe in a legacy code page refused every
    # block with a character that code page lacks: the tab's settings dump
    # and the closing rule were missing, and on cp932 the region and timing
    # lines too, without any hint.
    from adetailer.args import ADetailerArgs

    helpers = _verbose_helpers()
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, errors=errors, write_through=True)
    monkeypatch.setattr(sys, "stdout", stream)
    prompt = "detailed face \U0001f642"

    helpers._verbose_pass_header(
        ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt=prompt), 0, 0
    )
    helpers._verbose_pass_result(
        [{"j": 0, "inp_ms": 10, "denoise": 0.4, "w": 512, "h": 512,
          "pos": prompt, "neg": "blurry"}],
        5, 10, 20,
    )
    stream.flush()
    out = raw.getvalue().decode(encoding)
    monkeypatch.undo()

    for text in ("tab 1", "[Detection]", "face_yolov8n.pt", "[Prompts]",
                 "prompt: 'detailed face ", "negative: 'blurry'"):
        assert text in out
    assert out.count("[Timing]") == 1
    lines = out.splitlines()
    assert lines[0].startswith("[-] ADetailer ")
    assert lines[-1].startswith("[-] ADetailer ")
    if encoding == "utf-8":
        # A console that has every character prints the block as before.
        assert "─" in out and "═" in lines[-1] and prompt in out
        assert "\\U" not in out
    else:
        assert lines[-1] == "[-] ADetailer ==" + "-" * 66
        assert "detailed face \\U0001f642" in out


# Final debugging pass, round 10: generation pipeline, prompts and docs.


def test_the_docs_quote_each_frozen_settings_error():
    # Only --freeze-settings says "changing settings is disabled": the other
    # two options name the setting. The error stops ADetailer for the image,
    # so its later tabs do not run either, and the earlier tabs are kept.
    # From plus.9 beta 1 the pass no longer sets that option, so the plus.9
    # notes say that frozen settings no longer stop ADetailer, and the
    # README's known issue keeps the quote for plus.8 only.
    docs = _public_docs()
    changelog = docs["CHANGELOG.md"]
    plus9, rest = changelog.split("## v26.2.0+plus.8 ", 1)
    beta2 = rest.split("## v26.2.0+plus.8.beta.1", 1)[0]
    for text in (docs["README.md"], beta2):
        line = next(
            line for line in text.splitlines()
            if "--freeze-specific-settings overlay_inpaint" in line
        )
        assert "not possible to set 'overlay_inpaint'" in line
        assert "later tabs" in line
        assert "leave the image undetailed" not in line
        if text is docs["README.md"]:
            assert "Fixed in plus.9 beta 1" in line
    fix = next(
        line for line in plus9.splitlines()
        if "--freeze-specific-settings overlay_inpaint" in line
    )
    assert "the setting is never changed" in fix


@pytest.mark.parametrize(
    ("encoding", "region", "setting"),
    [
        # cp1252 has the middle dot but no arrow.
        (
            "cp1252",
            "face·detail, (eyes\\u2192left) \\U0001f642", "face·detail",
        ),
        # cp932 has the arrow but no middle dot.
        (
            "cp932",
            "face\\xb7detail, (eyes→left) \\U0001f642", "face\\xb7detail",
        ),
    ],
)
def test_the_verbose_log_fallback_logs_the_prompt_as_typed(
    monkeypatch, encoding, region, setting
):
    # On a legacy code page the fallback turned every middle dot into "|" and
    # every arrow into "->", also inside the logged prompts, where the code
    # page had them and a "|" reads like prompt syntax.
    from adetailer.args import ADetailerArgs

    helpers = _verbose_helpers()
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, errors="strict", write_through=True)
    monkeypatch.setattr(sys, "stdout", stream)

    helpers._verbose_pass_header(
        ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt="face·detail"), 0, 0
    )
    helpers._verbose_pass_result(
        [{"j": 0, "inp_ms": 10, "denoise": 0.4, "w": 512, "h": 512,
          "pos": "face·detail, (eyes→left) \U0001f642", "neg": "blurry"}],
        5, 10, 20,
    )
    stream.flush()
    out = raw.getvalue().decode(encoding)
    monkeypatch.undo()

    assert f"prompt: '{region}'" in out
    assert f"prompt='{setting}'" in out
    assert "face|detail" not in out
    assert "eyes->left" not in out
    # The rules are still drawn in ASCII.
    assert out.splitlines()[-1] == "[-] ADetailer ==" + "-" * 66


@pytest.mark.parametrize("forge", [True, False], ids=["forge", "automatic1111"])
def test_restarting_the_other_scripts_adds_no_second_controlnet_preview(forge):
    # Forge's ControlNet adds its preview (the DetectMap) to
    # p.extra_result_images in process(). The copy of p that ADetailer re-arms
    # the scripts on shared that list, so each batch added one more preview
    # to the gallery and the API images. AUTOMATIC1111's p has no such list.
    from contextlib import contextmanager

    from aaaaaa.p_method import need_call_postprocess, need_call_process

    @contextmanager
    def preserve_prompts(p):
        saved = (list(p.all_prompts), list(p.all_negative_prompts))
        try:
            yield
        finally:
            p.all_prompts, p.all_negative_prompts = saved

    script = _load_script(
        methods={"postprocess_image"},
        opts=SimpleNamespace(data={}),
        ensure_pil_image=lambda image, _mode: image,
        copy=copy,
        _verbose_gen_header=lambda *_args: None,
        need_call_postprocess=need_call_postprocess,
        need_call_process=need_call_process,
        Processed=lambda *_args: "dummy",
        preserve_prompts=preserve_prompts,
        CNHijackRestore=nullcontext,
        pause_total_tqdm=nullcontext,
        cn_allow_script_control=nullcontext,
        _should_skip_for_hires_only=lambda _p, _args: False,
        is_skip_img2img=lambda _p: False,
    ).AfterDetailerScript()
    tab = SimpleNamespace(need_skip=lambda: False)
    script.is_ad_enabled = lambda *_args: True
    script.get_i2i_init_image = lambda _p, pp: pp.image
    script.get_args = lambda *_args: [tab]
    script.read_params_txt = lambda: ""
    script.write_params_txt = lambda _content: None
    script._will_run_sequential = lambda _args: False
    script.save_image = lambda *_args, **_kwargs: None
    script._postprocess_image_inner = lambda *_args, **_kwargs: True
    armed = []

    def process(q):
        armed.append(q is not p)
        if hasattr(q, "extra_result_images"):
            q.extra_result_images.append("detected map")

    runner = SimpleNamespace(
        postprocess=lambda *_args: None, before_process=lambda *_args: None,
        process=process,
    )
    # The job's own process() has already attached its preview.
    own = {"extra_result_images": ["detected map"]} if forge else {}
    p = SimpleNamespace(
        batch_index=0, batch_size=1, seed=1, scripts=runner,
        all_prompts=["a face"], all_negative_prompts=[""],
        extra_generation_params={}, **own,
    )

    for _batch in range(3):
        script.postprocess_image(p, SimpleNamespace(image=Image.new("RGB", (8, 8))), True)

    # ControlNet is still set up again before every batch.
    assert armed == [True, True, True]
    if forge:
        assert p.extra_result_images == ["detected map"]
    else:
        assert not hasattr(p, "extra_result_images")


@pytest.mark.parametrize("skip", [True, False], ids=["skip-img2img", "img2img"])
def test_skip_img2img_saves_the_intermediate_step_images(skip):
    # With Skip img2img, "Save intermediate step images" saved no -ad-step
    # file. Only -ad-before is left out there: it would be the init image.
    script = _manual_mode_script({"ad_manual_mode": False})
    saved = []
    script.save_image = lambda _p, _image, *, condition, suffix: saved.append(
        (condition, suffix)
    )
    p = SimpleNamespace(
        init_images=[Image.new("RGB", (1024, 768))], width=1024, height=768,
        steps=30, sampler_name="DPM++ 2M", extra_generation_params={},
        batch_index=0, batch_size=1, seed=1, scripts=None,
    )
    script.process(p, True, skip, {})
    pp = SimpleNamespace(image=Image.new("RGB", (p.width, p.height)))
    script.postprocess_image(p, pp, True, skip, {})

    expected = [("ad_save_intermediate_steps", "-ad-step-1")]
    if not skip:
        expected.append(("ad_save_images_before", "-ad-before"))
    assert saved == expected


def test_skip_img2img_saves_the_step_image_of_each_sequential_class_pass():
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    result = Image.new("RGB", (8, 8), "red")
    run, _pp, _before = _detailer(
        state, lambda _p: SimpleNamespace(images=[result]), n_masks=1
    )
    script = _script_of(run)
    script._postprocess_image_inner.__func__.__globals__["is_skip_img2img"] = (
        lambda _p: True
    )
    saved = []
    script.save_image = lambda _p, _image, *, condition, suffix: saved.append(
        (condition, suffix)
    )

    assert run(classes="face,hand", sequential=True) is True
    assert [s for c, s in saved if c == "ad_save_intermediate_steps"] == [
        "-ad-step-1-1-face", "-ad-step-1-2-hand",
    ]
    assert [s for c, s in saved if c == "ad_save_previews"] == [
        "-ad-preview-1-1-face", "-ad-preview-1-2-hand",
    ]


@pytest.mark.parametrize(
    ("merge", "passes"),
    [
        # One pass inverts every selected class together, with the tab prompt.
        ("Merge and Invert", [("face,hand", "portrait", False)]),
        # The other modes keep one pass per class, each with its own line.
        ("Merge", [("face", "detailed skin", True), ("hand", "five fingers", True)]),
        ("None", [("face", "detailed skin", True), ("hand", "five fingers", True)]),
    ],
)
def test_a_sequential_merge_and_invert_tab_runs_one_pass(merge, passes):
    # Each class pass inverted only its own class: the face pass repainted
    # the hands with the face line, and the hand pass then repainted the
    # faces with the hand line.
    from adetailer.args import ADetailerArgs
    from adetailer.classes import parse_csv

    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    image = Image.new("RGB", (8, 8), "white")
    pred = SimpleNamespace(preview=image)
    runtime = _load_runtime(
        state=state, shared=SimpleNamespace(state=state),
        re=re, time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda im, _mode: im,
        process_images=lambda _p: SimpleNamespace(images=[image]),
        NansException=type("NansException", (Exception,), {}),
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[image], prompt="face", close=lambda: None
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [image]
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None
    seen = []
    script._apply_auto_class_guard = lambda _p2, args, *call: seen.append(
        (args.ad_model_classes, args.ad_prompt, call[-1])
    )

    class Args(SimpleNamespace):
        def copy(self, update):
            return Args(**{**vars(self), **update})

    args = Args(
        ad_classes_sequential=True, ad_model_classes="face,hand",
        ad_model_classes_exclude=False, ad_mask_merge_invert=merge,
        ad_prompt="portrait",
        ad_class_prompts="face: detailed skin\nhand: five fingers",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
    )

    script._postprocess_image_inner(
        SimpleNamespace(extra_generation_params={}), SimpleNamespace(image=image), args
    )

    assert seen == passes
    # The outer loop saves the tab's step image when no class pass does.
    will_run = _load_script(
        methods={"_will_run_sequential"}, parse_csv=parse_csv
    ).AfterDetailerScript._will_run_sequential
    real = ADetailerArgs(
        ad_model="faces.pt", ad_classes_sequential=True,
        ad_model_classes="face,hand", ad_mask_merge_invert=merge,
    )
    assert will_run(real) is (merge != "Merge and Invert")


def _prompt_sr_class():
    """The script's PromptSR (``_load_script`` takes only its main class)."""
    from typing import NamedTuple

    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PromptSR"
    )
    namespace = {"NamedTuple": NamedTuple}
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(_SCRIPT_PATH), "exec"), namespace)
    return namespace["PromptSR"]


def _prompt_sr_script():
    return _load_script(
        methods=_INLINE_PROMPT_METHODS,
        functions=_INLINE_PROMPT_FUNCTIONS | {"search_and_replace_prompt"},
        assigns=_INLINE_PROMPT_ASSIGNS,
        PromptSR=_prompt_sr_class(),
        get_i=lambda _p: 0,
    )


@pytest.mark.parametrize(
    ("ad_prompt", "main", "expected"),
    [
        # A blank or [PROMPT] segment stands for the main prompt, which the
        # axis has already changed: replaced once, not "big big smile".
        ("", True, "a woman, big smile"),
        ("[PROMPT], detailed face", True, "a woman, big smile, detailed face"),
        # The tab's own text is replaced once, as before.
        ("smile, detailed face", True, "big smile, detailed face"),
        ("[PROMPT], smile", True, "a woman, big smile, big smile"),
        # "(AD 1st)" leaves the main prompt as it is: the replacement still
        # reaches the text a blank or [PROMPT] segment stands for.
        ("", False, "a woman, big smile"),
        ("[PROMPT], detailed face", False, "a woman, big smile, detailed face"),
        ("smile, detailed face", False, "big smile, detailed face"),
    ],
)
def test_an_sr_that_changed_the_main_prompt_replaces_it_once(ad_prompt, main, expected):
    from adetailer.args import ADetailerArgs

    runtime = _prompt_sr_script()
    script = runtime.AfterDetailerScript()
    # An X/Y/Z cell: the axis changes a copy of p, then the host builds the
    # prompts from it.
    p = SimpleNamespace(prompt="a woman, smile", negative_prompt="smile lines", styles=[])
    runtime.search_and_replace_prompt(
        p, "big smile", ["smile", "big smile"], replace_in_main_prompt=main
    )
    p.all_prompts, p.all_negative_prompts = [p.prompt], [p.negative_prompt]

    positive, negative = script.get_prompt(
        p, ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt=ad_prompt)
    )

    assert positive == [expected]
    assert negative == ["big smile lines"]


def test_an_sr_to_nothing_leaves_the_tab_text_blank():
    # The blank check reads the text as typed: a tab whose own text the axis
    # removes does not become the main prompt.
    from adetailer.args import ADetailerArgs

    runtime = _prompt_sr_script()
    script = runtime.AfterDetailerScript()
    p = SimpleNamespace(prompt="a woman, smile", negative_prompt="", styles=[])
    runtime.search_and_replace_prompt(p, "", ["smile", ""], replace_in_main_prompt=True)
    p.all_prompts, p.all_negative_prompts = [p.prompt], [p.negative_prompt]

    positive, _negative = script.get_prompt(
        p, ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt="smile")
    )

    assert positive == [""]


@pytest.mark.parametrize(
    ("classes", "lines", "seq_pass", "guarded"),
    [
        # A line written for the pass's class id: the pass used it.
        ("0", "0: detailed skin", True, False),
        # A line written with the class name, as before.
        ("face", "face: detailed skin", True, False),
        ("0", "face: detailed skin", True, False),
        # A line for another class id does not apply to this pass.
        ("0", "1: five fingers", True, True),
        # Outside a sequential pass no line applies.
        ("0", "0: detailed skin", False, True),
    ],
)
def test_a_class_line_written_for_the_class_id_switches_the_guard_off(
    classes, lines, seq_pass, guarded
):
    # The sequential pass for class id "0" used a line written for "0", but
    # the guard looked only for a line named like the detected class
    # ("face"), and the region got both.
    from adetailer.args import ADetailerArgs

    script = _class_prompt_script()
    args = ADetailerArgs(
        ad_model="faces.pt", ad_class_guard=True,
        ad_model_classes=classes, ad_class_prompts=lines,
    )
    p2 = SimpleNamespace(prompt="detailed", negative_prompt="blurry")

    script._apply_auto_class_guard(
        p2, args, SimpleNamespace(class_names=["face"]), 0, 1, seq_pass
    )

    expected = ("face, detailed", "blurry, hand") if guarded else ("detailed", "blurry")
    assert (p2.prompt, p2.negative_prompt) == expected


def test_readme_places_the_detection_tools_above_mask_preprocessing():
    # The README put the Detection preview and "Run ADetailer on an image" at
    # the bottom of each tab; they come right after the Detection section.
    root = _SCRIPT_PATH.parents[1]
    ui_text = (root / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    readme = (root / "README.md").read_text(encoding="utf-8")
    order = [
        ui_text.index(f'eid("{name}")')
        for name in (
            "ad_detection_accordion", "ad_preview_accordion", "ad_apply_accordion",
            "ad_mask_preprocessing_accordion", "ad_inpainting_accordion",
        )
    ]
    assert order == sorted(order)
    section = readme[readme.index("### Detection preview"):]
    section = section[: section.index("### Batch a whole folder")]
    assert "right after the Detection section" in section
    assert "above Mask Preprocessing and Inpainting" in section
    assert "bottom of each tab" not in section


@pytest.mark.parametrize(
    ("enabled", "tab", "xyz", "printed"),
    [
        # ADetailer switched off, or every tab on None: nothing was skipped.
        (False, {"ad_model": "face_yolov8n.pt"}, None, False),
        (True, {"ad_model": "None"}, None, False),
        # Unchanged: ADetailer would have run.
        (True, {"ad_model": "face_yolov8n.pt"}, None, True),
        # An X/Y/Z cell whose axis gives the 1st tab its detector.
        (True, {"ad_model": "None"}, "face_yolov8n.pt", True),
    ],
)
def test_manual_mode_says_it_skips_only_when_adetailer_would_run(
    enabled, tab, xyz, printed, capsys
):
    # With ADetailer switched off, every generation, X/Y/Z cell and API call
    # printed that manual mode skipped it.
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods={"process", "is_ad_enabled"},
        functions={"set_value"},
        opts=SimpleNamespace(data={"ad_manual_mode": True}),
        ADetailerArgs=ADetailerArgs,
    )
    script = runtime.AfterDetailerScript()
    p = SimpleNamespace(init_images=None, extra_generation_params={})
    if xyz:
        runtime.set_value(p, xyz, [xyz], field="ad_model")

    script.process(p, enabled, False, tab)

    assert p._ad_disabled
    assert ("manual mode is ON" in capsys.readouterr().out) == printed


@pytest.mark.parametrize("skip", [False, True])
def test_an_xyz_detector_axis_runs_a_1st_tab_left_on_none(skip):
    # The "[ADetailer] ADetailer model 1st" axis reached only get_args: with
    # the 1st tab on None in the UI, every cell came out without ADetailer
    # although its label named a detector.
    from adetailer.args import ADetailerArgs, SkipImg2ImgOrig

    class Reached(Exception):
        pass

    def reach(*_args):
        raise Reached

    runtime = _load_script(
        methods={
            "process", "postprocess_image", "is_ad_enabled", "set_skip_img2img",
            "get_args", "extra_params",
        },
        functions={"set_value"},
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        ADetailerArgs=ADetailerArgs,
        SkipImg2ImgOrig=SkipImg2ImgOrig,
        suffix=_ui_suffix(),
        __version__="test",
    )
    script = runtime.AfterDetailerScript()
    script.get_i2i_init_image = reach
    ui = (True, skip, {"ad_model": "None"}, {"ad_model": "None"})
    p = SimpleNamespace(
        prompt="a photo", negative_prompt="",
        init_images=[Image.new("RGB", (8, 8))] if skip else None,
        steps=30, sampler_name="DPM++ 2M", width=512, height=768,
        extra_generation_params={"Hires upscale": 2},
    )
    values = ["face_yolov8n.pt", "None", "hand_yolov8n.pt"]

    cells = []
    for value in values:
        pc = copy(p)  # a grid cell: its own attributes, the same parameters
        runtime.set_value(pc, value, values, field="ad_model")
        script.process(pc, *ui)
        cells.append((pc, dict(pc.extra_generation_params)))

    for value, (pc, params) in zip(values, cells):
        assert params["Hires upscale"] == 2
        if value == "None":
            # It records nothing of the cell before, Skip img2img's included.
            assert pc._ad_disabled
            assert not [key for key in params if key.startswith("ADetailer ")]
            assert "Steps" not in params
            assert script.postprocess_image(pc, SimpleNamespace(image=None), *ui) is None
        else:
            assert not getattr(pc, "_ad_disabled", False)
            assert params["ADetailer model"] == value
            assert ("Steps" in params) == skip
            with pytest.raises(Reached):
                script.postprocess_image(pc, SimpleNamespace(image=None), *ui)

    # Unchanged: without the axis, and with ADetailer switched off.
    plain = copy(p)
    script.process(plain, *ui)
    assert plain._ad_disabled
    off = copy(p)
    runtime.set_value(off, "face_yolov8n.pt", values, field="ad_model")
    script.process(off, False, skip, {"ad_model": "None"})
    assert off._ad_disabled


@pytest.mark.parametrize(
    ("parameters", "pnginfo", "expected"),
    [
        (
            "face, detailed\nSteps: 20, Sampler: Euler a", True,
            "face, detailed\nSteps: 20, Sampler: Euler a",
        ),
        (None, True, ""),
        # "Write infotext to metadata" off: the host puts no parameters on the
        # result, and "" made it write an empty .txt sidecar with "Create a
        # text file with infotext" on. None writes none, as before beta 2.
        (None, False, None),
    ],
)
def test_a_saved_standalone_result_records_the_passs_parameters(
    tmp_path, parameters, pnginfo, expected
):
    # The result saved to ADetailer-Inpaint (also by a folder batch) was
    # written without parameters: the WebUI stored the text "None" in the
    # PNG, and Send to put "None" in the prompt box.
    saved = []
    script = _load_script(
        methods={
            "run_detailer_on_image", "read_params_txt", "write_params_txt",
            "_standalone_infotext_p",
        },
        paths=SimpleNamespace(data_path=str(tmp_path)),
        PARAMS_TXT="params.txt",
        shared=SimpleNamespace(sd_model=None),
        state=SimpleNamespace(interrupted=False, skipped=False),
        opts=SimpleNamespace(
            samples_format="png", outdir_samples=str(tmp_path / "out"),
            enable_pnginfo=pnginfo,
        ),
        all_samplers=[],
        ensure_pil_image=lambda image, _mode: image,
        images=SimpleNamespace(
            save_image=lambda _image, _path, _basename, **kwargs: saved.append(kwargs)
        ),
        AD_APPLY_SUBDIR="ADetailer-Inpaint",
        pause_total_tqdm=nullcontext,
    ).AfterDetailerScript()

    def inner(_p, pp, _args, n=0):
        result = Image.new("RGB", (64, 64))
        if parameters is not None:
            result.info["parameters"] = parameters  # set by the WebUI's pass
        pp.image = result
        return True

    script._postprocess_image_inner = inner

    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=True
    )

    assert "Saved" in status
    assert saved[0]["info"] == expected


@pytest.mark.parametrize(
    ("size", "working"),
    [
        ((853, 480), (848, 480)),  # rounded down to a multiple of 8
        ((2048, 1536), (1024, 768)),  # at most 1024 on the longest side
        ((40, 40), (64, 64)),  # at least 64
        ((1024, 768), (1024, 768)),
        # Exactly 1024, not 1016: as a float, 1288 * (1024 / 1288) is
        # 1023.99..., and 644 * (1024 / 1288) is 511.99...
        ((1288, 966), (1024, 768)),
        ((966, 1288), (768, 1024)),
        ((1288, 644), (1024, 512)),
        ((1568, 1176), (1024, 768)),
    ],
)
def test_standalone_run_redraws_at_the_documented_working_size(tmp_path, size, working):
    # The Size a standalone result records is this working size (the WebUI
    # writes p.width x p.height for an img2img pass), not the picture's size:
    # the README says how it is made, so the two must not drift apart.
    script = _standalone_runtime(tmp_path).AfterDetailerScript()
    sizes = []

    def inner(p, _pp, _args, n=0):
        sizes.append((p.width, p.height))
        return False

    script._postprocess_image_inner = inner

    script.run_detailer_on_image(Image.new("RGB", size), SimpleNamespace())

    assert sizes == [working]


def test_standalone_working_size_is_exact_for_every_side_length(tmp_path):
    # Each side is the picture's side scaled by 1024 / longest side (not
    # scaled up to 1024), rounded down to a multiple of 8 and at least 64.
    # A float scale lost a pixel on about one long side in seven up to 8192
    # (one in ten over the sizes swept here), so the longest side of such a
    # picture came out at 1016 instead of 1024.
    from fractions import Fraction

    def documented(side, longest):
        exact = Fraction(side * 1024, max(longest, 1024))
        return max(64, exact.numerator // exact.denominator // 8 * 8)

    script = _standalone_runtime(tmp_path).AfterDetailerScript()
    sizes = []

    def inner(p, _pp, _args, n=0):
        sizes.append((p.width, p.height))
        return False

    script._postprocess_image_inner = inner

    longs = range(960, 1700)
    # Premise: the float scale gets some of these long sides wrong.
    assert sum(int(m * (1024 / m)) != 1024 for m in longs if m > 1024) > 50
    cases = []
    for m in longs:
        short = m * 3 // 4
        cases += [(m, short), (short, m)]
    for size in cases:
        # A 1-bit picture: only its size matters here, and it is quick to make.
        script.run_detailer_on_image(Image.new("1", size), SimpleNamespace())

    longest = [max(size) for size in cases]
    expected = [
        (documented(w, top), documented(h, top))
        for (w, h), top in zip(cases, longest)
    ]
    assert sizes == expected
    # The longest side of a large picture is always exactly 1024.
    assert all(max(s) == 1024 for s, top in zip(sizes, longest) if top > 1024)


def test_a_saved_standalone_result_keeps_the_passs_working_size(tmp_path):
    # An 853x480 picture is redrawn at 848x480 and keeps its own pixels: the
    # parameters say "Size: 848x480", as the WebUI writes them for the pass,
    # both in the file saved to ADetailer-Inpaint and on the picture shown in
    # Result. They are passed on as they are, not rewritten.
    parameters = "detailed face\nSteps: 28, Sampler: DPM++ 2M, Size: 848x480"
    saved = []
    script = _load_script(
        methods={
            "run_detailer_on_image", "read_params_txt", "write_params_txt",
            "_standalone_infotext_p",
        },
        paths=SimpleNamespace(data_path=str(tmp_path)),
        PARAMS_TXT="params.txt",
        shared=SimpleNamespace(sd_model=None),
        state=SimpleNamespace(interrupted=False, skipped=False),
        opts=SimpleNamespace(
            samples_format="png", outdir_samples=str(tmp_path / "out"),
            enable_pnginfo=True,
        ),
        all_samplers=[],
        ensure_pil_image=lambda image, _mode: image,
        images=SimpleNamespace(
            save_image=lambda _image, _path, _basename, **kwargs: saved.append(kwargs)
        ),
        AD_APPLY_SUBDIR="ADetailer-Inpaint",
        pause_total_tqdm=nullcontext,
    ).AfterDetailerScript()

    def inner(p, pp, _args, n=0):
        assert (p.width, p.height) == (848, 480)
        result = Image.new("RGB", pp.image.size)
        result.info["parameters"] = parameters  # set by the WebUI's pass
        pp.image = result
        return True

    script._postprocess_image_inner = inner

    image, status = script.run_detailer_on_image(
        Image.new("RGB", (853, 480)), SimpleNamespace(), save=True
    )

    assert "Saved" in status
    assert saved[0]["info"] == parameters
    assert image.info["parameters"] == parameters
    assert image.size == (853, 480)


def _flat_doc_text(text):
    """``text`` on one line without code marks, with "853 x 480" read as
    "853x480" and "1,024" as "1024", so a rewording keeps its facts."""
    text = " ".join(text.replace("`", "").split())
    text = re.sub(r"(\d) ?[x\u00d7] ?(\d)", r"\1x\2", text)
    return re.sub(r"(\d),(\d{3})\b", r"\1\2", text)


def _size_text(doc):
    """The bullet of ``doc`` that says what the Size of a standalone result is."""
    text = _public_docs()[doc]
    if doc == "README.md":
        text = _readme_section("### Run ADetailer on an image", "### Batch a whole folder")
    return next(
        flat for flat in map(_flat_doc_text, text.split("\n- "))
        if "Size" in flat and "848x480" in flat
    )


# Wordings that make "Inpaint only masked" optional where the code needs it on.
_LOOSE_CONDITIONS = (" or off", " or not", "whether or not", "regardless")


def test_readme_says_size_is_the_standalone_working_size():
    # Users read "Size: 848x480" in the parameters of an 853x480 result as a
    # wrong size: no text said that it is the size the regions were redrawn at.
    # Each fact is checked on its own (and
    # test_standalone_run_redraws_at_the_documented_working_size holds the
    # code to the same rule), so a rewording of the bullet keeps it green.
    bullet = _size_text("README.md")

    for fact in ("853x480", "multiple of 8", "1024", "64", "last region"):
        assert fact in bullet


@pytest.mark.parametrize("doc", ["README.md", "CHANGELOG.md"])
def test_the_size_text_says_when_the_picture_keeps_its_pixels(doc):
    # The picture keeps its pixels, and "Scale inpaint to bbox" or the bbox
    # size setting give the Size, only with "Inpaint only masked" on: with it
    # off the whole picture comes back at the working size (see
    # test_whole_picture_inpaint_keeps_the_image_size). Both texts said so
    # without the condition.
    clauses = re.split(r"(?<=[.;]) ", _size_text(doc))
    about = [c for c in clauses if "853x480 pixels" in c or "Scale inpaint to bbox" in c]

    assert len(about) >= 2  # premise: both statements are there
    for clause in about:
        assert '"Inpaint only masked" on' in clause
        # ... and not "on or off", "on or not" or "regardless" of it, which
        # still contain '"Inpaint only masked" on'.
        for loose in _LOOSE_CONDITIONS:
            assert loose not in clause, clause
    # The part that keeps the pixels ties them to the option being on, not
    # to "on or off" or to the option the other way round.
    keeps = next(
        part for clause in about for part in clause.split(", ")
        if "853x480 pixels" in part
    )
    assert '"Inpaint only masked" on' in keeps
    for loose in _LOOSE_CONDITIONS:
        assert loose not in keeps


@pytest.mark.parametrize("doc", ["README.md", "CHANGELOG.md"])
def test_the_size_text_says_the_published_releases_gave_1016(doc):
    # Both texts give the Size as the picture scaled down to 1024 pixels on the
    # longest side, and the CHANGELOG's says it has been so since plus.6. The
    # float scale of plus.6 to beta 2 gave 1016 for some sizes (see
    # test_standalone_working_size_is_exact_for_every_side_length), so without
    # that exception the text told a beta 2 user whose 1288x966 picture
    # recorded 1016x768 that it had recorded 1024x768.
    bullet = _size_text(doc)

    assert "exactly 1024" in bullet
    assert "1016" in bullet
    if doc == "CHANGELOG.md":
        assert "beta 3" in bullet
    else:
        # The README of the stable release names the release, plus.8, from
        # which the size is exact, and the published beta 2 among the
        # versions that gave 1016.
        assert re.search(
            r"\bplus\.8\b[^.;]*\bexactly 1024|\bexactly 1024\b[^.;]*\bplus\.8\b", bullet
        ), bullet
        assert "beta 2" in bullet


def _bbox_cap_note_problems(section):
    """What the note in ``section`` on the 1024-pixel working size gets wrong
    about the options that lift that cap (an empty list when it is right)."""
    sentences = re.split(r"(?<=[.;]) ", _flat_doc_text(section))
    notes = [s for s in sentences if "1024 pixels on the longest side" in s and "unless" in s]
    if len(notes) != 1:
        return [f"expected one note on the working size, found {len(notes)}"]
    lifted = notes[0][notes[0].index("unless"):]
    problems = [
        f"{option} is left out" for option in (
            "Scale inpaint to bbox", "Try to match inpainting size to bounding box size"
        ) if option not in lifted
    ]
    if '"Inpaint only masked"' not in lifted:
        problems.append('the bbox options are not tied to "Inpaint only masked"')
    if re.search(r'"Inpaint only masked" (?:is )?off\b|\bwithout "Inpaint only masked"', lifted):
        problems.append('the bbox options are tied to "Inpaint only masked" off')
    problems += [
        f"{loose.strip()!r} makes \"Inpaint only masked\" optional"
        for loose in _LOOSE_CONDITIONS if loose in lifted
    ]
    return problems


def test_the_working_size_note_says_when_the_bbox_options_lift_the_cap():
    # fix_p2 keeps the capped working size in whole-picture mode before it
    # looks at "Scale inpaint to bbox" or the bbox size setting (see
    # test_whole_picture_inpaint_keeps_the_image_size), but the note on that
    # size said "Scale inpaint to bbox" lifts the cap with no condition, and
    # left the setting out, while the Size note after it gave the condition.
    script = _SCRIPT_PATH.read_text(encoding="utf-8")
    assert (  # premise: the code's order
        script.index("elif not args.ad_inpaint_only_masked:")
        < script.index("elif args.ad_use_resolution_scale:")
    )
    section = _readme_section("### Run ADetailer on an image", "### Batch a whole folder")

    assert _bbox_cap_note_problems(section) == []
    # Only the note is read: a right sentence on another topic that names
    # "Scale inpaint to bbox" (fix_p2 takes "Use separate width/height"
    # first) keeps the test green ...
    control = (
        '\n- A tab\'s "Use separate width/height" takes the place of'
        ' "Scale inpaint to bbox", as in a generation.\n'
    )
    assert _bbox_cap_note_problems(section + control) == []
    # ... and a note that states the wrong rule fails.
    note = (
        "\n- For a large picture, the regions are redrawn at a working size of"
        " at most 1024 pixels on the longest side, unless the tab uses"
        ' "Use separate width/height", {} or Settings → ADetailer →'
        ' "Try to match inpainting size to bounding box size".\n'
    )
    assert _bbox_cap_note_problems(
        note.format('or "Inpaint only masked" with "Scale inpaint to bbox"')
    ) == []
    for wrong in (
        'or "Scale inpaint to bbox"',  # no condition
        'or "Inpaint only masked" off with "Scale inpaint to bbox"',
        'or "Scale inpaint to bbox" (with "Inpaint only masked" on or off)',
        'or "Scale inpaint to bbox" whether or not "Inpaint only masked" is on',
        'or "Scale inpaint to bbox" regardless of "Inpaint only masked"',
        'or "Scale inpaint to bbox" without "Inpaint only masked"',
    ):
        assert _bbox_cap_note_problems(note.format(wrong)), wrong
    # The note as it was, which also left the bbox size setting out.
    assert _bbox_cap_note_problems(
        "\n- For a large picture, the regions are redrawn at a working size of"
        " at most 1024 pixels on the longest side, to avoid running out of"
        ' memory, unless the tab uses "Use separate width/height" or'
        ' "Scale inpaint to bbox".\n'
    )


def test_the_changelog_dates_the_bbox_note_to_beta_2():
    # The README's note that "Scale inpaint to bbox" lifts the 1024-pixel
    # working size first came with beta 2: the READMEs of the stable release
    # and beta 1 only said that the per-region regeneration is capped. The
    # beta 3 entry that corrects the note said "Earlier releases had the
    # same text", which by the CHANGELOG's own rule (see the beta 1 section)
    # takes in the stable release.
    older = re.compile(
        r"\b(?:earlier releases|the stable release|beta 1|plus\.7[\d.]*)\b[^.,;]*"
        r" had the same text",
        re.IGNORECASE,
    )
    bullets = [
        bullet for bullet in map(_flat_doc_text, _public_docs()["CHANGELOG.md"].split("\n- "))
        if "README" in bullet and "Scale inpaint to bbox" in bullet and "working size" in bullet
    ]

    assert bullets, "premise: the CHANGELOG has the entry on the note"
    for bullet in bullets:
        assert not older.search(bullet), bullet
    # The check itself: the old ending fails, the right one and an ending on
    # another topic pass.
    assert older.search("Earlier releases had the same text.")
    assert not older.search("Beta 2 had the same text.")
    assert not older.search("Earlier releases had the same problem.")


# The CHANGELOG section of changes made after the last release, kept on top
# until they are released: the release summaries skip it.
_IN_DEVELOPMENT_HEADING = "## In development"


def _after_beta3_changelog_section(changelog):
    """The section of the changes made after plus.10 beta 3: they were kept
    under the "In development" heading on top until the stable v26.2.0+plus.10
    took them, as its own changes since beta 3."""
    sections = changelog.split("\n## ")[1:]
    stable = [s for s in sections if s.startswith("v26.2.0+plus.10 ")]
    assert len(stable) == 1, "one section of the stable plus.10"
    section = stable[0]
    # It comes right above beta 3 and says it is beta 3 with these changes.
    assert sections[sections.index(section) + 1].startswith("v26.2.0+plus.10.beta.3 ")
    assert "It is beta 3 (v26.2.0+plus.10.beta.3, below) with the changes listed in this section" in section
    assert "\n**Added since beta 3: console**\n" in section
    return section


def _released_headings(changelog):
    """The ``## `` headings of ``changelog``, without the one of the changes
    still in development."""
    return [
        line for line in changelog.splitlines()
        if line.startswith("## ") and not line.startswith(_IN_DEVELOPMENT_HEADING)
    ]


def _changelog_beta_heading(changelog, beta, version=None):
    """The ``## `` heading of ``changelog`` for ``version``, or the top one,
    when it is a section of beta number ``beta``; None otherwise."""
    headings = _released_headings(changelog)
    if version is not None:
        headings = [h for h in headings if h.startswith(f"## {version} ")]
    if headings and re.match(rf"## v\S+\.beta\.{beta} ", headings[0]):
        return headings[0]
    return None


def _changelog_stable_heading(changelog, stable, version=None):
    """The ``## `` heading of ``changelog`` for ``version``, or the top one,
    when it is the section of the stable release ``stable`` (such as
    ``v1.0+plus.9``); None otherwise."""
    headings = _released_headings(changelog)
    if version is not None:
        headings = [h for h in headings if h.startswith(f"## {version} ")]
    if headings and headings[0].startswith(f"## {stable} "):
        return headings[0]
    return None


def _current_version():
    """The version in adetailer/__version__.py, such as ``26.2.0+plus.8``."""
    return re.search(
        r'__version__ = "([^"]+)"',
        (_SCRIPT_PATH.parents[1] / "adetailer" / "__version__.py").read_text(encoding="utf-8"),
    ).group(1)


def test_a_summary_points_at_the_changelog_section_of_its_release():
    # Starting the beta 3 section put it on top of the CHANGELOG, and the
    # "Coming in beta 2" summary still sent readers to "the top section" for
    # beta 2's details. Under a beta's heading, or in a beta's own paragraph,
    # "the top" of the CHANGELOG must be that beta's section, and the
    # "The details are in" pointer must name it; headings and wording may
    # change. When the README is that of a stable release, a pointer outside
    # any beta's heading or paragraph describes that release: it must name,
    # or "the top" must be, the section of the version in __version__.py,
    # or, under the "What is new in plus.N" heading of an earlier stable
    # release kept below it, the section of that release.
    changelog = _public_docs()["CHANGELOG.md"]
    current = _current_version()
    stable = None if ".beta." in current else f"v{current}"
    heading_beta = None
    release = None
    checked = []
    for line in _public_docs()["README.md"].splitlines():
        if line.startswith("## "):
            shown = re.match(r"## What is new in (plus\.\d+)\b", line)
            release = shown.group(1) if shown else None
        if re.match(r"#{1,3} ", line):
            found = re.search(r"\bbeta (\d+)\b", line, re.IGNORECASE)
            heading_beta = found.group(1) if found else None
            continue
        own = re.match(r"\*\*Beta (\d+)\b", line)
        beta = own.group(1) if own else heading_beta
        named = re.search(r"\bthe (v\S+) section of \[CHANGELOG\.md\]", line)
        if not line.startswith("The details are in "):
            named = None  # another line may name another release's section
        top = re.search(r"\bthe top (?:section )?of \[CHANGELOG\.md\]", line)
        if not (named or top):
            continue
        version = named.group(1) if named else None
        if beta is None:
            if stable is None:
                continue
            described = stable if release is None else re.sub(r"plus\.\d+$", release, stable)
            assert _changelog_stable_heading(changelog, described, version), (
                f"{described}: {line}"
            )
            checked.append(described)
            continue
        assert _changelog_beta_heading(changelog, beta, version), (
            f"beta {beta}: {line}"
        )
        checked.append(beta)

    assert checked, "premise: the README points at the CHANGELOG for its release"
    # The check itself, on a CHANGELOG whose top section is beta 3.
    sample = "# Changelog\n\n## v1.0+plus.9.beta.3 — x\n\n## v1.0+plus.9.beta.2 — y\n"
    assert _changelog_beta_heading(sample, "3")
    assert not _changelog_beta_heading(sample, "2")
    assert _changelog_beta_heading(sample, "2", "v1.0+plus.9.beta.2")
    assert not _changelog_beta_heading(sample, "3", "v1.0+plus.9.beta.2")
    assert not _changelog_beta_heading(sample, "2", "v1.0+plus.9.beta.1")
    # ... and on one whose top section is the stable release built on it.
    released = "# Changelog\n\n## v1.0+plus.9 — x\n\n## v1.0+plus.9.beta.3 — y\n"
    assert _changelog_stable_heading(released, "v1.0+plus.9")
    assert _changelog_stable_heading(released, "v1.0+plus.9", "v1.0+plus.9")
    assert not _changelog_stable_heading(released, "v1.0+plus.9", "v1.0+plus.9.beta.3")
    assert not _changelog_stable_heading(released, "v1.0+plus.8")
    assert not _changelog_stable_heading(sample, "v1.0+plus.9")
    # ... and on the section of an earlier stable release below the newest.
    older = "# Changelog\n\n## v1.0+plus.9 — x\n\n## v1.0+plus.8 — y\n"
    assert _changelog_stable_heading(older, "v1.0+plus.8", "v1.0+plus.8")
    assert not _changelog_stable_heading(older, "v1.0+plus.8")


def test_the_readme_puts_a_beta_on_the_beta_branch_only_while_the_branch_holds_it():
    # The `beta` branch moved on to beta 3 (its badge shows that version), but
    # the beta 2 paragraph still said beta 2 was on the `beta` branch. A
    # beta's own paragraph may put it on that branch only while the version
    # there is that beta's. Once the stable release is out, the branch holds
    # that stable version until the next beta starts, so no beta's paragraph
    # may put the beta there, and the README says what the branch holds.
    version = _current_version()
    readme = _public_docs()["README.md"].splitlines()
    on_branch = re.compile(r"\bon\b[^.;]*\bthe `beta` branch\b")
    paragraphs = [line for line in readme if re.match(r"\*\*Beta \d+\b", line)]

    def holds(version):
        return re.compile(
            rf"\bthe `beta` branch holds\b[^;]*?\bv{re.escape(version)}(?![.\w])"
        )

    if ".beta." in version:
        assert paragraphs, "premise: the README has a paragraph for a beta"
    else:
        assert any(holds(version).search(line) for line in readme), (
            "premise: the README says that the `beta` branch holds the stable version"
        )
    for paragraph in paragraphs:
        beta = re.match(r"\*\*Beta (\d+)", paragraph).group(1)
        if on_branch.search(paragraph):
            assert version.endswith(f".beta.{beta}"), paragraph
    # The check itself: the wording of the old beta 2 paragraph is caught.
    assert on_branch.search("is on the Releases page and the `beta` branch.")
    assert not on_branch.search("is on the Releases page; the `beta` branch moved on.")
    # ... and the stable wording names the stable version, not a beta of it.
    stable = "the `beta` branch holds the same version as the stable release, v1.0+plus.9, until"
    assert holds("1.0+plus.9").search(stable)
    assert not holds("1.0+plus.9").search(stable.replace("plus.9,", "plus.9.beta.3,"))
    assert not holds("1.0+plus.8").search(stable)


def test_readme_says_which_tabs_generate_names_as_saved():
    # Generate saves every tab but names only the tabs with a detector, and
    # the start-up line too: the README said it named each tab it saved.
    ui_text = (_SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    assert 'state.get("ad_model") != "None"' in ui_text  # premise: the code's rule
    line = next(
        line for line in _public_docs()["README.md"].splitlines()
        if "saved tab 1 (" in line
    )
    first = re.sub(r"`[^`]*`", "", line).split(". ")[0]

    assert "names each tab it saved" not in first
    assert "with a detector" in first


_LORA_TAG = re.compile(r"<lora:[^>]+>")


@pytest.mark.parametrize(
    ("typed", "style", "options"),
    [
        ("portrait <lora:char:0.8>", ("<lora:x:1>, cinematic", ""), {}),
        ("portrait <lora:char:0.8>", ("cinematic still of {prompt}, <lora:x:1>", ""), {}),
        # A typed tag at another weight is kept, as in the main image.
        ("portrait <lora:x:0.5>", ("<lora:x:1>, cinematic", ""), {}),
        # The trigger phrase of the style's LoRA is still added.
        (
            "portrait <lora:char:0.8>", ("<lora:x (glow):1>, cinematic", ""),
            {"ad_use_lora_triggers": True},
        ),
        # Unchanged: a style without LoRAs.
        ("portrait <lora:char:0.8>", ("cinematic", ""), {}),
    ],
)
@pytest.mark.parametrize(
    "ad_prompt",
    ["", "[PROMPT], sharp", "detailed face", "[PROMPT] [CLASS=hand] five fingers [/CLASS]"],
)
def test_a_style_lora_reaches_the_detailer_pass_once_with_the_main_loras(
    ad_prompt, typed, style, options
):
    # "Use LoRAs from main prompt" took the LoRAs from the main prompt with
    # the selected styles in it, and the WebUI then applied the styles to the
    # detailer pass again: the style's LoRA was applied twice there.
    from adetailer.args import ADetailerArgs

    db = _StyleDatabase()
    db.styles = {"detail": style}
    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS,
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        get_i=lambda _p: 0,
        shared=SimpleNamespace(prompt_styles=db),
    )
    script = runtime.AfterDetailerScript()

    def regions(styles):
        p = SimpleNamespace(
            prompt=typed, negative_prompt="", styles=styles,
            all_prompts=[db.apply_styles_to_prompt(typed, styles)],
            all_negative_prompts=[""],
        )
        args = ADetailerArgs(
            ad_model="face_yolov8n.pt", ad_prompt=ad_prompt, ad_use_main_loras=True,
            **options,
        )
        prompts, negatives = script.get_prompt(p, args)
        out = []
        for j in range(2):
            p2 = SimpleNamespace()
            script.i2i_prompts_replace(p2, prompts, negatives, j)
            script._apply_inline_class_prompts(
                p2, SimpleNamespace(class_names=["face", "hand"]), j, 2, False, p, args
            )
            # What the detailer pass gets once the WebUI has applied the styles.
            out.append((p2.prompt, db.apply_styles_to_prompt(p2.prompt, styles)))
        return p.all_prompts[0], out

    for styles in (["detail"], []):  # without styles, as before
        main, out = regions(styles)
        for prompt, final in out:
            # The same LoRAs as the main image, each as many times.
            assert sorted(_LORA_TAG.findall(final)) == sorted(_LORA_TAG.findall(main))
            if options and styles:
                assert "glow" in _LORA_TAG.sub("", prompt)


@pytest.mark.parametrize("main", [False, True])
@pytest.mark.parametrize(
    ("at_process", "resolved", "expected"),
    [
        # A batch whose images have different main prompts.
        (["a red cat", "a red dog"], ["a red cat", "a red dog"], ["a green cat", "a green dog"]),
        # A wildcard script that resolves the prompts after ADetailer's process().
        (["a red {cat|dog}"], ["a red dog"], ["a green dog"]),
    ],
)
def test_each_image_of_an_xyz_prompt_search_replace_cell_records_its_own_prompt(
    at_process, resolved, expected, main
):
    # The record was written once per cell, in process(): every image got the
    # first image's replaced main prompt, or the unresolved wildcard template,
    # and pasted back it detailed the region with another prompt.
    from aaaaaa.p_method import get_i, need_call_postprocess, need_call_process
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS | {
            "process", "extra_params", "_record_xyz_prompt_sr", "postprocess_image",
        },
        functions=_INLINE_PROMPT_FUNCTIONS | {"search_and_replace_prompt"},
        assigns=_INLINE_PROMPT_ASSIGNS,
        PromptSR=_prompt_sr_class(),
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        get_i=get_i,
        suffix=_ui_suffix(),
        __version__="test",
        ensure_pil_image=lambda image, _mode: image,
        copy=copy,
        _verbose_gen_header=lambda *_args: None,
        need_call_postprocess=need_call_postprocess,
        need_call_process=need_call_process,
        CNHijackRestore=nullcontext,
        pause_total_tqdm=nullcontext,
        cn_allow_script_control=nullcontext,
        _should_skip_for_hires_only=lambda _p, _args: False,
        is_skip_img2img=lambda _p: False,
    )
    script = runtime.AfterDetailerScript()
    tab = {"ad_model": "face_yolov8n.pt", "ad_prompt": "", "ad_prompt_append": "detailed"}
    script.is_ad_enabled = lambda *_args: True
    script.set_skip_img2img = lambda *_args: None
    script.get_args = lambda *_args: [ADetailerArgs(**tab)]
    script.get_i2i_init_image = lambda _p, pp: pp.image
    script.read_params_txt = lambda: ""
    script.write_params_txt = lambda _content: None
    script._will_run_sequential = lambda _args: False
    script.save_image = lambda *_args, **_kwargs: None
    passes = []
    script._postprocess_image_inner = (
        lambda _p, _pp, args, n=0: passes.append(args.ad_prompt) or False
    )

    def as_saved(prompts):  # the "(AD 1st and main prompt)" axis replaced them
        return [text.replace("red", "green") for text in prompts] if main else prompts

    p = SimpleNamespace(
        iteration=0, batch_size=len(at_process), prompt=at_process[0],
        negative_prompt="", styles=[], scripts=None, extra_generation_params={},
    )
    runtime.search_and_replace_prompt(p, "green", ["red", "green"], main)
    p.all_prompts, p.all_negative_prompts = as_saved(at_process), [""] * len(at_process)
    script.process(p, True, False, {})
    p.all_prompts = as_saved(resolved)

    for index, record in enumerate(expected):
        p.batch_index = index
        image = SimpleNamespace(image=Image.new("RGB", (8, 8)))
        script.postprocess_image(p, image, True, False, {})
        params = p.extra_generation_params
        assert params["ADetailer prompt"] == record
        # Pasted back with the image's own main prompt, the region gets the
        # prompt it was detailed with.
        own = SimpleNamespace(
            iteration=0, batch_size=1, prompt=p.all_prompts[index], negative_prompt="",
            all_prompts=[p.all_prompts[index]], all_negative_prompts=[""], styles=[],
        )
        pasted = ADetailerArgs(**{**tab, "ad_prompt": params["ADetailer prompt"]})
        assert script.get_prompt(own, pasted) == script.get_prompt(p, ADetailerArgs(**tab))
    # The pass still gets the tab prompt as typed, and replaces it itself.
    assert passes == [""] * len(expected)


def test_the_readme_says_how_to_stop_a_standalone_or_folder_run():
    # The WebUI shows its Interrupt and Skip buttons only for its own
    # Generate; the README pointed to buttons a folder run never shows.
    readme = _public_docs()["README.md"]
    section = readme[readme.index("### Run ADetailer on an image"):]
    section = section[: section.index("### Manual mode")]
    assert "only while its own Generate runs" in section
    assert "Alt+Enter" in section
    assert "/sdapi/v1/interrupt" in section
    summary = next(line for line in readme.splitlines() if "Interrupt stops a folder run" in line)
    assert "Alt+Enter" in summary


def test_the_readme_reset_row_names_the_first_sampler():
    # Beta 2 puts the ADetailer sampler on the first sampler on Reset; the
    # NEW IN THIS FORK row still listed only the other exceptions to the
    # schema defaults.
    readme = _public_docs()["README.md"]
    row = readme[readme.index("\n### Reset\n"):]
    row = row[: row.index("\n### ", 1)]
    assert "puts every setting back to its default" in row
    assert "first sampler" in row
    ui_text = (_SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    assert '"ad_sampler": first_sampler' in ui_text


def test_the_readme_says_automatic1111_shows_the_reset_help_text():
    # AUTOMATIC1111 ships OptionHTML: only the OptionDiv divider is skipped
    # there, and the help text above the Reset button is shown.
    readme = _public_docs()["README.md"]
    row = next(
        line for line in readme.splitlines() if "AUTOMATIC1111" in line and "divider" in line
    )
    assert "divider/help" not in row
    assert "the help text, the button and every feature still work" in row
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    assert "divider + help block" not in source


# Debugging pass, round 12: generation pipeline, prompts and docs.


def _host_create_binary_mask(image, round=True):  # noqa: A002
    # AUTOMATIC1111 1.10 and Forge Neo modules/processing.py.
    if image.mode == "RGBA" and image.getextrema()[-1] != (255, 255):
        if round:
            image = image.split()[-1].convert("L").point(lambda x: 255 if x > 128 else 0)
        else:
            image = image.split()[-1].convert("L")
    else:
        image = image.convert("L")
    return image


def _mask_script(create_binary_mask=_host_create_binary_mask):
    from PIL import ImageChops

    from adetailer.common import ensure_pil_image

    return _load_script(
        methods={"get_image_mask"},
        Image=Image,
        ImageChops=ImageChops,
        ensure_pil_image=ensure_pil_image,
        create_binary_mask=create_binary_mask,
        images=SimpleNamespace(resize_image=lambda _mode, im, w, h: im.resize((w, h))),
        is_skip_img2img=lambda _p: False,
    ).AfterDetailerScript


def _mask_p(mask, invert):
    return SimpleNamespace(
        image_mask=mask, inpainting_mask_invert=invert, width=64, height=64,
        resize_mode=0,
    )


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("under", [0, 255])
def test_an_inpaint_mask_in_its_alpha_channel_is_read_as_the_host_reads_it(
    under, invert
):
    # A mask painted on a transparent layer (Inpaint upload, an inpaint
    # Batch mask folder, the API) holds its area in the alpha channel, which
    # the host inpaints. ADetailer read its brightness: black under the paint
    # gave no mask ("adetailer disabled"), white the whole image, so faces
    # outside the painted area were detailed too ("Inpaint not masked" swaps
    # the two).
    from PIL import ImageOps

    from adetailer.mask import is_all_black

    mask = Image.new("RGBA", (64, 64), (under, under, under, 0))
    mask.paste((under, under, under, 255), (24, 24, 40, 40))
    host = _host_create_binary_mask(mask)  # the host's init, then its invert
    if invert:
        host = ImageOps.invert(host)

    result = _mask_script().get_image_mask(_mask_p(mask, invert))

    assert result.mode == "L"
    assert result.tobytes() == host.tobytes()
    assert not is_all_black(result)
    assert (result.getbbox() == (24, 24, 40, 40)) is not invert


def test_an_inpaint_mask_without_transparency_is_read_as_before():
    from PIL import ImageChops

    grey = Image.linear_gradient("L").resize((64, 64))
    masks = [
        grey,
        grey.point(lambda x: 255 if x > 128 else 0),
        Image.merge("RGB", (grey, grey.rotate(90), grey)),
        Image.merge("RGBA", (grey, grey.rotate(90), grey, Image.new("L", (64, 64), 255))),
    ]
    script = _mask_script()
    for mask in masks:
        for invert in (False, True):
            before = mask.convert("L")  # its brightness, as before
            if invert:
                before = ImageChops.invert(before)
            result = script.get_image_mask(_mask_p(mask, invert))
            assert result.tobytes() == before.tobytes(), (mask.mode, invert)


# Debugging pass, round 13: generation pipeline, prompts and docs.


def _faint_mask():
    # White paint at about 40% opacity on a transparent layer, with a
    # feathered edge (an alpha-80 ring) and an opaque centre.
    mask = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    mask.paste((255, 255, 255, 80), (8, 8, 56, 56))
    mask.paste((255, 255, 255, 100), (24, 24, 40, 40))
    mask.paste((255, 255, 255, 255), (28, 28, 36, 36))
    return mask


@pytest.mark.parametrize("invert", [False, True])
def test_a_faint_alpha_mask_is_read_unrounded_with_soft_inpainting(invert):
    # Soft inpainting sets p.mask_round = False, so the host keeps the faint
    # alpha and soft-inpaints it. ADetailer rounded it at 128: a mask painted
    # below half opacity became all black ("adetailer disabled"), and with
    # "Whole picture" a face touching only the faint ring was dropped.
    from PIL import ImageOps

    from adetailer.mask import is_all_black

    mask = _faint_mask()
    host = _host_create_binary_mask(mask, round=False)
    assert host.getextrema() == (0, 255)
    assert host.getbbox() == (8, 8, 56, 56)
    if invert:
        host = ImageOps.invert(host)
    p = _mask_p(mask, invert)
    p.mask_round = False

    result = _mask_script().get_image_mask(p)

    assert result.mode == "L"
    assert result.tobytes() == host.tobytes()
    assert not is_all_black(result)
    assert (result.getbbox() == (8, 8, 56, 56)) is not invert


def test_a_faint_alpha_mask_is_still_rounded_without_soft_inpainting():
    # The host rounds when mask_round is True or missing (WebUI 1.6/1.7 have
    # neither mask_round nor the round argument): so does ADetailer, and a
    # host whose create_binary_mask takes no round argument keeps working.
    from PIL import ImageOps

    mask = _faint_mask()
    for invert in (False, True):
        host = _host_create_binary_mask(mask)
        assert host.getbbox() == (28, 28, 36, 36)
        if invert:
            host = ImageOps.invert(host)
        with_flag = _mask_p(mask, invert)
        with_flag.mask_round = True
        result = _mask_script().get_image_mask(with_flag)
        assert result.tobytes() == host.tobytes(), invert
        old_host = _mask_script(lambda image: _host_create_binary_mask(image))
        result = old_host.get_image_mask(_mask_p(mask, invert))
        assert result.tobytes() == host.tobytes(), invert


def test_an_opaque_or_binary_mask_is_read_the_same_with_soft_inpainting():
    from PIL import ImageChops

    grey = Image.linear_gradient("L").resize((64, 64))
    binary = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    binary.paste((0, 0, 0, 255), (24, 24, 40, 40))
    masks = [
        grey,
        Image.merge("RGB", (grey, grey.rotate(90), grey)),
        Image.merge("RGBA", (grey, grey.rotate(90), grey, Image.new("L", (64, 64), 255))),
        binary,
    ]
    script = _mask_script()
    for mask in masks:
        for invert in (False, True):
            rounded = script.get_image_mask(_mask_p(mask, invert))
            p = _mask_p(mask, invert)
            p.mask_round = False
            result = script.get_image_mask(p)
            assert result.tobytes() == rounded.tobytes(), (mask.mode, invert)
    before = ImageChops.invert(grey)  # opaque masks keep their brightness
    p = _mask_p(grey, True)
    p.mask_round = False
    assert script.get_image_mask(p).tobytes() == before.tobytes()


def _a1111_strip_comments(text):
    # AUTOMATIC1111 1.10 modules/processing_scripts/comments.py.
    text = re.sub("(^|\n)#[^\n]*(\n|$)", "\n", text)
    text = re.sub("#[^\n]*(\n|$)", "\n", text)
    return text


def _neo_strip_comments(text):
    # Forge Neo modules/processing_scripts/comments.py, with its option on.
    text = re.sub(r"\/\*.*?\*\/", "", text, flags=re.DOTALL)
    return re.sub(r"[^\S\n]*(\#|\/\/).*", "", text)


def _comments_runtime(db, strip, data=None):
    # The Comments script as the host loads it: a module named "comments.py".
    comments = SimpleNamespace(
        script_class=type("ScriptStripComments", (), {"__module__": "comments.py"}),
        module=SimpleNamespace(strip_comments=strip),
    )
    return _load_script(
        methods=_INLINE_PROMPT_METHODS,
        functions=_INLINE_PROMPT_FUNCTIONS | {"_strip_host_comments"},
        assigns=_INLINE_PROMPT_ASSIGNS,
        get_i=lambda _p: 0,
        shared=SimpleNamespace(prompt_styles=db),
        opts=SimpleNamespace(data=data or {}),
        scripts=SimpleNamespace(scripts_data=[comments] if strip else []),
    )


@pytest.mark.parametrize("ad_prompt", ["", "[PROMPT], detailed face"])
@pytest.mark.parametrize(
    ("strip", "prompt", "negative"),
    [
        (
            _a1111_strip_comments,
            "a woman\n# alt: a man\nin a park", "bad hands\n# old: extra fingers\nugly",
        ),
        (_neo_strip_comments, "a woman\n// alt: a man\nin a park", "bad hands /* old */\nugly"),
    ],
)
def test_the_selected_styles_reach_the_detailer_pass_once_with_prompt_comments(
    strip, prompt, negative, ad_prompt
):
    # The WebUI's Comments script strips the main prompts after styling them,
    # so the typed prompt with its comment never gave them back: the pass
    # took the styled main prompt and the WebUI styled it again.
    from adetailer.args import ADetailerArgs

    db = _StyleDatabase()
    styles = ["cinematic"]
    script = _comments_runtime(db, strip).AfterDetailerScript()
    p = SimpleNamespace(
        prompt=prompt, negative_prompt=negative, styles=styles,
        all_prompts=[strip(db.apply_styles_to_prompt(prompt, styles))],
        all_negative_prompts=[strip(db.apply_negative_styles_to_prompt(negative, styles))],
    )
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt=ad_prompt)

    prompts, negatives = script.get_prompt(p, args)

    # What the detailer pass gets once the host has applied the styles.
    positive = db.apply_styles_to_prompt(prompts[0], styles)
    assert positive.count("cinematic still of") == 1
    assert positive.count("35mm film") == 1
    assert "alt: a man" not in positive  # the pass does not strip comments
    assert db.apply_negative_styles_to_prompt(negatives[0], styles) == (
        p.all_negative_prompts[0]
    )
    if not ad_prompt:
        assert positive == p.all_prompts[0]


def test_prompt_comments_leave_the_styles_check_alone_without_the_comments_script(
    monkeypatch,
):
    from adetailer.args import ADetailerArgs

    monkeypatch.delitem(sys.modules, _FORGE_COMMENTS, raising=False)

    db = _StyleDatabase()
    styles = ["cinematic"]
    prompt = "a woman\n# alt: a man\nin a park"
    args = ADetailerArgs(ad_model="face_yolov8n.pt")
    p = SimpleNamespace(
        prompt=prompt, negative_prompt="", styles=styles,
        all_prompts=[db.apply_styles_to_prompt(prompt, styles)],
        all_negative_prompts=[db.apply_negative_styles_to_prompt("", styles)],
    )
    # "Enable comments" off: the main prompt keeps its comment, so does the pass.
    off = _comments_runtime(db, _a1111_strip_comments, {"enable_prompt_comments": False})
    assert off.AfterDetailerScript().get_prompt(p, args)[0] == [prompt]
    # No Comments script (WebUI before 1.8) and main prompts that the styles
    # do not give back from the typed prompt, but still wrap: the text they
    # wrap, so the host applies them once.
    p.all_prompts = [_a1111_strip_comments(p.all_prompts[0])]
    missing = _comments_runtime(db, None)
    assert missing.AfterDetailerScript().get_prompt(p, args)[0] == ["a woman\nin a park"]
    # Main prompts without the styles' text: the main prompts, as before.
    p.all_prompts = ["a woman\nin a park"]
    assert missing.AfterDetailerScript().get_prompt(p, args)[0] == p.all_prompts


@pytest.mark.parametrize(
    ("strip", "comment"),
    [(_a1111_strip_comments, "# old idea"), (_neo_strip_comments, "// old idea")],
)
def test_comments_typed_in_an_adetailer_prompt_do_not_reach_the_model(strip, comment):
    # With "Apply only selected scripts to ADetailer" on (the default) the
    # detailer pass runs without the WebUI's Comments script, so a comment
    # typed in an ADetailer prompt box reached the model as prompt text.
    from adetailer.args import ADetailerArgs

    script = _comments_runtime(None, strip).AfterDetailerScript()
    p = SimpleNamespace(
        prompt="a woman in a park", negative_prompt="ugly", styles=[],
        all_prompts=["a woman in a park"], all_negative_prompts=["ugly"],
    )
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt",
        ad_prompt=f"detailed face {comment}\n[SEP] {comment}\n[SEP] [SKIP] {comment}",
        ad_negative_prompt=f"blurry {comment}",
        ad_prompt_append=f"sharp eyes {comment}",
        ad_negative_prompt_append=f"{comment}",
    )

    prompts, negatives = script.get_prompt(p, args)

    assert len(prompts) == 3
    assert all("old idea" not in text for text in [*prompts, *negatives])
    assert prompts[0].split() == ["detailed", "face,", "sharp", "eyes"]
    # A segment with only a comment is blank: it takes the main prompt.
    assert prompts[1] == "a woman in a park, sharp eyes"
    # [SKIP] with a comment is still the control token.
    assert prompts[2] == "[SKIP]"
    assert negatives[0].split() == ["blurry"]
    # The X/Y/Z record keeps the text as typed.
    raw, _ = script.get_prompt(p, args, keep_comments=True)
    assert "old idea" in raw[0]


def test_adetailer_prompt_comments_follow_the_webui_option(monkeypatch):
    from adetailer.args import ADetailerArgs

    monkeypatch.delitem(sys.modules, _FORGE_COMMENTS, raising=False)

    p = SimpleNamespace(
        prompt="a woman", negative_prompt="", styles=[],
        all_prompts=["a woman"], all_negative_prompts=[""],
    )
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt="detailed face # note")
    # "Enable comments" off, or a WebUI without the Comments script: as typed.
    off = _comments_runtime(None, _a1111_strip_comments, {"enable_prompt_comments": False})
    assert off.AfterDetailerScript().get_prompt(p, args)[0] == ["detailed face # note"]
    missing = _comments_runtime(None, None)
    assert missing.AfterDetailerScript().get_prompt(p, args)[0] == ["detailed face # note"]


@pytest.mark.parametrize("strip", [_a1111_strip_comments, _neo_strip_comments])
def test_a_lora_commented_out_in_an_adetailer_prompt_is_not_applied(strip):
    # Issue #7: LoRAs toggled off with `#` lines in a tab's prompt were still
    # loaded, because the comment reached the model with the LoRA tag in it.
    from adetailer.args import ADetailerArgs

    script = _comments_runtime(None, strip).AfterDetailerScript()
    p = SimpleNamespace(
        prompt="a woman", negative_prompt="", styles=[],
        all_prompts=["a woman"], all_negative_prompts=[""],
    )
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt",
        ad_prompt="detailed face\n<lora:kept:1>\n# <lora:off:1>\n#<lora:off2:0.8>",
    )

    prompt = script.get_prompt(p, args)[0][0]

    assert "<lora:kept:1>" in prompt
    assert "lora:off" not in prompt


# lllyasviel Forge (since 2024-09) has no Comments script: its styles code
# imports this module and strips the comments of every pass with it.
_FORGE_COMMENTS = "modules.processing_scripts.comments"


class _ForgeStyleDatabase(_StyleDatabase):
    """lllyasviel Forge's StyleDatabase: the prompt comments go before the
    styles are merged, for the main prompts and for the detailer pass, and
    those of each style as it is merged."""

    @staticmethod
    def _merge(prompt, style):
        return _StyleDatabase._merge(prompt, _a1111_strip_comments(style).strip())

    def apply_styles_to_prompt(self, prompt, styles):
        return super().apply_styles_to_prompt(_a1111_strip_comments(prompt).strip(), styles)

    def apply_negative_styles_to_prompt(self, prompt, styles):
        return super().apply_negative_styles_to_prompt(
            _a1111_strip_comments(prompt).strip(), styles
        )


def test_adetailer_prompt_comments_are_removed_on_forge_without_the_comments_script(
    monkeypatch,
):
    # Nothing found the comments on lllyasviel Forge, so the host removed them
    # only from the prompt ADetailer had built: a box with only a comment
    # became an empty prompt and the text after a comment (append, LoRAs) or
    # a [SEP] in a comment was lost with it.
    from adetailer.args import ADetailerArgs

    monkeypatch.setitem(
        sys.modules, _FORGE_COMMENTS, SimpleNamespace(strip_comments=_a1111_strip_comments)
    )
    script = _comments_runtime(None, None).AfterDetailerScript()
    p = SimpleNamespace(
        prompt="a woman <lora:style:0.8>", negative_prompt="ugly", styles=[],
        all_prompts=["a woman <lora:style:0.8>"], all_negative_prompts=["ugly"],
    )

    def run(**kw):
        return script.get_prompt(p, ADetailerArgs(ad_model="face_yolov8n.pt", **kw))

    # A box with only a comment is blank: it takes the main prompts.
    assert run(ad_prompt="# try freckles later", ad_negative_prompt="# old") == (
        ["a woman <lora:style:0.8>"], ["ugly"],
    )
    prompts = run(ad_prompt="detailed face # subtle", ad_prompt_append="smile")[0]
    assert prompts[0].split() == ["detailed", "face,", "smile"]
    prompts = run(ad_prompt="detailed face # subtle", ad_use_main_loras=True)[0]
    assert "<lora:style:0.8>" in prompts[0]
    assert "subtle" not in prompts[0]
    assert len(run(ad_prompt="face # old [SEP] hands")[0]) == 1
    # The X/Y/Z record keeps the text as typed.
    raw = script.get_prompt(
        p, ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt="face # old"),
        keep_comments=True,
    )[0]
    assert raw == ["face # old"]
    # "Enable comments" off: as typed.
    off = _comments_runtime(None, None, {"enable_prompt_comments": False})
    assert off.AfterDetailerScript().get_prompt(
        p, ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt="face # old")
    )[0] == ["face # old"]
    # A WebUI with the Comments script (AUTOMATIC1111, Forge Neo) uses it.
    neo = _comments_runtime(None, _neo_strip_comments).AfterDetailerScript()
    assert neo.get_prompt(
        p, ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt="face // old # note")
    )[0] == ["face"]


@pytest.mark.parametrize(
    ("ad_prompt", "append", "kept"),
    [
        ("close-up, [PROMPT=eyes,beach]", "", "green eyes"),
        ("[PROMPT], detailed face", "", "detailed face"),
        ("", "smile", "smile"),
    ],
)
def test_the_main_prompt_reaches_the_pass_without_its_comments_on_forge_with_styles(
    monkeypatch, ad_prompt, append, kept
):
    # Forge's styles code strips the comments, so the typed prompt gave back
    # the styled main prompt and was used WITH its comments: the host then
    # removed the comment and everything after it on the same line.
    from adetailer.args import ADetailerArgs

    monkeypatch.setitem(
        sys.modules, _FORGE_COMMENTS, SimpleNamespace(strip_comments=_a1111_strip_comments)
    )
    db = _ForgeStyleDatabase()
    styles = ["cinematic"]
    script = _comments_runtime(db, None).AfterDetailerScript()
    typed = "a woman, beach # holiday\ngreen eyes # note"
    p = SimpleNamespace(
        prompt=typed, negative_prompt="ugly", styles=styles,
        all_prompts=[db.apply_styles_to_prompt(typed, styles)],
        all_negative_prompts=[db.apply_negative_styles_to_prompt("ugly", styles)],
    )
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_prompt=ad_prompt, ad_prompt_append=append
    )

    prompts = script.get_prompt(p, args)[0]

    # What the detailer pass gets once the host has applied the styles.
    positive = db.apply_styles_to_prompt(prompts[0], styles)
    assert kept in positive
    assert "holiday" not in positive
    assert "note" not in positive
    assert positive.count("cinematic still of") == 1


def _styled_passes(
    db, strip, typed, *, negative="", styles=("noted",), data=None, nan_first=False,
    class_prompt=None, **options,
):
    """What the model gets in each region: the real get_prompt and region
    loop, the main prompts as the host's Comments script leaves them."""
    from adetailer.args import ADetailerArgs

    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    image = Image.new("RGB", (8, 8), "white")
    mask = Image.new("L", (8, 8), 255)
    pred = SimpleNamespace(preview=image, bboxes=[], class_names=[])
    nans = type("NansException", (Exception,), {})
    styles = list(styles)
    sent = []

    def process_images(p2):
        # What the host generates with: the styles left on p2 applied.
        sent.append(
            (
                db.apply_styles_to_prompt(p2.prompt, p2.styles),
                db.apply_negative_styles_to_prompt(p2.negative_prompt, p2.styles),
                list(p2.styles),
            )
        )
        if nan_first and len(sent) == 1:
            raise nans("NaN in the first region")
        return SimpleNamespace(images=[image])

    comments = SimpleNamespace(
        script_class=type("ScriptStripComments", (), {"__module__": "comments.py"}),
        module=SimpleNamespace(strip_comments=strip),
    )
    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS | {"_postprocess_image_inner", "i2i_prompts_replace"},
        functions=_INLINE_PROMPT_FUNCTIONS | {"_strip_host_comments", "_strip_lora_tags"},
        assigns=_INLINE_PROMPT_ASSIGNS | {"_LORA_TAG_RE"},
        state=state,
        shared=SimpleNamespace(state=state, prompt_styles=db),
        opts=SimpleNamespace(data=data or {}),
        scripts=SimpleNamespace(scripts_data=[comments] if strip else []),
        time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda im, _mode: im,
        process_images=process_images,
        NansException=nans,
        ordinal=str,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[image], prompt="", negative_prompt="", styles=styles,
        close=lambda: None, denoising_strength=0.4, width=512, height=512,
    )
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [mask, mask]
    script.save_image = lambda *_args, **_kwargs: None

    def class_row(p2, *_args):
        if class_prompt:
            p2.prompt = class_prompt

    script._apply_inline_class_prompts = class_row
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    main = strip if strip and (data or {}).get("enable_prompt_comments", True) else str
    p = SimpleNamespace(
        prompt=typed, negative_prompt=negative, styles=styles,
        all_prompts=[main(db.apply_styles_to_prompt(typed, styles))],
        all_negative_prompts=[main(db.apply_negative_styles_to_prompt(negative, styles))],
        extra_generation_params={},
    )
    args = ADetailerArgs(ad_model="face_yolov8n.pt", **options)
    assert script._postprocess_image_inner(p, SimpleNamespace(image=image), args) is True
    return sent


def _noted_styles(positive, negative=""):
    db = _StyleDatabase()
    db.styles = {"noted": (positive, negative)}
    return db


_STYLE_COMMENTS = [
    (_a1111_strip_comments, "# my note"),
    (_neo_strip_comments, "# my note"),
    (_neo_strip_comments, "// my note"),
    (_neo_strip_comments, "/* my note */"),
]


@pytest.mark.parametrize("ad_prompt", ["", "[PROMPT]"])
@pytest.mark.parametrize(("strip", "comment"), _STYLE_COMMENTS)
def test_a_style_with_a_comment_reaches_the_detailer_pass_once_and_without_it(
    strip, comment, ad_prompt
):
    # The WebUI's Comments script takes the comment out of the styled main
    # prompt, so the styles never gave that prompt back: the pass took it, the
    # WebUI styled it again, and nothing took the comment out of the pass.
    db = _noted_styles(f"masterpiece {comment}", f"lowres {comment}")
    sent = _styled_passes(
        db, strip, "1girl, green eyes", negative="ugly", ad_prompt=ad_prompt
    )
    assert len(sent) == 2
    for positive, negative, styles in sent:
        assert positive.split() == "1girl, green eyes, masterpiece".split()
        assert negative.split() == "ugly, lowres".split()
        assert styles == []


@pytest.mark.parametrize("nan_first", [False, True])
@pytest.mark.parametrize(("strip", "comment"), _STYLE_COMMENTS)
def test_a_style_with_a_comment_leaves_the_tabs_own_prompt_without_it(
    strip, comment, nan_first
):
    # p2 comes again from i2i after a NaN: the second region gets the same.
    db = _noted_styles(f"masterpiece {comment}")
    sent = _styled_passes(db, strip, "1girl", ad_prompt="face", nan_first=nan_first)
    assert [text.split() for text, _negative, _styles in sent] == [
        "face, masterpiece".split()
    ] * 2


def test_a_comment_in_the_negative_part_of_a_style_stays_out_of_the_pass():
    db = _noted_styles("masterpiece", "lowres # my note")
    for positive, negative, _styles in _styled_passes(
        db, _a1111_strip_comments, "1girl", negative="ugly", ad_prompt="face"
    ):
        assert positive == "face, masterpiece"
        assert negative.split() == "ugly, lowres".split()


@pytest.mark.parametrize("ad_prompt", ["", "face"])
def test_a_style_comment_inside_the_style_keeps_the_rest_of_the_style(ad_prompt):
    db = _noted_styles("{prompt}, masterpiece # quality tags\n, 35mm film")
    positive = _styled_passes(db, _a1111_strip_comments, "1girl", ad_prompt=ad_prompt)[0][0]
    assert positive.count("masterpiece") == 1
    assert positive.count("35mm film") == 1
    assert "quality tags" not in positive


def test_a_lora_commented_out_in_a_style_is_not_loaded_by_the_pass():
    # The comment hides the tag from the main pass. The host reads the extra
    # networks from the text as it is, so the pass would load it.
    db = _noted_styles("masterpiece # <lora:old_look:1>")
    for positive, _negative, _styles in _styled_passes(
        db, _a1111_strip_comments, "1girl", ad_prompt="face"
    ):
        assert "<lora:" not in positive


def test_a_lora_typed_in_the_main_prompt_stays_when_a_style_only_comments_it():
    # The tag in the style's comment reaches no pass: it does not stand for
    # the one of the main prompt that "Use LoRAs from main prompt" brings.
    db = _noted_styles("masterpiece # <lora:look:1>")
    for positive, _negative, _styles in _styled_passes(
        db, _a1111_strip_comments, "1girl <lora:look:1>", ad_prompt="face",
        ad_use_main_loras=True,
    ):
        assert positive.count("<lora:look:1>") == 1
        assert "#" not in positive


def test_strip_loras_also_strips_the_comment_of_a_style():
    db = _noted_styles("<lora:detail:1>, masterpiece # my note")
    for positive, _negative, _styles in _styled_passes(
        db, _a1111_strip_comments, "1girl", ad_prompt="face", ad_strip_loras=True
    ):
        assert positive.split() == "face, masterpiece".split()


@pytest.mark.parametrize("ad_prompt", ["", "[PROMPT]"])
@pytest.mark.parametrize(
    ("strip", "typed"),
    [
        (_a1111_strip_comments, "a woman # holiday"),
        (_neo_strip_comments, "a woman // holiday"),
    ],
)
def test_a_style_that_adds_its_text_on_the_line_of_a_comment_is_applied_once(
    strip, typed, ad_prompt
):
    # The comment of the typed prompt took the end of the style out of the
    # main prompt, so the styles gave it back neither with nor without the
    # comment: the pass took the main prompt and the WebUI styled it again.
    db = _StyleDatabase()
    sent = _styled_passes(db, strip, typed, styles=["cinematic"], ad_prompt=ad_prompt)
    for positive, _negative, styles in sent:
        assert positive.count("cinematic still of") == 1
        assert "holiday" not in positive
        assert styles == ["cinematic"]  # no comment in the style: the host's job


@pytest.mark.parametrize("ad_prompt", ["", "face"])
def test_a_style_without_a_comment_is_left_to_the_host(ad_prompt):
    db = _noted_styles("masterpiece", "lowres")
    for positive, negative, styles in _styled_passes(
        db, _a1111_strip_comments, "1girl", negative="ugly", ad_prompt=ad_prompt
    ):
        assert positive == f"{ad_prompt or '1girl'}, masterpiece"
        assert negative == "ugly, lowres"
        assert styles == ["noted"]


def test_strip_loras_leaves_a_hash_of_a_class_row_with_a_style_without_comments():
    # A per-class prompt keeps its text as before: with no comment in the
    # styles nothing is stripped, or that "#" would take the style with it.
    db = _noted_styles("<lora:detail:1>, masterpiece")
    for positive, _negative, _styles in _styled_passes(
        db, _a1111_strip_comments, "1girl", class_prompt="face #2", ad_strip_loras=True
    ):
        assert positive == "face #2, masterpiece"


def test_a_style_comment_stays_where_the_webui_keeps_comments(monkeypatch):
    # "Enable comments" off, or a WebUI without the Comments script: the main
    # prompt keeps the comment, so does the pass, and the host styles it.
    monkeypatch.delitem(sys.modules, _FORGE_COMMENTS, raising=False)
    db = _noted_styles("masterpiece # my note")
    for strip, data in (
        (_a1111_strip_comments, {"enable_prompt_comments": False}),
        (None, None),
    ):
        for positive, _negative, styles in _styled_passes(
            db, strip, "1girl", ad_prompt="face", data=data
        ):
            assert positive == "face, masterpiece # my note"
            assert styles == ["noted"]


def test_a_style_comment_is_left_to_forge_which_strips_it_itself(monkeypatch):
    monkeypatch.setitem(
        sys.modules, _FORGE_COMMENTS, SimpleNamespace(strip_comments=_a1111_strip_comments)
    )
    db = _ForgeStyleDatabase()
    db.styles = {"noted": ("masterpiece # my note", "")}
    for positive, _negative, styles in _styled_passes(db, None, "1girl", ad_prompt="face"):
        assert positive.split() == "face, masterpiece".split()
        assert styles == ["noted"]


def test_the_applied_prompt_line_ignores_the_comments_on_forge_too(monkeypatch, capsys):
    # Issue #7 on lllyasviel Forge, which has no Comments script.
    monkeypatch.setitem(
        sys.modules, _FORGE_COMMENTS, SimpleNamespace(strip_comments=_a1111_strip_comments)
    )
    runtime = _load_script(
        methods={"compare_prompt"}, ordinal=str, suffix=_ui_suffix(),
        opts=SimpleNamespace(data={}), scripts=SimpleNamespace(scripts_data=[]),
    )

    runtime.AfterDetailerScript.compare_prompt(
        {"ADetailer prompt": "detailed face # subtle"},
        SimpleNamespace(all_prompts=["detailed face"], all_negative_prompts=[""]),
    )

    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("tab", "expected"),
    [
        # An API request without a preprocessor: the backend picks the default.
        ({"ad_model": "face_yolov8n.pt", "ad_controlnet_model": "control_openpose"}, None),
        # "None" sent on purpose (the UI always sends the module) stays.
        ({"ad_model": "face_yolov8n.pt", "ad_controlnet_model": "control_openpose",
          "ad_controlnet_module": "None"}, "None"),
        ({"ad_model": "face_yolov8n.pt", "ad_controlnet_model": "control_openpose",
          "ad_controlnet_module": "openpose_hand"}, "openpose_hand"),
    ],
)
def test_an_api_request_without_a_controlnet_preprocessor_gets_the_default(tab, expected):
    # On Forge, Forge Neo and reForge the missing module was read as "None",
    # so the ControlNet model ran on the raw crop.
    from adetailer.args import ADetailerArgs

    calls = []
    runtime = _load_script(methods={"update_controlnet_args"})
    script = runtime.AfterDetailerScript()
    script.controlnet_ext = SimpleNamespace(
        cn_available=True,
        update_scripts_args=lambda _p, **kwargs: calls.append(kwargs),
    )

    script.update_controlnet_args(SimpleNamespace(), ADetailerArgs(**tab))
    # A sequential class pass copies the tab: still a missing module.
    script.update_controlnet_args(
        SimpleNamespace(), ADetailerArgs(**tab).copy(update={"ad_model_classes": "face"})
    )

    assert [c["module"] for c in calls] == [expected, expected]
    assert calls[0]["model"] == "control_openpose"


_INSTALLED = {"face_yolov8n.pt": "face_yolov8n.pt", "hand_yolov8n.pt": "hand_yolov8n.pt"}


@pytest.mark.parametrize(
    ("tabs", "enabled", "kept", "dropped"),
    [
        # Only a detector that is not installed here.
        ((("face_yolov9c.pt", "face"),), None, set(), {"ADetailer model"}),
        ((("顔_yolov8n.pt", "face"),), None, set(), {"ADetailer model"}),
        # An installed tab still switches ADetailer on and keeps its detector.
        (
            (("face_yolov9c.pt", "face"), ("hand_yolov8n.pt", "")),
            "True", {"ADetailer model 2nd"}, {"ADetailer model"},
        ),
        (
            (("face_yolov8n.pt", "face"), ("hand_yolov9c.pt", "")),
            "True", {"ADetailer model"}, {"ADetailer model 2nd"},
        ),
        # Unchanged: every detector installed.
        ((("face_yolov8n.pt", "face"),), "True", {"ADetailer model"}, set()),
    ],
)
def test_pasting_a_detector_that_is_not_installed_leaves_its_tab_and_adetailer_off(
    capsys, tabs, enabled, kept, dropped
):
    # PNG Info or Send to on an image made with a detector missing here
    # switched ADetailer and that tab on with a detector the dropdown does not
    # have: Generate then failed that tab and every later one ("not found").
    from adetailer.args import ADetailerArgs

    params = _infotext(
        *(ADetailerArgs(ad_model=m, ad_model_classes=c, ad_prompt="a face") for m, c in tabs)
    )

    _paste_callback(model_mapping=dict(_INSTALLED))._clear_missing_class_prompts("", params)

    assert params.get("ADetailer enable") == enabled
    assert kept <= set(params)
    assert not dropped & set(params)
    # The rest of the tab is pasted, as Load applies the rest of a preset.
    # Without its detector key, and with "ADetailer version" there, the paste
    # handlers in aaaaaa/ui.py leave the tab's detector and class filter as
    # they are and switch the tab off.
    assert params["ADetailer prompt"] == "a face"
    assert "ADetailer version" in params
    out = capsys.readouterr().out
    assert out.isascii()
    assert out.count("is not installed") == len(dropped)
    # The folders were read again for the missing detector, without errors.
    assert "couldn't read the detector folders" not in out


def _detector_folders(fresh):
    # get_models as the folders are now; records whether it went online,
    # and in get_models.dirs the folders it was asked to read.
    calls = []

    def get_models(*dirs, huggingface=True):
        calls.append(huggingface)
        get_models.dirs.append(dirs)
        if isinstance(fresh, BaseException):
            raise fresh
        return OrderedDict(fresh)

    get_models.dirs = []
    return get_models, calls


def test_a_detector_added_while_the_webui_runs_is_found(tmp_path, capsys):
    # Issue #8: a detector copied into the folders after the start failed
    # Generate ("not found") until a restart or Settings > Reload UI.
    mapping = OrderedDict([("face_yolov8n.pt", "a/face_yolov8n.pt")])
    get_models, calls = _detector_folders(
        [("face_yolov8n.pt", "a/face_yolov8n.pt"), ("new.pt", "b/new.pt")]
    )
    runtime = _load_script(
        methods={"get_ad_model"},
        model_mapping=mapping,
        get_models=get_models,
        adetailer_dir=tmp_path,
        shared=SimpleNamespace(opts=SimpleNamespace(data={"ad_extra_models_dir": "x|y"})),
    )
    runtime._XYZ_MODEL_LIST[:] = ["None", "face_yolov8n.pt"]

    assert runtime.AfterDetailerScript().get_ad_model("new.pt") == "b/new.pt"
    # Read again without the network, into the same dict the UI and the API
    # hold, and into the X/Y/Z axes' list.
    assert calls == [False]
    # The extra folders of the setting are read again too, as at startup.
    assert get_models.dirs == [(tmp_path, "x", "y")]
    assert runtime.model_mapping is mapping
    assert list(mapping) == ["face_yolov8n.pt", "new.pt"]
    assert runtime._XYZ_MODEL_LIST == ["None", "face_yolov8n.pt", "new.pt"]
    # A known detector does not read the folders.
    runtime.AfterDetailerScript().get_ad_model("face_yolov8n.pt")
    assert calls == [False]
    with pytest.raises(ValueError, match="not found"):
        runtime.AfterDetailerScript().get_ad_model("typo.pt")


def test_a_detector_removed_while_the_webui_runs_leaves_the_list(tmp_path):
    # A detector deleted from the folders leaves the menu and the X/Y/Z axes
    # after the 🔄: kept, Generate would load a file that is gone.
    mapping = OrderedDict(
        [("face_yolov8n.pt", "a/face_yolov8n.pt"), ("old.pt", "b/old.pt")]
    )
    get_models, _calls = _detector_folders([("face_yolov8n.pt", "a/face_yolov8n.pt")])
    runtime = _load_script(
        methods={"get_ad_model"},
        model_mapping=mapping,
        get_models=get_models,
        adetailer_dir=tmp_path,
        shared=SimpleNamespace(opts=SimpleNamespace(data={})),
    )
    runtime._XYZ_MODEL_LIST[:] = ["None", "face_yolov8n.pt", "old.pt"]

    assert runtime.refresh_model_mapping() == ["face_yolov8n.pt"]
    assert runtime.model_mapping is mapping
    assert list(mapping) == ["face_yolov8n.pt"]
    assert runtime._XYZ_MODEL_LIST == ["None", "face_yolov8n.pt"]
    with pytest.raises(ValueError, match="not found"):
        runtime.AfterDetailerScript().get_ad_model("old.pt")


def test_a_failed_folder_read_keeps_the_detector_list(tmp_path, capsys):
    mapping = OrderedDict([("face_yolov8n.pt", "a/face_yolov8n.pt")])
    get_models, _calls = _detector_folders(OSError("disk"))
    runtime = _load_script(
        methods={"get_ad_model"},
        model_mapping=mapping,
        get_models=get_models,
        adetailer_dir=tmp_path,
        shared=SimpleNamespace(opts=SimpleNamespace(data={})),
    )

    assert runtime.refresh_model_mapping() == ["face_yolov8n.pt"]
    # No extra folders set: only the detector folder (as at startup).
    assert get_models.dirs == [(tmp_path, "")]
    assert list(mapping) == ["face_yolov8n.pt"]
    assert "couldn't read the detector folders again" in capsys.readouterr().out


def test_a_detector_replaced_by_one_of_the_same_name_gets_its_new_classes(tmp_path):
    # The class names are kept per path for the session: after the 🔄 a
    # detector replaced by a file of the same name kept the old names, and a
    # class filter "hand" picked the id of another class of the new model.
    from adetailer.classes import get_model_class_names, resolve_class_ids

    pt = tmp_path / "parts.pt"
    pt.write_bytes(b"x")
    sidecar = tmp_path / "parts.names.json"
    sidecar.write_text('["face", "hand"]', encoding="utf-8")
    mapping = OrderedDict([("parts.pt", str(pt))])

    def runtime_with(fresh):
        get_models, _calls = _detector_folders(fresh)
        return _load_script(
            functions={"refresh_model_mapping"},
            assigns={"_XYZ_MODEL_LIST"},
            model_mapping=mapping,
            get_models=get_models,
            get_model_class_names=get_model_class_names,
            adetailer_dir=tmp_path,
            shared=SimpleNamespace(opts=SimpleNamespace(data={})),
        )

    get_model_class_names.cache_clear()
    try:
        assert resolve_class_ids(str(pt), ["hand"]) == [1]
        sidecar.write_text('["eyes", "mouth", "hand"]', encoding="utf-8")
        # A failed folder read changes nothing, the names neither.
        runtime_with(OSError("disk")).refresh_model_mapping()
        assert get_model_class_names(str(pt)) == ["face", "hand"]

        runtime_with([("parts.pt", str(pt))]).refresh_model_mapping()

        assert get_model_class_names(str(pt)) == ["eyes", "mouth", "hand"]
        assert resolve_class_ids(str(pt), ["hand"]) == [2]
    finally:
        get_model_class_names.cache_clear()


def test_reload_ui_reads_the_class_names_again(tmp_path):
    # Settings → Reload UI runs this file again but keeps the adetailer
    # package, and with it the class names read before: a detector replaced
    # by a file of the same name kept its old names until the 🔄 or a
    # restart, and a class filter "hand" picked another class of the new one.
    from adetailer.classes import get_model_class_names, resolve_class_ids

    pt = tmp_path / "parts.pt"
    pt.write_bytes(b"x")
    sidecar = tmp_path / "parts.names.json"
    sidecar.write_text('["face", "hand"]', encoding="utf-8")
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    assigned = [
        getattr(node.targets[0], "id", "") if isinstance(node, ast.Assign) else None
        for node in tree.body
    ]
    startup = tree.body[
        assigned.index("no_huggingface"):assigned.index("txt2img_submit_button")
    ]
    code = compile(
        ast.fix_missing_locations(ast.Module(body=startup, type_ignores=[])),
        str(_SCRIPT_PATH), "exec",
    )

    def load_scripts():
        namespace = {
            "Path": Path,
            "cmd_opts": SimpleNamespace(),
            "paths": SimpleNamespace(models_path=str(tmp_path)),
            "safe_mkdir": lambda path: None,
            "shared": SimpleNamespace(opts=SimpleNamespace(data={})),
            "get_models": lambda *dirs, huggingface: OrderedDict([("parts.pt", str(pt))]),
            "get_model_class_names": get_model_class_names,
        }
        exec(code, namespace)
        return namespace

    get_model_class_names.cache_clear()
    try:
        load_scripts()  # the WebUI's start, nothing read yet
        assert resolve_class_ids(str(pt), ["hand"]) == [1]
        sidecar.write_text('["eyes", "mouth", "hand"]', encoding="utf-8")

        assert load_scripts()["model_mapping"] == {"parts.pt": str(pt)}

        assert get_model_class_names(str(pt)) == ["eyes", "mouth", "hand"]
        assert resolve_class_ids(str(pt), ["hand"]) == [2]
    finally:
        get_model_class_names.cache_clear()


def test_start_gives_get_models_the_model_folder_first():
    # A built-in model downloaded for the first time is saved in the first
    # folder given to get_models: models/adetailer, before the extra folders.
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    assert 'adetailer_dir = Path(paths.models_path, "adetailer")\n' in source
    assert "model_mapping = get_models(\n    adetailer_dir,\n" in source


def test_the_refresh_button_is_given_the_folder_read():
    # Without refresh_models the 🔄 only lists the names already in memory,
    # and a detector copied into the folders stays missing (issue #8).
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    call = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "WebuiInfo"
    )
    keywords = {k.arg: ast.unparse(k.value) for k in call.keywords}
    assert keywords.get("refresh_models") == "refresh_model_mapping"
    assert keywords.get("model_mapping") == "model_mapping"


def test_public_docs_describe_the_refresh_button_and_the_prompt_line_as_they_work():
    # Beta 3's notes said the 🔄 has no hover text on a translated interface
    # (its English tooltip is kept), that a Prompt S/R alone prints the
    # "applied 1st ad_prompt" line (the saved prompt already has it), and the
    # troubleshooting entry still asked for a restart after adding a detector.
    docs = _public_docs()
    readme, changelog = docs["README.md"], docs["CHANGELOG.md"]
    beta3 = changelog[: changelog.index("## v26.2.0+plus.9.beta.2")]
    tooltips = (_SCRIPT_PATH.parents[1] / "javascript" / "button-tooltips.js").read_text(
        encoding="utf-8"
    )

    assert "adetailer_ad_model_refresh" in tooltips
    for text in (readme, beta3):
        assert "no hover text on a translated" not in text
        assert "without a hover text on a translated" not in text
    assert "hover text stays in English on a translated interface" in beta3
    assert "hover text stays in English on a translated interface" in readme
    assert "a Prompt S/R or the text appended" not in beta3
    assert "such as `[SEP]`, a wildcard or the text appended to it" in beta3
    folder = next(
        line for line in readme.splitlines()
        if line.startswith("- The file must be in `models/adetailer`")
    )
    assert "click 🔄" in folder
    # The class-name file is read again after the 🔄 too, and the beta 3
    # notes, the users' requests table and the features list name the 🔄.
    sidecar = next(
        line for line in readme.splitlines()
        if line.startswith("- Class names are looked up once per session")
    )
    assert "🔄" in sidecar
    fixed = readme.split("#### Fixed in plus.9 beta 3", 1)[1].split("\n### ", 1)[0]
    assert ".zip" in fixed
    assert any(
        line.startswith("| [#8](https://github.com/xXIlRizzoXx/adetailer-ultimate/issues/8)")
        for line in readme.splitlines()
    )
    assert any(
        line.startswith("| [#7](https://github.com/xXIlRizzoXx/adetailer-ultimate/issues/7)")
        and "(#prompts)" in line
        for line in readme.splitlines()
    )
    # The extra model folders are read again by the 🔄 and by an unknown
    # detector name, not only by Reload UI.
    reset = next(
        line for line in readme.splitlines()
        if line.startswith("| 🔄 Reset ADetailer settings to defaults")
    )
    assert "extra model folders change only after" not in reset
    assert "🔄" in reset.split("Max tabs", 1)[1]
    features = readme.split("### Detection and classes", 1)[1].split("\n### ", 1)[0]
    assert "🔄" in features


def test_pasting_a_detector_added_while_the_webui_runs_keeps_it(tmp_path, capsys):
    from adetailer.args import ADetailerArgs

    mapping = OrderedDict(_INSTALLED)
    get_models, _calls = _detector_folders([*_INSTALLED.items(), ("face_yolov9c.pt", "b")])
    params = _infotext(ADetailerArgs(ad_model="face_yolov9c.pt", ad_prompt="a face"))

    _paste_callback(
        model_mapping=mapping, get_models=get_models, adetailer_dir=tmp_path
    )._clear_missing_class_prompts("", params)

    assert params["ADetailer model"] == "face_yolov9c.pt"
    assert "is not installed" not in capsys.readouterr().out


def test_the_applied_prompt_line_leaves_out_a_prompt_that_only_lost_its_comments(capsys):
    # With the comments removed from the ADetailer prompts (plus.9 beta 1),
    # every pass printed "applied 1st ad_prompt: '...\n\n...'" for a prompt
    # that differed only by the user's own notes (issue #7).
    comments = SimpleNamespace(
        script_class=type("ScriptStripComments", (), {"__module__": "comments.py"}),
        module=SimpleNamespace(strip_comments=_neo_strip_comments),
    )
    runtime = _load_script(
        methods={"compare_prompt"}, ordinal=str, suffix=_ui_suffix(),
        opts=SimpleNamespace(data={}), scripts=SimpleNamespace(scripts_data=[comments]),
    )
    typed = {
        "ADetailer prompt": "<lora:a:1>\n# <lora:b:1>\ndetailed face",
        "ADetailer negative prompt": "blurry // old",
    }

    runtime.AfterDetailerScript.compare_prompt(
        typed, SimpleNamespace(all_prompts=["<lora:a:1>\n\ndetailed face"],
                               all_negative_prompts=["blurry"]),
    )
    assert capsys.readouterr().out == ""

    # Any other change is still printed.
    runtime.AfterDetailerScript.compare_prompt(
        typed, SimpleNamespace(all_prompts=["<lora:a:1>\n\ndetailed face, sharp eyes"],
                               all_negative_prompts=["blurry"]),
    )
    out = capsys.readouterr().out
    assert "ad_prompt: '<lora:a:1>\\n\\ndetailed face, sharp eyes'" in out
    assert "ad_negative_prompt" not in out


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        # A tab with empty prompts: the parameters have neither key.
        ({}, []),
        ({"ADetailer negative prompt": "sharp"}, []),
        ({"ADetailer negative prompt": "blurry"}, ["ad_negative_prompt"]),
        ({"ADetailer prompt": "face, sharp"}, []),
        ({"ADetailer prompt": "face"}, ["ad_prompt"]),
    ],
    ids=["no-prompts", "negative-same", "negative-changed", "prompt-same", "prompt-changed"],
)
def test_the_applied_prompt_line_skips_a_prompt_the_tab_does_not_have(typed, expected, capsys):
    # This runs after every region: a missing key must not fail the region.
    runtime = _load_script(
        methods={"compare_prompt"}, ordinal=str, suffix=_ui_suffix(),
        opts=SimpleNamespace(data={}), scripts=SimpleNamespace(scripts_data=[]),
    )

    runtime.AfterDetailerScript.compare_prompt(
        typed, SimpleNamespace(all_prompts=["face, sharp"], all_negative_prompts=["sharp"]),
    )

    out = capsys.readouterr().out
    assert [
        name for name in ("ad_prompt", "ad_negative_prompt") if f" {name}: " in out
    ] == expected


def _readme_section(start, end):
    readme = _public_docs()["README.md"]
    section = readme[readme.index(start):]
    return section[: section.index(end)]


def test_the_readme_says_which_base_settings_a_standalone_run_uses():
    # There is no main generation to take them from: without the tab's "Use
    # separate ..." options every region gets the values below, which burn a
    # guidance-distilled or few-step checkpoint, and no text said so.
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    run = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "run_detailer_on_image"
    )
    # The base values: `steps, cfg_scale, scheduler = 28, 7.0, "Automatic"`.
    shell = {}
    for node in ast.walk(run):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Tuple)
            and isinstance(node.value, ast.Tuple)
        ):
            names = [getattr(t, "id", "") for t in node.targets[0].elts]
            constant = all(isinstance(v, ast.Constant) for v in node.value.elts)
            if names[:2] == ["steps", "cfg_scale"] and constant:
                shell = {
                    name: value.value
                    for name, value in zip(names, node.value.elts)
                    if isinstance(value, ast.Constant)
                }
    assert {"steps", "cfg_scale"} <= set(shell)
    section = _readme_section("### Run ADetailer on an image", "### Manual mode")
    assert f"{shell['steps']} steps" in section
    assert f"CFG scale {shell['cfg_scale']:g}" in section
    for option in ("Use separate steps", "Use separate CFG scale", "Use separate sampler"):
        assert f'"{option}"' in section
    # And the values a Flux model gets instead (issue #9).
    tree_flux = next(
        node.value for node in tree.body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "_FLUX_STANDALONE"
    )
    flux = ast.literal_eval(tree_flux)
    assert f"{flux['steps']} steps, CFG scale {flux['cfg_scale']:g}, {flux['sampler']}" in section
    assert f"the {flux['scheduler']} scheduler" in section


def test_the_troubleshooting_tells_the_base_settings_of_beta_3():
    # "Problems and fixes" still gave only the values of before beta 3 and
    # told to tick the "Use separate ..." options for Flux dev, while Forge
    # Neo now takes its preset and a Flux model gets Forge's Flux values.
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    flux = ast.literal_eval(next(
        node.value for node in tree.body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "_FLUX_STANDALONE"
    ))
    section = _readme_section("### Existing images and folder runs", "\n\n### ")
    bullet = next(
        line for line in section.splitlines()
        if line.startswith("- Steps, CFG scale and sampler come from")
    )
    assert "28 steps, CFG scale 7" in bullet
    assert "From plus.10, on Forge Neo" in bullet
    assert "preset in Settings for the family of its model" in bullet
    assert f"{flux['steps']} steps, CFG scale {flux['cfg_scale']:g}, {flux['sampler']}" in bullet
    assert f"the {flux['scheduler']} scheduler" in bullet
    assert "(#run-adetailer-on-an-image)" in bullet
    assert "Flux dev" not in bullet
    assert "AUTOMATIC1111 and reForge" in bullet


def test_the_readme_tells_the_preset_distilled_cfg_of_a_run_with_a_tab_checkpoint():
    # With a separate checkpoint a generation keeps the default Distilled CFG
    # 3.5, but "Run ADetailer on an image" on Forge Neo passes the one of the
    # preset (get_i2i_p, _ad_standalone): the two general sentences said 3.5.
    lines = _public_docs()["README.md"].splitlines()
    for words in ("it uses the default, 3.5", "it uses the WebUI's default, 3.5"):
        line = next(line for line in lines if words in line)
        sentence = line[line.index(words):].split(". ")[0]
        assert 'except in "Run ADetailer on an image" on Forge Neo' in sentence
        assert "Distilled CFG (Shift) of the preset" in sentence
        assert "(#run-adetailer-on-an-image)" in sentence
        # The family of a tab checkpoint is read from its header alone (SD
        # 1.5, SDXL, Flux): any other gets no preset, so no Shift either.
        assert "when that preset has one" in sentence
        assert "the tab's checkpoint when it has one" not in sentence
    run = _readme_section("### Run ADetailer on an image", "### Manual mode")
    assert "the Distilled CFG (Shift) of its preset reaches the pass too" in run


def test_the_notes_say_whose_preset_gives_the_shift_with_a_tab_checkpoint():
    # A tab checkpoint the WebUI does not list runs as the main model, so the
    # Shift comes from the main model's preset, not from that checkpoint's
    # family, as the note made after beta 3 said.
    development = _after_beta3_changelog_section(_public_docs()["CHANGELOG.md"])
    line = next(
        s for s in development.splitlines()
        if s.startswith("- **With the tab's own checkpoint, the Distilled CFG (Shift) of the preset")
    )
    assert "read it from the preset of that checkpoint's family, as" not in line
    assert (
        "read it from the preset it takes its values from (that checkpoint's "
        "family, or the main model's when the WebUI does not list that checkpoint "
        "and runs the main model instead, as in the entry above)"
    ) in line
    # With the WebUI's settings frozen the Shift already reached the pass in
    # beta 3: only a checkpoint the WebUI does not list is meant here.
    assert "runs instead, as in the entry above" not in line

    runtime = _load_script(
        functions={"_standalone_family", "_img2img_preset_values"},
        assigns={"_NEO_PRESETS", "_PRESET_I2I_OPTIONS", "_FLUX_STANDALONE"},
        _own_checkpoint=lambda _args: "xl-model.safetensors",
        _model_file_facts=lambda path: {"tab-file": ("sdxl", None)}.get(path),
        _main_model_family=lambda: "flux",
        _setting_frozen=lambda _key: False,
        opts=SimpleNamespace(flux_i2i_dcfg=2.5, xl_i2i_dcfg=4.0),
        modules=SimpleNamespace(sd_models=SimpleNamespace(checkpoint_aliases={})),
    )
    # Not listed: the main Flux model runs and its preset gives the Shift.
    family = runtime._standalone_family(SimpleNamespace())
    assert family == "flux"
    assert runtime._img2img_preset_values(family)["distilled_cfg_scale"] == 2.5
    # Listed: the tab's own SDXL checkpoint and its family's preset.
    runtime.modules.sd_models.checkpoint_aliases = {
        "xl-model.safetensors": SimpleNamespace(filename="tab-file"),
    }
    family = runtime._standalone_family(SimpleNamespace())
    assert family == "sdxl"
    assert runtime._img2img_preset_values(family)["distilled_cfg_scale"] == 4.0


def test_the_readme_says_when_the_styles_still_reach_the_pass_twice():
    # When another extension rewrites the main prompts (wildcards), the
    # styles do not give them back and the pass keeps the old behaviour,
    # as the CHANGELOG says; three README passages promised "once" anyway.
    docs = _public_docs()
    readme, changelog = docs["README.md"], docs["CHANGELOG.md"]
    lines = readme.splitlines()
    row = next(line for line in lines if line.startswith("| ADetailer prompt, ADetailer negative prompt |"))
    loras = next(line for line in lines if "A LoRA that a selected Style adds is not merged" in line)
    summary = next(line for line in lines if "reach the detailer pass once" in line)
    summary = summary[summary.index("reach the detailer pass once"):][:300]
    lora_fix = next(
        line for line in changelog.splitlines()
        if line.startswith('- **With "Use LoRAs from main prompt", a LoRA from a selected Style')
    )
    for text in (row, loras, summary, lora_fix):
        assert "rewrites the main prompts" in text


def test_the_readme_states_the_preset_name_rule_the_code_applies():
    # The README allowed any printable name without path separators or
    # quotes, but ":", "%", "=" and most other symbols are refused.
    import string

    from adetailer import presets

    readme = _public_docs()["README.md"]
    line = next(line for line in readme.splitlines() if line.startswith("- **Save:**"))
    assert "printable, no path separators or quotes" not in line
    listed = set(re.search(r"spaces and `([^`]+)`", line).group(1).split())
    assert len(listed) > 10
    for ch in string.punctuation:
        assert presets.is_valid_name(f"face{ch}v2") is (ch in listed), ch
    assert presets.is_valid_name("face v2")
    assert presets.is_valid_name("x" * 80)
    assert not presets.is_valid_name("x" * 81)


def test_the_beta_1_notes_name_only_reforges_gradio_4_branches_for_the_reset_regression():
    # The cause is Gradio 4, and reForge's main branch runs Gradio 3.
    changelog = _public_docs()["CHANGELOG.md"]
    bullet = next(
        line for line in changelog.splitlines()
        if line.startswith('- **"Reset every tab" reset only the first tab')
    )
    assert "Forge Neo and reForge**" not in bullet
    assert "reForge's Gradio 4 branches" in bullet
    assert "reForge's main branch (Gradio 3)" in bullet


def test_the_readme_says_that_comments_typed_in_an_adetailer_prompt_reach_the_model():
    # The detailer pass keeps only these scripts by default, and not the
    # WebUI's Comments script, which removes the comments of the main prompt.
    # In plus.8 the comments typed in the ADetailer prompts therefore reached
    # the model; from plus.9 beta 1 ADetailer removes them itself, and the
    # README note says both.
    from adetailer.args import BUILTIN_SCRIPT, SCRIPT_DEFAULT

    kept = {name.strip() for name in f"{SCRIPT_DEFAULT},{BUILTIN_SCRIPT}".split(",")}
    assert "comments" not in kept
    readme = _public_docs()["README.md"]
    note = next(line for line in readme.splitlines() if line.startswith("Prompt comments ("))
    assert '"Apply only selected scripts to ADetailer"' in note
    assert '"Script names to apply to ADetailer"' in note
    assert "append text" in note
    fixed, plus8 = note.split("In plus.8,", 1)
    assert "From plus.9, comments typed in the ADetailer prompt" in fixed
    assert "are removed too" in fixed
    assert "their text reaches the model" in plus8


@pytest.mark.parametrize("saved_names", [None, "dynamic_prompting", ""])
def test_the_detailer_pass_keeps_reforges_advanced_model_sampling_scripts(saved_names):
    # With "Apply only selected scripts to ADetailer" on, reForge's Advanced
    # Model Sampling script was dropped from the detailer pass, so a
    # v-prediction or flow model came out broken there. It is now always
    # kept, also when the user saved their own list of script names, and the
    # other scripts are still filtered as before.
    from adetailer.args import BUILTIN_SCRIPT, SCRIPT_DEFAULT

    data = {"ad_only_selected_scripts": True}
    if saved_names is not None:
        data["ad_script_names"] = saved_names
    runtime = _load_script(
        methods={"script_filter", "script_args_copy"},
        copy=copy,
        opts=SimpleNamespace(data=data),
        SCRIPT_DEFAULT=SCRIPT_DEFAULT,
        BUILTIN_SCRIPT=BUILTIN_SCRIPT,
    )
    files = [
        "ext/reForge-advanced_model_sampling/scripts/advanced_model_sampling_script.py",
        "ext/reForge-advanced_model_sampling_backported/scripts/"
        "advanced_model_sampling_script_backported.py",
        "ext/some-extension/scripts/some_other_script.py",
        "ext/sd-dynamic-prompts/scripts/dynamic_prompting.py",
    ]
    runner = SimpleNamespace(
        alwayson_scripts=[SimpleNamespace(filename=name) for name in files]
    )
    p = SimpleNamespace(scripts=runner, script_args=[])
    args = SimpleNamespace(ad_controlnet_model="None")

    filtered, _ = runtime.AfterDetailerScript().script_filter(p, args)

    kept = [Path(s.filename).stem for s in filtered.alwayson_scripts]
    assert "advanced_model_sampling_script" in kept
    assert "advanced_model_sampling_script_backported" in kept
    assert "some_other_script" not in kept
    assert ("dynamic_prompting" in kept) is (saved_names != "")
    assert len(runner.alwayson_scripts) == len(files)


def _script_filter_of(only_selected=True):
    """script_filter, with "Apply only selected scripts to ADetailer"
    `only_selected` and Soft Inpainting as the only script named."""
    from adetailer.args import BUILTIN_SCRIPT

    runtime = _load_script(
        methods={"script_filter", "script_args_copy"},
        copy=copy,
        opts=SimpleNamespace(data={
            "ad_only_selected_scripts": only_selected,
            "ad_script_names": "soft_inpainting",
        }),
        SCRIPT_DEFAULT="soft_inpainting",
        BUILTIN_SCRIPT=BUILTIN_SCRIPT,
    )

    def run(runner):
        p = SimpleNamespace(scripts=runner, script_args=[])
        args = SimpleNamespace(ad_controlnet_model="None")
        return runtime.AfterDetailerScript().script_filter(p, args)

    return run


@pytest.mark.parametrize("only_selected", [True, False])
def test_the_detailer_pass_runner_has_its_own_script_cache(only_selected):
    # The copy of the runner the detailer pass runs shared the host's cache
    # of ordered scripts (callback_map) with the main runner: it now has its
    # own, as the runner without Dynamic Prompts, and the main one keeps its.
    runner = _PassRunner(["soft_inpainting", "some_other_script"])
    runner.process(SimpleNamespace(prompt="", negative_prompt=""))
    cache = runner.callback_map
    before = dict(cache)

    filtered, _ = _script_filter_of(only_selected)(runner)
    filtered.process(SimpleNamespace(prompt="face", negative_prompt=""))

    assert filtered.callback_map is not cache
    assert runner.callback_map is cache
    assert cache == before


def test_a_stale_script_cache_of_the_same_length_is_not_run_by_the_pass():
    # The cache compares only the number of scripts: an entry of one script
    # left by another copy ran that script instead of the pass's own.
    stale = _PassScript("extensions/stale/scripts/stale.py")
    runner = _PassRunner(
        ["soft_inpainting", "some_other_script"],
        callback_map={"script_process": (1, [stale])},
    )

    filtered, _ = _script_filter_of()(runner)

    assert filtered.process(SimpleNamespace(prompt="face", negative_prompt="")) == [
        "soft_inpainting"
    ]
    assert stale.seen == []


def test_the_script_cache_guard_adds_nothing_to_a_runner_without_one():
    # A WebUI whose runner has no cache gets none, and a pass without a
    # runner still runs without scripts.
    runner = SimpleNamespace(
        alwayson_scripts=[SimpleNamespace(filename="ext/x/scripts/soft_inpainting.py")]
    )
    filtered, _ = _script_filter_of()(runner)
    assert not hasattr(filtered, "callback_map")
    assert _script_filter_of()(None) == (None, [])


def test_network_hashes_of_a_detailer_pass_join_the_images_without_repeats():
    params = {"Lora hashes": "style: aaa111, detail: bbb222", "Steps": 20}
    pass_params = {
        "Lora hashes": "detail: bbb222, eyes: ccc333",
        "TI hashes": "bad_hands: ddd444",
    }

    record = merge_network_hashes(params, pass_params)

    assert params == {
        "Lora hashes": "style: aaa111, detail: bbb222, eyes: ccc333",
        "TI hashes": "bad_hands: ddd444",
        "Steps": 20,
    }
    # The same pass again (another region, another tab) adds nothing.
    record = merge_network_hashes(params, dict(pass_params), record)
    assert params["Lora hashes"] == "style: aaa111, detail: bbb222, eyes: ccc333"
    # A pass without hashes, or a WebUI that writes none, changes nothing.
    before = dict(params)
    record = merge_network_hashes(params, {"Steps": 30}, record)
    assert params == before
    # A second tab on the same image with another LoRA joins too, and the
    # record keeps the host's own hashes, not those of the first tab.
    record = merge_network_hashes(params, {"Lora hashes": "hands: eee555"}, record)
    assert params["Lora hashes"] == "style: aaa111, detail: bbb222, eyes: ccc333, hands: eee555"

    # The next image of the batch starts from the host's own hashes again.
    restore_network_hashes(params, record)
    assert params == {"Lora hashes": "style: aaa111, detail: bbb222", "Steps": 20}


def test_restoring_network_hashes_keeps_what_the_host_wrote_since():
    params = {"Lora hashes": "style: aaa111"}
    record = merge_network_hashes(params, {"Lora hashes": "eyes: ccc333"})
    params["Lora hashes"] = "other: eee555"  # the next batch's own LoRA

    restore_network_hashes(params, record)
    assert params == {"Lora hashes": "other: eee555"}
    # A record of another dict (an earlier job) never touches this one.
    other = {"Lora hashes": "style: aaa111, eyes: ccc333"}
    restore_network_hashes(other, merge_network_hashes({}, {"Lora hashes": "x: 1"}))
    assert other == {"Lora hashes": "style: aaa111, eyes: ccc333"}
    # The first pass of a new job starts its own record: the one left by the
    # last pass of the earlier job is for that job's dict.
    old = {"Lora hashes": "style: aaa111"}
    record = merge_network_hashes(old, {"Lora hashes": "eyes: ccc333"})
    new = {"Lora hashes": "other: eee555"}
    record = merge_network_hashes(new, {"Lora hashes": "hands: fff666"}, record)
    assert new == {"Lora hashes": "other: eee555, hands: fff666"}
    restore_network_hashes(new, record)
    assert new == {"Lora hashes": "other: eee555"}
    assert old == {"Lora hashes": "style: aaa111, eyes: ccc333"}


def test_a_lora_used_only_in_the_adetailer_prompt_reaches_the_saved_hashes():
    # The host lists in "Lora hashes" / "TI hashes" only the networks of the
    # main prompt, so a LoRA or an embedding used only in an ADetailer prompt
    # was missing from the saved image and sites such as Civitai did not
    # recognise it. The detailer pass's own hashes are now added.
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    image = Image.new("RGB", (1000, 1000), "white")
    mask = Image.new("L", (1000, 1000), 0)
    pred = SimpleNamespace(
        preview=image, bboxes=[[0, 0, 316, 316], [500, 500, 816, 816]],
        class_names=[],
    )

    def process_images(p2):
        # What the host's LoRA and embedding code write for the pass's prompt.
        p2.extra_generation_params["Lora hashes"] = "eyes: ccc333"
        p2.extra_generation_params["TI hashes"] = "bad_hands: ddd444"
        return SimpleNamespace(images=[image])

    runtime = _load_script(
        methods={
            "_postprocess_image_inner", "fix_p2", "get_dynamic_denoise_strength",
            "get_optimal_crop_image_size", "get_seed", "get_each_tab_seed",
        },
        state=state,
        shared=SimpleNamespace(
            state=state, opts=SimpleNamespace(data={}), sd_model=None
        ),
        opts=SimpleNamespace(
            data={
                "ad_dynamic_denoise_power": 0,
                "ad_match_inpaint_bbox_size": InpaintBBoxMatchMode.OFF.value,
            }
        ),
        time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda im, _mode: im,
        process_images=process_images,
        NansException=type("NansException", (Exception,), {}),
        ordinal=str,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    p = SimpleNamespace(
        extra_generation_params={"Lora hashes": "style: aaa111", "Steps": 20},
        seed=1, subseed=1, all_seeds=[1], all_subseeds=[1],
    )
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[image], prompt="face", negative_prompt="",
        close=lambda: None, denoising_strength=0.4, width=512, height=512,
        extra_generation_params=dict(p.extra_generation_params),
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [mask, mask]
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    processed = script._postprocess_image_inner(
        p, SimpleNamespace(image=image), ADetailerArgs(ad_model="face_yolov8n.pt")
    )

    assert processed is True
    assert p.extra_generation_params == {
        "Lora hashes": "style: aaa111, eyes: ccc333",
        "TI hashes": "bad_hands: ddd444",
        "Steps": 20,
    }


@pytest.mark.parametrize("host", ["hijack", "fails", "no_params", "none"])
def test_the_next_batch_keeps_the_main_prompts_embedding_hashes(monkeypatch, host):
    # AUTOMATIC1111 and reForge: process_images(p2) gave the WebUI's prompt
    # hijack a new dict with only the pass's "TI hashes". The next batch of a
    # same-prompt generation reuses its cached conds and copies that dict into
    # the main parameters, so its images lost the main prompt's embedding.
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    main = {"TI hashes": "main_emb: aaa111"}
    hijack = SimpleNamespace(extra_generation_params=main)
    if host == "no_params":
        del hijack.extra_generation_params
    if host != "none":
        monkeypatch.setitem(
            sys.modules, "modules.sd_hijack", SimpleNamespace(model_hijack=hijack)
        )
    else:
        monkeypatch.delitem(sys.modules, "modules.sd_hijack", raising=False)
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    image = Image.new("RGB", (1000, 1000), "white")
    mask = Image.new("L", (1000, 1000), 0)
    pred = SimpleNamespace(
        preview=image, bboxes=[[0, 0, 316, 316], [500, 500, 816, 816]],
        class_names=[],
    )

    def process_images(p2):
        # The host's clear_comments() and the pass prompt's tokenization.
        hijack.extra_generation_params = {"TI hashes": "ad_emb: bbb222"}
        p2.extra_generation_params.update(hijack.extra_generation_params)
        if host == "fails":
            raise RuntimeError("out of memory")
        return SimpleNamespace(images=[image])

    runtime = _load_script(
        methods={
            "_postprocess_image_inner", "fix_p2", "get_dynamic_denoise_strength",
            "get_optimal_crop_image_size", "get_seed", "get_each_tab_seed",
        },
        state=state,
        shared=SimpleNamespace(
            state=state, opts=SimpleNamespace(data={}), sd_model=None
        ),
        opts=SimpleNamespace(
            data={
                "ad_dynamic_denoise_power": 0,
                "ad_match_inpaint_bbox_size": InpaintBBoxMatchMode.OFF.value,
            }
        ),
        time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda im, _mode: im,
        process_images=process_images,
        NansException=type("NansException", (Exception,), {}),
        ordinal=str,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    p = SimpleNamespace(
        extra_generation_params=dict(main),
        seed=1, subseed=1, all_seeds=[1], all_subseeds=[1],
    )
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[image], prompt="face", negative_prompt="",
        close=lambda: None, denoising_strength=0.4, width=512, height=512,
        extra_generation_params={},
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [mask, mask]
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    processed = script._postprocess_image_inner(
        p, SimpleNamespace(image=image), ADetailerArgs(ad_model="face_yolov8n.pt")
    )

    assert processed is (host != "fails")
    if host in ("hijack", "fails"):
        # The main pass's own dict is back, for the next batch to copy.
        assert hijack.extra_generation_params is main
        assert main == {"TI hashes": "main_emb: aaa111"}
    if host != "fails":  # the image still lists both embeddings
        assert p.extra_generation_params == {
            "TI hashes": "main_emb: aaa111, ad_emb: bbb222",
        }


@pytest.mark.parametrize("host", ["neo", "fails", "no_params", "none"])
def test_the_next_batch_on_forge_neo_keeps_the_main_prompts_ti_and_emphasis(host):
    # Forge Neo keeps that dict on the model (shared.sd_model), not on a
    # prompt hijack: process_images(p2) gave the model a new dict with the
    # pass's "TI" and "Emphasis", and the next batch copied them into the
    # main parameters, as if the main prompt had used them.
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    main = {"Emphasis": "Original"}
    if host == "none":
        sd_model = None
    else:
        sd_model = SimpleNamespace(extra_generation_params=main)
        if host == "no_params":
            del sd_model.extra_generation_params
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    image = Image.new("RGB", (1000, 1000), "white")
    mask = Image.new("L", (1000, 1000), 0)
    pred = SimpleNamespace(
        preview=image, bboxes=[[0, 0, 316, 316], [500, 500, 816, 816]],
        class_names=[],
    )

    def process_images(p2):
        # Forge Neo's process_images resets the model's dict, and the pass
        # prompt's text encoding writes into the new one.
        if sd_model is not None:
            sd_model.extra_generation_params = {"TI": "badhand", "Emphasis": "No norm"}
        if host == "fails":
            raise RuntimeError("out of memory")
        return SimpleNamespace(images=[image])

    runtime = _load_script(
        methods={
            "_postprocess_image_inner", "fix_p2", "get_dynamic_denoise_strength",
            "get_optimal_crop_image_size", "get_seed", "get_each_tab_seed",
        },
        state=state,
        shared=SimpleNamespace(
            state=state, opts=SimpleNamespace(data={}), sd_model=sd_model
        ),
        opts=SimpleNamespace(
            data={
                "ad_dynamic_denoise_power": 0,
                "ad_match_inpaint_bbox_size": InpaintBBoxMatchMode.OFF.value,
            }
        ),
        time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda im, _mode: im,
        process_images=process_images,
        NansException=type("NansException", (Exception,), {}),
        ordinal=str,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    p = SimpleNamespace(
        extra_generation_params=dict(main),
        seed=1, subseed=1, all_seeds=[1], all_subseeds=[1],
    )
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[image], prompt="face", negative_prompt="",
        close=lambda: None, denoising_strength=0.4, width=512, height=512,
        extra_generation_params={},
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [mask, mask]
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    processed = script._postprocess_image_inner(
        p, SimpleNamespace(image=image), ADetailerArgs(ad_model="face_yolov8n.pt")
    )

    assert processed is (host != "fails")
    if host in ("neo", "fails"):
        # The main pass's own dict is back, for the next batch to copy.
        assert sd_model.extra_generation_params is main
        assert main == {"Emphasis": "Original"}
    if host == "no_params":  # no dict to put back: none is added
        assert sd_model.extra_generation_params == {
            "TI": "badhand", "Emphasis": "No norm",
        }
    # The current image's own parameters are not changed.
    assert p.extra_generation_params == {"Emphasis": "Original"}


def test_the_next_image_does_not_keep_the_previous_images_detailer_hashes():
    # The next image of a batch, the next batch and the next X/Y/Z cell share
    # the dict: one where ADetailer adds nothing (or does not run) must not
    # keep the LoRA of the previous image's ADetailer prompt.
    script = _load_script(methods={"postprocess_image"}).AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: False
    params = {"Lora hashes": "style: aaa111"}
    script._ad_network_hashes = merge_network_hashes(
        params, {"Lora hashes": "eyes: ccc333"}
    )
    assert params == {"Lora hashes": "style: aaa111, eyes: ccc333"}

    script.postprocess_image(
        SimpleNamespace(extra_generation_params=params), SimpleNamespace(image=None)
    )

    assert params == {"Lora hashes": "style: aaa111"}


class _HostI2I:
    """The WebUI's img2img pass as get_i2i_p builds it: keeps its keywords."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


@pytest.mark.parametrize(("tab", "enabled"), [(0, True), (1, True), (1, False)])
def test_a_standalone_result_records_its_tabs_adetailer_parameters(
    tmp_path, tab, enabled
):
    # "Run ADetailer on an image" and folder runs saved only the img2img
    # pass's parameters: PNG Info and Send to brought back that pass but not
    # the tab. The pass now carries the "ADetailer ..." keys a generation
    # where only this tab runs writes, with this tab's suffix (" 2nd" for the
    # 2nd tab), also when its "Enable this tab" is off, as the run ignores it.
    # With the 2nd tab enabled too: a disabled tab writes no keys, so only an
    # enabled one shows that the tabs before it are written as off.
    from adetailer.args import ADetailerArgs

    sfx = _ui_suffix()
    runtime = _load_script(
        methods={
            "run_detailer_on_image", "read_params_txt", "write_params_txt",
            "extra_params", "get_i2i_p",
        },
        paths=SimpleNamespace(data_path=str(tmp_path)),
        PARAMS_TXT="params.txt",
        shared=SimpleNamespace(sd_model=None),
        state=SimpleNamespace(interrupted=False, skipped=False),
        opts=SimpleNamespace(samples_format="png"),
        all_samplers=[],
        ensure_pil_image=lambda image, _mode: image,
        images=None,
        AD_APPLY_SUBDIR="ADetailer-Inpaint",
        pause_total_tqdm=nullcontext,
        suffix=sfx,
        __version__="test",
        StableDiffusionProcessingImg2Img=_HostI2I,
        schedulers=None,
        controlnet_type="forge",
        copy_extra_params=dict,
    )
    script = runtime.AfterDetailerScript()
    script.get_seed = lambda _p: (1, 1)
    script.get_width_height = lambda *_args: (64, 64)
    script.get_steps = lambda *_args: 28
    script.get_cfg_scale = lambda *_args: 7.0
    script.get_initial_noise_multiplier = lambda *_args: None
    script.get_sampler = lambda *_args: "Euler"
    script.get_override_settings = lambda *_args: {}
    script.script_filter = lambda *_args: (None, [])
    made = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_prompt="detailed face", ad_confidence=0.5,
        ad_tab_enable=enabled,
    )
    passes = []

    def inner(p, pp, args, n=0):
        passes.append(script.get_i2i_p(p, args, pp.image).extra_generation_params)
        return False

    script._postprocess_image_inner = inner

    script.run_detailer_on_image(Image.new("RGB", (64, 64)), made, tab=tab)

    # What a generation writes (process()) when this tab runs and the tabs
    # before it are off.
    ran = made.copy(update={"ad_tab_enable": True})
    expected = runtime.AfterDetailerScript().extra_params(
        [*([ADetailerArgs()] * tab), ran]
    )
    assert passes == [expected]
    assert all(k.endswith(sfx(tab)) for k in expected if k != "ADetailer version")
    assert expected["ADetailer model" + sfx(tab)] == "face_yolov8n.pt"

    # Pasted back (PNG Info, Send to), they switch ADetailer on and give the
    # tab its setup again.
    params = {k: str(v) for k, v in expected.items()}
    _paste_callback()._clear_missing_class_prompts("", params)
    before = ADetailerArgs(ad_model="hand_yolov8n.pt", ad_prompt="detailed eyes").dict()
    after = ADetailerArgs(**_host_paste(params, before, suffix=sfx(tab)))
    assert params["ADetailer enable"] == "True"
    assert after.extra_params() == ran.extra_params()


def test_a_standalone_result_keeps_its_passs_parameters_when_the_tab_cannot_be_read(
    tmp_path,
):
    # Guarded: a tab whose keys cannot be built leaves the pass with its own
    # parameters, as before, and the run goes on.
    script = _standalone_runtime(tmp_path).AfterDetailerScript()
    shells = []

    def inner(p, _pp, _args, n=0):
        shells.append(dict(p.extra_generation_params))
        return False

    script._postprocess_image_inner = inner

    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), tab=1
    )

    assert shells == [{}]
    assert "Nothing detected" in status


def _mask_run(state, opts_data, process_images, masks, prompts=None):
    """A `_detailer` runner whose script records every save_image call."""
    run, pp, before = _detailer(
        state, process_images, n_masks=len(masks), Image=Image,
        opts=SimpleNamespace(data=opts_data),
    )
    script = _script_of(run)
    script.pred_preprocessing = lambda *_args: list(masks)
    if prompts:

        def replace(p2, _pos, _neg, j):
            p2.prompt = prompts[j]

        script.i2i_prompts_replace = replace
    saved = []
    script.extensions = {}

    def save_image(_p, image, *, condition, suffix, extension=None):
        saved.append((condition, suffix, image))
        script.extensions[suffix] = extension

    script.save_image = save_image
    return run, pp, saved


def _region_masks(n, size=(8, 8)):
    masks = []
    for k in range(n):
        mask = Image.new("L", size, 0)
        mask.paste(255, (k, k, k + 3, k + 3))
        masks.append(mask)
    return masks


def _mask_state():
    return SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )


def test_save_inpaint_masks_saves_the_mask_each_region_is_inpainted_with():
    # "Save inpaint masks" saves the black and white mask given to img2img,
    # one per region inpainted: a [SKIP] region is not inpainted and saves
    # none, and a mask resized to the whole-picture canvas is saved resized.
    used = []

    def process_images(p2):
        used.append(p2.image_mask.copy())
        # Whole-picture inpaint returns the region at the canvas size.
        return SimpleNamespace(images=[Image.new("RGB", (16, 16), "red")])

    run, pp, saved = _mask_run(
        _mask_state(), {"ad_save_inpaint_masks": True}, process_images,
        _region_masks(3), prompts=["face", "[SKIP]", "face"],
    )

    assert run() is True
    masks = [(s, im) for c, s, im in saved if c == "ad_save_inpaint_masks"]
    assert [s for s, _im in masks] == ["-ad-mask-1-1", "-ad-mask-1-3"]
    # Premise: the 3rd mask was resized to the canvas before img2img.
    assert [m.size for m in used] == [(8, 8), (16, 16)]
    for (_s, image), mask in zip(masks, used):
        assert image.mode == "L"
        assert image.size == mask.size
        assert image.tobytes() == mask.convert("L").tobytes()
    # The mask preview of the pass is saved as before.
    assert [s for c, s, _im in saved if c == "ad_save_previews"] == ["-ad-preview-1"]


def test_save_inpaint_masks_names_each_sequential_class_pass():
    # Sequential mode: named like that pass's preview, plus the region.
    run, _pp, saved = _mask_run(
        _mask_state(), {"ad_save_inpaint_masks": True},
        lambda _p2: SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")]),
        _region_masks(1),
    )

    assert run(classes="face,hand", sequential=True) is True
    assert [s for c, s, _im in saved if c == "ad_save_inpaint_masks"] == [
        "-ad-mask-1-1-face-1", "-ad-mask-1-2-hand-1",
    ]
    assert [s for c, s, _im in saved if c == "ad_save_previews"] == [
        "-ad-preview-1-1-face", "-ad-preview-1-2-hand",
    ]


@pytest.mark.parametrize("tab", [0, 2])
def test_save_inpaint_masks_names_the_tab(tab):
    # "Run ADetailer on an image" and folder runs pass the tab they were
    # started from as n, as a generation does.
    run, pp, saved = _mask_run(
        _mask_state(), {"ad_save_inpaint_masks": True},
        lambda _p2: SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")]),
        _region_masks(2),
    )
    script = _script_of(run)
    cells = dict(zip(run.__code__.co_freevars, run.__closure__))
    args = cells["Args"].cell_contents(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
    )

    p = SimpleNamespace(extra_generation_params={}, _ad_standalone=True)
    assert script._postprocess_image_inner(p, pp, args, n=tab) is True
    assert [s for c, s, _im in saved if c == "ad_save_inpaint_masks"] == [
        f"-ad-mask-{tab + 1}-1", f"-ad-mask-{tab + 1}-2",
    ]


def test_save_inpaint_masks_is_off_by_default():
    run, _pp, saved = _mask_run(
        _mask_state(), {},
        lambda _p2: SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")]),
        _region_masks(2),
    )

    assert run() is True
    assert [c for c, _s, _im in saved] == ["ad_save_previews"]
    # The option is declared off, among ADetailer's settings.
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    option = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "add_option"
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "ad_save_inpaint_masks"
    )
    info = option.args[1]
    assert ast.literal_eval(info.args[0]).count("-ad-mask-N-K") == 1
    kwargs = {k.arg: k.value for k in info.func.value.keywords}
    assert ast.literal_eval(kwargs["default"]) is False
    assert ast.literal_eval(kwargs["label"]) == "Save inpaint masks"
    assert ast.unparse(kwargs["section"]) == "section"


def test_a_failed_inpaint_mask_save_never_stops_the_pass(capsys):
    result = Image.new("RGB", (8, 8), "red")
    calls = []

    def process_images(p2):
        calls.append(p2)
        return SimpleNamespace(images=[result])

    run, pp, saved = _mask_run(
        _mask_state(), {"ad_save_inpaint_masks": True}, process_images,
        _region_masks(2),
    )
    script = _script_of(run)

    def save_image(_p, _image, *, condition, suffix, extension=None):
        if condition == "ad_save_inpaint_masks":
            raise OSError("disk full")
        saved.append((condition, suffix, _image))

    script.save_image = save_image

    assert run() is True
    assert len(calls) == 2
    assert pp.image is result
    err = capsys.readouterr().err
    assert err.count("couldn't save the inpaint mask (disk full)") == 2


# X/Y/Z axes for every tab and an Enable axis.


_OLD_XYZ_LABELS = [
    "[ADetailer] ADetailer model 1st",
    "[ADetailer] ADetailer prompt 1st",
    "[ADetailer] ADetailer negative prompt 1st",
    "[ADetailer] Prompt S/R (AD 1st)",
    "[ADetailer] Prompt S/R (AD 1st and main prompt)",
    "[ADetailer] Mask erosion / dilation 1st",
    "[ADetailer] Inpaint denoising strength 1st",
    "[ADetailer] CFG scale 1st",
    "[ADetailer] Inpaint only masked 1st",
    "[ADetailer] Inpaint only masked padding 1st",
    "[ADetailer] ADetailer sampler 1st",
    "[ADetailer] ADetailer scheduler 1st",
    "[ADetailer] noise multiplier 1st",
    "[ADetailer] ControlNet model 1st",
]


def _ui_ordinal():
    return _ui_suffix().__globals__["ordinal"]


def _xyz_runtime(data, with_grid=True):
    """make_axis_on_xyz_grid with a stand-in for the WebUI's xyz_grid.py."""
    from functools import partial

    class AxisOption:
        def __init__(self, label, type, apply, choices=None, **_kwargs):  # noqa: A002
            self.label, self.type, self.apply, self.choices = label, type, apply, choices

    grid = SimpleNamespace(
        AxisOption=AxisOption,
        axis_options=[AxisOption("Nothing", str, lambda *_a: None)],
    )
    script_class = type("Script", (), {"__module__": "xyz_grid.py"})
    scripts_data = [SimpleNamespace(script_class=script_class, module=grid)]
    runtime = _load_script(
        functions={
            "make_axis_on_xyz_grid", "set_value", "set_enable",
            "search_and_replace_prompt",
        },
        scripts=SimpleNamespace(scripts_data=scripts_data if with_grid else []),
        partial=partial,
        model_mapping={"face_yolov8n.pt": "face_yolov8n.pt"},
        all_samplers=[],
        schedulers=[],
        get_cn_models=list,
        opts=SimpleNamespace(data=data),
        ordinal=_ui_ordinal(),
    )
    return runtime, grid


@pytest.mark.parametrize(("data", "tabs"), [({"ad_max_models": 3}, 3), ({}, 4)])
def test_xyz_axes_reach_every_tab_and_keep_the_old_labels(data, tabs):
    # The X/Y/Z axes reached only the 1st tab, and there was no axis to
    # compare a grid with and without ADetailer.
    runtime, grid = _xyz_runtime(data)
    runtime.make_axis_on_xyz_grid()
    labels = [x.label for x in grid.axis_options[1:]]

    # The labels saved grids and presets use come first, as they were.
    assert labels[: len(_OLD_XYZ_LABELS)] == _OLD_XYZ_LABELS
    assert "[ADetailer] Enable" in labels
    for name in ("Detection confidence threshold", "Inpaint mask blur", "Steps"):
        assert f"[ADetailer] {name} 1st" in labels
    ordinal = _ui_ordinal()
    for n in range(2, tabs + 1):
        for name in (
            "ADetailer model", "ADetailer prompt", "ADetailer negative prompt",
            "Detection confidence threshold", "Mask erosion / dilation",
            "Inpaint mask blur", "Inpaint denoising strength",
            "Inpaint only masked padding", "CFG scale", "Steps",
        ):
            assert f"[ADetailer] {name} {ordinal(n)}" in labels
    assert not [x for x in labels if x.endswith(f" {ordinal(tabs + 1)}")]
    # + "Enable" and "Masked content 1st", + 3 axes for the 1st tab's other
    # fields, + 10 per tab from the 2nd on.
    expected = len(_OLD_XYZ_LABELS) + 2 + 3 + 10 * (tabs - 1)
    assert len(labels) == len(set(labels)) == expected

    # Called again (a UI reload), it adds nothing twice.
    runtime.make_axis_on_xyz_grid()
    assert [x.label for x in grid.axis_options[1:]] == labels

    # The 2nd tab's axes write the 2nd tab's values only.
    axis = {x.label: x for x in grid.axis_options}
    pc = SimpleNamespace()
    axis["[ADetailer] Inpaint denoising strength 2nd"].apply(pc, 0.6, [0.6])
    axis["[ADetailer] ADetailer model 2nd"].apply(pc, "face_yolov8n.pt", [])
    assert pc._ad_xyz_tabs == {
        1: {"ad_denoising_strength": 0.6, "ad_model": "face_yolov8n.pt"}
    }
    assert not hasattr(pc, "_ad_xyz")
    assert "face_yolov8n.pt" in axis["[ADetailer] ADetailer model 3rd"].choices()
    # Unchanged: the 1st tab's axes.
    axis["[ADetailer] Inpaint denoising strength 1st"].apply(pc, 0.3, [0.3])
    assert pc._ad_xyz == {"ad_denoising_strength": 0.3}
    enable = axis["[ADetailer] Enable"]
    assert enable.choices() == ["False", "True"]
    for value, expected_value in (("False", False), ("True", True), ("true", True)):
        enable.apply(pc, value, ["False", "True"])
        assert pc._ad_xyz_enable is expected_value


def test_the_xyz_masked_content_axis_sets_the_1st_tab():
    from adetailer.args import INPAINT_MASKED_CONTENT, ADetailerArgs

    runtime, grid = _xyz_runtime({"ad_max_models": 2})
    # The script imports it from adetailer.args.
    runtime.make_axis_on_xyz_grid.__globals__["INPAINT_MASKED_CONTENT"] = (
        INPAINT_MASKED_CONTENT
    )
    runtime.make_axis_on_xyz_grid()
    labels = [x.label for x in grid.axis_options]
    # After every axis that was there before it, the ones of each tab too:
    # an API request picks an axis by its place, so their places stay.
    assert labels[-1] == "[ADetailer] Masked content 1st"
    assert labels[labels.index("[ADetailer] Enable") + 1] == (
        "[ADetailer] Detection confidence threshold 1st"
    )
    axis = {x.label: x for x in grid.axis_options}["[ADetailer] Masked content 1st"]
    assert axis.choices() == ["fill", "original", "latent noise", "latent nothing"]

    pc = SimpleNamespace()
    axis.apply(pc, "latent noise", axis.choices())

    assert pc._ad_xyz == {"ad_inpaint_masked_content": "latent noise"}
    args = ADetailerArgs(**{"ad_model": "face_yolov8n.pt", **pc._ad_xyz})
    assert args.inpainting_fill() == 2


def test_xyz_detector_axes_list_the_detectors_found_by_the_refresh(tmp_path):
    # Issue #8: the X/Y/Z detector axes list the detectors that the 🔄 or a
    # detector name not in the list found, without a restart.
    from functools import partial

    class AxisOption:
        def __init__(self, label, type, apply, choices=None, **_kwargs):  # noqa: A002
            self.label, self.choices = label, choices

    grid = SimpleNamespace(
        AxisOption=AxisOption,
        axis_options=[AxisOption("Nothing", str, lambda *_a: None)],
    )
    script_class = type("Script", (), {"__module__": "xyz_grid.py"})
    get_models, calls = _detector_folders(
        [("face_yolov8n.pt", "a/face_yolov8n.pt"), ("new.pt", "b/new.pt")]
    )
    mapping = OrderedDict([("face_yolov8n.pt", "a/face_yolov8n.pt")])
    runtime = _load_script(
        functions={
            "make_axis_on_xyz_grid", "set_value", "set_enable",
            "search_and_replace_prompt", "refresh_model_mapping",
        },
        scripts=SimpleNamespace(
            scripts_data=[SimpleNamespace(script_class=script_class, module=grid)]
        ),
        partial=partial,
        model_mapping=mapping,
        all_samplers=[],
        schedulers=[],
        get_cn_models=list,
        opts=SimpleNamespace(data={"ad_max_models": 2}),
        ordinal=_ui_ordinal(),
        get_models=get_models,
        adetailer_dir=tmp_path,
        shared=SimpleNamespace(opts=SimpleNamespace(data={})),
    )
    runtime.make_axis_on_xyz_grid()
    axis = {x.label: x for x in grid.axis_options}
    labels = ["[ADetailer] ADetailer model 1st", "[ADetailer] ADetailer model 2nd"]
    for label in labels:
        assert axis[label].choices() == ["None", "face_yolov8n.pt"]

    runtime.refresh_model_mapping()

    assert calls == [False]
    for label in labels:
        assert axis[label].choices() == ["None", "face_yolov8n.pt", "new.pt"]


def test_xyz_axes_are_skipped_without_the_xyz_script():
    runtime, grid = _xyz_runtime({}, with_grid=False)
    runtime.make_axis_on_xyz_grid()
    assert [x.label for x in grid.axis_options] == ["Nothing"]


def _xyz_process_runtime():
    from adetailer.args import ADetailerArgs, SkipImg2ImgOrig

    return _load_script(
        methods={
            "process", "postprocess_image", "is_ad_enabled", "set_skip_img2img",
            "get_args", "extra_params",
        },
        functions={"set_value", "set_enable"},
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        ADetailerArgs=ADetailerArgs,
        SkipImg2ImgOrig=SkipImg2ImgOrig,
        suffix=_ui_suffix(),
        ordinal=_ui_ordinal(),
        __version__="test",
    )


class _ReachedError(Exception):
    pass


def _reach(*_args):
    raise _ReachedError


def test_an_xyz_axis_for_the_2nd_tab_reaches_only_that_tab():
    runtime = _xyz_process_runtime()
    script = runtime.AfterDetailerScript()
    script.get_i2i_init_image = _reach
    tabs = (
        {"ad_model": "face_yolov8n.pt"}, {"ad_model": "None"},
        {"ad_model": "hand_yolov8n.pt"},
    )
    p = SimpleNamespace(
        prompt="a photo", negative_prompt="", init_images=None,
        extra_generation_params={},
    )

    pc = copy(p)
    runtime.set_value(pc, 0.6, [0.6], field="ad_denoising_strength", tab=1)
    runtime.set_value(pc, "eyes_yolov8n.pt", [], field="ad_model", tab=1)
    # A tab this run does not have is left alone.
    runtime.set_value(pc, 0.2, [0.2], field="ad_denoising_strength", tab=5)
    args = script.get_args(pc, True, False, *tabs)
    assert [a.ad_model for a in args] == [
        "face_yolov8n.pt", "eyes_yolov8n.pt", "hand_yolov8n.pt"
    ]
    assert [a.ad_denoising_strength for a in args] == [0.4, 0.6, 0.4]

    # A detector axis runs a 2nd tab left on None, as the 1st tab's does.
    off = (True, False, {"ad_model": "None"}, {"ad_model": "None"})
    script.process(pc, *off)
    assert not getattr(pc, "_ad_disabled", False)
    assert pc.extra_generation_params["ADetailer model 2nd"] == "eyes_yolov8n.pt"
    with pytest.raises(_ReachedError):
        script.postprocess_image(pc, SimpleNamespace(image=None), *off)
    # The next cell, without it, records nothing of this one.
    nxt = copy(p)
    runtime.set_value(nxt, "None", [], field="ad_model", tab=1)
    script.process(nxt, *off)
    assert nxt._ad_disabled
    assert not [k for k in nxt.extra_generation_params if k.startswith("ADetailer ")]


def test_a_short_api_request_with_the_enable_axis_does_not_count_the_default_tab():
    # A short API request [{...}] puts the host's default 1st tab (a face
    # detector, on) in the 3rd place. With the "[ADetailer] Enable" axis,
    # process() built its tab list without dropping it: ADetailer counted as
    # on although every tab the request sent was None.
    runtime = _xyz_process_runtime()
    script = runtime.AfterDetailerScript()
    script.get_i2i_init_image = _reach
    default = {"ad_model": "face_yolov8n.pt", "ad_tab_enable": True}
    script._ad_api_default_tab = default
    p = SimpleNamespace(
        prompt="a photo", negative_prompt="", init_images=None,
        extra_generation_params={},
    )
    # [{"ad_model": "None"}]: the host fills the 2nd place with Skip img2img
    # (False) and the 3rd with its default 1st tab.
    request = ({"ad_model": "None"}, False, dict(default))

    pc = copy(p)
    runtime.set_enable(pc, "True", ["False", "True"])
    script.process(pc, *request)
    assert pc._ad_disabled


def test_the_xyz_enable_axis_switches_adetailer_for_the_cell():
    runtime = _xyz_process_runtime()
    script = runtime.AfterDetailerScript()
    script.get_i2i_init_image = _reach
    tab = {"ad_model": "face_yolov8n.pt"}
    p = SimpleNamespace(
        prompt="a photo", negative_prompt="", init_images=None,
        extra_generation_params={"Hires upscale": 2},
    )

    for checkbox in (True, False):
        cells = []
        for value in ("True", "False"):
            pc = copy(p)
            runtime.set_enable(pc, value, ["False", "True"])
            script.process(pc, checkbox, False, tab)
            cells.append((pc, dict(pc.extra_generation_params)))
        (on, on_params), (off, off_params) = cells
        assert not getattr(on, "_ad_disabled", False)
        assert on_params["ADetailer model"] == "face_yolov8n.pt"
        with pytest.raises(_ReachedError):
            script.postprocess_image(
                on, SimpleNamespace(image=None), checkbox, False, tab
            )
        # The cell without ADetailer keeps nothing of the cell before.
        assert off._ad_disabled
        assert not [k for k in off_params if k.startswith("ADetailer ")]
        assert off_params["Hires upscale"] == 2

    # postprocess_image reads the axis too.
    pc = copy(p)
    runtime.set_enable(pc, "False", ["False", "True"])
    image = SimpleNamespace(image=None)
    assert script.postprocess_image(pc, image, True, False, tab) is None
    # Switched on with every tab on None, there is still nothing to run.
    pc = copy(p)
    runtime.set_enable(pc, "True", ["False", "True"])
    script.process(pc, False, False, {"ad_model": "None"})
    assert pc._ad_disabled
    # Unchanged without the axis: the checkbox decides.
    plain = copy(p)
    script.process(plain, False, False, tab)
    assert plain._ad_disabled


def test_save_inpaint_masks_skips_a_region_that_was_not_inpainted():
    # The mask was saved before img2img ran: a region cancelled while it was
    # being inpainted (or one that failed) still left its mask file.
    state = _mask_state()
    calls = []

    def process_images(_p2):
        calls.append(1)
        if len(calls) == 2:
            state.interrupted = True
            msg = "cancelled before the first step"
            raise RuntimeError(msg)
        return SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")])

    run, _pp, saved = _mask_run(
        state, {"ad_save_inpaint_masks": True}, process_images, _region_masks(3)
    )

    assert run() is False
    assert len(calls) == 2
    assert [s for c, s, _im in saved if c == "ad_save_inpaint_masks"] == ["-ad-mask-1-1"]


def test_a_new_xyz_cell_drops_the_previous_cells_detailer_hashes_before_its_params_txt():
    # The WebUI writes params.txt for a cell before ADetailer's
    # postprocess_image runs: the previous cell's ADetailer-only LoRA was still
    # listed there. process() runs first in every cell and takes it out.
    script = _load_script(methods={"process"}).AfterDetailerScript()
    params = {"Lora hashes": "style: aaa111"}
    script._ad_network_hashes = merge_network_hashes(
        params, {"Lora hashes": "eyes: ccc333"}
    )

    script.process(SimpleNamespace(extra_generation_params=params, _ad_disabled=True))

    assert params == {"Lora hashes": "style: aaa111"}



def test_save_inpaint_masks_saves_png_whatever_the_image_format():
    # In the Settings' image format (often JPEG) a mask got blurred edges.
    run, _pp, saved = _mask_run(
        _mask_state(), {"ad_save_inpaint_masks": True, "ad_save_previews": True},
        lambda _p2: SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")]),
        _region_masks(1),
    )

    assert run() is True
    extensions = _script_of(run).extensions
    assert extensions["-ad-mask-1-1"] == "png"
    # The previews keep the Settings' format.
    assert extensions["-ad-preview-1"] is None


@pytest.mark.parametrize(("tab", "field", "use"), [
    (0, "ad_cfg_scale", "ad_use_cfg_scale"),
    (0, "ad_steps", "ad_use_steps"),
    (2, "ad_steps", "ad_use_steps"),
    (1, "ad_cfg_scale", "ad_use_cfg_scale"),
])
def test_an_xyz_steps_or_cfg_axis_ticks_the_tabs_use_separate_box(tab, field, use):
    # Without "Use separate steps / CFG scale" ticked in the tab, every cell
    # of a Steps or CFG scale grid came out the same: the axis ticks it.
    runtime = _load_script(functions={"set_value"})
    p = SimpleNamespace()

    runtime.set_value(p, 12, [12, 40], field=field, tab=tab)

    values = p._ad_xyz_tabs[tab] if tab else p._ad_xyz
    assert values == {field: 12, use: True}


def test_other_xyz_axes_tick_nothing_else():
    runtime = _load_script(functions={"set_value"})
    p = SimpleNamespace()

    runtime.set_value(p, 0.5, [0.5], field="ad_denoising_strength")

    assert p._ad_xyz == {"ad_denoising_strength": 0.5}


@pytest.mark.parametrize(("tab", "axes", "expected"), [
    # No axis: the main generation's sampler and scheduler, no noise multiplier.
    ({}, [], ("DPM++ 2M", "Automatic", None)),
    # A sampler axis on a tab with "Use separate sampler" off: the axis's
    # sampler, the main generation's scheduler (not the tab's unused one).
    ({}, [("ad_sampler", "Euler")], ("Euler", "Automatic", None)),
    ({"ad_scheduler": "Exponential"}, [("ad_sampler", "Euler")], ("Euler", "Automatic", None)),
    # A scheduler axis: the main generation's sampler, not the tab's default
    # "DPM++ 2M Karras" or the one left in its box.
    ({}, [("ad_scheduler", "Karras")], ("DPM++ 2M", "Karras", None)),
    ({"ad_sampler": "Euler a"}, [("ad_scheduler", "Karras")], ("DPM++ 2M", "Karras", None)),
    # Both axes, in either order.
    ({}, [("ad_sampler", "Euler"), ("ad_scheduler", "Karras")], ("Euler", "Karras", None)),
    ({}, [("ad_scheduler", "Karras"), ("ad_sampler", "Euler")], ("Euler", "Karras", None)),
    # A tab that uses its own sampler keeps the half the axis does not set.
    (
        {"ad_use_sampler": True, "ad_sampler": "Euler a"},
        [("ad_scheduler", "Karras")], ("Euler a", "Karras", None),
    ),
    (
        {"ad_use_sampler": True, "ad_scheduler": "Exponential"},
        [("ad_sampler", "Euler")], ("Euler", "Exponential", None),
    ),
    # A noise multiplier axis on a tab with its box off.
    ({}, [("ad_noise_multiplier", 1.3)], ("DPM++ 2M", "Automatic", 1.3)),
])
def test_an_xyz_sampler_scheduler_or_noise_axis_changes_the_pass(tab, axes, expected):
    # Without "Use separate sampler / noise multiplier" ticked in the tab,
    # every cell of a sampler, scheduler or noise multiplier grid came out the
    # same, and the images' parameters did not list the axis's value.
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods={"get_args", "get_sampler", "get_scheduler", "get_initial_noise_multiplier"},
        functions={"set_value"}, ADetailerArgs=ADetailerArgs, ordinal=str,
    )
    script = runtime.AfterDetailerScript()
    p = SimpleNamespace(sampler_name="DPM++ 2M", scheduler="Automatic")
    for field, value in axes:
        runtime.set_value(p, value, [value], field=field)
    first = {"ad_model": "face_yolov8n.pt", **tab}

    [args] = script.get_args(p, True, False, first)

    used = (
        script.get_sampler(p, args),
        script.get_scheduler(p, args)["scheduler"],
        script.get_initial_noise_multiplier(p, args),
    )
    assert used == expected
    # The tab's own dict is left as it was.
    assert first == {"ad_model": "face_yolov8n.pt", **tab}
    params = args.extra_params()
    for field, value in axes:
        name = {
            "ad_sampler": "ADetailer sampler",
            "ad_scheduler": "ADetailer scheduler",
            "ad_noise_multiplier": "ADetailer noise multiplier",
        }[field]
        assert params[name] == value


@pytest.mark.parametrize(("tab", "axis", "expected"), [
    # The tab's ControlNet model is "None" (or "Passthrough"): its hidden
    # preprocessor menu holds "None", not a choice of the user. Forge, Forge
    # Neo and reForge ran every cell of the grid without a preprocessor; the
    # backend now picks the model's default, as on AUTOMATIC1111.
    ({"ad_controlnet_model": "None", "ad_controlnet_module": "None"},
     {"ad_controlnet_model": "control_v11p_sd15_openpose"}, None),
    ({"ad_controlnet_model": "Passthrough", "ad_controlnet_module": "None"},
     {"ad_controlnet_model": "control_v11f1p_sd15_depth"}, None),
    # A preprocessor the user picked with a real model stays, "None" too.
    ({"ad_controlnet_model": "control_v11p_sd15_openpose",
      "ad_controlnet_module": "openpose_full"},
     {"ad_controlnet_model": "control_v11p_sd15_openpose"}, "openpose_full"),
    ({"ad_controlnet_model": "control_v11p_sd15_openpose",
      "ad_controlnet_module": "None"},
     {"ad_controlnet_model": "control_v11p_sd15_openpose"}, "None"),
    # No ControlNet axis: the tab as it is.
    ({"ad_controlnet_model": "control_v11p_sd15_openpose",
      "ad_controlnet_module": "openpose_full"}, {}, "openpose_full"),
])
def test_an_xyz_controlnet_model_axis_gets_the_models_default_preprocessor(
    tab, axis, expected
):
    from adetailer.args import ADetailerArgs

    calls = []
    runtime = _load_script(
        methods={"get_args", "update_controlnet_args"},
        functions={"set_value"}, ADetailerArgs=ADetailerArgs, ordinal=str,
    )
    script = runtime.AfterDetailerScript()
    script.controlnet_ext = SimpleNamespace(
        cn_available=True,
        update_scripts_args=lambda _p, **kwargs: calls.append(kwargs),
    )
    for n in (0, 1):  # the 1st tab's axis, and a 2nd tab's
        p = SimpleNamespace()
        for field, value in axis.items():
            runtime.set_value(p, value, [value], field=field, tab=n)
        tabs = [{"ad_model": "face_yolov8n.pt", **tab} for _ in range(2)]

        args = script.get_args(p, True, False, *tabs)
        script.update_controlnet_args(SimpleNamespace(), args[n])

        model = axis.get("ad_controlnet_model", tab["ad_controlnet_model"])
        assert calls[-1]["model"] == model
        assert calls[-1]["module"] == expected
        # The tab's own dict is left as it was.
        assert tabs[n] == {"ad_model": "face_yolov8n.pt", **tab}


# What create_infotext reads straight from p on AUTOMATIC1111 1.10 and Forge
# Neo 2.30 (modules/processing.py, and sd_samplers_common for "Eta noise seed
# delta"), besides the lists it is given.
_INFOTEXT_READS = (
    "all_negative_prompts", "batch_size", "cfg_scale", "distilled_cfg_scale",
    "extra_generation_params", "height", "is_using_inpainting_conditioning",
    "main_negative_prompt", "main_prompt", "restore_faces", "sampler_name",
    "scheduler", "sd_model", "sd_model_hash", "sd_model_name", "sd_vae_hash",
    "sd_vae_name", "seed_resize_from_h", "seed_resize_from_w", "steps",
    "subseed_strength", "tiling", "user", "width", "eta", "sampler",
)


def _standalone_shell():
    # The keys of run_detailer_on_image's p-shell.
    return SimpleNamespace(
        sd_model=None, prompt="", negative_prompt="", all_prompts=[""],
        all_negative_prompts=[""], seed=1, subseed=2, all_seeds=[1],
        all_subseeds=[2], subseed_strength=0.0, seed_resize_from_h=0,
        seed_resize_from_w=0, iteration=0, batch_index=0, batch_size=1, n_iter=1,
        width=512, height=512, steps=28, cfg_scale=7.0, sampler_name="Euler a",
        scheduler="Automatic", styles=[], tiling=False, restore_faces=False,
        outpath_samples="", outpath_grids="",
        extra_generation_params={"ADetailer model": "face_yolov8n.pt"},
        scripts=None, script_args=[], override_settings={}, _ad_standalone=True,
    )


def test_standalone_previews_and_masks_get_their_parameters(capsys):
    # The previews, step images and masks of "Run ADetailer on an image" and
    # folder runs were saved with no parameters: create_infotext read
    # p.get_token_merging_ratio and other generation fields the p-shell does
    # not have, and the console said "create_infotext failed" for each one.
    def create_infotext(p, *_args):
        values = {name: getattr(p, name) for name in _INFOTEXT_READS}
        ratio = p.get_token_merging_ratio()
        return f"Steps: {values['steps']}, ToMe: {ratio}, " + ", ".join(
            f"{k}: {v}" for k, v in values["extra_generation_params"].items()
        )

    script = _load_script(
        methods={"infotext", "_standalone_infotext_p"},
        create_infotext=create_infotext, get_i=lambda _p: 0,
        shared=SimpleNamespace(sd_model=None),
    ).AfterDetailerScript()
    shell = _standalone_shell()
    before = dict(vars(shell))

    info = script.infotext(shell)

    assert info == "Steps: 28, ToMe: 0, ADetailer model: face_yolov8n.pt"
    assert "create_infotext failed" not in capsys.readouterr().err
    # The detailer pass reads the shell itself: it is left as it was.
    assert vars(shell) == before


class FakeInitialModel:
    # Forge Neo's stand-in (modules/sd_models.py) until a generation loads
    # the model: none of the fields create_infotext reads.
    first_stage_model = None
    cond_stage_model = None


def _neo_create_infotext(p, *_args):
    # Forge Neo's create_infotext reads these model fields unguarded.
    info = f"Steps: {p.steps}"
    if p.sd_model.use_distilled_cfg_scale:
        info += f", Distilled CFG Scale: {p.distilled_cfg_scale}"
    if p.sd_model.use_shift:
        info += f", Shift: {p.distilled_cfg_scale}"
    if p.sd_model.is_sd1:
        info += ", Clip skip: 2"
    return info


@pytest.mark.parametrize(
    ("live", "expected"),
    [
        # Still not loaded when the file is saved: no model fields.
        (FakeInitialModel(), "Steps: 28"),
        (None, "Steps: 28"),
        # Loaded by the pass since: that model's fields.
        (
            SimpleNamespace(use_distilled_cfg_scale=True, use_shift=False, is_sd1=False),
            "Steps: 28, Distilled CFG Scale: 3.5",
        ),
    ],
)
def test_standalone_files_get_their_parameters_before_neo_loads_a_model(
    capsys, live, expected
):
    # Forge Neo just started loads the model only in a generation, so the
    # shell of the first "Run ADetailer on an image" (and of the first file
    # of a folder) holds its FakeInitialModel: its previews and masks were
    # saved with no parameters and the console said "create_infotext failed".
    script = _load_script(
        methods={"infotext", "_standalone_infotext_p"},
        create_infotext=_neo_create_infotext, get_i=lambda _p: 0,
        shared=SimpleNamespace(sd_model=live),
    ).AfterDetailerScript()
    shell = _standalone_shell()
    shell.sd_model = FakeInitialModel()
    before = dict(vars(shell))

    assert script.infotext(shell) == expected
    assert "create_infotext failed" not in capsys.readouterr().err
    # The detailer pass reads the shell itself: it is left as it was.
    assert vars(shell) == before
    # A loaded model in the shell is used as it is.
    shell.sd_model = SimpleNamespace(use_distilled_cfg_scale=False, use_shift=True, is_sd1=True)
    assert script.infotext(shell) == "Steps: 28, Shift: 3.5, Clip skip: 2"


@pytest.mark.parametrize("scaling_factor", [1.0, 1.02])
def test_standalone_files_get_their_parameters_with_neo_epsilon_scaling(
    capsys, scaling_factor
):
    # Forge Neo's "Epsilon Scaling" option above 1.0 also makes its
    # create_infotext read the model's model_config: with the stand-in the
    # first preview was still saved with no parameters.
    opts = SimpleNamespace(scaling_factor=scaling_factor)

    def create_infotext(p, *args):
        info = _neo_create_infotext(p, *args)
        if (
            opts.scaling_factor > 1.0
            and p.sd_model.model_config.model_type.name == "EPS"
        ):
            info += f", eps_scaling_factor: {opts.scaling_factor}"
        return info

    script = _load_script(
        methods={"infotext", "_standalone_infotext_p"},
        create_infotext=create_infotext, get_i=lambda _p: 0,
        shared=SimpleNamespace(sd_model=FakeInitialModel()),
    ).AfterDetailerScript()
    shell = _standalone_shell()
    shell.sd_model = FakeInitialModel()

    # The model is not known: no eps_scaling_factor, as no other model field.
    assert script.infotext(shell) == "Steps: 28"
    assert "create_infotext failed" not in capsys.readouterr().err
    # A loaded EPS model still gets it from the WebUI.
    shell.sd_model = SimpleNamespace(
        use_distilled_cfg_scale=False, use_shift=False, is_sd1=True,
        model_config=SimpleNamespace(model_type=SimpleNamespace(name="EPS")),
    )
    expected = "Steps: 28, Clip skip: 2"
    if scaling_factor > 1.0:
        expected += ", eps_scaling_factor: 1.02"
    assert script.infotext(shell) == expected


def test_standalone_files_are_named_with_the_completed_shell(tmp_path):
    # A file-name pattern with [user] or [denoising] read those fields of the
    # p-shell, which it does not have: the WebUI printed a traceback for each
    # preview, step image and mask of "Run ADetailer on an image".
    named = []

    def save_image(*, p, **_kwargs):
        named.append((p.user, p.denoising_strength))

    script = _load_script(
        methods={"save_image", "infotext", "_standalone_infotext_p"},
        create_infotext=lambda *_args: "", get_i=lambda _p: 0,
        shared=SimpleNamespace(sd_model=None),
        opts=SimpleNamespace(
            data={"ad_save_previews": True, "ad_save_images_dir": str(tmp_path)},
            samples_format="png", save_to_dirs=False,
        ),
        images=SimpleNamespace(save_image=save_image),
        AD_EXTRA_SUBDIR="adetailer-steps",
    ).AfterDetailerScript()
    script.get_seed = lambda _p: (1, 2)
    shell = _standalone_shell()
    before = dict(vars(shell))

    script.save_image(
        shell, Image.new("RGB", (4, 4)), condition="ad_save_previews",
        suffix="-ad-preview-1",
    )

    assert named == [(None, None)]
    assert vars(shell) == before



@pytest.mark.parametrize(("img2img", "base", "expected"), [
    (0.5, 0.3, 0.5), (0, 0.3, 0.3), (0, 0, 0),
])
def test_standalone_preview_parameters_record_the_settings_token_merging(
    img2img, base, expected
):
    # The detailer pass, an img2img pass, uses the Settings' img2img token
    # merging ratio, else the base one; the parameters of its previews said 0.
    def create_infotext(p, *_args):
        return f"ToMe: {p.get_token_merging_ratio()}"

    script = _load_script(
        methods={"infotext", "_standalone_infotext_p"},
        create_infotext=create_infotext, get_i=lambda _p: 0,
        shared=SimpleNamespace(sd_model=None),
        opts=SimpleNamespace(
            token_merging_ratio=base, token_merging_ratio_img2img=img2img
        ),
    ).AfterDetailerScript()

    assert script.infotext(_standalone_shell()) == f"ToMe: {expected}"


def _load_install(monkeypatch):
    import importlib.util

    # install.py runs install() at import unless launch says to skip it.
    launch = ModuleType("launch")
    launch.args = SimpleNamespace(skip_install=True)
    monkeypatch.setitem(sys.modules, "launch", launch)
    path = Path(__file__).resolve().parents[1] / "install.py"
    spec = importlib.util.spec_from_file_location("_adetailer_install", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_install_keeps_going_when_mediapipe_has_no_wheel(monkeypatch, capsys):
    # Linux aarch64 on Python 3.13 has no mediapipe 0.10.x: with one pip
    # command for everything, that failure also left ultralytics uninstalled.
    import subprocess

    install = _load_install(monkeypatch)
    calls = []

    def fake_pip(*args):
        calls.append(args)
        if any(a.startswith("mediapipe") for a in args):
            raise subprocess.CalledProcessError(1, "pip")

    monkeypatch.setattr(install, "run_pip", fake_pip)
    monkeypatch.setattr(install, "is_installed", lambda *a: False)
    monkeypatch.setattr(install, "numpy_pin", lambda: [])

    install.install()

    assert calls == [
        ("ultralytics>=8.3.75", "rich>=13.0.0"),
        ("mediapipe>=0.10.13,<=0.10.99",),
    ]
    # On stdout: the WebUI shows install.py's stdout and drops its stderr
    # when install.py ends without an error, as it does here.
    captured = capsys.readouterr()
    assert "could not install mediapipe" in captured.out
    assert "could not install mediapipe" not in captured.err


def test_install_keeps_numpy_1_in_both_pip_commands(monkeypatch):
    # On AUTOMATIC1111 (NumPy 1) the separate MediaPipe command must keep
    # NumPy 1 too, or it drags NumPy 2 in and breaks the WebUI.
    install = _load_install(monkeypatch)
    calls = []
    monkeypatch.setattr(install, "run_pip", lambda *args: calls.append(args))
    monkeypatch.setattr(install, "is_installed", lambda *a: False)
    monkeypatch.setattr(install, "numpy_pin", lambda: ["numpy<2"])

    install.install()

    assert calls == [
        ("ultralytics>=8.3.75", "rich>=13.0.0", "numpy<2"),
        ("mediapipe>=0.10.13,<=0.10.99", "numpy<2"),
    ]



def test_install_announces_each_pip_command(monkeypatch, capsys):
    # pip can take minutes on the first start: one line before and one
    # after each install, so the console does not look stuck.
    install = _load_install(monkeypatch)
    calls = []
    monkeypatch.setattr(install, "run_pip", lambda *args: calls.append(args))
    monkeypatch.setattr(install, "is_installed", lambda *a: False)
    monkeypatch.setattr(install, "numpy_pin", lambda: [])

    install.install()

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "[-] ADetailer: installing ultralytics>=8.3.75, rich>=13.0.0 with pip,"
        " this can take a few minutes..."
    )
    assert lines[1].startswith(
        "[-] ADetailer: installed ultralytics>=8.3.75, rich>=13.0.0 ("
    )
    assert lines[2] == (
        "[-] ADetailer: installing mediapipe>=0.10.13,<=0.10.99 with pip,"
        " this can take a few minutes..."
    )
    assert lines[3].startswith("[-] ADetailer: installed mediapipe>=0.10.13,<=0.10.99 (")
    assert len(lines) == 4
    assert len(calls) == 2


def _script_statements():
    return ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8")).body


def _rich_import(statements):
    """The script's guarded `from rich import print`, and its place."""
    for index, node in enumerate(statements):
        if isinstance(node, ast.Try) and any(
            isinstance(inner, ast.ImportFrom) and inner.module == "rich"
            for inner in node.body
        ):
            return index, node
    msg = "the script no longer guards its import of rich"
    raise AssertionError(msg)


@pytest.mark.parametrize("installed", [False, True])
def test_script_without_rich_names_the_package_and_the_pip_command(
    monkeypatch, capsys, installed
):
    # A WebUI started with --skip-install where rich is not installed: the
    # script failed to load with only "No module named 'rich'" in a traceback.
    # One plain line first (not through rich), then the same error.
    _index, guard = _rich_import(_script_statements())
    code = compile(ast.Module(body=[guard], type_ignores=[]), str(_SCRIPT_PATH), "exec")
    namespace = {"sys": sys}
    if installed:
        exec(code, namespace)
        import rich

        assert namespace["print"] is rich.print
        assert capsys.readouterr().err == ""
        return
    monkeypatch.setitem(sys.modules, "rich", None)

    with pytest.raises(ModuleNotFoundError) as info:
        exec(code, namespace)

    assert info.value.name == "rich"
    assert capsys.readouterr().err == (
        "[-] ADetailer: the Python package 'rich' cannot be imported "
        f"({info.value}), so ADetailer cannot load. Start the WebUI once without "
        "--skip-install, or install it with the WebUI's Python: python -m pip "
        'install "rich>=13.0.0"\n'
    )
    # The version install.py asks pip for.
    install = _load_install(monkeypatch)
    calls = []
    monkeypatch.setattr(install, "run_pip", lambda *args: calls.append(args))
    monkeypatch.setattr(install, "is_installed", lambda *a: False)
    monkeypatch.setattr(install, "numpy_pin", lambda: [])
    install.install()
    assert "rich>=13.0.0" in calls[0]


def test_script_guards_rich_before_anything_that_needs_it():
    # The first import of rich is the guarded one: the extension's own
    # packages (adetailer.common, aaaaaa.traceback) import rich too.
    statements = _script_statements()
    index, guard = _rich_import(statements)

    assert [type(handler.body[-1]) for handler in guard.handlers] == [ast.Raise]
    assert guard.handlers[0].body[-1].exc is None  # the same error goes on
    for node in statements[:index]:
        names = (
            [node.module or ""] if isinstance(node, ast.ImportFrom)
            else [alias.name for alias in node.names] if isinstance(node, ast.Import)
            else []
        )
        for name in names:
            assert name.split(".")[0] not in {"rich", "adetailer", "aaaaaa"}, name


def test_script_says_at_startup_when_ultralytics_is_not_installed():
    # Ultralytics is imported at the first detection only, so the script
    # asks once it has loaded (adetailer.ultralytics.warn_missing_ultralytics
    # is tested in test_ultralytics.py).
    statements = _script_statements()
    imported = [
        node for node in statements
        if isinstance(node, ast.ImportFrom)
        and node.module == "adetailer.ultralytics"
        and [alias.name for alias in node.names] == ["warn_missing_ultralytics"]
    ]
    calls = [
        node for node in statements
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and getattr(node.value.func, "id", "") == "warn_missing_ultralytics"
        and not node.value.args
        and not node.value.keywords
    ]

    assert len(imported) == 1
    assert len(calls) == 1


def test_install_says_nothing_when_everything_is_installed(monkeypatch, capsys):
    install = _load_install(monkeypatch)
    calls = []
    monkeypatch.setattr(install, "run_pip", lambda *args: calls.append(args))
    monkeypatch.setattr(install, "is_installed", lambda *a: True)

    install.install()

    assert calls == []
    assert capsys.readouterr().out == ""


def test_install_has_no_installed_line_for_a_failed_mediapipe(monkeypatch, capsys):
    import subprocess

    install = _load_install(monkeypatch)

    def fake_pip(*args):
        if any(a.startswith("mediapipe") for a in args):
            raise subprocess.CalledProcessError(1, "pip")

    monkeypatch.setattr(install, "run_pip", fake_pip)
    monkeypatch.setattr(install, "is_installed", lambda pkg, *a: pkg != "mediapipe")
    monkeypatch.setattr(install, "numpy_pin", lambda: [])

    install.install()

    out = capsys.readouterr().out
    assert "installing mediapipe" in out
    assert "installed" not in out


def test_install_still_fails_loudly_when_ultralytics_cannot_install(monkeypatch):
    import subprocess

    install = _load_install(monkeypatch)

    def fake_pip(*args):
        raise subprocess.CalledProcessError(1, "pip")

    monkeypatch.setattr(install, "run_pip", fake_pip)
    monkeypatch.setattr(install, "is_installed", lambda *a: False)
    monkeypatch.setattr(install, "numpy_pin", lambda: [])

    with pytest.raises(subprocess.CalledProcessError):
        install.install()


def _color_runtime(monkeypatch, **host):
    calls = []

    def setup(image):
        calls.append(("setup", image.size, image.getpixel((0, 0))))
        return "target"

    def apply(target, image):
        calls.append(("apply", target, image.size))
        return Image.new("RGB", image.size, (0, 0, 255))

    funcs = {"setup_color_correction": setup, "apply_color_correction": apply, **host}
    monkeypatch.setitem(sys.modules, "modules.processing", SimpleNamespace(**funcs))
    return _load_script(functions={"_match_region_colors"}), calls


def _region_mask(size, box):
    mask = Image.new("L", size, 0)
    mask.paste(255, box)
    return mask


def test_match_region_colors_corrects_only_the_region(monkeypatch):
    # A face inpainted paler or with another tint: its box, with the padding
    # around it, is matched to the same box before the pass, as the host's
    # own color correction does, and only the masked pixels change.
    runtime, calls = _color_runtime(monkeypatch)
    before = Image.new("RGB", (40, 40), (100, 100, 100))
    after = Image.new("RGB", (40, 40), (255, 0, 0))
    after.info["parameters"] = "face"
    mask = _region_mask((40, 40), (10, 10, 20, 20))

    out = runtime._match_region_colors(before, after, mask, 4, 0)

    assert calls == [("setup", (18, 18), (100, 100, 100)), ("apply", "target", (18, 18))]
    assert out.getpixel((15, 15)) == (0, 0, 255)
    assert out.getpixel((8, 8)) == (255, 0, 0)  # in the box, outside the mask
    assert out.getpixel((30, 30)) == (255, 0, 0)
    assert out.info["parameters"] == "face"
    assert after.getpixel((15, 15)) == (255, 0, 0)  # the input is not changed


def test_match_region_colors_blurs_the_edge_and_stops_at_the_border(monkeypatch):
    runtime, calls = _color_runtime(monkeypatch)
    before = Image.new("RGB", (40, 40), (100, 100, 100))
    after = Image.new("RGB", (40, 40), (255, 0, 0))

    mask = _region_mask((40, 40), (0, 0, 10, 10))
    out = runtime._match_region_colors(before, after, mask, 10, 3)

    # Around the blurred mask, as the host crops; the padding stops at the
    # image border.
    right, bottom = mask.filter(ImageFilter.GaussianBlur(3)).getbbox()[2:]
    assert calls[0][1] == (min(right + 10, 40), min(bottom + 10, 40))
    edge = out.getpixel((10, 5))  # first pixel outside the mask
    assert edge not in ((255, 0, 0), (0, 0, 255))
    assert out.getpixel((4, 4)) != (255, 0, 0)


def test_match_region_colors_has_no_straight_edge_without_padding(monkeypatch):
    # With the box taken around the sharp mask, a padding of 0 cut the
    # blurred edge at the box: the correction jumped from about half to
    # nothing along a straight line, the very box the option should hide.
    runtime, _calls = _color_runtime(monkeypatch)
    before = Image.new("RGB", (60, 60), (100, 100, 100))
    after = Image.new("RGB", (60, 60), (255, 0, 0))

    out = runtime._match_region_colors(before, after, _region_mask((60, 60), (20, 20, 40, 40)), 0, 4)

    row = [out.getpixel((x, 30))[2] for x in range(60)]
    assert row[30] > 200  # the middle of the region is corrected
    assert row[0] == 0 and row[59] == 0
    assert max(abs(a - b) for a, b in zip(row, row[1:])) < 40


def test_match_region_colors_is_an_option_off_by_default():
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    option = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "add_option"
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "ad_match_region_colors"
    )
    info = option.args[1]
    kwargs = {k.arg: k.value for k in info.func.value.keywords}
    assert ast.literal_eval(kwargs["default"]) is False
    assert ast.unparse(kwargs["section"]) == "section"
    label = ast.literal_eval(kwargs["label"])
    assert label == "Match the colors of each inpainted region to the picture"
    # One plain block each, for the WebUI's localizer and Language Diffusion.
    for text in (label, ast.literal_eval(info.args[0])):
        assert not re.search(r"\*|`|\[[^\]]*\]\(|\n", text)


def test_match_region_colors_keeps_the_result_when_it_cannot_run(monkeypatch):
    runtime, calls = _color_runtime(monkeypatch)
    before = Image.new("RGB", (40, 40), (100, 100, 100))
    after = Image.new("RGB", (40, 40), (255, 0, 0))
    assert runtime._match_region_colors(before, after, None, 32, 4) is after
    empty = Image.new("L", (40, 40), 0)
    assert runtime._match_region_colors(before, after, empty, 32, 4) is after
    assert calls == []

    # Whole-picture inpaint can come back on a canvas rounded to 8 pixels:
    # the picture before is resized to it, so a region at the right border
    # is matched to that picture, not to the black PIL adds past its edge.
    crops = []
    runtime, calls = _color_runtime(
        monkeypatch, setup_color_correction=lambda image: crops.append(image) or "target"
    )
    small = Image.new("RGB", (36, 36), (200, 200, 200))
    small_mask = _region_mask((36, 36), (30, 10, 36, 20))
    out = runtime._match_region_colors(small, after, small_mask, 0, 0)
    assert out.size == (40, 40)
    left, top, right, bottom = small_mask.resize((40, 40)).getbbox()
    assert right == 40
    assert len(crops) == 1
    assert crops[0].size == (right - left, bottom - top)
    assert crops[0].getextrema() == ((200, 200),) * 3  # no black past the edge
    assert calls == [("apply", "target", crops[0].size)]
    assert out.getpixel((38, 15)) == (0, 0, 255)

    def broken(*_args):
        msg = "bad shape"
        raise ValueError(msg)

    runtime, _calls = _color_runtime(monkeypatch, apply_color_correction=broken)
    mask = _region_mask((40, 40), (10, 10, 20, 20))
    assert runtime._match_region_colors(before, after, mask, 4, 0) is after
    monkeypatch.setitem(sys.modules, "modules.processing", SimpleNamespace())
    assert runtime._match_region_colors(before, after, mask, 4, 0) is after


@pytest.mark.parametrize(
    ("opts_data", "matched"),
    [
        ({"ad_match_region_colors": True}, True),
        ({}, False),
        # The host's own color correction already matched the region.
        ({"ad_match_region_colors": True, "img2img_color_correction": True}, False),
    ],
    ids=["on", "off-by-default", "host-correction-on"],
)
def test_match_region_colors_runs_after_each_region(opts_data, matched):
    seen = []
    inputs = []

    def match(before, after, mask, padding, blur):
        seen.append((before, mask, padding, blur))
        return Image.new("RGB", after.size, "blue")

    def process_images(p2):
        inputs.append(p2.init_images[0])
        return SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")])

    masks = _region_masks(2)
    run, pp, before = _detailer(
        _mask_state(), process_images, n_masks=2, Image=Image,
        opts=SimpleNamespace(data=opts_data), _match_region_colors=match,
    )
    script = _script_of(run)
    script.pred_preprocessing = lambda *_args: list(masks)
    cells = dict(zip(run.__code__.co_freevars, run.__closure__))
    args = cells["Args"].cell_contents(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
        ad_inpaint_only_masked_padding=32, ad_mask_blur=4,
    )

    p = SimpleNamespace(extra_generation_params={})
    assert script._postprocess_image_inner(p, pp, args) is True

    if matched:
        assert [(m, pad, blur) for _b, m, pad, blur in seen] == [
            (masks[0], 32, 4), (masks[1], 32, 4),
        ]
        assert seen[0][0] is before  # the picture before the 1st region
        # The 2nd region starts from the 1st region's matched result.
        assert inputs[1].getpixel((0, 0)) == (0, 0, 255)
        assert pp.image.getpixel((0, 0)) == (0, 0, 255)
    else:
        assert seen == []
        assert pp.image.getpixel((0, 0)) == (255, 0, 0)


# A region that fails with an error leaves the others running.


def _failing_regions(outcomes, capsys=None, process_error=None):
    """Run one tab whose regions succeed ("ok") or raise ("error") in
    order. Returns the result, the final image, the p2 values each call saw
    and the images the successful regions returned."""
    state = _mask_state()
    seen = []
    results = []

    def process_images(p2):
        seen.append((p2.denoising_strength, p2.width, p2.color_corrections))
        outcome = outcomes[len(seen) - 1]
        # As the host and fix_p2 would: values derived for this region.
        p2.denoising_strength, p2.width = 0.9, 768
        p2.color_corrections = ["this region"]
        if outcome == "error":
            if process_error is not None:
                process_error()
            raise RuntimeError(f"broken region {len(seen)}")
        image = Image.new("RGB", (8, 8), (len(seen) * 40, 0, 0))
        results.append(image)
        return SimpleNamespace(images=[image])

    run, pp, before = _detailer(state, process_images, n_masks=len(outcomes))
    script = _script_of(run)
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[pp.image], prompt="face", close=lambda: None,
        denoising_strength=0.4, width=512, height=512, color_corrections=None,
    )
    return run(), pp.image, before, seen, results


@pytest.mark.parametrize(
    "outcomes",
    [
        ["error", "ok"], ["ok", "error"], ["ok", "error", "ok"],
        ["error", "ok", "error"],
    ],
)
def test_a_region_that_fails_leaves_the_other_regions_detailed(outcomes):
    processed, image, _before, seen, results = _failing_regions(outcomes)

    # Every region was tried, each from the tab's own values.
    assert seen == [(0.4, 512, None)] * len(outcomes)
    # The last region that succeeded is the result, even when a later
    # one failed.
    assert processed is True
    assert image is results[-1]


def test_a_pass_whose_regions_all_fail_keeps_the_image():
    processed, image, before, seen, _results = _failing_regions(["error", "error"])

    assert len(seen) == 2
    assert processed is False
    assert image is before


def test_a_failed_region_prints_the_traceback_once_then_one_line(capsys):
    _failing_regions(["error", "ok", "error"])

    err = capsys.readouterr().err
    assert err.count("Traceback") == 1
    assert "region 1 of tab 1 failed (RuntimeError: broken region 1)" in err
    assert "region 3 of tab 1 failed (RuntimeError: broken region 3)" in err
    # It is the traceback of the first failure, printed before its short line.
    before_first_line = err[: err.index("region 1 of tab 1 failed")]
    assert "Traceback" in before_first_line
    assert "RuntimeError: broken region 1" in before_first_line


@pytest.mark.parametrize(
    ("outcomes", "region"),
    [(["error"], 1), (["error", "ok"], 1), (["ok", "error"], 2), (["ok", "ok", "error"], 3)],
)
def test_a_single_failed_region_prints_its_traceback(outcomes, region, capsys):
    # The first region that fails, which need not be the first region.
    _failing_regions(outcomes)

    err = capsys.readouterr().err
    assert err.count("Traceback") == 1
    before_line = err[: err.index(f"region {region} of tab 1 failed")]
    assert "Traceback" in before_line
    assert f"RuntimeError: broken region {region}" in before_line


def test_a_failed_region_is_reported_on_one_line(capsys, monkeypatch):
    # torch and CUDA errors often have a text on several lines: the line per
    # region must stay one line.
    def broken(*_args):
        msg = "CUDA out of memory.\nTried to allocate 2.00 GiB"
        raise RuntimeError(msg)

    _failing_regions(["error", "error"], process_error=broken)

    lines = [x for x in capsys.readouterr().err.splitlines() if "failed (" in x]
    assert lines
    for line in lines:
        assert "(RuntimeError: CUDA out of memory.); left unchanged" in line


def test_standalone_run_reports_regions_that_failed_with_an_error(tmp_path):
    run, image = _nan_standalone(tmp_path)

    result, status = run(["error", "error"])
    assert result is None
    # The reason of the first failure, as before plus.9: a folder run shows it.
    assert status == (
        "⚠️ ADetailer run failed: error while inpainting "
        "(RuntimeError: CUDA out of memory.)."
    )

    result, status = run(["error", "ok"])
    assert result is not None
    assert status == (
        "✅ ADetailer pass complete. 1 region(s) failed with an error and "
        "were left unchanged (see console)."
    )
    # Nothing carried over from the runs above.
    assert run(["ok"])[1] == "✅ ADetailer pass complete."
    assert run(None) == (image, "ℹ️ Nothing detected — image unchanged.")


# Settings -> ADetailer -> "Detailed region opacity".


def _blend_runtime():
    return _load_script(functions={"_blend_region"}, Image=Image)


def test_blend_region_mixes_the_result_with_the_picture_before():
    blend = _blend_runtime()._blend_region
    before = Image.new("RGB", (8, 8), (0, 0, 0))
    after = Image.new("RGB", (8, 8), (200, 100, 50))
    after.info["parameters"] = "face"

    half = blend(before, after, 50)
    assert half.getpixel((3, 3)) == (100, 50, 25)
    assert half.info["parameters"] == "face"
    assert blend(before, after, 0).tobytes() == before.tobytes()

    # A canvas rounded to 8 pixels and another mode are matched first.
    out = blend(Image.new("RGBA", (6, 6), (0, 0, 0, 255)), after, 50)
    assert out.size == (8, 8)
    assert out.getpixel((0, 0)) == (100, 50, 25)
    # Anything that cannot be blended keeps the result.
    assert blend(None, after, 50) is after


def _opacity_run(opts_data, outcomes=None, skip=(), **host_globals):
    """One tab with len(outcomes) regions; each returns its own colour.
    Returns the blend calls, the final image, the start image and the
    region results."""
    outcomes = outcomes or ["ok", "ok"]
    calls = []
    results = []

    def blend(before, after, opacity):
        calls.append((before, after, opacity))
        return Image.new("RGB", after.size, (0, 255, 0))

    state = _mask_state()
    done = []

    def process_images(p2):
        done.append(p2.init_images[0])
        if outcomes[len(done) - 1] == "error":
            raise RuntimeError("broken region")
        image = Image.new("RGB", (8, 8), (len(done) * 40, 0, 0))
        results.append(image)
        return SimpleNamespace(images=[image])

    run, pp, before = _detailer(
        state, process_images, n_masks=len(outcomes) + len(skip), Image=Image,
        opts=SimpleNamespace(data=opts_data), _blend_region=blend, **host_globals,
    )
    script = _script_of(run)
    script.i2i_prompts_replace = lambda p2, _pos, _neg, j: setattr(
        p2, "prompt", "[SKIP]" if j in skip else "face"
    )
    cells = dict(zip(run.__code__.co_freevars, run.__closure__))
    args = cells["Args"].cell_contents(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
        ad_inpaint_only_masked_padding=32, ad_mask_blur=4,
    )
    p = SimpleNamespace(extra_generation_params={})
    assert script._postprocess_image_inner(p, pp, args) is True
    return calls, pp.image, before, results, done


@pytest.mark.parametrize("opts_data", [{}, {"ad_region_opacity": 100}, {"ad_region_opacity": 100.0}])
def test_full_region_opacity_leaves_the_result_untouched(opts_data):
    calls, image, _before, results, _done = _opacity_run(opts_data)

    assert calls == []
    assert image is results[-1]


def test_region_opacity_blends_each_region_with_the_picture_before_it():
    calls, image, before, results, done = _opacity_run({"ad_region_opacity": 50.0})

    assert [(b, a, o) for b, a, o in calls] == [
        (before, results[0], 50), (done[1], results[1], 50),
    ]
    # The 2nd region starts from the 1st region's blended result.
    assert done[1].getpixel((0, 0)) == (0, 255, 0)
    assert image.getpixel((0, 0)) == (0, 255, 0)


def test_region_opacity_blends_after_the_color_match():
    order = []

    def match(_before, after, *_args):
        order.append("match")
        return Image.new("RGB", after.size, (0, 0, 255))

    calls, _image, _before, _results, _done = _opacity_run(
        {"ad_region_opacity": 30, "ad_match_region_colors": True},
        outcomes=["ok"], _match_region_colors=match,
    )

    order += ["blend"] * len(calls)
    assert order == ["match", "blend"]
    # The blend gets the color-matched result.
    assert calls[0][1].getpixel((0, 0)) == (0, 0, 255)


def test_region_opacity_skips_regions_that_were_not_inpainted():
    # A [SKIP] region and a region that failed are left as they were: there
    # is nothing to blend.
    calls, _image, before, results, done = _opacity_run(
        {"ad_region_opacity": 50}, outcomes=["error", "ok"], skip=(0,),
    )

    assert len(done) == 2  # the [SKIP] region never reached the host
    assert [(b, a) for b, a, _o in calls] == [(before, results[0])]


@pytest.mark.parametrize(
    ("opts_data", "written"),
    [({}, None), ({"ad_region_opacity": 100}, None), ({"ad_region_opacity": 40.0}, 40)],
)
def test_region_opacity_is_written_to_the_parameters_only_below_100(opts_data, written):
    runtime = _load_script(
        methods={"extra_params"},
        opts=SimpleNamespace(data=opts_data),
        suffix=_ui_suffix(),
        __version__="test",
    )
    params = runtime.AfterDetailerScript().extra_params([])
    assert params.get("ADetailer region opacity") == written


def test_region_opacity_is_a_settings_slider_at_100_by_default():
    script_text = _SCRIPT_PATH.read_text(encoding="utf-8")
    option = script_text[script_text.index('        "ad_region_opacity",'):]
    option = option[: option.index("shared.opts.add_option")]
    assert "default=100," in option
    assert '"minimum": 0, "maximum": 100, "step": 1' in option
    assert "component=gr.Slider" in option


_API_DEFAULT_TABS = {
    # "Remember last-used settings" on: ui.py gives the API a fresh setup.
    "remembered": (
        {"ad_model": "face_yolov8n.pt", "ad_tab_enable": True},
        {"ad_model": "None", "ad_tab_enable": False},
    ),
    # Off: the built widgets' own values, a fresh setup too.
    "fresh": (
        {"ad_model": "face_yolov8n.pt", "ad_tab_enable": True, "ad_prompt": ""},
        {"ad_model": "None", "ad_tab_enable": False, "ad_prompt": ""},
    ),
}


@pytest.mark.parametrize("build", sorted(_API_DEFAULT_TABS))
@pytest.mark.parametrize(
    ("request_args", "passes"),
    [
        # The short form of the upstream wiki: one pass per tab sent (#485).
        ([{"ad_model": "hand_yolov8n.pt"}], ["hand_yolov8n.pt"]),
        (
            [{"ad_model": "hand_yolov8n.pt"}, {"ad_model": "eyes.pt"}],
            ["hand_yolov8n.pt", "eyes.pt"],
        ),
        # Three tabs: the 3rd place holds a tab sent, not the default one.
        (
            [
                {"ad_model": "hand_yolov8n.pt"},
                {"ad_model": "eyes.pt"},
                {"ad_model": "face_yolov8n.pt"},
            ],
            ["hand_yolov8n.pt", "eyes.pt", "face_yolov8n.pt"],
        ),
        # The short form sending exactly the default tab: still one pass.
        ([{"ad_model": "face_yolov8n.pt", "ad_tab_enable": True}], ["face_yolov8n.pt"]),
        # The documented form, unchanged.
        ([True, False, {"ad_model": "hand_yolov8n.pt"}], ["hand_yolov8n.pt"]),
        # No tab sent: a fresh setup's 1st tab, unchanged.
        ([True], ["face_yolov8n.pt"]),
        # The panel's own default is off: nothing runs, unchanged.
        ([], []),
        ([False], []),
    ],
)
def test_an_api_request_runs_one_pass_per_tab_it_sends(build, request_args, passes):
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods={"is_ad_enabled", "get_args"}, ADetailerArgs=ADetailerArgs,
        ordinal=lambda n: str(n),
    )
    script = runtime.AfterDetailerScript()
    first, second = _API_DEFAULT_TABS[build]
    script._ad_api_default_tab = first
    # modules/api/api.py init_script_args: every input the request leaves out
    # keeps its default (the panel off, Skip img2img off, then each tab).
    defaults = [False, False, first, second]
    args = [*request_args, *defaults[len(request_args):]]

    ran = []
    if script.is_ad_enabled(*args):
        ran = [a.ad_model for a in script.get_args(SimpleNamespace(), *args) if not a.need_skip()]
    assert ran == passes


def test_adui_records_the_api_default_of_the_first_tab():
    # get_args compares with what the host's API reads: the 1st tab's .value.
    path = Path(__file__).resolve().parents[1] / "aaaaaa" / "ui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    adui = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "adui"
    )
    assigns = [
        ast.unparse(node) for node in ast.walk(adui) if isinstance(node, ast.Assign)
    ]
    assert "script._ad_api_default_tab = states[0].value" in assigns


def _crop_upscaler_runtime(data, *, labels=None, upscalers=("None", "Lanczos", "R-ESRGAN 4x+"), flags=None):
    shared = SimpleNamespace(cmd_opts=flags or SimpleNamespace())
    if upscalers is not None:
        shared.sd_upscalers = [SimpleNamespace(name=n) for n in upscalers]
    if labels is None:
        labels = {"upscaler_for_img2img": SimpleNamespace(section=("upscaling", "Upscaling"))}
    return _load_script(
        methods={"get_override_settings"},
        functions={"_crop_upscaler_usable", "_crop_upscaler_choices", "_is_forge_modules"},
        assigns={"AD_CROP_UPSCALER_WEBUI"},
        shared=shared,
        opts=SimpleNamespace(data=data, data_labels=labels),
        _forge_wanted_modules=lambda _args: None,
    )


@pytest.mark.parametrize(
    "flags",
    [
        SimpleNamespace(freeze_settings=True),
        SimpleNamespace(freeze_specific_settings="CLIP_stop_at_last_layers, sd_vae"),
        SimpleNamespace(freeze_settings_in_sections="sd"),
    ],
    ids=["all", "specific", "section"],
)
def test_frozen_settings_leave_the_tabs_own_clip_skip_out(flags, capsys):
    # With --freeze-settings the host refuses to set an option for the pass
    # and raises: every region of a tab with "Use separate CLIP skip" failed.
    from adetailer.args import ADetailerArgs

    labels = {
        "upscaler_for_img2img": SimpleNamespace(section=("upscaling", "Upscaling")),
        "CLIP_stop_at_last_layers": SimpleNamespace(section=("sd", "Stable Diffusion")),
    }
    runtime = _crop_upscaler_runtime({}, labels=labels, flags=flags)
    runtime._FROZEN_REPORTED.clear()
    script = runtime.AfterDetailerScript()
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_use_clip_skip=True, ad_clip_skip=2)

    assert script.get_override_settings(None, args) == {}
    assert script.get_override_settings(None, args) == {}
    err = capsys.readouterr().err
    assert err.count("settings are frozen") == 1  # once a session
    assert "'CLIP_stop_at_last_layers'" in err


def test_unfrozen_settings_keep_the_tabs_own_clip_skip():
    from adetailer.args import ADetailerArgs

    runtime = _crop_upscaler_runtime({}, flags=SimpleNamespace(freeze_settings=False))
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_use_clip_skip=True, ad_clip_skip=2)
    assert runtime.AfterDetailerScript().get_override_settings(None, args) == {
        "CLIP_stop_at_last_layers": 2
    }


# Lists of frozen options that leave CLIP skip and the upscaler out, among them
# names that only contain the option or its section ("sd", "upscaling").
_OTHER_OPTIONS_FROZEN = [
    SimpleNamespace(freeze_specific_settings="sd_model_checkpoint, sd_vae"),
    SimpleNamespace(freeze_specific_settings="CLIP_stop_at_last_layers_x, upscaler_for_img2img_x"),
    SimpleNamespace(freeze_settings_in_sections="ui"),
    SimpleNamespace(freeze_settings_in_sections="sd_extra, upscaling_extra"),
    SimpleNamespace(
        freeze_settings=False,
        freeze_specific_settings="sd_vae",
        freeze_settings_in_sections="ui",
    ),
]
_OTHER_OPTIONS_IDS = ["specific", "specific-longer-name", "section", "section-longer-name", "both"]


@pytest.mark.parametrize("flags", _OTHER_OPTIONS_FROZEN, ids=_OTHER_OPTIONS_IDS)
def test_settings_frozen_by_name_leave_the_tabs_own_clip_skip_free(flags, capsys):
    # Only the options in the lists are frozen: with any other one the tab
    # would lose its CLIP skip for a list that does not name it.
    from adetailer.args import ADetailerArgs

    labels = {
        "upscaler_for_img2img": SimpleNamespace(section=("upscaling", "Upscaling")),
        "CLIP_stop_at_last_layers": SimpleNamespace(section=("sd", "Stable Diffusion")),
    }
    runtime = _crop_upscaler_runtime({}, labels=labels, flags=flags)
    runtime._FROZEN_REPORTED.clear()
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_use_clip_skip=True, ad_clip_skip=2)

    assert runtime.AfterDetailerScript().get_override_settings(None, args) == {
        "CLIP_stop_at_last_layers": 2
    }
    assert "settings are frozen" not in capsys.readouterr().err


@pytest.mark.parametrize("flags", _OTHER_OPTIONS_FROZEN, ids=_OTHER_OPTIONS_IDS)
def test_settings_frozen_by_name_leave_the_crop_upscaler_free(flags, capsys):
    from adetailer.args import ADetailerArgs

    runtime = _crop_upscaler_runtime({"ad_crop_upscaler": "R-ESRGAN 4x+"}, flags=flags)
    runtime._FROZEN_REPORTED.clear()
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_inpaint_only_masked=True)

    override = runtime.AfterDetailerScript().get_override_settings(None, args)
    assert override["upscaler_for_img2img"] == "R-ESRGAN 4x+"
    assert "settings are frozen" not in capsys.readouterr().err


@pytest.mark.parametrize("only_masked", [True, False])
def test_crop_upscaler_setting_gives_the_pass_its_upscaler(only_masked):
    # The host enlarges the area a pass inpaints with "Upscaler for img2img".
    from adetailer.args import ADetailerArgs

    runtime = _crop_upscaler_runtime({"ad_crop_upscaler": "R-ESRGAN 4x+"})
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_inpaint_only_masked=only_masked)
    override = runtime.AfterDetailerScript().get_override_settings(None, args)
    assert override["upscaler_for_img2img"] == "R-ESRGAN 4x+"


@pytest.mark.parametrize(
    ("data", "kwargs"),
    [
        ({}, {}),  # never saved: the first choice
        ({"ad_crop_upscaler": "Use the WebUI's img2img upscaler"}, {}),
        # An upscaler that is no longer installed.
        ({"ad_crop_upscaler": "4x-Removed"}, {}),
        # A host without the option, or without the list of upscalers.
        ({"ad_crop_upscaler": "R-ESRGAN 4x+"}, {"labels": {}}),
        ({"ad_crop_upscaler": "R-ESRGAN 4x+"}, {"upscalers": None}),
        # Frozen settings: the host's opts.set would stop the pass.
        ({"ad_crop_upscaler": "R-ESRGAN 4x+"}, {"flags": SimpleNamespace(freeze_settings=True)}),
        (
            {"ad_crop_upscaler": "R-ESRGAN 4x+"},
            {"flags": SimpleNamespace(freeze_specific_settings="sd_vae, upscaler_for_img2img")},
        ),
        (
            {"ad_crop_upscaler": "R-ESRGAN 4x+"},
            {"flags": SimpleNamespace(freeze_settings_in_sections="upscaling")},
        ),
    ],
)
def test_crop_upscaler_setting_keeps_the_webui_upscaler_otherwise(data, kwargs):
    from adetailer.args import ADetailerArgs

    runtime = _crop_upscaler_runtime(data, **kwargs)
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_inpaint_only_masked=True)
    override = runtime.AfterDetailerScript().get_override_settings(None, args)
    assert "upscaler_for_img2img" not in override


@pytest.mark.parametrize(
    ("upscalers", "expected"),
    [
        (("None", "Lanczos", "R-ESRGAN 4x+"), ["None", "Lanczos", "R-ESRGAN 4x+"]),
        ((), []),
        (None, []),
    ],
)
def test_crop_upscaler_menu_lists_the_webui_upscalers(upscalers, expected):
    runtime = _crop_upscaler_runtime({}, upscalers=upscalers)
    choices = runtime._crop_upscaler_choices()["choices"]
    assert choices == ["Use the WebUI's img2img upscaler", *expected]


def test_crop_upscaler_option_is_registered_with_the_first_choice():
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    settings = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "on_ui_settings"
    )
    call = next(
        node for node in ast.walk(settings)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "add_option"
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "ad_crop_upscaler"
    )
    info = ast.unparse(call.args[1])
    assert "default=AD_CROP_UPSCALER_WEBUI" in info
    assert "component_args=_crop_upscaler_choices" in info


def test_gallery_previews_option_says_the_script_menu_hides_them():
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    settings = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "on_ui_settings"
    )
    call = next(
        node for node in ast.walk(settings)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "add_option"
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "ad_gallery_previews"
    )
    info = next(
        node.args[0].value for node in ast.walk(call.args[1])
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "info"
    )
    assert "not shown while a script of the Script menu is selected" in info
    # One plain text block.
    assert not any(mark in info for mark in ("**", "`", "[", "\n"))


def test_api_tab_with_an_empty_model_is_off_like_none():
    # An API request may send "ad_model": "" for a tab it does not use. That
    # tab is off, like "None": alone it leaves ADetailer off, and next to a
    # real tab it does not count (it used to fail with "Model '' not found"
    # and stop the tabs after it).
    from adetailer.args import ADetailerArgs

    runtime = _load_script(methods={"is_ad_enabled"}, ADetailerArgs=ADetailerArgs)
    script = runtime.AfterDetailerScript()

    assert script.is_ad_enabled(True, False, {"ad_model": ""}) is False
    assert script.is_ad_enabled({"ad_model": "  "}) is False
    assert script.is_ad_enabled(
        True, False, {"ad_model": ""}, {"ad_model": "face_yolov8n.pt"}
    ) is True


@pytest.mark.parametrize(
    ("flags", "system", "expect"),
    [
        # AUTOMATIC1111 / Forge: --use-cpu all (or adetailer) runs it on CPU.
        ({"use_cpu": ["all"]}, "Windows", "cpu"),
        ({"use_cpu": ["adetailer"]}, "Windows", "cpu"),
        ({"use_cpu": "all"}, "Windows", "cpu"),
        ({"use_cpu": ["all"]}, "Darwin", "cpu"),
        ({"use_cpu": ["sd", "interrogate"]}, "Windows", ""),
        # Forge Neo has no use_cpu; --cpu runs everything on CPU there.
        ({"cpu": True}, "Windows", "cpu"),
        ({"cpu": True}, "Darwin", "cpu"),
        # Forge: --always-cpu.
        ({"always_cpu": True}, "Windows", "cpu"),
        # Unchanged: the low-VRAM flags, macOS, and a GPU WebUI.
        ({"lowvram": True}, "Windows", "cpu"),
        # Forge Neo: --novram, like lowvram (macOS keeps its default).
        ({"novram": True}, "Windows", "cpu"),
        ({"novram": True}, "Darwin", ""),
        ({"medvram": True}, "Darwin", ""),
        ({"cpu": False, "use_cpu": None}, "Windows", ""),
        ({}, "Windows", ""),
    ],
)
def test_detector_runs_on_cpu_when_the_whole_webui_does(flags, system, expect):
    cmd_opts = SimpleNamespace(**flags)
    runtime = _load_script(
        methods={"get_ultralytics_device"},
        shared=SimpleNamespace(cmd_opts=cmd_opts),
        cmd_opts=cmd_opts,
        platform=SimpleNamespace(system=lambda: system),
    )

    assert runtime.AfterDetailerScript.get_ultralytics_device() == expect


# Settings -> ADetailer -> "Max inpaint size, pixels per side (0 = no limit)".


def _cap_runtime():
    return _load_script(functions={"_cap_inpaint_size"})._cap_inpaint_size


@pytest.mark.parametrize(
    ("size", "max_side", "capped"),
    [
        ((4800, 3200), 0, (4800, 3200)),  # 0 = no limit
        ((1024, 768), 1024, (1024, 768)),  # already fits
        ((4800, 3200), 2048, (2048, 1360)),  # landscape
        ((3200, 4800), 2048, (1360, 2048)),  # portrait
        ((4096, 128), 1024, (1024, 64)),  # never below 64
        ((128, 4096), 1024, (64, 1024)),  # never below 64, on the width too
    ],
)
def test_cap_inpaint_size_keeps_the_shape_and_multiples_of_8(size, max_side, capped, capsys):
    assert _cap_runtime()(*size, max_side) == capped
    out = capsys.readouterr().out
    if capped == size:
        assert out == ""
    else:
        line = f"[-] ADetailer: inpaint size {size[0]}x{size[1]} -> {capped[0]}x{capped[1]}"
        assert line in out
        assert out.isascii()


def test_cap_inpaint_size_longer_side_is_exactly_the_limit():
    from fractions import Fraction

    cap = _cap_runtime()
    for longest in range(1032, 6000, 8):
        for other in (64, 520, 1000, longest):
            w, h = cap(longest, other, 1024)
            assert w == 1024
            assert h == max(64, int(Fraction(other * 1024, longest)) // 8 * 8)
            assert h % 8 == 0


def _max_side_fix_p2(opts_data, **arg_values):
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    runtime = _load_script(
        methods={
            "fix_p2", "get_dynamic_denoise_strength", "get_optimal_crop_image_size",
            "get_seed", "get_each_tab_seed",
        },
        opts=SimpleNamespace(data=opts_data),
        shared=SimpleNamespace(opts=SimpleNamespace(data={}), sd_model=None),
        get_i=lambda _p: 0,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    p2 = SimpleNamespace(width=1024, height=1024, denoising_strength=0.4)
    args = ADetailerArgs(ad_model="person_yolov8n-seg.pt", **arg_values)
    outer = SimpleNamespace(seed=1, subseed=1, all_seeds=[1], all_subseeds=[1])
    # A 600 x 400 detection on a 1536 x 1536 picture.
    pred = SimpleNamespace(bboxes=[[100, 100, 700, 500]])
    runtime.AfterDetailerScript().fix_p2(
        outer, p2, SimpleNamespace(image=Image.new("RGB", (1536, 1536))), args, pred, 0
    )
    return p2.width, p2.height


_SCALE_8 = {"ad_use_resolution_scale": True, "ad_resolution_scale": 8.0}


@pytest.mark.parametrize(
    ("opts_data", "arg_values", "size"),
    [
        # Off by default: Scale inpaint to bbox 8x asks for 4800 x 3200.
        ({}, _SCALE_8, (4800, 3200)),
        ({"ad_max_inpaint_side": 0}, _SCALE_8, (4800, 3200)),
        ({"ad_max_inpaint_side": "x"}, _SCALE_8, (4800, 3200)),
        # Capped, with the same shape.
        ({"ad_max_inpaint_side": 2048}, _SCALE_8, (2048, 1360)),
        ({"ad_max_inpaint_side": 2048.0}, _SCALE_8, (2048, 1360)),
        # The size from the inpaint size (and bbox matching) is capped too.
        ({"ad_max_inpaint_side": 768}, {}, (768, 768)),
        (
            {"ad_max_inpaint_side": 512, "ad_match_inpaint_bbox_size": "Free"},
            {},
            (512, 344),
        ),
        # A size the user set, or whole-picture inpaint, is left alone.
        (
            {"ad_max_inpaint_side": 512},
            {"ad_use_inpaint_width_height": True, **_SCALE_8},
            (1024, 1024),
        ),
        (
            {"ad_max_inpaint_side": 512},
            {"ad_inpaint_only_masked": False, **_SCALE_8},
            (1024, 1024),
        ),
    ],
)
def test_max_inpaint_size_caps_the_region_canvas(opts_data, arg_values, size):
    assert _max_side_fix_p2(opts_data, **arg_values) == size


@pytest.mark.parametrize(
    ("opts_data", "written"),
    [({}, None), ({"ad_max_inpaint_side": 0}, None), ({"ad_max_inpaint_side": 2048.0}, 2048)],
)
def test_max_inpaint_size_is_written_to_the_parameters_only_when_set(opts_data, written):
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods={"extra_params"},
        opts=SimpleNamespace(data=opts_data),
        suffix=_ui_suffix(),
        __version__="test",
    )
    tab = ADetailerArgs(ad_model="face_yolov8n.pt")
    params = runtime.AfterDetailerScript().extra_params([tab])
    assert params.get("ADetailer max inpaint size") == written


@pytest.mark.parametrize(
    ("tabs", "written"),
    [
        # No tab the limit applies to: not written.
        ([], None),
        ([{"ad_model": "face_yolov8n.pt", "ad_use_inpaint_width_height": True}], None),
        ([{"ad_model": "face_yolov8n.pt", "ad_inpaint_only_masked": False}], None),
        ([{"ad_model": "None"}], None),
        ([{"ad_model": "face_yolov8n.pt", "ad_tab_enable": False}], None),
        # One running tab it applies to is enough.
        (
            [
                {"ad_model": "face_yolov8n.pt", "ad_use_inpaint_width_height": True},
                {"ad_model": "hand_yolov8n.pt"},
            ],
            1024,
        ),
    ],
)
def test_max_inpaint_size_is_written_only_when_a_running_tab_uses_it(tabs, written):
    # The limit applies only with "Inpaint only masked" and without "Use
    # separate width/height": the parameters must not claim it otherwise.
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods={"extra_params"},
        opts=SimpleNamespace(data={"ad_max_inpaint_side": 1024}),
        suffix=_ui_suffix(),
        __version__="test",
    )
    arg_list = [ADetailerArgs(**values) for values in tabs]
    params = runtime.AfterDetailerScript().extra_params(arg_list)
    assert params.get("ADetailer max inpaint size") == written


def test_max_inpaint_size_is_a_settings_slider_off_by_default():
    script_text = _SCRIPT_PATH.read_text(encoding="utf-8")
    option = script_text[script_text.index('        "ad_max_inpaint_side",'):]
    option = option[: option.index("shared.opts.add_option")]
    assert "default=0," in option
    assert '"minimum": 0, "maximum": 4096, "step": 64' in option
    assert "component=gr.Slider" in option


# Settings -> ADetailer -> "Try to match inpainting size to bounding box size":
# the "1 megapixel (SDXL, Flux and newer)" choice.

_MEGAPIXEL = "1 megapixel (SDXL, Flux and newer)"


def test_megapixel_size_keeps_the_shape_in_multiples_of_64_near_1024_squared():
    from adetailer.opts import optimal_crop_size

    for tenths in range(25, 401):  # every shape from 1:4 to 4:1
        ratio = tenths / 100
        width, height = optimal_crop_size.megapixel([0, 0, 100 * ratio, 100])
        assert width % 64 == 0
        assert height % 64 == 0
        assert width >= 64
        assert height >= 64
        assert abs(width * height - 1024 * 1024) <= 0.1 * 1024 * 1024
        # The shape is the box's, up to the rounding to 64.
        assert abs(width / height - ratio) / ratio < 0.15, (ratio, width, height)


@pytest.mark.parametrize(
    ("bbox", "size"),
    [
        ([0, 0, 900, 900], (1024, 1024)),
        ([10, 10, 210, 260], (896, 1152)),  # a face, 200 x 250
        ([0, 0, 600, 400], (1280, 832)),
        # Kept between 1:4 and 4:1.
        ([0, 0, 120, 500], (512, 2048)),
        ([0, 0, 500, 120], (2048, 512)),
        ([0, 0, 10, 3000], (512, 2048)),
        ([0, 0, 3000, 10], (2048, 512)),
        # A tiny box is brought up to about 1 megapixel too.
        ([5, 5, 7, 8], (832, 1280)),
        ([5, 5, 6, 6], (1024, 1024)),
        # A box with no width or height does not divide by zero.
        ([5, 5, 5, 100], (512, 2048)),
        ([5, 5, 100, 5], (2048, 512)),
        # A fractional box, as a merged mask can give.
        ([0.5, 0.5, 300.5, 200.5], (1280, 832)),
    ],
)
def test_megapixel_size_of_typical_tiny_and_long_boxes(bbox, size):
    from adetailer.opts import optimal_crop_size

    assert optimal_crop_size.megapixel(bbox) == size


def test_megapixel_size_needs_a_box_of_four_numbers():
    from adetailer.opts import optimal_crop_size

    with pytest.raises(ValueError, match="bbox length must be 4"):
        optimal_crop_size.megapixel([0, 0, 10])


def _match_fix_p2(match, opts_data=None, *, sdxl=False, bbox=(10, 10, 210, 260), **arg_values):
    """p2's size after fix_p2, with the bbox size matching on ``match``, for a
    region inpainted at 512 x 768 on a 1024 x 1024 picture."""
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    runtime = _load_script(
        methods={
            "fix_p2", "get_dynamic_denoise_strength", "get_optimal_crop_image_size",
            "get_seed", "get_each_tab_seed",
        },
        opts=SimpleNamespace(
            data={"ad_match_inpaint_bbox_size": match, **(opts_data or {})}
        ),
        shared=SimpleNamespace(
            opts=SimpleNamespace(data={}), sd_model=SimpleNamespace(is_sdxl=sdxl)
        ),
        get_i=lambda _p: 0,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    p2 = SimpleNamespace(width=512, height=768, denoising_strength=0.4, image_mask=None)
    args = ADetailerArgs(ad_model="face_yolov8n.pt", **arg_values)
    outer = SimpleNamespace(seed=1, subseed=1, all_seeds=[1], all_subseeds=[1])
    runtime.AfterDetailerScript().fix_p2(
        outer, p2, SimpleNamespace(image=Image.new("RGB", (1024, 1024))), args,
        SimpleNamespace(bboxes=[list(bbox)]), 0,
    )
    return p2.width, p2.height


@pytest.mark.parametrize(
    ("opts_data", "bbox", "size"),
    [
        # Any model (here not SDXL): no model check, unlike Strict.
        ({}, (10, 10, 210, 260), (896, 1152)),
        ({}, (0, 0, 120, 500), (512, 2048)),
        ({}, (0, 0, 900, 900), (1024, 1024)),
        # "Max inpaint size" is applied after, keeping the shape.
        ({"ad_max_inpaint_side": 768}, (10, 10, 210, 260), (592, 768)),
        ({"ad_max_inpaint_side": 768}, (0, 0, 120, 500), (192, 768)),
        ({"ad_max_inpaint_side": 768}, (0, 0, 900, 900), (768, 768)),
        ({"ad_max_inpaint_side": 2048}, (0, 0, 120, 500), (512, 2048)),
    ],
)
def test_megapixel_match_sizes_the_region_then_max_inpaint_size_caps_it(
    opts_data, bbox, size
):
    assert _match_fix_p2(_MEGAPIXEL, opts_data, bbox=bbox) == size


@pytest.mark.parametrize(
    ("arg_values", "size"),
    [
        # "Use separate width/height" wins: the tab's size stays (fix_p2 does
        # not change p2, which get_i2i_p already set to it).
        ({"ad_use_inpaint_width_height": True}, (512, 768)),
        # Whole-picture inpaint keeps the size get_i2i_p set.
        ({"ad_inpaint_only_masked": False}, (512, 768)),
        # "Scale inpaint to bbox" takes its place: 200 x 250 at 1.5.
        ({"ad_use_resolution_scale": True, "ad_resolution_scale": 1.5}, (296, 368)),
        # None of them: about 1 megapixel.
        ({}, (896, 1152)),
    ],
)
def test_megapixel_match_keeps_the_priorities_of_fix_p2(arg_values, size):
    assert _match_fix_p2(_MEGAPIXEL, **arg_values) == size


@pytest.mark.parametrize(
    ("match", "sdxl", "bbox", "size"),
    [
        # The sizes the three old choices gave before "1 megapixel" came.
        ("Off", False, (10, 10, 210, 260), (512, 768)),
        ("Off", True, (0, 0, 120, 500), (512, 768)),
        ("Free", False, (10, 10, 210, 260), (616, 768)),
        ("Free", False, (0, 0, 600, 400), (768, 512)),
        ("Free", False, (0, 0, 120, 500), (184, 768)),
        ("Strict (SDXL only)", True, (10, 10, 210, 260), (896, 1152)),
        ("Strict (SDXL only)", True, (0, 0, 120, 500), (640, 1536)),
        ("Strict (SDXL only)", True, (0, 0, 600, 400), (1216, 832)),
        ("Strict (SDXL only)", False, (0, 0, 600, 400), (512, 768)),
        # An unknown saved value still keeps the size.
        ("Something else", False, (0, 0, 600, 400), (512, 768)),
    ],
)
def test_off_strict_and_free_give_the_same_sizes_as_before(match, sdxl, bbox, size):
    assert _match_fix_p2(match, sdxl=sdxl, bbox=bbox) == size


def test_megapixel_is_the_fourth_choice_and_the_old_values_are_unchanged():
    from adetailer.args import INPAINT_BBOX_MATCH_MODES, InpaintBBoxMatchMode

    # Saved settings keep the strings of the three old choices.
    assert INPAINT_BBOX_MATCH_MODES == [
        "Off", "Strict (SDXL only)", "Free", _MEGAPIXEL,
    ]
    assert InpaintBBoxMatchMode.MEGAPIXEL.value == _MEGAPIXEL

    script_text = _SCRIPT_PATH.read_text(encoding="utf-8")
    option = script_text[
        script_text.index('        "ad_match_inpaint_bbox_size",\n        shared.OptionInfo('):
    ]
    option = option[: option.index("shared.opts.add_option")]
    assert "default=InpaintBBoxMatchMode.OFF.value" in option
    assert '"choices": INPAINT_BBOX_MATCH_MODES' in option
    info = re.search(r'\.info\(\s*"([^"]*)"\s*\)', option).group(1)
    # One plain block of text (translations replace whole text nodes).
    for mark in ("**", "`", "[", "\n", "<"):
        assert mark not in info
    assert "1 megapixel works with any model" in info
    assert "SD1.5" in info
    assert "four times the time and video memory" in info


@pytest.mark.parametrize(
    ("match", "tabs", "written"),
    [
        # Not the 1 megapixel choice: nothing written, as for Strict and Free.
        (None, [{"ad_model": "face_yolov8n.pt"}], None),
        ("Off", [{"ad_model": "face_yolov8n.pt"}], None),
        ("Free", [{"ad_model": "face_yolov8n.pt"}], None),
        ("Strict (SDXL only)", [{"ad_model": "face_yolov8n.pt"}], None),
        # On, with a running tab it applies to.
        (_MEGAPIXEL, [{"ad_model": "face_yolov8n.pt"}], "1 MP"),
        # On, but no tab it applies to.
        (_MEGAPIXEL, [], None),
        (_MEGAPIXEL, [{"ad_model": "None"}], None),
        (_MEGAPIXEL, [{"ad_model": "face_yolov8n.pt", "ad_tab_enable": False}], None),
        (_MEGAPIXEL, [{"ad_model": "face_yolov8n.pt", "ad_inpaint_only_masked": False}], None),
        (
            _MEGAPIXEL,
            [{"ad_model": "face_yolov8n.pt", "ad_use_inpaint_width_height": True}],
            None,
        ),
        (
            _MEGAPIXEL,
            [{"ad_model": "face_yolov8n.pt", "ad_use_resolution_scale": True}],
            None,
        ),
        # One running tab it applies to is enough.
        (
            _MEGAPIXEL,
            [
                {"ad_model": "face_yolov8n.pt", "ad_use_resolution_scale": True},
                {"ad_model": "hand_yolov8n.pt"},
            ],
            "1 MP",
        ),
    ],
)
def test_megapixel_match_is_written_to_the_parameters_only_when_it_applies(
    match, tabs, written
):
    from adetailer.args import ADetailerArgs

    data = {} if match is None else {"ad_match_inpaint_bbox_size": match}
    runtime = _load_script(
        methods={"extra_params"},
        opts=SimpleNamespace(data=data),
        suffix=_ui_suffix(),
        __version__="test",
    )
    arg_list = [ADetailerArgs(**values) for values in tabs]
    params = runtime.AfterDetailerScript().extra_params(arg_list)
    assert params.get("ADetailer inpaint size match") == written


def test_megapixel_parameters_line_is_read_back_as_written():
    # The infotext parser of AUTOMATIC1111 and Forge reads "key: value"
    # pairs split at commas: the line must come back whole on paste.
    pattern = re.compile(r'\s*(\w[\w \-/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)')
    line = "Steps: 20, ADetailer inpaint size match: 1 MP, ADetailer version: test"
    pairs = {k: v for k, v in pattern.findall(line)}
    assert pairs["ADetailer inpaint size match"] == "1 MP"


# Settings -> ADetailer -> "Hide detection boxes from the live preview".


def _live_preview_run(opts_data):
    shown = []
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=shown.append,
    )
    saved = []

    def process_images(p2):
        return SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")])

    run, pp, before = _detailer(
        state, process_images, n_masks=1, Image=Image,
        opts=SimpleNamespace(data=opts_data),
    )
    script = _script_of(run)
    script.save_image = lambda _p, image, **kwargs: saved.append(
        (image, kwargs.get("condition"))
    )
    cells = dict(zip(run.__code__.co_freevars, run.__closure__))
    args = cells["Args"].cell_contents(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
        ad_inpaint_only_masked_padding=32, ad_mask_blur=4,
    )
    p = SimpleNamespace(extra_generation_params={})
    assert script._postprocess_image_inner(p, pp, args) is True
    # The preview with the boxes is the detector's preview image.
    return shown, saved, before


@pytest.mark.parametrize(
    "opts_data", [{}, {"ad_hide_live_preview_boxes": False}]
)
def test_live_preview_shows_the_detection_boxes_by_default(opts_data):
    shown, saved, boxes = _live_preview_run(opts_data)
    assert shown == [boxes]
    assert (boxes, "ad_save_previews") in saved


def test_hide_detection_boxes_keeps_them_out_of_the_live_preview():
    shown, saved, boxes = _live_preview_run({"ad_hide_live_preview_boxes": True})
    assert shown == []
    # "Save mask previews" still gets the preview with the boxes.
    assert (boxes, "ad_save_previews") in saved


def test_hide_detection_boxes_is_a_settings_checkbox_off_by_default():
    script_text = _SCRIPT_PATH.read_text(encoding="utf-8")
    option = script_text[script_text.index('        "ad_hide_live_preview_boxes",'):]
    option = option[: option.index("shared.opts.add_option")]
    assert "default=False," in option
    assert "component=" not in option


# Settings -> ADetailer -> "Show detection previews in the results gallery".


def _gallery_preview_run(opts_data, p):
    # One detailer pass on a fake detector: returns the detector's preview.
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )

    def process_images(p2):
        return SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")])

    run, pp, before = _detailer(
        state, process_images, n_masks=1, Image=Image,
        opts=SimpleNamespace(data=opts_data),
        _GALLERY_PREVIEWS_MAX=_gallery_previews_max(),
    )
    script = _script_of(run)
    script.infotext = lambda _p: "face, Steps: 20, Seed: 7"
    cells = dict(zip(run.__code__.co_freevars, run.__closure__))
    args = cells["Args"].cell_contents(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
        ad_inpaint_only_masked_padding=32, ad_mask_blur=4,
    )
    assert script._postprocess_image_inner(p, pp, args) is True
    return before


@pytest.mark.parametrize("opts_data", [{}, {"ad_gallery_previews": False}])
def test_gallery_previews_are_not_kept_when_the_option_is_off(opts_data):
    p = SimpleNamespace(extra_generation_params={})
    _gallery_preview_run(opts_data, p)
    assert not hasattr(p, "_ad_gallery_previews")


@pytest.mark.parametrize("hide_boxes", [False, True])
def test_gallery_previews_keep_each_preview_with_its_parameters(hide_boxes):
    # "Hide detection boxes from the live preview" does not change them.
    p = SimpleNamespace(extra_generation_params={})
    opts_data = {"ad_gallery_previews": True, "ad_hide_live_preview_boxes": hide_boxes}
    boxes = _gallery_preview_run(opts_data, p)
    assert p._ad_gallery_previews == [(boxes, "face, Steps: 20, Seed: 7")]
    # A second pass (the next tab or the next image) is added after it.
    _gallery_preview_run(opts_data, p)
    assert len(p._ad_gallery_previews) == 2


@pytest.mark.parametrize("flag", ["is_api", "_ad_standalone"])
def test_gallery_previews_are_not_kept_for_api_or_standalone_runs(flag):
    p = SimpleNamespace(extra_generation_params={}, **{flag: True})
    _gallery_preview_run({"ad_gallery_previews": True}, p)
    assert not hasattr(p, "_ad_gallery_previews")


@pytest.mark.parametrize(
    ("script_args", "kept"),
    [
        # The Script menu on None (0, or None as the host reads it too):
        # kept as before.
        ((0, 512, True), 1),
        ([], 1),
        ((None, 512), 1),
        # A script picked there (SD upscale, Prompt matrix...) reads the
        # result by position: nothing kept, also when the value is unclear.
        ((3, 512, True), 0),
        (("x", 512), 0),
    ],
)
def test_gallery_previews_are_not_kept_with_a_script_of_the_script_menu(
    script_args, kept
):
    p = SimpleNamespace(extra_generation_params={}, script_args=script_args)
    _gallery_preview_run({"ad_gallery_previews": True}, p)
    assert len(getattr(p, "_ad_gallery_previews", [])) == kept


@pytest.mark.parametrize(
    ("script_args", "added"), [((0, 1), 1), ((None, 1), 1), ((3, 1), 0), (("x", 1), 0)]
)
def test_gallery_postprocess_adds_nothing_with_a_script_of_the_script_menu(
    script_args, added
):
    p = SimpleNamespace(
        script_args=script_args,
        _ad_gallery_previews=[(Image.new("RGB", (8, 8)), "params")],
    )
    processed = _processed()
    _gallery_postprocess().postprocess(p, processed)
    assert len(processed.images) == len(processed.infotexts) == 2 + added
    assert p._ad_gallery_previews == []


def _gallery_previews_max():
    # The module-level limit, read from the script (the tests load only some
    # of its names).
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(target, "id", "") == "_GALLERY_PREVIEWS_MAX"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    return 32


def test_gallery_previews_stop_at_the_limit_and_say_so_once(capsys):
    assert _gallery_previews_max() == 32
    p = SimpleNamespace(extra_generation_params={})
    for _ in range(34):
        _gallery_preview_run({"ad_gallery_previews": True}, p)
    # The others are not kept in memory.
    assert len(p._ad_gallery_previews) == 32
    lines = [
        line for line in capsys.readouterr().out.splitlines()
        if "results gallery" in line
    ]
    assert len(lines) == 1
    assert "first 32 detection previews" in lines[0]
    assert "'Save mask previews'" in lines[0]
    assert lines[0].isascii()
    # The next generation starts again from zero and may say it again.
    processed = _processed()
    _gallery_postprocess().postprocess(p, processed)
    assert len(processed.images) == 2 + 32
    assert p._ad_gallery_previews == []
    assert not p._ad_gallery_previews_full


def _gallery_postprocess(pnginfo=True):
    runtime = _load_script(
        methods={"postprocess"},
        opts=SimpleNamespace(data={}, enable_pnginfo=pnginfo),
    )
    return runtime.AfterDetailerScript()


def _processed(n_images=2, grid=False, infotexts=None):
    images = [Image.new("RGB", (8, 8), "blue") for _ in range(n_images)]
    texts = [f"image {i}" for i in range(n_images)]
    if grid:
        images.insert(0, Image.new("RGB", (16, 8), "green"))
        texts.insert(0, "grid")
    return SimpleNamespace(
        images=images,
        infotexts=texts if infotexts is None else infotexts,
        info=texts[0],
        index_of_first_image=1 if grid else 0,
    )


def test_gallery_postprocess_leaves_the_result_alone_without_previews():
    processed = _processed(grid=True)
    images, texts = list(processed.images), list(processed.infotexts)
    _gallery_postprocess().postprocess(SimpleNamespace(), processed)
    assert processed.images == images
    assert processed.infotexts == texts
    assert processed.index_of_first_image == 1


def test_gallery_postprocess_adds_the_previews_after_the_images():
    first = Image.new("RGB", (8, 8), "white")
    second = Image.new("RGB", (8, 8), "black")
    p = SimpleNamespace(
        _ad_gallery_previews=[(first, "image 0 params"), (second, "")]
    )
    processed = _processed(grid=True)
    generated = list(processed.images)
    _gallery_postprocess().postprocess(p, processed)
    # The grid and the generated images keep their places.
    assert processed.images == [*generated, first, second]
    assert processed.index_of_first_image == 1
    # Each preview has its parameters at the same index; one without its own
    # takes the job's, so Save and Send to can still read a seed.
    assert processed.infotexts == [
        "grid", "image 0", "image 1", "image 0 params", "grid"
    ]
    assert first.info["parameters"] == "image 0 params"
    # Shown once: the next job starts empty.
    assert p._ad_gallery_previews == []


def test_gallery_postprocess_keeps_the_parameters_out_of_the_previews_without_pnginfo():
    # "Save text information about generation parameters" off: AUTOMATIC1111
    # writes every text of image.info into the gallery's temporary PNG, so
    # the previews carry none; the gallery still gets their parameters.
    first = Image.new("RGB", (8, 8), "white")
    second = Image.new("RGB", (8, 8), "black")
    p = SimpleNamespace(
        _ad_gallery_previews=[(first, "image 0 params"), (second, "")]
    )
    processed = _processed(grid=True)
    generated = list(processed.images)
    _gallery_postprocess(pnginfo=False).postprocess(p, processed)
    assert "parameters" not in first.info
    assert "parameters" not in second.info
    assert processed.images == [*generated, first, second]
    assert processed.infotexts == [
        "grid", "image 0", "image 1", "image 0 params", "grid"
    ]
    assert p._ad_gallery_previews == []


def test_gallery_postprocess_fills_the_parameters_of_returned_masks():
    # AUTOMATIC1111 returns an inpainting mask with no parameters of its own.
    preview = Image.new("RGB", (8, 8), "white")
    p = SimpleNamespace(_ad_gallery_previews=[(preview, "preview params")])
    processed = _processed(n_images=2, infotexts=["image 0"])
    _gallery_postprocess().postprocess(p, processed)
    assert len(processed.infotexts) == len(processed.images) == 3
    assert processed.infotexts[-1] == "preview params"


def test_gallery_postprocess_keeps_the_parameters_of_another_scripts_extra_images():
    # A script that ran first left its picture in processed.extra_images and
    # its parameters at the end of infotexts, as postprocess() itself does
    # for Forge Neo's "PiD Integrated" (see the stand-in tests below). The
    # gallery shows images + extra_images, so the previews' parameters go
    # after the images' ones, not after the extra picture's.
    first = Image.new("RGB", (8, 8), "white")
    second = Image.new("RGB", (8, 8), "black")
    p = SimpleNamespace(
        _ad_gallery_previews=[(first, "preview 0"), (second, "preview 1")]
    )
    processed = _processed(n_images=1, infotexts=["image 0", "pid pass"])
    pid = Image.new("RGB", (32, 32), "red")
    processed.extra_images = [pid]
    generated = list(processed.images)
    _gallery_postprocess().postprocess(p, processed)
    gallery = processed.images + processed.extra_images
    assert gallery == [*generated, first, second, pid]
    assert list(zip(gallery, processed.infotexts)) == [
        (generated[0], "image 0"), (first, "preview 0"), (second, "preview 1"),
        (pid, "pid pass"),
    ]


def test_gallery_postprocess_adds_nothing_to_an_api_response():
    p = SimpleNamespace(
        is_api=True,
        _ad_gallery_previews=[(Image.new("RGB", (8, 8)), "params")],
    )
    processed = _processed()
    images, texts = list(processed.images), list(processed.infotexts)
    _gallery_postprocess().postprocess(p, processed)
    assert processed.images == images
    assert processed.infotexts == texts
    assert p._ad_gallery_previews == []


def test_gallery_postprocess_keeps_the_previews_for_the_stand_in_result():
    # postprocess_image() restarts the other scripts with an empty stand-in
    # result on a copy of p, which shares the list: the real result needs it.
    kept = [(Image.new("RGB", (8, 8)), "params")]
    real_p = SimpleNamespace(_ad_gallery_previews=kept)
    dummy = SimpleNamespace(images=[], infotexts=[], info="")
    _gallery_postprocess().postprocess(copy(real_p), dummy)
    assert dummy.images == []
    assert real_p._ad_gallery_previews is kept
    assert len(kept) == 1


class _NeoProcessed:
    # Forge Neo modules/processing.py: one default list for every result that
    # is not given its own, as the stand-in result of postprocess_image() is.
    def __init__(
        self, p, images_list, seed=-1, info="", infotexts=None, extra_images_list=[]  # noqa: B006
    ):
        self.images = images_list
        self.extra_images = extra_images_list
        self.info = info
        self.infotexts = infotexts or [info] * len(images_list)


class _A1111Processed:
    # AUTOMATIC1111 1.10 modules/processing.py: no extra images at all.
    def __init__(self, p, images_list, seed=-1, info="", infotexts=None):
        self.images = images_list
        self.info = info
        self.infotexts = infotexts or [info] * len(images_list)


class _PiD:
    # Forge Neo's built-in "PiD Integrated" (sd_forge_pid/scripts/pid.py): a
    # picture made in post_sample waits for the first postprocess to come.
    def __init__(self):
        self.results = []

    def postprocess(self, _p, processed, *_args):
        for image, info in self.results:
            processed.extra_images.append(image)
            processed.infotexts.append(info)
        self.results.clear()


def _generate_with_pid(
    enabled=True, previews=True, batches=1, batch_size=1, result=_NeoProcessed,
    masks=0, **fields,
):
    """A job in the host's order of hooks: post_sample, postprocess_image of
    each image, the real result, postprocess. Returns it, the PiD pictures
    and p."""
    from aaaaaa.p_method import need_call_postprocess, need_call_process

    runtime = _load_script(
        methods={"postprocess_image", "postprocess"},
        paths=SimpleNamespace(data_path="."),
        PARAMS_TXT="nothing-here.txt",
        opts=SimpleNamespace(data={"ad_gallery_previews": previews}, enable_pnginfo=True),
        ensure_pil_image=lambda image, _mode: image,
        copy=copy,
        _verbose_gen_header=lambda *_args: None,
        need_call_postprocess=need_call_postprocess,
        need_call_process=need_call_process,
        Processed=result,
        preserve_prompts=lambda _p: nullcontext(),
        CNHijackRestore=nullcontext,
        pause_total_tqdm=nullcontext,
        cn_allow_script_control=nullcontext,
        _should_skip_for_hires_only=lambda _p, _args: False,
        is_skip_img2img=lambda _p: False,
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: enabled
    script.get_i2i_init_image = lambda _p, pp: pp.image
    script.get_args = lambda *_args: [SimpleNamespace(need_skip=lambda: False)]
    script._will_run_sequential = lambda _args: False
    script.save_image = lambda *_args, **_kwargs: None
    script.read_params_txt = lambda: ""
    script.write_params_txt = lambda _content: None

    def inner(p, _pp, _args, n=0):
        if previews:
            p._ad_gallery_previews = getattr(p, "_ad_gallery_previews", None) or []
            shown = len(p._ad_gallery_previews)
            p._ad_gallery_previews.append(
                (Image.new("RGB", (8, 8), "yellow"), f"preview {shown}")
            )
        return True

    script._postprocess_image_inner = inner
    pid = _PiD()

    class Runner:  # PiD is a built-in extension: it runs before ADetailer.
        def postprocess(self, p, processed):
            if result is _NeoProcessed:
                pid.postprocess(p, processed)
            script.postprocess(p, processed)

        def before_process(self, *_args):
            pass

        def process(self, *_args):
            pass

    p = SimpleNamespace(
        batch_size=batch_size, seed=1, scripts=Runner(), extra_generation_params={},
        script_args=[0], extra_result_images=[],
    )
    vars(p).update(fields)
    pid_images, images, texts = [], [], []
    for iteration in range(batches):
        p.iteration = iteration
        picture = Image.new("RGB", (32, 32), "red")
        pid_images.append(picture)
        pid.results.append((picture, f"pid pass {iteration}"))
        for index in range(batch_size):
            p.batch_index = index
            pp = SimpleNamespace(image=Image.new("RGB", (8, 8), "blue"))
            script.postprocess_image(p, pp, True, {})
            images.append(pp.image)
            texts.append(f"image {len(texts)}")
    images += [Image.new("L", (8, 8)) for _ in range(masks)]
    extra = {"extra_images_list": p.extra_result_images} if result is _NeoProcessed else {}
    processed = result(p, images, 1, texts[0], infotexts=texts, **extra)
    p.scripts.postprocess(p, processed)
    return processed, pid_images, p


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("previews", [True, False])
def test_a_picture_handed_to_the_stand_in_result_reaches_the_real_one(enabled, previews):
    # postprocess_image() restarts the other scripts with a stand-in result
    # before its pass, and PiD gives its picture and empties its list at the
    # first postprocess it sees: the gallery never got the picture.
    processed, (picture,), p = _generate_with_pid(enabled=enabled, previews=previews)
    assert processed.extra_images == [picture]
    shown = previews and enabled
    assert len(processed.images) == (2 if shown else 1)
    assert processed.infotexts == (
        ["image 0", "preview 0", "pid pass 0"] if shown else ["image 0", "pid pass 0"]
    )
    # Once: nothing stays for a later job on the same p.
    assert not getattr(p, "_ad_script_extras", None)


@pytest.mark.parametrize(("batches", "batch_size"), [(2, 1), (2, 2), (1, 2)])
def test_each_batch_keeps_the_picture_it_handed_to_the_stand_in_result(batches, batch_size):
    # The stand-in result comes back at the first image of every batch, when
    # the pictures of the earlier batches are waiting for the real result.
    processed, pictures, _p = _generate_with_pid(batches=batches, batch_size=batch_size)
    total = batches * batch_size
    assert processed.extra_images == pictures
    assert processed.infotexts == [
        *(f"image {n}" for n in range(total)),
        *(f"preview {n}" for n in range(total)),
        *(f"pid pass {n}" for n in range(batches)),
    ]


def test_the_stand_in_result_keeps_nothing_in_the_default_list_of_the_host():
    # The default list lives as long as the WebUI: the PiD pictures, four
    # times the size of the image, stayed there.
    _generate_with_pid(batches=2)
    assert _NeoProcessed.__init__.__defaults__[-1] == []


@pytest.mark.parametrize("fields", [{"is_api": True}, {"script_args": [1]}])
def test_a_handed_over_picture_stays_where_the_previews_are_left_out(fields):
    # An API response and a script of the Script menu show no preview, but
    # the picture of another script is theirs as without ADetailer.
    processed, (picture,), _p = _generate_with_pid(**fields)
    assert processed.extra_images == [picture]
    assert len(processed.images) == 1
    assert processed.infotexts == ["image 0", "pid pass 0"]


def test_a_handed_over_picture_gets_its_parameters_after_returned_masks():
    # A returned mask has no parameters of its own: fill its place first, as
    # the gallery shows images + extra_images.
    processed, (picture,), _p = _generate_with_pid(previews=False, masks=1)
    assert (processed.images + processed.extra_images)[-1] is picture
    assert processed.infotexts == ["image 0", "image 0", "pid pass 0"]


def test_a_result_without_extra_images_stays_as_it_is():
    # AUTOMATIC1111: Processed has no extra_images, and the stand-in gets none.
    processed, _pictures, p = _generate_with_pid(result=_A1111Processed)
    assert not hasattr(processed, "extra_images")
    assert processed.infotexts == ["image 0", "preview 0"]
    assert not getattr(p, "_ad_script_extras", None)


def test_gallery_previews_is_a_settings_checkbox_off_by_default():
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    settings = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "on_ui_settings"
    )
    calls = [
        node for node in ast.walk(settings)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "add_option"
        and isinstance(node.args[0], ast.Constant)
    ]
    calls.sort(key=lambda node: node.lineno)
    keys = [node.args[0].value for node in calls]
    # Next to "Save mask previews".
    assert keys[keys.index("ad_save_previews") + 1] == "ad_gallery_previews"
    option = calls[keys.index("ad_gallery_previews")]
    info_call = option.args[1]
    kwargs = {kw.arg: kw.value for kw in info_call.func.value.keywords}
    assert ast.literal_eval(kwargs["default"]) is False
    assert ast.unparse(kwargs["section"]) == "section"
    label = ast.literal_eval(kwargs["label"])
    info = ast.literal_eval(info_call.args[0])
    assert label == "Show detection previews in the results gallery"
    for text in (label, info):
        assert not any(mark in text for mark in ("**", "`", "["))


# Settings -> ADetailer -> "More sort orders (overrides Sort bounding boxes by)".


def _sorted_by_settings(opts_data):
    from adetailer.args import BBOX_SORTBY, BBOX_SORTBY_MORE
    from adetailer.common import PredictOutput
    from adetailer.mask import sort_bboxes

    runtime = _load_script(
        methods={"sort_bboxes"},
        opts=SimpleNamespace(data=opts_data),
        BBOX_SORTBY=BBOX_SORTBY,
        BBOX_SORTBY_MORE=BBOX_SORTBY_MORE,
        sort_bboxes=sort_bboxes,
    )
    # Left, middle and right boxes; the middle one is the most confident.
    bboxes = [[10, 50, 60, 100], [100, 10, 150, 60], [200, 30, 250, 80]]
    pred = PredictOutput(
        bboxes=[list(b) for b in bboxes],
        masks=[Image.new("L", (300, 300), n) for n in (1, 2, 3)],
        confidences=[0.5, 0.9, 0.7],
        preview=Image.new("RGB", (300, 300)),
    )
    pred = runtime.AfterDetailerScript().sort_bboxes(pred)
    return [bboxes.index(b) for b in pred.bboxes]


@pytest.mark.parametrize(
    ("opts_data", "order"),
    [
        # Off (also missing, unknown or unreadable): Sort bounding boxes by.
        ({}, [0, 1, 2]),
        ({"ad_bbox_sortby_more": "Off"}, [0, 1, 2]),
        ({"ad_bbox_sortby": "Position (center to edge)"}, [1, 2, 0]),
        (
            {"ad_bbox_sortby": "Position (center to edge)", "ad_bbox_sortby_more": "Off"},
            [1, 2, 0],
        ),
        (
            {"ad_bbox_sortby": "Position (center to edge)", "ad_bbox_sortby_more": "Sideways"},
            [1, 2, 0],
        ),
        (
            {"ad_bbox_sortby": "Position (center to edge)", "ad_bbox_sortby_more": ["x"]},
            [1, 2, 0],
        ),
        ({"ad_bbox_sortby_more": None}, [0, 1, 2]),
        # Any other choice is used instead of Sort bounding boxes by.
        (
            {"ad_bbox_sortby": "Position (left to right)",
             "ad_bbox_sortby_more": "Position (right to left)"},
            [2, 1, 0],
        ),
        ({"ad_bbox_sortby_more": "Position (top to bottom)"}, [1, 2, 0]),
        ({"ad_bbox_sortby_more": "Area (small to large)"}, [0, 1, 2]),
        ({"ad_bbox_sortby_more": "Confidence (high to low)"}, [1, 2, 0]),
    ],
)
def test_more_sort_orders_override_sort_bounding_boxes_by(opts_data, order):
    assert _sorted_by_settings(opts_data) == order


def test_more_sort_orders_is_a_settings_radio_off_by_default():
    script_text = _SCRIPT_PATH.read_text(encoding="utf-8")
    start = script_text.index('        "ad_bbox_sortby",')
    sortby = script_text[start:]
    sortby = sortby[: sortby.index("shared.opts.add_option")]
    # The original setting is unchanged, and the new one comes right after.
    assert "component_args={\"choices\": BBOX_SORTBY}," in sortby
    rest = script_text[start + len(sortby):]
    option = rest[rest.index("(") + 1:]
    option = option[: option.index("shared.opts.add_option")]
    assert option.lstrip().startswith('"ad_bbox_sortby_more",')
    assert 'default="Off",' in option
    assert "component=gr.Radio" in option
    assert "BBOX_SORTBY_MORE" in option


def _bind_nans_exception(devices):
    # Run the script's top-level statement that binds NansException against
    # a stand-in for modules.devices.
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    stmt = next(
        node
        for node in tree.body
        if "NansException" in ast.unparse(node)
        and isinstance(node, (ast.ImportFrom, ast.Try))
    )
    modules = ModuleType("modules")
    modules.devices = devices
    saved = {name: sys.modules.get(name) for name in ("modules", "modules.devices")}
    sys.modules.update({"modules": modules, "modules.devices": devices})
    try:
        namespace = {}
        exec(compile(ast.Module(body=[stmt], type_ignores=[]), str(_SCRIPT_PATH), "exec"), namespace)
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    return namespace["NansException"]


def test_the_script_loads_on_a_webui_without_nans_exception():
    # Forge Neo or another host could drop modules.devices.NansException: a
    # plain import stopped the whole extension from loading there.
    nans = _bind_nans_exception(ModuleType("modules.devices"))
    # A class of its own, which nothing raises: it never catches a real error.
    assert issubclass(nans, Exception)
    assert nans is not Exception


def test_the_script_keeps_the_hosts_nans_exception():
    devices = ModuleType("modules.devices")

    class NansException(Exception):  # noqa: N818
        pass

    devices.NansException = NansException
    assert _bind_nans_exception(devices) is NansException


# [PROMPT=words]: only some parts of the main prompt in the tab's prompt.


def _prompt_filter_script(verbose_lines=None, **host_globals):
    """The prompt methods with the [PROMPT=...] helpers; `verbose_lines`,
    when given, turns the verbose log on and collects its lines."""
    functions = set(_INLINE_PROMPT_FUNCTIONS)
    if verbose_lines is not None:
        functions -= {"_ad_verbose", "_vprint"}
        host_globals.update(_ad_verbose=lambda: True, _vprint=verbose_lines.append)
    return _load_script(
        methods=_INLINE_PROMPT_METHODS,
        functions=functions,
        assigns=_INLINE_PROMPT_ASSIGNS,
        get_i=lambda p: getattr(p, "_i", 0),
        **host_globals,
    )


def _filter_prompt(ad_prompt, main, *, negative="", ad_negative="", i=0,
                   all_prompts=None, **args):
    from adetailer.args import ADetailerArgs

    script = _prompt_filter_script().AfterDetailerScript()
    p = SimpleNamespace(
        prompt=main, all_prompts=all_prompts or [main],
        negative_prompt=negative, all_negative_prompts=[negative],
        styles=[], _i=i,
    )
    return script.get_prompt(
        p, ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt=ad_prompt,
                         ad_negative_prompt=ad_negative, **args)
    )


@pytest.mark.parametrize(
    ("ad_prompt", "main", "expected"),
    [
        # The two examples of the request: keep only, and drop.
        (
            "close-up, detailed iris, [PROMPT=eyes]",
            "1girl, green eyes, red dress, <lora:body:0.8>",
            "close-up, detailed iris, green eyes",
        ),
        (
            "[PROMPT=-beach,-heels]",
            "masterpiece, black hair, (freckles:1.2), beach, high heels",
            "masterpiece, black hair, (freckles:1.2)",
        ),
        # Several words, weights kept, a comma inside brackets does not split.
        (
            "[PROMPT=eyes,hair], sharp",
            "1girl, (green eyes:1.2), [long|short] hair, (red dress, lace:1.1)",
            "(green eyes:1.2), [long|short] hair, sharp",
        ),
        (
            "[PROMPT=dress]",
            "1girl, (red dress, lace:1.1), green eyes",
            "(red dress, lace:1.1)",
        ),
        # Whole word, any case, "_" counts as a space (in both).
        ("[PROMPT=EYES]", "blue_eyes, eyeshadow, Green Eyes", "blue_eyes, Green Eyes"),
        ("[PROMPT=eye], face", "blue eyes, eyeshadow", "face"),
        ("[PROMPT=green_eyes]", "green  eyes, green dress", "green  eyes"),
        # A weight around the token is kept (the WebUI multiplies them).
        ("([PROMPT=eyes]:1.2), face", "1girl, green eyes", "(green eyes:1.2), face"),
        # Mixed: a part must name a plain word and no "-" one.
        (
            "[PROMPT=eyes,-dress]",
            "green eyes, eyes like a red dress, red dress",
            "green eyes",
        ),
        # No word at all is the plain [PROMPT].
        ("[PROMPT=], face", "1girl, <lora:a:1>", "1girl, <lora:a:1>, face"),
        ("[PROMPT= - ], face", "1girl", "1girl, face"),
        # Next to the plain token.
        ("[PROMPT=eyes] / [PROMPT]", "1girl, green eyes", "green eyes / 1girl, green eyes"),
    ],
)
def test_prompt_token_with_words_brings_only_those_parts(ad_prompt, main, expected):
    assert _filter_prompt(ad_prompt, main)[0][0] == expected


def test_prompt_token_gives_each_sep_part_its_own_words():
    main = "1girl, green eyes, black hair, red dress"
    prompts, _ = _filter_prompt(
        "[PROMPT=eyes] [SEP] [PROMPT=hair], braids [SEP] [SKIP]", main
    )
    assert prompts == ["green eyes", "black hair, braids", "[SKIP]"]


def test_prompt_token_follows_each_image_of_a_batch():
    # A wildcard picked another value for each image: all_prompts[i].
    batch = [
        "1girl, green eyes, red dress",
        "1girl, blue eyes, red dress",
        "1girl, (brown eyes:1.1), red dress",
    ]
    got = [
        _filter_prompt("close-up, [PROMPT=eyes]", "1girl, __eyes__ eyes",
                       i=i, all_prompts=batch)[0][0]
        for i in range(4)
    ]
    assert got == [
        "close-up, green eyes", "close-up, blue eyes",
        "close-up, (brown eyes:1.1)", "close-up, green eyes",
    ]


def test_prompt_token_works_in_the_negative_prompt():
    _, negative = _filter_prompt(
        "face", "1girl", negative="blurry, bad hands, lowres",
        ad_negative="[PROMPT=-hands]",
    )
    assert negative == ["blurry, lowres"]


def test_prompt_token_inside_a_class_block():
    from adetailer.args import ADetailerArgs

    script = _prompt_filter_script().AfterDetailerScript()
    p = SimpleNamespace(
        prompt="1girl, green eyes, red dress",
        all_prompts=["1girl, green eyes, red dress"],
        negative_prompt="", all_negative_prompts=[""], styles=[],
    )
    args = ADetailerArgs(
        ad_model="faces.pt",
        ad_prompt="detailed, [CLASS=face] [PROMPT=eyes] [/CLASS]"
        "[CLASS=hand] five fingers [/CLASS]",
    )
    prompts, negatives = script.get_prompt(p, args)
    pred = SimpleNamespace(class_names=["face", "hand"])
    regions = []
    for j in range(2):
        p2 = SimpleNamespace()
        script.i2i_prompts_replace(p2, prompts, negatives, j)
        script._apply_inline_class_prompts(p2, pred, j, 2, False, p, args)
        regions.append(p2.prompt)
    assert regions == ["detailed, green eyes", "detailed, five fingers"]


@pytest.mark.parametrize(
    ("ad_prompt", "expected"),
    [
        # Keep only: LoRAs never come along, also inside a kept part.
        ("[PROMPT=eyes]", "green eyes"),
        ("face, [PROMPT=body]", "face"),
        ("[PROMPT=eyes,-dress]", "green eyes"),
        # Drop: they all stay, also those of a dropped part.
        ("[PROMPT=-eyes]", "1girl, <lora:body:0.8>, <lyco:eyes:1>, red dress"),
        ("[PROMPT=-dress]", "1girl, <lora:body:0.8>, green eyes <lyco:eyes:1>"),
    ],
)
def test_prompt_token_loras(ad_prompt, expected):
    main = "1girl, <lora:body:0.8>, green eyes <lyco:eyes:1>, red dress"
    assert _filter_prompt(ad_prompt, main)[0][0] == expected


def test_prompt_token_with_loras_from_main_prompt_still_adds_them():
    main = "1girl, <lora:body:0.8>, green eyes"
    got = _filter_prompt("[PROMPT=eyes]", main, ad_use_main_loras=True)[0][0]
    assert got == "green eyes <lora:body:0.8>"


@pytest.mark.parametrize(
    ("ad_prompt", "expected"),
    [
        ("close-up, [PROMPT=hat], detailed", "close-up, detailed"),
        ("[PROMPT=hat], close-up", "close-up"),
        ("close-up, [PROMPT=hat]", "close-up"),
        ("[PROMPT=hat]", ""),
        # An emptied weight or group goes too, not only its comma.
        ("close-up, ([PROMPT=hat]:1.2), detailed", "close-up, detailed"),
        ("close-up, [[PROMPT=hat]]", "close-up"),
    ],
)
def test_prompt_token_matching_nothing_is_empty(ad_prompt, expected):
    assert _filter_prompt(ad_prompt, "1girl, green eyes")[0][0] == expected


@pytest.mark.parametrize(
    ("ad_prompt", "main", "expected"),
    [
        # Nested weights around an empty token go too.
        ("close-up, (([PROMPT=hat]:1.2):1.1), detailed", "1girl", "close-up, detailed"),
        ("close-up, [([PROMPT=hat]:1.2)]", "1girl", "close-up"),
        # Only where the token was: the rest of the tab's text stays as typed,
        # and so does the text a plain [PROMPT] brings.
        ("[PROMPT=hat], a,, b", "1girl", "a,, b"),
        ("close-up, () [PROMPT=hat], b", "1girl", "close-up, (), b"),
        ("[PROMPT=hat], [PROMPT]", "1girl,, green eyes", "1girl,, green eyes"),
        ("([PROMPT=hat], shiny:1.2), b", "1girl", "(shiny:1.2), b"),
        # A BREAK or AND it leaves at the start or the end goes with it.
        ("[PROMPT=hat] BREAK close-up", "1girl", "close-up"),
        ("close-up AND [PROMPT=hat]", "1girl", "close-up"),
        ("a BREAK [PROMPT=hat] BREAK b", "1girl", "a BREAK b"),
        ("close-up\n[PROMPT=hat]", "1girl", "close-up"),
        # Text after it in the same part keeps the separator before it.
        ("close-up, [PROMPT=hat] detailed eyes", "1girl", "close-up, detailed eyes"),
        ("x BREAK [PROMPT=hat] y", "1girl", "x BREAK y"),
        ("a cat AND [PROMPT=hat] dog", "1girl", "a cat AND dog"),
        # Negative or several weights and braces go too; prompt editing stays.
        ("close-up, ([PROMPT=hat]:-1), b", "1girl", "close-up, b"),
        ("close-up, ([PROMPT=hat]:1.2:1), b", "1girl", "close-up, b"),
        ("close-up, {[PROMPT=hat]}, b", "1girl", "close-up, b"),
        ("close-up, [[PROMPT=hat]:x:5], b", "1girl", "close-up, [:x:5], b"),
        ("close-up, <[PROMPT=hat]>, b", "1girl", "close-up, <>, b"),
        # Between two separators, AND stays before BREAK, as between parts.
        ("a AND [PROMPT=hat] BREAK b", "1girl", "a AND b"),
        ("a BREAK [PROMPT=hat] AND b", "1girl", "a AND b"),
        ("a, [PROMPT=hat] BREAK b", "1girl", "a BREAK b"),
        # Last in a group or weight: the comma before it goes too.
        ("close-up, (detailed eyes, [PROMPT=hat]:1.2), b", "1girl", "close-up, (detailed eyes:1.2), b"),
        ("a, (b, [PROMPT=hat])", "1girl", "a, (b)"),
        ("a, [detailed eyes, [PROMPT=hat]:x:5]", "1girl", "a, [detailed eyes:x:5]"),
    ],
)
def test_an_empty_prompt_token_is_tidied_only_where_it_was(ad_prompt, main, expected):
    assert _filter_prompt(ad_prompt, main)[0][0] == expected


@pytest.mark.parametrize(
    ("ad_prompt", "main", "expected"),
    [
        # Brackets that never close: every comma splits.
        ("[PROMPT=eyes]", "i <3 cats, green eyes, red dress", "green eyes"),
        ("[PROMPT=-dress]", "i <3 cats, green eyes, red dress", "i <3 cats, green eyes"),
        # A new line, BREAK and AND separate parts, and are never a part.
        ("[PROMPT=eyes]", "1girl\ngreen eyes BREAK red dress AND sky", "green eyes"),
        (
            "[PROMPT=-dress]",
            "1girl\ngreen eyes BREAK red dress AND sky",
            "1girl, green eyes AND sky",
        ),
        ("[PROMPT=BREAK]", "1girl BREAK green eyes", ""),
        # Only the whole uppercase words, outside brackets.
        ("[PROMPT=eyes]", "BREAKFAST, cats and green eyes", "cats and green eyes"),
        ("[PROMPT=eyes]", "(cats AND green eyes:1.1), hat", "(cats AND green eyes:1.1)"),
        ("[PROMPT=logo]", "BRAND logo, red hat", "BRAND logo"),
        ("[PROMPT=logo]", "OUTBREAK logo, red hat", "OUTBREAK logo"),
        # At the very start of the prompt the keyword splits; after a lower
        # case letter, a digit or an underscore it is part of the word.
        ("[PROMPT=eyes]", "BREAK green eyes, hat", "green eyes"),
        ("[PROMPT=eyes]", "AND green eyes, hat", "green eyes"),
        ("[PROMPT=eyes]", "logoAND green eyes, hat", "logoAND green eyes"),
        ("[PROMPT=eyes]", "my_AND green eyes, hat", "my_AND green eyes"),
        ("[PROMPT=eyes]", "1BREAK green eyes, hat", "1BREAK green eyes"),
        # After punctuation it splits, as the WebUI's \bAND\b and \bBREAK\b do;
        # after any letter it does not, also a non-ASCII one.
        ("[PROMPT=eyes]", "red hat,BREAK green eyes", "green eyes"),
        ("[PROMPT=eyes]", "(red hat)AND green eyes", "green eyes"),
        ("[PROMPT=eyes]", "caf\u00e9AND green eyes, hat", "caf\u00e9AND green eyes"),
        # A backslash escapes the next character: a bracket that does not close
        # the part, and a comma that does not split.
        ("[PROMPT=lace]", r"(red dress\), lace:1.2), hat", r"(red dress\), lace:1.2)"),
        ("[PROMPT=lace]", r"red dress\, lace, hat", r"red dress\, lace"),
        # The numbers of the weights are not searched; the part keeps its weight.
        ("[PROMPT=1]", "(green eyes:1.2), [hat:1], <lora:a:1>", ""),
        ("[PROMPT=eyes]", "(green eyes:1.2), red dress", "(green eyes:1.2)"),
        ("[PROMPT=2b]", "2b, red dress", "2b"),
    ],
)
def test_prompt_token_parts(ad_prompt, main, expected):
    assert _filter_prompt(ad_prompt, main)[0][0] == expected


@pytest.mark.parametrize(
    ("ad_prompt", "main", "expected"),
    [
        # Two kept parts are joined by the separator that was between them.
        ("[PROMPT=-beach]", "a cat AND a dog, beach", "a cat AND a dog"),
        ("[PROMPT=-beach]", "a cat BREAK a dog, beach", "a cat BREAK a dog"),
        ("[PROMPT=-beach]", "a cat, beach BREAK a dog", "a cat BREAK a dog"),
        ("[PROMPT=-beach]", "a cat, beach, sky", "a cat, sky"),
        ("[PROMPT=-beach]", "a cat\nbeach\nsky", "a cat, sky"),
        # AND wins over BREAK (the host splits at AND first).
        ("[PROMPT=-beach]", "a cat BREAK beach AND sky", "a cat AND sky"),
        ("[PROMPT=-beach]", "a cat AND beach BREAK sky", "a cat AND sky"),
        # The same for plain words.
        ("[PROMPT=cat,dog]", "a cat AND a dog, beach", "a cat AND a dog"),
        ("[PROMPT=cat,dog]", "a cat, beach BREAK a dog", "a cat BREAK a dog"),
    ],
)
def test_prompt_token_keeps_and_and_break_between_parts(ad_prompt, main, expected):
    assert _filter_prompt(ad_prompt, main)[0][0] == expected


@pytest.mark.parametrize(
    ("ad_prompt", "expected"),
    [
        # Like the LoRAs: never brought by plain words, not searched by name,
        # kept by the minus form.
        ("[PROMPT=eyes]", "green eyes"),
        ("face, [PROMPT=skin]", "face"),
        ("face, [PROMPT=hypernet]", "face"),
        ("[PROMPT=-eyes]", "1girl, <hypernet:skin:1>, <hypernet:soft:0.5>"),
    ],
)
def test_prompt_token_hypernetworks(ad_prompt, expected):
    main = "1girl, <hypernet:skin:1>, green eyes <hypernet:soft:0.5>"
    assert _filter_prompt(ad_prompt, main)[0][0] == expected


def _empty_prompt_pass(
    p, ad_prompt, prompts, n=0, apply=None, n_masks=1, **host_globals
):
    # One detailer pass whose tab prompt came out as `prompts`; `apply`, when
    # given, resolves the [CLASS=...] blocks of each region.
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )

    def process_images(p2):
        return SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")])

    run, pp, _before = _detailer(
        state, process_images, n_masks=n_masks, Image=Image,
        opts=SimpleNamespace(data={}), **host_globals,
    )
    script = _script_of(run)
    script.get_prompt = lambda *_args: (prompts, [""])
    if apply is not None:
        script._apply_inline_class_prompts = apply
    cells = dict(zip(run.__code__.co_freevars, run.__closure__))
    args = cells["Args"].cell_contents(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
        ad_inpaint_only_masked_padding=32, ad_mask_blur=4, ad_prompt=ad_prompt,
    )
    script._postprocess_image_inner(p, pp, args, n=n)


def test_a_prompt_left_empty_by_the_token_is_said_once_per_tab(capsys):
    p = SimpleNamespace(extra_generation_params={})
    for _ in range(3):  # three images of the batch
        _empty_prompt_pass(p, "[PROMPT=hat]", [""])
    _empty_prompt_pass(p, "close-up [SEP] [PROMPT=cap, -x]", ["close-up", ""], n=1)
    lines = [
        line for line in capsys.readouterr().out.splitlines() if "is empty" in line
    ]
    assert lines == [
        "[-] ADetailer: tab 1 prompt is empty: [PROMPT=hat] matched no part "
        "of the main prompt.",
        "[-] ADetailer: tab 2 prompt is empty: [PROMPT=cap, -x] matched no part "
        "of the main prompt.",
    ]


@pytest.mark.parametrize("token", ["[PROMPT=[hat]", "[PROMPT=eyes [/i]"])
def test_the_empty_prompt_note_is_printed_as_typed(capsys, token):
    # The script prints with rich, which read a "[" in the token as markup:
    # "[hat]" vanished from the line and "[/i]" raised a MarkupError that
    # stopped ADetailer for that image.
    rich = pytest.importorskip("rich")
    _empty_prompt_pass(
        SimpleNamespace(extra_generation_params={}), token, [""], print=rich.print
    )
    assert capsys.readouterr().out.splitlines() == [
        f"[-] ADetailer: tab 1 prompt is empty: {token} matched no part "
        "of the main prompt.",
    ]


@pytest.mark.parametrize(
    ("ad_prompt", "prompts"),
    [
        ("face, [PROMPT=hat]", ["face"]),  # not empty
        ("", [""]),  # no token
        ("[PROMPT]", [""]),  # an empty main prompt
        ("[PROMPT=]", [""]),
    ],
)
def test_a_prompt_not_emptied_by_the_token_says_nothing(capsys, ad_prompt, prompts):
    _empty_prompt_pass(SimpleNamespace(extra_generation_params={}), ad_prompt, prompts)
    assert "is empty" not in capsys.readouterr().out


def _comments_note_runtime(strip):
    # get_prompt and the pass's note, with the host's Comments script.
    comments = SimpleNamespace(
        script_class=type("ScriptStripComments", (), {"__module__": "comments.py"}),
        module=SimpleNamespace(strip_comments=strip),
    )
    return _load_script(
        methods=_INLINE_PROMPT_METHODS,
        functions=_INLINE_PROMPT_FUNCTIONS | {"_empty_prompt_note"},
        assigns=_INLINE_PROMPT_ASSIGNS,
        get_i=lambda _p: 0,
        shared=SimpleNamespace(prompt_styles=None),
        opts=SimpleNamespace(data={}),
        scripts=SimpleNamespace(scripts_data=[comments]),
    )


@pytest.mark.parametrize(
    ("strip", "typed", "parts", "said"),
    [
        # A [SEP] inside a comment before the part the token left empty.
        (_a1111_strip_comments, "a # [SEP] x\n[SEP] [PROMPT=zzz]", ["a", ""], True),
        (_neo_strip_comments, "a /* [SEP] x */ [SEP] [PROMPT=zzz]", ["a", ""], True),
        (_neo_strip_comments, "a // [SEP] x\n[SEP] [PROMPT=zzz]", ["a", ""], True),
        # The same parts without comments, and a [SEP] hidden after it.
        (_a1111_strip_comments, "a [SEP] [PROMPT=zzz]", ["a", ""], True),
        (_a1111_strip_comments, "[PROMPT=zzz] # hidden [SEP] y", [""], True),
        # A token written only inside a comment is not in the pass.
        (_a1111_strip_comments, "a\n# [SEP] [PROMPT=zzz]", ["a\n"], False),
    ],
)
def test_the_empty_prompt_note_reads_the_prompt_without_its_comments(
    strip, typed, parts, said
):
    # The pass splits the tab prompt at [SEP] once its comments are gone: the
    # note split the text as typed, so a [SEP] in a comment before the empty
    # part moved it onto another part, and the console said nothing.
    from adetailer.args import ADetailerArgs

    runtime = _comments_note_runtime(strip)
    p = SimpleNamespace(
        prompt="a photo", all_prompts=["a photo"],
        negative_prompt="", all_negative_prompts=[""], styles=[],
    )
    args = ADetailerArgs(ad_model="faces.pt", ad_prompt=typed)
    prompts, _ = runtime.AfterDetailerScript().get_prompt(p, args)
    assert prompts == parts

    note = runtime._empty_prompt_note(typed, prompts, 0)
    assert note == (
        "[-] ADetailer: tab 1 prompt is empty: [PROMPT=zzz] matched no part "
        "of the main prompt."
        if said else ""
    )


def test_a_class_block_left_empty_by_the_token_is_said_once_per_tab(capsys):
    # "[CLASS=face][PROMPT=zzz][/CLASS]" leaves the tab prompt
    # "[CLASS=face][/CLASS]", not empty, and the face regions with no prompt.
    def apply(p2, *_args):
        p2.prompt = ""
        return "[PROMPT=zzz]"  # the face block, as typed

    p = SimpleNamespace(extra_generation_params={})
    for _ in range(2):  # two images, two face regions each
        _empty_prompt_pass(
            p, "[CLASS=face][PROMPT=zzz][/CLASS]", ["[CLASS=face][/CLASS]"],
            apply=apply, n_masks=2,
        )
    lines = [
        line for line in capsys.readouterr().out.splitlines() if "is empty" in line
    ]
    assert lines == [
        "[-] ADetailer: tab 1 prompt is empty: [PROMPT=zzz] matched no part "
        "of the main prompt.",
    ]


@pytest.mark.parametrize(
    ("ad_prompt", "regions", "typed"),
    [
        (
            "[CLASS=face][PROMPT=zzz][/CLASS]",
            ["", "a photo"], ["[PROMPT=zzz]", None],
        ),
        (
            "[CLASS=face] [PROMPT=zzz] [/CLASS] [CLASS=hand] five fingers [/CLASS]",
            ["", "five fingers"], ["[PROMPT=zzz]", None],
        ),
        # Only the region's own block: the hand's token found its words.
        (
            "[CLASS=face][PROMPT=zzz][/CLASS][CLASS=hand][PROMPT=photo][/CLASS]",
            ["", "a photo"], ["[PROMPT=zzz]", None],
        ),
        # Text outside the blocks: the region is not empty.
        (
            "detailed, [CLASS=face] ([PROMPT=zzz]:1.2) [/CLASS]",
            ["detailed", "detailed"], [None, None],
        ),
        # A token that matches.
        ("[CLASS=face][PROMPT=photo][/CLASS]", ["a photo", "a photo"], [None, None]),
    ],
)
def test_a_class_block_gives_back_its_text_when_the_token_empties_the_region(
    ad_prompt, regions, typed
):
    from adetailer.args import ADetailerArgs

    script = _prompt_filter_script().AfterDetailerScript()
    p = SimpleNamespace(
        prompt="a photo", all_prompts=["a photo"],
        negative_prompt="", all_negative_prompts=[""], styles=[],
    )
    args = ADetailerArgs(ad_model="faces.pt", ad_prompt=ad_prompt)
    prompts, negatives = script.get_prompt(p, args)
    pred = SimpleNamespace(class_names=["face", "hand"])
    got, back = [], []
    for j in range(2):
        p2 = SimpleNamespace()
        script.i2i_prompts_replace(p2, prompts, negatives, j)
        back.append(script._apply_inline_class_prompts(p2, pred, j, 2, False, p, args))
        got.append(p2.prompt)
    assert got == regions
    assert back == typed


def test_prompt_token_matching_nothing_logs_only_with_verbose(capsys):
    from adetailer.args import ADetailerArgs

    p = SimpleNamespace(
        prompt="1girl", all_prompts=["1girl"], negative_prompt="",
        all_negative_prompts=[""], styles=[],
    )
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt="face, [PROMPT=hat]")
    lines = []
    script = _prompt_filter_script(verbose_lines=lines).AfterDetailerScript()
    assert script.get_prompt(p, args)[0] == ["face"]
    assert len(lines) == 1
    assert "[PROMPT=hat]" in lines[0]
    assert lines[0].isascii()
    # Verbose off (the default): nothing printed.
    script = _prompt_filter_script().AfterDetailerScript()
    assert script.get_prompt(p, args)[0] == ["face"]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "ad_prompt",
    [
        "  close-up ,, sharp  [PROMPT] ,  x ",
        "[PROMPT=eyes",
        "[prompt=eyes], face",
        "a [PROMPT ] b",
    ],
)
def test_a_prompt_without_the_token_is_unchanged(ad_prompt):
    # The old [PROMPT] path, byte for byte.
    main = "1girl, green eyes"
    expected = main.join(ad_prompt.split("[PROMPT]"))
    assert _filter_prompt(ad_prompt, main)[0][0] == expected


@pytest.mark.parametrize(
    ("ad_prompt", "s", "r", "main", "expected"),
    [
        # "(AD 1st)": the token's words are not replaced; the replacement
        # reaches the text it brings, as with [PROMPT].
        ("[PROMPT=eyes]", "eyes", "hair", False, "green hair"),
        # "(AD 1st and main prompt)": the main prompt is already replaced,
        # the tab's own text once.
        ("[PROMPT=smile], smile", "smile", "big smile", True, "big smile, big smile"),
        ("[PROMPT=smile], smile", "smile", "big smile", False, "big smile, big smile"),
    ],
)
def test_prompt_sr_leaves_the_token_alone(ad_prompt, s, r, main, expected):
    from adetailer.args import ADetailerArgs

    runtime = _prompt_sr_script()
    script = runtime.AfterDetailerScript()
    p = SimpleNamespace(prompt="1girl, green eyes, smile", negative_prompt="", styles=[])
    runtime.search_and_replace_prompt(p, r, [s, r], replace_in_main_prompt=main)
    p.all_prompts, p.all_negative_prompts = [p.prompt], [p.negative_prompt]
    positive, _ = script.get_prompt(
        p, ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt=ad_prompt)
    )
    assert positive == [expected]


@pytest.mark.parametrize(
    ("sr", "ad_prompt", "ad_negative", "saved", "saved_negative"),
    [
        # A part the token leaves empty is saved as typed, or pasting it
        # back would read a blank part: the whole main prompt.
        (
            ("blue", "red"), "[PROMPT=hat] [SEP] blue eyes", "[PROMPT=hat]",
            "[PROMPT=hat] [SEP] red eyes", "[PROMPT=hat]",
        ),
        # The S/R reaches the text around the token, not its words.
        (("1.2", "1.5"), "([PROMPT=hat]:1.2)", "", "([PROMPT=hat]:1.5)", "blurry"),
        (("hat", "cap"), "[PROMPT=hat]", "", "[PROMPT=hat]", "blurry"),
        # Not empty: as before.
        (("blue", "red"), "close-up, [PROMPT=hat]", "", "close-up", "blurry"),
    ],
)
def test_xyz_prompt_sr_saves_a_part_the_token_left_empty_as_typed(
    sr, ad_prompt, ad_negative, saved, saved_negative
):
    from aaaaaa.p_method import get_i
    from adetailer.args import ADetailerArgs

    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS | {"process", "extra_params", "_record_xyz_prompt_sr"},
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        get_i=get_i,
        suffix=_ui_suffix(),
        __version__="test",
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.set_skip_img2img = lambda *_args: None
    script.get_args = lambda *_args: [
        ADetailerArgs(
            ad_model="face_yolov8n.pt", ad_prompt=ad_prompt,
            ad_negative_prompt=ad_negative,
        )
    ]
    p = SimpleNamespace(
        iteration=0, batch_size=1, prompt="a photo", negative_prompt="blurry",
        all_prompts=["a photo"], all_negative_prompts=["blurry"],
        extra_generation_params={},
        _ad_xyz_prompt_sr=[SimpleNamespace(s=sr[0], r=sr[1])],
    )

    script.process(p, True, False, {})

    params = p.extra_generation_params
    assert params["ADetailer prompt"] == saved
    assert params.get("ADetailer negative prompt", "") == saved_negative


def _xyz_record_runtime(strip=None):
    from aaaaaa.p_method import get_i

    comments = SimpleNamespace(
        script_class=type("ScriptStripComments", (), {"__module__": "comments.py"}),
        module=SimpleNamespace(strip_comments=strip),
    )
    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS | {"process", "extra_params", "_record_xyz_prompt_sr"},
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        opts=SimpleNamespace(data={}),
        scripts=SimpleNamespace(scripts_data=[comments] if strip else []),
        is_img2img_inpaint=lambda _p: False,
        get_i=get_i,
        suffix=_ui_suffix(),
        __version__="test",
    )
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.set_skip_img2img = lambda *_args: None
    return script


def _xyz_record_photo(sr):
    return SimpleNamespace(
        iteration=0, batch_size=1, prompt="a photo", negative_prompt="blurry",
        all_prompts=["a photo"], all_negative_prompts=["blurry"],
        extra_generation_params={},
        _ad_xyz_prompt_sr=[SimpleNamespace(s=sr[0], r=sr[1])],
    )


def test_xyz_prompt_sr_saves_as_typed_a_part_left_with_only_a_comment():
    # The pass removes the comment, so the part is empty there: saved as
    # typed, not as the comment alone (pasted back, a blank part).
    from adetailer.args import ADetailerArgs

    script = _xyz_record_runtime(_a1111_strip_comments)
    script.get_args = lambda *_args: [
        ADetailerArgs(ad_model="face_yolov8n.pt", ad_prompt="[PROMPT=hat]\n# note")
    ]
    p = _xyz_record_photo(("blue", "red"))

    script.process(p, True, False, {})

    assert p.extra_generation_params["ADetailer prompt"] == "[PROMPT=hat]\n# note"


@pytest.mark.parametrize(
    ("strip", "comment"),
    [(_a1111_strip_comments, "# note"), (_neo_strip_comments, "// note"), (None, "")],
)
def test_xyz_prompt_sr_keeps_the_line_break_that_ends_a_comment_before_sep(strip, comment):
    # "blue face # note\n[SEP] blue eyes" was saved on one line: pasted
    # back, the comment ran to the end of the line and took "[SEP] red eyes"
    # with it, so the second detection got the first one's prompt.
    from types import SimpleNamespace as NS

    from adetailer.args import ADetailerArgs

    script = _xyz_record_runtime(strip)
    script.get_args = lambda *_args: [
        ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_prompt=f"blue face {comment}\n[SEP] blue eyes",
            ad_negative_prompt=f"blue hands {comment}\n[SEP] blue ears",
        )
    ]
    p = _xyz_record_photo(("blue", "red"))

    script.process(p, True, False, {})

    params = p.extra_generation_params
    if not comment:
        # Without a comment the saved text is as before.
        assert params["ADetailer prompt"] == "red face [SEP] red eyes"
        assert params["ADetailer negative prompt"] == "red hands [SEP] red ears"
        return
    assert params["ADetailer prompt"] == f"red face {comment}\n[SEP] red eyes"
    assert params["ADetailer negative prompt"] == f"red hands {comment}\n[SEP] red ears"
    # Pasted back, the pass gets both segments again.
    pasted = _comments_runtime(None, strip).AfterDetailerScript()
    photo = NS(
        prompt="a", negative_prompt="", styles=[], all_prompts=["a"],
        all_negative_prompts=[""],
    )
    positive, negative = pasted.get_prompt(
        photo,
        ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_prompt=params["ADetailer prompt"],
            ad_negative_prompt=params["ADetailer negative prompt"],
        ),
    )
    assert [s.strip() for s in positive] == ["red face", "red eyes"]
    assert [s.strip() for s in negative] == ["red hands", "red ears"]


@pytest.mark.parametrize(
    ("strip", "comment"), [(_a1111_strip_comments, "#"), (_neo_strip_comments, "//")]
)
def test_xyz_prompt_sr_leaves_a_sep_commented_out_on_the_same_line_inactive(strip, comment):
    # In "blue face # [SEP] blue eyes" the comment hides the [SEP] too: the
    # pass uses one segment. Saved as "red face #\n[SEP] red eyes", it pasted
    # back as two, so the second detection got a prompt the picture never had.
    from types import SimpleNamespace as NS

    from adetailer.args import ADetailerArgs

    typed = f"blue face {comment} [SEP] blue eyes"
    typed_negative = f"blue hands {comment} [SEP] blue ears"
    photo = NS(
        prompt="a", negative_prompt="", styles=[], all_prompts=["a"],
        all_negative_prompts=[""],
    )
    run = _comments_runtime(None, strip).AfterDetailerScript()
    positive, negative = run.get_prompt(
        photo,
        ADetailerArgs(
            ad_model="face_yolov8n.pt", ad_prompt=typed, ad_negative_prompt=typed_negative
        ),
    )
    assert [s.strip() for s in positive] == ["blue face"]
    assert [s.strip() for s in negative] == ["blue hands"]

    script = _xyz_record_runtime(strip)
    script.get_args = lambda *_args: [
        ADetailerArgs(
            ad_model="face_yolov8n.pt", ad_prompt=typed, ad_negative_prompt=typed_negative
        )
    ]
    p = _xyz_record_photo(("blue", "red"))

    script.process(p, True, False, {})

    params = p.extra_generation_params
    assert params["ADetailer prompt"] == f"red face {comment} [SEP] red eyes"
    assert params["ADetailer negative prompt"] == f"red hands {comment} [SEP] red ears"
    # Pasted back, one segment, as in the generation.
    pasted = _comments_runtime(None, strip).AfterDetailerScript()
    positive, negative = pasted.get_prompt(
        photo,
        ADetailerArgs(
            ad_model="face_yolov8n.pt",
            ad_prompt=params["ADetailer prompt"],
            ad_negative_prompt=params["ADetailer negative prompt"],
        ),
    )
    assert [s.strip() for s in positive] == ["red face"]
    assert [s.strip() for s in negative] == ["red hands"]


_SR_PHOTO = SimpleNamespace(
    prompt="a photo", negative_prompt="blurry", styles=[],
    all_prompts=["a photo"], all_negative_prompts=["blurry"],
)


def _sr_pass(strip, prompt, negative, pairs=()):
    # The segments the detailer pass uses, with the S/R pairs of the cell.
    from adetailer.args import ADetailerArgs

    photo = copy(_SR_PHOTO)
    if pairs:
        photo._ad_xyz_prompt_sr = list(pairs)
    return _comments_runtime(None, strip).AfterDetailerScript().get_prompt(
        photo,
        ADetailerArgs(
            ad_model="face_yolov8n.pt", ad_prompt=prompt, ad_negative_prompt=negative
        ),
    )


def _sr_saved(strip, prompt, negative, pairs):
    # The ADetailer prompts an X/Y/Z Prompt S/R cell saves.
    from adetailer.args import ADetailerArgs

    script = _xyz_record_runtime(strip)
    script.get_args = lambda *_args: [
        ADetailerArgs(
            ad_model="face_yolov8n.pt", ad_prompt=prompt, ad_negative_prompt=negative
        )
    ]
    p = _xyz_record_photo(("", ""))
    p._ad_xyz_prompt_sr = list(pairs)
    script.process(p, True, False, {})
    params = p.extra_generation_params
    return params.get("ADetailer prompt", ""), params.get("ADetailer negative prompt", "")


_SR_BLUE = (SimpleNamespace(s="blue", r="red", main=False),)
_SR_BLUE_MAIN = (SimpleNamespace(s="blue", r="red", main=True),)
_SR_A1111 = (_a1111_strip_comments, "#")
_SR_NEO = (_neo_strip_comments, "//")
_SR_BOTH_HOSTS = (
    # A [SEP] a comment hides, with other parts on the next lines.
    "blue face\n{c} [SEP] blue eyes\n[SEP] blue hands",
    "blue face {c} note [SEP] blue eyes\n[SEP] blue hands",
    "blue face {c} note\n[SEP] blue eyes",
    "blue face {c} [SEP] blue eyes",
    "blue face\n[SEP] blue eyes {c} n\n[SEP] blue hands",
    "blue face {c} a [SEP] b [SEP] c\n[SEP] blue eyes {c} d [SEP] e\n[SEP] blue hands",
    "blue face [SEP]\n{c} [SEP] hidden\nblue eyes",
    "blue face {c} note\r\n[SEP] blue eyes {c} x [SEP] y\r\n[SEP] blue hands",
    "{c} [SEP] only comment\nblue face [SEP] blue eyes",
    "blue face [SEP] blue eyes {c} trailing",
    "blue face {c} [SEP]",
    "blue face\n{c} note\n[SEP] blue eyes",
    "[PROMPT=hat] {c} x [SEP] y\n[SEP] blue eyes",
    # An empty [PROMPT=...] token takes the line break that ends a comment.
    "blue face {c} note\n[PROMPT=hat], smile",
    "blue face {c}old[PROMPT=hat]\nsmile",
    # [SEP] next to each other, first, last, with [SKIP].
    "blue face {c} x [SEP][SEP] y\n[SEP] blue eyes",
    "[SEP] blue face {c} x [SEP] y\n[SEP] blue eyes",
    "blue face {c} x [SEP] y\n[SEP]",
    "blue face {c} x [SEP] y\n[SEP] [SKIP]\n[SEP] blue eyes",
    # A lone carriage return does not end a comment.
    "blue face {c} x\r[SEP] blue eyes",
    # Tokens inside a comment.
    "blue face {c} [PROMPT=a]\n[SEP] blue eyes",
    "blue face {c} x [SEP] y\n[SEP] [PROMPT], blue eyes",
)


@pytest.mark.parametrize(
    ("strip", "typed", "pairs"),
    [
        *[
            (strip, typed.format(c=c), pairs)
            for strip, c in (_SR_A1111, _SR_NEO)
            for typed in _SR_BOTH_HOSTS
            for pairs in (_SR_BLUE, _SR_BLUE_MAIN)
        ],
        *[
            (strip, f"blue face {c} a [SEP] b\n[SEP] blue eyes",
             (SimpleNamespace(s="a [SEP] b", r="q", main=False),))
            for strip, c in (_SR_A1111, _SR_NEO)
        ],
        (_a1111_strip_comments, " eyes # [SEP] [SEP] #[PROMPT=hat]\r\n // face", _SR_BLUE),
        (_a1111_strip_comments, "blue face #[SEP]# y\n[SEP] blue eyes", _SR_BLUE),
        (_a1111_strip_comments, "blue face a#b [SEP] c\n[SEP] blue eyes", _SR_BLUE),
        # '//' is not a comment on AUTOMATIC1111.
        (_a1111_strip_comments, "blue face // x [SEP] blue eyes", _SR_BLUE),
        # Forge Neo: block comments, '#' comments, URLs.
        (_neo_strip_comments, "blue face /* x [SEP] y\n z */ [SEP] blue eyes", _SR_BLUE),
        (_neo_strip_comments, "blue face /* [SEP] */ blue eyes [SEP] blue hands", _SR_BLUE),
        (
            _neo_strip_comments,
            "blue face /* a */ [SEP] blue eyes // b [SEP] c\n[SEP] blue hands", _SR_BLUE,
        ),
        (_neo_strip_comments, "blue face # x [SEP] y\n[SEP] blue eyes", _SR_BLUE),
        (_neo_strip_comments, "blue face /* open [SEP] blue eyes", _SR_BLUE),
        (_neo_strip_comments, "blue face\t//\tx\t[SEP]\ty \n \t[SEP]\tblue eyes", _SR_BLUE),
        (_neo_strip_comments, "blue face /[SEP]/ y [SEP] blue eyes", _SR_BLUE),
        (_neo_strip_comments, "blue face /[SEP]* y */ [SEP] blue eyes", _SR_BLUE),
        (
            _neo_strip_comments,
            "blue face // x /* y\n[SEP] z */ [SEP] blue eyes\n[SEP] blue hands", _SR_BLUE,
        ),
        (
            _neo_strip_comments,
            "blue face <lora:x:0.8> http://a.b/c [SEP] d\n[SEP] blue eyes", _SR_BLUE,
        ),
        # Without the Comments script (or with its option off).
        (None, "blue face # x [SEP] blue eyes\n[SEP] blue hands", _SR_BLUE),
    ],
)
def test_xyz_prompt_sr_saved_prompt_pastes_back_as_the_generation_parts(strip, typed, pairs):
    # The host's own comment rules decide which [SEP] split the pass; the
    # saved text, pasted back (PNG Info, Send to), gives the same parts.
    used_positive, used_negative = _sr_pass(strip, typed, typed, pairs)
    saved_positive, saved_negative = _sr_saved(strip, typed, typed, pairs)
    pasted_positive, pasted_negative = _sr_pass(strip, saved_positive, saved_negative)
    assert [s.strip() for s in pasted_positive] == [s.strip() for s in used_positive], (
        saved_positive
    )
    assert [s.strip() for s in pasted_negative] == [s.strip() for s in used_negative], (
        saved_negative
    )


@pytest.mark.parametrize(
    ("strip", "typed", "negative", "saved", "saved_negative"),
    [
        # As before: no comments, no [SEP], or no Comments script.
        (_a1111_strip_comments, "blue face [SEP] blue eyes", "", "red face [SEP] red eyes", "blurry"),
        (
            _neo_strip_comments, "blue face\n[SEP]  blue eyes [SEP] blue hands", "x",
            "red face [SEP] red eyes [SEP] red hands", "x",
        ),
        (None, "blue face # note\n[SEP] blue eyes", "", "red face # note [SEP] red eyes", "blurry"),
        (_a1111_strip_comments, "blue face", "", "red face", "blurry"),
        (_a1111_strip_comments, "blue face # note", "", "red face # note", "blurry"),
        (
            _a1111_strip_comments, "blue face # note\n[SEP] blue eyes", "",
            "red face # note\n[SEP] red eyes", "blurry",
        ),
        (
            _neo_strip_comments, "blue face // note\n[SEP] blue eyes", "",
            "red face // note\n[SEP] red eyes", "blurry",
        ),
        (
            _a1111_strip_comments, "blue face # [SEP] blue eyes", "",
            "red face # [SEP] red eyes", "blurry",
        ),
        (
            _neo_strip_comments, "blue face // [SEP] blue eyes", "",
            "red face // [SEP] red eyes", "blurry",
        ),
        (_a1111_strip_comments, "[PROMPT=hat]\n# note", "", "[PROMPT=hat]\n# note", "blurry"),
        (_a1111_strip_comments, "blue face [SEP] ", "", "red face [SEP] a photo", "blurry"),
        # A control character already typed stays as it is.
        (
            _a1111_strip_comments, "blue face \x04 x [SEP] blue eyes", "",
            "red face \x04 x [SEP] red eyes", "blurry",
        ),
        (
            _neo_strip_comments, "blue face \x04 x [SEP] blue eyes", "",
            "red face \x04 x [SEP] red eyes", "blurry",
        ),
        # Without its comment this part would not give the pass's text: it
        # is saved as the pass used it, the other parts keep their comments.
        (
            _a1111_strip_comments, "blue face # note\n[PROMPT=hat], smile", "",
            "red face, smile", "blurry",
        ),
        (
            _neo_strip_comments, "blue face // note\n[PROMPT=hat], smile [SEP] blue eyes # x",
            "", "red face, smile [SEP] red eyes # x", "blurry",
        ),
        # A part left with only a comment is not swapped for the main prompt.
        (_a1111_strip_comments, "blue face [SEP] # c", "", "red face [SEP] # c", "blurry"),
        (_neo_strip_comments, "blue face [SEP] // c", "", "red face [SEP] // c", "blurry"),
    ],
)
def test_xyz_prompt_sr_saved_prompt_text(strip, typed, negative, saved, saved_negative):
    assert _sr_saved(strip, typed, negative, _SR_BLUE) == (saved, saved_negative)


@pytest.mark.parametrize("strip", [None, _a1111_strip_comments, _neo_strip_comments])
@pytest.mark.parametrize(
    ("sr", "ad_prompt", "ad_negative", "saved", "saved_negative"),
    [
        (
            ("blue", "red"), "[PROMPT=hat] [SEP] blue eyes", "[PROMPT=hat]",
            "[PROMPT=hat] [SEP] red eyes", "[PROMPT=hat]",
        ),
        (("1.2", "1.5"), "([PROMPT=hat]:1.2)", "", "([PROMPT=hat]:1.5)", "blurry"),
        (("hat", "cap"), "[PROMPT=hat]", "", "[PROMPT=hat]", "blurry"),
        (("blue", "red"), "close-up, [PROMPT=hat]", "", "close-up", "blurry"),
    ],
)
def test_xyz_prompt_sr_saved_token_parts_on_every_comment_rule(
    strip, sr, ad_prompt, ad_negative, saved, saved_negative
):
    pairs = (SimpleNamespace(s=sr[0], r=sr[1], main=False),)
    assert _sr_saved(strip, ad_prompt, ad_negative, pairs) == (saved, saved_negative)


def test_xyz_prompt_sr_leaves_the_tokens_of_the_class_prompts_alone():
    from adetailer.args import ADetailerArgs

    script = _xyz_record_runtime()
    script.get_args = lambda *_args: [
        ADetailerArgs(
            ad_model="face_yolov8n.pt", ad_prompt="detailed",
            ad_class_prompts="face: hat, [PROMPT=hat] hat",
        )
    ]
    p = _xyz_record_photo(("hat", "cap"))

    script.process(p, True, False, {})

    assert p.extra_generation_params["ADetailer class prompts"] == (
        "face: cap, [PROMPT=hat] cap"
    )


@pytest.mark.parametrize(
    ("orig", "expected"),
    [
        # Skip img2img runs the host pass at 128x128 and keeps the picture's
        # own size in p._ad_orig: the header showed 128x128.
        (SimpleNamespace(width=1216, height=832), "size=1216x832"),
        (None, "size=128x128"),
    ],
)
def test_verbose_header_shows_the_picture_size_with_skip_img2img(orig, expected):
    printed = []
    runtime = _load_script(
        functions={"_verbose_gen_header", "_vfmt", "_vwrap"},
        assigns={"_V_LINE"},
        _ad_verbose=lambda: True,
        _vprint=printed.append,
        shared=SimpleNamespace(sd_model=None, opts=SimpleNamespace(data_labels={}, data={})),
    )
    p = SimpleNamespace(width=128, height=128, seed=777)
    if orig is not None:
        p._ad_orig = orig
    runtime._verbose_gen_header(p, [])
    assert expected in printed[0]


# A tab's __name__ wildcards take the values the main prompt drew.


def _wildcards(verbose=False, styles=None, **host_globals):
    """The values `_main_wildcard_picks` reads, put in the tab's texts as
    get_prompt does, with a host whose comments start with "#"; the lines it
    prints with "Verbose diagnostic log" go to `printed`."""
    printed = []
    runtime = _load_script(
        functions=_MAIN_WILDCARD_FUNCTIONS - {"_strip_host_comments", "_ad_verbose", "_vprint"},
        assigns={"_WILDCARD_TOKEN_RE"},
        get_i=lambda p: getattr(p, "i", 0),
        shared=SimpleNamespace(prompt_styles=styles),
        _strip_host_comments=lambda text: re.sub(r"[ \t]*#[^\n]*", "", text),
        _ad_verbose=lambda: verbose,
        _vprint=printed.append,
        **host_globals,
    )

    def reuse(p, args, prompts, negatives, n=0):
        picks = runtime._main_wildcard_picks(p, args, n)
        return tuple(
            [runtime._put_wildcard_values(text, taken) for text in texts]
            if taken else texts
            for texts, taken in zip((prompts, negatives), picks)
        )

    return reuse, printed


def _drawn(typed, drawn, negative="", drawn_negative=None, **fields):
    """An image whose main prompt was typed as `typed` and drawn as `drawn`
    (one per image of the batch)."""
    drawn = [drawn] if isinstance(drawn, str) else drawn
    return SimpleNamespace(
        prompt=typed, all_prompts=drawn, negative_prompt=negative,
        all_negative_prompts=drawn_negative or [negative] * len(drawn), **fields,
    )


def _tab(prompt="", negative="", append="", negative_append=""):
    return SimpleNamespace(
        ad_prompt=prompt, ad_negative_prompt=negative,
        ad_prompt_append=append, ad_negative_prompt_append=negative_append,
    )


@pytest.mark.parametrize(
    ("typed", "drawn", "tab", "expected"),
    [
        # One wildcard.
        (
            "1girl, __eyecolor__ eyes, red dress", "1girl, green eyes, red dress",
            "close-up, __eyecolor__ eyes", "close-up, green eyes",
        ),
        # Two, with names that hold "_" and "/", one used twice by the tab.
        (
            "photo of __hair/color__ hair, __eye_color__ eyes, smiling",
            "photo of long blond hair, deep blue eyes, smiling",
            "__eye_color__ eyes, (__hair/color__ hair:1.2), __eye_color__ iris",
            "deep blue eyes, (long blond hair:1.2), deep blue iris",
        ),
        # The same wildcard twice in the main prompt with the same value.
        (
            "__color__ shirt, __color__ shoes", "red shirt, red shoes",
            "__color__ shirt", "red shirt",
        ),
        # Dynamic Prompts blocks around them: a plain choice and any other block.
        (
            "{red|dark red} __hair__ hair, {2$$a|b|c} photo",
            "dark red long hair, b, c photo",
            "__hair__ hair", "long hair",
        ),
        # Only the wildcards the main prompt holds: the others are drawn again.
        (
            "1girl, __eyecolor__ eyes", "1girl, green eyes",
            "__eyecolor__ eyes, __hair__ hair", "green eyes, __hair__ hair",
        ),
        # No wildcard script: the main prompt kept its token, and so does the tab.
        (
            "1girl, __eyecolor__ eyes", "1girl, __eyecolor__ eyes",
            "__eyecolor__ eyes", "__eyecolor__ eyes",
        ),
        # The main prompt's comments: the host removed them before drawing.
        (
            "1girl, __eyecolor__ eyes # blue looks best\nsmiling",
            "1girl, green eyes\nsmiling",
            "__eyecolor__ eyes", "green eyes",
        ),
    ],
)
def test_the_tab_takes_the_values_of_the_main_prompt_wildcards(typed, drawn, tab, expected):
    reuse, printed = _wildcards(verbose=True)
    p = _drawn(typed, drawn)
    assert reuse(p, _tab(tab), [tab], [""]) == ([expected], [""])
    assert printed == []


def test_each_image_of_the_batch_takes_its_own_values():
    reuse, _printed = _wildcards()
    p = _drawn(
        "portrait, __character__, __eyecolor__ eyes",
        ["portrait, knight, green eyes", "portrait, wizard, grey eyes",
         "portrait, pirate captain, brown eyes"],
    )
    tab = "__character__ face, __eyecolor__ eyes"
    seen = []
    for i in range(4):  # one more than the drawn prompts: the host's i % len
        p.i = i
        seen.append(reuse(p, _tab(tab), [tab], [""])[0][0])
    assert seen == [
        "knight face, green eyes", "wizard face, grey eyes",
        "pirate captain face, brown eyes", "knight face, green eyes",
    ]


@pytest.mark.parametrize(
    ("typed", "drawn", "expected", "said"),
    [
        # The same wildcard drawn twice with different values.
        (
            "__color__ shirt, __color__ shoes", "red shirt, blue shoes", None,
            "__color__ drawn again, __color__ took different values in the main prompt",
        ),
        # Two wildcards with no text between them.
        (
            "__color____size__ hat", "redbig hat", None,
            "__color__ drawn again, a wildcard of the main prompt touches another one",
        ),
        # Read in two ways: "dark red" + "long" or "dark" + "red long".
        (
            "__color__ __hair__ hair", "dark red long hair", None,
            "__color__, __hair__ drawn again, the main prompt can be read in more "
            "than one way",
        ),
        # Another extension rewrote the main prompt.
        (
            "1girl, __color__ eyes", "1girl, green eyes, masterpiece, best quality", None,
            "__color__ drawn again, the main prompt does not match its wildcards",
        ),
        # Also drawn inside a block, where it may have another value.
        (
            "__color__ eyes, {__color__ dress|black suit}", "green eyes, red dress", None,
            "__color__ drawn again, __color__ is also inside a {...} block of the "
            "main prompt",
        ),
        # A brace left open.
        (
            "__color__ eyes, {smile", "green eyes, {smile", None,
            "__color__ drawn again, the main prompt does not match its wildcards",
        ),
        # Only inside a block: that value cannot be read, the other one can.
        (
            "__hair__ hair, {__color__ dress|black suit}", "long hair, red dress",
            "close-up, __color__ eyes, long hair",
            "__color__ drawn again, inside a {...} block of the main prompt",
        ),
    ],
)
def test_a_value_not_told_for_sure_leaves_the_tab_as_it_is(typed, drawn, expected, said):
    tab = "close-up, __color__ eyes, __hair__ hair"
    reuse, printed = _wildcards(verbose=True)
    assert reuse(_drawn(typed, drawn), _tab(tab), [tab], [""]) == ([expected or tab], [""])
    assert printed == [f"[-] ADetailer: tab 1 prompt: {said}."]
    # Said only with the Verbose diagnostic log on.
    reuse, printed = _wildcards(verbose=False)
    assert reuse(_drawn(typed, drawn), _tab(tab), [tab], [""])[0] == [expected or tab]
    assert printed == []


def test_a_tab_without_wildcards_is_left_exactly_as_it_is():
    reuse, printed = _wildcards(verbose=True)
    p = _drawn("1girl, __eyecolor__ eyes", "1girl, green eyes")
    texts = ["close-up, eyecolor eyes, snake_case_text, (smile:1.2)  ", ""]
    negatives = ["blurry, _ugly_"]
    out = reuse(p, _tab("close-up [SEP]", "blurry"), texts, negatives)
    assert out[0] is texts and out[1] is negatives
    # The text the main prompt brings ([PROMPT], a blank tab) is not touched.
    assert reuse(p, _tab(""), ["1girl, __eyecolor__ x"], [""])[0] == [
        "1girl, __eyecolor__ x"
    ]
    assert printed == []


def test_every_part_of_the_tab_and_its_append_text_take_the_values():
    reuse, _printed = _wildcards()
    p = _drawn("1girl, __eyecolor__ eyes", "1girl, green eyes")
    # What get_prompt gives: the [SEP] parts, the append text in each one.
    out = reuse(
        p, _tab("__eyecolor__ eyes [SEP] face", append="__eyecolor__ iris"),
        ["green eyes, __eyecolor__ iris", "face, __eyecolor__ iris"], [""],
    )
    assert out[0] == ["green eyes, green iris", "face, green iris"]


def test_the_negative_prompt_takes_the_values_of_the_main_negative_prompt():
    reuse, _printed = _wildcards()
    p = _drawn(
        "1girl, __color__ eyes", ["1girl, green eyes", "1girl, red eyes"],
        negative="blurry, __flaw__",
        drawn_negative=["blurry, bad hands", "blurry, extra fingers"],
    )
    p.i = 1
    tab = _tab("__color__ eyes", "__flaw__, __color__ eyes")
    # The negative one is matched with the main negative prompt only: there
    # __color__ is not drawn, so the tab draws it again.
    assert reuse(p, tab, ["__color__ eyes"], ["__flaw__, __color__ eyes"]) == (
        ["red eyes"], ["extra fingers, __color__ eyes"],
    )


class _AppendStyles(_StyleDatabase):
    styles = {
        **_StyleDatabase.styles,
        "film": ("35mm film, grain", "cartoon"),
        "artist": ("by __artist__", ""),
    }


@pytest.mark.parametrize("dynamic_prompts", [False, True])
@pytest.mark.parametrize(
    ("styles", "typed", "drawn"),
    [
        (["film"], "1girl, __hair__", "1girl, long hair, 35mm film, grain"),
        (
            ["cinematic"], "a woman, __hair__",
            "cinematic still of a woman, long hair, 35mm film",
        ),
        # A style's own wildcard.
        (["artist"], "a woman, __hair__", "a woman, long hair, by somebody"),
    ],
)
def test_the_styles_of_the_main_prompt_are_matched_too(styles, typed, drawn, dynamic_prompts):
    # The host applies the styles before the wildcards are drawn. The
    # "wildcards" extension leaves p.prompt as typed; Dynamic Prompts puts the
    # styled text there. Without the styles, "__hair__" at the end of the
    # prompt took the style's text too: "long hair, 35mm film, grain".
    db = _AppendStyles()
    reuse, printed = _wildcards(verbose=True, styles=db)
    if dynamic_prompts:
        typed = db.apply_styles_to_prompt(typed, styles)
    p = _drawn(typed, drawn, styles=styles)
    tab = "__hair__, __artist__ style"
    expected = "long hair, somebody style" if "artist" in styles else "long hair, __artist__ style"
    assert reuse(p, _tab(tab), [tab], [""])[0] == [expected]
    assert printed == []


def test_a_wildcard_an_xyz_prompt_sr_put_in_the_tab_takes_the_value():
    # "[ADetailer] Prompt S/R (AD 1st and main prompt)" turned __color__ into
    # __size__ in both prompts: the pass's text has __size__.
    reuse, _printed = _wildcards()
    p = _drawn(
        "1girl, __size__ eyes", "1girl, big eyes",
        _ad_xyz_prompt_sr=[SimpleNamespace(s="__color__", r="__size__", main=True)],
    )
    assert reuse(p, _tab("__color__ eyes"), ["__size__ eyes"], [""])[0] == ["big eyes"]


@pytest.mark.parametrize("main", [False, True])
def test_a_wildcard_an_xyz_prompt_sr_puts_in_a_tab_without_one_takes_the_value(main):
    # The tab's text had no "__" at all: "close-up, blue eyes", with the axis
    # "blue, __eyecolor__". The wildcard the S/R put there was drawn again in
    # the pass, unless the tab held some other "__" by chance.
    reuse, _printed = _wildcards()
    p = _drawn(
        "1girl, __eyecolor__ eyes", "1girl, green eyes",
        _ad_xyz_prompt_sr=[SimpleNamespace(s="blue", r="__eyecolor__", main=main)],
    )
    tab = _tab("close-up, blue eyes", "blurry")
    assert reuse(p, tab, ["close-up, __eyecolor__ eyes"], ["blurry"]) == (
        ["close-up, green eyes"], ["blurry"],
    )
    # The same with another "__" in the tab, as before.
    tab = _tab("close-up, blue eyes, __mood__")
    assert reuse(p, tab, ["close-up, __eyecolor__ eyes, __mood__"], [""])[0] == [
        "close-up, green eyes, __mood__"
    ]
    # Without the S/R, a tab without "__" is left as it is.
    plain = _drawn("1girl, __eyecolor__ eyes", "1girl, green eyes")
    assert reuse(plain, _tab("close-up, blue eyes"), ["close-up, blue eyes"], [""]) == (
        ["close-up, blue eyes"], [""],
    )


def test_the_matcher_gives_up_on_a_prompt_too_long_to_compare():
    runtime = _load_script(
        functions={"_match_wildcard_template", "_wildcard_template_parts"},
        assigns={"_WILDCARD_TOKEN_RE"},
    )
    parts = runtime._wildcard_template_parts("__a__ " * 30 + "x")
    assert runtime._match_wildcard_template(parts, "y " * 400 + "z", budget=500) is None
    parts = runtime._wildcard_template_parts("__a__, __b__")
    assert runtime._match_wildcard_template(parts, "red, blue") == {("red", "blue")}


def _wildcard_values_runtime():
    """_main_wildcard_values, and the times its matcher really ran."""
    runtime = _load_script(
        functions={
            "_main_wildcard_values", "_match_wildcard_template",
            "_wildcard_template_parts",
        },
        assigns={"_WILDCARD_TOKEN_RE"},
    )
    ran = []
    matcher = runtime._match_wildcard_template

    def counted(parts, resolved):
        ran.append(resolved)
        return matcher(parts, resolved)

    runtime._main_wildcard_values.__globals__["_match_wildcard_template"] = counted
    return runtime._main_wildcard_values, ran


_LONG_WORDS = " ".join(f"w{i}" for i in range(3000))
# (the main prompt as typed, one or more ways; the prompt drawn from it)
_WILDCARD_VALUE_CASES = [
    (["1girl, __size__ eyes, __color__ hair"], "1girl, big eyes, red hair"),
    (["__size__ eyes # note", "__size__ eyes"], "big eyes"),
    (["__size__ eyes"], "a hat"),
    (["__a__ and __b__"], "x and y and z"),
    (["__a__, __a__"], "red, blue"),
    (["{__a__|x} cat, __a__ dog"], "x cat, y dog"),
    (["{red|blue} eyes, __a__ hair"], "red eyes, long hair"),
    (["no wildcards"], "no wildcards"),
    # Past the limit of steps: too long to compare.
    (["__a__ __b__ __c__ __d__ __e__ __f__ __g__ __h__ END"], _LONG_WORDS),
]


def test_the_wildcard_comparison_of_an_image_is_made_once_for_all_its_tabs():
    # Every tab and field of an image compared the same main prompt again:
    # seconds each time with a very long prompt. The result is remembered.
    values, ran = _wildcard_values_runtime()
    templates = ["__size__ eyes # note", "__size__ eyes"]

    first = values(templates, "big eyes")
    assert first == ({"size": "big"}, "")
    assert len(ran) == 2
    for _tab_or_field in range(5):
        assert values(templates, "big eyes") == first
    assert len(ran) == 2
    # Another image, another prompt: compared.
    assert values(templates, "small eyes") == ({"size": "small"}, "")
    assert len(ran) == 4
    # A prompt too long to compare is not compared again either.
    templates, drawn = _WILDCARD_VALUE_CASES[-1]
    for _tab_or_field in range(3):
        assert values(templates, drawn) == (
            None, "the main prompt is too long to compare",
        )
    assert len(ran) == 5


@pytest.mark.parametrize(
    ("templates", "drawn"),
    _WILDCARD_VALUE_CASES,
    ids=[f"case{i}" for i in range(len(_WILDCARD_VALUE_CASES))],
)
def test_a_remembered_wildcard_comparison_gives_the_same_result(templates, drawn):
    values, ran = _wildcard_values_runtime()
    compared = values(templates, drawn)
    count = len(ran)
    remembered = values(templates, drawn)
    assert len(ran) == count
    assert remembered == compared
    # And the same as with nothing remembered.
    fresh, _ran = _wildcard_values_runtime()
    assert fresh(templates, drawn) == compared


def test_a_remembered_wildcard_comparison_is_not_changed_by_its_caller():
    values, _ran = _wildcard_values_runtime()
    taken, _why = values(["__size__ eyes"], "big eyes")
    taken["size"] = "changed"
    taken["more"] = "added"
    assert values(["__size__ eyes"], "big eyes") == ({"size": "big"}, "")


def test_few_wildcard_comparisons_are_remembered():
    values, ran = _wildcard_values_runtime()
    for i in range(100):
        assert values(["__size__ eyes"], f"size{i} eyes") == ({"size": f"size{i}"}, "")
    assert len(ran) == 100
    assert 0 < len(values.seen) <= 16
    assert all(isinstance(key, tuple) for key in values.seen)
    # The last ones are still there.
    values(["__size__ eyes"], "size99 eyes")
    assert len(ran) == 100


def test_a_wildcard_comparison_that_ran_out_of_stack_is_not_remembered():
    values, ran = _wildcard_values_runtime()
    matcher = values.__globals__["_match_wildcard_template"]
    fail = [True]

    def deep(parts, resolved):
        if fail[0]:
            raise RecursionError
        return matcher(parts, resolved)

    values.__globals__["_match_wildcard_template"] = deep
    assert values(["__size__ eyes"], "big eyes") == (
        None, "the main prompt is too long to compare",
    )
    fail[0] = False
    assert values(["__size__ eyes"], "big eyes") == ({"size": "big"}, "")


def test_the_matcher_still_reads_a_long_prompt_that_starts_with_six_wildcards():
    # With the steps counted for real, the first limit gave up on prompts it
    # read in a tenth of a second: six wildcards with only a space between
    # them at the start of a prompt of 500 words.
    reuse, printed = _wildcards(verbose=True)
    names = "abcdef"
    tail = ", ".join(f"tag{i} word{i}" for i in range(250))
    typed = " ".join(f"__{n}__" for n in names) + " hair, " + tail
    drawn = " ".join(f"v{n}" for n in names) + " hair, " + tail
    out = reuse(_drawn(typed, drawn), _tab("__c__ eyes"), ["__c__ eyes"], [""])
    assert out[0] == ["vc eyes"]


def test_the_matcher_gives_up_soon_on_a_long_prompt_that_does_not_match():
    # The steps counted only the places a match was tried from, not the
    # places tried for the end of each wildcard: with eight wildcards and a
    # prompt of 3000 words that does not match, one call took ten seconds,
    # for every image, tab and prompt.
    import inspect

    reuse, printed = _wildcards(verbose=True)
    typed = "__a__ __b__ __c__ __d__ __e__ __f__ __g__ __h__ END"
    drawn = " ".join(f"w{i}" for i in range(3000))

    # The work is measured in searches of the prompt, not in seconds (a slow
    # machine does the same searches): each one is a step of the limit.
    runtime = _load_script(
        functions={"_match_wildcard_template", "_wildcard_template_parts"},
        assigns={"_WILDCARD_TOKEN_RE"},
    )
    matcher = runtime._match_wildcard_template
    budget = inspect.signature(matcher).parameters["budget"].default
    searches = [0]

    class Counted(str):
        __slots__ = ()

        def _one_more(self):
            searches[0] += 1
            # Stop at once, not after the tens of millions of an unlimited run.
            assert searches[0] <= budget + 100, "the step limit did not stop it"

        def find(self, *args):
            self._one_more()
            return str.find(self, *args)

        def startswith(self, *args):
            self._one_more()
            return str.startswith(self, *args)

    parts = runtime._wildcard_template_parts(typed)
    assert matcher(parts, Counted(drawn)) is None
    assert budget // 2 < searches[0] <= budget + 100

    out = reuse(_drawn(typed, drawn), _tab("__a__ eyes"), ["__a__ eyes"], [""])
    assert out == (["__a__ eyes"], [""])
    assert printed == [
        "[-] ADetailer: tab 1 prompt: __a__ drawn again, the main prompt is too "
        "long to compare."
    ]
    # A long prompt that does match is still read.
    typed = ", ".join(f"__n{i}__ t{i}" for i in range(12)) + ", " + drawn
    values = ", ".join(f"v{i} x t{i}" for i in range(12)) + ", " + drawn
    tab = "__n0__ eyes, __n11__ hair"
    assert reuse(_drawn(typed, values), _tab(tab), [tab], [""])[0] == [
        "v0 x eyes, v11 x hair"
    ]


def _wildcard_script():
    """A script with the real get_prompt and what it needs."""
    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS,
        functions={*_INLINE_PROMPT_FUNCTIONS, *_MAIN_WILDCARD_FUNCTIONS},
        assigns={*_INLINE_PROMPT_ASSIGNS, "_WILDCARD_TOKEN_RE"},
        get_i=lambda _p: 0,
        shared=SimpleNamespace(prompt_styles=None),
    )
    return runtime.AfterDetailerScript()


def _wildcard_pass(p, tab):
    """One detailer pass, with the real get_prompt: the prompts the regions
    get."""
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    run, pp, _before = _detailer(
        state, lambda _p: SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")]),
        n_masks=1, Image=Image, opts=SimpleNamespace(data={}),
    )
    script = _script_of(run)
    script.get_prompt = _wildcard_script().get_prompt
    used = []
    script.i2i_prompts_replace = lambda _p2, ad_prompts, ad_negatives, _j: used.append(
        (ad_prompts, ad_negatives)
    )
    cells = dict(zip(run.__code__.co_freevars, run.__closure__))
    args = cells["Args"].cell_contents(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
        ad_inpaint_only_masked_padding=32, ad_mask_blur=4,
        ad_prompt=tab, ad_negative_prompt="", ad_prompt_append="",
        ad_negative_prompt_append="", ad_use_main_loras=False,
        ad_use_lora_triggers=False, ad_strip_loras=False,
    )
    p.extra_generation_params = {}
    script._postprocess_image_inner(p, pp, args)
    return used


def test_the_detailer_pass_gets_the_main_prompt_values():
    p = _drawn("1girl, __eyecolor__ eyes, red dress", "1girl, green eyes, red dress")
    tab = "close-up, __eyecolor__ eyes"
    assert _wildcard_pass(p, tab) == [(["close-up, green eyes"], [""])]
    # A tab without wildcards gets its prompts as they were.
    assert _wildcard_pass(p, "close-up") == [(["close-up"], [""])]


def _lora_wildcard_prompt(tab, negative="", reuse_tab=0, **options):
    from adetailer.args import ADetailerArgs

    # The wildcard's file holds "<lora:alice:0.8> alice, blonde hair".
    p = _drawn(
        "1girl, __character__, smiling",
        "1girl, <lora:alice:0.8> alice, blonde hair, smiling",
        negative="blurry, __character__",
        drawn_negative=["blurry, <lora:alice:0.8> alice, blonde hair"],
    )
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_prompt=tab, ad_negative_prompt=negative,
        **options,
    )
    return _wildcard_script().get_prompt(p, args, False, reuse_tab)


def test_a_lora_of_a_reused_wildcard_value_is_not_added_a_second_time():
    # "Use LoRAs from main prompt" had added the main prompt's LoRA before the
    # value brought the same one: the pass loaded it twice.
    tab = "__character__, detailed face"
    assert _lora_wildcard_prompt(tab, ad_use_main_loras=True)[0] == [
        "<lora:alice:0.8> alice, blonde hair, detailed face"
    ]
    # Without the option the value comes as drawn.
    assert _lora_wildcard_prompt(tab)[0] == [
        "<lora:alice:0.8> alice, blonde hair, detailed face"
    ]
    # A LoRA the value does not bring is still added.
    p = _drawn(
        "1girl, __eyecolor__ eyes <lora:style:1>", "1girl, green eyes <lora:style:1>"
    )
    from adetailer.args import ADetailerArgs

    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_prompt="__eyecolor__ eyes",
        ad_use_main_loras=True,
    )
    assert _wildcard_script().get_prompt(p, args, False, 0)[0] == [
        "green eyes <lora:style:1>"
    ]


def test_strip_loras_removes_the_lora_of_a_reused_wildcard_value():
    out = _lora_wildcard_prompt(
        "__character__, detailed face", "__character__, lowres", ad_strip_loras=True
    )
    assert out == (["alice, blonde hair, detailed face"], ["alice, blonde hair, lowres"])
    # And wins over "Use LoRAs from main prompt", as without wildcards.
    out = _lora_wildcard_prompt(
        "__character__, detailed face", ad_strip_loras=True, ad_use_main_loras=True
    )
    assert out[0] == ["alice, blonde hair, detailed face"]


@pytest.mark.parametrize(
    "options",
    [{}, {"ad_use_main_loras": True}, {"ad_strip_loras": True},
     {"ad_use_main_loras": True, "ad_use_lora_triggers": True}],
)
def test_a_tab_without_shared_wildcards_gets_the_same_prompts_as_before(options):
    from adetailer.args import ADetailerArgs

    p = _drawn(
        "1girl, __character__ <lora:style (soft light):1>",
        "1girl, <lora:alice:0.8> alice <lora:style (soft light):1>",
    )
    script = _wildcard_script()
    for tab in ("", "detailed face, <lora:own:0.5> [SEP] [PROMPT], __other__ eyes"):
        args = ADetailerArgs(
            ad_model="face_yolov8n.pt", ad_prompt=tab, ad_prompt_append="sharp",
            **options,
        )
        assert script.get_prompt(p, args, False, 0) == script.get_prompt(p, args)


def test_a_region_without_a_class_block_takes_the_wildcard_values_too():
    # A region no [CLASS=...] block matches gets the main prompt and the
    # append text: a wildcard there was left as typed and drawn again.
    from adetailer.args import ADetailerArgs

    script = _wildcard_script()
    p = _drawn(
        "1girl, __eyecolor__ eyes", "1girl, green eyes",
        negative="blurry, __flaw__", drawn_negative=["blurry, bad hands"],
    )
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt",
        ad_prompt="[CLASS=hand]five fingers[/CLASS]",
        ad_prompt_append="__eyecolor__ iris",
        ad_negative_prompt="[CLASS=hand]extra fingers[/CLASS]",
        ad_negative_prompt_append="__flaw__",
    )
    prompts, negatives = script.get_prompt(p, args, False, 0)
    pred = SimpleNamespace(class_names=["face", "hand"])
    seen = []
    for j in range(2):
        p2 = SimpleNamespace()
        script.i2i_prompts_replace(p2, prompts, negatives, j)
        script._apply_inline_class_prompts(p2, pred, j, 2, False, p, args, True)
        seen.append((p2.prompt, p2.negative_prompt))
    assert seen == [
        ("1girl, green eyes, green iris", "blurry, bad hands, bad hands"),
        ("five fingers, green iris", "extra fingers, bad hands"),
    ]


def test_the_detailer_pass_asks_the_class_blocks_for_the_wildcard_values():
    p = _drawn("1girl, __eyecolor__ eyes", "1girl, green eyes")
    seen = []
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    run, _pp, _before = _detailer(
        state, lambda _p: SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")]),
        n_masks=1, Image=Image, opts=SimpleNamespace(data={}),
    )
    _script_of(run)._apply_inline_class_prompts = lambda *args: seen.append(args[7:])
    run()
    assert seen == [(True,)]


# plus.10 beta 1: Dynamic Prompts' Magic Prompt rewrote every detailed region.


class _PassScript:
    """A script of the detailer pass that records the prompts it is run on."""

    def __init__(self, filename):
        self.filename = filename
        self.seen = []

    def process(self, p):
        self.seen.append((p.prompt, p.negative_prompt))


class _PassRunner:
    """The host's ScriptRunner, with its cache of the scripts of each hook:
    kept by hook name and checked only by the number of scripts."""

    def __init__(self, names, callback_map=None):
        self.alwayson_scripts = [
            _PassScript(f"extensions/{name}/scripts/{name}.py") for name in names
        ]
        self.callback_map = {} if callback_map is None else callback_map

    def process(self, p):
        count, cached = self.callback_map.get("script_process", (-1, None))
        if cached is None or count != len(self.alwayson_scripts):
            cached = list(self.alwayson_scripts)
            self.callback_map["script_process"] = len(cached), cached
        for script in cached:
            script.process(p)
        return [Path(script.filename).stem for script in cached]


def _dynamic_prompts_pass(  # noqa: PLR0913
    *, main="1girl, green eyes", typed=None, classes=("face", "face"), db=None,
    styles=(), data=None, region_prompts=None, nan_first=False, verbose=False,
    comments=None, **options,
):
    """One detailer pass on a host whose pass runs Dynamic Prompts and the
    "wildcards" extension: the scripts the host ran for each region, the
    prompts Dynamic Prompts was run on, and the pass's runner. The real
    get_prompt, [CLASS=...] blocks, per-class prompts and region loop.
    ``comments``: the strip_comments of the host's Comments script."""
    from adetailer.args import ADetailerArgs

    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    image = Image.new("RGB", (8, 8), "white")
    mask = Image.new("L", (8, 8), 255)
    nans = type("NansException", (Exception,), {})
    runner = _PassRunner(["dynamic_prompting", "wildcards"])
    host_opts = SimpleNamespace(data={"ad_verbose_log": verbose, **(data or {})})
    ran = []

    def process_images(p2):
        ran.append(tuple(p2.scripts.process(p2)))
        if nan_first and len(ran) == 1:
            raise nans("NaN in the first region")
        return SimpleNamespace(images=[image])

    def detect(*_args, **kwargs):
        # A sequential class pass detects one class.
        wanted = [c for c in (kwargs.get("classes") or "").split(",") if c]
        return SimpleNamespace(
            preview=image, bboxes=[], class_names=wanted or list(classes)
        )

    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS | {"_postprocess_image_inner"},
        functions=_INLINE_PROMPT_FUNCTIONS | {"_parse_class_prompts", "_class_prompt_for"},
        assigns=_INLINE_PROMPT_ASSIGNS,
        state=state,
        shared=SimpleNamespace(state=state, prompt_styles=db, opts=host_opts),
        opts=host_opts,
        scripts=SimpleNamespace(scripts_data=[
            SimpleNamespace(
                script_class=type("ScriptStripComments", (), {"__module__": "comments.py"}),
                module=SimpleNamespace(strip_comments=comments),
            )
        ] if comments else []),
        time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: [c.strip() for c in text.split(",") if c.strip()],
        is_skip_img2img=lambda _p: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        _verbose_pass_result=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=detect,
        get_model_class_names=lambda _model: [],
        ensure_pil_image=lambda im, _mode: im,
        process_images=process_images,
        NansException=nans,
        ordinal=str,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[image], prompt="", negative_prompt="", styles=list(styles),
        scripts=runner, close=lambda: None, denoising_strength=0.4,
        width=512, height=512,
    )
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda _p, pred, _args: [mask] * len(pred.class_names)
    script.save_image = lambda *_args, **_kwargs: None
    script._apply_auto_class_guard = lambda *_args: None

    def fix_p2(_p, p2, _pp, _args, _pred, j):
        # A prompt that reaches one region from elsewhere than the tab.
        if region_prompts:
            p2.prompt = region_prompts[j]

    script.fix_p2 = fix_p2
    script.compare_prompt = lambda *_args, **_kwargs: None

    styled = db.apply_styles_to_prompt(main, styles) if db else main
    p = SimpleNamespace(
        prompt=main if typed is None else typed, negative_prompt="",
        styles=list(styles), all_prompts=[styled], all_negative_prompts=[""],
        extra_generation_params={},
    )
    args = ADetailerArgs(ad_model="face_yolov8n.pt", **options)
    assert script._postprocess_image_inner(p, SimpleNamespace(image=image), args) is True
    return ran, runner.alwayson_scripts[0].seen, runner


_WITHOUT_IT = ("wildcards",)
_WITH_IT = ("dynamic_prompting", "wildcards")


@pytest.mark.parametrize(
    "tab",
    [
        # A blank tab takes the main prompt, already drawn.
        {},
        {"ad_prompt": "detailed face", "ad_negative_prompt": "blurry"},
        {"ad_prompt": "detailed face [SEP] detailed eyes", "ad_prompt_append": "sharp"},
        {"ad_prompt": "[PROMPT], [CLASS=face]detailed face[/CLASS]"},
    ],
)
def test_a_tab_without_wildcards_runs_its_regions_without_dynamic_prompts(tab):
    # The pass runs the scripts of "Script names to apply to ADetailer" on
    # every region. With Dynamic Prompts' "Magic prompt" on, each region's
    # prompt was rewritten with generated text, although it had no wildcard
    # or variant to draw.
    ran, seen, runner = _dynamic_prompts_pass(**tab)
    assert ran == [_WITHOUT_IT, _WITHOUT_IT]
    assert seen == []
    # Only for the region: the pass's own runner keeps its scripts.
    assert [Path(s.filename).stem for s in runner.alwayson_scripts] == list(_WITH_IT)


@pytest.mark.parametrize(
    "tab",
    [
        {"ad_prompt": "__eyecolor__ eyes"},
        {"ad_prompt": "{green|blue} eyes"},
        {"ad_prompt": "detailed face", "ad_negative_prompt": "{blurry|lowres}"},
        {"ad_prompt": "detailed face", "ad_negative_prompt": "__flaws__"},
        {"ad_prompt": "detailed face", "ad_prompt_append": "__lighting__"},
        {"ad_prompt": "detailed face", "ad_negative_prompt_append": "{blurry|lowres}"},
        {"ad_prompt": "__eyecolor__ eyes [SEP] {green|blue} eyes"},
        {"ad_prompt": "[CLASS=face]__eyecolor__ eyes[/CLASS][CLASS=hand]{five|slender} fingers[/CLASS]"},
        # ${variables} and Jinja2 blocks are Dynamic Prompts syntax too, and
        # so are its comments, which it takes out of the prompt.
        {"ad_prompt": "${color=red} ${color} eyes"},
        {"ad_prompt": "{% if true %}detailed face{% endif %}"},
        {"ad_prompt": "detailed face // sharper"},
        {"ad_prompt": "detailed face /* sharper */"},
    ],
)
def test_a_tab_with_a_wildcard_or_variant_keeps_dynamic_prompts_on_every_region(tab):
    # Unchanged: where every region's prompt holds something for Dynamic
    # Prompts to draw, every region of the tab runs with it, as before.
    ran, seen, _runner = _dynamic_prompts_pass(classes=("face", "hand"), **tab)
    assert ran == [_WITH_IT, _WITH_IT]
    assert len(seen) == 2


@pytest.mark.parametrize(
    ("tab", "drawn"),
    [
        # Only one [SEP] part holds the wildcard.
        ({"ad_prompt": "detailed face [SEP] __eyecolor__ eyes"}, ("__eyecolor__ eyes", "")),
        (
            {"ad_prompt": "face [SEP] hand", "ad_negative_prompt": "blurry [SEP] __flaws__"},
            ("hand", "__flaws__"),
        ),
        # Only the block of one class does.
        (
            {"ad_prompt": "[CLASS=hand]{five|slender} fingers[/CLASS]"},
            ("{five|slender} fingers", ""),
        ),
        (
            {"ad_prompt": "detailed", "ad_negative_prompt": "[CLASS=hand]__flaws__[/CLASS]"},
            ("detailed", "__flaws__"),
        ),
    ],
)
def test_a_wildcard_for_one_region_keeps_dynamic_prompts_only_there(tab, drawn):
    # Dynamic Prompts was kept on every region of a tab whose texts held a
    # wildcard or variant anywhere, also on the regions whose own prompt had
    # none of it: the other [SEP] parts, the regions of the other classes.
    # Its Magic Prompt went on rewriting those.
    ran, seen, runner = _dynamic_prompts_pass(classes=("face", "hand"), **tab)
    assert ran == [_WITHOUT_IT, _WITH_IT]
    assert seen == [drawn]
    # Premise: the first region had its own prompt, with nothing to draw.
    first = runner.alwayson_scripts[1].seen[0]
    assert first != drawn
    assert not any(mark in "".join(first) for mark in ("{", "__"))


def test_a_tab_wildcard_with_the_main_prompt_value_runs_without_dynamic_prompts():
    # The tab's __eyecolor__ takes the value the main prompt drew before the
    # pass (plus.10 beta 1), so the region's prompt has nothing left to draw:
    # Dynamic Prompts still ran, because the wildcard was in the text typed.
    ran, seen, runner = _dynamic_prompts_pass(
        typed="1girl, __eyecolor__ eyes", main="1girl, green eyes",
        classes=("face",), ad_prompt="__eyecolor__ eyes",
        ad_prompt_append="__eyecolor__ iris",
    )
    assert ran == [_WITHOUT_IT]
    assert seen == []
    assert runner.alwayson_scripts[1].seen == [("green eyes, green iris", "")]


@pytest.mark.parametrize(
    ("strip", "note"),
    [(_a1111_strip_comments, "# my note"), (_neo_strip_comments, "// my note")],
)
def test_a_tab_comment_adetailer_removes_runs_without_dynamic_prompts(strip, note):
    # ADetailer takes the host's comments out of the tab's prompt, as the
    # host does for the main prompt: the comment typed kept Dynamic Prompts
    # on although the region's prompt no longer held it.
    tab = {"ad_prompt": f"detailed face\n{note}", "classes": ("face",)}
    ran, seen, runner = _dynamic_prompts_pass(comments=strip, **tab)
    assert ran == [_WITHOUT_IT]
    assert seen == []
    assert runner.alwayson_scripts[1].seen[0][0].strip() == "detailed face"
    # Comments the host leaves in (its option off, or no Comments script)
    # reach the region, and Dynamic Prompts, which reads them as its own.
    for left_in in ({"comments": strip, "data": {"enable_prompt_comments": False}}, {}):
        ran, seen, _runner = _dynamic_prompts_pass(**left_in, **tab)
        assert ran == [_WITH_IT]
        assert seen == [(f"detailed face\n{note}", "")]


def test_a_per_class_prompt_with_a_variant_keeps_dynamic_prompts():
    # Sequential classes: the variant is only in one class's own prompt, and
    # only that class's pass runs with Dynamic Prompts.
    ran, seen, _runner = _dynamic_prompts_pass(
        ad_model_classes="face,hand",
        ad_classes_sequential=True,
        ad_prompt="detailed",
        ad_class_prompts="hand: {five|slender} fingers",
    )
    assert ran == [_WITHOUT_IT, _WITH_IT]
    assert seen == [("{five|slender} fingers", "")]
    # A per-class prompt is used only by sequential classes: left unused, it
    # does not keep Dynamic Prompts on.
    ran, seen, _runner = _dynamic_prompts_pass(
        ad_prompt="detailed", ad_class_prompts="hand: {five|slender} fingers",
    )
    assert ran == [_WITHOUT_IT, _WITHOUT_IT]
    # Without it, both class passes run without the script.
    ran, seen, _runner = _dynamic_prompts_pass(
        ad_model_classes="face,hand",
        ad_classes_sequential=True,
        ad_prompt="detailed",
        ad_class_prompts="hand: five fingers",
    )
    assert ran == [_WITHOUT_IT, _WITHOUT_IT]
    assert seen == []


def test_a_tab_wildcard_the_main_prompt_drew_still_reaches_dynamic_prompts():
    # The tab's __eyecolor__ takes the main prompt's value before the pass;
    # __haircolor__, only in the tab, is still Dynamic Prompts' to draw.
    ran, seen, _runner = _dynamic_prompts_pass(
        typed="1girl, __eyecolor__ eyes", main="1girl, green eyes",
        classes=("face",), ad_prompt="__eyecolor__ eyes, __haircolor__ hair",
    )
    assert ran == [_WITH_IT]
    assert seen == [("green eyes, __haircolor__ hair", "")]


def test_a_main_prompt_left_with_a_variant_keeps_dynamic_prompts():
    # A blank tab takes the main prompt: one that still holds a variant (the
    # main pass ran without Dynamic Prompts, say) is left to it, as before.
    ran, _seen, _runner = _dynamic_prompts_pass(main="1girl, {green|blue} eyes")
    assert ran == [_WITH_IT, _WITH_IT]


def test_a_style_with_a_wildcard_keeps_dynamic_prompts():
    # The host adds the selected styles to the pass's prompts before the
    # scripts run: a wildcard written in a style is drawn there.
    db = _StyleDatabase()
    db.styles = {
        "plain": ("{prompt}, masterpiece", "lowres"),
        "lit": ("__lighting__", ""),
        "flawed": ("", "{blurry|lowres}"),
    }
    for style in ("lit", "flawed"):
        ran, _seen, _runner = _dynamic_prompts_pass(
            db=db, styles=(style,), ad_prompt="detailed face"
        )
        assert ran == [_WITH_IT, _WITH_IT]
    # A style without one does not, its "{prompt}" placeholder included.
    ran, _seen, _runner = _dynamic_prompts_pass(
        db=db, styles=("plain",), ad_prompt="detailed face"
    )
    assert ran == [_WITHOUT_IT, _WITHOUT_IT]


@pytest.mark.parametrize("nan_first", [False, True])
def test_dynamic_prompts_is_chosen_again_for_each_region(nan_first):
    # A prompt that reaches one region from elsewhere than the tab's texts:
    # that region runs with Dynamic Prompts. Also after a region that failed
    # with NaN, whose pass object is used again for the next one.
    ran, seen, _runner = _dynamic_prompts_pass(
        ad_prompt="detailed face", nan_first=nan_first,
        classes=("face", "face", "face"),
        region_prompts=["detailed face", "{green|blue} eyes", "detailed face"],
    )
    assert ran == [_WITHOUT_IT, _WITH_IT, _WITHOUT_IT]
    assert seen == [("{green|blue} eyes", "")]


@pytest.mark.parametrize(
    ("tab", "kept"),
    [("<green|blue> eyes", True), ("@@eyecolor@@ eyes", True), ("green eyes", False)],
)
def test_dynamic_prompts_own_markers_from_its_settings_are_read(tab, kept):
    # Settings > Dynamic Prompts can change the variant and wildcard markers.
    data = {"dp_parser_variant_start": "<", "dp_parser_wildcard_wrap": "@@"}
    ran, _seen, _runner = _dynamic_prompts_pass(data=data, ad_prompt=tab)
    assert ran == [_WITH_IT if kept else _WITHOUT_IT] * 2


def _without_dynamic_prompts_runtime():
    return _load_script(
        functions={"_without_dynamic_prompts"}, assigns={"_DYNAMIC_PROMPTS_MARKS"},
        copy=copy, opts=SimpleNamespace(data={}), shared=SimpleNamespace(),
    )


def test_a_pass_without_dynamic_prompts_keeps_its_runner():
    # No Dynamic Prompts among the pass's scripts: nothing changes.
    runtime = _without_dynamic_prompts_runtime()
    p2 = SimpleNamespace(prompt="detailed face", negative_prompt="", styles=[])
    runner = _PassRunner(["wildcards", "wildcard_recursive", "negpip"])
    assert runtime._without_dynamic_prompts(runner, p2) is runner
    # And whatever cannot be read leaves every script, as before.
    runner = _PassRunner(["dynamic_prompting", "wildcards"])
    for odd in (
        SimpleNamespace(prompt=["detailed face"], negative_prompt="", styles=[]),
        SimpleNamespace(prompt="detailed face", negative_prompt="", styles=["missing"]),
        SimpleNamespace(prompt="detailed face"),
    ):
        assert runtime._without_dynamic_prompts(runner, odd) is runner
    no_runner = object()
    assert runtime._without_dynamic_prompts(no_runner, p2) is no_runner


def test_the_runner_without_dynamic_prompts_has_its_own_script_cache():
    # The host keeps the ordered scripts of each hook in a cache that only
    # compares their number, and the pass's runners are copies that share
    # it: a tab with ControlNet and no wildcard (Dynamic Prompts left out)
    # has as many scripts as a tab without ControlNet that keeps it.
    runtime = _without_dynamic_prompts_runtime()
    shared_cache = {}
    with_controlnet = _PassRunner(
        ["dynamic_prompting", "wildcards", "controlnet"], shared_cache
    )
    plain = _PassRunner(["dynamic_prompting", "wildcards"], shared_cache)
    p2 = SimpleNamespace(prompt="detailed face", negative_prompt="", styles=[])

    reduced = runtime._without_dynamic_prompts(with_controlnet, p2)

    assert reduced.process(p2) == ["wildcards", "controlnet"]
    assert plain.process(p2) == ["dynamic_prompting", "wildcards"]
    assert reduced.process(p2) == ["wildcards", "controlnet"]
    assert with_controlnet.process(p2) == ["dynamic_prompting", "wildcards", "controlnet"]


def test_the_verbose_log_says_when_dynamic_prompts_is_left_out(capsys):
    _dynamic_prompts_pass(ad_prompt="detailed face", verbose=True)
    out = capsys.readouterr().out
    assert out.count("Dynamic Prompts not run") == 2
    assert "tab 1, region 2: Dynamic Prompts not run" in out
    assert out.isascii()
    _dynamic_prompts_pass(ad_prompt="__eyecolor__ eyes", verbose=True)
    assert "Dynamic Prompts not run" not in capsys.readouterr().out


# Settings > ADetailer "With hires fix, detail with the hires checkpoint".


_HIRES_TITLE = "hires-model.safetensors [0123456789]"


def _hires_p(*, enable_hr=True, title=_HIRES_TITLE, modules=None, **extra):
    """A txt2img p after the host's init(): hr_checkpoint_info is set only for
    a Hires checkpoint other than "Use same checkpoint"."""
    p = _txt2img_p(enable_hr=enable_hr, **extra)
    p.hr_checkpoint_info = None if title is None else SimpleNamespace(title=title)
    if modules is not None:
        p.hr_additional_modules = modules
    return p


def _hires_runtime(on=True, *, forge=False, flags=None, **host):
    data = {"ad_hires_checkpoint": on} if on is not None else {}
    labels = {"sd_model_checkpoint": SimpleNamespace(section=("sd", "Stable Diffusion"))}
    host.setdefault("_is_forge_modules", lambda: forge)
    host.setdefault("_forge_wanted_modules", lambda _args, _base=None: None)
    runtime = _load_script(
        methods={"get_override_settings"},
        functions={"_crop_upscaler_usable"},
        assigns={"AD_CROP_UPSCALER_WEBUI"},
        shared=SimpleNamespace(cmd_opts=flags or SimpleNamespace()),
        opts=SimpleNamespace(data=data, data_labels=labels),
        **host,
    )
    runtime._FROZEN_REPORTED.clear()
    return runtime


@pytest.mark.parametrize(
    ("on", "p", "tab", "expected"),
    [
        # On: a tab without its own checkpoint gets the hires one.
        (True, "hires", {}, _HIRES_TITLE),
        # "Use separate checkpoint" left on "Use same checkpoint" is no own one.
        (
            True, "hires",
            {"ad_use_checkpoint": True, "ad_checkpoint": "Use same checkpoint"},
            _HIRES_TITLE,
        ),
        # The tab's own checkpoint wins.
        (
            True, "hires",
            {"ad_use_checkpoint": True, "ad_checkpoint": "own.safetensors"},
            "own.safetensors",
        ),
        # Off (and never saved): the main checkpoint, as before.
        (False, "hires", {}, None),
        (None, "hires", {}, None),
        # Hires fix with "Use same checkpoint", without hires fix, img2img and
        # "Run ADetailer on an image" (no p): nothing changes.
        (True, "same", {}, None),
        (True, "no hires", {}, None),
        (True, "img2img", {}, None),
        (True, None, {}, None),
    ],
)
def test_hires_checkpoint_option_gives_the_pass_the_hires_checkpoint(on, p, tab, expected):
    from adetailer.args import ADetailerArgs

    p = {
        "hires": _hires_p(),
        "same": _hires_p(title=None),
        "no hires": _hires_p(enable_hr=False),
        "img2img": _txt2img_p(),
        None: None,
    }[p]
    runtime = _hires_runtime(on)
    args = ADetailerArgs(ad_model="face_yolov8n.pt", **tab)

    override = runtime.AfterDetailerScript().get_override_settings(p, args)

    assert override.get("sd_model_checkpoint") == expected


def test_hires_checkpoint_with_frozen_settings_keeps_the_main_one(capsys):
    # The host refuses to set a frozen option for the pass: every region
    # failed. The main checkpoint is kept, and the console says so once.
    from adetailer.args import ADetailerArgs

    runtime = _hires_runtime(flags=SimpleNamespace(freeze_settings=True))
    args = ADetailerArgs(ad_model="face_yolov8n.pt")
    script = runtime.AfterDetailerScript()

    assert script.get_override_settings(_hires_p(), args) == {}
    assert script.get_override_settings(_hires_p(), args) == {}
    err = capsys.readouterr().err
    assert err.count("hires fix checkpoint is not used") == 1
    assert err.isascii()


def test_hires_checkpoint_is_set_only_for_the_pass():
    # The host sets override_settings before the pass and puts the main
    # checkpoint back afterwards, also when the pass fails: ADetailer must not
    # set the option itself, or the next generation keeps the hires model.
    from adetailer.args import ADetailerArgs

    runtime = _hires_runtime()
    opts = SimpleNamespace(sd_model_checkpoint="main.safetensors")
    seen = []

    def host_process_images(override, fail):
        stored = {k: getattr(opts, k) for k in override}
        try:
            for k, v in override.items():
                setattr(opts, k, v)
            seen.append(opts.sd_model_checkpoint)
            if fail:
                raise RuntimeError("out of memory")
        finally:
            for k, v in stored.items():
                setattr(opts, k, v)

    for fail in (False, True):
        override = runtime.AfterDetailerScript().get_override_settings(
            _hires_p(), ADetailerArgs(ad_model="face_yolov8n.pt")
        )
        assert opts.sd_model_checkpoint == "main.safetensors"
        with pytest.raises(RuntimeError) if fail else nullcontext():
            host_process_images(override, fail)
        assert opts.sd_model_checkpoint == "main.safetensors"

    assert seen == [_HIRES_TITLE, _HIRES_TITLE]


@pytest.fixture
def hires_forge_modules(monkeypatch):
    forge = ModuleType("modules_forge")
    entry = ModuleType("modules_forge.main_entry")
    entry.module_list = {
        "main-te.safetensors": "/models/text_encoder/main-te.safetensors",
        "main-vae.safetensors": "/models/VAE/main-vae.safetensors",
        "hires-te.safetensors": "/models/text_encoder/hires-te.safetensors",
        "hires-vae.safetensors": "/models/VAE/hires-vae.safetensors",
        "tab-vae.safetensors": "/models/VAE/tab-vae.safetensors",
    }
    forge.main_entry = entry
    monkeypatch.setitem(sys.modules, "modules_forge", forge)
    monkeypatch.setitem(sys.modules, "modules_forge.main_entry", entry)
    main = ["/models/VAE/main-vae.safetensors", "/models/text_encoder/main-te.safetensors"]
    wanted = _load_runtime(
        shared=SimpleNamespace(opts=SimpleNamespace(forge_additional_modules=main))
    )._forge_wanted_modules
    return _hires_runtime(forge=True, _forge_wanted_modules=wanted)


@pytest.mark.parametrize(
    ("hires_modules", "tab", "expected"),
    [
        # "Use same choices": the main modules, as the WebUI's hires pass.
        (["Use same choices"], {}, None),
        # The hires pass's own choices, by name as the dropdown gives them.
        (
            ["hires-vae.safetensors", "hires-te.safetensors"],
            {},
            ["/models/VAE/hires-vae.safetensors", "/models/text_encoder/hires-te.safetensors"],
        ),
        # Empty = "Built-in": no module at all.
        ([], {}, []),
        # The tab's own VAE replaces the hires one; the hires text encoder stays.
        (
            ["hires-vae.safetensors", "hires-te.safetensors"],
            {"ad_use_vae": True, "ad_vae": "tab-vae.safetensors"},
            ["/models/text_encoder/hires-te.safetensors", "/models/VAE/tab-vae.safetensors"],
        ),
        # A tab with its own checkpoint keeps the main modules.
        (
            ["hires-vae.safetensors", "hires-te.safetensors"],
            {"ad_use_checkpoint": True, "ad_checkpoint": "own.safetensors"},
            None,
        ),
    ],
)
def test_hires_checkpoint_brings_the_hires_modules_on_forge(
    hires_forge_modules, hires_modules, tab, expected
):
    from adetailer.args import ADetailerArgs

    args = ADetailerArgs(ad_model="face_yolov8n.pt", **tab)

    override = hires_forge_modules.AfterDetailerScript().get_override_settings(
        _hires_p(modules=hires_modules), args
    )

    assert override.get("forge_additional_modules") == expected


@pytest.mark.parametrize(
    ("on", "tab", "expected"),
    [
        # The hires checkpoint: the Distilled CFG the user gave the hires pass.
        (True, {}, 5.0),
        # Off: the main value, as before.
        (False, {}, 9.0),
        # The tab's own checkpoint keeps the host's default, as before.
        (True, {"ad_use_checkpoint": True, "ad_checkpoint": "own.safetensors"}, 3.5),
    ],
)
def test_hires_checkpoint_pass_takes_the_hires_distilled_cfg(on, tab, expected):
    from adetailer.args import ADetailerArgs

    script = _i2i_script(
        _ForgeI2I,
        methods={"get_override_settings"},
        opts=SimpleNamespace(data={"ad_hires_checkpoint": on}),
        shared=SimpleNamespace(cmd_opts=SimpleNamespace()),
        _is_forge_modules=lambda: True,
        _forge_wanted_modules=lambda _args, _base=None: None,
    )
    p = _hires_p(distilled_cfg_scale=9.0, hr_distilled_cfg=5.0)

    i2i = script.get_i2i_p(p, ADetailerArgs(ad_model="face_yolov8n.pt", **tab), None)

    assert i2i.distilled_cfg_scale == expected


def test_hires_checkpoint_is_a_settings_checkbox_off_by_default():
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    settings = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "on_ui_settings"
    )
    calls = {
        node.args[0].value: node
        for node in ast.walk(settings)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "add_option"
        and isinstance(node.args[0], ast.Constant)
    }
    info_call = calls["ad_hires_checkpoint"].args[1]
    kwargs = {kw.arg: kw.value for kw in info_call.func.value.keywords}
    assert ast.literal_eval(kwargs["default"]) is False
    assert ast.unparse(kwargs["section"]) == "section"
    label = ast.literal_eval(kwargs["label"])
    info = ast.literal_eval(info_call.args[0])
    assert label == "With hires fix, detail with the hires checkpoint"
    # A tab with "Use separate checkpoint" ticked but left on "Use same
    # checkpoint" has no own checkpoint and takes the hires one too.
    assert "the tabs without their own checkpoint" in info
    assert "without 'Use separate checkpoint'" not in info
    for text in (label, info):
        assert not any(mark in text for mark in ("**", "`", "[", "\n"))


# Forge / Forge Neo: a tab's own checkpoint of another model family that keeps
# the main model's VAE / text encoder files.


def _engine(family, **flags):
    """A model as Forge / Forge Neo loads it: an engine class of
    backend.diffusion_engine.<family>, with the engine's own flags."""
    cls = type("Engine", (), {"__module__": f"backend.diffusion_engine.{family}"})
    model = cls()
    for name, value in flags.items():
        setattr(model, name, value)
    return model


_SDXL = {"family": "sdxl", "is_sdxl": True, "is_sd1": False}
_FLUX = {"family": "flux", "is_sdxl": False, "is_sd1": False}
_ZIMAGE = {"family": "zimage", "is_sdxl": False, "is_sd1": False}
_MAIN_FILES = ["/models/VAE/ae.safetensors", "/models/text_encoder/t5xxl.safetensors"]


class _ForgeModels:
    """modules.sd_models.model_data of Forge / Forge Neo: the loading
    parameters the settings ask for, and the model loaded with its hash."""

    def __init__(self, main):
        self.forge_loading_parameters = {
            "checkpoint_info": SimpleNamespace(filename="/models/main.safetensors"),
            "additional_modules": list(_MAIN_FILES),
        }
        self.load(main)

    def load(self, model, *, as_settings_ask=True):
        self.sd_model = model
        self.forge_hash = str(self.forge_loading_parameters) if as_settings_ask else "other"


def _family_runtime(main=_FLUX, main_files=_MAIN_FILES, **host):
    data = _ForgeModels(_engine(**main))
    host.setdefault("modules", SimpleNamespace(sd_models=SimpleNamespace(model_data=data)))
    host.setdefault(
        "shared", SimpleNamespace(opts=SimpleNamespace(forge_additional_modules=list(main_files)))
    )
    runtime = _load_script(
        functions=_FAMILY_WARNING_FUNCTIONS, assigns=_FAMILY_WARNING_ASSIGNS, **host
    )
    runtime._MAIN_FAMILY_SEEN.clear()
    return runtime, data


def _own_tab(**extra):
    from adetailer.args import ADetailerArgs

    return ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_use_checkpoint=True,
        ad_checkpoint="xl-model.safetensors", **extra,
    )


_OWN = {"sd_model_checkpoint": "xl-model.safetensors"}


@pytest.mark.parametrize(
    ("model", "family"),
    [
        (_engine(**_SDXL), "sdxl"),
        (_engine("sd15", is_sd1=True, is_sdxl=False), "sd1"),
        (_engine(**_FLUX), "flux"),
        (_engine(**_ZIMAGE), "zimage"),
        # AUTOMATIC1111 / reForge models, the placeholder of a model that
        # failed to load, no model: unknown.
        (type("LatentDiffusion", (), {"__module__": "ldm.models.diffusion.ddpm"})(), None),
        (type("FakeInitialModel", (), {"__module__": "modules.sd_models"})(), None),
        (None, None),
    ],
)
def test_model_family_comes_from_the_engine_the_webui_loaded(model, family):
    runtime, _data = _family_runtime()
    assert runtime._model_family(model) == family


def test_tab_checkpoint_of_another_family_warns_once_per_generation_and_tab(capsys):
    runtime, data = _family_runtime()
    p = SimpleNamespace()
    runtime._main_model_family()  # before the pass: the main model is loaded
    data.load(_engine(**_SDXL), as_settings_ask=False)  # the pass loaded the tab's

    lines = [runtime._warn_other_family_modules(p, _own_tab(), 0, _OWN) for _ in range(3)]
    second_tab = runtime._warn_other_family_modules(p, _own_tab(), 1, _OWN)
    next_generation = runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, _OWN)

    assert lines[0] and lines[1:] == ["", ""]
    assert second_tab and next_generation
    err = capsys.readouterr().err
    assert err.count("[-] ADetailer: tab 1 uses checkpoint") == 2
    assert err.count("[-] ADetailer: tab 2 uses checkpoint") == 1
    assert "(SDXL) but the main model is Flux" in lines[0]
    assert "ae.safetensors, t5xxl.safetensors" in lines[0]
    assert "/models" not in err  # file names only, never paths
    assert err.isascii()


def test_tab_with_its_own_text_encoder_but_the_main_vae_still_warns():
    runtime, data = _family_runtime()
    runtime._main_model_family()
    data.load(_engine(**_SDXL), as_settings_ask=False)
    override = {**_OWN, "forge_additional_modules": ["/models/VAE/ae.safetensors"]}

    line = runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, override)

    assert "(ae.safetensors)" in line


def _failed_load(data):
    """Forge / Forge Neo after a checkpoint that did not load: the placeholder
    model and an empty hash (modules.sd_models.forge_model_reload)."""
    data.sd_model = type("FakeInitialModel", (), {"__module__": "modules.sd_models"})()
    data.forge_hash = ""


def test_tab_checkpoint_that_does_not_load_with_the_main_files_warns_too(capsys):
    # Found live on Forge Neo: main model Flux, a tab with an SDXL checkpoint
    # and Flux's VAE / text encoders kept. The checkpoint does not load, the
    # host leaves its placeholder, and the tab's family is unknown: the
    # console still names the kept files and the fix, once per tab.
    runtime, data = _family_runtime()
    p = SimpleNamespace()
    runtime._main_model_family()
    _failed_load(data)

    lines = [runtime._warn_other_family_modules(p, _own_tab(), 0, _OWN) for _ in range(3)]

    assert lines[0] and lines[1:] == ["", ""]
    err = capsys.readouterr().err
    assert err.count("[-] ADetailer: tab 1's checkpoint 'xl-model.safetensors'") == 1
    assert "could not be loaded while the pass kept the main model's (Flux)" in lines[0]
    assert "(ae.safetensors, t5xxl.safetensors)" in lines[0]
    assert "If the checkpoint is of another model family" in lines[0]
    assert "uses checkpoint" not in err  # the family is not known: not claimed
    assert "/models" not in err
    assert err.isascii()


@pytest.mark.parametrize("left", ["placeholder", "none"])
def test_failed_load_warns_without_the_main_family_when_it_was_never_learnt(left, capsys):
    # Forge Neo just started, "Run ADetailer on an image" before any
    # generation: the main model's family was never learnt. And Forge, which
    # leaves no model at all after a failed load and keeps the old hash, so
    # the family cannot be read then either. The line leaves the family out.
    runtime, data = _family_runtime()
    if left == "none":
        runtime._main_model_family()
        data.sd_model = None  # the hash stays the main model's
        runtime._MAIN_FAMILY_SEEN.clear()
    else:
        _failed_load(data)

    line = runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, _OWN)

    assert "could not be loaded while the pass kept the main model's VAE / text" in line
    assert "(ae.safetensors, t5xxl.safetensors)" in line
    assert capsys.readouterr().err.count("could not be loaded") == 1


_AUTOMATIC_ADVICE = (
    "'Use separate text encoder' with \"None (use detailer checkpoint's own)\" "
    "and 'Use separate VAE' with Automatic."
)
# The advice of the skipped tab (_unloadable_tab_checkpoint), word for word.
_FLUX_VAE_ADVICE = (
    "Pick a Flux VAE file (16 latent channels, such as ae.safetensors) in "
    "the tab's 'Use separate VAE'. A checkpoint file without text encoders "
    "inside also needs its family's, and a tab can pick only one file: use "
    "a checkpoint that holds them."
)


@pytest.mark.parametrize(
    ("tab_file", "ending"),
    [
        # The header of the tab's file says SD 1.5 / SDXL: its own VAE and
        # text encoders are inside, so Automatic and "None" are the remedy.
        ("sdxl", "family, give the tab its own: " + _AUTOMATIC_ADVICE),
        ("sd15", "family, give the tab its own: " + _AUTOMATIC_ADVICE),
        # Flux: often the transformer alone. Never Automatic or "None".
        ("flux", "family, give the tab that family's files. " + _FLUX_VAE_ADVICE),
        # Unknown (another format, another family, no file, a host without
        # the list of checkpoints): both, and Automatic not as the sure one.
        ("ckpt", None), ("zimage", None), ("missing", None), ("no list", None),
    ],
    ids=["sdxl", "sd15", "flux", "ckpt", "another-family", "no-file", "no-list"],
)
def test_a_checkpoint_that_did_not_load_gets_the_advice_of_its_own_family(
    tmp_path, capsys, tab_file, ending
):
    # The line still said 'Use separate VAE' with Automatic and the text
    # encoder "None" for a tab that may hold a Flux checkpoint: with a file
    # that is the transformer alone the load fails again.
    files = {
        "sdxl": lambda: _header_file(tmp_path / "xl.safetensors", _SDXL_KEYS),
        "sd15": lambda: _header_file(tmp_path / "sd15.safetensors", _SD15_KEYS),
        "flux": lambda: _header_file(tmp_path / "flux.safetensors", _FLUX_KEYS),
        "ckpt": lambda: _header_file(tmp_path / "xl.ckpt", _SDXL_KEYS),
        "zimage": lambda: _header_file(tmp_path / "other.safetensors", _T5_KEYS),
        "missing": lambda: str(tmp_path / "gone.safetensors"),
        "no list": lambda: None,
    }
    runtime, data = _family_runtime(main=_SDXL)
    runtime._FILE_FACTS_SEEN.clear()
    if tab_file != "no list":
        runtime.modules.sd_models.checkpoint_aliases = {
            "xl-model.safetensors": SimpleNamespace(filename=files[tab_file]()),
        }
    runtime._main_model_family()
    _failed_load(data)

    line = runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, _OWN)

    start = (
        "[-] ADetailer: tab 1's checkpoint 'xl-model.safetensors' could not be "
        "loaded while the pass kept the main model's (SDXL) VAE / text encoder "
        "files (ae.safetensors, t5xxl.safetensors). If the checkpoint is of "
        "another model "
    )
    if ending is None:
        ending = (
            "family, give the tab that family's files. For an SD 1.5 / SDXL "
            f"checkpoint: {_AUTOMATIC_ADVICE} For a Flux one, or any whose file "
            "holds no VAE: a VAE file of its family in the tab's 'Use separate "
            "VAE', not Automatic."
        )
    assert line == start + ending
    if tab_file == "flux":
        assert "Automatic" not in line
        assert "None (use detailer" not in line
    assert capsys.readouterr().err == line + "\n"
    assert line.isascii()
    assert str(tmp_path) not in line
    # "Run ADetailer on an image" keeps its own short answer.
    status = runtime._family_status_note(SimpleNamespace(_ad_family_note=line))
    assert status.endswith("give the tab its own (see console).")
    assert "Automatic" not in status


# The words of the skipped tab (_unloadable_tab_checkpoint) for a main VAE
# file that Automatic would keep.
_PICKED_VAE_ADVICE = (
    "VAE file (4 latent channels) in the tab's 'Use separate VAE' (Automatic "
    "would keep the main model's file, which is not in a folder named VAE), and "
    "set 'Use separate text encoder' to \"None (use detailer checkpoint's own)\"."
)


@pytest.mark.parametrize(
    ("folder", "automatic_works"),
    [
        ("VAE", True), ("vae", True), ("VAE/flux", True),
        # A folder of --vae-dirs, or a VAE file kept beside the checkpoints.
        ("autoencoders", False), ("Stable-diffusion", False),
    ],
)
@pytest.mark.parametrize("tab_file", ["sdxl", "sd15", "ckpt", "flux"])
def test_a_failed_load_is_told_first_to_move_a_main_vae_outside_a_vae_folder(
    tmp_path, capsys, folder, automatic_works, tab_file
):
    # The skipped tab's line no longer says Automatic when the main model's
    # VAE file is not in a folder named VAE, where Automatic would keep it;
    # the line of a load that failed (a tab checkpoint whose header cannot be
    # read, such as a .ckpt) still did. Then it said to pick a VAE file in the
    # tab, and to move the main model's file only once that was done: on
    # Forge Neo the main model's file can be read after the tab's, and the
    # load failed again with the whole generation. It now says first to move
    # it, as the skipped tab's line does; then Automatic takes it out.
    main_vae = _header_file(tmp_path / folder / "ae.safetensors", _FLUX_VAE_KEYS)
    t5 = _header_file(tmp_path / "text_encoder" / "t5xxl.safetensors", _T5_KEYS)
    name, keys = {
        "sdxl": ("xl.safetensors", _SDXL_KEYS), "sd15": ("sd15.safetensors", _SD15_KEYS),
        "ckpt": ("xl.ckpt", _SDXL_KEYS), "flux": ("flux.safetensors", _FLUX_KEYS),
    }[tab_file]
    runtime, data = _family_runtime(main_files=[main_vae, t5])
    runtime._FILE_FACTS_SEEN.clear()
    runtime.modules.sd_models.checkpoint_aliases = {
        "xl-model.safetensors": SimpleNamespace(filename=_header_file(tmp_path / name, keys)),
    }
    runtime._main_model_family()
    _failed_load(data)

    line = runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, _OWN)

    start = (
        "[-] ADetailer: tab 1's checkpoint 'xl-model.safetensors' could not be "
        "loaded while the pass kept the main model's (Flux) VAE / text encoder "
        "files (ae.safetensors, t5xxl.safetensors). If the checkpoint is of "
        "another model family, "
    )
    flux_one = (
        " For a Flux one, or any whose file holds no VAE: a VAE file of its "
        "family in the tab's 'Use separate VAE', not Automatic."
    )
    if tab_file == "flux":
        # Unchanged: a VAE file picked in the tab was its advice already.
        ending = "give the tab that family's files. " + _FLUX_VAE_ADVICE
    elif tab_file == "ckpt":
        ending = (
            "give the tab that family's files. For an SD 1.5 / SDXL checkpoint: "
            + _AUTOMATIC_ADVICE + flux_one
        )
    else:
        ending = "give the tab its own: " + _AUTOMATIC_ADVICE
    if not automatic_works and tab_file != "flux":
        ending = "f" + _MOVE_MAIN_VAE_FIRST[1:] + ending
    assert line == start + ending
    assert "Automatic would keep" not in line
    # "Run ADetailer on an image" says to move it too.
    status = runtime._family_status_note(SimpleNamespace(_ad_family_note=line))
    assert ("move them into the folder the console names" in status) is (
        not automatic_works and tab_file != "flux"
    )
    assert capsys.readouterr().err == line + "\n"
    assert line.isascii()
    assert str(tmp_path) not in line


_LOADED_AUTOMATIC_ADVICE = "Give the tab its own: " + _AUTOMATIC_ADVICE


@pytest.mark.parametrize(
    ("folder", "automatic_works"),
    [
        ("VAE", True), ("vae", True), ("VAE/flux", True),
        # A folder of --vae-dirs, or a VAE file kept beside the checkpoints.
        ("autoencoders", False), ("Stable-diffusion", False),
    ],
)
@pytest.mark.parametrize(
    ("tab", "family"),
    [(_SDXL, "SDXL"), ({"family": "sd15", "is_sd1": True, "is_sdxl": False}, "SD 1.5")],
)
def test_a_loaded_checkpoint_is_not_told_automatic_for_a_main_vae_outside_a_vae_folder(
    tmp_path, capsys, folder, automatic_works, tab, family
):
    # The tab's checkpoint DID load, with the main model's VAE kept: its line
    # still said Automatic when that file is not in a folder named VAE,
    # where Automatic would keep it. The skipped tab and the failed load
    # were already told to pick a VAE file.
    main_vae = _header_file(tmp_path / folder / "ae.safetensors", _FLUX_VAE_KEYS)
    t5 = _header_file(tmp_path / "text_encoder" / "t5xxl.safetensors", _T5_KEYS)
    runtime, data = _family_runtime(main_files=[main_vae, t5])
    runtime._FILE_FACTS_SEEN.clear()
    runtime._main_model_family()
    data.load(_engine(**tab), as_settings_ask=False)  # the pass loaded the tab's

    line = runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, _OWN)

    start = (
        f"[-] ADetailer: tab 1 uses checkpoint 'xl-model.safetensors' ({family}) "
        "but the main model is Flux, and the pass kept the main model's VAE / "
        "text encoder files (ae.safetensors, t5xxl.safetensors): the result can "
        "be broken or fail. "
    )
    if automatic_works:
        assert line == start + _LOADED_AUTOMATIC_ADVICE
    else:
        # The words of the skipped tab and of the failed load.
        assert line == start + f"Pick an {family} {_PICKED_VAE_ADVICE}"
        assert "with Automatic" not in line
    assert capsys.readouterr().err == line + "\n"
    assert line.isascii()
    assert str(tmp_path) not in line


def test_a_loaded_checkpoint_keeps_the_automatic_advice_when_no_main_vae_stays(tmp_path):
    # Only a VAE file of the main model that the pass kept counts: a text
    # encoder, a VAE the tab's pass does not keep, or a file whose header
    # cannot be read, does not bring the advice to pick a VAE file.
    main_vae = _header_file(tmp_path / "autoencoders" / "ae.safetensors", _FLUX_VAE_KEYS)
    t5 = _header_file(tmp_path / "text_encoder" / "t5xxl.safetensors", _T5_KEYS)
    for kept in ([t5], [t5, str(tmp_path / "VAE" / "missing.safetensors")]):
        runtime, data = _family_runtime(main_files=[main_vae, t5, kept[-1]])
        runtime._FILE_FACTS_SEEN.clear()
        runtime._main_model_family()
        data.load(_engine(**_SDXL), as_settings_ask=False)
        override = {**_OWN, "forge_additional_modules": kept}

        line = runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, override)

        assert "(SDXL) but the main model is Flux" in line
        assert line.endswith("the result can be broken or fail. " + _LOADED_AUTOMATIC_ADVICE)


_NONE_CHOICE = "\"None (use detailer checkpoint's own)\""


@pytest.mark.parametrize(
    ("kept", "names", "advice"),
    [
        # A text encoder in a folder of --text-encoder-dirs that is not named
        # text_encoder: "None" in the tab would leave it there.
        (
            ["clip/t5xxl.safetensors"], "t5xxl.safetensors",
            "No choice of the tab takes out t5xxl.safetensors, not in a folder "
            "named text_encoder: move it into a folder named text_encoder (such "
            "as models/text_encoder) and pick it again in the WebUI's 'VAE / "
            "Text Encoder' list. From there the tab's 'Use separate text "
            f"encoder' with {_NONE_CHOICE} takes it out.",
        ),
        # With a file whose header cannot be read, which could be a VAE too.
        (
            ["clip/t5xxl.safetensors", "more/other.gguf"],
            "t5xxl.safetensors, other.gguf",
            "No choice of the tab takes out t5xxl.safetensors, other.gguf, not "
            "in a folder named text_encoder or VAE: move them into a folder "
            "named text_encoder (such as models/text_encoder; a VAE file into "
            "models/VAE) and pick them again in the WebUI's 'VAE / Text "
            "Encoder' list. From there the tab's 'Use separate text encoder' "
            f"with {_NONE_CHOICE} takes them out (a VAE file: Use separate VAE "
            "with Automatic or a file).",
        ),
        # Beside files that the tab's choices do take out: both are said.
        (
            ["text_encoder/clip_l.safetensors", "clip/t5xxl.safetensors"],
            "clip_l.safetensors, t5xxl.safetensors",
            _LOADED_AUTOMATIC_ADVICE + " No choice of the tab takes out "
            "t5xxl.safetensors, not in a folder named text_encoder: move it "
            "into a folder named text_encoder (such as models/text_encoder) and "
            "pick it again in the WebUI's 'VAE / Text Encoder' list. From there "
            f"the tab's 'Use separate text encoder' with {_NONE_CHOICE} takes "
            "it out.",
        ),
    ],
    ids=["text-encoder", "unread-file", "beside-one-in-its-folder"],
)
def test_a_loaded_checkpoint_is_told_to_move_a_file_no_choice_of_the_tab_takes_out(
    tmp_path, capsys, kept, names, advice
):
    # The line said "None" and Automatic for a main model's file that neither
    # takes out (the tab tells the files by their folder alone): followed,
    # the advice changed nothing and the same line came at every generation.
    kept = [
        _header_file(tmp_path / name, _T5_KEYS) if name.endswith(".safetensors")
        else str(tmp_path / name)
        for name in kept
    ]
    runtime, data = _family_runtime(main_files=kept)
    runtime._FILE_FACTS_SEEN.clear()
    runtime._main_model_family()
    data.load(_engine(**_SDXL), as_settings_ask=False)

    line = runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, _OWN)

    assert line == (
        "[-] ADetailer: tab 1 uses checkpoint 'xl-model.safetensors' (SDXL) but "
        "the main model is Flux, and the pass kept the main model's VAE / text "
        f"encoder files ({names}): the result can be broken or fail. {advice}"
    )
    assert capsys.readouterr().err == line + "\n"
    assert line.isascii()
    assert "\n" not in line
    assert str(tmp_path) not in line


def test_a_loaded_checkpoint_of_a_family_without_a_vae_inside_is_told_its_family(tmp_path):
    # The other way round: main model SDXL with its own VAE file outside a
    # VAE folder, the tab a Flux checkpoint. No "4 latent channels" there.
    main_vae = _header_file(tmp_path / "autoencoders" / "xl_vae.safetensors", _SDXL_VAE_KEYS)
    runtime, data = _family_runtime(main=_SDXL, main_files=[main_vae])
    runtime._FILE_FACTS_SEEN.clear()
    runtime._main_model_family()
    data.load(_engine(**_FLUX), as_settings_ask=False)

    line = runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, _OWN)

    assert line == (
        "[-] ADetailer: tab 1 uses checkpoint 'xl-model.safetensors' (Flux) but "
        "the main model is SDXL, and the pass kept the main model's VAE / text "
        "encoder files (xl_vae.safetensors): the result can be broken or fail. "
        "Pick a VAE file of the checkpoint's family in the tab's 'Use separate "
        "VAE' (Automatic would keep the main model's file, which is not in a "
        "folder named VAE), and set 'Use separate text encoder' to \"None (use "
        "detailer checkpoint's own)\"."
    )


def test_a_failed_load_keeps_the_automatic_advice_when_no_main_vae_stays(tmp_path):
    # Only a VAE file of the main model that the pass kept counts: a text
    # encoder, or a VAE the tab's pass does not keep, does not change the
    # advice.
    main_vae = _header_file(tmp_path / "autoencoders" / "ae.safetensors", _FLUX_VAE_KEYS)
    t5 = _header_file(tmp_path / "text_encoder" / "t5xxl.safetensors", _T5_KEYS)
    runtime, data = _family_runtime(main_files=[main_vae, t5])
    runtime._FILE_FACTS_SEEN.clear()
    runtime.modules.sd_models.checkpoint_aliases = {
        "xl-model.safetensors": SimpleNamespace(
            filename=_header_file(tmp_path / "xl.safetensors", _SDXL_KEYS)
        ),
    }
    runtime._main_model_family()
    _failed_load(data)
    override = {**_OWN, "forge_additional_modules": [t5]}

    line = runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, override)

    assert "text encoder files (t5xxl.safetensors). If the checkpoint" in line
    assert line.endswith("family, give the tab its own: " + _AUTOMATIC_ADVICE)


def test_the_flux_advice_of_a_failed_load_is_the_one_of_the_skipped_tab(tmp_path):
    vae = _header_file(tmp_path / "VAE" / "sdxl_vae.safetensors", _SDXL_VAE_KEYS)
    tab = _header_file(tmp_path / "flux.safetensors", _FLUX_KEYS)
    runtime, _data, _files = _skip_runtime(
        tmp_path, main=_SDXL, main_files=[vae], tab_file=tab
    )

    skipped = runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, _OWN)

    assert skipped.endswith("would fail with it. " + _FLUX_VAE_ADVICE)


def test_no_model_left_on_a_webui_without_forge_loading_gives_no_warning(capsys):
    # AUTOMATIC1111 / reForge: no Forge loading parameters, nothing is said.
    host = {
        "modules": SimpleNamespace(sd_models=SimpleNamespace(model_data=SimpleNamespace(sd_model=None))),
        "shared": SimpleNamespace(opts=SimpleNamespace(forge_additional_modules=list(_MAIN_FILES))),
    }
    runtime, _data = _family_runtime(**host)

    assert runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, _OWN) == ""
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "case",
    [
        "main without files", "tab gives its own files",
        "tab without own checkpoint", "checkpoint dropped by the host",
    ],
)
def test_failed_load_gives_no_family_warning_when_it_does_not_apply(case, capsys):
    from adetailer.args import ADetailerArgs

    files = [] if case == "main without files" else _MAIN_FILES
    runtime, data = _family_runtime(main_files=files)
    runtime._main_model_family()
    _failed_load(data)
    args = _own_tab()
    override = dict(_OWN)
    if case == "tab gives its own files":
        override["forge_additional_modules"] = []
    if case == "tab without own checkpoint":
        args = ADetailerArgs(ad_model="face_yolov8n.pt")
        override = {}
    if case == "checkpoint dropped by the host":
        override = {}

    assert runtime._warn_other_family_modules(SimpleNamespace(), args, 0, override) == ""
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "case",
    [
        "same family", "main never seen", "tab of an unknown engine", "two new families",
        "main without files", "tab gives its own files", "tab without own checkpoint",
        "checkpoint dropped by the host",
    ],
)
def test_no_family_warning_when_it_does_not_apply_or_is_unsure(case, capsys):
    from adetailer.args import ADetailerArgs

    main = {"same family": _SDXL, "two new families": _ZIMAGE}.get(case, _FLUX)
    files = [] if case == "main without files" else _MAIN_FILES
    runtime, data = _family_runtime(main=main, main_files=files)
    if case != "main never seen":
        runtime._main_model_family()
    tab = {"two new families": _engine(**_FLUX)}.get(case, _engine(**_SDXL))
    if case == "tab of an unknown engine":
        tab = type("LatentDiffusion", (), {"__module__": "ldm.models.diffusion.ddpm"})()
    data.load(tab, as_settings_ask=False)
    args = _own_tab()
    override = dict(_OWN)
    if case == "tab gives its own files":
        override["forge_additional_modules"] = []
    if case == "tab without own checkpoint":
        args = ADetailerArgs(ad_model="face_yolov8n.pt")
        override = {}
    if case == "checkpoint dropped by the host":
        override = {}

    assert runtime._warn_other_family_modules(SimpleNamespace(), args, 0, override) == ""
    assert "uses checkpoint" not in capsys.readouterr().err


def test_main_family_learnt_before_is_used_after_another_tabs_pass():
    # Tab 1's pass left its own model loaded: the main family is the one learnt
    # while the main model was loaded, not the model loaded now.
    runtime, data = _family_runtime()
    runtime._main_model_family()
    data.load(_engine(**_ZIMAGE), as_settings_ask=False)

    assert runtime._main_model_family() == "flux"


@pytest.mark.parametrize("main_loaded", [True, False], ids=["main loaded", "other loaded"])
def test_main_family_is_learnt_when_the_generation_starts(capsys, main_loaded):
    # Forge Neo with a Hires checkpoint: the detailer passes run after the
    # hires pass, with the hires model loaded and the loading parameters back
    # on the main one. The hook the WebUI runs right after loading the main
    # model learns its family; only when that model is the one the settings
    # ask for (not after the hires fix quick button, which loads nothing).
    data = _ForgeModels(_engine(**_FLUX))
    if not main_loaded:
        data.load(_engine(**_ZIMAGE), as_settings_ask=False)
    runtime = _load_script(
        methods={"process", "set_skip_img2img"},
        opts=SimpleNamespace(data={}),
        is_img2img_inpaint=lambda _p: False,
        SkipImg2ImgOrig=SimpleNamespace,
        modules=SimpleNamespace(sd_models=SimpleNamespace(model_data=data)),
        shared=SimpleNamespace(
            opts=SimpleNamespace(forge_additional_modules=list(_MAIN_FILES))
        ),
    )
    runtime._MAIN_FAMILY_SEEN.clear()
    script = runtime.AfterDetailerScript()
    script.is_ad_enabled = lambda *_args: True
    script.get_args = lambda *_args: []
    script.extra_params = lambda _args: {}

    script.process(SimpleNamespace(extra_generation_params={}), True, False, {})
    data.load(_engine(**_ZIMAGE), as_settings_ask=False)  # the hires pass
    data.load(_engine(**_SDXL), as_settings_ask=False)  # the tab's own checkpoint
    line = runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, _OWN)

    if main_loaded:
        assert "(SDXL) but the main model is Flux" in line
        assert capsys.readouterr().err.count("uses checkpoint") == 1
    else:
        assert line == ""
        assert runtime._MAIN_FAMILY_SEEN == {}


@pytest.mark.parametrize(
    "host",
    [
        # AUTOMATIC1111: model_data without Forge's loading parameters.
        {"modules": SimpleNamespace(sd_models=SimpleNamespace(model_data=SimpleNamespace(
            sd_model=type("LatentDiffusion", (), {"__module__": "ldm.models.diffusion.ddpm"})()
        ))), "shared": SimpleNamespace(opts=SimpleNamespace())},
        # A WebUI without any of it.
        {"modules": SimpleNamespace(), "shared": SimpleNamespace()},
    ],
    ids=["a1111", "bare"],
)
def test_family_warning_never_fails_on_other_webuis(host, capsys):
    runtime, _data = _family_runtime(**host)

    assert runtime._main_model_family() is None
    assert runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, _OWN) == ""
    assert capsys.readouterr().err == ""


def test_pass_warns_once_for_a_tab_with_several_regions(capsys):
    # The pass of each region checks after the host ran it: the console line
    # comes once for the tab, not once per region.
    data = _ForgeModels(_engine(**_FLUX))
    calls = []

    def process_images(p2):
        calls.append(p2)
        data.load(_engine(**_SDXL), as_settings_ask=False)  # the host loads the tab's
        return SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")], infotexts=[""])

    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    before = Image.new("RGB", (8, 8), "white")
    pred = SimpleNamespace(preview=before)
    runtime = _load_runtime(
        state=state, shared=SimpleNamespace(
            state=state, opts=SimpleNamespace(forge_additional_modules=list(_MAIN_FILES))
        ),
        modules=SimpleNamespace(sd_models=SimpleNamespace(model_data=data)),
        re=re, time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda image, _mode: image,
        process_images=process_images,
        NansException=type("NansException", (Exception,), {}),
    )
    runtime._MAIN_FAMILY_SEEN.clear()
    script = runtime.AfterDetailerScript()
    pp = SimpleNamespace(image=before)
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[pp.image], prompt="face", close=lambda: None,
        override_settings=dict(_OWN),
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [before] * 3
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    class Args(SimpleNamespace):
        def copy(self, update):
            return Args(**{**vars(self), **update})

    args = Args(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
        ad_use_checkpoint=True, ad_checkpoint="xl-model.safetensors",
    )

    script._postprocess_image_inner(SimpleNamespace(extra_generation_params={}), pp, args)

    assert len(calls) == 3
    assert capsys.readouterr().err.count("uses checkpoint 'xl-model.safetensors'") == 1
    assert "(SDXL) but the main model is Flux" in script._ad_family_note


@pytest.mark.parametrize("left", ["placeholder", "none"])
def test_pass_whose_checkpoint_does_not_load_warns_once_for_the_tab(left, capsys):
    # The real pass, with the host failing to load the tab's checkpoint for
    # each region: the warning is given after the failure too, once for the
    # tab, on Forge Neo (placeholder left) and on Forge (no model left).
    data = _ForgeModels(_engine(**_FLUX))
    calls = []

    def process_images(p2):
        calls.append(p2)
        if left == "placeholder":
            _failed_load(data)
        else:
            data.sd_model = None
        msg = "Error(s) in loading state_dict for IntegratedAutoencoderKL"
        raise RuntimeError(msg)

    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    before = Image.new("RGB", (8, 8), "white")
    pred = SimpleNamespace(preview=before)
    runtime = _load_runtime(
        state=state, shared=SimpleNamespace(
            state=state, opts=SimpleNamespace(forge_additional_modules=list(_MAIN_FILES))
        ),
        modules=SimpleNamespace(sd_models=SimpleNamespace(model_data=data)),
        re=re, time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda image, _mode: image,
        process_images=process_images,
        NansException=type("NansException", (Exception,), {}),
    )
    runtime._MAIN_FAMILY_SEEN.clear()
    script = runtime.AfterDetailerScript()
    pp = SimpleNamespace(image=before)
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[pp.image], prompt="face", close=lambda: None,
        override_settings=dict(_OWN), denoising_strength=0.4, width=8, height=8,
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [before] * 3
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    class Args(SimpleNamespace):
        def copy(self, update):
            return Args(**{**vars(self), **update})

    args = Args(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
        ad_use_checkpoint=True, ad_checkpoint="xl-model.safetensors",
    )

    script._postprocess_image_inner(SimpleNamespace(extra_generation_params={}), pp, args)

    assert len(calls) == 3
    err = capsys.readouterr().err
    assert err.count("could not be loaded while the pass kept") == 1
    assert "tab 1's checkpoint 'xl-model.safetensors'" in script._ad_family_note


@pytest.mark.parametrize("outcome", ["detailed", "error"])
def test_standalone_run_answer_repeats_the_family_warning(tmp_path, outcome):
    # "Run ADetailer on an image" answers in the page: the warning is there too.
    script = _standalone_runtime(tmp_path).AfterDetailerScript()

    def inner(_p, _pp, _args, n=0):
        script._ad_family_note = "[-] ADetailer: tab 1 uses checkpoint ..."
        if outcome == "error":
            script._ad_error_regions = 1
            return False
        return True

    script._postprocess_image_inner = inner

    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )

    assert "another model family than the main model" in status
    assert ("failed" in status) is (outcome == "error")
    # A tab's checkpoint that did not load: the answer says that instead.
    script._postprocess_image_inner = lambda *_args, **_kwargs: (
        setattr(script, "_ad_family_note", "[-] ADetailer: tab 1's checkpoint 'x' could not be loaded while ..."),
        setattr(script, "_ad_error_regions", 1),
        False,
    )[-1]
    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )
    assert "run failed" in status
    assert "could not be loaded while the pass kept the main model's" in status
    assert "another model family than the main model" not in status
    # The next run, without the warning, does not repeat it.
    script._postprocess_image_inner = lambda *_args, **_kwargs: True
    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )
    assert status == "✅ ADetailer pass complete."


# Forge / Forge Neo: a tab whose own checkpoint cannot be loaded with the main
# model's VAE file is skipped before its pass (found live on Forge Neo: main
# model Flux, a tab with an SDXL checkpoint that kept Flux's files; the failed
# load left the WebUI without a model and the whole generation was lost).


def _header_file(path, shapes, raw=None):
    """A .safetensors file that is only its header (8 bytes little-endian with
    the length, then JSON with the tensor names and shapes): no model."""
    import json

    if raw is None:
        raw = json.dumps({
            "__metadata__": {"format": "pt"},
            **{
                name: {"dtype": "F16", "shape": list(shape), "data_offsets": [0, 0]}
                for name, shape in shapes.items()
            },
        }).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw)
    return str(path)


_UNET = "model.diffusion_model."
_CROSS = _UNET + "input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight"
_SDXL_KEYS = {
    _UNET + "input_blocks.0.0.weight": (320, 4, 3, 3),
    _UNET + "input_blocks.4.1.proj_in.weight": (640, 640),
    _CROSS: (640, 2048),
    _UNET + "label_emb.0.0.weight": (1280, 2816),
    _UNET + "out.2.weight": (4, 320, 3, 3),
    "first_stage_model.decoder.conv_in.weight": (512, 4, 3, 3),
}
_SD15_KEYS = {
    _UNET + "input_blocks.0.0.weight": (320, 4, 3, 3),
    _UNET + "input_blocks.4.1.proj_in.weight": (640, 640, 1, 1),
    _CROSS: (640, 768),
    _UNET + "out.2.weight": (4, 320, 3, 3),
    "first_stage_model.decoder.conv_in.weight": (512, 4, 3, 3),
}
# A transformer-only file, as Flux checkpoints often are: bare names.
_FLUX_KEYS = {
    "double_blocks.0.img_attn.norm.key_norm.scale": (128,),
    "img_in.weight": (3072, 64),
    "guidance_in.in_layer.weight": (3072, 256),
}
_FLUX_VAE_KEYS = {
    "decoder.conv_in.weight": (512, 16, 3, 3),
    "encoder.conv_in.weight": (128, 3, 3, 3),
}
_SDXL_VAE_KEYS = {
    "decoder.conv_in.weight": (512, 4, 3, 3),
    "encoder.conv_in.weight": (128, 3, 3, 3),
}
# A VAE taken out of a checkpoint with its prefix ("VAE format 0").
_PREFIXED_VAE_KEYS = {
    "first_stage_model.decoder.conv_in.weight": (512, 4, 3, 3),
    "first_stage_model.encoder.conv_in.weight": (128, 3, 3, 3),
}
_T5_KEYS = {
    "encoder.block.0.layer.0.SelfAttention.k.weight": (4096, 4096),
    "shared.weight": (32128, 4096),
}
_SD2_KEYS = {**_SD15_KEYS, _CROSS: (640, 1024)}


def _without(keys, name):
    return {key: shape for key, shape in keys.items() if key != name}


@pytest.mark.parametrize(
    ("keys", "facts"),
    [
        # A whole checkpoint holds its VAE with the "first_stage_model."
        # prefix: 0, as for any file with a VAE saved that way.
        (_SDXL_KEYS, ("sdxl", 0)),
        (_SD15_KEYS, ("sd1", 0)),
        (_FLUX_KEYS, ("flux", None)),
        ({_UNET + name: shape for name, shape in _FLUX_KEYS.items()}, ("flux", None)),
        # A bare SDXL UNet: the WebUI adds the prefix itself.
        ({k[len(_UNET):]: v for k, v in _SDXL_KEYS.items() if k.startswith(_UNET)},
         ("sdxl", None)),
        # Not surely one of them: an SDXL UNet with 32 output channels (another
        # engine, another VAE) or without the output layer, SD 2 (1024), the
        # SDXL refiner (1280, 384 channels), SD 1.5 keys with SDXL's class
        # embedding, Chroma, Flux.2.
        ({**_SDXL_KEYS, _UNET + "out.2.weight": (32, 320, 3, 3)}, (None, 0)),
        (_without(_SDXL_KEYS, _UNET + "out.2.weight"), (None, 0)),
        (_SD2_KEYS, (None, 0)),
        ({**_SDXL_KEYS, _UNET + "input_blocks.0.0.weight": (384, 4, 3, 3),
          _CROSS: (768, 1280)}, (None, 0)),
        ({**_SD15_KEYS, _UNET + "label_emb.0.0.weight": (1280, 2816)}, (None, 0)),
        # SDXL's cross-attention with something else that is not SDXL's: the
        # first layer's channels, the class embedding (none, another size),
        # a convolution where SDXL has a linear layer.
        ({**_SDXL_KEYS, _UNET + "input_blocks.0.0.weight": (384, 4, 3, 3)}, (None, 0)),
        (_without(_SDXL_KEYS, _UNET + "label_emb.0.0.weight"), (None, 0)),
        ({**_SDXL_KEYS, _UNET + "label_emb.0.0.weight": (1280, 2560)}, (None, 0)),
        ({**_SDXL_KEYS, _UNET + "input_blocks.4.1.proj_in.weight": (640, 640, 1, 1)},
         (None, 0)),
        ({**_FLUX_KEYS, "distilled_guidance_layer.norms.0.scale": (5120,)}, (None, None)),
        ({**_FLUX_KEYS, "double_stream_modulation_img.lin.weight": (1, 1)}, (None, None)),
        # Additional modules: a VAE gives its latent channels, a VAE of
        # another layout 0, a text encoder none.
        (_FLUX_VAE_KEYS, (None, 16)),
        (_SDXL_VAE_KEYS, (None, 4)),
        ({"decoder.middle.0.residual.0.gamma": (384,)}, (None, 0)),
        ({"decoder.conv_in.weight": (512, 16, 3, 3, 3)}, (None, 0)),
        # A VAE saved with a checkpoint's prefix, alone or beside bare names:
        # the WebUI lays it over the VAE of an SD 1.5 / SDXL checkpoint.
        (_PREFIXED_VAE_KEYS, (None, 0)),
        ({**_FLUX_VAE_KEYS, **_PREFIXED_VAE_KEYS}, (None, 0)),
        (_T5_KEYS, (None, None)),
    ],
)
def test_model_file_facts_come_from_the_header_alone(tmp_path, keys, facts):
    runtime, _data = _family_runtime()
    runtime._FILE_FACTS_SEEN.clear()
    # ".sft" is the same format; the suffix is read in any case.
    for name in ("model.safetensors", "model.SFT"):
        assert runtime._model_file_facts(_header_file(tmp_path / name, keys)) == facts


@pytest.mark.parametrize(
    "case",
    [
        "ckpt", "gguf", "missing", "empty", "too short", "length past the file",
        "not json", "json list", "no path",
    ],
)
def test_model_file_facts_are_unknown_for_a_file_that_cannot_be_read(tmp_path, case):
    import json

    runtime, _data = _family_runtime()
    runtime._FILE_FACTS_SEEN.clear()
    good = json.dumps({
        name: {"dtype": "F16", "shape": list(shape), "data_offsets": [0, 0]}
        for name, shape in _SDXL_KEYS.items()
    }).encode("utf-8")
    # The control: the same header in a .safetensors file is read.
    assert runtime._model_file_facts(
        _header_file(tmp_path / "good.safetensors", None, raw=good)
    ) == ("sdxl", 0)

    path = tmp_path / "model.safetensors"
    if case in ("ckpt", "gguf"):
        path = Path(_header_file(tmp_path / f"model.{case}", None, raw=good))
    elif case == "empty":
        path.write_bytes(b"")
    elif case == "too short":
        path.write_bytes(b"\x05\x00\x00")
    elif case == "length past the file":
        path.write_bytes((len(good) + 1).to_bytes(8, "little") + good)
    elif case == "not json":
        _header_file(path, None, raw=b"x" * len(good))
    elif case == "json list":
        _header_file(path, None, raw=b"[1, 2, 3]")
    target = None if case == "no path" else str(path)

    assert runtime._model_file_facts(target) is None
    assert runtime._model_file_facts(target) is None  # also from the memory


def test_model_file_facts_are_kept_by_path_modification_time_and_size(tmp_path):
    import os

    runtime, _data = _family_runtime()
    runtime._FILE_FACTS_SEEN.clear()
    path = tmp_path / "vae.safetensors"
    _header_file(path, {"decoder.conv_in.weight": (512, 16, 3, 3)})
    before = path.stat()
    assert runtime._model_file_facts(str(path)) == (None, 16)

    # Another header of the same size, with the old modification time: the
    # facts kept in memory answer, the file is not read again.
    _header_file(path, {"decoder.conv_in.weight": (512, 32, 3, 3)})
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    assert runtime._model_file_facts(str(path)) == (None, 16)
    assert len(runtime._FILE_FACTS_SEEN) == 1

    # A new modification time: read again.
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 5_000_000_000))
    assert runtime._model_file_facts(str(path)) == (None, 32)
    # A new size with the same modification time (the file was replaced by a
    # text encoder and its time put back): read again too.
    changed = path.stat()
    _header_file(path, _T5_KEYS)
    os.utime(path, ns=(changed.st_atime_ns, changed.st_mtime_ns))
    assert path.stat().st_size != changed.st_size
    assert runtime._model_file_facts(str(path)) == (None, None)
    # The memory does not grow without end.
    for k in range(70):
        runtime._model_file_facts(_header_file(tmp_path / f"m{k}.safetensors", _T5_KEYS))
    assert len(runtime._FILE_FACTS_SEEN) <= 64


def _skip_files(tmp_path):
    """The model files of the case found live, as headers only."""
    return SimpleNamespace(
        sdxl=_header_file(tmp_path / "Stable-diffusion" / "xl-model.safetensors", _SDXL_KEYS),
        flux_vae=_header_file(tmp_path / "VAE" / "ae.safetensors", _FLUX_VAE_KEYS),
        sdxl_vae=_header_file(tmp_path / "VAE" / "sdxl_vae.safetensors", _SDXL_VAE_KEYS),
        t5=_header_file(tmp_path / "text_encoder" / "t5xxl.safetensors", _T5_KEYS),
    )


def _skip_runtime(tmp_path, main=_FLUX, main_files=None, tab_file=None):
    """Forge / Forge Neo with the main model loaded and its files selected,
    and a tab whose own checkpoint 'xl-model.safetensors' is ``tab_file``."""
    files = _skip_files(tmp_path)
    if main_files is None:
        main_files = [files.flux_vae, files.t5]
    runtime, data = _family_runtime(main=main, main_files=main_files)
    runtime._FILE_FACTS_SEEN.clear()
    runtime.modules.sd_models.checkpoint_aliases = {
        "xl-model.safetensors": SimpleNamespace(filename=tab_file or files.sdxl),
    }
    runtime._main_model_family()  # the generation started: the main model is loaded
    return runtime, data, files


def test_tab_checkpoint_that_cannot_load_with_the_main_vae_is_skipped(tmp_path, capsys):
    runtime, _data, _files = _skip_runtime(tmp_path)
    p = SimpleNamespace()

    # Three pictures of one generation, then another tab, another generation.
    lines = [runtime._unloadable_tab_checkpoint(p, _own_tab(), 0, _OWN) for _ in range(3)]
    second_tab = runtime._unloadable_tab_checkpoint(p, _own_tab(), 1, _OWN)
    next_generation = runtime._unloadable_tab_checkpoint(
        SimpleNamespace(), _own_tab(), 0, _OWN
    )

    # Every picture is skipped; the console says it once per generation and tab.
    assert lines[0] and lines[1:] == [lines[0]] * 2
    assert second_tab and next_generation
    err = capsys.readouterr().err
    assert err.count("[-] ADetailer: tab 1 skipped:") == 2
    assert err.count("[-] ADetailer: tab 2 skipped:") == 1
    assert "its checkpoint 'xl-model.safetensors' (SDXL) cannot be loaded" in lines[0]
    assert "with the main model's (Flux) VAE file (ae.safetensors)" in lines[0]
    assert "'Use separate VAE' with Automatic" in lines[0]
    assert "'Use separate text encoder' with \"None (use detailer checkpoint's own)\"" in lines[0]
    assert str(tmp_path) not in err  # file names only, never their folders
    assert err.isascii()
    assert "\n" not in lines[0]


@pytest.mark.parametrize(
    ("main", "main_vae", "tab_keys", "names"),
    [
        (_FLUX, _FLUX_VAE_KEYS, _SD15_KEYS,
         "(SD 1.5) cannot be loaded with the main model's (Flux)"),
        (_ZIMAGE, _FLUX_VAE_KEYS, _SDXL_KEYS,
         "(SDXL) cannot be loaded with the main model's (Z-Image)"),
        # The other way round: a Flux tab that would keep an SDXL VAE file.
        (_SDXL, _SDXL_VAE_KEYS, _FLUX_KEYS,
         "(Flux) cannot be loaded with the main model's (SDXL)"),
    ],
)
def test_other_sure_combinations_are_skipped_too(tmp_path, main, main_vae, tab_keys, names):
    vae = _header_file(tmp_path / "VAE" / "main-vae.safetensors", main_vae)
    tab = _header_file(tmp_path / "tab.safetensors", tab_keys)
    t5 = _header_file(tmp_path / "text_encoder" / "t5xxl.safetensors", _T5_KEYS)
    runtime, _data, _files = _skip_runtime(
        tmp_path, main=main, main_files=[vae, t5], tab_file=tab
    )

    line = runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, _OWN)

    assert names in line
    assert "VAE file (main-vae.safetensors)" in line
    # The remedy named is the one of the tab's family. For a Flux checkpoint
    # it is a Flux VAE file, never Automatic or "None": a file that is the
    # transformer alone would be left without a VAE and without text
    # encoders, the tab would not be skipped any more and its load would fail.
    automatic = "'Use separate VAE' with Automatic and 'Use separate text encoder' with"
    flux_vae = (
        "Pick a Flux VAE file (16 latent channels, such as ae.safetensors) in "
        "the tab's 'Use separate VAE'. A checkpoint file without text encoders "
        "inside also needs its family's, and a tab can pick only one file: use "
        "a checkpoint that holds them."
    )
    if tab_keys is _FLUX_KEYS:
        assert line.endswith("would fail with it. " + flux_vae)
        assert "Automatic" not in line
        assert "None (use detailer" not in line
    else:
        assert automatic in line
        assert "Pick a " not in line
    assert line.isascii()
    assert "\n" not in line
    # "Run ADetailer on an image" says the same remedy in its answer.
    status = runtime._family_status_note(SimpleNamespace(_ad_family_note=line))
    assert status.startswith(
        " ⚠️ The tab was skipped: its checkpoint cannot be loaded with "
        "the main model's VAE file, which the pass would keep. "
    )
    if tab_keys is _FLUX_KEYS:
        assert status.endswith(
            "Pick a VAE file of the checkpoint's family in the tab's Use "
            "separate VAE (see console)."
        )
        assert "Automatic" not in status
    else:
        assert status.endswith(
            "Give the tab its own: Use separate VAE with Automatic (see console)."
        )


@pytest.mark.parametrize(
    ("folder", "automatic_works"),
    [
        ("VAE", True), ("vae", True), ("VAE/flux", True),
        # A folder of --vae-dirs, or a VAE file kept beside the checkpoints.
        ("autoencoders", False), ("Stable-diffusion", False),
    ],
)
def test_the_remedy_of_a_skipped_tab_can_be_followed_wherever_the_main_vae_is(
    tmp_path, monkeypatch, folder, automatic_works
):
    # "Automatic" in the tab takes out the main model's VAE only when the
    # file is in a folder named VAE (_forge_wanted_modules): with the file
    # anywhere else the tab stayed skipped, and its line still said Automatic.
    files = _skip_files(tmp_path)
    main_vae = _header_file(tmp_path / folder / "main-ae.safetensors", _FLUX_VAE_KEYS)
    runtime, _data, _files = _skip_runtime(tmp_path, main_files=[main_vae, files.t5])
    forge = ModuleType("modules_forge")
    forge.main_entry = ModuleType("modules_forge.main_entry")
    forge.main_entry.module_list = {
        "main-ae.safetensors": main_vae, "sdxl_vae.safetensors": files.sdxl_vae,
        "t5xxl.safetensors": files.t5,
    }
    monkeypatch.setitem(sys.modules, "modules_forge", forge)
    monkeypatch.setitem(sys.modules, "modules_forge.main_entry", forge.main_entry)
    wanted_modules = _load_runtime(shared=runtime.shared)._forge_wanted_modules

    def skipped(**choices):
        # The files the tab's pass really asks for with these choices.
        tab = _own_tab(**choices)
        wanted = wanted_modules(tab)
        override = dict(_OWN) if wanted is None else {**_OWN, "forge_additional_modules": wanted}
        return runtime._unloadable_tab_checkpoint(SimpleNamespace(), tab, 0, override)

    none = {"ad_use_text_encoder": True, "ad_text_encoder": "None (use detailer checkpoint's own)"}
    line = skipped()

    assert "tab 1 skipped: its checkpoint 'xl-model.safetensors' (SDXL)" in line
    assert bool(skipped(ad_use_vae=True, ad_vae="Automatic", **none)) is not automatic_works
    assert skipped(ad_use_vae=True, ad_vae="sdxl_vae.safetensors", **none) == ""
    # The line names a remedy that ends the skip.
    automatic = (
        "Give the tab its own: 'Use separate VAE' with Automatic and 'Use separate "
        "text encoder' with \"None (use detailer checkpoint's own)\"."
    )
    # With the main model's VAE file outside a folder named VAE, a VAE file
    # picked in the tab ends the skip (above) while that file stays, and Forge
    # Neo can read it after the tab's: the load would fail and the whole
    # generation with it. The line says first to move it, where Automatic
    # takes it out (the folders named VAE above).
    moved = (
        "First move the main model's VAE file into a folder named VAE (such as "
        "models/VAE) and pick it again in the WebUI's 'VAE / Text Encoder' list: "
        "no choice of the tab takes out a file that is not in a folder named VAE, "
        "and the WebUI can read it after the tab's. Then g" + automatic[1:]
    )
    assert line.endswith("would fail with it. " + (automatic if automatic_works else moved))
    assert line.isascii()
    assert str(tmp_path) not in line
    # "Run ADetailer on an image" says the same remedy in its answer.
    status = runtime._family_status_note(SimpleNamespace(_ad_family_note=line))
    assert status.endswith(
        "Give the tab its own: Use separate VAE with Automatic (see console)."
        if automatic_works
        else "First move them into the folder the console names and pick them "
        "again (see console)."
    )


def _loaded_tab_lines(tmp_path, monkeypatch, own_vae_keys=_SDXL_VAE_KEYS):
    """Main model Flux with its VAE in a folder not named VAE, a tab with an
    SDXL checkpoint that loaded: the line of _warn_other_family_modules for
    the files the tab's pass really asks for with the given choices."""
    files = _skip_files(tmp_path)
    main_vae = _header_file(tmp_path / "autoencoders" / "main-ae.safetensors", _FLUX_VAE_KEYS)
    own_vae = _header_file(tmp_path / "VAE" / "own_vae.safetensors", own_vae_keys)
    runtime, data, _files = _skip_runtime(tmp_path, main_files=[main_vae, files.t5])
    forge = ModuleType("modules_forge")
    forge.main_entry = ModuleType("modules_forge.main_entry")
    forge.main_entry.module_list = {
        "main-ae.safetensors": main_vae, "own_vae.safetensors": own_vae,
        "t5xxl.safetensors": files.t5,
    }
    monkeypatch.setitem(sys.modules, "modules_forge", forge)
    monkeypatch.setitem(sys.modules, "modules_forge.main_entry", forge.main_entry)
    wanted_modules = _load_runtime(shared=runtime.shared)._forge_wanted_modules
    data.load(_engine(**_SDXL), as_settings_ask=False)  # the pass loaded the tab's

    def warned(**choices):
        tab = _own_tab(**choices)
        wanted = wanted_modules(tab)
        override = dict(_OWN) if wanted is None else {**_OWN, "forge_additional_modules": wanted}
        return runtime._warn_other_family_modules(SimpleNamespace(), tab, 0, override)

    return warned


_NONE_ENCODER = {
    "ad_use_text_encoder": True, "ad_text_encoder": "None (use detailer checkpoint's own)",
}
_OWN_VAE = {"ad_use_vae": True, "ad_vae": "own_vae.safetensors"}


def test_the_advice_of_a_loaded_checkpoint_can_be_followed(tmp_path, monkeypatch, capsys):
    # The line told to pick an SDXL VAE file in the tab and "None" for the
    # text encoder; with exactly that done the main model's VAE file is still
    # in the list (Automatic and a picked file take out only a folder named
    # VAE), and the same line with the same advice came at every generation.
    warned = _loaded_tab_lines(tmp_path, monkeypatch)
    advice = f"Pick an SDXL {_PICKED_VAE_ADVICE}"

    assert warned().endswith("the result can be broken or fail. " + advice)
    capsys.readouterr()
    assert warned(**_OWN_VAE, **_NONE_ENCODER) == ""
    assert capsys.readouterr().err == ""


def test_a_loaded_checkpoint_with_its_own_vae_is_told_only_the_text_encoder(
    tmp_path, monkeypatch, capsys
):
    # Half of the advice followed: the VAE picked, the text encoder still the
    # main model's. The line names that file alone, and does not say to pick
    # a VAE again, nor Automatic (which would bring back the main model's).
    warned = _loaded_tab_lines(tmp_path, monkeypatch)

    line = warned(**_OWN_VAE)

    assert line == (
        "[-] ADetailer: tab 1 uses checkpoint 'xl-model.safetensors' (SDXL) but "
        "the main model is Flux, and the pass kept the main model's VAE / text "
        "encoder files (t5xxl.safetensors): the result can be broken or fail. "
        "Set the tab's 'Use separate text encoder' to \"None (use detailer "
        "checkpoint's own)\"; its 'Use separate VAE' already has a VAE file of "
        "the checkpoint's family."
    )
    assert capsys.readouterr().err == line + "\n"
    assert line.isascii()
    assert str(tmp_path) not in line


@pytest.mark.parametrize(
    "own_vae_keys",
    [
        _FLUX_VAE_KEYS,  # a VAE of another family: 16 latent channels
        _PREFIXED_VAE_KEYS,  # a layout whose channels are not read
        _T5_KEYS,  # not a VAE at all
    ],
)
def test_a_loaded_checkpoint_with_a_vae_that_does_not_fit_keeps_its_line(
    tmp_path, monkeypatch, own_vae_keys
):
    # Only a VAE file with the latent channels of the family that loaded
    # takes the place of the main model's: any other choice changes nothing.
    warned = _loaded_tab_lines(tmp_path, monkeypatch, own_vae_keys)

    line = warned(**_OWN_VAE, **_NONE_ENCODER)

    assert "text encoder files (main-ae.safetensors): the result can be" in line
    assert line.endswith(f"Pick an SDXL {_PICKED_VAE_ADVICE}")


def test_a_main_vae_read_after_the_tabs_own_keeps_the_line(tmp_path):
    # The file read last is the one the checkpoint is left with.
    files = _skip_files(tmp_path)
    main_vae = _header_file(tmp_path / "autoencoders" / "main-ae.safetensors", _FLUX_VAE_KEYS)
    runtime, data, _files = _skip_runtime(tmp_path, main_files=[main_vae, files.t5])
    data.load(_engine(**_SDXL), as_settings_ask=False)
    unread = str(tmp_path / "autoencoders" / "other.gguf")

    # A file that cannot be read could be a VAE too.
    for modules in ([files.sdxl_vae, main_vae], [main_vae, files.sdxl_vae, unread]):
        override = {**_OWN, "forge_additional_modules": modules}
        line = runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, override)
        assert "text encoder files (main-ae.safetensors): the result can be" in line
        assert line.endswith(f"Pick an SDXL {_PICKED_VAE_ADVICE}")
    # The same files with the tab's own read last: nothing is left to say.
    override = {**_OWN, "forge_additional_modules": [main_vae, files.sdxl_vae]}
    assert runtime._warn_other_family_modules(SimpleNamespace(), _own_tab(), 0, override) == ""


_SD15 = {"family": "sd15", "is_sd1": True, "is_sdxl": False}


def _tab_lines(
    tmp_path, monkeypatch, *, main, main_vae_keys, main_vae_folder,
    encoder_folder="text_encoder", own_vae_keys=_SDXL_VAE_KEYS, tab_keys=_SDXL_KEYS,
    loaded=_SDXL,
):
    """A main model with a VAE file and a text encoder in the given folders,
    and a tab with its own checkpoint: the line of _warn_other_family_modules
    for the files the tab's pass really asks for with the given choices, and
    those files. ``loaded`` None: the tab's checkpoint did not load."""
    main_vae = _header_file(tmp_path / main_vae_folder / "main-ae.safetensors", main_vae_keys)
    own_vae = _header_file(tmp_path / "VAE" / "own_vae.safetensors", own_vae_keys)
    encoder = _header_file(tmp_path / encoder_folder / "t5xxl.safetensors", _T5_KEYS)
    tab_file = _header_file(tmp_path / "Stable-diffusion" / "tab.safetensors", tab_keys)
    runtime, data, _files = _skip_runtime(
        tmp_path, main=main, main_files=[main_vae, encoder], tab_file=tab_file
    )
    forge = ModuleType("modules_forge")
    forge.main_entry = ModuleType("modules_forge.main_entry")
    forge.main_entry.module_list = {
        "main-ae.safetensors": main_vae, "own_vae.safetensors": own_vae,
        "t5xxl.safetensors": encoder,
    }
    monkeypatch.setitem(sys.modules, "modules_forge", forge)
    monkeypatch.setitem(sys.modules, "modules_forge.main_entry", forge.main_entry)
    wanted_modules = _load_runtime(shared=runtime.shared)._forge_wanted_modules
    if loaded is None:
        _failed_load(data)
    else:
        data.load(_engine(**loaded), as_settings_ask=False)  # the pass loaded the tab's

    def warned(*, order=None, **choices):
        tab = _own_tab(**choices)
        wanted = wanted_modules(tab)
        if order is not None:
            wanted = order(wanted)
        override = dict(_OWN) if wanted is None else {**_OWN, "forge_additional_modules": wanted}
        before = repr((override, runtime.shared.opts.forge_additional_modules,
                       data.forge_loading_parameters, data.forge_hash))
        line = runtime._warn_other_family_modules(SimpleNamespace(), tab, 0, override)
        # The function only reads: the pass's files, the settings and the
        # loading parameters are as they were, and so is the model.
        assert before == repr((override, runtime.shared.opts.forge_additional_modules,
                               data.forge_loading_parameters, data.forge_hash))
        return line, wanted

    return warned


_MOVE_VAE_ADVICE = (
    "The tab's 'Use separate VAE' already has a VAE file of the checkpoint's "
    "family, but no choice of the tab takes out the main model's VAE file "
    "(main-ae.safetensors), not in a folder named VAE, and the WebUI can read it "
    "after the tab's. Move it into a folder named VAE (such as models/VAE) and "
    "pick it again in the WebUI's 'VAE / Text Encoder' list: the tab's file "
    "then takes its place."
)


@pytest.mark.parametrize(
    "main_vae_keys",
    [
        _SDXL_VAE_KEYS,  # 4 latent channels, as the VAE of SD 1.5 has
        _PREFIXED_VAE_KEYS,  # a layout whose channels are not read
    ],
    ids=["same-channels", "prefixed"],
)
def test_a_main_vae_the_checkpoint_loads_with_keeps_the_line_in_any_order(
    tmp_path, monkeypatch, capsys, main_vae_keys
):
    # Main model SD 1.5 with its VAE in a folder not named VAE, a tab with an
    # SDXL checkpoint, an SDXL VAE file picked and "None" for the text
    # encoder. Forge Neo sorts the files by path before it reads them, so the
    # last of the list is not the last one read: here the main model's VAE
    # is, the checkpoint loads with it (4 latent channels both) and the
    # picture comes out broken. The line was silent.
    warned = _tab_lines(
        tmp_path, monkeypatch, main=_SD15, main_vae_keys=main_vae_keys,
        main_vae_folder="autoencoders",
    )

    line, wanted = warned(**_OWN_VAE, **_NONE_ENCODER)

    assert [Path(m).name for m in wanted] == ["main-ae.safetensors", "own_vae.safetensors"]
    assert [Path(m).name for m in sorted(wanted)] == ["own_vae.safetensors", "main-ae.safetensors"]
    assert line == (
        "[-] ADetailer: tab 1 uses checkpoint 'xl-model.safetensors' (SDXL) but "
        "the main model is SD 1.5, and the pass kept the main model's VAE / text "
        "encoder files (main-ae.safetensors): the result can be broken or fail. "
        + _MOVE_VAE_ADVICE
    )
    assert capsys.readouterr().err == line + "\n"
    assert line.isascii()
    assert "\n" not in line
    assert str(tmp_path) not in line
    # The same in the order Forge Neo reads them.
    assert warned(order=sorted, **_OWN_VAE, **_NONE_ENCODER)[0] == line
    # With the main model's text encoder kept too: that file is named, and
    # "None", which takes it out, is still part of the advice.
    line, _wanted = warned(**_OWN_VAE)
    assert "files (main-ae.safetensors, t5xxl.safetensors): the result" in line
    assert line.endswith(
        _MOVE_VAE_ADVICE + " Also set the tab's 'Use separate text encoder' to "
        f"{_NONE_CHOICE}."
    )


def test_the_advice_to_move_the_main_vae_ends_the_line_once_followed(
    tmp_path, monkeypatch, capsys
):
    # The same main model with its VAE file moved into a folder named VAE:
    # the tab's own file takes it out of the list, and nothing is said.
    warned = _tab_lines(
        tmp_path, monkeypatch, main=_SD15, main_vae_keys=_SDXL_VAE_KEYS,
        main_vae_folder="VAE",
    )

    line, wanted = warned(**_OWN_VAE, **_NONE_ENCODER)

    assert [Path(m).name for m in wanted] == ["own_vae.safetensors"]
    assert line == ""
    assert capsys.readouterr().err == ""


def test_a_tab_without_its_own_vae_is_still_told_to_pick_one(tmp_path, monkeypatch):
    # Before any choice in the tab the advice is the one of c54fae6's line:
    # a VAE file in the tab. Only once that is done the file must be moved.
    warned = _tab_lines(
        tmp_path, monkeypatch, main=_SD15, main_vae_keys=_SDXL_VAE_KEYS,
        main_vae_folder="autoencoders",
    )

    line, _wanted = warned()

    assert line.endswith(f"Pick an SDXL {_PICKED_VAE_ADVICE}")


def test_an_encoder_that_none_cannot_take_out_is_not_told_none_again(
    tmp_path, monkeypatch, capsys
):
    # Main model Flux with a text encoder in a folder that is not named
    # text_encoder (ComfyUI's "clip"): "None" in the tab does not take it
    # out. With the VAE picked and "None" chosen the line still told to
    # choose "None", at every generation.
    warned = _tab_lines(
        tmp_path, monkeypatch, main=_FLUX, main_vae_keys=_FLUX_VAE_KEYS,
        main_vae_folder="VAE", encoder_folder="clip",
    )

    line, wanted = warned(**_OWN_VAE, **_NONE_ENCODER)

    assert [Path(m).name for m in wanted] == ["t5xxl.safetensors", "own_vae.safetensors"]
    assert line == (
        "[-] ADetailer: tab 1 uses checkpoint 'xl-model.safetensors' (SDXL) but "
        "the main model is Flux, and the pass kept the main model's VAE / text "
        "encoder files (t5xxl.safetensors): the result can be broken or fail. "
        "No choice of the tab takes out t5xxl.safetensors, not in a folder "
        "named text_encoder: move it into a folder named text_encoder (such as "
        "models/text_encoder) and pick it again in the WebUI's 'VAE / Text "
        "Encoder' list. From there the tab's 'Use separate text encoder' with "
        f"{_NONE_CHOICE} takes it out."
    )
    assert "Set the tab's 'Use separate text encoder'" not in line
    assert capsys.readouterr().err == line + "\n"
    assert line.isascii()
    assert str(tmp_path) not in line


_MOVE_ENCODER_ADVICE = (
    "No choice of the tab takes out t5xxl.safetensors, not in a folder named "
    "text_encoder: move it into a folder named text_encoder (such as "
    "models/text_encoder) and pick it again in the WebUI's 'VAE / Text "
    "Encoder' list. From there the tab's 'Use separate text encoder' with "
    f"{_NONE_CHOICE} takes it out."
)


@pytest.mark.parametrize(
    ("tab_keys", "ending"),
    [
        (_SDXL_KEYS, "family, " + _MOVE_ENCODER_ADVICE[0].lower() + _MOVE_ENCODER_ADVICE[1:]),
        (
            _T5_KEYS,
            "family, give the tab that family's files. For an SD 1.5 / SDXL "
            f"checkpoint: {_MOVE_ENCODER_ADVICE} For a Flux one, or any whose file "
            "holds no VAE: a VAE file of its family in the tab's 'Use separate "
            "VAE', not Automatic.",
        ),
    ],
    ids=["sdxl", "unknown"],
)
def test_a_failed_load_is_told_to_move_an_encoder_that_none_cannot_take_out(
    tmp_path, monkeypatch, capsys, tab_keys, ending
):
    # Main model Flux with its text encoder in a folder not named
    # text_encoder (ComfyUI's "clip"); the tab already has "None" and
    # Automatic, which take that file out of nothing, and its checkpoint does
    # not load. The line told "None" and Automatic again at every generation,
    # while the line of a checkpoint that loaded told to move the file.
    warned = _tab_lines(
        tmp_path, monkeypatch, main=_FLUX, main_vae_keys=_FLUX_VAE_KEYS,
        main_vae_folder="VAE", encoder_folder="clip", tab_keys=tab_keys, loaded=None,
    )

    line, wanted = warned(ad_use_vae=True, ad_vae="Automatic", **_NONE_ENCODER)

    assert [Path(m).name for m in wanted] == ["t5xxl.safetensors"]
    assert line == (
        "[-] ADetailer: tab 1's checkpoint 'xl-model.safetensors' could not be "
        "loaded while the pass kept the main model's (Flux) VAE / text encoder "
        "files (t5xxl.safetensors). If the checkpoint is of another model " + ending
    )
    assert capsys.readouterr().err == line + "\n"
    assert line.isascii()
    assert "\n" not in line
    assert str(tmp_path) not in line
    # Beside a file the tab's choices do take out (the main VAE, Automatic
    # not chosen yet): both are said.
    line, _wanted = warned(**_NONE_ENCODER)
    assert "files (main-ae.safetensors, t5xxl.safetensors). If" in line
    assert "'Use separate VAE' with Automatic." in line
    assert line.endswith(" " + _MOVE_ENCODER_ADVICE)


_MOVE_MAIN_VAE_FIRST = (
    "First move the main model's VAE file into a folder named VAE (such as "
    "models/VAE) and pick it again in the WebUI's 'VAE / Text Encoder' list: "
    "no choice of the tab takes out a file that is not in a folder named VAE, "
    "and the WebUI can read it after the tab's. Then "
)


@pytest.mark.parametrize("folder", ["VAE", "autoencoders", "Stable-diffusion"])
@pytest.mark.parametrize("case", ["sdxl", "flux", "picked"])
def test_a_skipped_tab_is_told_first_to_move_a_main_vae_no_choice_takes_out(
    tmp_path, capsys, folder, case
):
    # A VAE file of the main model outside a folder named VAE stays whatever
    # the tab picks. The skipped tab's line told only to pick a VAE file in
    # the tab: that ends the skip while the main model's file stays, Forge
    # Neo can read it after the tab's, and the load fails with the whole
    # generation. The line now says first to move it, as the line of a
    # checkpoint that could not be loaded does.
    main, main_keys, tab_keys, tab_vae_keys = {
        "sdxl": (_FLUX, _FLUX_VAE_KEYS, _SDXL_KEYS, None),
        "flux": (_SDXL, _SDXL_VAE_KEYS, _FLUX_KEYS, None),
        # A VAE file chosen in the tab that does not fit either.
        "picked": (_FLUX, _FLUX_VAE_KEYS, _SDXL_KEYS, _FLUX_VAE_KEYS),
    }[case]
    main_vae = _header_file(tmp_path / folder / "main-vae.safetensors", main_keys)
    t5 = _header_file(tmp_path / "text_encoder" / "t5xxl.safetensors", _T5_KEYS)
    tab = _header_file(tmp_path / "checkpoints" / "tab.safetensors", tab_keys)
    runtime, data, _files = _skip_runtime(
        tmp_path, main=main, main_files=[main_vae, t5], tab_file=tab
    )
    override = dict(_OWN)
    if tab_vae_keys is not None:
        tab_vae = _header_file(tmp_path / "VAE" / "tab-vae.safetensors", tab_vae_keys)
        # The tab's file takes out the main model's from a folder named VAE.
        kept = [t5] if folder == "VAE" else [main_vae, t5]
        override["forge_additional_modules"] = [*kept, tab_vae]
    before = repr((override, runtime.shared.opts.forge_additional_modules,
                   data.forge_loading_parameters, data.forge_hash))

    line = runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, override)

    # Only read, and the tab is skipped as before: only the advice changes.
    assert before == repr((override, runtime.shared.opts.forge_additional_modules,
                           data.forge_loading_parameters, data.forge_hash))
    assert line.startswith("[-] ADetailer: tab 1 skipped: its checkpoint 'xl-model")
    assert line.isascii()
    assert "\n" not in line
    assert str(tmp_path) not in line
    advice = line.split("would fail with it. ", 1)[1]
    status = runtime._family_status_note(SimpleNamespace(_ad_family_note=line))
    if folder == "VAE":
        assert "First move" not in line
        assert "choice of the tab" not in line
        assert "First move" not in status
        return
    assert advice == _MOVE_MAIN_VAE_FIRST + {
        "sdxl": "give the tab its own: 'Use separate VAE' with Automatic and 'Use "
        f"separate text encoder' with {_NONE_CHOICE}.",
        "flux": "p" + _FLUX_VAE_ADVICE[1:],
        "picked": "choose a VAE file for SDXL (4 latent channels) in the tab's 'Use "
        "separate VAE', or Automatic for the checkpoint's own.",
    }[case]
    assert "Automatic would keep" not in line
    assert capsys.readouterr().err == line + "\n"
    # "Run ADetailer on an image" says it in its answer too.
    assert status == (
        " ⚠️ The tab was skipped: its checkpoint cannot be loaded with the VAE "
        "file of the pass, and no choice of the tab takes out some files of the "
        "main model. First move them into the folder the console names and pick "
        "them again (see console)."
    )


def test_a_skipped_tab_is_told_to_move_an_encoder_no_choice_takes_out(tmp_path):
    # The text encoder of the main model in a folder not named text_encoder
    # (ComfyUI's "clip") stays with "None" too: the line says to move it
    # before the advice that ends the skip, with the words of the line of a
    # checkpoint that could not be loaded.
    main_vae = _header_file(tmp_path / "VAE" / "main-vae.safetensors", _FLUX_VAE_KEYS)
    t5 = _header_file(tmp_path / "clip" / "t5xxl.safetensors", _T5_KEYS)
    runtime, _data, _files = _skip_runtime(tmp_path, main_files=[main_vae, t5])

    line = runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, _OWN)

    assert line.endswith(
        "would fail with it. " + _MOVE_ENCODER_ADVICE + " Then give the tab its "
        "own: 'Use separate VAE' with Automatic and 'Use separate text encoder' "
        f"with {_NONE_CHOICE}."
    )
    assert "First move" not in line
    assert "First move them into the folder the console names" in (
        runtime._family_status_note(SimpleNamespace(_ad_family_note=line))
    )


@pytest.mark.parametrize("own", [False, True], ids=["main-checkpoint", "own-flux-checkpoint"])
def test_a_wrong_vae_for_a_checkpoint_of_the_main_family_is_not_told_to_move_its_encoder(
    tmp_path, own
):
    # Main model Flux, its VAE in a folder named VAE and its text encoder in
    # ComfyUI's "clip" folder. The tab runs a Flux checkpoint (the main one
    # again, or one of its own) and has a 4-channel VAE picked by mistake: it
    # is rightly skipped and the remedy is another VAE file. The line also
    # said to move the text encoder so that "None" takes it out, and the
    # status "First move them": that text encoder is the checkpoint's own,
    # and a Flux pass without it fails.
    from adetailer.args import ADetailerArgs

    ae = _header_file(tmp_path / "VAE" / "ae.safetensors", _FLUX_VAE_KEYS)
    t5 = _header_file(tmp_path / "clip" / "t5xxl.safetensors", _T5_KEYS)
    sdxl_vae = _header_file(tmp_path / "VAE" / "sdxl_vae.safetensors", _SDXL_VAE_KEYS)
    flux_tab = _header_file(tmp_path / "Stable-diffusion" / "flux-tab.safetensors", _FLUX_KEYS)
    runtime, data, _files = _skip_runtime(tmp_path, main_files=[ae, t5], tab_file=flux_tab)
    data.forge_loading_parameters["checkpoint_info"] = SimpleNamespace(
        filename=_header_file(tmp_path / "Stable-diffusion" / "flux1-dev.safetensors", _FLUX_KEYS)
    )
    override = {"forge_additional_modules": [t5, sdxl_vae]}
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_use_vae=True, ad_vae="sdxl_vae.safetensors")
    if own:
        args = _own_tab(ad_use_vae=True, ad_vae="sdxl_vae.safetensors")
        override["sd_model_checkpoint"] = "xl-model.safetensors"

    line = runtime._unloadable_tab_checkpoint(SimpleNamespace(), args, 0, override)
    status = runtime._family_status_note(SimpleNamespace(_ad_family_note=line))

    # Skipped as before: only the advice changes.
    assert "cannot be loaded with the VAE file chosen in the tab" in line
    assert line.endswith(
        "would fail with it. Choose a VAE file for Flux (16 latent channels) in the "
        "tab's 'Use separate VAE'."
    )
    assert "choice of the tab takes out" not in line
    assert status == (
        " ⚠️ The tab was skipped: its checkpoint cannot be loaded with the VAE file "
        "chosen in the tab. Choose another one in Use separate VAE (see console)."
    )
    # A checkpoint of another family with the same choices is still told
    # first to move the text encoder.
    runtime.modules.sd_models.checkpoint_aliases["xl-model.safetensors"] = SimpleNamespace(
        filename=_header_file(tmp_path / "Stable-diffusion" / "sd-tab.safetensors", _SDXL_KEYS)
    )
    other_ae = _header_file(tmp_path / "VAE" / "other-ae.safetensors", _FLUX_VAE_KEYS)
    args = _own_tab(ad_use_vae=True, ad_vae="other-ae.safetensors")
    override = {
        "sd_model_checkpoint": "xl-model.safetensors",
        "forge_additional_modules": [t5, other_ae],
    }
    line = runtime._unloadable_tab_checkpoint(SimpleNamespace(), args, 1, override)
    assert line.endswith(
        "would fail with it. " + _MOVE_ENCODER_ADVICE + " Then choose a VAE file for "
        "SDXL (4 latent channels) in the tab's 'Use separate VAE', or Automatic for "
        "the checkpoint's own."
    )


def test_a_failed_load_status_says_to_move_what_no_choice_takes_out(tmp_path, monkeypatch):
    # The status of "Run ADetailer on an image" for a checkpoint that could
    # not be loaded still said to give the tab its own, while the console
    # line said to move a file of the main model that no choice of the tab
    # takes out ("None" and Automatic would take out nothing).
    warned = _tab_lines(
        tmp_path, monkeypatch, main=_FLUX, main_vae_keys=_FLUX_VAE_KEYS,
        main_vae_folder="VAE", encoder_folder="clip", loaded=None,
    )
    status_of = _family_runtime()[0]._family_status_note

    line, _wanted = warned(ad_use_vae=True, ad_vae="Automatic", **_NONE_ENCODER)
    status = status_of(SimpleNamespace(_ad_family_note=line))

    assert "could not be loaded" in line
    assert "No choice of the tab takes out t5xxl" in _MOVE_ENCODER_ADVICE
    assert line.endswith("family, n" + _MOVE_ENCODER_ADVICE[1:])
    assert status == (
        " ⚠️ The tab's checkpoint could not be loaded while the pass kept the "
        "main model's VAE / text encoder files, and no choice of the tab takes "
        "out some of them: if it is of another model family, move them into the "
        "folder the console names and pick them again (see console)."
    )
    # Without such a file the status is as before.
    plain = _tab_lines(
        tmp_path / "plain", monkeypatch, main=_FLUX, main_vae_keys=_FLUX_VAE_KEYS,
        main_vae_folder="VAE", loaded=None,
    )
    line, _wanted = plain()
    assert "choice of the tab" not in line
    assert status_of(SimpleNamespace(_ad_family_note=line)).endswith(
        "model family, give the tab its own (see console)."
    )


def test_a_prefixed_main_vae_is_no_rival_for_a_family_of_other_channels(
    tmp_path, monkeypatch, capsys
):
    # Main model SDXL with a VAE saved with a checkpoint's prefix ("VAE
    # format 0") outside a folder named VAE; the tab a Flux checkpoint that
    # loaded with its own Flux VAE picked and "None". Forge Neo lays such a
    # file only over an SD 1.5 / SDXL checkpoint (backend/loader.py,
    # replace_state_dict), so the Flux pass is right: the line said "can be
    # broken" at every generation.
    warned = _tab_lines(
        tmp_path, monkeypatch, main=_SDXL, main_vae_keys=_PREFIXED_VAE_KEYS,
        main_vae_folder="autoencoders", own_vae_keys=_FLUX_VAE_KEYS,
        tab_keys=_FLUX_KEYS, loaded=_FLUX,
    )

    line, wanted = warned(**_OWN_VAE, **_NONE_ENCODER)

    assert [Path(m).name for m in wanted] == ["main-ae.safetensors", "own_vae.safetensors"]
    assert line == ""
    assert capsys.readouterr().err == ""


def test_a_main_vae_of_a_layout_not_read_is_still_a_rival_for_any_family(
    tmp_path, monkeypatch
):
    # A VAE whose channels are not read (another layout, without the prefix)
    # is laid over any checkpoint: the line stays, as before.
    warned = _tab_lines(
        tmp_path, monkeypatch, main=_SDXL,
        main_vae_keys={"decoder.middle.0.residual.0.gamma": (384,)},
        main_vae_folder="autoencoders", own_vae_keys=_FLUX_VAE_KEYS,
        tab_keys=_FLUX_KEYS, loaded=_FLUX,
    )

    line, _wanted = warned(**_OWN_VAE, **_NONE_ENCODER)

    assert "(Flux) but the main model is SDXL" in line
    assert "Move it into a folder named VAE" in line


def test_the_advice_to_move_the_encoder_ends_the_line_once_followed(
    tmp_path, monkeypatch, capsys
):
    warned = _tab_lines(
        tmp_path, monkeypatch, main=_FLUX, main_vae_keys=_FLUX_VAE_KEYS,
        main_vae_folder="VAE", encoder_folder="text_encoder",
    )

    line, wanted = warned(**_OWN_VAE, **_NONE_ENCODER)

    assert [Path(m).name for m in wanted] == ["own_vae.safetensors"]
    assert line == ""
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("case", "ending"),
    [
        (
            "sdxl",
            "family, move the main model's VAE file into a folder named VAE "
            "(such as models/VAE) and pick it again in the WebUI's 'VAE / Text "
            "Encoder' list: the tab's 'Use separate VAE' already has a VAE file "
            "with 4 latent channels, but no choice of the tab takes out a file "
            "that is not in a folder named VAE, and the WebUI can read it after "
            "the tab's.",
        ),
        (
            "unknown",
            "family, give the tab that family's files. For an SD 1.5 / SDXL "
            "checkpoint: move the main model's VAE file into a folder named VAE "
            "(such as models/VAE) and pick it again in the WebUI's 'VAE / Text "
            "Encoder' list: the tab's 'Use separate VAE' already has a VAE file "
            "with 4 latent channels, but no choice of the tab takes out a file "
            "that is not in a folder named VAE, and the WebUI can read it after "
            "the tab's. For a Flux one, or any whose file holds no VAE: a VAE "
            "file of its family in the tab's 'Use separate VAE', not Automatic.",
        ),
        (
            "flux",
            "family, move the main model's VAE file into a folder named VAE "
            "(such as models/VAE) and pick it again in the WebUI's 'VAE / Text "
            "Encoder' list: the tab's 'Use separate VAE' already has a VAE file "
            "with 16 latent channels, but no choice of the tab takes out a file "
            "that is not in a folder named VAE, and the WebUI can read it after "
            "the tab's. A checkpoint file without text encoders inside also "
            "needs its family's, and a tab can pick only one file: use a "
            "checkpoint that holds them.",
        ),
    ],
    ids=["sdxl", "unknown", "flux"],
)
def test_a_failed_load_with_the_vae_already_picked_is_told_to_move_the_main_one(
    tmp_path, monkeypatch, capsys, case, ending
):
    # The line of a load that failed told to pick a VAE file in the tab when
    # the tab already had one of the checkpoint's family: on Forge Neo the
    # main model's file, outside a folder named VAE, can be read after it.
    flux = case == "flux"
    warned = _tab_lines(
        tmp_path, monkeypatch, main=_SDXL if flux else _FLUX,
        main_vae_keys=_SDXL_VAE_KEYS if flux else _FLUX_VAE_KEYS,
        main_vae_folder="autoencoders",
        own_vae_keys=_FLUX_VAE_KEYS if flux else _SDXL_VAE_KEYS,
        tab_keys={"sdxl": _SDXL_KEYS, "unknown": _T5_KEYS, "flux": _FLUX_KEYS}[case],
        loaded=None,
    )

    line, wanted = warned(**_OWN_VAE, **_NONE_ENCODER)

    assert [Path(m).name for m in wanted] == ["main-ae.safetensors", "own_vae.safetensors"]
    main = "SDXL" if flux else "Flux"
    assert line == (
        "[-] ADetailer: tab 1's checkpoint 'xl-model.safetensors' could not be "
        f"loaded while the pass kept the main model's ({main}) VAE / text encoder "
        "files (main-ae.safetensors). If the checkpoint is of another model "
        + ending
    )
    assert capsys.readouterr().err == line + "\n"
    assert line.isascii()
    assert str(tmp_path) not in line
    # Without a VAE file of its own the tab is told first to move the main
    # model's one (it was told to pick a VAE file in the tab first), then
    # what to give the tab.
    line, _wanted = warned(**_NONE_ENCODER)
    assert line.split("If the checkpoint is of another model family, ")[1].startswith(
        "f" + _MOVE_MAIN_VAE_FIRST[1:] + {
            "sdxl": "give the tab its own: 'Use separate text encoder'",
            "unknown": "give the tab that family's files. For an SD 1.5 / SDXL checkpoint: "
            "'Use separate text encoder'",
            "flux": "give the tab that family's files. Pick a Flux VAE file",
        }[case]
    )
    assert "Automatic would keep" not in line


@pytest.mark.parametrize("tab", ["sdxl", "flux"])
def test_a_failed_load_is_told_to_move_files_first_only_for_another_family(
    tmp_path, monkeypatch, tab
):
    # Main model Flux, its VAE file outside a folder named VAE and its text
    # encoder in ComfyUI's "clip" folder, and a tab checkpoint that did not
    # load. Of another family (SDXL): first move the VAE file, then the text
    # encoder, then the tab's choices, in that order. Of the main model's
    # family (Flux): those files are the checkpoint's own, so nothing is told
    # to be moved, as for a skipped tab, and the status does not say it.
    warned = _tab_lines(
        tmp_path, monkeypatch, main=_FLUX, main_vae_keys=_FLUX_VAE_KEYS,
        main_vae_folder="autoencoders", encoder_folder="clip",
        tab_keys=_SDXL_KEYS if tab == "sdxl" else _FLUX_KEYS, loaded=None,
    )

    line, _wanted = warned(**_NONE_ENCODER)
    advice = line.split("If the checkpoint is of another model family, ")[1]
    status = _family_runtime()[0]._family_status_note(SimpleNamespace(_ad_family_note=line))

    if tab == "sdxl":
        assert advice == (
            "f" + _MOVE_MAIN_VAE_FIRST[1:-len("Then ")] + _MOVE_ENCODER_ADVICE
            + " Then give the tab its own: " + _AUTOMATIC_ADVICE
        )
        assert "move them into the folder the console names" in status
    else:
        assert advice == "give the tab that family's files. " + _FLUX_VAE_ADVICE
        assert "choice of the tab" not in line
        assert status.endswith("model family, give the tab its own (see console).")


@pytest.mark.parametrize(
    "case",
    [
        "tab is a .ckpt", "tab header broken", "tab file missing",
        "tab of an unknown family", "tab unknown to the host",
        "checkpoint dropped by the host", "tab without own checkpoint",
        "same family", "main never seen", "main of a family not checked",
        "main without a VAE file", "tab gives its own VAE", "tab VAE Automatic",
        "main VAE not readable", "main VAE of other channels than its family",
        "tab adds a file that cannot be read", "tab keeps the VAE, adds its own too",
        "tab's own VAE of another layout", "tab's own VAE fits, beside one that does not",
        "tab's own VAE does not fit, a main file of the same channels cannot be read",
        "tab's own VAE does not fit, a file of a main model never seen cannot be read",
        "hires fix checkpoint with the tab's own VAE",
        "main keeps a VAE saved with a checkpoint's prefix too",
        "tab adds a VAE saved with a checkpoint's prefix",
    ],
)
def test_tab_is_not_skipped_when_unsure_or_when_it_does_not_apply(tmp_path, case, capsys):
    from adetailer.args import ADetailerArgs

    files = _skip_files(tmp_path)
    main = _FLUX
    main_files = [files.flux_vae, files.t5]
    tab_file = files.sdxl
    args = _own_tab()
    override = dict(_OWN)
    if case == "tab is a .ckpt":
        tab_file = _header_file(tmp_path / "xl-model.ckpt", _SDXL_KEYS)
    elif case == "tab header broken":
        tab_file = _header_file(tmp_path / "broken.safetensors", None, raw=b"{not json")
    elif case == "tab file missing":
        tab_file = str(tmp_path / "gone.safetensors")
    elif case == "tab of an unknown family":
        tab_file = _header_file(tmp_path / "sd2.safetensors", _SD2_KEYS)
    elif case == "checkpoint dropped by the host":
        override = {}
    elif case == "tab without own checkpoint":
        args = ADetailerArgs(ad_model="face_yolov8n.pt")
        override = {}
    elif case == "same family":
        tab_file = _header_file(tmp_path / "flux.safetensors", _FLUX_KEYS)
    elif case == "main of a family not checked":
        main = {"family": "qwen", "is_sdxl": False, "is_sd1": False}
    elif case == "main without a VAE file":
        main_files = [files.t5]
    elif case == "tab gives its own VAE":
        override["forge_additional_modules"] = [files.sdxl_vae, files.t5]
    elif case == "tab VAE Automatic":
        override["forge_additional_modules"] = [files.t5]
    elif case == "main VAE not readable":
        main_files = [_header_file(tmp_path / "VAE" / "ae.gguf", _FLUX_VAE_KEYS), files.t5]
    elif case == "main VAE of other channels than its family":
        # An engine the WebUI flags as SDXL with a 32-channel VAE of its own.
        main = _SDXL
        main_files = [_header_file(
            tmp_path / "VAE" / "other.safetensors", {"decoder.conv_in.weight": (512, 32, 3, 3)}
        )]
        tab_file = _header_file(tmp_path / "flux.safetensors", _FLUX_KEYS)
    elif case == "tab adds a file that cannot be read":
        override["forge_additional_modules"] = [files.flux_vae, str(tmp_path / "own.gguf")]
    elif case == "tab keeps the VAE, adds its own too":
        override["forge_additional_modules"] = [files.flux_vae, files.sdxl_vae]
    elif case == "tab's own VAE of another layout":
        other = _header_file(
            tmp_path / "VAE" / "other.safetensors", {"decoder.middle.0.residual.0.gamma": (384,)}
        )
        override["forge_additional_modules"] = [other, files.t5]
    elif case == "tab's own VAE fits, beside one that does not":
        # Two files of the tab's (one outside the VAE folders): which one the
        # WebUI lays last is its own business.
        own_vae = _header_file(tmp_path / "VAE" / "own.safetensors", _FLUX_VAE_KEYS)
        override["forge_additional_modules"] = [own_vae, files.sdxl_vae, files.t5]
    elif case == "tab's own VAE does not fit, a main file of the same channels cannot be read":
        # The file the SDXL main model loaded with could be a VAE that fits
        # the tab's SDXL checkpoint too.
        main = _SDXL
        gguf = _header_file(tmp_path / "text_encoder" / "clip-q8.gguf", _T5_KEYS)
        main_files = [gguf]
        own_vae = _header_file(tmp_path / "VAE" / "own.safetensors", _FLUX_VAE_KEYS)
        override["forge_additional_modules"] = [gguf, own_vae]
    elif case == "tab's own VAE does not fit, a file of a main model never seen cannot be read":
        gguf = _header_file(tmp_path / "text_encoder" / "t5-q8.gguf", _T5_KEYS)
        main_files = [gguf]
        own_vae = _header_file(tmp_path / "VAE" / "own.safetensors", _FLUX_VAE_KEYS)
        override["forge_additional_modules"] = [gguf, own_vae]
    elif case == "hires fix checkpoint with the tab's own VAE":
        # A tab without its own checkpoint that details with the hires one.
        args = ADetailerArgs(ad_model="face_yolov8n.pt")
        own_vae = _header_file(tmp_path / "VAE" / "own.safetensors", _FLUX_VAE_KEYS)
        override["forge_additional_modules"] = [own_vae, files.t5]
    elif case == "main keeps a VAE saved with a checkpoint's prefix too":
        # Flux ignores such a file, so the main model loads with it; over an
        # SDXL checkpoint the WebUI lays it on top of Flux's VAE, in any
        # order of the files that puts it later: the tab's checkpoint loads.
        prefixed = _header_file(
            tmp_path / "VAE" / "zz-extracted.safetensors", _PREFIXED_VAE_KEYS
        )
        main_files = [files.flux_vae, prefixed, files.t5]
    elif case == "tab adds a VAE saved with a checkpoint's prefix":
        prefixed = _header_file(
            tmp_path / "VAE" / "zz-extracted.safetensors", _PREFIXED_VAE_KEYS
        )
        override["forge_additional_modules"] = [files.flux_vae, files.t5, prefixed]

    # The control, on the same files: the sure combination is skipped.
    control, _data, _files = _skip_runtime(tmp_path)
    assert control._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, _OWN)
    capsys.readouterr()

    runtime, data, _files = _skip_runtime(
        tmp_path, main=main, main_files=main_files, tab_file=tab_file
    )
    if case == "tab unknown to the host":
        runtime.modules.sd_models.checkpoint_aliases = {}
    if case in (
        "main never seen",
        "tab's own VAE does not fit, a file of a main model never seen cannot be read",
    ):
        runtime._MAIN_FAMILY_SEEN.clear()
        data.load(_engine(**_SDXL), as_settings_ask=False)

    assert runtime._unloadable_tab_checkpoint(SimpleNamespace(), args, 0, override) == ""
    assert capsys.readouterr().err == ""


def test_a_main_file_that_cannot_be_read_does_not_stop_the_skip(tmp_path):
    # A GGUF text encoder among the main model's files (common with Flux): the
    # main model was loaded with it, so whatever it holds, the VAE the tab
    # would get has the main model's channels.
    files = _skip_files(tmp_path)
    gguf = _header_file(tmp_path / "text_encoder" / "t5-q8.gguf", _T5_KEYS)
    runtime, _data, _files = _skip_runtime(tmp_path, main_files=[files.flux_vae, gguf])

    # Also when the tab swapped the text encoder for a readable one of its own.
    for override in (_OWN, {**_OWN, "forge_additional_modules": [files.flux_vae, files.t5]}):
        line = runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, override)
        assert "tab 1 skipped" in line


def _not_loaded_yet(runtime, data, main_file):
    """The WebUI right after its start: the settings name the main checkpoint
    ``main_file``, but no model was loaded in this session."""
    data.forge_loading_parameters["checkpoint_info"] = SimpleNamespace(filename=main_file)
    data.sd_model = type("FakeInitialModel", (), {"__module__": "modules.sd_models"})()
    data.forge_hash = ""
    runtime._MAIN_FAMILY_SEEN.clear()
    assert runtime._main_model_family() is None


def test_tab_is_skipped_before_the_main_model_was_ever_loaded(tmp_path, capsys):
    # "Run ADetailer on an image" right after the WebUI started: the engine
    # has not said the main model's family yet. The header of the main
    # checkpoint's file says it, as the tab's own does.
    runtime, data, files = _skip_runtime(tmp_path)
    flux_main = _header_file(tmp_path / "Stable-diffusion" / "flux-main.safetensors", _FLUX_KEYS)
    _not_loaded_yet(runtime, data, flux_main)

    line = runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, _OWN)

    assert (
        "tab 1 skipped: its checkpoint 'xl-model.safetensors' (SDXL) cannot be "
        "loaded with the main model's (Flux) VAE file (ae.safetensors)" in line
    )
    assert capsys.readouterr().err.count("[-] ADetailer: tab 1 skipped:") == 1
    # The header is not kept as what the engine said: once the main model is
    # loaded, its engine is asked.
    assert runtime._MAIN_FAMILY_SEEN == {}
    assert runtime._main_model_family() is None


@pytest.mark.parametrize(
    "case",
    [
        "main checkpoint is a .ckpt", "main checkpoint of an unknown family",
        "main checkpoint missing", "main file that cannot be read",
        "main vae of other channels than the header's family",
        "same channels as the tab's",
    ],
)
def test_tab_is_not_skipped_before_the_first_load_when_unsure(tmp_path, case, capsys):
    files = _skip_files(tmp_path)
    main_keys, main_name = _FLUX_KEYS, "flux-main.safetensors"
    main_files = [files.flux_vae, files.t5]
    if case == "main checkpoint is a .ckpt":
        main_name = "flux-main.ckpt"
    elif case == "main checkpoint of an unknown family":
        main_keys = {**_FLUX_KEYS, "distilled_guidance_layer.norms.0.scale": (5120,)}
    elif case == "main file that cannot be read":
        # Never loaded with it: what a file that cannot be read holds is not
        # known, and it could be a VAE the tab's checkpoint loads with.
        main_files = [files.flux_vae, _header_file(tmp_path / "text_encoder" / "t5.gguf", _T5_KEYS)]
    elif case == "main vae of other channels than the header's family":
        main_keys, main_name = _SD15_KEYS, "sd15-main.safetensors"
    elif case == "same channels as the tab's":
        main_keys, main_name = _SD15_KEYS, "sd15-main.safetensors"
        main_files = [files.sdxl_vae]

    # The control, on the same files: the sure combination is skipped.
    control, control_data, _files = _skip_runtime(tmp_path)
    _not_loaded_yet(
        control, control_data,
        _header_file(tmp_path / "Stable-diffusion" / "flux-control.safetensors", _FLUX_KEYS),
    )
    assert control._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, _OWN)
    capsys.readouterr()

    runtime, data, _files = _skip_runtime(tmp_path, main_files=main_files)
    main_file = _header_file(tmp_path / "Stable-diffusion" / main_name, main_keys)
    if case == "main checkpoint missing":
        main_file = str(tmp_path / "Stable-diffusion" / "gone.safetensors")
    _not_loaded_yet(runtime, data, main_file)

    assert runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, _OWN) == ""
    assert capsys.readouterr().err == ""


class _NotedP(SimpleNamespace):
    """A processing object with the WebUI's notes under the results."""

    def __init__(self, **fields):
        super().__init__(comments={}, extra_generation_params={}, **fields)

    def comment(self, text):
        self.comments[text] = 1


def test_skipped_tab_is_said_under_the_results_once_per_generation_and_tab(tmp_path, capsys):
    # txt2img, img2img: the picture comes out without the tab's work, and
    # only the console said why. The WebUI's notes under the results say it.
    runtime, _data, _files = _skip_runtime(tmp_path)
    p = _NotedP()

    # Three pictures of one generation, with two tabs.
    lines = [
        runtime._unloadable_tab_checkpoint(p, _own_tab(), tab, _OWN)
        for _picture in range(3) for tab in (0, 1)
    ]

    assert all(lines)
    # The console line without its "[-] " mark, once for each tab.
    assert list(p.comments) == [lines[0][4:], lines[1][4:]]
    assert lines[0].startswith("[-] ADetailer: tab 1 skipped:")
    assert list(p.comments)[0].startswith("ADetailer: tab 1 skipped: its checkpoint ")
    assert "'Use separate VAE' with Automatic" in list(p.comments)[0]
    assert capsys.readouterr().err.count("skipped:") == 2
    # The next generation says it again.
    again = _NotedP()
    runtime._unloadable_tab_checkpoint(again, _own_tab(), 0, _OWN)
    assert list(again.comments) == [lines[0][4:]]
    # Nothing skipped: no note.
    clean = _NotedP()
    assert runtime._unloadable_tab_checkpoint(clean, _own_tab(), 0, {}) == ""
    assert clean.comments == {}


@pytest.mark.parametrize("notes", ["none", "broken"])
def test_skipped_tab_note_never_costs_the_skip(tmp_path, notes, capsys):
    # A WebUI without the notes, or whose notes raise: the tab is skipped all
    # the same and the console says it.
    runtime, _data, _files = _skip_runtime(tmp_path)
    p = SimpleNamespace()
    if notes == "broken":
        def comment(_text):
            raise RuntimeError("no notes here")

        p.comment = comment

    line = runtime._unloadable_tab_checkpoint(p, _own_tab(), 0, _OWN)

    assert "tab 1 skipped" in line
    assert capsys.readouterr().err.count("[-] ADetailer: tab 1 skipped:") == 1


def test_pass_says_the_skipped_tab_under_the_results(tmp_path, capsys):
    # The real pass of a generation with two pictures.
    _script, run, _detections, _loads = _skip_pass(tmp_path, "forge")
    p = _NotedP()

    assert [run(p, 0, **_OWN_TAB), run(p, 1), run(p, 0, **_OWN_TAB), run(p, 1)] == [
        False, True, False, True,
    ]

    assert len(p.comments) == 1
    note = next(iter(p.comments))
    assert note.startswith("ADetailer: tab 1 skipped: its checkpoint 'xl-model.safetensors'")
    assert "[-] " + note + "\n" in capsys.readouterr().err
    # Not in the picture's parameters.
    assert not any("skipped" in str(value) for value in p.extra_generation_params.values())


# The same failure when the VAE file was chosen in the tab itself ('Use
# separate VAE'): an SDXL checkpoint with Flux's VAE file, or the reverse.


@pytest.mark.parametrize(
    "case",
    [
        "main flux", "main sdxl", "main never seen", "main of a family not checked",
        "main file that cannot be read", "flux tab with an sdxl vae",
        "beside the main model's vae",
    ],
)
def test_tab_checkpoint_that_cannot_load_with_the_vae_chosen_in_the_tab_is_skipped(
    tmp_path, case, capsys
):
    files = _skip_files(tmp_path)
    own_vae = _header_file(tmp_path / "VAE" / "own-ae.safetensors", _FLUX_VAE_KEYS)
    main, main_files, tab_file = _FLUX, [files.flux_vae, files.t5], files.sdxl
    # As the tab's choice leaves the files: the main model's VAE dropped.
    used = [files.t5, own_vae]
    if case == "main sdxl":
        # Another SDXL checkpoint than the main one, with Flux's VAE file.
        main, main_files, used = _SDXL, [files.sdxl_vae], [own_vae]
    elif case == "main of a family not checked":
        main = {"family": "qwen", "is_sdxl": False, "is_sd1": False}
    elif case == "main file that cannot be read":
        # A GGUF text encoder the Flux main model loaded with: whatever it
        # holds has Flux's channels, not those of the tab's SDXL checkpoint.
        gguf = _header_file(tmp_path / "text_encoder" / "t5-q8.gguf", _T5_KEYS)
        main_files, used = [files.flux_vae, gguf], [gguf, own_vae]
    elif case == "flux tab with an sdxl vae":
        main, main_files = _SDXL, []
        tab_file = _header_file(tmp_path / "flux.safetensors", _FLUX_KEYS)
        own_vae = files.sdxl_vae
        used = [own_vae]
    elif case == "beside the main model's vae":
        # The main model's VAE file is outside the VAE folders, so the tab's
        # choice did not drop it: neither of the two fits the checkpoint.
        used = [files.flux_vae, files.t5, own_vae]
    runtime, data, _files = _skip_runtime(
        tmp_path, main=main, main_files=main_files, tab_file=tab_file
    )
    if case == "main never seen":
        runtime._MAIN_FAMILY_SEEN.clear()
        data.load(_engine(**_SDXL), as_settings_ask=False)
    override = {**_OWN, "forge_additional_modules": used}
    p = SimpleNamespace()

    lines = [runtime._unloadable_tab_checkpoint(p, _own_tab(), 0, override) for _ in range(3)]
    second_tab = runtime._unloadable_tab_checkpoint(p, _own_tab(), 1, override)

    assert lines[0] and lines[1:] == [lines[0]] * 2
    err = capsys.readouterr().err
    assert err.count("[-] ADetailer: tab 1 skipped:") == 1
    assert err.count("[-] ADetailer: tab 2 skipped:") == 1
    assert second_tab == lines[0].replace("tab 1 skipped", "tab 2 skipped")
    if case == "flux tab with an sdxl vae":
        assert lines[0] == (
            "[-] ADetailer: tab 1 skipped: its checkpoint 'xl-model.safetensors' "
            "(Flux) cannot be loaded with the VAE file chosen in the tab "
            "(sdxl_vae.safetensors: 4 latent channels), and the whole generation "
            "would fail with it. Choose a VAE file for Flux (16 latent channels) "
            "in the tab's 'Use separate VAE'."
        )
        # A Flux file is often the transformer alone: Automatic is no remedy.
        assert "Automatic" not in lines[0]
    else:
        assert lines[0] == (
            "[-] ADetailer: tab 1 skipped: its checkpoint 'xl-model.safetensors' "
            "(SDXL) cannot be loaded with the VAE file chosen in the tab "
            "(own-ae.safetensors: 16 latent channels), and the whole generation "
            "would fail with it. Choose a VAE file for SDXL (4 latent channels) "
            "in the tab's 'Use separate VAE', or Automatic for the checkpoint's own."
        )
    # Its own text: not the one of a file kept from the main model.
    assert "main model" not in lines[0]
    assert "which the pass would keep" not in lines[0]
    assert str(tmp_path) not in err  # file names only, never their folders
    assert err.isascii()
    # "Run ADetailer on an image" names the tab's choice in its answer.
    assert runtime._family_status_note(SimpleNamespace(_ad_family_note=lines[0])) == (
        " ⚠️ The tab was skipped: its checkpoint cannot be loaded with the VAE "
        "file chosen in the tab. Choose another one in Use separate VAE (see "
        "console)."
    )


def _main_file_runtime(tmp_path, keys=_SDXL_KEYS, engine=_SDXL, name="main-xl.safetensors"):
    """Forge / Forge Neo whose main checkpoint is a file with ``keys`` in its
    header, loaded as ``engine``, with an SDXL VAE file among its own files."""
    files = _skip_files(tmp_path)
    runtime, data = _family_runtime(main=engine, main_files=[files.sdxl_vae, files.t5])
    runtime._FILE_FACTS_SEEN.clear()
    runtime.modules.sd_models.checkpoint_aliases = {}
    data.forge_loading_parameters["checkpoint_info"] = SimpleNamespace(
        filename=_header_file(tmp_path / "Stable-diffusion" / name, keys)
    )
    data.load(_engine(**engine))
    runtime._main_model_family()  # the generation started: the main model is loaded
    return runtime, data, files


@pytest.mark.parametrize("main_loaded", [True, False])
def test_tab_without_checkpoint_whose_vae_the_main_checkpoint_cannot_load_with_is_skipped(
    tmp_path, main_loaded, capsys
):
    # No checkpoint of the tab's own, only 'Use separate VAE': the WebUI
    # loads the main checkpoint again with the tab's files, and with Flux's
    # VAE file an SDXL one fails the same way.
    from adetailer.args import ADetailerArgs

    runtime, data, files = _main_file_runtime(tmp_path)
    if not main_loaded:
        # "Run ADetailer on an image" before any generation: the header of
        # the main checkpoint's file is enough.
        runtime._MAIN_FAMILY_SEEN.clear()
        data.load(type("FakeInitialModel", (), {})(), as_settings_ask=False)
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_use_vae=True, ad_vae="ae.safetensors")
    override = {"forge_additional_modules": [files.t5, files.flux_vae]}
    p = SimpleNamespace()

    lines = [runtime._unloadable_tab_checkpoint(p, args, 0, override) for _ in range(2)]

    assert lines[0] == lines[1] == (
        "[-] ADetailer: tab 1 skipped: its checkpoint (the main one, SDXL) cannot "
        "be loaded with the VAE file chosen in the tab (ae.safetensors: 16 latent "
        "channels), and the whole generation would fail with it. Choose a VAE "
        "file for SDXL (4 latent channels) in the tab's 'Use separate VAE', or "
        "Automatic for the checkpoint's own."
    )
    assert capsys.readouterr().err.count("[-] ADetailer: tab 1 skipped:") == 1
    # The marker "Run ADetailer on an image" tells a skipped tab by.
    assert " skipped: its checkpoint " in lines[0]
    assert "chosen in the tab. Choose another one" in runtime._family_status_note(
        SimpleNamespace(_ad_family_note=lines[0])
    )


@pytest.mark.parametrize(
    "case",
    [
        "the vae fits", "no file of the tab's own", "tab VAE Automatic",
        "main checkpoint is a .ckpt", "main checkpoint of an unknown family",
        "engine of another family than the header", "main vae kept beside it",
        "a main file that cannot be read", "tab's vae of another layout",
        "hires fix checkpoint", "a1111",
    ],
)
def test_tab_without_checkpoint_is_not_skipped_when_unsure(tmp_path, case, capsys):
    from adetailer.args import ADetailerArgs

    # The control, on the same files: the sure combination is skipped.
    control, _data, files = _main_file_runtime(tmp_path / "control")
    sure = {"forge_additional_modules": [files.t5, files.flux_vae]}
    args = ADetailerArgs(ad_model="face_yolov8n.pt", ad_use_vae=True, ad_vae="ae.safetensors")
    assert control._unloadable_tab_checkpoint(SimpleNamespace(), args, 0, sure)
    capsys.readouterr()

    keys, engine, name = _SDXL_KEYS, _SDXL, "main-xl.safetensors"
    if case == "main checkpoint is a .ckpt":
        name = "main-xl.ckpt"
    elif case == "main checkpoint of an unknown family":
        keys = _SD2_KEYS
    elif case == "engine of another family than the header":
        # An engine of the WebUI's own for a file that reads as SDXL.
        engine = _ZIMAGE
    runtime, data, files = _main_file_runtime(tmp_path, keys=keys, engine=engine, name=name)
    override = {"forge_additional_modules": [files.t5, files.flux_vae]}
    if case == "the vae fits":
        own = _header_file(tmp_path / "VAE" / "other-xl-vae.safetensors", _SDXL_VAE_KEYS)
        override = {"forge_additional_modules": [files.t5, own]}
    elif case == "no file of the tab's own":
        override = {}
    elif case == "tab VAE Automatic":
        override = {"forge_additional_modules": [files.t5]}
    elif case == "main vae kept beside it":
        # The main model loaded with it: in the WebUI's order it may be last.
        override = {"forge_additional_modules": [files.sdxl_vae, files.t5, files.flux_vae]}
    elif case == "a main file that cannot be read":
        gguf = _header_file(tmp_path / "text_encoder" / "clip-q8.gguf", _T5_KEYS)
        runtime.shared.opts.forge_additional_modules = [files.sdxl_vae, gguf]
        override = {"forge_additional_modules": [gguf, files.flux_vae]}
    elif case == "tab's vae of another layout":
        other = _header_file(
            tmp_path / "VAE" / "other.safetensors", {"decoder.middle.0.residual.0.gamma": (384,)}
        )
        override = {"forge_additional_modules": [files.t5, other]}
    elif case == "hires fix checkpoint":
        override["sd_model_checkpoint"] = "hires.safetensors"
    elif case == "a1111":
        # No loading parameters of Forge: nothing is read, nothing is skipped.
        del data.forge_loading_parameters

    assert runtime._unloadable_tab_checkpoint(SimpleNamespace(), args, 0, override) == ""
    assert capsys.readouterr().err == ""
    if case == "no file of the tab's own":
        # An ordinary tab: not one file is opened for it.
        assert runtime._FILE_FACTS_SEEN == {}


def test_pass_skips_a_tab_whose_own_vae_choice_cannot_load(tmp_path, capsys):
    # The real pass: nothing is detected, nothing is asked of the host.
    script, run, detections, loads = _skip_pass(tmp_path, "forge")
    files = _skip_files(tmp_path)
    own_vae = _header_file(tmp_path / "VAE" / "own-ae.safetensors", _FLUX_VAE_KEYS)
    script.get_i2i_p = lambda _p, _args, _image: SimpleNamespace(
        init_images=[None], prompt="face", close=lambda: None,
        override_settings={**_OWN, "forge_additional_modules": [files.t5, own_vae]},
    )
    p = SimpleNamespace(extra_generation_params={})

    assert run(p, 0, **_OWN_TAB) is False
    assert run(p, 0, **_OWN_TAB) is False  # the next picture of the generation

    assert detections == []
    assert loads == []
    assert capsys.readouterr().err.count("[-] ADetailer: tab 1 skipped:") == 1
    assert "with the VAE file chosen in the tab (own-ae.safetensors" in script._ad_family_note


@pytest.mark.parametrize(
    "host",
    [
        # AUTOMATIC1111 / reForge: model_data without Forge's loading parameters.
        {"modules": SimpleNamespace(sd_models=SimpleNamespace(model_data=SimpleNamespace(
            sd_model=type("LatentDiffusion", (), {"__module__": "ldm.models.diffusion.ddpm"})()
        ))), "shared": SimpleNamespace(opts=SimpleNamespace())},
        # A WebUI without any of it.
        {"modules": SimpleNamespace(), "shared": SimpleNamespace()},
    ],
    ids=["a1111", "bare"],
)
def test_no_tab_is_skipped_on_other_webuis(tmp_path, host, capsys):
    control, _data, files = _skip_runtime(tmp_path)
    assert control._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, _OWN)
    capsys.readouterr()

    runtime, _data = _family_runtime(**host)
    if hasattr(runtime.modules, "sd_models"):
        runtime.modules.sd_models.checkpoint_aliases = {
            "xl-model.safetensors": SimpleNamespace(filename=files.sdxl),
        }
        runtime.shared.opts.forge_additional_modules = [files.flux_vae, files.t5]

    assert runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, _OWN) == ""
    assert capsys.readouterr().err == ""
    # Nor for a VAE file of the tab's own that does not fit: without Forge's
    # loading parameters nothing is decided, whatever the settings hold.
    own_vae = _header_file(tmp_path / "VAE" / "own-ae.safetensors", _FLUX_VAE_KEYS)
    own_choice = {**_OWN, "forge_additional_modules": [files.t5, own_vae]}
    assert control._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 1, own_choice)
    capsys.readouterr()
    assert runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, own_choice) == ""
    assert capsys.readouterr().err == ""


def _skip_pass(tmp_path, case):
    """The real pass of a tab with its own SDXL checkpoint on a Flux main
    model: (script, run, detections, what the host was asked to load)."""
    files = _skip_files(tmp_path)
    tab_file = files.sdxl
    if case == "unsure":
        tab_file = _header_file(tmp_path / "xl-model.ckpt", _SDXL_KEYS)
    data = _ForgeModels(_engine(**_FLUX))
    if case == "a1111":
        data = SimpleNamespace(
            sd_model=type("LatentDiffusion", (), {"__module__": "ldm.models.diffusion.ddpm"})()
        )
    loads, detections = [], []

    def process_images(p2):
        loads.append(p2.override_settings.get("sd_model_checkpoint"))
        return SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")], infotexts=[""])

    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    before = Image.new("RGB", (8, 8), "white")
    pred = SimpleNamespace(preview=before)
    runtime = _load_runtime(
        state=state, shared=SimpleNamespace(
            state=state,
            opts=SimpleNamespace(forge_additional_modules=[files.flux_vae, files.t5]),
        ),
        modules=SimpleNamespace(sd_models=SimpleNamespace(
            model_data=data,
            checkpoint_aliases={"xl-model.safetensors": SimpleNamespace(filename=tab_file)},
        )),
        re=re, time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: detections.append(1) or pred,
        ensure_pil_image=lambda image, _mode: image,
        process_images=process_images,
        NansException=type("NansException", (Exception,), {}),
    )
    runtime._MAIN_FAMILY_SEEN.clear()
    runtime._FILE_FACTS_SEEN.clear()
    runtime._main_model_family()  # the generation started with the main model
    script = runtime.AfterDetailerScript()
    pp = SimpleNamespace(image=before)
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda _p, args, _image: SimpleNamespace(
        init_images=[pp.image], prompt="face", close=lambda: None,
        override_settings=(
            dict(_OWN) if getattr(args, "ad_use_checkpoint", False) else {}
        ),
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [before] * 2
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    class Args(SimpleNamespace):
        def copy(self, update):
            return Args(**{**vars(self), **update})

    def run(p, n, **own):
        args = Args(**{
            "ad_classes_sequential": False, "ad_model_classes": "",
            "ad_model_classes_exclude": False, "ad_class_prompts": "",
            "ad_model": "model.pt", "ad_confidence": 0.3, "ad_use_bbox_mask": False,
            "ad_detection_resolution": 0, "is_mediapipe": lambda: False,
            "ad_use_checkpoint": False, "ad_checkpoint": "Use same checkpoint",
            **own,
        })
        return script._postprocess_image_inner(p, pp, args, n=n)

    return script, run, detections, loads


_OWN_TAB = {"ad_use_checkpoint": True, "ad_checkpoint": "xl-model.safetensors"}


def test_pass_skips_the_tab_and_the_other_tabs_still_run(tmp_path, capsys):
    _script, run, detections, loads = _skip_pass(tmp_path, "forge")
    p = SimpleNamespace(extra_generation_params={})

    # Two pictures of one generation: tab 1 has the checkpoint, tab 2 has none.
    results = [(run(p, 0, **_OWN_TAB), run(p, 1)) for _picture in range(2)]

    # Tab 1 never detected or asked the host for anything; tab 2 did its work.
    assert results == [(False, True), (False, True)]
    assert len(detections) == 2
    assert loads == [None] * 4  # two regions per picture, all of tab 2
    err = capsys.readouterr().err
    assert err.count("[-] ADetailer: tab 1 skipped:") == 1
    assert "tab 2" not in err


def test_pass_skips_every_class_of_a_sequential_tab_with_one_line(tmp_path, capsys):
    script, run, detections, loads = _skip_pass(tmp_path, "forge")
    p = SimpleNamespace(extra_generation_params={})

    done = run(
        p, 0, **_OWN_TAB, ad_classes_sequential=True, ad_model_classes="face,hand",
        ad_mask_merge_invert="None", ad_inpaint_indices="",
    )

    assert done is False
    assert detections == []
    assert loads == []
    assert capsys.readouterr().err.count("[-] ADetailer: tab 1 skipped:") == 1
    assert "tab 1 skipped" in script._ad_family_note


@pytest.mark.parametrize("case", ["a1111", "unsure"])
def test_pass_runs_as_before_on_automatic1111_and_when_unsure(tmp_path, case, capsys):
    # The control: on Forge with the sure combination the same pass is skipped.
    _script, control, _detections, control_loads = _skip_pass(tmp_path / "control", "forge")
    assert control(SimpleNamespace(extra_generation_params={}), 0, **_OWN_TAB) is False
    assert control_loads == []
    capsys.readouterr()

    script, run, detections, loads = _skip_pass(tmp_path, case)

    assert run(SimpleNamespace(extra_generation_params={}), 0, **_OWN_TAB) is True
    assert len(detections) == 1
    assert loads == ["xl-model.safetensors"] * 2
    assert "skipped" not in capsys.readouterr().err
    assert "skipped" not in getattr(script, "_ad_family_note", "")


def test_standalone_run_answer_says_the_tab_was_skipped(tmp_path):
    # "Run ADetailer on an image": the skipped tab is said in the page, not
    # as "nothing detected", and no image comes back (a folder run counts
    # the file as failed, with this answer as its reason).
    runtime, _data, _files = _skip_runtime(tmp_path)
    note = runtime._unloadable_tab_checkpoint(SimpleNamespace(), _own_tab(), 0, _OWN)
    script = _standalone_runtime(tmp_path).AfterDetailerScript()
    script._postprocess_image_inner = lambda *_args, **_kwargs: (
        setattr(script, "_ad_family_note", note), False
    )[-1]

    image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )

    assert image is None
    assert status.startswith("⚠️ ADetailer did not run.")
    assert "The tab was skipped: its checkpoint cannot be loaded with the main" in status
    assert "Use separate VAE with Automatic" in status
    assert "Nothing detected" not in status
    assert "another model family than the main model" not in status
    # The next run, without a skipped tab, does not repeat it.
    script._postprocess_image_inner = lambda *_args, **_kwargs: False
    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )
    assert status.startswith("ℹ️ Nothing detected")


# A region's final prompt that names the same LoRA more than once.


def _lora_note_runtime(monkeypatch, lyco_alias=None, lora_network=True, data=None):
    """_repeated_lora_note on a host whose extra networks cannot be asked,
    or (``lyco_alias`` given) on one that can: True when "lyco" is another
    name of its LoRA network (AUTOMATIC1111), False when it is not (Forge,
    Forge Neo). ``lora_network`` False: the host has no LoRA network.
    ``data``: the host's saved options."""
    monkeypatch.delitem(sys.modules, "modules.extra_networks", raising=False)
    if lyco_alias is not None:
        lora = object()
        monkeypatch.setitem(
            sys.modules,
            "modules.extra_networks",
            SimpleNamespace(
                extra_network_registry={"lora": lora} if lora_network else {},
                extra_network_aliases={"lyco": lora} if lyco_alias else {},
            ),
        )
    db = _StyleDatabase()
    db.styles = {"lit": ("soft light <lora:detail:0.5>", "<lora:detail:0.5>")}
    return _load_script(
        functions={"_repeated_lora_note"}, assigns={"_LORA_NAME_RE"},
        shared=SimpleNamespace(prompt_styles=db),
        opts=SimpleNamespace(data=data or {}),
    )


def _region(prompt, styles=(), negative=""):
    return SimpleNamespace(prompt=prompt, negative_prompt=negative, styles=list(styles))


@pytest.mark.parametrize(
    ("prompt", "listed"),
    [
        ("face, <lora:detail:0.8>, <lora:detail:0.8>", "'detail' (2 times)"),
        # Other weights, and the text encoder and U-Net ones.
        ("<lora:detail:0.8> face <lora:detail:0.3>", "'detail' (2 times)"),
        (
            "<lora:detail:0.8:0.5> face <lora:detail:te=1:unet=0.2> <lora:detail>",
            "'detail' (3 times)",
        ),
        # Each one that is repeated, in the order of the prompt.
        (
            "<lora:skin:1> <lora:detail:1> <lora:eyes:1> <lora:detail:0.5> <lora:skin:1>",
            "'skin' (2 times), 'detail' (2 times)",
        ),
    ],
)
def test_a_lora_named_more_than_once_in_a_regions_prompt_is_said(
    monkeypatch, capsys, prompt, listed
):
    runtime = _lora_note_runtime(monkeypatch)
    line = runtime._repeated_lora_note(SimpleNamespace(), _region(prompt), 1)
    assert line == (
        "[-] ADetailer: tab 2 names the same LoRA more than once in the prompt "
        f"of its detailer pass: {listed}. The WebUI can apply a LoRA once per "
        "tag (a stronger effect). Keep one tag: [PROMPT] and a blank prompt "
        "already bring the main prompt's LoRAs; the append text and the styles "
        "add their own."
    )
    assert capsys.readouterr().out == line + "\n"


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "detailed face",
        "detailed face, <lora:detail:0.8>",
        # Two LoRAs, once each.
        "<lora:detail:0.8> detailed face <lora:skin:0.8>",
        # The host reads names and kinds as written: these are not the same
        # LoRA, or not a LoRA tag at all.
        "<lora:detail:1> <lora:Detail:1>",
        "<lora:detail:1> <LORA:detail:1>",
        "<lora:detail:1> <hypernet:detail:1>",
        "<lora:detail:1> <lora:detail:1",
        "<lora:detail:1> lora:detail:1",
        # A host that cannot be asked: only "lora" tags are sure to load.
        "<lora:detail:1> <lyco:detail:1>",
        "<lyco:detail:1> <lyco:detail:1>",
    ],
)
def test_a_lora_named_once_in_a_regions_prompt_is_not_said(monkeypatch, capsys, prompt):
    runtime = _lora_note_runtime(monkeypatch)
    p = SimpleNamespace()
    assert runtime._repeated_lora_note(p, _region(prompt), 0) == ""
    assert capsys.readouterr().out == ""
    assert not hasattr(p, "_ad_repeated_lora_noted")


@pytest.mark.parametrize(
    ("lyco_alias", "prompt", "said"),
    [
        # AUTOMATIC1111: "lyco" is another name of the LoRA network.
        (True, "<lora:detail:1> <lyco:detail:1>", True),
        (True, "<lyco:detail:1> <lyco:detail:0.5>", True),
        (True, "<lora:detail:1> <lyco:skin:1>", False),
        # Forge, Forge Neo: a "lyco" tag is an unknown network, never loaded.
        (False, "<lora:detail:1> <lyco:detail:1>", False),
        (False, "<lyco:detail:1> <lyco:detail:0.5>", False),
        (False, "<lora:detail:1> <lyco:detail:1> <lora:detail:1>", True),
    ],
)
def test_a_lyco_tag_counts_only_where_the_host_loads_it_as_a_lora(
    monkeypatch, lyco_alias, prompt, said
):
    runtime = _lora_note_runtime(monkeypatch, lyco_alias=lyco_alias)
    line = runtime._repeated_lora_note(SimpleNamespace(), _region(prompt), 0)
    assert bool(line) is said
    if said:
        assert "'detail' (2 times)" in line


def test_no_repeated_lora_note_on_a_host_without_a_lora_network(monkeypatch):
    # The built-in LoRA extension is off: the host loads no LoRA tag.
    runtime = _lora_note_runtime(monkeypatch, lyco_alias=False, lora_network=False)
    region = _region("<lora:detail:1> <lora:detail:1>")
    assert runtime._repeated_lora_note(SimpleNamespace(), region, 0) == ""


def test_the_repeated_lora_note_counts_the_styles_the_host_still_adds(monkeypatch):
    runtime = _lora_note_runtime(monkeypatch)
    # The style "lit" brings <lora:detail:0.5>.
    styled = _region("detailed face <lora:detail:1>", styles=["lit"])
    assert "'detail' (2 times)" in runtime._repeated_lora_note(SimpleNamespace(), styled, 0)
    # The style alone, the tag alone (the pass applied the styles itself and
    # left none), another LoRA.
    for region in (
        _region("detailed face", styles=["lit"]),
        _region("detailed face <lora:detail:1>"),
        _region("detailed face <lora:skin:1>", styles=["lit"]),
    ):
        assert runtime._repeated_lora_note(SimpleNamespace(), region, 0) == ""
    # Styles that cannot be applied here: the prompt alone is read.
    runtime.shared.prompt_styles = None
    assert runtime._repeated_lora_note(SimpleNamespace(), styled, 0) == ""
    twice = _region("<lora:detail:1> face <lora:detail:1>", styles=["lit"])
    assert "'detail' (2 times)" in runtime._repeated_lora_note(SimpleNamespace(), twice, 0)


def test_a_lora_named_twice_in_the_negative_prompt_is_not_said(monkeypatch, capsys):
    # The host loads the LoRA tags of the prompt only: in the negative prompt
    # they stay plain text. The negative part of a style is no different.
    runtime = _lora_note_runtime(monkeypatch)
    region = _region(
        "detailed face", styles=["lit"],
        negative="<lora:detail:1> blurry <lora:detail:1> <lora:skin:1> <lora:skin:1>",
    )
    assert runtime._repeated_lora_note(SimpleNamespace(), region, 0) == ""
    assert capsys.readouterr().out == ""


def test_the_repeated_lora_note_is_said_once_per_generation_tab_and_lora(
    monkeypatch, capsys
):
    runtime = _lora_note_runtime(monkeypatch)
    twice = "<lora:detail:1> face <lora:detail:0.5>"
    p = SimpleNamespace()
    assert "tab 1 names" in runtime._repeated_lora_note(p, _region(twice), 0)
    # The next regions and the next images of the batch: the same p.
    for _ in range(3):
        assert runtime._repeated_lora_note(p, _region(twice), 0) == ""
    # Another tab of the same generation.
    assert "tab 2 names" in runtime._repeated_lora_note(p, _region(twice), 1)
    assert runtime._repeated_lora_note(p, _region(twice), 1) == ""
    # Another LoRA in a later region of the first tab: only that one.
    later = _region(twice + " <lora:skin:1> <lora:skin:1>")
    line = runtime._repeated_lora_note(p, later, 0)
    assert "'skin' (2 times)" in line
    assert "'detail'" not in line
    # The next generation.
    assert "tab 1 names" in runtime._repeated_lora_note(SimpleNamespace(), _region(twice), 0)
    assert capsys.readouterr().out.count("names the same LoRA more than once") == 4


def test_the_repeated_lora_note_is_ascii_and_never_breaks_the_pass(monkeypatch, capsys):
    runtime = _lora_note_runtime(monkeypatch)
    name = "café (soft [light])"
    line = runtime._repeated_lora_note(
        SimpleNamespace(), _region(f"<lora:{name}:1> <lora:{name}:0.4>"), 0
    )
    assert line.isascii()
    assert "'caf\\xe9 (soft [light])' (2 times)" in line
    assert capsys.readouterr().out == line + "\n"
    # A region without a text prompt, a generation that takes no mark.
    assert runtime._repeated_lora_note(SimpleNamespace(), SimpleNamespace(), 0) == ""
    assert runtime._repeated_lora_note(SimpleNamespace(), _region(None), 0) == ""
    assert runtime._repeated_lora_note(None, _region("<lora:a:1> <lora:a:1>"), 0) == ""



# The stable plus.10: a LoRA of a tab's prompt that the WebUI did not apply.


class _LoraParams:
    """The host's ExtraNetworkParams of a tag's text, such as "detail:0.8"."""

    def __init__(self, text):
        self.items = text.split(":")
        self.positional, self.named = [], {}
        for item in self.items:
            parts = item.split("=", 2)
            if len(parts) == 2:
                self.named[parts[0]] = parts[1]
            else:
                self.positional.append(item)


class _HostLoraNetwork:
    """The class of the WebUI's own LoRA network (ExtraNetworkLora)."""


def _lora_host(  # noqa: PLR0913
    monkeypatch, *, a1111, files=("detail",), aliases=None, loaded=(),
    lyco=None, model=None, nunchaku=False,
):
    """A WebUI's LoRA extension (the module ``networks``) after a pass:
    AUTOMATIC1111's (``a1111``, with network_apply_weights and the "lyco"
    alias) or Forge's. ``files``: the LoRA files it lists; ``loaded``: what
    the pass loaded; ``model``: the model loaded now."""
    lora = _HostLoraNetwork()
    nets = SimpleNamespace(
        extra_network_lora=lora,
        available_networks={name: object() for name in files},
        available_network_aliases={
            **{name: object() for name in files}, **(aliases or {}),
        },
        forbidden_network_aliases={"none"},
        loaded_networks=list(loaded),
    )
    if a1111:
        nets.network_apply_weights = lambda *_args: None
    monkeypatch.setitem(sys.modules, "networks", nets)
    monkeypatch.setitem(
        sys.modules,
        "modules.extra_networks",
        SimpleNamespace(
            extra_network_registry={"lora": lora},
            extra_network_aliases={"lyco": lora} if (a1111 if lyco is None else lyco) else {},
        ),
    )
    monkeypatch.setitem(
        sys.modules, "modules.sd_models",
        SimpleNamespace(model_data=SimpleNamespace(sd_model=model)),
    )
    monkeypatch.setitem(
        sys.modules, "backend.args",
        SimpleNamespace(dynamic_args=SimpleNamespace(nunchaku=nunchaku)),
    )
    return nets


def _lora_pass(**tags):
    """The p2 of a region whose final prompt the host read as ``tags``:
    kind -> the texts of its tags."""
    return SimpleNamespace(extra_network_data={
        kind: [_LoraParams(text) for text in texts] for kind, texts in tags.items()
    })


def _loaded_lora(name, modules=None, bundle=None):
    """A LoRA in the host's loaded_networks, as the prompt named it."""
    return SimpleNamespace(
        mentioned_name=name, modules={} if modules is None else modules,
        bundle_embeddings=bundle or {},
    )


def _unapplied_runtime():
    return _load_script(
        functions={"_unapplied_lora_note", "_pass_model"}, assigns={"_MODEL_OVERRIDES"}
    )


_NO_SUCH_LORA = (
    "[-] ADetailer: tab {}: the WebUI found no LoRA named 'flux_face' for the "
    "prompt of its detailer pass, so the pass ran without it. Use the name or "
    "the alias the Lora tab of the WebUI shows."
)


@pytest.mark.parametrize("a1111", [True, False])
def test_a_lora_of_a_tabs_prompt_that_the_webui_did_not_find_is_said(
    monkeypatch, capsys, a1111
):
    # A LoRA name that the WebUI finds neither as a file nor as an alias was
    # skipped by the detailer pass without a word in the console (on
    # AUTOMATIC1111 only with a setting that is off by default).
    _lora_host(monkeypatch, a1111=a1111, loaded=[_loaded_lora("detail", {"layer": 1})])
    note = _unapplied_runtime()._unapplied_lora_note
    p = SimpleNamespace()

    line = note(p, _lora_pass(lora=["detail:1", "flux_face:0.8"]), 0)

    assert line == _NO_SUCH_LORA.format(1)
    assert capsys.readouterr().out == line + "\n"
    # Once per generation, tab and LoRA in the console, but given back every
    # time, for the status of "Run ADetailer on an image".
    assert note(p, _lora_pass(lora=["flux_face:0.8"]), 0) == line
    assert capsys.readouterr().out == ""
    assert note(p, _lora_pass(lora=["flux_face:0.8"]), 1) == _NO_SUCH_LORA.format(2)
    assert capsys.readouterr().out == _NO_SUCH_LORA.format(2) + "\n"
    # A new generation says it again.
    note(SimpleNamespace(), _lora_pass(lora=["flux_face:0.8"]), 0)
    assert capsys.readouterr().out == line + "\n"


def test_a_lora_found_by_its_alias_or_with_weight_0_is_not_said(monkeypatch, capsys):
    _lora_host(
        monkeypatch, a1111=True, aliases={"Pretty": object()},
        loaded=[_loaded_lora("Pretty", {"layer": 1})],
    )
    note = _unapplied_runtime()._unapplied_lora_note
    assert note(SimpleNamespace(), _lora_pass(lora=["Pretty:1"]), 0) == ""
    # Both weights 0: the tag asks for nothing, even with no such LoRA.
    assert note(SimpleNamespace(), _lora_pass(lora=["gone:0", "gone:te=0:unet=0"]), 0) == ""
    assert note(SimpleNamespace(), _lora_pass(lora=["gone:0:0"]), 0) == ""
    assert capsys.readouterr().out == ""


def test_a_lora_named_with_its_folder_is_told_to_drop_the_folder(monkeypatch):
    # The WebUI looks a LoRA up by its file name without folders, or its alias.
    _lora_host(monkeypatch, a1111=False)
    line = _unapplied_runtime()._unapplied_lora_note(
        SimpleNamespace(), _lora_pass(lora=["faces/flux_face:1"]), 1
    )
    assert line.startswith("[-] ADetailer: tab 2: the WebUI found no LoRA named 'faces/flux_face'")
    assert line.endswith("Use the name or the alias the Lora tab of the WebUI shows, without its folder.")


@pytest.mark.parametrize(
    ("a1111", "tag"),
    [
        (True, "gone:abc"), (False, "gone:abc"), (True, "gone:1:x"),
        (False, "gone:te=x"),
        # AUTOMATIC1111 does not read "@" as a weight, nor a "dyn" that is
        # not a number.
        (True, "gone:@"), (True, "gone:1:1:x"), (True, "gone:1:dyn=x"),
    ],
)
def test_no_lora_note_when_the_webui_could_not_read_a_weight(monkeypatch, capsys, a1111, tag):
    # The host stops on that error itself, and its LoRAs are those of before.
    _lora_host(monkeypatch, a1111=a1111)
    note = _unapplied_runtime()._unapplied_lora_note
    assert note(SimpleNamespace(), _lora_pass(lora=[tag, "flux_face:1"]), 0) == ""
    assert capsys.readouterr().out == ""


def test_forge_reads_an_at_sign_as_a_text_encoder_weight_of_0(monkeypatch):
    _lora_host(monkeypatch, a1111=False)
    note = _unapplied_runtime()._unapplied_lora_note
    assert note(SimpleNamespace(), _lora_pass(lora=["flux_face:@"]), 0) == ""
    assert "'flux_face'" in note(SimpleNamespace(), _lora_pass(lora=["flux_face:@:1"]), 0)


@pytest.mark.parametrize("a1111", [True, False])
def test_no_lora_note_without_extra_networks_or_for_a_file_the_webui_lists(monkeypatch, a1111):
    _lora_host(monkeypatch, a1111=a1111, files=("detail", "flux_face"))
    note = _unapplied_runtime()._unapplied_lora_note
    # A listed file that did not load: the WebUI tells it itself.
    assert note(SimpleNamespace(), _lora_pass(lora=["flux_face:1"]), 0) == ""
    # A pass without extra networks, or without tags.
    region = _lora_pass(lora=["gone:1"])
    region.disable_extra_networks = True
    assert note(SimpleNamespace(), region, 0) == ""
    assert note(SimpleNamespace(), SimpleNamespace(extra_network_data={}), 0) == ""
    assert note(SimpleNamespace(), SimpleNamespace(), 0) == ""
    # A tag in the negative prompt is never read by the host, so never here.


def test_a_lyco_tag_or_a_lora_kind_in_capitals_is_said_where_the_webui_skips_it(
    monkeypatch, capsys
):
    # Forge and Forge Neo read no <lyco:...> tags, and no WebUI reads a kind
    # written in capitals: the tag was skipped without a word.
    _lora_host(monkeypatch, a1111=False)
    note = _unapplied_runtime()._unapplied_lora_note
    line = note(SimpleNamespace(), _lora_pass(lyco=["detail:1"], Lora=["detail:0.7"], hypernet=["x:1"]), 0)
    assert line.splitlines() == [
        "[-] ADetailer: tab 1: this WebUI does not read <lyco:...> tags, so "
        "'detail' in the prompt of its detailer pass was not applied. Write "
        "<lora:name:weight> instead.",
        "[-] ADetailer: tab 1: this WebUI does not read <Lora:...> tags, so "
        "'detail' in the prompt of its detailer pass was not applied. Write "
        "<lora:name:weight> instead.",
    ]
    assert capsys.readouterr().out == line + "\n"
    assert note(SimpleNamespace(), _lora_pass(LYCO=["detail:0"]), 0) == ""
    # AUTOMATIC1111 reads <lyco:...> as a LoRA tag, but not <Lora:...>.
    _lora_host(monkeypatch, a1111=True, loaded=[_loaded_lora("detail", {"layer": 1})])
    assert note(SimpleNamespace(), _lora_pass(lyco=["detail:1"]), 0) == ""
    assert "<Lora:...> tags" in note(SimpleNamespace(), _lora_pass(Lora=["detail:1"]), 0)


_DID_NOT_FIT = (
    "[-] ADetailer: tab 1: the WebUI loaded 'flux_face' from the prompt of its "
    "detailer pass but did not apply it: it does not fit the checkpoint of the "
    "pass, likely a LoRA made for another model family (for example a Flux "
    "LoRA on an SDXL checkpoint). Use a LoRA made for that checkpoint."
)


def test_automatic1111_says_a_lora_none_of_whose_keys_fit_the_model(monkeypatch, capsys):
    # AUTOMATIC1111 keeps such a LoRA loaded, with no layer, and says nothing.
    _lora_host(
        monkeypatch, a1111=True, files=("flux_face", "detail", "words"),
        loaded=[
            _loaded_lora("flux_face"), _loaded_lora("detail", {"layer": 1}),
            _loaded_lora("words", bundle={"word": object()}),
        ],
    )
    note = _unapplied_runtime()._unapplied_lora_note
    line = note(SimpleNamespace(), _lora_pass(lora=["flux_face:1", "detail:1", "words:1"]), 0)
    assert line == _DID_NOT_FIT
    assert capsys.readouterr().out == line + "\n"
    # A LoRA with layers, or with only embeddings, or at weight 0: nothing.
    assert note(SimpleNamespace(), _lora_pass(lora=["detail:1", "words:1", "flux_face:0"]), 0) == ""
    # A model with Forge's objects is not read as AUTOMATIC1111's.
    model = _forge_lora_model(applied=False)
    _lora_host(
        monkeypatch, a1111=True, files=("flux_face",),
        loaded=[_loaded_lora("flux_face")], model=model,
    )
    assert note(SimpleNamespace(), _lora_pass(lora=["flux_face:1"]), 0, model) == ""


def _forge_lora_model(*, applied):
    """A Forge model after a pass: its U-Net patched by a LoRA, or still
    its own when no LoRA of the pass was applied."""
    original = SimpleNamespace(unet=object(), clip=object())
    after = SimpleNamespace(unet=object() if applied else original.unet, clip=original.clip)
    return SimpleNamespace(
        forge_objects_original=original, forge_objects_after_applying_lora=after
    )


@pytest.mark.parametrize(
    ("applied", "override", "same", "nunchaku", "said"),
    [
        (False, {}, True, False, True),
        # A LoRA of the pass was applied: Forge does not say which one.
        (True, {}, True, False, False),
        # The pass ran on another model and the WebUI put the main one back.
        (False, {"sd_model_checkpoint": "other.safetensors"}, True, False, False),
        (False, {"sd_vae": "other-vae.safetensors"}, True, False, False),
        (False, {"forge_additional_modules": ["te.safetensors"]}, True, False, False),
        (False, {}, False, False, False),
        # Nunchaku applies a LoRA without cloning the model.
        (False, {}, True, True, False),
    ],
)
def test_forge_says_a_lora_only_when_no_lora_of_the_pass_was_applied(
    monkeypatch, applied, override, same, nunchaku, said
):
    # Forge and Forge Neo load every listed LoRA before they know whether it
    # fits; one that does not fit leaves the model's U-Net and text encoder
    # as they were. Classic Forge's LoRAs keep an empty, unused "modules".
    model = _forge_lora_model(applied=applied)
    _lora_host(
        monkeypatch, a1111=False, files=("flux_face",),
        loaded=[_loaded_lora("flux_face")], model=model, nunchaku=nunchaku,
    )
    region = _lora_pass(lora=["flux_face:1"])
    region.override_settings = override
    line = _unapplied_runtime()._unapplied_lora_note(
        SimpleNamespace(), region, 0, model if same else _forge_lora_model(applied=False)
    )
    assert (line == _DID_NOT_FIT) is said
    if not said:
        assert line == ""
    # Without the model the pass started with, nothing either.
    assert _unapplied_runtime()._unapplied_lora_note(SimpleNamespace(), region, 0) == ""


def test_no_lora_note_on_a_webui_whose_lora_network_is_not_its_own(monkeypatch, capsys):
    note = _unapplied_runtime()._unapplied_lora_note
    region = _lora_pass(lora=["flux_face:1"])
    for module in ("networks", "modules.extra_networks"):
        _lora_host(monkeypatch, a1111=True)
        monkeypatch.delitem(sys.modules, module)
        assert note(SimpleNamespace(), region, 0) == ""
    nets = _lora_host(monkeypatch, a1111=True)
    nets.extra_network_lora = None
    assert note(SimpleNamespace(), region, 0) == ""
    # Another extension registered its own "lora" network.
    _lora_host(monkeypatch, a1111=True)
    sys.modules["modules.extra_networks"].extra_network_registry["lora"] = object()
    assert note(SimpleNamespace(), region, 0) == ""
    # A host whose lists cannot be read: nothing, and no error.
    nets = _lora_host(monkeypatch, a1111=False)
    nets.loaded_networks = 42
    assert note(SimpleNamespace(), region, 0) == ""
    assert note(SimpleNamespace(), SimpleNamespace(extra_network_data={"lora": [None]}), 0) == ""
    assert capsys.readouterr().out == ""


def test_the_unapplied_lora_note_is_ascii(monkeypatch, capsys):
    _lora_host(monkeypatch, a1111=False)
    line = _unapplied_runtime()._unapplied_lora_note(
        SimpleNamespace(), _lora_pass(lora=["caf\xe9:1"]), 0
    )
    assert "'caf\\xe9'" in line
    assert line.isascii()
    assert capsys.readouterr().out.isascii()


def test_the_unapplied_lora_note_is_said_once_for_a_folder_batch(monkeypatch, capsys):
    # A folder batch of "Run ADetailer on an image" shares one set for all
    # its pictures, the one of the repeated LoRA note.
    _lora_host(monkeypatch, a1111=False)
    note = _unapplied_runtime()._unapplied_lora_note
    shared_set = {(0, "flux_face")}  # the repeated LoRA note's own entry
    lines = [
        note(SimpleNamespace(_ad_repeated_lora_noted=shared_set), _lora_pass(lora=["flux_face:1"]), 0)
        for _picture in range(3)
    ]
    assert lines == [_NO_SUCH_LORA.format(1)] * 3
    assert capsys.readouterr().out == _NO_SUCH_LORA.format(1) + "\n"
    assert ("missing", 0, "flux_face") in shared_set


def _lora_region_pass(monkeypatch, fail=None, regions=3):
    """The real region loop of a tab whose prompt names a LoRA the WebUI
    does not find; ``fail``: "nan" for the first region, "error" for each
    one. The script and its p."""
    _lora_host(monkeypatch, a1111=True)
    nans = type("NansException", (Exception,), {})
    calls = []

    def process_images(p2):
        calls.append(p2)
        p2.extra_network_data = {"lora": [_LoraParams("flux_face:0.8")]}
        if fail == "error" or (fail == "nan" and len(calls) == 1):
            raise (nans if fail == "nan" else RuntimeError)("the pass failed")
        return SimpleNamespace(images=[Image.new("RGB", (8, 8), "red")], infotexts=[""])

    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    before = Image.new("RGB", (8, 8), "white")
    pred = SimpleNamespace(preview=before)
    runtime = _load_runtime(
        state=state, shared=SimpleNamespace(state=state, opts=SimpleNamespace()),
        modules=SimpleNamespace(sd_models=SimpleNamespace(model_data=SimpleNamespace(sd_model=None))),
        re=re, time=time, copy=copy, get_i=lambda _p: 0, ordinal=str,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda image, _mode: image,
        process_images=process_images,
        NansException=nans,
    )
    script = runtime.AfterDetailerScript()
    pp = SimpleNamespace(image=before)
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[pp.image], prompt="face <lora:flux_face:0.8>", close=lambda: None,
        denoising_strength=0.4, width=8, height=8,
    )
    script.get_prompt = lambda *_args: (["face <lora:flux_face:0.8>"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [before] * regions
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None
    args = _PassArgs(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
        ad_use_checkpoint=False,
    )
    p = SimpleNamespace(extra_generation_params={})
    result = script._postprocess_image_inner(p, pp, args)
    return script, result, calls


def test_the_region_loop_says_an_unapplied_lora_once_after_a_region_that_ran(
    monkeypatch, capsys
):
    script, result, calls = _lora_region_pass(monkeypatch)
    assert result is True
    assert len(calls) == 3
    out = capsys.readouterr().out
    assert out.count(_NO_SUCH_LORA.format(1)) == 1
    assert script._ad_lora_note == _NO_SUCH_LORA.format(1)
    # After a region that failed with a NaN error, the next one says it.
    script, _result, _calls = _lora_region_pass(monkeypatch, fail="nan")
    assert capsys.readouterr().out.count(_NO_SUCH_LORA.format(1)) == 1
    # Not after a region that failed: the host's LoRAs are not those of a
    # pass that failed.
    script, _result, calls = _lora_region_pass(monkeypatch, fail="error")
    assert len(calls) == 3
    assert "found no LoRA" not in capsys.readouterr().out
    assert not getattr(script, "_ad_lora_note", "")


_LORA_STATUS = " ⚠️ A LoRA in the tab's prompt was not applied by the WebUI (see console)."


def test_standalone_run_answer_says_a_lora_was_not_applied(tmp_path):
    # "Run ADetailer on an image" answers in the page: the warning is there
    # in short, and the next run without it no longer says it.
    script = _standalone_runtime(tmp_path).AfterDetailerScript()
    notes = [_NO_SUCH_LORA.format(1), ""]

    def inner(_p, _pp, _args, n=0):
        note = notes.pop(0)
        if note:
            script._ad_lora_note = note
        return True

    script._postprocess_image_inner = inner

    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )
    assert status.startswith("✅ ADetailer pass complete.")
    assert status.endswith(_LORA_STATUS)
    _image, status = script.run_detailer_on_image(
        Image.new("RGB", (64, 64)), SimpleNamespace(), save=False
    )
    assert status.startswith("✅ ADetailer pass complete.")
    assert "LoRA" not in status


_LORA_MAIN = "1girl, green eyes, <lora:detail:0.8>"


def _repeated_lora_pass(  # noqa: PLR0913
    monkeypatch, *, main=_LORA_MAIN, typed=None, classes=("face", "face"), styles=(),
    images=1, p=None, n=0, **options,
):
    """The detailer passes of one tab on the ``images`` pictures of a
    generation, with the real get_prompt, [CLASS=...] blocks, style step and
    region loop: the prompt and styles each region was generated with, and
    the generation's p (give it back as ``p`` for another tab)."""
    from adetailer.args import ADetailerArgs

    monkeypatch.delitem(sys.modules, "modules.extra_networks", raising=False)
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    image = Image.new("RGB", (8, 8), "white")
    mask = Image.new("L", (8, 8), 255)
    nans = type("NansException", (Exception,), {})
    db = _StyleDatabase()
    db.styles = {"lit": ("soft light <lora:detail:0.5>", "")}
    host_opts = SimpleNamespace(data={})
    sent = []

    def process_images(p2):
        sent.append((p2.prompt, p2.negative_prompt, list(p2.styles or [])))
        return SimpleNamespace(images=[image])

    runtime = _load_script(
        methods=_INLINE_PROMPT_METHODS | {"_postprocess_image_inner"},
        functions=_INLINE_PROMPT_FUNCTIONS,
        assigns=_INLINE_PROMPT_ASSIGNS,
        state=state,
        shared=SimpleNamespace(state=state, prompt_styles=db, opts=host_opts),
        opts=host_opts,
        scripts=SimpleNamespace(scripts_data=[]),
        time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: [c.strip() for c in text.split(",") if c.strip()],
        is_skip_img2img=lambda _p: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: SimpleNamespace(
            preview=image, bboxes=[], class_names=list(classes)
        ),
        ensure_pil_image=lambda im, _mode: im,
        process_images=process_images,
        NansException=nans,
        ordinal=str,
    )
    script = runtime.AfterDetailerScript()
    script.ultralytics_device = "cpu"
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[image], prompt="", negative_prompt="", styles=list(styles),
        close=lambda: None, denoising_strength=0.4, width=512, height=512,
    )
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda _p, pred, _args: [mask] * len(pred.class_names)
    script.save_image = lambda *_args, **_kwargs: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    if p is None:
        p = SimpleNamespace(
            prompt=main if typed is None else typed, negative_prompt="",
            styles=list(styles),
            all_prompts=[db.apply_styles_to_prompt(main, styles)],
            all_negative_prompts=[""], extra_generation_params={},
        )
    args = ADetailerArgs(ad_model="face_yolov8n.pt", **options)
    for _ in range(images):
        assert script._postprocess_image_inner(
            p, SimpleNamespace(image=image), args, n=n
        ) is True
    return sent, p


_SAID = "names the same LoRA more than once"


def _a_repeated_lora_is_said(monkeypatch, capsys, p):
    """The same generation, in the same tab, does say a LoRA that a prompt
    names twice: a pass that said nothing had nothing to say."""
    _repeated_lora_pass(
        monkeypatch, p=p, ad_prompt="detailed face <lora:skin:1> <lora:skin:0.5>"
    )
    out = capsys.readouterr().out
    assert out.count(_SAID) == 1
    assert "'skin' (2 times)" in out


@pytest.mark.parametrize(
    "tab",
    [
        # The tab's own tag next to the one the main prompt text brings.
        {"ad_prompt": "[PROMPT], detailed face <lora:detail:1>"},
        {"ad_prompt": "[PROMPT], detailed face <lora:detail:1>", "ad_use_main_loras": True},
        # Only "-" words: the main prompt's LoRA tags all come along.
        {"ad_prompt": "[PROMPT=-dress], <lora:detail:1>"},
        # A blank prompt is the main prompt, and the append text adds to it.
        {"ad_prompt_append": "<lora:detail:0.4>"},
        {"ad_prompt": "[PROMPT]", "ad_prompt_append": "<lora:detail:0.4>"},
        # The block of the class of these regions.
        {"ad_prompt": "[PROMPT], [CLASS=face]<lora:detail:1>[/CLASS]"},
        # Written twice in the tab itself.
        {"ad_prompt": "detailed face <lora:skin:1>, <lora:skin:0.5>"},
    ],
)
def test_the_pass_says_a_lora_its_final_prompt_names_twice(monkeypatch, capsys, tab):
    sent, _p = _repeated_lora_pass(monkeypatch, **tab)
    out = capsys.readouterr().out
    # Two regions, one line; the prompts go to the host as they were.
    assert out.count(_SAID) == 1
    assert "[-] ADetailer: tab 1 names" in out
    name = "skin" if "skin" in tab.get("ad_prompt", "") else "detail"
    assert f"'{name}' (2 times)" in out
    assert len(sent) == 2
    for prompt, _negative, _styles in sent:
        assert prompt.count(f"<lora:{name}:") == 2


@pytest.mark.parametrize(
    "tab",
    [
        # A blank prompt is the main prompt: its LoRA once.
        {},
        {"ad_use_main_loras": True},
        # The tab's own prompt replaces the main one: the LoRA written in
        # both is in the pass once, also with "Use LoRAs from main prompt".
        {"ad_prompt": "detailed face <lora:detail:1>"},
        {"ad_prompt": "detailed face <lora:detail:1>", "ad_use_main_loras": True},
        {"ad_prompt": "detailed face", "ad_use_main_loras": True},
        {"ad_prompt": "detailed face", "ad_prompt_append": "<lora:detail:0.4>"},
        # Two different LoRAs.
        {"ad_prompt": "[PROMPT], detailed face <lora:skin:1>"},
        # A plain word: the main prompt's LoRA tags do not come along.
        {"ad_prompt": "[PROMPT=eyes], <lora:detail:1>"},
        # "Strip LoRAs" leaves none.
        {"ad_prompt": "[PROMPT], <lora:detail:1>", "ad_strip_loras": True},
        # The negative prompt's tags are never loaded.
        {"ad_negative_prompt": "<lora:detail:1>, <lora:detail:1>"},
        {"ad_negative_prompt": "[PROMPT], <lora:detail:1>"},
        # [SEP]: each region has its own prompt, the LoRA once in each.
        {"ad_prompt": "detailed face <lora:detail:1> [SEP] detailed eyes <lora:detail:0.5>"},
        # The block of another class is not in these regions' prompt.
        {"ad_prompt": "[PROMPT], [CLASS=hand]<lora:detail:1>[/CLASS]"},
        {
            "ad_prompt": (
                "[CLASS=face]detailed face <lora:detail:1>[/CLASS]"
                "[CLASS=hand]detailed hand <lora:detail:0.5>[/CLASS]"
            ),
        },
    ],
)
def test_the_pass_says_nothing_when_its_final_prompt_names_each_lora_once(
    monkeypatch, capsys, tab
):
    sent, p = _repeated_lora_pass(monkeypatch, **tab)
    assert len(sent) == 2
    assert _SAID not in capsys.readouterr().out
    assert not hasattr(p, "_ad_repeated_lora_noted")
    for prompt, _negative, _styles in sent:
        assert prompt.count("<lora:detail:") <= 1
    _a_repeated_lora_is_said(monkeypatch, capsys, p)


def test_the_pass_says_the_repeated_lora_of_the_sep_part_that_has_it(monkeypatch, capsys):
    # The first region gets its own text, the second one the main prompt too.
    sent, _p = _repeated_lora_pass(
        monkeypatch,
        ad_prompt="detailed face <lora:detail:1> [SEP] [PROMPT], <lora:detail:1>",
    )
    assert [prompt.count("<lora:detail:") for prompt, *_rest in sent] == [1, 2]
    assert capsys.readouterr().out.count(_SAID) == 1


def test_the_pass_says_a_repeated_lora_once_per_generation_and_tab(monkeypatch, capsys):
    tab = {"ad_prompt": "[PROMPT], <lora:detail:1>"}
    # Three images of a batch, two regions each.
    sent, p = _repeated_lora_pass(monkeypatch, images=3, **tab)
    assert len(sent) == 6
    out = capsys.readouterr().out
    assert out.count(_SAID) == 1
    assert "tab 1 names" in out
    # The second tab of the same generation, then the first one again.
    _repeated_lora_pass(monkeypatch, p=p, n=1, **tab)
    out = capsys.readouterr().out
    assert out.count(_SAID) == 1
    assert "tab 2 names" in out
    _repeated_lora_pass(monkeypatch, p=p, n=0, **tab)
    assert _SAID not in capsys.readouterr().out
    # The next generation says it again.
    _repeated_lora_pass(monkeypatch, **tab)
    assert capsys.readouterr().out.count(_SAID) == 1


@pytest.mark.parametrize(
    ("tab", "typed", "main", "said"),
    [
        # The styles give the main prompt back: the pass takes the prompt as
        # typed and the host adds the style once.
        ({}, None, "1girl", False),
        ({"ad_prompt": "[PROMPT], detailed face"}, None, "1girl", False),
        ({"ad_prompt": "detailed face"}, None, "1girl", False),
        ({"ad_use_main_loras": True}, None, "1girl", False),
        ({"ad_prompt": "detailed face", "ad_use_main_loras": True}, None, "1girl", False),
        # The style's LoRA, written in the tab too.
        ({"ad_prompt": "detailed face <lora:detail:1>"}, None, "1girl", True),
        (
            {"ad_prompt": "detailed face <lora:detail:1>", "ad_strip_loras": True},
            None, "1girl", False,
        ),
        # The main prompt was drawn by another extension (the "wildcards"
        # one, then Dynamic Prompts, which leaves the styled text in
        # p.prompt): the pass takes it without the style, which the host
        # adds once.
        ({}, "1girl, __eyecolor__ eyes", "1girl, green eyes", False),
        ({"ad_prompt": "[PROMPT]"}, "1girl, __eyecolor__ eyes", "1girl, green eyes", False),
        ({}, "1girl, soft light <lora:detail:0.5>", "1girl", False),
        (
            {"ad_use_main_loras": True},
            "1girl, __eyecolor__ eyes, soft light <lora:detail:0.5>", "1girl, green eyes",
            False,
        ),
    ],
)
def test_the_pass_counts_the_lora_of_a_style(monkeypatch, capsys, tab, typed, main, said):
    sent, p = _repeated_lora_pass(
        monkeypatch, main=main, typed=typed, styles=["lit"], **tab
    )
    assert len(sent) == 2
    assert capsys.readouterr().out.count(_SAID) == (1 if said else 0)
    if typed is not None:
        # The region's prompt as the host styles it: the image's own.
        for prompt, _negative, styles in sent:
            assert styles == ["lit"]
            assert f"{prompt}, soft light <lora:detail:0.5>" == p.all_prompts[0]
    _a_repeated_lora_is_said(monkeypatch, capsys, p)


@pytest.mark.parametrize(
    ("tab", "said"),
    [
        # The value of the shared wildcard next to the main prompt's.
        ({"ad_prompt": "[PROMPT], __look__"}, True),
        # Alone, also with "Use LoRAs from main prompt": once.
        ({"ad_prompt": "__look__, detailed face"}, False),
        ({"ad_prompt": "__look__, detailed face", "ad_use_main_loras": True}, False),
    ],
)
def test_the_pass_counts_the_lora_of_a_reused_wildcard_value(
    monkeypatch, capsys, tab, said
):
    sent, p = _repeated_lora_pass(
        monkeypatch, typed="1girl, __look__",
        main="1girl, <lora:detail:0.8> sharp focus", **tab,
    )
    assert capsys.readouterr().out.count(_SAID) == (1 if said else 0)
    for prompt, *_rest in sent:
        assert prompt.count("<lora:detail:") == (2 if said else 1)
    _a_repeated_lora_is_said(monkeypatch, capsys, p)


# Dynamic Prompts in the pass: it keeps one branch of a {a|b} block.

_WITH_DYNAMIC_PROMPTS = ["dynamic_prompting", "wildcards"]


@pytest.mark.parametrize(
    ("prompt", "listed"),
    [
        # One of the two tags is kept: the LoRA is in the prompt once.
        ("{<lora:detail:0.4>|<lora:detail:0.8>} face", ""),
        ("{<lora:detail:0.4>|<lora:detail:0.8>|<lora:detail:1>} face", ""),
        ("{0.3::<lora:detail:0.4>|0.7::<lora:detail:0.8>} face", ""),
        ("{<lora:detail:0.4>|<lora:detail:0.8>} face, {<lora:skin:1>|<lora:skin:0.5>}", ""),
        # Next to a tag outside the block: twice whatever branch is kept.
        ("<lora:detail:1> {<lora:detail:0.4>|<lora:detail:0.8>}", "'detail' (2 times)"),
        ("{<lora:detail:1>} face <lora:detail:0.5>", "'detail' (2 times)"),
        # Only some branches hold it: once or twice, so nothing is said.
        ("<lora:detail:1> {<lora:detail:0.4>|soft light}", ""),
        # Twice in every branch, twice in one only.
        (
            "{<lora:detail:1> <lora:detail:0.5>|<lora:detail:0.3>, <lora:detail:0.2>}",
            "'detail' (2 times)",
        ),
        ("{<lora:detail:1> <lora:detail:0.5>|<lora:detail:1>}", ""),
        # Two blocks, each with the LoRA in every branch.
        (
            "{<lora:detail:0.4>|<lora:detail:0.8>} {<lora:detail:1>|<lora:detail:0.2>}",
            "'detail' (2 times)",
        ),
        # Outside the blocks every tag counts, as without Dynamic Prompts.
        ("<lora:detail:1> face <lora:detail:0.5>, {red|blue} eyes", "'detail' (2 times)"),
        (
            "<lora:skin:1> <lora:skin:1> {<lora:detail:1>|<lora:detail:1>}",
            "'skin' (2 times)",
        ),
        # Not sure, so nothing is counted there: a block that can keep two
        # branches, a block inside another, a variable, a wrap, an open block.
        ("{2$$<lora:detail:0.4>|<lora:detail:0.8>|soft light}", ""),
        ("<lora:detail:1> {2$$<lora:detail:0.4>|<lora:detail:0.8>}", ""),
        ("<lora:detail:1> {1-2$$ and $$<lora:detail:0.4>|<lora:detail:0.8>}", ""),
        ("{<lora:detail:1>|{<lora:detail:0.4>|soft} <lora:detail:1>}", ""),
        ("<lora:detail:1> {{<lora:detail:0.4>|<lora:detail:0.8>}}", ""),
        ("${look=<lora:detail:1>} ${look} face <lora:detail:1>", ""),
        ("%{<lora:detail:1> $$ face} <lora:detail:1>", ""),
        ("<lora:detail:1> {<lora:detail:0.4>|<lora:detail:0.8>", ""),
    ],
)
def test_the_branches_of_a_dynamic_prompts_block_are_not_added_up(
    monkeypatch, capsys, prompt, listed
):
    # "{<lora:detail:0.4>|<lora:detail:0.8>} face" was said to name the LoRA
    # 2 times, while Dynamic Prompts, run in the pass, keeps one of the two.
    runtime = _lora_note_runtime(monkeypatch)
    runner = _PassRunner(_WITH_DYNAMIC_PROMPTS)
    line = runtime._repeated_lora_note(SimpleNamespace(), _region(prompt), 0, runner)
    if not listed:
        assert line == ""
        assert capsys.readouterr().out == ""
        return
    assert f"detailer pass: {listed}. The WebUI" in line


@pytest.mark.parametrize(
    "names", [None, ["wildcards"], [], "another"],
    ids=["no-runner", "wildcards-only", "no-scripts", "another-runner"],
)
def test_a_block_is_plain_text_for_a_pass_without_dynamic_prompts(monkeypatch, names):
    # Unchanged: without Dynamic Prompts among the scripts of the pass the
    # host reads both tags, so they are both counted.
    runtime = _lora_note_runtime(monkeypatch)
    runner = _PassRunner(names) if isinstance(names, list) else names and SimpleNamespace()
    region = _region("{<lora:detail:0.4>|<lora:detail:0.8>} face")
    line = runtime._repeated_lora_note(SimpleNamespace(), region, 0, runner)
    assert "'detail' (2 times)" in line
    assert "'detail' (2 times)" in runtime._repeated_lora_note(SimpleNamespace(), region, 0)


def test_a_block_brought_by_a_style_is_read_as_a_block_too(monkeypatch):
    runtime = _lora_note_runtime(monkeypatch)
    runtime.shared.prompt_styles.styles = {
        "lit": ("{<lora:detail:0.5>|soft light}", ""),
        "sharp": ("{<lora:detail:0.5>|<lora:detail:1>}", ""),
    }
    runner = _PassRunner(_WITH_DYNAMIC_PROMPTS)
    for styles, said in ((["lit"], False), (["sharp"], True)):
        region = _region("face <lora:detail:1>", styles=styles)
        line = runtime._repeated_lora_note(SimpleNamespace(), region, 0, runner)
        assert ("'detail' (2 times)" in line) is said


def test_dynamic_prompts_own_variant_marker_is_not_guessed(monkeypatch):
    # Settings > Dynamic Prompts can change the marker of its blocks: with
    # that marker in the prompt nothing is said; without it, "{" is plain
    # text there and every tag counts.
    runtime = _lora_note_runtime(monkeypatch, data={"dp_parser_variant_start": " [[ "})
    runner = _PassRunner(_WITH_DYNAMIC_PROMPTS)
    own = _region("[[<lora:detail:0.4>|<lora:detail:0.8>]] <lora:skin:1> <lora:skin:1>")
    assert runtime._repeated_lora_note(SimpleNamespace(), own, 0, runner) == ""
    braces = _region("{<lora:detail:0.4>|<lora:detail:0.8>} face")
    line = runtime._repeated_lora_note(SimpleNamespace(), braces, 0, runner)
    assert "'detail' (2 times)" in line
    # The default marker written out in the option: as without the option.
    runtime = _lora_note_runtime(monkeypatch, data={"dp_parser_variant_start": "{"})
    assert runtime._repeated_lora_note(SimpleNamespace(), braces, 0, runner) == ""


@pytest.mark.parametrize(
    ("prompt", "listed"),
    [
        # Each tag draws its own name: two LoRAs, or the same one twice.
        ("<lora:{detail|skin}:1> face <lora:{eyes|hands}:0.5>", ""),
        ("<lora:{detail|skin}:1> face <lora:{detail|skin}:0.5>", ""),
        ("<lora:de{tail|pth}:1> face <lora:de{tail|pth}:1>", ""),
        ("<lora:__style__:1> face <lora:__style__:0.5>", ""),
        ("{<lora:__style__:1>|<lora:__style__:0.5>} <lora:__style__:1>", ""),
        # A name that is sure, next to them, still counts.
        (
            "<lora:__style__:1> <lora:detail:1> <lora:{skin|eyes}:1> <lora:detail:0.5>",
            "'detail' (2 times)",
        ),
        # A block in the weight leaves the name as written.
        ("<lora:detail:{0.4|0.8}> face <lora:detail:1>", "'detail' (2 times)"),
        ("<lora:detail:{0.4|0.8}> <lora:skin:{0.4|0.8}>", ""),
    ],
)
def test_a_tag_whose_name_dynamic_prompts_still_draws_is_not_counted(
    monkeypatch, capsys, prompt, listed
):
    # "<lora:{detail|skin}:1> face <lora:{eyes|hands}:0.5>" was said to name
    # '' 2 times, and two "<lora:__style__:1>" tags to be the same LoRA.
    runtime = _lora_note_runtime(monkeypatch)
    runner = _PassRunner(_WITH_DYNAMIC_PROMPTS)
    line = runtime._repeated_lora_note(SimpleNamespace(), _region(prompt), 0, runner)
    assert "''" not in line
    if not listed:
        assert line == ""
        assert capsys.readouterr().out == ""
        return
    assert f"detailer pass: {listed}. The WebUI" in line


def test_dynamic_prompts_own_wildcard_marker_is_not_counted_either(monkeypatch):
    runtime = _lora_note_runtime(monkeypatch, data={"dp_parser_wildcard_wrap": " @@ "})
    runner = _PassRunner(_WITH_DYNAMIC_PROMPTS)
    own = _region("<lora:@@style@@:1> face <lora:@@style@@:0.5>")
    assert runtime._repeated_lora_note(SimpleNamespace(), own, 0, runner) == ""
    # Unchanged without Dynamic Prompts in the pass: the name is plain text.
    for name in ("@@style@@", "__style__", "{detail|skin}"):
        region = _region(f"<lora:{name}:1> face <lora:{name}:0.5>")
        line = runtime._repeated_lora_note(SimpleNamespace(), region, 0)
        assert f"{name!a} (2 times)" in line


@pytest.mark.parametrize(
    "names", [["wildcards"], ["wildcard_recursive"], ["negpip", "wildcards"]],
    ids=["wildcards", "wildcard-recursive", "with-another-script"],
)
@pytest.mark.parametrize(
    ("prompt", "listed"),
    [
        # Each __name__ is drawn by itself: two LoRAs, or the same one twice.
        ("<lora:__style__:1> face <lora:__style__:0.5>", ""),
        ("<lora:de__tail__:1> <lora:de__tail__:1>", ""),
        # A name that is sure, next to them, still counts.
        (
            "<lora:__style__:1> <lora:detail:1> <lora:__style__:1> <lora:detail:0.5>",
            "'detail' (2 times)",
        ),
        # A wildcard in the weight leaves the name as written.
        ("<lora:detail:__weight__> face <lora:detail:1>", "'detail' (2 times)"),
        # Unchanged: a brace, or Dynamic Prompts' own wildcard marker, is plain
        # text for this extension, and so is a block.
        ("<lora:{detail|skin}:1> face <lora:{detail|skin}:0.5>", "'{detail|skin}' (2 times)"),
        ("<lora:@@style@@:1> face <lora:@@style@@:0.5>", "'@@style@@' (2 times)"),
        ("{<lora:detail:0.4>|<lora:detail:0.8>} face", "'detail' (2 times)"),
    ],
)
def test_a_tag_whose_name_the_wildcards_extension_still_draws_is_not_counted(
    monkeypatch, capsys, names, prompt, listed
):
    # With the "wildcards" extension among the scripts of the pass, and no
    # Dynamic Prompts, two "<lora:__style__:1>" tags were still said to be
    # the same LoRA 2 times.
    runtime = _lora_note_runtime(monkeypatch, data={"dp_parser_wildcard_wrap": "@@"})
    p = SimpleNamespace()
    line = runtime._repeated_lora_note(p, _region(prompt), 0, _PassRunner(names))
    if not listed:
        assert line == ""
        assert capsys.readouterr().out == ""
        assert not hasattr(p, "_ad_repeated_lora_noted")
        return
    assert f"detailer pass: {listed}. The WebUI" in line


def test_a_wildcard_name_is_plain_text_for_a_pass_without_a_wildcard_script(monkeypatch):
    # Unchanged: no script of the pass draws it, so the host reads the same
    # name in both tags.
    runtime = _lora_note_runtime(monkeypatch)
    region = _region("<lora:__style__:1> face <lora:__style__:0.5>")
    for runner in (None, _PassRunner([]), _PassRunner(["negpip", "wildcards_manager"])):
        line = runtime._repeated_lora_note(SimpleNamespace(), region, 0, runner)
        assert "'__style__' (2 times)" in line


@pytest.mark.parametrize("names", [None, _WITH_DYNAMIC_PROMPTS])
@pytest.mark.parametrize(
    "prompt",
    ["<lora::1> face <lora::1>", "<lora: :1> <lora: :0.5>", "<lora::1> <lora:: > <lora::>"],
)
def test_a_lora_tag_without_a_name_is_never_counted(monkeypatch, capsys, names, prompt):
    # It was said as: '' (2 times).
    runtime = _lora_note_runtime(monkeypatch)
    runner = _PassRunner(names) if names else None
    p = SimpleNamespace()
    assert runtime._repeated_lora_note(p, _region(prompt), 0, runner) == ""
    assert capsys.readouterr().out == ""
    assert not hasattr(p, "_ad_repeated_lora_noted")
    # A named LoRA next to them is still said.
    region = _region(prompt + " <lora:detail:1> <lora:detail:1>")
    line = runtime._repeated_lora_note(SimpleNamespace(), region, 0, runner)
    assert "detailer pass: 'detail' (2 times). The WebUI" in line


@pytest.mark.parametrize(
    ("ad_prompt", "said"),
    [
        ("{<lora:detail:0.4>|<lora:detail:0.8>} detailed face", False),
        ("<lora:detail:1> {<lora:detail:0.4>|<lora:detail:0.8>} detailed face", True),
    ],
)
def test_the_pass_with_dynamic_prompts_reads_a_variant_block_as_one_branch(
    monkeypatch, capsys, ad_prompt, said
):
    monkeypatch.delitem(sys.modules, "modules.extra_networks", raising=False)
    ran, seen, _runner = _dynamic_prompts_pass(main="1girl", ad_prompt=ad_prompt)
    # Premise: Dynamic Prompts ran on both regions, on the block as typed.
    assert ran == [tuple(_WITH_DYNAMIC_PROMPTS)] * 2
    assert seen == [(ad_prompt, "")] * 2
    assert capsys.readouterr().out.count(_SAID) == (1 if said else 0)


def test_the_pass_without_dynamic_prompts_still_says_a_block_with_two_tags(
    monkeypatch, capsys
):
    # No script runner here: the host reads the block as plain text.
    sent, _p = _repeated_lora_pass(
        monkeypatch, main="1girl",
        ad_prompt="{<lora:detail:0.4>|<lora:detail:0.8>} detailed face",
    )
    assert len(sent) == 2
    assert capsys.readouterr().out.count(_SAID) == 1


# The documents of plus.10 beta 2 (README, CHANGELOG, Guide tab) for what came
# after their first draft: the new label of the transparency option, the tab
# skipped for its checkpoint, the new keys of the image parameters, the styles
# applied once, the new console lines.


def _newest_changelog_section():
    """The section of the newest release (not the changes in development)."""
    sections = _public_docs()["CHANGELOG.md"].split("\n## ")[1:]
    return next(s for s in sections if not ("## " + s).startswith(_IN_DEVELOPMENT_HEADING))


def _beta2_changelog_section():
    """The section of plus.10 beta 2, the release that added what these
    tests check (it is no longer the newest from beta 3)."""
    sections = _public_docs()["CHANGELOG.md"].split("\n## ")[1:]
    return next(s for s in sections if s.startswith("v26.2.0+plus.10.beta.2 "))


def _beta2_notes():
    readme = _public_docs()["README.md"]
    return readme.split("### Notes on plus.10 beta 2\n")[1].split("\n### ")[0]


def _guide_line(start):
    guide = (_SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    return next(line for line in guide.splitlines() if line.startswith(start))


def test_the_docs_name_the_keep_transparency_option_by_its_label():
    # The option also holds for Skip img2img and its label says so: the
    # documents still quoted the first label, for the tool alone.
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    label = next(
        ast.literal_eval(keyword.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "add_option"
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "ad_apply_keep_transparency"
        for keyword in node.args[1].func.value.keywords
        if keyword.arg == "label"
    )
    old = "Run ADetailer on an image keeps the transparency of the picture"
    readme, newest = _public_docs()["README.md"], _beta2_changelog_section()
    assert old not in readme
    assert old not in newest
    row = next(line for line in readme.splitlines() if line.startswith(f"| {label} *(fork, from plus.10)* "))
    assert 'in img2img with "Skip img2img" ticked' in row
    assert "Resolution Step" in row
    entry = next(line for line in newest.splitlines() if line.startswith(f'- **"{label}"'))
    assert "Resolution Step" in entry
    # The Skip img2img part was tried live on one WebUI only, with an API
    # request: its Batch tab and Forge Neo are not promised.
    assert "the Skip img2img part is tested live on AUTOMATIC1111 only, with an API request" in entry
    assert "its Batch tab and Forge Neo are covered by the offline tests only." in entry
    assert "the Skip img2img part is covered by the offline tests only" not in entry


def test_the_docs_say_when_a_tab_is_skipped_for_its_checkpoint():
    # The known issue said that on Forge Neo a tab's checkpoint that does not
    # load always costs the generation. The tab is now skipped when the files
    # tell for sure: the issue stays for the cases the check leaves alone.
    old = "a tab's own checkpoint that does not load makes the whole generation fail**"
    newest = _beta2_changelog_section()
    for text in (newest.split("**Known issues in this beta**")[1], _beta2_notes()):
        assert old not in text
        issue = next(
            line for line in text.splitlines()
            if "does not load still makes the whole generation fail" in line
        )
        for doubt in (
            ".ckpt", "GGUF", "first_stage_model.", "the hires fix checkpoint",
            "text encoder files that do not fit",
        ):
            assert doubt in issue
        # Two recognised cases were tried live on Forge Neo; nothing is
        # promised for the cases the check leaves alone.
        assert "two of them were tested live on Forge Neo 2.32" in issue
        assert "The cases left alone were not tested live, and nothing is promised for them." in issue
        assert "the skip itself is covered by the offline tests only" not in issue
    entry = next(
        line for line in newest.splitlines()
        if line.startswith("- **A tab whose checkpoint cannot be loaded with the VAE file")
    )
    # Every family whose VAE the check knows, by the name the console gives it.
    assigns = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") in ("_VAE_CHANNELS", "_FAMILY_NAMES")
    }
    assert assigns["_VAE_CHANNELS"]
    for family in assigns["_VAE_CHANNELS"]:
        assert assigns["_FAMILY_NAMES"][family] in entry
    assert "Tested live on Forge Neo 2.32 in two cases:" in entry
    assert "Classic Forge and the other cases are covered by the offline tests only." in entry
    assert "not tested live yet" not in entry
    # The Guide tab said that the generation stops until the tab has its files.
    guide = (_SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    assert "the generation stops with an error until the tab has its own files" not in guide
    assert "In any doubt" in _guide_line("- A tab skipped for its checkpoint")


def test_the_docs_name_the_new_keys_of_the_image_parameters():
    from aaaaaa import p_method

    readme = _public_docs()["README.md"]
    added = readme.split("#### Added in plus.10 beta 2\n")[1].split("\n#### ")[0]
    for text in (_beta2_changelog_section(), added):
        for key in (*p_method.RESOLVED_PROMPT_KEYS, *p_method.MODEL_HASH_KEYS):
            assert f'"{key}"' in text
        assert f'"{p_method.RESOLVED_PROMPT_CUT}"' in text
        assert f"{p_method.RESOLVED_PROMPT_MAX} bytes" in text
        assert str(p_method.RESOLVED_PROMPTS_TOTAL_MAX) in text
        # Said plainly: a site does not tell the models of a picture from them.
        assert "Civitai does not read these two keys" in text


def test_the_docs_say_that_the_styles_are_applied_once_from_beta_2():
    # With another extension's wildcards the styles reached the pass twice, a
    # known issue of plus.9 and plus.8: both lines now say where it is fixed,
    # and the notes of beta 2 keep the three cases that are left.
    readme = _public_docs()["README.md"]
    known = [
        line for line in readme.splitlines()
        if line.startswith("- **Styles can still be applied twice.**")
    ]
    assert len(known) == 2
    for line in known:
        assert "[Fixed in plus.10 beta 2](#fixed-in-plus10-beta-2)" in line
    assert "\n#### Fixed in plus.10 beta 2\n" in readme
    issues = _beta2_changelog_section().split("**Known issues in this beta**")[1]
    for text in (issues, _beta2_notes()):
        left = next(line for line in text.splitlines() if "hree rare cases" in line)
        for case in ("holds a wildcard", "`{prompt}`", "Magic Prompt"):
            assert case in left


@pytest.mark.parametrize(
    ("start", "words"),
    [
        ("- A tab skipped for its checkpoint", "Use separate VAE"),
        ("- Models that are not detectors", "pose models work too"),
        ("- The same LoRA twice", "once per generation, tab and LoRA"),
        ("- Guide: several subjects, one LoRA each", "Fill the tabs"),
    ],
)
def test_the_new_guide_lines_are_one_plain_block(start, words):
    line = _guide_line(start)
    assert words in line
    # Translatable text: no inline markdown, no tag the renderer would eat.
    assert not any(mark in line for mark in ("**", "`", "](", "<", "_"))


def test_the_docs_quote_the_subject_guide_as_the_panel_shows_it():
    # The guide "several subjects, one LoRA each" (plus.10 beta 2): the README
    # section, the newest CHANGELOG section and the Guide tab name its box,
    # its choices, its button and the settings it writes word for word, and
    # the prompts and statuses the README quotes are the ones the guide gives.
    import html

    from adetailer import subject_guide as sg

    ui = (_SCRIPT_PATH.parents[1] / "aaaaaa" / "ui.py").read_text(encoding="utf-8")
    title = "Guide: several subjects, one LoRA each"
    button = "✨ Fill the tabs"
    choices = ("What to redraw", "People in the picture")
    for text in (title, button, *choices):
        assert f'"{text}"' in ui
    rows = ("LoRA", "weight", "words")
    for field in rows:
        assert f'label=f"Subject {{i}} {field}"' in ui
    # Every setting the guide writes (GUIDE_ATTRS) and the label the README's
    # table names it by: a setting added to the guide has to be added here
    # and to the table. Two have no label to quote: the prompt box, and the
    # hidden text behind "Exclude selected (NOT)".
    written = {
        "ad_tab_enable": "Enable this tab",
        "ad_model": "ADetailer detector",
        "ad_model_classes": "ADetailer detector CLASSES",
        "ad_model_classes_exclude": "Exclude selected (NOT)",
        "ad_classes_sequential": "Process classes sequentially",
        "ad_strip_loras": "Strip LoRAs from the detailer prompt",
        "ad_use_bbox_mask": "Use bbox as mask (segmentation models)",
        "ad_mask_k": "Mask only the top k (0 to disable)",
        "ad_mask_filter_method": "Method to filter top k masks by (confidence or area)",
        "ad_mask_merge_invert": "Mask merge mode",
        "ad_inpaint_indices": "Inpaint only these detections",
        "ad_inpaint_only_masked": "Inpaint only masked",
        "ad_denoising_strength": "Inpaint denoising strength",
    }
    unlabelled = {
        "ad_model_classes_excluded": '"Exclude selected (NOT)"',
        "ad_prompt": "The tab's prompt",
    }
    assert sorted([*written, *unlabelled]) == sorted(sg.GUIDE_ATTRS)
    for attr, label in written.items():
        # The label of that setting's own widget, from its start: each tab
        # adds its number after it.
        widget = ui[ui.index(f"w.{attr} = gr.") :]
        assert re.match('f?"' + re.escape(label), widget.split("label=", 1)[1])

    readme = _public_docs()["README.md"]
    section = readme.split("### Several subjects, one LoRA each (guide)\n")[1]
    section = section.split("\n### ")[0]
    newest = _beta2_changelog_section()
    detectors = [*sg.PERSON_DETECTORS, *sg.FACE_DETECTORS]
    for text in (section, newest):
        for quoted in (title, button, *choices, *sg.GUIDE_MODES):
            assert f'"{quoted}"' in text
        for field in rows:
            assert f'"Subject 1 {field}"' in text
        for name in detectors:
            assert f"`{name}`" in text
        # Tried live on two WebUIs; what was not tried is said.
        assert "Tested live on AUTOMATIC1111 1.10.1 and Forge Neo 2.32." in text
        assert (
            "Not tried live: LoRA aliases, `lyco` tags, a typed LoRA name that the "
            "WebUI does not list and a translated interface, which are covered by "
            "the offline tests only."
        ) in text
    guide_entry = next(
        line for line in newest.splitlines() if line.startswith(f'- **"{title}", a guide')
    )
    for text in (section, guide_entry):
        assert "Tested live on AUTOMATIC1111 1.10.1 and Forge Neo 2.32." in text
        assert "not tested live yet" not in text
    assert f'"{sg.PEOPLE_AUTO}"' in section
    # The weight a row starts with: the slider's, said where the rows are
    # explained (the example prompts below are written with it too).
    weight = sg.format_weight(sg.DEFAULT_WEIGHT)
    assert "value=DEFAULT_WEIGHT," in ui
    assert f'set "Subject 1 weight" (it starts at {weight})' in section
    assert f'"Subject 1 weight", {weight} at the start' in newest

    people = [
        ("my_lora_a", sg.DEFAULT_WEIGHT, "woman, red hair, green dress"),
        ("my_lora_b", sg.DEFAULT_WEIGHT, "man, grey beard"),
    ]

    def fill(mode=sg.MODE_PERSON, subjects=people, **kwargs):
        kwargs.setdefault("installed_models", detectors)
        kwargs.setdefault("num_tabs", 4)
        kwargs.setdefault("sort_order", sg.LEFT_TO_RIGHT)
        result = sg.build_subject_guide(mode, subjects, **kwargs)
        # The status is Markdown: a "_" of a LoRA name is written "&#95;".
        return result, [html.unescape(line) for line in result.status.split("\n\n")]

    done, lines = fill()
    for text in (section, newest):
        assert done.tabs[0]["ad_prompt"] in text
    assert fill(subjects=people[:1], people="2")[0].tabs[0]["ad_prompt"] in section
    assert f"[PROMPT], <lora:my_lora_a:{weight}>" in section
    assert fill(subjects=[("my_lora_a", sg.DEFAULT_WEIGHT, "")])[0].tabs[0][
        "ad_prompt"
    ].startswith(f"[PROMPT], <lora:my_lora_a:{weight}> [SEP]")

    # The table "What the button writes": one row for every setting the guide
    # gives a tab, no row for another one, and each value in the table's
    # words. The values are the guide's own (_tab_values), not a list kept
    # here: one that changes, or a cell edited by hand, fails.
    table = section.split("| Setting of the tab | Value |\n| --- | --- |\n")[1]
    cells = {}
    for row in table.split("\n\n")[0].splitlines():
        setting, value = (cell.strip() for cell in row.strip("|").split("|"))
        cells[setting] = value
    named = {**{attr: f'"{label}"' for attr, label in written.items()}, **unlabelled}

    def cell_of(attr):
        (setting,) = [s for s in cells if named[attr] in s]
        return setting, cells[setting]

    assert {cell_of(attr)[0] for attr in sg.GUIDE_ATTRS} == set(cells)
    person = done.tabs[0]
    assert sorted(person) == sorted(sg.GUIDE_ATTRS)
    in_words = {
        "ad_model": "The first installed detector of the choice",
        "ad_prompt": "One part per subject, separated by `[SEP]`, with a last `[SKIP]`",
        "ad_mask_k": "The number of subjects",
        "ad_denoising_strength": f"{sg.GUIDE_DENOISE:g}, whatever the tab had",
    }
    assert person["ad_model"] == sg.PERSON_DETECTORS[0]
    assert person["ad_prompt"].split(" [SEP] ")[len(people) :] == ["[SKIP]"]
    assert person["ad_mask_k"] == len(people)
    assert person["ad_denoising_strength"] == sg.GUIDE_DENOISE
    # Not in the list of what is left as it is any more.
    assert '"Inpaint denoising strength", the confidence' not in section
    assert "does not change \"Inpaint denoising strength\"" not in readme

    def says(cell, word, flags=re.IGNORECASE):
        return re.search(f"(?<![A-Za-z]){re.escape(word)}(?![A-Za-z])", cell, flags)

    for attr in sg.GUIDE_ATTRS:
        cell, value = cell_of(attr)[1], person[attr]
        if attr in in_words:
            assert in_words[attr] in cell
        elif isinstance(value, bool):
            assert says(cell, "On" if value else "Off")
            assert not says(cell, "Off" if value else "On")
        elif value == "":
            assert says(cell, "Emptied")
        else:
            # A choice of the tab, by its name ("Area", "None").
            assert says(cell, value, 0)
    # A tab for faces gets the same values, without the one for the outline;
    # without an installed detector the tab keeps its detector and classes.
    face = fill(sg.MODE_FACE)[0].tabs[0]
    assert face["ad_model"] == sg.FACE_DETECTORS[0]
    assert {**face, "ad_model": person["ad_model"], "ad_use_bbox_mask": False} == person
    assert "ad_use_bbox_mask" not in face
    outline = cell_of("ad_use_bbox_mask")[1]
    assert "in a tab that redraws the whole person" in outline
    assert "not touched in a tab that redraws faces" in outline
    bare = fill(installed_models=[])[0].tabs[0]
    assert sorted(set(person) - set(bare)) == [
        "ad_model", "ad_model_classes", "ad_model_classes_exclude",
        "ad_model_classes_excluded",
    ]
    assert "the tab keeps its detector and its classes" in cell_of("ad_model")[1]

    lines += fill(sort_order="None")[1][1:]
    lines += fill(installed_models=[])[1][1:]
    lines += fill(main_prompt="two people, <lora:my_lora_a:1>")[1][1:]
    lines += fill(lora_names=["my_lora_a"])[1][1:]
    # A tag typed in the words under a name the WebUI lists in another way,
    # then one under the listed name: no second tag, and the status says it.
    typed = [("My_Lora_A", sg.DEFAULT_WEIGHT, "woman, <lora:My_Lora_A:1>")]
    kept = fill(subjects=typed, lora_names=["my_lora_a"])
    assert kept[0].tabs[0]["ad_prompt"] == "woman, <lora:My_Lora_A:1> [SEP] [SKIP]"
    lines += kept[1][1:2]
    listed = [("my_lora_a", sg.DEFAULT_WEIGHT, "woman, <lora:my_lora_a:1>")]
    lines += fill(subjects=listed, lora_names=["my_lora_a"])[1][1:]
    lines += fill(old_prompts=["a portrait"])[1][1:]
    lines += fill(enabled_tabs=[True, True])[1][1:]
    lines += fill(sg.MODE_PERSON_FACE)[1][1:]
    lines += fill(subjects=[])[1]
    lines += fill(sg.MODE_PERSON_FACE, num_tabs=1)[1]
    # The denoise line ends every status that fills tabs: quoted once, with
    # the words of its two-tab form.
    denoise = fill()[1][-1]
    two_tabs = fill(sg.MODE_PERSON_FACE)[1][-1]
    assert denoise.startswith(f"ℹ️ The guide set Inpaint denoising strength to {sg.GUIDE_DENOISE:g}")
    assert two_tabs == denoise.replace("in the 1st tab.", "in the 1st tab and the 2nd tab.")
    assert f'"{denoise}"' in section
    assert '"in the 1st tab and the 2nd tab"' in section
    lines = [line for line in lines if line not in (denoise, two_tabs)]
    assert len(lines) == 12
    for line in lines:
        assert f'"{line}"' in section
    assert f'"{lines[0]}"' in newest
    one = fill(subjects=people[:1])[1][0]
    assert one.endswith("Subject 1 is the biggest person.")
    assert '"Subject 1 is the biggest person."' in section
    # What the section says of a tag typed in the words. One in another
    # letter case than both the menu and the list is the row's LoRA: no
    # second tag. With a tag under the listed name next to it, no warning.
    # An alias and the file name of one LoRA give one tag when the WebUI
    # tells the file of each alias, two when it does not.
    cased =[("my_lora_a", sg.DEFAULT_WEIGHT, "woman, <lora:MY_LORA_A:1>")]
    result, status = fill(subjects=cased, lora_names=["my_lora_a"])
    assert result.tabs[0]["ad_prompt"] == "woman, <lora:MY_LORA_A:1> [SEP] [SKIP]"
    assert status[1] == kept[1][1].replace("My_Lora_A", "MY_LORA_A")
    assert "counts as the row's LoRA too: no second tag is added." in section
    assert "than both" not in section
    both = [("my_lora_a", sg.DEFAULT_WEIGHT, "woman, <lora:MY_LORA_A:1> <lora:my_lora_a:1>")]
    result, status = fill(subjects=both, lora_names=["my_lora_a"])
    assert result.tabs[0]["ad_prompt"] == f"{both[0][2]} [SEP] [SKIP]"
    assert not any("the WebUI lists that LoRA as" in line for line in status)
    assert "when none of that LoRA's tags in the words has the name as the WebUI lists it" in section
    alias = [("my_lora_a", sg.DEFAULT_WEIGHT, "woman, <lora:alias_a:1>")]
    result, _ = fill(
        subjects=alias, lora_names=["my_lora_a"],
        lora_aliases={"my_lora_a": "my_lora_a", "alias_a": "my_lora_a"},
    )
    assert result.tabs[0]["ad_prompt"] == "woman, <lora:alias_a:1> [SEP] [SKIP]"
    result, _ = fill(
        subjects=alias, lora_names=["my_lora_a"], lora_aliases=["my_lora_a", "alias_a"]
    )
    assert result.tabs[0]["ad_prompt"] == (
        f"woman, <lora:alias_a:1>, <lora:my_lora_a:{weight}> [SEP] [SKIP]"
    )
    assert (
        "A tag under the LoRA's alias while the row's menu has its file name, or the other "
        "way round, counts as the row's LoRA too" in section
    )
    # Every case the section lists where a second tag is still added, and
    # each one true: no LoRA list, a LoRA the WebUI does not list, a tag that
    # matches two listed names that differ only in letter case.
    assert (
        "A second tag is still added for a tag in the words that does not hold "
        "exactly the row's name, when the guide cannot tell that it is the row's "
        "LoRA: on a WebUI that gives no LoRA list, for a LoRA the WebUI does not "
        "list (the status warns about it), for a tag that matches two names the "
        "WebUI lists that differ only in letter case (such as `MY_LORA` with `my_lora` "
        "and `My_Lora`), and for an alias on a WebUI that does not tell which file "
        "it stands for." in section
    )
    for names, menu in (
        (None, "my_lora"), (["my_lora_a"], "my_lora"), (["my_lora", "My_Lora"], "my_lora")
    ):
        two = [(menu, sg.DEFAULT_WEIGHT, "woman, <lora:MY_LORA:1>")]
        result, _ = fill(subjects=two, lora_names=names)
        assert result.tabs[0]["ad_prompt"] == (
            f"woman, <lora:MY_LORA:1>, <lora:my_lora:{weight}> [SEP] [SKIP]"
        )
    # With one of the two names alone, the tag is the row's LoRA: no second tag.
    one, _ = fill(
        subjects=[("my_lora", sg.DEFAULT_WEIGHT, "woman, <lora:MY_LORA:1>")],
        lora_names=["my_lora"],
    )
    assert one.tabs[0]["ad_prompt"] == "woman, <lora:MY_LORA:1> [SEP] [SKIP]"
    assert "the two names still give two tags" not in section
    assert "One case still gives two tags" not in section
    assert "also its alias in one place and its file name in the other, when the WebUI" in newest
    assert "still give two tags" not in newest
    # A lyco tag: the line the section quotes, given where the WebUI is not
    # known to read it, and the prompt the same where it is.
    lyco = [("my_lora_a", sg.DEFAULT_WEIGHT, "woman, <lyco:my_lora_a:1>")]
    told, status = fill(subjects=lyco, lora_names=["my_lora_a"])
    (line,) = [line for line in status if "lyco tag" in line]
    assert f'"{line}"' in section
    read, status = fill(subjects=lyco, lora_names=["my_lora_a"], reads_lyco=True)
    assert read.tabs == told.tabs
    assert not any("lyco" in line for line in status)
    assert (
        "on a WebUI that reads lyco tags as LoRA tags (AUTOMATIC1111 and reForge) this line"
        in section
    )
    assert "a `lyco` tag in the words, which Forge and Forge Neo skip" in newest
    # The other forms of the 2nd tab's line, as the section quotes them: with
    # another sort order, without a face detector to give the 2nd tab, with
    # one subject, and the two pairs of them. Every quote is in the line the
    # guide gives for its case, word for word, and in the line of no case it
    # is not quoted for; no form of the line is left without a quote.
    def second_tab(**case):
        (line,) = [
            line for line in fill(sg.MODE_PERSON_FACE, **case)[1]
            if "The 2nd tab counts on its own" in line
        ]
        return line

    other_order = {"sort_order": "None"}
    no_face = {"installed_models": list(sg.PERSON_DETECTORS)}
    single = {"subjects": people[:1]}
    cases = {
        "usual": {},
        "order": other_order,
        "no face": no_face,
        "order, no face": {**other_order, **no_face},
        "one": single,
        "one, no face": {**single, **no_face},
    }
    forms = {name: second_tab(**case) for name, case in cases.items()}
    assert forms["usual"] in lines
    assert len(set(forms.values())) == len(forms)
    # With one subject there is no order to follow: the line does not change.
    assert second_tab(**single, **other_order) == forms["one"]
    quotes = {
        "it takes the 2 biggest faces": ("usual", "order"),
        "from left to right": ("usual", "no face"),
        "and sorts them with the same setting as the 1st tab sorts the people. "
        "Their order can differ from the order of the people, and a face then "
        "gets another person's part.": ("order",),
        "it takes the 2 biggest regions its detector finds": ("no face", "order, no face"),
        "With a face detector they are usually the faces of the same people": (
            "no face", "order, no face",
        ),
        "a region then gets another person's part": ("order, no face",),
        "it takes the biggest face. It is usually the face of the same person, "
        "but not when another person has a bigger face or that face is not "
        "found: check the result.": ("one",),
        "it takes the biggest region its detector finds. With a face detector "
        "that is usually the face of the same person": ("one, no face",),
    }
    for words, where in quotes.items():
        assert f'"{words}"' in section
        assert {name for name, line in forms.items() if words in line} == set(where)
    for name in forms:
        assert any(name in where for where in quotes.values())
    assert "in the same order as the 1st tab" not in readme
    # The limit that goes with the second form, where the section and the
    # fixes speak of the 2nd tab (the notes and the known issues: below).
    order_limit = f'With a sort order other than "{sg.LEFT_TO_RIGHT}"'
    assert order_limit in section
    assert order_limit in readme.split("a LoRA goes to the wrong person")[1].split("\n**")[0]
    # The click reads the prompts of the first two tabs only.
    assert "targets = tabs[:2]" in ui
    assert "*(w.ad_prompt for w in targets)," in ui
    assert "The prompts of the 3rd and later tabs are not read." in section
    # The order warning is a line of its own, after the one that starts with
    # "Filled": the fix quotes how that line starts.
    head, order = fill(sort_order="None")[1][:2]
    assert head.split(" ", 1)[1].startswith("Filled ")
    fixes = readme.split("a LoRA goes to the wrong person")[1].split("\n**")[0]
    assert f'one of its lines starts with "{order.split(", Sort")[0]}"' in fixes

    # The by-hand way and the guided way point at each other.
    by_hand = readme.split("### A different prompt or LoRA for each face\n")[1]
    by_hand = by_hand.split("\n### ")[0]
    assert "(#several-subjects-one-lora-each-guide)" in by_hand
    assert "(#a-different-prompt-or-lora-for-each-face)" in section
    # A limit of the face detector seen live, said where the choices are.
    assert "**Animal-like characters:**" in section.split("**People in the picture:**")[0]
    # What can go wrong is in the notes of the beta and in its known issues.
    issues = newest.split("**Known issues in this beta**")[1]
    for text in (_beta2_notes(), issues):
        for limit in (
            f'The guide "{title}" is tested live in part:** on AUTOMATIC1111 1.10.1',
            "a translated interface are covered by the offline tests only.",
            "The built-in face detectors can miss the face of an animal-like character",
            'Pick "Whole person (outline)" for those characters.',
            "The guide does not change the Settings.",
            "by the area of their box",
            "no setting ties a face to its person:** they are matched only by the order of their boxes",
            f"{order_limit}, the 2nd tab sorts the faces with that same setting",
            '"Inpaint area" on "Whole picture"',
            "is also in the main prompt acts on the whole picture",
            f"at most {sg.GUIDE_SUBJECTS} subjects",
            "A LoRA name the WebUI does not list is written anyway",
            "A second browser window that was already open keeps its old list",
            "The guide's choices are not saved",
        ):
            assert limit in text
    assert title in _guide_line(f"- {title}")


def test_the_readme_and_the_changelog_give_the_same_number_of_tests():
    # The summary of the newest release in the README and its CHANGELOG
    # section give the same count: the stable release's own, not a beta's.
    readme = _public_docs()["README.md"]
    current = _current_version()
    newest = _newest_changelog_section()
    assert newest.startswith(f"v{current} ")
    if ".beta." in current:
        beta = current.rsplit(".", 1)[1]
        summary = next(line for line in readme.splitlines() if line.startswith(f"**Beta {beta}** ("))
    else:
        summary = next(
            line for line in readme.splitlines()
            if line.startswith(f"The details are in the v{current} section of [CHANGELOG.md]")
        )
    count = re.search(r"[Aa]ll (\d+) offline regression tests pass", summary).group(1)
    assert f"All {count} offline regression tests pass" in newest


def test_the_stable_notes_tell_the_rare_cases_the_reviews_found():
    # The reviews of the stable plus.10 found three notes too short: the
    # shared cache of ordered scripts has one rare case in this release, and
    # the main runner stopped rebuilding its list only when a script is left
    # out; the LoRA line is not told on Forge with Nunchaku or after the pass
    # loaded another model (the README named only a tab's own files); and on
    # AUTOMATIC1111 a LoRA read before for another family is told as "does
    # not fit", although the reason can be another one.
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    filt = source[source.index("    def script_filter(self, p, args: ADetailerArgs):"):]
    filt = filt[: filt.index("\n    def ")]
    # The copy gets its own cache before the option is read, so it holds also
    # with "Apply only selected scripts to ADetailer" off.
    assert filt.index("script_runner.callback_map = {}") < filt.index('opts.data.get("ad_only_selected_scripts", True)')
    changelog = _public_docs()["CHANGELOG.md"]
    stable = _after_beta3_changelog_section(changelog)
    entry = next(
        line for line in stable.splitlines()
        if line.startswith("- **The copy of the WebUI's script runner that the detailer pass runs")
    )
    assert "No case of this is known in this release" not in entry
    assert "the scripts chosen in Settings → ADetailer changed while a generation runs, to as many scripts as before" in entry
    assert (
        'With "Apply only selected scripts to ADetailer" on and at least one script left out of the pass, '
        "the main runner also no longer builds its list again after each pass."
    ) in entry
    lora = next(
        line for line in stable.splitlines()
        if line.startswith("- **A console line when the WebUI did not apply a LoRA of a tab's prompt.**")
    )
    readme = _readme_section("### LoRAs in the detailer prompt", "\n### ")
    note = next(line for line in readme.splitlines() if "A LoRA that the WebUI did not apply" in line)
    for text in (lora, note):
        assert "with Nunchaku" in text
        assert 'the first "Run ADetailer on an image" on Forge Neo before the WebUI has loaded the main model' in text
        assert '"With hires fix, detail with the hires checkpoint"' in text
        assert "AUTOMATIC1111 reuses a LoRA it has already read in a pass with a checkpoint of another family" in text
        assert "it was indeed not applied, but the reason can be another one" in text
    assert "or when the pass loaded another model" in note


def _plus10_stable_summary():
    """The first paragraph of the stable plus.10 section: its summary."""
    stable = _after_beta3_changelog_section(_public_docs()["CHANGELOG.md"])
    return stable.split("\n\n")[1]


def test_the_stable_summary_names_every_change_of_behaviour_of_the_betas():
    # The summary said "one change of behaviour" (Dynamic Prompts), while
    # beta 2 and beta 3 have "Changed" entries too, and it left out some
    # additions that the betas list. Every "Changed" entry of the three betas
    # is named in the summary, and the skip of a tab says, as the README, that
    # it acts only when the files show it for sure.
    summary = _plus10_stable_summary()
    assert summary.startswith("The stable release of plus.10.")
    assert "one change of behaviour" not in summary
    sections = _public_docs()["CHANGELOG.md"].split("\n## ")[1:]
    changed = set()
    for beta in (1, 2, 3):
        section = next(s for s in sections if s.startswith(f"v26.2.0+plus.10.beta.{beta} "))
        for part in section.split("\n**Changed: ")[1:]:
            part = part.split("\n**", 1)[0]
            changed.update(
                line[: line.index("**", 4) + 2]
                for line in part.splitlines() if line.startswith("- **")
            )
    behaviour = {
        "- **Dynamic Prompts no longer runs on the regions whose prompt holds no wildcard or variant.**":
            "Dynamic Prompts no longer runs on the regions whose prompt holds no wildcard or variant",
        "- **YOLOE detectors take typed classes, like YOLO-World.**":
            "YOLOE detectors take the words typed in the classes field",
        "- **YOLO detectors stay loaded for the whole generation.**":
            "YOLO detectors stay loaded for the whole generation",
        "- **\"Run ADetailer on an image\" takes Forge Neo's img2img values for every model family that has a preset, not only Flux.**":
            'on Forge Neo "Run ADetailer on an image" takes the img2img values of the preset of its model\'s family',
    }
    other = {
        "- **A coloured bar and an emoji before the title of each section of a tab.**":
            "a coloured bar for each section of a tab",
        "- **The status of \"Run ADetailer on an image\" says the values the pass used.**":
            "a status that says the denoise, steps, CFG scale and sampler its pass used",
    }
    assert changed == set(behaviour) | set(other)
    listed = summary.split("four changes of behaviour (")[1].split(")")[0]
    assert len(behaviour) == 4 and listed.startswith("YOLOE")
    for title, words in behaviour.items():
        assert words in listed, title
    for title, words in other.items():
        assert words in summary, title
    # The additions of the betas that the summary left out.
    for beta, title, words in (
        (1, "- **Detectors with the same file name in different folders are all listed.**",
         "detectors with the same file name in different folders all listed"),
        (1, "- **A built-in detector downloaded for the first time is saved in `models/adetailer`.**",
         "built-in detectors downloaded for the first time saved in `models/adetailer`"),
        (2, "- **A warning for a tab's checkpoint of another model family (Forge and Forge Neo).**",
         "and a console warning for a tab's checkpoint of another model family"),
    ):
        section = next(s for s in sections if s.startswith(f"v26.2.0+plus.10.beta.{beta} "))
        assert title in section
        assert words in summary
    readme = _public_docs()["README.md"]
    intro = next(line for line in readme.splitlines() if line.startswith("**v26.2.0+plus.10**, released on "))
    assert "detectors with the same file name in different folders are all listed" in intro
    assert "a built-in detector downloaded for the first time is saved in `models/adetailer`" in intro
    # The skip of a tab whose checkpoint cannot load: the same condition.
    assert "skipped when its files show it for sure" in intro
    assert (
        "on Forge and Forge Neo a tab whose checkpoint cannot be loaded skipped, "
        "when its `.safetensors` files show it for sure, instead of losing the whole generation"
    ) in summary


_PLUS10_LIMIT_AFTER_BETA3 = (
    '- **On Forge and Forge Neo, "Run ADetailer on an image" keeps 28 steps, CFG scale 7 and the '
    'first sampler until ADetailer has seen the main model loaded**, also after "Reload UI" in '
    "Settings, which makes ADetailer forget the models it had seen loaded, when the model is of a "
    "family that the header of its file does not tell (such as Z-Image, Qwen-Image, Lumina, Wan, "
    "Anima or Flux.2 Klein), a file in another format (a Flux model in GGUF) or a Flux model in "
    "Nunchaku (SVDQ) format. Make one generation with that model before the run (with ADetailer "
    "on, outside manual mode; with ADetailer off, right before the run), or run it twice: once a "
    "run has loaded the model with its own files, the next run takes the preset; or tick the "
    'tab\'s "Use separate ..." options'
)


def test_the_stable_known_issues_have_the_limit_found_after_beta3():
    # The known issues of the stable plus.10 said "beta 3 added none", while
    # the fixes made after beta 3 found a limit of the values "Run ADetailer
    # on an image" takes from beta 3. Both files now list it, as plus.9 did
    # with "Two more limits were found after beta 3".
    stable = _after_beta3_changelog_section(_public_docs()["CHANGELOG.md"])
    issues = stable.split("\n**Known issues**\n")[1]
    assert "beta 3 added none" not in issues
    assert "(the beta 3 section lists none of its own)" in issues
    head, items = issues.split(" One more limit was found after beta 3:\n\n")
    assert "\n" not in head.strip()
    assert items.startswith(
        _PLUS10_LIMIT_AFTER_BETA3
        + '. The README\'s "Run ADetailer on an image" says when ADetailer has seen a model loaded.'
    )
    known = _readme_section("### Known issues\n", "\nMore symptoms, with what to do")
    assert "beta 3 added none" not in known
    assert "beta 3 has no notes of its own, and the limit found after it is the last item below." in known
    last = [line for line in known.splitlines() if line.startswith("- **")][-1]
    assert last == _PLUS10_LIMIT_AFTER_BETA3 + ": see [Run ADetailer on an image](#run-adetailer-on-an-image)."
    # The section it points at explains the same cases and the same advice.
    run = _readme_section("### Run ADetailer on an image\n", "\n### ")
    for words in (
        "Z-Image, Qwen-Image, Lumina, Wan, Anima or Flux.2 Klein",
        "such as a Flux model in GGUF",
        "Flux model in Nunchaku (SVDQ) format",
        '"Reload UI" in Settings starts a new session: ADetailer then forgets the models it had seen loaded',
        "make one generation with it first, with ADetailer on (outside manual mode) or right before the run, "
        'or tick the tab\'s "Use separate ..." options',
        "the run uses 28 steps, CFG scale 7, the WebUI's first sampler",
    ):
        assert words in run


def test_the_stable_notes_say_the_rare_case_of_callback_map_is_fixed():
    # "In this release one rare case could do it" could be read as a case
    # that still happens: it is the case the fix closes.
    stable = _after_beta3_changelog_section(_public_docs()["CHANGELOG.md"])
    entry = next(
        line for line in stable.splitlines()
        if line.startswith("- **The copy of the WebUI's script runner that the detailer pass runs")
    )
    assert "In this release one rare case could do it" not in entry
    assert "Before this fix, one rare case could do it: the scripts chosen in Settings" in entry


def test_the_readme_known_issues_count_those_that_come_from_plus9():
    # The README said "The first five come from plus.9 or earlier; the other
    # known issue of plus.9 is fixed". plus.9 had five known issues: four are
    # still the first four, the third (Styles) is now the three rare cases.
    def titles(section):
        return [
            line[: line.index("**", 4) + 2]
            for line in section.splitlines() if line.startswith("- **")
        ]

    plus9 = titles(_readme_section("### Known issues of plus.9\n", "\nMore symptoms, with what to do"))
    known = _readme_section("### Known issues\n", "\nMore symptoms, with what to do")
    plus10 = titles(known)
    assert len(plus9) == 5
    assert plus9.index("- **Styles can still be applied twice.**") == 2
    assert plus10[:4] == [title for title in plus9 if "Styles" not in title]
    assert plus10[4] == "- **Styles can still be applied twice in three rare cases.**"
    assert not set(plus10[5:]) & set(plus9)
    assert "The first five come from plus.9" not in known
    assert (
        "The first four come from plus.9 or earlier (see [Known issues of plus.9](#known-issues-of-plus9)); "
        "the fifth is what is left of the third known issue of plus.9, the Styles applied twice, "
        "which beta 2 fixed apart from three rare cases."
    ) in known


def test_the_readme_switch_section_has_no_note_on_options_of_an_older_version():
    # Once the stable plus.10 is out, beta and main are both plus.10: the
    # note that plus.9 and beta 1 ignore the options of beta 2 is gone, as
    # the README of the stable plus.9 had no such note in this section.
    section = _readme_section("### Switch to the beta and back\n", "\n### ")
    assert "ignored by plus.9" not in section
    assert "plus.10 beta 2 added" not in section
    assert (
        "Your presets and remembered settings stay as they are in both directions. "
        "A beta in testing is also on the Releases page, marked as a pre-release; "
        "the `beta` branch can be ahead of it."
    ) in section


# Forge Neo: Flux.2 (Klein), MOSS, PiD and Qwen-Image 2.1 have a VAE that
# needs sides in multiples of 16. With a side that is a multiple of 8 only
# (1000 x 1000) the pass stopped with an einops error and the region was left
# as it was.


def _forge_model(ratio, module="backend.diffusion_engine.flux2"):
    cls = type("Engine", (), {"__module__": module})
    model = cls()
    model.forge_objects = SimpleNamespace(vae=SimpleNamespace(downscale_ratio=ratio))
    return model


def _forge_data(loaded="main", wanted="main"):
    """modules.sd_models.model_data of Forge: the model loaded (forge_hash)
    and the one the settings ask for (forge_loading_parameters)."""
    params = {"checkpoint_info": wanted}
    data = SimpleNamespace(
        forge_loading_parameters=params,
        forge_hash=str({"checkpoint_info": loaded}) if loaded else "",
    )
    return SimpleNamespace(sd_models=SimpleNamespace(model_data=data))


def _vae_helpers(modules=None):
    host = {} if modules is None else {"modules": modules}
    return _load_script(
        functions={"_vae_size_multiple", "_fit_vae_size", "_forge_other_model_pending"},
        assigns={"_MODEL_OVERRIDES", "_VAE_SIZE_REPORTED"},
        **host,
    )


@pytest.mark.parametrize(
    ("model", "overrides", "multiple"),
    [
        (None, {}, 8),  # AUTOMATIC1111 and reForge: no Forge VAE
        ("plain", {}, 8),
        ("sdxl", {}, 8),
        ("flux2", {}, 16),
        ("video", {}, 16),
        ("bool", {}, 8),
        ("sdxl", {"sd_model_checkpoint": "other"}, 16),
        ("sdxl", {"forge_additional_modules": ["vae"]}, 16),
        ("sdxl", {"sd_vae": "vae"}, 16),
        ("sdxl", {"CLIP_stop_at_last_layers": 2}, 8),
        ("flux2", {"sd_model_checkpoint": "other"}, 16),
    ],
)
def test_vae_size_multiple_follows_the_vae_of_the_pass(model, overrides, multiple):
    runtime = _vae_helpers()
    models = {
        "plain": SimpleNamespace(),
        "sdxl": _forge_model(8, "backend.diffusion_engine.sdxl"),
        "flux2": _forge_model(16),
        "video": _forge_model((4, 16, 16), "backend.diffusion_engine.wan"),
        "bool": _forge_model(True),
    }
    p2 = SimpleNamespace(sd_model=models.get(model), override_settings=overrides)

    assert runtime._vae_size_multiple(p2) == multiple


def test_vae_size_multiple_is_8_when_the_model_cannot_be_read():
    class Broken:
        @property
        def forge_objects(self):
            raise RuntimeError

    runtime = _vae_helpers()
    assert runtime._vae_size_multiple(SimpleNamespace(sd_model=Broken())) == 8
    assert runtime._vae_size_multiple(SimpleNamespace()) == 8


@pytest.mark.parametrize(
    ("size", "multiple", "fitted"),
    [
        ((1000, 1000), 16, (992, 992)),
        ((1024, 1000), 16, (1024, 992)),
        ((1024, 1024), 16, (1024, 1024)),
        ((40, 72), 16, (64, 64)),
        ((1004, 1000), 8, (1004, 1000)),  # the models that need 8: as before
        ((1000, 1000), 8, (1000, 1000)),
    ],
)
def test_fit_vae_size_rounds_down_to_the_multiple(size, multiple, fitted, capsys):
    runtime = _vae_helpers()

    assert runtime._fit_vae_size(*size, multiple) == fitted
    out = capsys.readouterr().out
    if fitted == size:
        assert out == ""
    else:
        assert f"{size[0]}x{size[1]} -> {fitted[0]}x{fitted[1]}" in out
        assert f"multiples of {multiple}" in out


@pytest.mark.parametrize(
    ("ratio", "size"), [(16, (992, 992)), (8, (1000, 1000)), (None, (1000, 1000))]
)
def test_fix_p2_gives_the_pass_the_multiple_its_vae_needs(ratio, size):
    from adetailer.args import ADetailerArgs, InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    runtime = _load_script(
        methods={
            "fix_p2", "get_dynamic_denoise_strength", "get_optimal_crop_image_size",
            "get_seed", "get_each_tab_seed",
        },
        opts=SimpleNamespace(data={}),
        shared=SimpleNamespace(opts=SimpleNamespace(data={}), sd_model=None),
        get_i=lambda _p: 0,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )
    model = _forge_model(ratio) if ratio is not None else None
    # The user's own size, as in the live test: 1000 x 1000.
    p2 = SimpleNamespace(
        width=1000, height=1000, denoising_strength=0.3, sd_model=model,
        override_settings={},
    )
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_use_inpaint_width_height=True,
        ad_inpaint_width=1000, ad_inpaint_height=1000,
    )
    outer = SimpleNamespace(seed=1, subseed=1, all_seeds=[1], all_subseeds=[1])

    runtime.AfterDetailerScript().fix_p2(
        outer, p2, SimpleNamespace(image=Image.new("RGB", (1000, 1000))), args,
        SimpleNamespace(bboxes=[[300, 100, 600, 500]]), 0,
    )

    assert (p2.width, p2.height) == size


def _anima_helpers(data, modules=None):
    host = {} if modules is None else {"modules": modules}
    return _load_script(
        functions={
            "_anima_reference_off", "_anima_reference_restore", "_forge_other_model_pending",
        },
        opts=SimpleNamespace(data=data),
        **host,
    )


@pytest.mark.parametrize(
    ("value", "module", "overrides", "turned_off"),
    [
        (True, "backend.diffusion_engine.anima", {}, True),
        (True, "backend.diffusion_engine.sdxl", {"sd_model_checkpoint": "anima"}, True),
        (True, "backend.diffusion_engine.sdxl", {}, False),
        (True, "backend.diffusion_engine.flux2", {"sd_vae": "vae"}, False),
        (False, "backend.diffusion_engine.anima", {}, False),
        (None, "backend.diffusion_engine.anima", {}, False),
    ],
)
def test_anima_reference_is_off_only_for_a_pass_that_may_run_anima(
    value, module, overrides, turned_off
):
    data = {} if value is None else {"anima_do_reference": value}
    runtime = _anima_helpers(data)
    p2 = SimpleNamespace(sd_model=_forge_model(8, module), override_settings=overrides)

    saved = runtime._anima_reference_off(p2)

    assert (saved is not None) is turned_off
    if turned_off:
        assert data["anima_do_reference"] is False
    runtime._anima_reference_restore(saved)
    assert data == ({} if value is None else {"anima_do_reference": value})


def test_anima_reference_comes_back_after_a_pass_that_fails():
    # The pass wraps process_images: the option comes back also when the
    # region fails, and the next region (and the next generation) has it.
    data = {"anima_do_reference": True}
    state = SimpleNamespace(
        interrupted=False, skipped=False, job_count=0,
        assign_current_image=lambda _image: None,
    )
    seen = []

    def process_images(_p):
        seen.append(data["anima_do_reference"])
        msg = "einops"
        raise RuntimeError(msg)

    before = Image.new("RGB", (8, 8), "white")
    pred = SimpleNamespace(preview=before)
    runtime = _load_runtime(
        state=state, shared=SimpleNamespace(state=state),
        re=re, time=time, copy=copy, get_i=lambda _p: 0,
        parse_csv=lambda text: text.split(","),
        is_skip_img2img=lambda _p: False,
        _ad_verbose=lambda: False,
        _verbose_pass_header=lambda *_args: None,
        _verbose_detection=lambda *_args: None,
        disable_safe_unpickle=nullcontext,
        ultralytics_predict=lambda *_args, **_kwargs: pred,
        ensure_pil_image=lambda image, _mode: image,
        process_images=process_images,
        NansException=type("NansException", (Exception,), {}),
        opts=SimpleNamespace(data=data),
    )
    script = runtime.AfterDetailerScript()
    pp = SimpleNamespace(image=before)
    script.ultralytics_device = "cpu"
    model = _forge_model(8, "backend.diffusion_engine.anima")
    script.get_i2i_p = lambda *_args: SimpleNamespace(
        init_images=[pp.image], prompt="face", close=lambda: None,
        sd_model=model, override_settings={},
    )
    script.get_prompt = lambda *_args: (["face"], [""])
    script.get_ad_model = lambda _name: "model.pt"
    script.pred_preprocessing = lambda *_args: [before, before]
    script.save_image = lambda *_args, **_kwargs: None
    script.i2i_prompts_replace = lambda *_args: None
    script._apply_inline_class_prompts = lambda *_args: None
    script._apply_auto_class_guard = lambda *_args: None
    script.fix_p2 = lambda *_args: None
    script.compare_prompt = lambda *_args, **_kwargs: None

    class Args(SimpleNamespace):
        def copy(self, update):
            return Args(**{**vars(self), **update})

    args = Args(
        ad_classes_sequential=False, ad_model_classes="",
        ad_model_classes_exclude=False, ad_class_prompts="",
        ad_model="model.pt", ad_confidence=0.3, ad_use_bbox_mask=False,
        ad_detection_resolution=0, is_mediapipe=lambda: False,
    )

    assert script._postprocess_image_inner(
        SimpleNamespace(extra_generation_params={}), pp, args
    ) is False
    # Off during both regions, back on after each one.
    assert seen == [False, False]
    assert data == {"anima_do_reference": True}


@pytest.mark.parametrize(
    ("loaded", "wanted", "model", "sure_only", "multiple"),
    [
        # The model loaded is the one the pass runs: its VAE decides.
        ("main", "main", "sdxl", False, 8),
        ("main", "main", "flux2", False, 16),
        # Another model of the settings loads inside the pass (after a tab
        # with its own checkpoint, or a checkpoint picked without generating).
        ("tab", "main", "sdxl", False, 16),
        # With the whole picture redrawn only what is known for sure.
        ("tab", "main", "sdxl", True, 8),
        ("tab", "main", "flux2", True, 16),
        # Forge's placeholder before the first model is loaded.
        ("", "main", "placeholder", False, 16),
        ("", "main", "placeholder", True, 8),
    ],
)
def test_vae_size_multiple_when_the_pass_loads_another_model(
    loaded, wanted, model, sure_only, multiple
):
    runtime = _vae_helpers(_forge_data(loaded, wanted))
    models = {
        "sdxl": _forge_model(8, "backend.diffusion_engine.sdxl"),
        "flux2": _forge_model(16),
        "placeholder": type("FakeInitialModel", (), {})(),
    }
    p2 = SimpleNamespace(sd_model=models[model], override_settings={})

    assert runtime._vae_size_multiple(p2, sure_only=sure_only) == multiple


def test_vae_size_multiple_is_16_for_a_vae_that_packs_latent_pairs():
    # Forge Neo's Mugen VAE says 8 but packs 2x2 latent pixels like Flux.2's.
    runtime = _vae_helpers(_forge_data())
    model = _forge_model(8, "backend.diffusion_engine.mugen")
    model.forge_objects.vae.first_stage_model = SimpleNamespace(ps=[2, 2])
    p2 = SimpleNamespace(sd_model=model, override_settings={})

    assert runtime._vae_size_multiple(p2) == 16
    assert runtime._vae_size_multiple(p2, sure_only=True) == 16


def test_vae_size_line_is_printed_once_per_size(capsys):
    runtime = _vae_helpers()
    for _ in range(3):
        assert runtime._fit_vae_size(1000, 1000, 16) == (992, 992)
    assert capsys.readouterr().out.count("1000x1000 -> 992x992") == 1
    runtime._fit_vae_size(1000, 1080, 16)
    assert "1000x1080 -> 992x1072" in capsys.readouterr().out


def test_anima_reference_is_off_when_the_pass_loads_another_model():
    data = {"anima_do_reference": True}
    runtime = _anima_helpers(data, _forge_data("tab", "main"))
    p2 = SimpleNamespace(
        sd_model=_forge_model(8, "backend.diffusion_engine.sdxl"), override_settings={}
    )

    saved = runtime._anima_reference_off(p2)
    assert data["anima_do_reference"] is False
    runtime._anima_reference_restore(saved)
    assert data["anima_do_reference"] is True


def _fix_p2_runtime(modules, opts_data=None, shared_data=None):
    from adetailer.args import InpaintBBoxMatchMode
    from adetailer.opts import dynamic_denoise_strength, optimal_crop_size

    return _load_script(
        methods={
            "fix_p2", "get_dynamic_denoise_strength", "get_optimal_crop_image_size",
            "get_seed", "get_each_tab_seed",
        },
        opts=SimpleNamespace(data=opts_data or {}),
        shared=SimpleNamespace(opts=SimpleNamespace(data=shared_data or {}), sd_model=None),
        modules=modules,
        get_i=lambda _p: 0,
        InpaintBBoxMatchMode=InpaintBBoxMatchMode,
        dynamic_denoise_strength=dynamic_denoise_strength,
        optimal_crop_size=optimal_crop_size,
    )


@pytest.mark.parametrize(
    ("only_masked", "loaded", "size"),
    [(True, "tab", (992, 992)), (False, "tab", (1000, 1000)), (True, "main", (1000, 1000))],
)
def test_fix_p2_whole_picture_keeps_the_size_unless_the_vae_needs_16(
    only_masked, loaded, size
):
    from adetailer.args import ADetailerArgs

    runtime = _fix_p2_runtime(_forge_data(loaded, "main"))
    # An SDXL model loaded while the pass may load another one: a crop goes to
    # 16, which suits every VAE; the whole picture keeps its size.
    p2 = SimpleNamespace(
        width=1000, height=1000, denoising_strength=0.3, override_settings={},
        sd_model=_forge_model(8, "backend.diffusion_engine.sdxl"),
    )
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_inpaint_only_masked=only_masked,
        ad_use_inpaint_width_height=True, ad_inpaint_width=1000, ad_inpaint_height=1000,
    )
    outer = SimpleNamespace(seed=1, subseed=1, all_seeds=[1], all_subseeds=[1])

    runtime.AfterDetailerScript().fix_p2(
        outer, p2, SimpleNamespace(image=Image.new("RGB", (1000, 1000))), args,
        SimpleNamespace(bboxes=[[300, 100, 600, 500]]), 0,
    )

    assert (p2.width, p2.height) == size


def test_fix_p2_fits_the_scaled_size_under_the_max_inpaint_size_to_16():
    from adetailer.args import ADetailerArgs

    runtime = _fix_p2_runtime(_forge_data(), opts_data={"ad_max_inpaint_side": 1000})
    p2 = SimpleNamespace(
        width=1000, height=1000, denoising_strength=0.3, override_settings={},
        sd_model=_forge_model(16),
    )
    args = ADetailerArgs(
        ad_model="face_yolov8n.pt", ad_use_resolution_scale=True, ad_resolution_scale=3.0,
    )
    outer = SimpleNamespace(seed=1, subseed=1, all_seeds=[1], all_subseeds=[1])

    runtime.AfterDetailerScript().fix_p2(
        outer, p2, SimpleNamespace(image=Image.new("RGB", (1000, 1000))), args,
        SimpleNamespace(bboxes=[[300, 100, 610, 455]]), 0,
    )

    assert p2.width % 16 == 0
    assert p2.height % 16 == 0
    assert max(p2.width, p2.height) <= 1000
