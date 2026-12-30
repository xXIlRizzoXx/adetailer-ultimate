from __future__ import annotations

import json
import platform
import re
import sys
import textwrap
import time
import traceback
import weakref
from collections.abc import Sequence
from copy import copy
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import gradio as gr
from PIL import Image, ImageChops

try:
    from rich import print  # noqa: A004  Shadowing built-in 'print'
except ImportError as _rich_error:
    # A WebUI started with --skip-install, or a failed install: one plain line
    # that names the package and how to install it (not through rich, which is
    # what is missing), then the error as before.
    _rich_line = (
        "[-] ADetailer: the Python package 'rich' cannot be imported "
        f"({_rich_error}), so ADetailer cannot load. Start the WebUI once "
        "without --skip-install, or install it with the WebUI's Python: "
        'python -m pip install "rich>=13.0.0"\n'
    )
    sys.stderr.write(_rich_line.encode("ascii", "backslashreplace").decode("ascii"))
    raise

import modules
from aaaaaa.conditional import create_binary_mask, schedulers
from aaaaaa.helper import (
    PPImage,
    copy_extra_params,
    disable_safe_unpickle,
    pause_total_tqdm,
    preserve_prompts,
)
from aaaaaa.p_method import (
    add_model_hashes,
    drop_resolved_prompts,
    end_resolved_prompts,
    get_i,
    is_img2img_inpaint,
    is_inpaint_only_masked,
    is_skip_img2img,
    keep_resolved_prompts,
    merge_network_hashes,
    need_call_postprocess,
    need_call_process,
    note_used_prompts,
    restore_network_hashes,
    start_resolved_prompts,
)
from aaaaaa.traceback import rich_traceback
from aaaaaa.ui import (
    ENABLE_AT_STARTUP_CHOICES,
    WebuiInfo,
    _same_model,
    adui,
    apply_enable_at_startup,
    on_cn_model_update,
    ordinal,
    split_sampler_name,
    suffix,
)
from adetailer import (
    ADETAILER,
    __version__,
    get_models,
    mediapipe_predict,
    ultralytics_predict,
)
from adetailer.args import (
    ALL_ARGS,
    BBOX_SORTBY,
    BBOX_SORTBY_MORE,
    BUILTIN_SCRIPT,
    INPAINT_BBOX_MATCH_MODES,
    INPAINT_MASKED_CONTENT,
    SCRIPT_DEFAULT,
    ADetailerArgs,
    InpaintBBoxMatchMode,
    SkipImg2ImgOrig,
)
from adetailer.classes import (
    _has_token,
    build_class_guard,
    get_model_class_names,
    parse_csv,
    resolve_class_ids,
)
from adetailer.common import PredictOutput, ensure_pil_image, safe_mkdir
from adetailer.mask import (
    filter_by_indices,
    filter_by_ratio,
    filter_k_by,
    filter_overlapping,
    has_intersection,
    is_all_black,
    mask_preprocess,
    parse_indices,
    sort_bboxes,
    visible_mask_blur,
)
from adetailer.opts import dynamic_denoise_strength, optimal_crop_size
from adetailer.persistence import new_page
from adetailer.subject_guide import append_to_prompt, keep_weight, main_then_text, weight_last
from adetailer.ultralytics import warn_missing_ultralytics
from controlnet_ext import (
    CNHijackRestore,
    ControlNetExt,
    cn_allow_script_control,
    controlnet_exists,
    controlnet_type,
    get_cn_models,
)
from modules import images, paths, script_callbacks, scripts, shared

try:
    from modules.options import OptionDiv  # Forge / Forge Neo only; not re-exported via modules.shared
except ImportError:
    # A1111 vanilla's `modules.options` doesn't ship `OptionDiv` (issue #2,
    # arch-official). A hard import here crashed the whole extension at load
    # on A1111. Degrade gracefully: the only thing we lose there is the
    # cosmetic reset-settings divider, which is guarded on use below.
    OptionDiv = None
try:
    from modules.devices import NansException
except ImportError:
    # A WebUI without it would not load the extension at all: a class that
    # nothing raises, so a failing pass is handled like any other error.
    class NansException(Exception):  # noqa: N818
        pass
from modules.processing import (
    Processed,
    StableDiffusionProcessingImg2Img,
    create_infotext,
    process_images,
)
from modules.sd_samplers import all_samplers
from modules.shared import cmd_opts, opts, state

if TYPE_CHECKING:
    from fastapi import FastAPI

# Raise PIL's decompression-bomb ceiling so the "Run ADetailer on an image",
# batch-folder and detection-preview tools accept large upscales. Gradio's Image
# component PIL.open()s the dropped file BEFORE our code runs, and some WebUIs
# leave PIL's ~179 MP default in place, so a big drop raises a
# DecompressionBombError and the detector never even sees the image. The
# ceiling is only ever raised, never lowered, and stays a generous finite cap
# so a genuinely absurd image is still refused. Reported during testing (a 216 MP upscale).
try:
    if (
        Image.MAX_IMAGE_PIXELS is not None
        and Image.MAX_IMAGE_PIXELS < 1_000_000_000
    ):
        Image.MAX_IMAGE_PIXELS = 1_000_000_000
except Exception:  # noqa: BLE001
    pass

PARAMS_TXT = "params.txt"

# Sub-folder (relative to the resolved ADetailer output directory) where every
# NON-final ADetailer image is written: mask previews (-ad-preview), the
# pre-ADetailer image (-ad-before), and the per-pass intermediate steps
# (-ad-step-N). Keeps the main gallery folder containing ONLY the final
# results. The final image itself is saved by the WebUI's own pipeline, never
# through Script.save_image, so routing the whole method here doesn't touch it.
AD_EXTRA_SUBDIR = "adetailer-steps"
# Settings > ADetailer "Show detection previews in the results gallery": at
# most this many previews per generation are kept in memory and shown.
_GALLERY_PREVIEWS_MAX = 32
# Dedicated top-level folder for "Run ADetailer on an image" results (issue #4),
# created as a SIBLING of the txt2img / img2img output folders — see
# run_detailer_on_image. Keeps these standalone results out of the normal
# generation folders.
AD_APPLY_SUBDIR = "ADetailer-Inpaint"

no_huggingface = getattr(cmd_opts, "ad_no_huggingface", False)
adetailer_dir = Path(paths.models_path, "adetailer")
safe_mkdir(adetailer_dir)

extra_models_dirs = shared.opts.data.get("ad_extra_models_dir", "")
model_mapping = get_models(
    adetailer_dir,
    # Without the quotes of Windows' "Copy as path". A null set through the
    # API or in config.json is kept by the WebUI.
    *(d.strip().strip('"').strip() for d in str(extra_models_dirs or "").split("|")),
    huggingface=not no_huggingface,
)
# Reload UI runs this file again but keeps the adetailer package: drop the
# class names read before, as the 🔄 does, for a detector replaced by a file
# of the same name.
try:
    get_model_class_names.cache_clear()
except Exception:  # noqa: BLE001
    pass
# And the ControlNet models, for one added since (AUTOMATIC1111).
try:
    get_cn_models(fresh=True)
except Exception:  # noqa: BLE001
    pass

txt2img_submit_button = img2img_submit_button = None
txt2img_submit_button = cast(gr.Button, txt2img_submit_button)
img2img_submit_button = cast(gr.Button, img2img_submit_button)
# The main prompt boxes (on_after_component), None until the WebUI builds them.
txt2img_prompt_box = img2img_prompt_box = None

print(
    f"[-] ADetailer initialized. version: {__version__}, num models: {len(model_mapping)}"
)
# Ultralytics is imported at the first detection only: when it is not
# installed (a WebUI started with --skip-install), the console says so now.
warn_missing_ultralytics()

# The detector choices of the X/Y/Z plot axes, refreshed with model_mapping.
_XYZ_MODEL_LIST: list[str] = []


def refresh_model_mapping() -> list[str]:
    """Read the detector folders again, for models added or removed while the
    WebUI runs; return the detector names.

    model_mapping is updated in place, as the UI, the API and the X/Y/Z axes
    hold this same dict. Built-in models come from the local Hugging Face
    cache only: no network. A failed scan keeps the old list.
    """
    try:
        extra = shared.opts.data.get("ad_extra_models_dir", "")
        extra_dirs = (d.strip().strip('"').strip() for d in str(extra or "").split("|"))
        fresh = get_models(adetailer_dir, *extra_dirs, huggingface=False)
    except Exception as e:  # noqa: BLE001 - never cost the caller its result
        print(f"[-] ADetailer: couldn't read the detector folders again ({e}).")
        return list(model_mapping)
    model_mapping.clear()
    model_mapping.update(fresh)
    if _XYZ_MODEL_LIST:
        _XYZ_MODEL_LIST[:] = ["None", *model_mapping]
    # A detector replaced by a file of the same name may have other classes.
    try:
        get_model_class_names.cache_clear()
    except Exception:  # noqa: BLE001
        pass
    return list(model_mapping)


def _known_model(name: str) -> bool:
    # A detector added after the start is found by reading the folders again.
    if name in model_mapping:
        return True
    refresh_model_mapping()
    return name in model_mapping


# A1111/Forge LoRA + LyCORIS prompt syntax. Captures the full <lora:...> /
# <lyco:...> tag including its weights so it can be re-appended verbatim.
_LORA_TAG_RE = re.compile(r"<(?:lora|lyco):[^>]+>", re.IGNORECASE)

# Trigger-in-name convention (Anzhc/aadetailer-reforge): the substring inside
# the FIRST balanced parentheses inside a LoRA name is treated as the trigger
# word(s) that activate that LoRA's style. Example:
#   <lora:my_style (cool trigger phrase):1>  →  trigger = "cool trigger phrase"
# Non-greedy and stops at the first `)` so weirdly-nested names degrade
# gracefully rather than swallowing the `:weight>` tail.
_LORA_TRIGGER_RE = re.compile(r"\(([^)]+)\)")


def _extract_lora_tags(prompt: str) -> list[str]:
    """Return the LoRA/LyCORIS tags present in `prompt`, in order, no dedup."""
    if not prompt:
        return []
    return _LORA_TAG_RE.findall(prompt)


def _extract_lora_triggers(tags: list[str]) -> list[str]:
    """For each `<lora:name (trigger):weight>` tag, return the parenthesised
    trigger phrase. Tags without parentheses contribute nothing.

    Order is preserved. Duplicates kept; `_append_lora_triggers` drops them.
    """
    triggers: list[str] = []
    for tag in tags:
        m = _LORA_TRIGGER_RE.search(tag)
        if m:
            phrase = m.group(1).strip()
            if phrase:
                triggers.append(phrase)
    return triggers


def _merge_lora_tags(prompt: str, extras: list[str]) -> str:
    """Append `extras` to `prompt`, skipping any LoRA already present.

    A LoRA is matched by name, as the host reads it (the text after the first
    ":", case-sensitive), so one the prompt already names at another weight
    keeps that weight instead of being applied twice.
    """
    if not extras:
        return prompt
    existing = {t[1:-1].split(":")[1] for t in _LORA_TAG_RE.findall(prompt or "")}
    to_add = [t for t in extras if t[1:-1].split(":")[1] not in existing]
    if not to_add:
        return prompt
    base = (prompt or "").rstrip().rstrip(",").rstrip()
    tail = " ".join(to_add)
    return f"{base} {tail}" if base else tail


def _without_style_loras(tags: list[str], p) -> list[str]:
    """`tags` less one copy of each LoRA tag the selected styles hold.

    The host applies the styles to the detailer pass again, their LoRAs
    included: taken from the main prompt as well, they would apply twice.
    """
    styles = getattr(p, "styles", None) or []
    if not tags or not styles:
        return tags
    try:
        added = _extract_lora_tags(
            _strip_host_comments(shared.prompt_styles.apply_styles_to_prompt("", styles))
        )
    except Exception:  # noqa: BLE001 — every tag is kept, as before
        return tags
    tags = list(tags)
    for tag in added:
        if tag in tags:
            tags.remove(tag)
    return tags


def _strip_host_comments(text: str) -> str:
    """`text` as the WebUI's built-in Comments script leaves it.

    That script (modules/processing_scripts/comments.py) removes prompt
    comments from the main prompts after the styles are applied. Found like
    xyz_grid, never imported again; without it (and without the module
    Forge strips them with), or with its option off, the text is returned
    unchanged.
    """
    try:
        if not opts.data.get("enable_prompt_comments", True):
            return text
        for script in getattr(scripts, "scripts_data", None) or []:
            if script.script_class.__module__ == "comments.py":
                strip = getattr(script.module, "strip_comments", None)
                if callable(strip):
                    return strip(text)
        # lllyasviel Forge has no such script: its styles code strips the
        # comments of every pass with this module, already imported there.
        module = sys.modules.get("modules.processing_scripts.comments")
        strip = getattr(module, "strip_comments", None)
        if callable(strip):
            return strip(text)
    except Exception:  # noqa: BLE001 - a different host: leave the text
        pass
    return text


def _parse_class_prompts(text: str) -> dict[str, tuple[str, str]]:
    """Parse the multiline `ad_class_prompts` field.

    Each non-empty line must follow the format
        ``classname: positive_prompt [| negative_prompt]``
    Examples::

        face: detailed face, sharp eyes
        hand: five fingers, well-defined hand | blurry hands, extra fingers
        eye: ultra detailed iris

    Lines that don't contain ``:`` are ignored. Whitespace around values is
    stripped. The pipe ``|`` separates positive from negative; negative is
    optional and defaults to empty. A ``|`` inside ``()``, ``[]`` or ``{}``
    (prompt alternation such as ``[smiling|laughing]``) belongs to the prompt.

    Returns
    -------
    dict[str, tuple[str, str]]
        Class name -> (positive_prompt, negative_prompt). Empty strings mean
        "fall back to the tab's default" — the runtime only overrides
        non-empty entries.
    """
    result: dict[str, tuple[str, str]] = {}
    if not text:
        return result
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        class_name, _, rest = line.partition(":")
        class_name = class_name.strip()
        if not class_name:
            continue
        if "|" in rest:
            # The first "|" outside brackets (a backslash escapes the next
            # character); unbalanced brackets keep the first "|", as before.
            depth, cut, escaped = 0, -1, False
            for k, ch in enumerate(rest):
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                    if depth < 0:
                        break
                elif ch == "|" and depth == 0 and cut < 0:
                    cut = k
            if depth != 0:
                cut = rest.find("|")
            if cut < 0:
                result[class_name] = (rest.strip(), "")
            else:
                result[class_name] = (rest[:cut].strip(), rest[cut + 1 :].strip())
        else:
            result[class_name] = (rest.strip(), "")
    return result


def _class_prompt_for(
    class_prompts: dict[str, tuple[str, str]], name: str
) -> tuple[str, str] | None:
    """The `_parse_class_prompts` entry for class ``name``, matched regardless
    of case like the class filter: an exact match wins, then the only line
    whose name differs just by case. None when there is no such line."""
    if name in class_prompts:
        return class_prompts[name]
    hits = [k for k in class_prompts if k.casefold() == name.casefold()]
    return class_prompts[hits[0]] if len(hits) == 1 else None


_INLINE_CLASS_RE = re.compile(
    r"\[CLASS=([^\]]+)\](.*?)\[/CLASS\]", re.IGNORECASE | re.DOTALL
)


def _split_sep(text: str) -> list[str]:
    """The [SEP] parts of a prompt. A class block with a [SEP] inside is
    closed and opened again there, so each part keeps the class of its text."""
    low = text.lower()
    # As in _resolve_inline_class_prompt: no block, or far too many.
    if "[sep]" in low and 0 < low.count("[class=") <= 100:
        text = _INLINE_CLASS_RE.sub(
            lambda m: m.group(0).replace(
                "[SEP]", f"[/CLASS][SEP][CLASS={m.group(1)}]"
            ),
            text,
        )
    return re.split(r"\s*\[SEP\]\s*", text)


def _unmatched(opened: str, closed: str) -> tuple[str, str]:
    """The brackets of ``opened`` and of ``closed`` (":1.2))") that are left
    once the last opened go with the first closed, which have the weight."""
    ends = re.sub(r"[^)\]}]", "", closed)
    pairs = min(len(opened), len(ends))
    if not pairs:
        return opened, closed
    return opened[: len(opened) - pairs], ends[pairs:]


def _drop_emptied_parts(text: str, append: str = "") -> str:
    """Remove each part of an AND, or side of a BREAK, that a dropped class
    block (marked "\x00") left without text of its own, with its weight and
    one separator next to it: the WebUI reads it as a second, empty prompt.
    A LoRA tag alone is no text: it goes to the end. Nor is the ``append``
    text, added to the last part: it goes to the last one left. The marks go
    too; the parts that were typed empty stay."""
    loras: list[str] = []
    moved = False

    def words(text: str) -> str:
        return re.sub(r"[\s,\x00-\x02]+", " ", _LORA_TAG_RE.sub("", text)).strip()

    append = re.sub(r"(?:\s*,)*\s*\x00\s*(?:,\s*)*", ", ", _LORA_TAG_RE.sub("", append))
    # What it adds to that part: the parts of its own come after it.
    append = re.split(r"\bAND\b", append)[0]
    append = re.sub(r"\s+", " ", append).strip(" ,")
    added_words = words(re.sub(r"\s*:\s*[-+]?(?:\d+\.?|\d*\.\d+)\Z", "", append))

    def without_append(part: str) -> tuple[str, bool]:
        if added_words:
            for comma in reversed([m.start() for m in re.finditer(",", part)]):
                tail = words(part[comma:])
                if tail == added_words:
                    return part[:comma], True
                if len(tail) > len(added_words):
                    break
        return part, False

    def emptied(part: str) -> str:
        # "" with a text of its own; "added" when it holds the append text.
        if "\x00" not in part:
            return ""
        left, added = without_append(part)
        left = _LORA_TAG_RE.sub("", re.sub(r"\x01[^\x02]*\x02", "", left))
        left = re.sub(r"[\s,\x00]", "", left)
        # "(:1.2)" and "()" are not text either.
        left = re.sub(r"(?<=[(\[{])(?=[:)\]}])", "\x00", left)
        if _drop_empty_tokens(left):
            return ""
        return "added" if added else "empty"

    def group_edges(part: str) -> tuple[str, str] | None:
        # A side emptied inside a group, "([CLASS=eyes]..[/CLASS] BREAK a:1.2)":
        # what opens or closes the group, which the other sides still need.
        nonlocal moved
        if "\x00" not in part:
            return None
        body, added = without_append(part.rstrip())
        body = _LORA_TAG_RE.sub("", body).rstrip().rstrip(",").rstrip()
        opened, core, closed = re.match(
            r"(?s)((?:\s*[(\[{])*)(.*?)((?:\s*:\s*[-+]?(?:\d+\.?|\d*\.\d+))?"
            r"(?:\s*[)\]}])+)?\Z",
            body,
        ).groups("")
        gone = emptied(core)
        if not gone:
            return None
        # The groups that open and close in it go with it.
        opened = re.sub(r"\s", "", opened)
        opened, closed = _unmatched(opened, closed)
        if not opened and not closed:
            return None
        moved = moved or added or gone == "added"
        return opened, closed

    def kept(text: str, word: str) -> str:
        nonlocal moved
        bits = re.split(rf"(\b{word}\b)", text)
        out = None
        opened = ""  # by a side that went
        for k in range(0, len(bits), 2):
            part, weight = bits[k], ""
            if word == "AND":
                # The weight of the whole part, not of its last BREAK side.
                part, weight = re.match(
                    r"(?s)(.*?)(\s*:\s*[-+]?(?:\d+\.?|\d*\.\d+)"
                    r"(?:\s|<(?:lora|lyco):[^>]+>)*)?\Z",
                    part,
                ).groups("")
                # As a whole first: the append text can hold a BREAK too.
                if not emptied(part):
                    part = kept(part, "BREAK")
            if len(bits) == 1:
                return part + weight
            gone = emptied(part)
            if gone:
                moved = moved or gone == "added"
                loras.extend(_LORA_TAG_RE.findall(part + weight))
                if moved and word == "AND" and k + 2 < len(bits):
                    # Before the parts of its own that the text brought.
                    here = f"\x00{weight}" if out is None else out
                    here = append_to_prompt(here, append, True).replace("\x00, ", "")
                    out, moved = f"{here.rstrip()} ", False
                continue
            edges = group_edges(part) if word == "BREAK" else None
            if edges and (edges[0] or opened or out):
                loras.extend(_LORA_TAG_RE.findall(part))
                # Groups in which nothing is left.
                open_before, closed = _unmatched(opened, edges[1])
                opened = open_before + edges[0]
                if closed and out is not None:
                    out = f"{out.rstrip()}{closed} "
                continue
            if opened:
                space = " " if out is not None else ""
                part, opened = f"{space}{opened}{part.lstrip()}", ""
            part += weight
            if moved and word == "AND" and k + 2 < len(bits):
                # Out of a BREAK side that went: here too.
                part, moved = append_to_prompt(part, append, True) + " ", False
            out = part if out is None else out + bits[k - 1] + part
        return "\x00" if out is None else out

    if "\x00" not in text:
        return text
    was_and = re.search(r"\bAND\b", text) is not None
    text = kept(text, "AND").replace("\x00", "")
    if moved:
        text = append_to_prompt(text, append, was_and)
    return " ".join([text, *loras])


def _resolve_inline_class_prompt(
    text: str, cls: str | Sequence[str] | None, append: str = "", brought: bool = False
) -> str:
    """Resolve inline ``[CLASS=name]...[/CLASS]`` blocks for a region of class
    ``cls``.

    A block whose name matches ``cls`` (case-insensitive; the tag may list
    several comma-separated names, e.g. ``[CLASS=face,eyes]``) has its content
    kept inline; a block for a different class is removed. Text OUTSIDE any block
    is left untouched, so the intended pattern is a normal base prompt plus a few
    class-specific blocks. When ``cls`` is None (class-less model) every block is
    kept — we can't filter. ``cls`` may also be a list of classes (a merged
    region holding several): a block for any of them is kept. A prompt with no
    ``[CLASS=`` tag is returned unchanged (fast path), so the feature is inert
    unless the user opts in by typing the tags. ``append`` is the text of the
    append box, with the LoRA trigger words, already at the end of ``text``
    (see _drop_emptied_parts). ``brought``: a [PROMPT=words] token brought a
    single part of an AND, with its weight, and ``text`` can have no AND.
    """
    if not text:
        return text
    low = text.lower()
    if "[class=" not in low:
        return text
    # Defensive: the lazy regex is O(n^2) on many UNCLOSED tags. No realistic
    # prompt has 100+ class blocks, so bail (unchanged) on a malformed paste
    # rather than burn CPU once per mask per image.
    if low.count("[class=") > 100:
        return text
    wanted = {
        c.strip().casefold()
        for c in ([cls] if isinstance(cls, str) else (cls or []))
        if c and c.strip()
    }

    def _sub(m: "re.Match[str]") -> str:
        names = {n.strip().casefold() for n in m.group(1).split(",") if n.strip()}
        # An empty block too: its [PROMPT=words] can have matched nothing.
        kept = (not wanted or names & wanted) and m.group(2).strip(" ,\t\r\n")
        if not kept:
            return "\x00"
        # A weight that ends it stays the last thing of its part.
        return keep_weight(m.group(2)) if has_and else m.group(2)

    has_and = brought or bool(re.search(r"\bAND\b", text))
    if has_and:
        # Nor does the one before a block, removed or not, become text.
        *before, end = re.split(r"(?i)\[CLASS=", text)
        text = "[CLASS=".join([*map(keep_weight, before), end])
    out = _INLINE_CLASS_RE.sub(_sub, text)
    # Strip any orphan / malformed CLASS tags so they never leak into the prompt.
    out = re.sub(r"\[/?CLASS(=[^\]]*)?\]", "", out, flags=re.IGNORECASE)
    # And the parts of an AND or BREAK that only a removed block filled.
    out = _drop_emptied_parts(out, _INLINE_CLASS_RE.sub(_sub, append))
    if has_and:
        out = "".join(map(weight_last, re.split(r"(\bAND\b)", out)))
    # Tidy separators left behind by removed blocks.
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"(,\s*){2,}", ", ", out)
    return out.strip().strip(",").strip()


def _should_skip_for_hires_only(p, args) -> bool:
    """Return True when the per-tab `ad_apply_on_hires_only` toggle is on and
    the current postprocess call should be skipped.

    Important Forge Neo behaviour discovered 2026-05-19 during Test 21A:
    `postprocess_image` is called ONCE per generation, AFTER the hires.fix
    sampling pass has finished. Crucially, `p.is_hr_pass` is reset to
    False before the callback fires (see `modules/processing.py:1565`).
    So at our check time, `is_hr_pass` is ALWAYS False — checking it would
    cause us to skip even the legitimate post-hires call. There is no
    separate "pre-hires postprocess" pass in Forge Neo to opt out of.

    Effective semantics in Forge Neo:
      - Toggle off → run normally (helper is a no-op).
      - img2img → run normally (no hires concept).
      - Toggle on AND txt2img AND hires.fix enabled → run (the user wants
        ADetailer on the hires output, which is what we have).
      - Toggle on AND txt2img AND hires.fix disabled → SKIP (the user
        explicitly opted into "hires only"; no hires means no ADetailer).

    `getattr` defaults make the helper safe on forks/versions that don't
    expose `enable_hr`.
    """
    if not getattr(args, "ad_apply_on_hires_only", False):
        return False
    # img2img short-circuit: no hires concept here → toggle is a no-op.
    if isinstance(p, StableDiffusionProcessingImg2Img):
        return False
    # In Forge Neo there is no second "post-hires" postprocess call, so we
    # decide purely on whether hires.fix was enabled at all. When it is,
    # run ADetailer on the (already-hires) image. When it isn't, skip.
    return not bool(getattr(p, "enable_hr", False))


def _missing_triggers(prompt: str, triggers: list[str]) -> list[str]:
    """The `triggers` that _append_lora_triggers adds: not a
    phrase that already appears in the prompt body as whole words, ignoring
    case ("ink" is not in "pink"), or that another LoRA has just added.

    Important: the dedup haystack EXCLUDES the LoRA tags themselves. Otherwise
    a tag like `<lora:foo (cool trigger):1>` would have its parenthesised
    trigger phrase falsely matched as "already present", causing the actual
    append to be skipped — defeating the purpose of the feature. We strip
    `<lora:...>` and `<lyco:...>` tags from the haystack before comparing,
    while leaving them intact in the returned prompt.
    """
    # Compute the dedup haystack from the prompt with all LoRA/LyCORIS tags
    # removed; the tags stay in the returned prompt because we only modify
    # `haystack` for the membership check.
    haystack = _LORA_TAG_RE.sub("", prompt or "").lower()
    to_add, seen = [], set()
    for t in triggers:
        low = t.lower()
        # A letter or a digit next to it is another word, "_" is not.
        there = re.search(rf"(?<![^\W_]){re.escape(low)}(?![^\W_])", haystack)
        if low not in seen and not there:
            to_add.append(t)
        seen.add(low)
    return to_add


def _append_lora_triggers(
    prompt: str, triggers: list[str], weighted: bool = False
) -> str:
    """Append `triggers` as a comma-separated tail to `prompt`, less the ones
    it holds already (see _missing_triggers). ``weighted``: see
    append_to_prompt."""
    to_add = _missing_triggers(prompt, triggers)
    if not to_add:
        return prompt
    return append_to_prompt(prompt or "", ", ".join(to_add), weighted)


def _strip_lora_tags(prompt: str) -> str:
    """Remove every `<lora:...>` / `<lyco:...>` tag from `prompt` and tidy up
    the separators the removal leaves behind (empty comma slots, double spaces),
    so a stripped prompt reads cleanly. Returns `prompt` unchanged if empty or
    tag-free.
    """
    if not prompt or "<" not in prompt:
        return prompt
    out = _LORA_TAG_RE.sub("", prompt)
    out = re.sub(r"\s{2,}", " ", out)  # collapse gaps from inline removals
    parts = [seg.strip() for seg in out.split(",")]
    return ", ".join(seg for seg in parts if seg)


# [PROMPT] and [PROMPT=words] in a tab's prompt (the plain token has no group).
_PROMPT_TOKEN_RE = re.compile(r"\[PROMPT(?:=([^\]]*))?\]")


def _split_prompt_pieces(prompt: str, with_seps: bool = False) -> list:
    """The parts of `prompt` between its commas, stripped, empty ones dropped.
    A new line and the words BREAK and AND separate parts too (they are
    never a part). A separator inside ( ) [ ] < > { } does not split (a
    backslash escapes the next character), so `(red dress, lace:1.2)` stays
    one part; when those brackets are not balanced at the end (`i <3 cats`),
    every separator splits. With `with_seps`, each part comes as (part,
    the separators since the part before it)."""

    def split(nested: bool) -> tuple[list[str], list[str], int]:
        pieces, seps, start, depth, escaped, k = [], [], 0, 0, False, 0
        while k < len(prompt):
            ch = prompt[k]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif nested and ch in "([<{":
                depth += 1
            elif nested and ch in ")]>}":
                depth = max(0, depth - 1)
            elif depth == 0:
                word = None
                if ch in "BA" and (k == 0 or not re.match(r"\w", prompt[k - 1])):
                    word = re.compile(r"(?:BREAK|AND)\b").match(prompt, k)
                if ch in ",\n" or word:
                    size = 1 if word is None else word.end() - k
                    pieces.append(prompt[start:k])
                    seps.append(prompt[k : k + size])
                    start = k + size
                    k += size
                    continue
            k += 1
        pieces.append(prompt[start:])
        seps.append("")
        return pieces, seps, depth

    pieces, seps, depth = split(nested=True)
    if depth != 0:
        pieces, seps, _depth = split(nested=False)
    out, gap = [], []
    for piece, sep in zip(pieces, seps):
        if piece.strip():
            out.append((piece.strip(), gap) if with_seps else piece.strip())
            gap = []
        gap.append(sep)
    return out


def _filter_main_prompt(prompt: str, spec: str) -> str:
    """The parts of the main `prompt` that `[PROMPT=spec]` brings.

    `spec` lists words split by commas: a plain word keeps only the parts
    that name it, a word with "-" in front drops the parts that name it.
    With both, a part must name a plain word and none of the "-" ones. A
    word matches whole, ignoring case, with "_" read as a space; the LoRA
    tags (and hypernetwork tags) of a part and the numbers of its weights
    (":1.2") are not searched. When there is a plain word the main
    prompt's LoRA tags never come along; with only "-" words they all
    stay. No word at all brings the whole prompt, like [PROMPT]. The parts
    come as they were, weights included (that of a part of an AND too,
    while a piece of it is left), joined by the AND or BREAK that was
    between them, else by ", " (a new line too); "" when no part
    matches.
    """
    # The LoRA tags of _LORA_TAG_RE and the hypernetwork ones.
    tags = re.compile(r"<(?:lora|lyco|hypernet):[^>]+>", re.IGNORECASE)

    def norm(text: str) -> str:
        text = re.sub(r":\s*[-+]?(?:\d+\.?\d*|\.\d+)", " ", text)
        return re.sub(r"\s+", " ", text.replace("_", " ")).strip().casefold()

    keep, drop = [], []
    for word in spec.split(","):
        word = word.strip()
        minus = word.startswith("-")
        word = norm(word.lstrip("-"))
        if word:
            (drop if minus else keep).append(
                re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)")
            )
    if not keep and not drop:
        return prompt
    # In a prompt with AND the weight of each part (":0.7") is written after
    # its last piece: a part that loses that piece keeps the weight.
    has_and = re.search(r"\bAND\b", prompt) is not None
    pieces = _split_prompt_pieces(prompt, with_seps=True)
    out, gap, size = [], [], 0
    for k, (piece, seps) in enumerate(pieces):
        gap += seps
        if "AND" in seps:
            size = len(out)  # where this part of the AND starts
        text = norm(tags.sub(" ", piece))
        named = any(w.search(text) for w in drop)
        if has_and and (k + 1 == len(pieces) or "AND" in pieces[k + 1][1]):
            gone = named or (keep and not any(w.search(text) for w in keep))
            weight = re.search(
                r"\s*:\s*[-+]?(?:\d+\.?|\d*\.\d+)\s*\Z", tags.sub("", piece)
            )
            if gone and weight:
                loras = [] if keep else tags.findall(piece)
                if loras:
                    # They stay, before the weight.
                    piece = " ".join(loras) + weight.group().rstrip()
                    named = False
                elif len(out) > size:
                    out[-1] += weight.group().rstrip()
        if keep:
            if named or not any(w.search(text) for w in keep):
                continue
            if tags.search(piece):
                piece = re.sub(r"\s{2,}", " ", tags.sub("", piece)).strip()
        elif named:
            # The LoRA tags of a dropped part stay.
            piece = " ".join(tags.findall(piece))
        if piece:
            if out:
                # The separator that was between them, also across dropped
                # parts: AND before BREAK (the host splits the prompt at AND
                # first, BREAK only inside one of its parts), else a comma.
                out.append(
                    " AND " if "AND" in gap else " BREAK " if "BREAK" in gap else ", "
                )
            out.append(piece)
            gap = []
    # A part of the AND, or a side of a BREAK, that has only LoRA tags left would
    # be an empty prompt, with its weight: the tags go to the one next to it.
    weight = r"\s*:\s*[-+]?(?:\d+\.?|\d*\.\d+)\s*"

    def joined(text: str, word: str) -> str:
        parts = re.split(rf"\s+{word}\s+", text)
        if not parts[1:]:
            return text
        kept, waiting = [], []
        for part in parts:
            if re.fullmatch(rf"[\s,]*(?:{weight})?", tags.sub("", part)):
                waiting += tags.findall(part)
                continue
            kept.append(" ".join([*waiting, part]) if not kept else part)
            if kept[1:] and waiting:
                kept[-2] = " ".join([kept[-2], *waiting])
            waiting = []
        if waiting:
            kept[-1:] = [" ".join([*kept[-1:], *waiting])]
        return f" {word} ".join(kept)

    def sides(part: str) -> str:
        # The weight is that of the whole part, not of its last side.
        end = re.search(rf"{weight}\Z", part) if has_and else None
        end = end.group() if end else ""
        return joined(part[: len(part) - len(end)], "BREAK") + end

    text = "".join(out)
    if not has_and:
        return sides(text)
    return " AND ".join(map(sides, joined(text, "AND").split(" AND ")))


def _drop_empty_tokens(text: str) -> str:
    """Remove each "\\x00" (where a [PROMPT=words] token matched nothing)
    with what only it filled: the weights or groups around it, "(:1.2)",
    "(:-1)", "(:1.2:1)", "[]" or "{}", nested ones too, and one comma, new
    line, BREAK or AND next to it (the one before it only when another one,
    the end, or the end of a group or weight comes after it; between two,
    an AND stays before a BREAK). A part of an AND that held nothing else
    (a LoRA tag is no text) takes its weight along, also in a [CLASS] block.
    The rest of the text stays as it is."""
    sep = r"(?:\s*(?:,|\n|\bBREAK\b|\bAND\b)\s*)"
    before = None
    while before != text:
        before = text
        # Two next to each other are one.
        text = re.sub(r"\x00(?:(?:\s|,|\bBREAK\b|\bAND\b)*\x00)+", "\x00", text)
        text = re.sub(r"[(\[]\s*\x00\s*(?::\s*[\d.]*)?\s*[)\]]", "\x00", text)
        # Negative or several weights, and braces ("[:x:5]" is left alone).
        text = re.sub(r"\(\s*\x00\s*(?::\s*[-+]?[\d.]*\s*)+\)", "\x00", text)
        text = re.sub(r"\{\s*\x00\s*\}", "\x00", text)

    def lone(m: re.Match) -> str:
        start, tags_before, weight, tags_after = m.groups()
        tags = " ".join(_LORA_TAG_RE.findall(tags_before + tags_after))
        if not tags and weight is None:
            return m.group()
        # The tag stays with the text on the other side of the AND.
        if start.upper() == "AND":
            return f" {tags} " if tags else f"{start} \x00 "
        return f"{start}{tags}\x00 " if tags else f"{start}\x00 "

    text = re.sub(
        r"(\A|\bAND\b|\[CLASS=[^\]]*\])((?:[\s,]|<(?:lora|lyco):[^>]+>)*)\x00[\s,]*"
        r"(:\s*[-+]?(?:\d+\.?|\d*\.\d+))?((?:[\s,]|<(?:lora|lyco):[^>]+>)*)"
        r"(?=\Z|\bAND\b|\[/CLASS\])",
        lone,
        text,
        flags=re.IGNORECASE,
    )

    def one_sep(m: re.Match) -> str:
        # Between two separators: AND before BREAK, as in _filter_main_prompt,
        # else the one after it.
        for word in ("AND", "BREAK"):
            for side in m.groups():
                if re.search(rf"\b{word}\b", side):
                    return side
        return m.group(2)

    text = re.sub(rf"({sep})\x00({sep})", one_sep, text)
    # The first thing in a block, as at the start of the prompt.
    text = re.sub(r"(?i)(\[CLASS=[^\]]*\])\s*\x00", "\\1\x00", text)
    # The separator before it goes also at the end of a group or weight.
    return re.sub(
        rf"^\s*\x00(?:{sep}|\s*)|{sep}\x00(?=\s*(?:$|[)\]}}:|]|\[/CLASS\])|{sep})|\x00{sep}|\s*\x00",
        "",
        text,
    )


def _sr_around_tokens(text: str, pairs) -> str:
    """`text` with the X/Y/Z Prompt S/R `pairs` applied around its [PROMPT] and
    [PROMPT=words] tokens, not to their words."""
    bits = re.split(r"(\[PROMPT(?:=[^\]]*)?\])", text)
    for pair in pairs:
        bits[0::2] = [bit.replace(pair.s, pair.r) for bit in bits[0::2]]
    return "".join(bits)


def _empty_prompt_note(ad_prompt: str, prompts: list[str], n: int) -> str:
    """The console line for tab `n` when a part of its prompt came out empty
    because its [PROMPT=words] tokens matched nothing; "" otherwise. The
    parts are those of the pass: split once the prompt comments are gone."""
    raw = re.split(r"\s*\[SEP\]\s*", _strip_host_comments(ad_prompt or ""))
    for k, out in enumerate(prompts):
        if k >= len(raw) or (out or "").strip():
            continue
        tokens = [
            m.group(0)
            for m in _PROMPT_TOKEN_RE.finditer(raw[k])
            if re.sub(r"[\s,-]", "", m.group(1) or "")
        ]
        if tokens:
            names = " ".join(tokens).encode("ascii", "backslashreplace").decode()
            return (
                f"[-] ADetailer: tab {n + 1} prompt is empty: {names} "
                "matched no part of the main prompt."
            )
    return ""


# A LoRA tag as the host reads it: its kind, then the name up to the next ":".
_LORA_NAME_RE = re.compile(r"<(lora|lyco):([^>]+)>")


def _repeated_lora_note(p, p2, n: int, runner=None) -> str:
    """The console line for tab `n` when the prompt of a region of its
    detailer pass names the same LoRA more than once; "" otherwise.

    Read on the region's final prompt, `p2.prompt` with the styles the host
    still adds to it. The host loads a LoRA once for each tag it finds
    there, whatever the weights, so a LoRA named twice gets a stronger effect
    than one tag asks for (the classic Forge alone keeps one of two tags that
    are exactly the same). A tag in the negative prompt is never loaded, so
    it is not counted. A "lyco" tag counts only where the host reads it as
    a LoRA tag (AUTOMATIC1111, reForge; Forge and Forge Neo ignore it). With
    Dynamic Prompts among the scripts of the pass (`runner`), the branches
    of a {a|b} block are not added up, and a tag whose name it still has to
    draw is not counted; with the "wildcards" extension among them, a tag
    with a __name__ wildcard in its name is not counted either. A tag without
    a name never is. Once per generation, tab and LoRA. A warning only: the
    prompt stays as it is.
    """
    try:
        text = p2.prompt
        styles = getattr(p2, "styles", None) or []
        if styles:
            try:
                text = shared.prompt_styles.apply_styles_to_prompt(text, styles)
            except Exception:  # noqa: BLE001 — the prompt alone
                text = p2.prompt
        if not isinstance(text, str) or "<" not in text:
            return ""
        kinds = {"lora"}
        try:
            host = sys.modules["modules.extra_networks"]
            # The host looks a tag's kind up in its registry, then its aliases.
            known = {**host.extra_network_aliases, **host.extra_network_registry}
            kinds = {
                kind
                for kind in ("lora", "lyco")
                if known.get("lora") is not None and known.get(kind) is known["lora"]
            }
        except Exception:  # noqa: BLE001 — a host that cannot be asked: "lora" only
            kinds = {"lora"}

        def count(part: str) -> dict[str, int]:
            found: dict[str, int] = {}
            for kind, body in _LORA_NAME_RE.findall(part):
                name = body.split(":")[0]
                # A tag without a name names no LoRA.
                if kind in kinds and name.strip():
                    found[name] = found.get(name, 0) + 1
            return found

        # Dynamic Prompts, when it runs in the pass (as _without_dynamic_prompts
        # tells; a prompt with a "{" keeps it), leaves one branch of a {a|b}
        # block: outside the blocks every tag counts, a block adds only the
        # tags every one of its branches has. A block inside another, one
        # that can keep more branches ("2$$"), a ${variable}, a %{wrap}, a
        # block left open: not sure, nothing counted there.
        blocks: list[str] = []
        try:
            dynamic = any(
                Path(str(getattr(script, "filename", "") or "")).stem
                == "dynamic_prompting"
                for script in runner.alwayson_scripts
            )
            # The "wildcards" extension draws each __name__ by itself too.
            wildcards = any(
                Path(str(getattr(script, "filename", "") or "")).stem
                in ("wildcards", "wildcard_recursive")
                for script in runner.alwayson_scripts
            )
            if dynamic or wildcards:
                # A tag whose name Dynamic Prompts still has to draw (a block
                # or a wildcard in it) names no LoRA yet: two of them can be
                # two LoRAs, so they are not counted.
                unsure = ["{", "}", "__"] if dynamic else ["__"]
                wrap = opts.data.get("dp_parser_wildcard_wrap") if dynamic else None
                if isinstance(wrap, str) and wrap.strip():
                    unsure.append(wrap.strip())
                text = _LORA_NAME_RE.sub(
                    lambda tag: ""
                    if any(mark in tag.group(2).split(":")[0] for mark in unsure)
                    else tag.group(0),
                    text,
                )
            # Its own variant marker (Settings > Dynamic Prompts) in the
            # prompt: its blocks cannot be told here, so nothing is said.
            mark = opts.data.get("dp_parser_variant_start") if dynamic else None
            if isinstance(mark, str) and mark.strip() not in ("", "{"):
                if mark.strip() in text:
                    return ""
                dynamic = False
        except Exception:  # noqa: BLE001 — no script runner: every tag counts
            dynamic = False
        if dynamic:
            outside, depth, start, plain = "", 0, 0, True
            for k, char in enumerate(text):
                if char == "{":
                    if depth == 0:
                        start = k
                        plain = text[max(k - 1, 0) : k] not in ("$", "%")
                    else:
                        plain = False
                    depth += 1
                elif char == "}" and depth:
                    depth -= 1
                    if depth == 0 and plain and "$$" not in text[start:k]:
                        blocks.append(text[start + 1 : k])
                elif depth == 0:
                    outside += char
            text = outside
        counts = count(text)
        for block in blocks:
            branches = [count(branch) for branch in block.split("|")]
            for name in branches[0]:
                sure = min(branch.get(name, 0) for branch in branches)
                if sure:
                    counts[name] = counts.get(name, 0) + sure
        noted = getattr(p, "_ad_repeated_lora_noted", None)
        if not isinstance(noted, set):
            noted = set()
        new = [
            name
            for name, count in counts.items()
            if count > 1 and (n, name) not in noted
        ]
        if not new:
            return ""
        noted.update((n, name) for name in new)
        p._ad_repeated_lora_noted = noted
        listed = ", ".join(f"{name!a} ({counts[name]} times)" for name in new)
        line = (
            f"[-] ADetailer: tab {n + 1} names the same LoRA more than once in "
            f"the prompt of its detailer pass: {listed}. The WebUI can apply a "
            "LoRA once per tag (a stronger effect). Keep one tag: [PROMPT] and "
            "a blank prompt already bring the main prompt's LoRAs; the append "
            "text and the styles add their own."
        )
        # sys.stdout, not the rich print: it would read "[PROMPT]" as markup.
        sys.stdout.write(line + "\n")
        return line
    except Exception:  # noqa: BLE001 — a warning never breaks the pass
        return ""


# The pass's settings that make it run on another model than the one it
# started with (see get_override_settings).
_MODEL_OVERRIDES = ("sd_model_checkpoint", "sd_vae", "forge_additional_modules")


def _pass_model():
    """The model object the WebUI has loaded now, read without loading one
    (AUTOMATIC1111's shared.sd_model would load it). None when unknown.
    Never raises."""
    try:
        data = getattr(sys.modules.get("modules.sd_models"), "model_data", None)
        return getattr(data, "sd_model", None)
    except Exception:  # noqa: BLE001
        return None


def _unapplied_lora_note(p, p2, n: int, model=None) -> str:  # noqa: C901, PLR0911, PLR0912, PLR0915
    """The console lines for tab `n` when the WebUI did not apply a LoRA of
    the prompt of a region of its detailer pass; "" otherwise.

    Asked of the host after the region's pass, on the tags it read from the
    region's final prompt (``p2.extra_network_data``) and on what its LoRA
    extension (the module ``networks``) kept: a name it found no LoRA or
    alias for and did not load; a "lora" / "lyco" tag of a kind it does not
    read (<lyco:...> on Forge and Forge Neo, <Lora:...> everywhere); a LoRA
    it loaded but did not apply. That last one on AUTOMATIC1111 when none of
    its keys matched a layer of the model (``modules`` empty, no bundled
    embedding); on Forge and Forge Neo when no LoRA of the pass was applied
    (the U-Net and the text encoder are still the model's own), and only
    when the pass kept the model it started with (`model`), changed no
    checkpoint, VAE or module, and without Nunchaku. A tag with both
    weights 0 never counts, nor one in the negative prompt. Nothing when
    the pass ran without extra networks, when the WebUI's LoRA network is
    not its own, or when a weight cannot be read as the WebUI reads it (it
    reports that error itself). Each line is printed once per generation,
    tab and LoRA, but returned every time (unlike _repeated_lora_note), for
    the status of "Run ADetailer on an image". A warning only: never raises,
    and changes nothing.
    """
    try:
        data = getattr(p2, "extra_network_data", None)
        if not isinstance(data, dict) or not data:
            return ""
        if getattr(p2, "disable_extra_networks", False):
            return ""
        nets = sys.modules.get("networks")
        host = sys.modules.get("modules.extra_networks")
        builtin = getattr(nets, "extra_network_lora", None)
        registry = getattr(host, "extra_network_registry", None)
        aliases = getattr(host, "extra_network_aliases", None)
        if builtin is None or not isinstance(registry, dict) or not isinstance(aliases, dict):
            return ""
        # AUTOMATIC1111's LoRA extension applies `modules`; Forge's has no such
        # function and may keep an unused, empty `modules`. A model with
        # Forge's objects is never read as AUTOMATIC1111's.
        a1111 = callable(getattr(nets, "network_apply_weights", None))
        current = _pass_model()
        forge_model = getattr(current, "forge_objects_original", None) is not None

        def weights(params):
            # The text encoder and U-Net weights as the host reads them.
            positional = list(params.positional)
            named = dict(params.named)
            if not positional:
                raise ValueError("no name")
            te = 1.0
            if len(positional) > 1:
                # Forge and Forge Neo read "@" as a text encoder weight of 0.
                te = 0.0 if not a1111 and "@" in str(positional[1]) else float(positional[1])
            te = float(named.get("te", te))
            unet = float(positional[2]) if len(positional) > 2 else te
            unet = float(named.get("unet", unet))
            if a1111:
                # And its "dyn" value, which AUTOMATIC1111 reads too.
                if len(positional) > 3:
                    int(positional[3])
                if "dyn" in named:
                    int(named["dyn"])
            return te, unet

        wanted: list[str] = []
        skipped: dict[str, list[str]] = {}
        for kind, params_list in data.items():
            # The host looks a tag's kind up in its registry, then its aliases.
            network = registry.get(kind)
            if network is None:
                network = aliases.get(kind)
            if network is None:
                if str(kind).lower() in ("lora", "lyco"):
                    for params in params_list:
                        if any(weights(params)):
                            skipped.setdefault(kind, []).append(str(params.positional[0]))
                continue
            if not isinstance(network, type(builtin)):
                continue
            for params in params_list:
                if any(weights(params)):
                    wanted.append(str(params.positional[0]))
        if not wanted and not skipped:
            return ""

        loaded = {}
        for net in list(getattr(nets, "loaded_networks", None) or []):
            loaded.setdefault(getattr(net, "mentioned_name", None), net)
        forbidden = getattr(nets, "forbidden_network_aliases", None) or ()
        files = getattr(nets, "available_networks", None) or {}
        names = getattr(nets, "available_network_aliases", None) or {}

        def on_disk(name):
            # As the host looks a name up (load_networks).
            if name.lower() in forbidden:
                return files.get(name)
            return names.get(name)

        missing = [
            name for name in dict.fromkeys(wanted)
            if name not in loaded and on_disk(name) is None
        ]
        useless: list[str] = []
        if a1111 and not forge_model:
            for name in dict.fromkeys(wanted):
                net = loaded.get(name)
                modules = getattr(net, "modules", None)
                if (
                    net is not None
                    and isinstance(modules, dict)
                    and not modules
                    and not getattr(net, "bundle_embeddings", None)
                ):
                    useless.append(name)
        elif not a1111:
            override = getattr(p2, "override_settings", None) or {}
            dynamic = getattr(sys.modules.get("backend.args"), "dynamic_args", None)
            after = getattr(current, "forge_objects_after_applying_lora", None)
            original = getattr(current, "forge_objects_original", None)
            if (
                model is not None
                and current is model
                and not any(key in override for key in _MODEL_OVERRIDES)
                and not getattr(dynamic, "nunchaku", False)
                and after is not None
                and original is not None
                and getattr(after, "unet", None) is getattr(original, "unet", None)
                and getattr(after, "clip", None) is getattr(original, "clip", None)
            ):
                useless = [name for name in dict.fromkeys(wanted) if name in loaded]

        noted = getattr(p, "_ad_repeated_lora_noted", None)
        if not isinstance(noted, set):
            noted = set()
        lines = []

        def say(key, found, text):
            # `text` makes the line from the names, written as ASCII.
            if not found:
                return
            lines.append(text(", ".join(f"{name!a}" for name in found)))
            new = [name for name in found if (key, n, name) not in noted]
            if new:
                noted.update((key, n, name) for name in new)
                # sys.stdout, not the rich print: it would read "[...]" as markup.
                sys.stdout.write(lines[-1] + "\n")

        folder = any("/" in name or "\\" in name for name in missing)
        say(
            "missing", missing,
            lambda listed: (
                f"[-] ADetailer: tab {n + 1}: the WebUI found no LoRA named {listed} "
                "for the prompt of its detailer pass, so the pass ran without it. Use "
                "the name or the alias the Lora tab of the WebUI shows"
                + (", without its folder." if folder else ".")
            ),
        )
        for kind, found in skipped.items():
            say(
                f"kind {kind}", list(dict.fromkeys(found)),
                lambda listed, kind=kind: (
                    f"[-] ADetailer: tab {n + 1}: this WebUI does not read "
                    f"<{kind}:...> tags, so {listed} in the prompt of its detailer "
                    "pass was not applied. Write <lora:name:weight> instead."
                ),
            )
        say(
            "useless", useless,
            lambda listed: (
                f"[-] ADetailer: tab {n + 1}: the WebUI loaded {listed} from the "
                "prompt of its detailer pass but did not apply it: it does not fit "
                "the checkpoint of the pass, likely a LoRA made for another model "
                "family (for example a Flux LoRA on an SDXL checkpoint). Use a LoRA "
                "made for that checkpoint."
            ),
        )
        if lines:
            p._ad_repeated_lora_noted = noted
        return "\n".join(lines)
    except Exception:  # noqa: BLE001 — a warning never breaks the pass
        return ""


def _exif_comment_saved_in_image(image) -> str | None:
    """The EXIF comment (UserComment) of `image`, read with Pillow and
    decoded as the WebUI's reader decodes it, for when that reader fails.
    None when there is none. Raises when the EXIF can't be read."""
    comment = image.getexif().get_ifd(0x8769).get(0x9286)
    if comment is None:
        return None
    # Pillow gives bytes; a tuple, a list or one number of bytes, or a text,
    # are the same bytes in another form.
    if isinstance(comment, int):
        comment = (comment,)
    if isinstance(comment, str):
        comment = comment.encode("latin-1", errors="replace")
    elif isinstance(comment, (tuple, list)):
        comment = bytes(comment)
    if not isinstance(comment, bytes):
        msg = f"unreadable EXIF comment ({type(comment).__name__})"
        raise TypeError(msg)
    try:
        import piexif.helper

        load = piexif.helper.UserComment.load
    except Exception:  # noqa: BLE001 — read below as piexif reads it
        load = None
    if load is not None:
        try:
            return load(comment)
        except ValueError:
            # The WebUI's reader: any other form as UTF-8 text.
            return comment.decode("utf8", errors="ignore")
        except Exception:  # noqa: BLE001 — read below
            pass
    # piexif's own reading: an 8-byte prefix names the text's encoding.
    encoding = {
        b"ASCII\x00\x00\x00": "ascii",
        b"JIS\x00\x00\x00\x00\x00": "shift_jis",
        b"UNICODE\x00": "utf_16_be",
    }.get(comment[:8])
    if encoding is None:
        return comment.decode("utf8", errors="ignore")
    return comment[8:].decode(encoding, errors="replace")


def _prompts_saved_in_image(image) -> tuple[str, str] | None:
    """Settings > ADetailer "Run ADetailer on an image uses the prompt saved
    in the image": the main prompt and negative prompt the WebUI saved in a
    picture (a PNG's "parameters" text, the EXIF comment of a JPEG or WebP),
    read with the WebUI's own reader. None when the picture has none. Raises
    on a WebUI without the reader, or when the reader fails and the EXIF
    comment can't be read without it either (_exif_comment_saved_in_image).

    The reader also gives back any other comment (a JPEG's "Created with
    GIMP", a camera's "OLYMPUS DIGITAL CAMERA"): a text counts as the WebUI's
    parameters only when its last line is a WebUI parameters line, by the
    WebUI's own rule; any other text is None, as a picture without one.

    Only the two prompts are taken, split as the WebUI splits them: the last
    line holds the other parameters (the tabs' "ADetailer prompt" too) and is
    left out. The WebUI's parse_generation_parameters is not used: it also
    takes the text of a saved style out of the prompt (this pass applies no
    style) and drops the fields of "Fields to skip when pasting"."""
    reader = getattr(images, "read_info_from_image", None)
    if not callable(reader):
        msg = "this WebUI has no reader for the saved parameters"
        raise AttributeError(msg)
    try:
        found = reader(image)[0]
    except Exception as error:  # noqa: BLE001
        # The reader stops on the EXIF of a JPEG turned upright (a camera's
        # portrait photo, or a picture rotated in a viewer): Pillow writes
        # its comment back as another type, which piexif gives as numbers.
        # Read it then with Pillow; when that fails too, the reader's error.
        try:
            found = _exif_comment_saved_in_image(image)
        except Exception:  # noqa: BLE001
            raise error from None
    # The reader prefers a non-empty EXIF comment to a PNG's own "parameters":
    # a blank one, or another program's, would hide them. Those are tried
    # next, by the same rule.
    info = getattr(image, "info", None)
    parameters = info.get("parameters") if isinstance(info, dict) else None
    for text in (found, parameters):
        if isinstance(text, str):
            # Many cameras write an EXIF comment of zero bytes, which the
            # reader gives back as NUL characters: no prompt.
            text = text.replace("\x00", "")
        if not isinstance(text, str) or not text.strip():
            continue
        # The WebUI's own pattern for one "Name: value" of the parameters
        # line, and its rule for that line: at least three of them. A camera's
        # comment can have three too ("Make: ..., Model: ..., ISO: ..."), so
        # the line must also start with "Steps:", as the WebUI always writes
        # it (create_infotext).
        param = re.compile(r'\s*(\w[\w \-/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)')
        *lines, last = text.strip().split("\n")
        if len(param.findall(last)) < 3 or not re.match(r"\s*Steps:", last):
            # Not the WebUI's parameters: another program's comment.
            continue
        prompt = negative = ""
        in_negative = False
        for raw in lines:
            line = raw.strip()
            if line.startswith("Negative prompt:"):
                in_negative = True
                line = line[16:].strip()
            if in_negative:
                negative += ("" if negative == "" else "\n") + line
            else:
                prompt += ("" if prompt == "" else "\n") + line
        return prompt, negative
    return None


def _with_prompts_saved_in_image(text: str, prompt: str, negative: str) -> str:
    """The parameters the WebUI put on the result of "Run ADetailer on an
    image", with the main prompt and negative prompt read from the picture
    (_prompts_saved_in_image) in place of the ones the WebUI wrote there:
    those of the last region's img2img pass, i.e. the tab's prompt. The last
    line, the other parameters with the tab's "ADetailer prompt", is kept.
    Built as the WebUI's create_infotext builds it."""
    # The WebUI's own pattern for one "Name: value" of the parameters line.
    param = re.compile(r'\s*(\w[\w \-/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)')
    last = text.strip().split("\n")[-1]
    params = last if len(param.findall(last)) >= 3 else ""
    negative_text = f"\nNegative prompt: {negative}" if negative else ""
    return f"{prompt}{negative_text}\n{params}".strip()


def _with_network_hashes(text: str, params: dict) -> str:
    """The parameters the WebUI put on the result of "Run ADetailer on an
    image", those of the last region's pass, with the "Lora hashes" and "TI
    hashes" of every region (``params``), as an image of a generation has."""
    head, line = text.rpartition("\n")[::2]
    for key in ("Lora hashes", "TI hashes"):
        value = params.get(key)
        if not value or not isinstance(value, str):
            continue
        entry = f"{key}: {json.dumps(value, ensure_ascii=False)}"
        found = re.search(rf'(?:(?<=, )|\A){key}: ("(?:\\.|[^\\"])*"|[^,]*)', line)
        if found:
            line = line[: found.start()] + entry + line[found.end() :]
        elif line:
            before, version, after = line.rpartition(", Version: ")
            line = f"{before}, {entry}{version}{after}" if version else f"{line}, {entry}"
    return f"{head}\n{line}" if head else line


def _transparency_of(image):
    """Settings > ADetailer "Run ADetailer on an image and Skip img2img keep
    the transparency of the picture": the alpha channel of a picture with
    transparent or see-through parts (RGBA, LA, PA, or P / L / RGB with a transparent
    colour), as an "L" image. None for a picture without any: an opaque RGBA
    one, as the input box gives every picture, has none either."""
    mode = getattr(image, "mode", None)
    info = getattr(image, "info", None) or {}
    if mode not in ("RGBA", "LA", "PA") and "transparency" not in info:
        return None
    alpha = image.convert("RGBA").getchannel("A")
    return alpha if alpha.getextrema()[0] < 255 else None


def _with_transparency(image, alpha, source=None, filled=None, background=None):
    """`image`, the result of the pass, with the picture's alpha channel
    (_transparency_of) put back; its parameters stay. A result of another
    size (the whole picture inpainted at a capped size) gets the alpha
    stretched to its size, as the pass stretched the picture.

    `background`, the img2img background colour the picture was filled
    with (`filled`, from the RGBA picture `source`): filling mixed it into
    every see-through pixel (a soft edge, a shadow), so those get their own
    colour back: the picture's where the result is still the filled picture,
    and the pass's with the background taken out where it drew. Without it,
    or if that fails, only the alpha goes back."""
    if alpha.size != image.size:
        alpha = alpha.resize(image.size, Image.LANCZOS)
    result = image.convert("RGBA")
    result.putalpha(alpha)
    if background is None:
        return result
    try:
        import numpy as np
        from PIL import ImageColor

        out = np.array(result)
        see_through = (out[..., 3] > 0) & (out[..., 3] < 255)
        if not see_through.any():
            return result
        bg = np.asarray(ImageColor.getrgb(background)[:3], np.float32)
        pixels = out[see_through]
        a = pixels[:, 3:4].astype(np.float32)
        rgb = (pixels[:, :3] - bg * (255 - a) / 255) * 255 / a
        rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        if (
            source is not None
            and filled is not None
            and source.size == filled.size == image.size
        ):
            kept = (
                pixels[:, :3] == np.asarray(filled.convert("RGB"))[see_through]
            ).all(axis=1)
            rgb[kept] = np.asarray(source.convert("RGBA"))[see_through][kept, :3]
        out[see_through, :3] = rgb
        result.paste(Image.fromarray(out))
    except Exception:  # noqa: BLE001 — the alpha alone, as before
        pass
    return result


def _host_format_keeps_transparency(extension, size) -> bool:
    """Whether the WebUI keeps the alpha channel in a file it saves in this
    format ("png", "jpg", "webp", ...): a tiny transparent picture is written
    to memory with the WebUI's own writer and read back. AUTOMATIC1111 writes
    WebP without it, Forge Neo with it; JPEG never has it. A WebUI without
    that writer: only PNG and TIFF count."""
    ext = str(extension)
    try:
        # The WebUI writes a WebP too large for that format as PNG.
        if ext.lower() == "webp" and max(size) > 16383:
            ext = "png"
        import io

        buffer = io.BytesIO()
        probe = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
        images.save_image_with_geninfo(probe, None, buffer, f".{ext}")
        buffer.seek(0)
        with Image.open(buffer) as back:
            return back.mode in ("RGBA", "LA", "PA") or "transparency" in back.info
    except Exception:  # noqa: BLE001 — a WebUI without that writer
        return ext.lower() in ("png", "tif", "tiff")


# A __name__ wildcard of Dynamic Prompts or of the "wildcards" extension: a
# name without spaces, braces, brackets, commas or colons.
_WILDCARD_TOKEN_RE = re.compile(
    r"__([^\s_{}|$()\[\]<>,:](?:[^\s{}|$()\[\]<>,:]*?[^\s_{}|$()\[\]<>,:])?)__"
)


def _wildcard_template_parts(template: str) -> list[tuple[str, Any]] | None:
    """`template` (a prompt as typed) in parts: ("text", s), ("wildcard",
    name), ("choice", options) for a plain Dynamic Prompts {a|b} block, and
    ("any", names) for any other {...} or ${...} block, with the names of
    the wildcards inside it. None when a brace is left open."""
    parts: list[tuple[str, Any]] = []

    def add(kind: str, value: Any = None) -> None:
        if kind == "text" and not value:
            return
        # Two texts, or two blocks of any text, are one.
        if parts and parts[-1][0] == kind and kind in ("text", "any"):
            joined = parts[-1][1] + value if kind == "text" else parts[-1][1] | value
            parts[-1] = (kind, joined)
            return
        parts.append((kind, value))

    def add_text(text: str) -> None:
        last = 0
        for m in _WILDCARD_TOKEN_RE.finditer(text):
            add("text", text[last : m.start()])
            add("wildcard", m.group(1))
            last = m.end()
        add("text", text[last:])

    start = pos = 0
    while pos < len(template):
        if template[pos] != "{":
            pos += 1
            continue
        depth, end = 0, pos
        while end < len(template):
            if template[end] == "{":
                depth += 1
            elif template[end] == "}":
                depth -= 1
                if not depth:
                    break
            end += 1
        if depth:
            return None
        dollar = pos > start and template[pos - 1] == "$"
        add_text(template[start : pos - 1 if dollar else pos])
        inner = template[pos + 1 : end]
        if dollar or re.search(r"[{}$]|__|::", inner):
            inside = frozenset(m.group(1) for m in _WILDCARD_TOKEN_RE.finditer(inner))
            add("any", inside)
        else:
            # Kept as typed too: without Dynamic Prompts it stays in the text.
            options = {template[pos : end + 1]}
            for option in inner.split("|"):
                options.update((option, option.strip()))
            add("choice", tuple(sorted(options, key=len, reverse=True)))
        start = pos = end + 1
    add_text(template[start:])
    return parts


def _match_wildcard_template(
    parts: list[tuple[str, Any]], resolved: str, budget: int = 1_000_000
) -> set[tuple[str, ...]] | None:
    """The values of the wildcards of `parts`, in order, for every way the
    parts can match the whole of `resolved`; stopped at two different ones.
    None past `budget` steps (each place tried for the end of a wildcard or
    block is one)."""
    memo: dict[tuple[int, int], set[tuple[str, ...]]] = {}
    steps = [0]

    def ends(k: int, pos: int, shortest: int):
        # A wildcard or block ends where the text after it starts.
        after = parts[k + 1] if k + 1 < len(parts) else None
        if after is None:
            if len(resolved) - pos >= shortest:
                yield len(resolved)
            return
        if after[0] == "text":
            j = resolved.find(after[1], pos + shortest)
            while j != -1:
                yield j
                j = resolved.find(after[1], j + 1)
            return
        yield from range(pos + shortest, len(resolved) + 1)

    def match(k: int, pos: int) -> set[tuple[str, ...]]:
        if (k, pos) in memo:
            return memo[(k, pos)]
        steps[0] += 1
        if steps[0] > budget:
            return set()
        found: set[tuple[str, ...]] = set()
        if k == len(parts):
            if pos == len(resolved):
                found = {()}
        else:
            kind, value = parts[k]
            if kind == "text":
                if resolved.startswith(value, pos):
                    found = match(k + 1, pos + len(value))
            elif kind == "choice":
                for option in value:
                    if resolved.startswith(option, pos):
                        found = found | match(k + 1, pos + len(option))
                        if len(found) > 1:
                            break
            else:
                wildcard = kind == "wildcard"
                for end in ends(k, pos, 1 if wildcard else 0):
                    steps[0] += 1
                    if steps[0] > budget:
                        break
                    for rest in match(k + 1, end):
                        found.add((resolved[pos:end], *rest) if wildcard else rest)
                    if len(found) > 1:
                        break
        memo[(k, pos)] = found
        return found

    found = match(0, 0)
    return None if steps[0] > budget else found


def _main_wildcard_values(
    templates: list[str], resolved: str
) -> tuple[dict[str, str] | None, str]:
    """The value the main prompt drew for each of its __name__ wildcards,
    read from the first of `templates` (the main prompt as typed, with and
    without the styles) that matches the whole of `resolved`, the prompt the
    image was made with. (None, why) when the values cannot be told for sure:
    then the tab's wildcards are drawn again, as before. The last comparisons
    are remembered: every tab and field of an image asks for the same ones,
    and a very long prompt takes seconds to compare."""
    seen = _main_wildcard_values.__dict__.setdefault("seen", {})
    for template in templates:
        parts = _wildcard_template_parts(template)
        if not parts:
            continue
        names = [value for kind, value in parts if kind == "wildcard"]
        if not names:
            # Only inside {...} blocks, if anywhere: nothing to read.
            return {}, ""
        for a, b in zip(parts, parts[1:]):
            if "wildcard" in (a[0], b[0]) and a[0] in ("wildcard", "any") and b[0] in (
                "wildcard",
                "any",
            ):
                return None, "a wildcard of the main prompt touches another one"
        key = (template, resolved)
        kept = seen.get(key, seen)
        if kept is not seen:
            # A copy: the one below is emptied.
            found = None if kept is None else set(kept)
        else:
            try:
                found = _match_wildcard_template(parts, resolved)
            except RecursionError:
                found = None
            else:
                try:
                    while len(seen) >= 16:
                        del seen[next(iter(seen))]
                    seen[key] = None if found is None else frozenset(found)
                except Exception:  # noqa: BLE001
                    pass
        if found is None:
            return None, "the main prompt is too long to compare"
        if not found:
            continue
        if len(found) > 1:
            return None, "the main prompt can be read in more than one way"
        values: dict[str, str] = {}
        for name, value in zip(names, found.pop()):
            if values.setdefault(name, value) != value:
                return None, f"__{name}__ took different values in the main prompt"
        # Drawn again inside a {...} block: maybe another value there.
        for kind, inside in parts:
            twice = sorted(inside & values.keys()) if kind == "any" else []
            if twice:
                return None, (
                    f"__{twice[0]}__ is also inside a {{...}} block of the main prompt"
                )
        return values, ""
    return None, "the main prompt does not match its wildcards"


def _put_wildcard_values(text: str, values: dict[str, str]) -> str:
    """`text` with each __name__ wildcard of `values` replaced by its value."""
    return _WILDCARD_TOKEN_RE.sub(lambda m: values.get(m.group(1), m.group(0)), text)


def _main_wildcard_picks(p, args, n: int = 0) -> tuple[dict[str, str], dict[str, str]]:
    """For the tab's prompt and negative prompt, the value of each __name__
    wildcard that the main prompt (or negative prompt) also holds, as drawn
    there for this image, so the detailer pass does not draw another one.
    Dynamic Prompts and the "wildcards" extension leave the main prompt as
    typed in p.prompt and the drawn one in p.all_prompts. A tab without
    wildcards, or a value that cannot be told for sure, gives no value: the
    prompts stay as they are. A negative `n` leaves the verbose line out."""
    out: list[dict[str, str]] = []
    for field, append, typed_attr, all_attr, negative in (
        ("ad_prompt", "ad_prompt_append", "prompt", "all_prompts", False),
        (
            "ad_negative_prompt",
            "ad_negative_prompt_append",
            "negative_prompt",
            "all_negative_prompts",
            True,
        ),
    ):
        own = f"{getattr(args, field, '') or ''}\n{getattr(args, append, '') or ''}"
        try:
            # With those an X/Y/Z Prompt S/R puts in the tab's text, also in
            # a tab whose own text holds none.
            for pair in getattr(p, "_ad_xyz_prompt_sr", None) or []:
                own += f"\n{getattr(pair, 'r', '')}"
            if "__" not in own:
                out.append({})
                continue
            names = {
                m.group(1)
                for m in _WILDCARD_TOKEN_RE.finditer(_strip_host_comments(own))
            }
            typed = getattr(p, typed_attr, None)
            drawn = getattr(p, all_attr, None) or []
            i = get_i(p)
            if isinstance(typed, list) and typed:
                typed = typed[i % len(typed)]
            if not names or not isinstance(typed, str) or not drawn:
                out.append({})
                continue
            bases = [typed, _strip_host_comments(typed)]
            templates = []
            try:
                styles = getattr(p, "styles", None) or []
                db = getattr(shared, "prompt_styles", None)
                if styles and db is not None:
                    apply = (
                        db.apply_negative_styles_to_prompt
                        if negative
                        else db.apply_styles_to_prompt
                    )
                    # First: the host applied the styles before the
                    # "wildcards" extension drew; Dynamic Prompts keeps the
                    # styled text in p.prompt, matched by the plain one.
                    for base in bases:
                        styled = apply(base, styles)
                        templates += [styled, _strip_host_comments(styled)]
            except Exception:  # noqa: BLE001
                pass
            templates = list(dict.fromkeys([*templates, *bases]))
            shared_names = sorted(
                names
                & {
                    m.group(1)
                    for template in templates
                    for m in _WILDCARD_TOKEN_RE.finditer(template)
                }
            )
            if not shared_names:
                out.append({})
                continue
            resolved = drawn[i] if i < len(drawn) else drawn[i % len(drawn)]
            values, why = _main_wildcard_values(templates, resolved or "")
            if values is not None:
                missing = [name for name in shared_names if name not in values]
                if missing:
                    why = "inside a {...} block of the main prompt"
                    shared_names = missing
            if why and n >= 0 and _ad_verbose():
                kind = "negative prompt" if negative else "prompt"
                listed = ", ".join(f"__{name}__" for name in shared_names)
                listed = listed.encode("ascii", "backslashreplace").decode()
                _vprint(
                    f"[-] ADetailer: tab {n + 1} {kind}: {listed} drawn again, "
                    f"{why}."
                )
            taken = {name: value for name, value in (values or {}).items() if name in names}
            if taken:
                out.append(taken)
                continue
        except Exception:  # noqa: BLE001 - leave the prompts as they are
            pass
        out.append({})
    return out[0], out[1]


# First choice of Settings > ADetailer "Upscaler for ADetailer's inpaint area": the
# pass keeps the WebUI's own "Upscaler for img2img".
AD_CROP_UPSCALER_WEBUI = "Use the WebUI's img2img upscaler"


def _crop_upscaler_choices() -> dict:
    """The settings menu: the first choice, then every upscaler the WebUI has,
    as its own "Upscaler for img2img" lists them. Only the first choice when
    there is no such list."""
    try:
        names = [x.name for x in shared.sd_upscalers]
    except Exception:  # noqa: BLE001 -- a host without the list
        names = []
    return {
        "choices": [
            AD_CROP_UPSCALER_WEBUI,
            *(n for n in names if isinstance(n, str) and n != AD_CROP_UPSCALER_WEBUI),
        ]
    }


def _setting_frozen(key: str) -> bool:
    """True when the host refuses to change this option (--freeze-settings,
    --freeze-specific-settings, --freeze-settings-in-sections): setting it
    for a pass through override_settings would stop the pass with an
    error."""
    try:
        flags = getattr(shared, "cmd_opts", None)
        if getattr(flags, "freeze_settings", False):
            return True
        keys = getattr(flags, "freeze_specific_settings", None)
        if keys and key in [k.strip() for k in str(keys).split(",")]:
            return True
        sections = getattr(flags, "freeze_settings_in_sections", None)
        info = opts.data_labels.get(key)
        section = getattr(info, "section", None) or (None,)
        if sections and section[0] in [s.strip() for s in str(sections).split(",")]:
            return True
    except Exception:  # noqa: BLE001 -- unsure: as before, not frozen
        return False
    return False


# Options already reported as frozen, so the console says it once a session.
_FROZEN_REPORTED = set()


def _crop_upscaler_usable(name: str) -> bool:
    """True when the pass can give the host's "Upscaler for img2img" this
    upscaler: the host has the option and the upscaler, and does not refuse
    changing the option (--freeze-settings and the like), which would stop
    the pass with an error. Otherwise the WebUI's own one is used."""
    try:
        info = opts.data_labels.get("upscaler_for_img2img")
        if info is None or name not in [x.name for x in shared.sd_upscalers]:
            return False
        if _setting_frozen("upscaler_for_img2img"):
            return False
    except Exception:  # noqa: BLE001 -- unsure: the WebUI's own upscaler
        return False
    return True


def _keep_host_overlay(runner) -> bool:
    """Give an "Inpaint only masked" pass the overlay the host leaves out
    while its "Overlay original for inpaint" option is off, as the option
    does: the host's own overlay first, then the scripts (soft inpainting
    puts its own). Only on this pass's copy of the script runner. False when
    there is no runner or it has no such step: the region is then pasted
    back after the pass (_paste_region_back)."""
    original = getattr(runner, "postprocess_maskoverlay", None)
    if original is None:
        return False

    def postprocess_maskoverlay(p, ppmo):
        if getattr(ppmo, "overlay_image", None) is None:
            overlays = getattr(p, "overlay_images", None)
            index = getattr(ppmo, "index", 0)
            if overlays is not None and 0 <= index < len(overlays):
                ppmo.overlay_image = overlays[index]
        return original(p, ppmo)

    runner.postprocess_maskoverlay = postprocess_maskoverlay
    return True


def _is_lora_control(script) -> bool:
    """Forge Neo's built-in LoRA Control, for the LoRA weights that change
    during the sampling (<lora:name:[0@0,1@1]>). Known by its folder: its file
    is named control.py, too common a name for the list of scripts to keep."""
    path = Path(str(getattr(script, "filename", None) or ""))
    return "sd_forge_lora_schedule" in path.parts


def _is_pid(script) -> bool:
    """Forge Neo's built-in "PiD Integrated", which replaces the finished
    picture with its own, four times larger. Known by its folder, as above."""
    path = Path(str(getattr(script, "filename", None) or ""))
    return "sd_forge_pid" in path.parts


def _lora_control_in_pass(p2) -> None:
    """Have LoRA Control read the region's prompt when the pass runs without
    it ("Run ADetailer on an image", a tab with a ControlNet model): it keeps
    the weights of the last prompt it was given, the main one, and every
    sampling step uses them. Nothing on the other WebUIs."""
    try:
        runner = getattr(p2, "scripts", None)
        if any(map(_is_lora_control, getattr(runner, "alwayson_scripts", None) or [])):
            return
        host = getattr(scripts, "scripts_img2img", None)
        for script in getattr(host, "alwayson_scripts", None) or []:
            if _is_lora_control(script):
                script.before_process(p2)
    except Exception:  # noqa: BLE001 - the pass goes on, as before
        pass


# What Dynamic Prompts (sd-dynamic-prompts) reads in a prompt: {a|b} variants,
# also ${variables}, %{wraps} and Jinja2 blocks, __name__ wildcards, and its
# own comments. Its settings can change the first two: see below.
_DYNAMIC_PROMPTS_MARKS = ("{", "__", "#", "//", "/*")


def _without_dynamic_prompts(runner, p2):
    """The script runner of a detailer pass for the region `p2` is about to
    inpaint: `runner` itself, or a copy without the Dynamic Prompts script
    when nothing is there for it to draw in the region's final prompts, nor
    in the styles the host adds to them. It ran on every region anyway, and
    its "Magic prompt", "I'm feeling lucky" and "Attention grabber" rewrote
    prompts that had no wildcard or variant in them.

    Only the final prompts count, not the tab's texts as typed: when this is
    called they hold all of the tab that reaches the region (its [SEP] part,
    the append texts, the [CLASS=...] block or per-class prompt of its
    class), without what ADetailer took out or replaced (a comment, a
    wildcard that got the main prompt's value, the other [SEP] parts and
    classes), and they are the texts Dynamic Prompts reads.
    `runner` itself whenever unsure, as before."""
    try:
        scripts_ = list(runner.alwayson_scripts)
        kept = [
            script
            for script in scripts_
            if Path(str(getattr(script, "filename", "") or "")).stem
            != "dynamic_prompting"
        ]
        if len(kept) == len(scripts_):
            return runner
        texts = [p2.prompt, p2.negative_prompt]
        styles = getattr(p2, "styles", None) or []
        if styles:
            db = shared.prompt_styles
            texts.append(db.apply_styles_to_prompt("", styles))
            texts.append(db.apply_negative_styles_to_prompt("", styles))
        marks = list(_DYNAMIC_PROMPTS_MARKS)
        # Settings > Dynamic Prompts: its own variant and wildcard markers.
        for key in ("dp_parser_variant_start", "dp_parser_wildcard_wrap"):
            mark = opts.data.get(key)
            if isinstance(mark, str) and mark.strip():
                marks.append(mark.strip())
        for text in texts:
            if not isinstance(text, str) or any(mark in text for mark in marks):
                return runner
        reduced = copy(runner)
        reduced.alwayson_scripts = kept
        # The host's cache of ordered scripts compares only their number, and
        # the copy would share it with the runners that keep the script.
        if isinstance(getattr(reduced, "callback_map", None), dict):
            reduced.callback_map = {}
    except Exception:  # noqa: BLE001 -- unsure: every script, as before
        return runner
    return reduced


def _paste_region_back(p2, image):
    """Paste the region's result back into the picture with the host's own
    overlay, as it does with "Overlay original for inpaint" on, for a pass
    with no script runner. The image as it came back if that is not
    possible."""
    overlays = getattr(p2, "overlay_images", None)
    if not overlays:
        return image
    try:
        from modules.processing import apply_overlay

        pasted, _ = apply_overlay(image, getattr(p2, "paste_to", None), overlays[0])
    except Exception:  # noqa: BLE001 — keep the result as the host gave it
        return image
    pasted.info.update(image.info)
    return pasted


def _back_to_overlay_size(p, image, size: "tuple[int, int]"):
    """img2img inpaint: after the detailer the WebUI lays the original over
    the result. On "Whole picture" it does not scale the result first, so one
    that a tab with "Inpaint only masked" off returned at another size
    ("Use separate width/height") was covered by a corner of the original. On
    "Only masked" it scales the result, and cuts one of another shape. Back to
    ``size``, the one the tab started from, in both cases, and for a tile of
    the SD upscale script, which joins its tiles by position. Every other
    result keeps the size the tab gave it."""
    if image.size == size:
        return image
    params = getattr(p, "extra_generation_params", None) or {}
    # "SD upscale overlap", or "SD Upscale - Overlap" on Forge Neo: written by
    # the script itself before its first tile.
    if any(str(key).lower().startswith("sd upscale") for key in params):
        return image.resize(size, Image.LANCZOS)
    if not is_img2img_inpaint(p):
        return image
    # Soft Inpainting lays the original over it also with the option off. The
    # script writes this key when it is on in an inpaint job.
    if not getattr(opts, "overlay_inpaint", True) and not params.get(
        "Soft inpainting enabled"
    ):
        return image
    if is_inpaint_only_masked(p) and image.width * size[1] == image.height * size[0]:
        return image
    return image.resize(size, Image.LANCZOS)


# Soft Inpainting (AUTOMATIC1111 1.8 and later, Forge, Forge Neo, reForge)
# keeps the overlay and the mask of the last image it inpainted on its script
# object, not on p, and the host reads them for the main image only after
# postprocess_image. The detailer pass runs the same script object, so the
# main image of an inpaint job got the pass's overlay: with "Only masked" (and
# with Ultimate SD Upscale, which inpaints every tile so) a picture the size of
# the crop, mostly black.
_SOFT_INPAINT_STATE = ("masks_for_overlay", "overlay_images")


def _save_soft_inpaint_state(p) -> list:
    """The overlay and mask that p's Soft Inpainting script holds, for
    _restore_soft_inpaint_state. Empty when p has no such script."""
    saved = []
    try:
        runner = getattr(p, "scripts", None)
        for script in getattr(runner, "alwayson_scripts", None) or []:
            if Path(str(getattr(script, "filename", "") or "")).stem != "soft_inpainting":
                continue
            values = {
                name: getattr(script, name)
                for name in _SOFT_INPAINT_STATE
                if hasattr(script, name)
            }
            saved.append((script, values))
    except Exception:  # noqa: BLE001 — a host without it: nothing to keep
        return []
    return saved


def _soft_inpaints(p) -> bool:
    """Whether the Soft Inpainting script is on in p: then the host does not
    round the blurred mask, and a faint one still counts."""
    try:
        values = p.script_args
        return any(
            bool(values[script.args_from])
            for script in p.scripts.alwayson_scripts
            if Path(str(getattr(script, "filename", "") or "")).stem == "soft_inpainting"
        )
    except Exception:  # noqa: BLE001 — a host without it
        return False


def _restore_soft_inpaint_state(saved: list) -> None:
    """Give the Soft Inpainting script back the main image's overlay and mask
    after the detailer passes."""
    for script, values in saved:
        for name, value in values.items():
            try:
                setattr(script, name, value)
            except Exception:  # noqa: BLE001
                pass


def _match_region_colors(before, after, mask, padding: int, blur: int):
    """Settings → ADetailer → "Match the colors of each inpainted region":
    match the colors of the region's box, with `padding` pixels around it, to
    the same box of the picture before the pass, with the host's own color
    correction (what its "Apply color correction to img2img results" does),
    and put the result back only inside the mask, its edge blurred by `blur`
    so no box shows. The box is taken around the blurred mask, as the host
    takes its crop, so the blurred edge never stops at a straight line. The
    image as it came back if that is not possible."""
    try:
        from PIL import ImageFilter

        from modules.processing import apply_color_correction, setup_color_correction
    except Exception:  # noqa: BLE001 — a host without them: as before
        return after
    try:
        if mask is None:
            return after
        # Whole-picture inpaint can come back on a canvas rounded to 8 pixels.
        if before.size != after.size:
            before = before.resize(after.size)
        region = mask.convert("L")
        if region.size != after.size:
            region = region.resize(after.size)
        if blur > 0:
            region = region.filter(ImageFilter.GaussianBlur(blur))
        bbox = region.getbbox()
        if bbox is None:
            return after
        pad = max(int(padding), 0)
        box = (
            max(bbox[0] - pad, 0),
            max(bbox[1] - pad, 0),
            min(bbox[2] + pad, after.width),
            min(bbox[3] + pad, after.height),
        )
        target = setup_color_correction(before.convert("RGB").crop(box))
        corrected = apply_color_correction(target, after.convert("RGB").crop(box))
        matched = after.convert("RGB")
        matched.paste(corrected.convert("RGB"), box[:2], region.crop(box))
    except Exception:  # noqa: BLE001 — keep the result as the host gave it
        return after
    matched.info.update(after.info)
    return matched


def _max_tabs() -> int:
    """Settings > ADetailer "Max tabs": 4, the default, when unreadable (an
    API request can save a null, and the panel was gone at the next start)."""
    try:
        return min(max(int(opts.data.get("ad_max_models", 4)), 1), 15)
    except (TypeError, ValueError):
        return 4


_TABS_BUILT: list[int] = []  # by ui(): the setting counts at the next Reload UI


def _tabs_in_panel() -> int:
    """How many tabs the panel on the page has."""
    return _TABS_BUILT[0] if _TABS_BUILT else _max_tabs()


def _max_inpaint_side() -> int:
    """Settings > ADetailer "Max inpaint size": 0 (also when unreadable) = no limit."""
    try:
        return max(int(float(opts.data.get("ad_max_inpaint_side", 0) or 0)), 0)
    except Exception:  # noqa: BLE001
        return 0


def _megapixel_match_on() -> bool:
    """Settings > ADetailer bbox size matching is on "1 megapixel"."""
    try:
        return (
            opts.data.get("ad_match_inpaint_bbox_size")
            == InpaintBBoxMatchMode.MEGAPIXEL.value
        )
    except Exception:  # noqa: BLE001
        return False


def _pass_checkpoint_info(p2):
    """The checkpoint the pass runs, which the WebUI loads only inside
    process_images, or None when unknown."""
    sd_models = modules.sd_models
    aliases = getattr(sd_models, "checkpoint_aliases", None) or {}
    overrides = getattr(p2, "override_settings", None) or {}
    # The host drops a checkpoint it cannot find: then the main one runs.
    info = aliases.get(overrides.get("sd_model_checkpoint"))
    if info is None:
        data = getattr(sd_models, "model_data", None)
        params = getattr(data, "forge_loading_parameters", None)
        if isinstance(params, dict):
            info = params.get("checkpoint_info")
        else:
            info = aliases.get(shared.opts.sd_model_checkpoint)
    return info


def _pass_is_sdxl(p2) -> bool:
    """Whether the pass runs an SDXL model. The WebUI loads the checkpoint of
    the pass only inside process_images: before that the model loaded can be
    another one (the main one before a tab's own checkpoint, that one before
    the next tab). Then the family comes from the header of the checkpoint's
    file; when that does not tell it, from the model loaded."""
    loaded = bool(getattr(shared.sd_model, "is_sdxl", False))
    try:
        info = _pass_checkpoint_info(p2)
        current = getattr(shared.sd_model, "sd_checkpoint_info", None)
        if info is None or info.filename == getattr(current, "filename", None):
            return loaded
        facts = _model_file_facts(info.filename)
        return facts[0] == "sdxl" if facts and facts[0] else loaded
    except Exception:  # noqa: BLE001
        return loaded


def _cap_inpaint_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Shrink width x height, keeping the shape, so the longer side is at most
    max_side; multiples of 8, at least 64. Unchanged when max_side is 0 or the
    size already fits."""
    longest = max(width, height)
    if max_side <= 0 or longest <= max_side:
        return width, height
    # Integer arithmetic: the longer side becomes exactly max_side (rounded
    # down to a multiple of 8), never 8 less through a float like 1023.99.
    new_w = max(64, width * max_side // longest // 8 * 8)
    new_h = max(64, height * max_side // longest // 8 * 8)
    print(
        f"[-] ADetailer: inpaint size {width}x{height} -> {new_w}x{new_h} "
        f"(max inpaint size {max_side})."
    )
    return new_w, new_h


def _forge_other_model_pending() -> "bool | None":
    """Forge / Forge Neo: True when the model loaded may not be the one the
    pass runs: the WebUI loads the model its settings ask for only inside
    process_images (after a tab with its own checkpoint, after picking another
    checkpoint without generating, or before the first model is loaded).
    False when the model loaded is exactly the one of the settings (the
    WebUI's own check before it reloads). None on the other WebUIs."""
    try:
        data = modules.sd_models.model_data
        params = getattr(data, "forge_loading_parameters", None)
    except Exception:  # noqa: BLE001 — not Forge
        return None
    if not isinstance(params, dict):
        return None
    try:
        return not (data.forge_hash and data.forge_hash == str(params))
    except Exception:  # noqa: BLE001
        return True


# Forge Neo: the VAE file that a job put into the loaded main model (the X/Y/Z
# axis 'VAE ("state_dict" only)', or sd_vae in the override settings), with the
# loading parameters of that model. The WebUI puts it there once, when the job
# starts, and takes it out of the model loaded when the job ends: after a tab
# with its own checkpoint or VAE the main model came back without it, and at the
# end the main model's VAE went into the tab's, or failed to.
_JOB_VAE: dict = {}


def _job_vae_file() -> "str | None":
    """The file of the VAE the running job put into the model, else None."""
    try:
        from modules import processing, sd_vae

        if sd_vae.base_vae is None:
            return None
        return processing._overridden_modules[-1]
    except Exception:  # noqa: BLE001 — not Forge Neo
        return None


def _note_job_vae() -> None:
    """At the start of a job, with its main model loaded: see _JOB_VAE."""
    file = _job_vae_file()
    if file != _JOB_VAE.get("file"):
        _JOB_VAE.clear()
    # Not when run again between two passes, with a tab's model loaded.
    if file and _forge_other_model_pending() is False:
        _JOB_VAE.update(
            file=file, params=str(modules.sd_models.model_data.forge_loading_parameters)
        )


def _job_vae_again(model) -> None:
    """When the WebUI has loaded a model: the main one gets the job's VAE."""
    if not _JOB_VAE or _job_vae_file() != _JOB_VAE["file"]:
        return
    try:
        if str(modules.sd_models.model_data.forge_loading_parameters) != _JOB_VAE["params"]:
            return
        from backend.utils import load_torch_file
        from modules import sd_vae

        sd_vae._load_vae_dict(model, load_torch_file(_JOB_VAE["file"]))
    except Exception as e:  # noqa: BLE001
        print(
            "[-] ADetailer: the VAE chosen for this job could not be put back into "
            f"the main model ({type(e).__name__}).",
            file=sys.stderr,
        )


def _main_model_for_next_batch(p) -> None:
    """AUTOMATIC1111: before the scripts prepare the next pictures of a Batch
    count, the main model again. The WebUI loads it only after them, and the
    main ControlNet went on the model of the tab (or on the hires or refiner
    one): the next pictures were made without it."""
    if (
        _forge_other_model_pending() is not None
        or getattr(p, "iteration", 0) + 1 >= getattr(p, "n_iter", 1)
        or state.interrupted
        or getattr(state, "stopping_generation", False)
    ):
        return
    try:
        modules.sd_models.reload_model_weights()
    except Exception as e:  # noqa: BLE001 — the WebUI tries again itself
        print(
            "[-] ADetailer: the main model could not be loaded again "
            f"({type(e).__name__}).",
            file=sys.stderr,
        )


def _main_model_for_job_vae() -> None:
    """After the passes of an image: the main model again, for the WebUI to
    take the job's VAE out of it."""
    if _JOB_VAE and _job_vae_file() and _forge_other_model_pending():
        try:
            modules.sd_models.forge_model_reload()
        except Exception as e:  # noqa: BLE001 — the WebUI tries again itself
            print(
                "[-] ADetailer: the main model could not be loaded again "
                f"({type(e).__name__}).",
                file=sys.stderr,
            )


def _model_lost() -> bool:
    """Forge / Forge Neo: whether the WebUI is left without a model, as it is
    when a checkpoint, a VAE or a text encoder fails to load: it unloads the
    model before it and keeps None (Forge) or its placeholder (Forge Neo)."""
    try:
        data = modules.sd_models.model_data
        if not isinstance(getattr(data, "forge_loading_parameters", None), dict):
            return False
        model = data.sd_model
    except Exception:  # noqa: BLE001 — not Forge
        return False
    return model is None or type(model).__name__ == "FakeInitialModel"


def _load_stopped_halfway(error: BaseException) -> bool:
    """AUTOMATIC1111 and reForge: whether ``error`` stopped the loading of a
    checkpoint or a VAE. The WebUI moves the model loaded to the CPU and takes its
    prompt encoder apart before it reads the new file, and does not put it back
    when that file is missing or broken; asked for the main checkpoint later,
    it finds it "already loaded" and leaves it so."""
    from inspect import signature

    try:
        sd_models = modules.sd_models
        reload = sd_models.reload_model_weights
        if (
            hasattr(sd_models, "forge_model_reload")
            or "forced_reload" not in signature(reload).parameters
        ):
            return False
    except Exception:  # noqa: BLE001 — another WebUI
        return False
    try:
        from modules import sd_vae

        reload_vae = getattr(sd_vae, "reload_vae_weights", None)
    except Exception:  # noqa: BLE001
        reload_vae = None
    codes = {getattr(each, "__code__", None) for each in (reload, reload_vae)} - {None}
    trace = error.__traceback__
    while trace is not None:
        if trace.tb_frame.f_code in codes:
            return True
        trace = trace.tb_next
    return False


def _forget_broken_model() -> None:
    """After _load_stopped_halfway, with two or more checkpoints in memory: the
    one of the tab, whose VAE did not load, is not kept there taken apart, or
    the next tab or picture that uses it would be made with it as it is."""
    try:
        sd_models = modules.sd_models
        data = sd_models.model_data
        broken, kept = data.sd_model, data.loaded_sd_models
        main = sd_models.select_checkpoint().filename
        if (
            len(kept) < 2
            or not any(each is broken for each in kept)
            or broken.sd_checkpoint_info.filename == main
        ):
            return
        kept[:] = [each for each in kept if each is not broken]
        data.sd_model = None
        sd_models.send_model_to_trash(broken)
    except Exception:  # noqa: BLE001 — another WebUI: as before
        pass


def _controlnet_hook(p2) -> tuple:
    """AUTOMATIC1111's ControlNet extension: its script among those of the pass
    and what it has put on the model, else (None, None)."""
    for script in getattr(getattr(p2, "scripts", None), "alwayson_scripts", None) or []:
        if hasattr(script, "latest_network"):
            return script, script.latest_network
    return None, None


def _drop_controlnet_hook(hook: tuple) -> None:
    """After a pass that failed, ``hook`` being _controlnet_hook before it. The
    extension takes its hook off the model at the end of a pass, or at its own
    next run: after an error the next tab, when it has no ControlNet, was drawn
    with the control map of the region that failed."""
    script, before = hook
    network = getattr(script, "latest_network", None)
    if network is None or network is before:
        return
    try:
        network.restore()
        script.latest_network = None
    except Exception as e:  # noqa: BLE001 — as before: the extension's next run
        print(
            "[-] ADetailer: the ControlNet of the failed region could not be "
            f"taken off the model ({type(e).__name__}).",
            file=sys.stderr,
        )


def _model_choice(p2) -> str:
    """What decides the model of a pass: the tab's own checkpoint and files."""
    overrides = getattr(p2, "override_settings", None) or {}
    return repr([(key, overrides.get(key)) for key in _MODEL_OVERRIDES])


def _failed_to_load_before(p, n: int, p2) -> bool:
    """Whether the checkpoint or the files of tab ``n`` already failed to load
    in this generation (see _main_model_after_failed_load)."""
    return getattr(p, "_ad_failed_loads", {}).get(n) == _model_choice(p2)


def _main_model_after_failed_load(
    p, n: int, p2, *, said: bool = False, halfway: bool = False
) -> None:
    """After a pass of tab ``n`` whose checkpoint or files did not load: load
    the main model again. ``halfway``: see _load_stopped_halfway; there also
    for "Run ADetailer on an image", as nothing else would load it. On Forge /
    Forge Neo: The WebUI reads it to write the
    parameters of the image, so without one the whole generation failed there
    and its picture was not saved. The settings are the main ones again by now
    (process_images puts them back). ``said``: the console already told how to
    set the tab. Not for "Run ADetailer on an image", which writes nothing
    from the model: the WebUI loads it at the next generation."""
    if not halfway and (getattr(p, "_ad_standalone", False) or not _model_lost()):
        return
    choice = _model_choice(p2)
    failed = getattr(p, "_ad_failed_loads", None)
    if not isinstance(failed, dict):
        failed = p._ad_failed_loads = {}
    if any(key in (getattr(p2, "override_settings", None) or {}) for key in _MODEL_OVERRIDES):
        failed[n] = choice
    note = (
        f"ADetailer: tab {n + 1} skipped: its checkpoint, VAE or text encoder "
        "could not be loaded. The picture is saved without the work of this tab"
        + (" (what to set is in the console)." if said else " (see the console).")
    )
    sys.stderr.write(f"[-] {note}\n")
    try:
        if halfway:
            _forget_broken_model()
            modules.sd_models.reload_model_weights(forced_reload=True)
        else:
            modules.sd_models.forge_model_reload()
        p._ad_model_changed = True
    except Exception as e:  # noqa: BLE001 — the WebUI then fails as before
        detail = (str(e).strip().splitlines() or [""])[0]
        detail = detail.encode("ascii", "replace").decode("ascii")[:160]
        sys.stderr.write(
            "[-] ADetailer: the main model could not be loaded again "
            f"({type(e).__name__}: {detail}): "
            + (
                "choose another checkpoint in the WebUI, then this one again.\n"
                if halfway
                else "this generation cannot be saved.\n"
            )
        )
        return
    try:
        p.comment(note)
    except Exception:  # noqa: BLE001 — the note must never cost the picture
        pass


def _hires_button_runs_main(p) -> bool:
    """Forge / Forge Neo: whether the gallery's hires button is about to redraw
    with the model of the settings, which the WebUI does not load again when
    "Hires Checkpoint" is the main checkpoint: it compares the settings, not
    the model loaded (older versions do load it for "Use same checkpoint", but
    after "Model" is written). False when the WebUI loads another model by
    itself, or for a model of the override settings, applied only later."""
    overrides = getattr(p, "override_settings", None) or {}
    if any(
        key in overrides
        for key in (
            "sd_model_checkpoint", "forge_additional_modules", "forge_unet_storage_dtype"
        )
    ):
        return False
    hires = getattr(p, "hr_checkpoint_name", None)
    if not hires or hires == "Use same checkpoint":
        return True
    files = _hires_modules(p)
    main_files = getattr(opts, "forge_additional_modules", None) or []
    if files is not None and files != sorted(main_files, key=str):
        return False
    try:
        main = modules.sd_models.model_data.forge_loading_parameters["checkpoint_info"]
        return modules.sd_models.get_closet_checkpoint_match(hires) == main
    except Exception:  # noqa: BLE001 — unknown: as the WebUI does
        return False


def _load_main_for_hires_button(p) -> None:
    """Forge / Forge Neo, the gallery's hires button: load the main model when
    it is the one about to redraw and another one is loaded."""
    reload = getattr(modules.sd_models, "forge_model_reload", None)
    if reload is not None and _forge_other_model_pending() and _hires_button_runs_main(p):
        reload()


def _main_for_next_hires_batch(p) -> None:
    """The same after the last image of a batch, when Batch count has another
    one. Forge Neo loads the main model again before each batch, but not for
    this button with a "Hires Checkpoint": the next one was redrawn with the
    model that a tab of this one had left."""
    if (
        getattr(p, "txt2img_upscale", False)
        and getattr(p, "iteration", 0) + 1 < getattr(p, "n_iter", 1)
        and getattr(p, "batch_index", 0) + 1 >= getattr(p, "batch_size", 1)
        and not state.interrupted
        and not getattr(state, "stopping_generation", False)
    ):
        _load_main_for_hires_button(p)


def _pass_needs_only_8(p2) -> bool:
    """Whether the file of the pass's checkpoint says for sure that its VAE
    needs multiples of 8 only (Flux.2, Mugen and the others are not read as
    one of these families)."""
    try:
        facts = _model_file_facts(_pass_checkpoint_info(p2).filename)
        return bool(facts) and facts[0] in ("sd1", "sdxl", "flux")
    except Exception:  # noqa: BLE001 — unknown
        return False


def _vae_size_multiple(p2) -> int:
    """Forge / Forge Neo: the multiple of pixels the VAE of the pass needs on
    each side. Flux.2 (Klein), MOSS, PiD and Qwen-Image 2.1, and Mugen, pack
    2x2 latent pixels, so their VAE needs multiples of 16 (with 8 the pass
    stops with an einops error); the others need 8. 8 on the other WebUIs,
    whose model has no Forge VAE. When the VAE of the pass is not known yet
    (a tab's own checkpoint, VAE or modules, which load only inside
    process_images, or another model of the settings not loaded yet): 8 when
    the header of the checkpoint's file says SD 1.5, SDXL or Flux, else 16,
    which suits every Forge VAE."""
    try:
        pending = _forge_other_model_pending()
        model = getattr(p2, "sd_model", None)
        vae = getattr(getattr(model, "forge_objects", None), "vae", None)
        ratio = getattr(vae, "downscale_ratio", None)
        # A video VAE gives (time, height, width).
        if isinstance(ratio, (tuple, list)) and len(ratio) >= 2:
            ratio = max(ratio[-2:])
        if not isinstance(ratio, int) or isinstance(ratio, bool) or ratio <= 0:
            if not pending:
                return 8
            ratio = 8  # Forge's placeholder before the first model is loaded.
        overrides = getattr(p2, "override_settings", None) or {}
        other = pending or any(key in overrides for key in _MODEL_OVERRIDES)
        if other and _pass_needs_only_8(p2):
            return 8
        multiple = ratio if ratio % 8 == 0 else ratio * 8
        if multiple % 16 == 0:
            return multiple
        # Mugen's VAE says 8 and packs 2x2 latent pixels like Flux.2's.
        if list(getattr(getattr(vae, "first_stage_model", None), "ps", None) or []) == [2, 2]:
            return multiple * 2
        return multiple * 2 if other else multiple
    except Exception:  # noqa: BLE001 — never break the pass over this
        return 8


# The sizes _fit_vae_size has reported, so the console line comes once per
# size and multiple, not for every region of every picture.
_VAE_SIZE_REPORTED: set = set()


def _fit_vae_size(width: int, height: int, multiple: int) -> tuple[int, int]:
    """width x height rounded down to `multiple` (at least 64, itself rounded
    up). Unchanged with 8, so the models that need only 8 keep their size."""
    if multiple <= 8 or (width % multiple == 0 and height % multiple == 0):
        return width, height
    floor = -(-64 // multiple) * multiple
    new_w = max(floor, width // multiple * multiple)
    new_h = max(floor, height // multiple * multiple)
    if (width, height, multiple) not in _VAE_SIZE_REPORTED:
        if len(_VAE_SIZE_REPORTED) >= 64:
            _VAE_SIZE_REPORTED.clear()
        _VAE_SIZE_REPORTED.add((width, height, multiple))
        print(
            f"[-] ADetailer: inpaint size {width}x{height} -> {new_w}x{new_h} "
            f"(the model's VAE needs multiples of {multiple})."
        )
    return new_w, new_h


def _back_from_vae_size(p2, image, blur: int):
    """The whole picture redrawn at the size _fit_vae_size took down, back to
    the size the pass was asked for (`_ad_full_size`, from fix_p2). Outside
    the mask, its blurred edge included, the pixels from before the pass stay,
    or each region would soften the whole picture a little; not with the
    WebUI's "Overlay original for inpaint" off, which leaves them redrawn."""
    size = getattr(p2, "_ad_full_size", None)
    if not size or image.size != (p2.width, p2.height):
        return image
    result = image.resize(size, Image.LANCZOS)
    try:
        from PIL import ImageFilter

        before = p2.init_images[0]
        if before.size != size or not getattr(opts, "overlay_inpaint", True):
            return result
        mask = p2.image_mask.convert("L")
        if mask.size != size:
            mask = mask.resize(size)
        if blur > 0:
            mask = mask.filter(ImageFilter.GaussianBlur(blur))
        outside = mask.point(lambda v: 0 if v else 255)
        result.paste(before.convert(result.mode), (0, 0), outside)
    except Exception:  # noqa: BLE001 — keep the picture as the host gave it
        return image.resize(size, Image.LANCZOS)
    return result


def _replace_settings_save(save):
    """Use ``save`` in place of the WebUI's opts.save (config.json) until the
    returned function is called."""
    own = vars(opts)
    before = own.get("save")
    own["save"] = save

    def undo() -> None:
        if before is None:
            own.pop("save", None)  # the class's method again
        else:
            own["save"] = before

    return undo


class _OptionOff(int):
    """Falsy like an option turned off, but told apart from one that the user
    turns off during the pass (opts.set skips an equal value)."""

    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other

    __hash__ = int.__hash__


def _option_off(key: str):
    """Turn a checkbox of the WebUI's Settings off for the pass, in memory
    only: the settings saved meanwhile (a quicksetting saves them all) have it
    on. Returns what puts it back, unless the user changed it since; None when
    it is not on."""
    data = getattr(opts, "data", None)
    if not isinstance(data, dict) or data.get(key) is not True:
        return None
    off = _OptionOff()
    save = getattr(opts, "save", None)

    def save_as_set(*args, **kwargs):
        ours = data.get(key) is off
        if ours:
            data[key] = True
        try:
            return save(*args, **kwargs)
        finally:
            if ours:
                data[key] = off

    save_again = _replace_settings_save(save_as_set) if callable(save) else None
    data[key] = off

    def undo() -> None:
        if save_again is not None:
            save_again()
        if data.get(key) is off:
            data[key] = True

    return undo


def _anima_reference_off(p2):
    """Forge Neo: "[Anima] Enable Reference" turns img2img into Edit with the
    picture as reference, which the detailer pass cannot use (its latents of
    two sizes stop the pass). Off for the pass (see _option_off), when the pass
    may run an Anima model: the model loaded, a tab's own checkpoint, or a
    model of the settings that the pass loads. Returns what puts it back, or
    None when nothing was changed."""
    try:
        data = getattr(opts, "data", None)
        if not isinstance(data, dict) or data.get("anima_do_reference") is not True:
            return None
        model = getattr(p2, "sd_model", None)
        anima = any(
            getattr(cls, "__module__", "") == "backend.diffusion_engine.anima"
            for cls in type(model).__mro__
        )
        overrides = getattr(p2, "override_settings", None) or {}
        if not anima and "sd_model_checkpoint" not in overrides and not _forge_other_model_pending():
            return None
        return _option_off("anima_do_reference")
    except Exception:  # noqa: BLE001
        return None


# What Forge Neo keeps beside the reference latents of an edit model, on the
# versions that have it.
_REFERENCE_STATE = ("image_slots", "moss_reference_method")


def _save_references(p):
    """Forge Neo: the reference pictures of an edit model (Flux.2 Klein with
    "[Klein] Enable Reference", Anima, Kontext, Qwen-Image-Edit and the like)
    are one list for the whole WebUI, written only when a prompt is encoded.
    The pass encodes its own and leaves its crop there, while the main
    generation reuses its cached conds for the next image with the same
    prompt and never writes its own again. What _restore_references needs,
    also kept on `p` for the next batch, or None on the other WebUIs."""
    try:
        dynamic = getattr(sys.modules.get("backend.args"), "dynamic_args", None)
        latents = getattr(dynamic, "ref_latents", None)
        if not isinstance(latents, list):
            return None
        # A copy: the host also empties the list in place.
        saved = {"ref_latents": list(latents)}
        for name in _REFERENCE_STATE:
            if hasattr(dynamic, name):
                saved[name] = getattr(dynamic, name)
        # PiD: the picture and the strength of img2img, given to the model
        # once per job and lost when it is loaded again. A picture drawn in
        # windows (over 2048 pixels high) leaves the slice of the last one
        # there: the whole one is the copy the host makes before it samples.
        pid = getattr(dynamic, "lq_latent", None)
        if isinstance(pid, list) and pid:
            whole = None
            if hasattr(p, "init_images"):
                whole = getattr(
                    getattr(dynamic, "context_handler", None), "orig_lq_latent", None
                )
            if whole is None:
                whole = pid[0]
            if whole is not None:
                saved["lq_latent"] = [whole, *pid[1:]]
        p._ad_references = saved
        return saved
    except Exception:  # noqa: BLE001
        return None


def _restore_references(saved) -> None:
    """Give the main generation its reference pictures back."""
    if not saved:
        return
    try:
        dynamic = sys.modules["backend.args"].dynamic_args
        for name, value in saved.items():
            setattr(dynamic, name, list(value) if name in ("ref_latents", "lq_latent") else value)
        # Worked out from the references by the model, again when it is None.
        if hasattr(dynamic, "moss_ref_kv"):
            dynamic.moss_ref_kv = None
    except Exception:  # noqa: BLE001
        pass


def _drop_waiting_crop(before) -> None:
    """Forge Neo: an encoded picture waits on the model (`ini_latent`) for the
    next prompt encoded, which takes it as its reference. A pass that stopped
    between the two left its crop to the next generation. `before` is what
    was waiting before the pass."""
    try:
        model = _pass_model()
        waiting = getattr(model, "ini_latent", None)
        if waiting is not None and waiting is not before:
            model.ini_latent = None
    except Exception:  # noqa: BLE001
        pass


def _encode_waiting_photo(p) -> None:
    """Forge Neo, img2img with an edit model: init() has left the photo on the
    model (`ini_latent`) for the next prompt encoded, which takes it as its
    reference. When the main model was loaded again since the last job (after
    a pass with a tab's own checkpoint, VAE or text encoder) the references
    are gone, and with the same prompt and photo the WebUI would reuse the
    conds in cache and run without the photo: have the prompt encoded again.
    Only when no reference is there and a photo waits."""
    try:
        dynamic = getattr(sys.modules.get("backend.args"), "dynamic_args", None)
        latents = getattr(dynamic, "ref_latents", None)
        if not isinstance(latents, list) or latents or not getattr(p, "init_images", None):
            return
        if getattr(_pass_model(), "ini_latent", None) is not None:
            p.cached_c[0] = None
    except Exception:  # noqa: BLE001
        pass


def _image_stitch():
    """Forge Neo's built-in Image Stitch script (its class), or None."""
    try:
        for script in getattr(scripts, "scripts_data", None) or []:
            cls = script.script_class
            if cls.__name__ == "ImageStitch" and hasattr(cls, "cached_parameters"):
                return cls
    except Exception:  # noqa: BLE001
        pass
    return None


def _loaded_model_key():
    """What Forge Neo compares to tell whether the model loaded is the one
    wanted, or None."""
    data = getattr(sys.modules.get("modules.sd_models"), "model_data", None)
    return getattr(data, "forge_hash", None)


def _save_stitched_references(p, model) -> None:
    """Forge Neo: Image Stitch encodes its reference pictures into the model
    loaded, once, and again only when its own list of choices changes. A pass
    that loads another model (a tab's own checkpoint, VAE or text encoder)
    makes the WebUI load the main one again without them, and Image Stitch
    does not notice. Kept on `p` for _restore_stitched_references and
    _stitched_references_in_pass, with what Image Stitch remembers and which
    model they are for. Not on the other WebUIs."""
    try:
        latents = getattr(model, "ref_latents", None)
        p._ad_stitched = None
        if isinstance(latents, list) and latents:
            remembered = getattr(_image_stitch(), "cached_parameters", None)
            p._ad_stitched = (list(latents), remembered, _loaded_model_key())
    except Exception:  # noqa: BLE001
        pass


def _restore_stitched_references(p) -> None:
    """The next batch of the job, whose main model was loaded again."""
    try:
        saved = getattr(p, "_ad_stitched", None)
        model = _pass_model()
        if not saved or not isinstance(getattr(model, "ref_latents", None), list):
            return
        model.ref_latents = list(saved[0])
        stitch = _image_stitch()
        if stitch is not None:
            stitch.cached_parameters = saved[1]
    except Exception:  # noqa: BLE001
        pass


def _main_model_key():
    """The same for the main model, loaded or not; "" when unknown. Asked
    before a pass: during it the WebUI has the tab's own choices there."""
    data = getattr(sys.modules.get("modules.sd_models"), "model_data", None)
    return str(getattr(data, "forge_loading_parameters", None) or "")


def _stitch_again(p, p2):
    """What has Image Stitch encode its pictures again, from the originals,
    into the main model that the WebUI has just loaded for the pass `p2`, or
    None when there is nothing to encode. For the pictures that were lost
    before the pass: a hires fix or a refiner with another model had already
    taken the main one's place."""
    stitch, wanted = _image_stitch(), _main_model_key()
    if stitch is None or not wanted:
        return None
    runner = getattr(p, "scripts", None)
    script = next(
        (s for s in getattr(runner, "alwayson_scripts", None) or [] if isinstance(s, stitch)),
        None,
    )
    if script is None:
        return None
    args = p.script_args[script.args_from : script.args_to]
    if len(args) < 2 or not (args[0] and args[1]):  # off, or without pictures
        return None

    def encode(model):
        tried = getattr(p, "_ad_stitch_tried", None)
        if _loaded_model_key() != wanted or (tried is not None and tried() is model):
            return
        # Once for each load of the model: with its reference option off it
        # keeps none. A weak reference, not to hold the model in memory.
        p._ad_stitch_tried = weakref.ref(model)
        job = copy(p2)
        # The host's empties the whole WebUI's, the main generation's too.
        job.clear_prompt_cache = lambda: None
        stitch.cached_parameters = ()
        try:
            script.process(job, *args)
            # At the next Generate Image Stitch encodes them for the main one.
            # Not with the reference option off: that would only empty the
            # prompt cache, at every Generate.
            if model.ref_latents:
                p._ad_model_changed = True
        except Exception:  # noqa: BLE001 — without them, as before
            p._ad_model_changed = True
            model.ref_latents.clear()
            # Forge Neo up to October 2026 leaves it on after an error.
            sys.modules["backend.args"].dynamic_args.is_referencing = False

    return encode


def _stitched_references_in_pass(p, p2):
    """The same for a later pass on the same image, or on the next one of
    Batch size, by a tab without a model of its own: the main model is loaded
    again inside process_images(p2), so its pictures go back between that and
    the prompts, when the host calls p2.setup_conds(). Only into the model
    they were encoded for. When none were kept from the main model, Image
    Stitch encodes them again (_stitch_again). Returns what takes the hook off
    `p2`, which is used again for the next region, or None when nothing was
    needed."""
    try:
        saved = getattr(p, "_ad_stitched", None)
        if not saved or not saved[2] or not getattr(p, "_ad_model_changed", False):
            saved = None
        elif saved[2] != (_main_model_key() or saved[2]):
            saved = None  # kept from another model, such as the hires fix's
        encode = None if saved else _stitch_again(p, p2)
        if not saved and encode is None:
            return None
        host = p2.setup_conds
        own = vars(p2).get("setup_conds")  # another extension's

        def setup_conds(*args, **kwargs):
            try:
                model = _pass_model()
                latents = getattr(model, "ref_latents", None)
                if latents == [] and not saved:
                    encode(model)
                elif latents == [] and _loaded_model_key() == saved[2]:
                    model.ref_latents = list(saved[0])
            except Exception:  # noqa: BLE001 — without them, as before
                pass
            return host(*args, **kwargs)

        def undo():
            if own is None:
                vars(p2).pop("setup_conds", None)
            else:
                p2.setup_conds = own

        p2.setup_conds = setup_conds
        return undo
    except Exception:  # noqa: BLE001
        return None


def _late_model_values(p, i2i, p2, args):
    """Forge / Forge Neo, "Run ADetailer on an image" with a model whose
    family was not known when the run started (not loaded yet, and its file
    does not tell): give the pass the values of the WebUI's preset once
    process_images has loaded the model, right before p2.init(), which makes
    the sampler. They ran with 28 steps and CFG scale 7. What the tab chooses
    itself stays. Returns what takes the hook off `p2`, or None."""
    values_of = getattr(p, "_ad_late_values", None)
    host_init = getattr(p2, "init", None)
    if values_of is None or not callable(host_init):
        return None
    own = vars(p2).get("init")  # another extension's

    def undo():
        if vars(p2).get("init") is init:
            if own is None:
                del vars(p2)["init"]
            else:
                p2.init = own

    def init(*init_args, **kwargs):
        undo()
        try:
            values = dict(values_of(_model_family(_pass_model())))
            chosen = {
                "steps": args.ad_use_steps,
                "cfg_scale": args.ad_use_cfg_scale,
                "sampler": args.ad_use_sampler and args.ad_sampler != "Use same sampler",
                "scheduler": args.ad_use_sampler
                and args.ad_scheduler != "Use same scheduler",
            }
            for key, value in values.items():
                name = "sampler_name" if key == "sampler" else key
                setattr(p, name, value)
                if not chosen.get(key):
                    # i2i: the next regions are copies of it.
                    setattr(i2i, name, value)
                    setattr(p2, name, value)
            p._ad_late_values = None
        except Exception:  # noqa: BLE001 — the base values, as before
            pass
        return host_init(*init_args, **kwargs)

    p2.init = init
    return undo


def _finish_despite_stop(p2):
    """AUTOMATIC1111's Interrupt first asks to "stop after finishing this
    image" (state.stopping_generation; on by default there, off in Forge Neo).
    The host reads it before each batch, so the pass would give back no
    picture, although the detailing is part of that image: hide the request
    from that check only, between the end of p2.init() and p2.sample(). In
    the sampling it is there again, so a second click stops at once. One made
    while it is hidden (the host loads the LoRAs and encodes the prompts
    there) looks like a first click to the host: undo() makes it the
    interrupt it is.
    And Skip: every host takes one back at the start of that batch, so one
    made while the model loads or in p2.init() was lost. It is asked again at
    p2.sample(), which then stops at once. Not turned into an interrupt, which
    would also stop the next images. Returns what takes the hooks off `p2`,
    which is used again for the next region, or None on a WebUI without these
    requests."""
    host_init, host_sample = getattr(p2, "init", None), getattr(p2, "sample", None)
    asks = hasattr(state, "stopping_generation") or hasattr(state, "skipped")
    if not asks or not callable(host_sample):
        return None
    own = {name: vars(p2).get(name) for name in ("init", "sample")}  # another extension's
    hidden = skipped = False

    def hide():
        nonlocal hidden, skipped, host_sample
        skipped = getattr(state, "skipped", False)
        if getattr(state, "stopping_generation", False):
            hidden, state.stopping_generation = True, False
        if hidden or skipped:
            # The one of now: ControlNet has put its own while the pass began.
            own["sample"], host_sample = vars(p2).get("sample"), p2.sample
            p2.sample = sample

    def undo():
        nonlocal hidden, skipped
        if skipped:
            skipped, state.skipped = False, True
        if hidden:
            if state.stopping_generation:  # asked again meanwhile
                state.interrupted = True
            hidden, state.stopping_generation = False, True
        for name, hook in (("init", init), ("sample", sample)):
            if vars(p2).get(name) is not hook:
                continue
            if own[name] is None:
                del vars(p2)[name]
            else:
                setattr(p2, name, own[name])

    def init(*args, **kwargs):
        undo()
        result = host_init(*args, **kwargs)
        hide()
        return result

    def sample(*args, **kwargs):
        undo()
        return host_sample(*args, **kwargs)

    if callable(host_init):
        p2.init = init
    else:
        hide()
    return undo


def _forget_stitched_references() -> None:
    """Make Image Stitch encode its pictures again at the next generation.
    Not None, which it reads as "without pictures, as the last time": with
    them taken out meanwhile it must still drop the prompts in cache."""
    stitch = _image_stitch()
    if stitch is not None and stitch.cached_parameters is not None:
        stitch.cached_parameters = ()


def _token_merging_again(p) -> None:
    """AUTOMATIC1111 applies "Token merging ratio" once, before the first
    batch, and takes it off the model at the end of every process_images(),
    a detailer pass included: the next batches ran without it. Not on Forge
    and reForge (`forge_objects`), which apply it at each sampling."""
    try:
        apply = getattr(sys.modules.get("modules.sd_models"), "apply_token_merging", None)
        model = p.sd_model
        if apply is None or model is None or hasattr(model, "forge_objects"):
            return
        apply(model, p.get_token_merging_ratio())
    except Exception:  # noqa: BLE001 — without it, as before
        pass


def _tiling_again(p) -> None:
    """The WebUI applies Tiling to the main model once, before the first
    batch; loaded again after a tab with its own checkpoint, the model came
    back without it. Both functions do nothing when it is already right, so
    this is not only for a model that `_pass_model()` sees change: on
    AUTOMATIC1111 the weights change inside the same one. Forge's first: its
    classic version has an empty `apply_circular` too."""
    try:
        if not getattr(p, "tiling", None):
            return
        forge = getattr(sys.modules.get("modules_forge.utils"), "apply_circular_forge", None)
        if forge is not None:
            forge(p.sd_model, p.tiling)
            return
        hijack = getattr(sys.modules.get("modules.sd_hijack"), "model_hijack", None)
        if hijack is not None:
            hijack.apply_circular(p.tiling)
    except Exception:  # noqa: BLE001 — without it, as before
        pass


def _look_at_model(model, taken_back: bool) -> None:
    """The part of _keep_models_whole for the model that is now in use.
    ``taken_back``: it was in memory and its weights did not change."""
    hijack = sys.modules["modules.sd_hijack"].model_hijack
    if taken_back:
        sd_vae = sys.modules["modules.sd_vae"]
        if sd_vae.base_vae is None and not sd_vae.loaded_vae_file:
            # None kept: the next VAE file saves the one of the checkpoint.
            sd_vae.checkpoint_info = None
    clip = getattr(model, "cond_stage_model", None)
    if clip is None:
        return
    hijack.clip, hijack.layers = clip, list(model.modules())
    # The Tiling that the WebUI believes on: asked for what it already has, it
    # does nothing.
    tiling = hijack.circular_enabled
    hijack.circular_enabled = not tiling
    hijack.apply_circular(tiling)
    embeddings = hijack.embedding_db
    # load_model() reads them itself, just after, for a model never seen.
    if (
        (taken_back or getattr(model, "_ad_seen", False))
        and embeddings.expected_shape != embeddings.get_expected_shape()
    ):
        embeddings.load_textual_inversion_embeddings(force_reload=True)
    model._ad_seen = True


def _keep_models_whole() -> None:
    """AUTOMATIC1111 with two or more checkpoints in memory: one that it takes
    back from there comes without its embeddings, with the Tiling it had, and
    with a VAE file that then never leaves it: the WebUI goes on looking at
    the model used before. So every main image after a tab with its own
    checkpoint, that tab from its second image, and a hires or refiner
    checkpoint. From the first generation on, each time it changes model."""
    if any(name.partition(".")[0] == "modules_forge" for name in list(sys.modules)):
        return
    try:
        data = modules.sd_models.model_data
        host_set = data.set_sd_model
        if hasattr(host_set, "_ad_host") or not isinstance(data.loaded_sd_models, list):
            return
    except Exception:  # noqa: BLE001 — another WebUI
        return

    def look(model, taken_back):
        try:
            _look_at_model(model, taken_back)
        except Exception:  # noqa: BLE001 — as before
            pass

    def set_sd_model(v, already_loaded=False):
        host_set(v, already_loaded)
        if v is not None:
            look(v, already_loaded)

    set_sd_model._ad_host = host_set
    data.set_sd_model = set_sd_model
    # Loaded before: the WebUI has read their embeddings already.
    for model in data.loaded_sd_models:
        model._ad_seen = True
    if data.sd_model is not None:
        look(data.sd_model, True)


def _own_file_names() -> dict:
    """The WebUI's functions for the patterns of a file name that ADetailer
    answers too, from now on (_file_name_of_main)."""
    try:
        replacements = modules.images.FilenameGenerator.replacements
    except Exception:  # noqa: BLE001 — another WebUI
        return {}
    hosts = {}
    for name in ("model_name", "vae_filename", "clip_skip"):
        host = replacements.get(name)
        if host is not None:
            if not hasattr(host, "_ad_host"):
                replacements[name] = _file_name_of_main(name, host)
            hosts[name] = host
    return hosts


def _note_file_names(p) -> None:
    """Before the passes of an image: what [model_name] and [vae_filename]
    write in the name of its file and folder. AUTOMATIC1111 reads them from
    the model loaded, and after the passes that is the one of the last tab."""
    if getattr(p, "_ad_file_names", None) is not None:
        return  # an earlier image of this batch
    hosts = _own_file_names()
    if not hosts:
        return
    hosts.pop("clip_skip", None)
    generator = modules.images.FilenameGenerator
    asks = generator.__new__(generator)
    asks.p, names = p, {}
    for name, host in hosts.items():
        try:
            names[name] = getattr(host, "_ad_host", host)(asks)
        except Exception:  # noqa: BLE001 — as the WebUI does
            continue
    p._ad_file_names = names


def _vae_file_for(choice: str, checkpoint: str) -> "str | None":
    """The VAE file AUTOMATIC1111 loads with `choice` as its "SD VAE": its
    resolve_vae(), which reads the choice from the settings."""
    sd_vae = sys.modules["modules.sd_vae"]
    forced = getattr(getattr(shared, "cmd_opts", None), "vae_path", None)
    if forced is not None:
        return forced
    automatic = choice == "Automatic"
    if automatic or not getattr(opts, "sd_vae_overrides_per_model_preferences", True):
        found = sd_vae.resolve_vae_from_user_metadata(checkpoint)
        if found.resolved:
            return found.vae
        near = sd_vae.find_vae_near_checkpoint(checkpoint)
        if near is not None or automatic:
            return near
    return sd_vae.vae_dict.get(choice)


def _files_of_a_run(own: dict) -> tuple[dict, dict]:
    """The model, VAE and Clip skip in the parameters and the names of the
    files of "Run ADetailer on an image", with the settings of its pass
    (get_override_settings): the fields of a generation and the extra
    parameters. A preview is saved before the WebUI has loaded them, with the
    model of an earlier pass still there, and the result after the WebUI has
    put its own back."""
    models = modules.sd_models
    chosen = own.get("sd_model_checkpoint")
    # One that is not in the list is skipped by the WebUI, as here.
    info = models.checkpoint_aliases.get(chosen) or models.select_checkpoint()
    live = _pass_model()
    if getattr(getattr(live, "sd_checkpoint_info", None), "filename", None) != info.filename:
        live = None
    fields = {
        "sd_model": live,
        "sd_model_name": info.name_for_extra,
        "sd_model_hash": live.sd_model_hash if live else info.calculate_shorthash(),
    }
    # Not loaded yet: not to know.
    extra = {} if live else {"FP8 weight": None, "Cache FP16 weight for LoRA": None}
    if "CLIP_stop_at_last_layers" in own:
        fields["clip_skip"] = own["CLIP_stop_at_last_layers"]
    files = own.get("forge_additional_modules")
    if files is not None:
        for n in range(max(len(files), len(opts.forge_additional_modules or []))):
            extra[f"Module {n + 1}"] = Path(files[n]).stem if n < len(files) else None
    elif not _is_forge_modules():
        sd_vae = sys.modules["modules.sd_vae"]
        file = None
        if own.get("sd_vae"):
            file = _vae_file_for(own["sd_vae"], info.filename)
        elif live is None:
            file = sd_vae.resolve_vae(info.filename).vae
        else:
            file = sd_vae.loaded_vae_file
        code = file and sys.modules["modules.hashes"].sha256(file, "vae")
        fields["sd_vae_name"] = file and Path(file).name
        fields["sd_vae_hash"] = code and code[:10]
    return fields, extra


def _file_name_of_main(name: str, host):
    """The WebUI's ``host`` for the pattern ``name``, or what _note_file_names
    has kept for the image that is being saved. The gallery's Save and Zip and
    the X/Y/Z grids ask with a finished result, which has the names itself."""

    def replacement(self, *args):
        p = getattr(self, "p", None)
        names = getattr(p, "_ad_file_names", None) or {}
        if name in names:
            return names[name]
        if p is not None and not hasattr(type(p), "sd_model"):
            if name == "model_name" and getattr(p, "sd_model_name", None):
                return modules.images.sanitize_filename_part(
                    p.sd_model_name, replace_spaces=False
                )
            if name == "vae_filename" and hasattr(p, "sd_vae_name"):
                # As the WebUI does with the file loaded.
                parts = (p.sd_vae_name or "NoneType").split(".")
                return parts[1] if len(parts) > 1 and not parts[0] else parts[0]
            if name == "clip_skip" and hasattr(p, "_ad_standalone") and hasattr(p, "clip_skip"):
                return p.clip_skip  # the tab's own
        return host(self, *args)

    replacement._ad_host = host
    return replacement


# The line of the parameters: what the model has when it uses it. Forge Neo
# up to 2.33 writes "Shift" as it writes the other one; from 2.34 the main
# sampling puts it in the extra parameters itself.
_DISTILLED_CFG_KEYS = {
    "Distilled CFG Scale": "use_distilled_cfg_scale",
    "Shift": "use_shift",
}


def _distilled_cfg_uses(model) -> dict[str, bool]:
    """Which of those lines `model` has; a WebUI without one is left out."""
    uses = {key: getattr(model, name, None) for key, name in _DISTILLED_CFG_KEYS.items()}
    # Forge Neo writes these two for some models only. The other WebUIs have
    # the same names in their models and write "Clip skip" for all.
    writes = getattr(sys.modules.get("modules.processing"), "create_infotext", None)
    looks_at = getattr(getattr(writes, "__code__", None), "co_names", ())
    if "is_sd1" in looks_at:
        uses["Clip skip"] = getattr(model, "is_sd1", None)
    if "scaling_factor" in looks_at and getattr(opts, "scaling_factor", 1) > 1:
        kind = getattr(getattr(model, "model_config", None), "model_type", None)
        uses["eps_scaling_factor"] = kind and kind.name == "EPS"
    # AUTOMATIC1111 writes these two when the model loaded is in FP8.
    if "fp8" in looks_at and "cache_fp16_weight" in looks_at:
        fp8 = getattr(sys.modules.get("modules.devices"), "fp8", None)
        uses["FP8 weight"] = uses["Cache FP16 weight for LoRA"] = fp8
    return {key: bool(value) for key, value in uses.items() if value is not None}


def _drop_distilled_cfg(script, params) -> None:
    """Take out what _keep_distilled_cfg wrote: the next images, batches and
    X/Y/Z cells share the dict."""
    if params is not None and getattr(script, "_ad_distilled_params", None) is params:
        for key in script._ad_distilled_written:
            params.pop(key, None)
        script._ad_distilled_params = None


def _keep_distilled_cfg(script, p) -> None:
    """Forge / Forge Neo write "Distilled CFG Scale" (and "Shift"; Forge Neo
    "Clip skip" and "eps_scaling_factor" too, AUTOMATIC1111 "FP8 weight") in
    the image's parameters when the model loaded at that moment uses it, and after
    a tab with its own checkpoint that is still the tab's. When the two models
    differ, the main generation's value (or none) goes in the extra
    parameters, which win over the WebUI's own. With hires fix classic Forge
    remembers the first pass by itself."""
    try:
        params = p.extra_generation_params
        _drop_distilled_cfg(script, params)
        if getattr(p, "_ad_standalone", False) or hasattr(p, "firstpass_use_distilled_cfg_scale"):
            return
        main = getattr(p, "_ad_main_distilled", None) or {}
        loaded = _distilled_cfg_uses(_pass_model())
        values = {
            "Clip skip": lambda: int(getattr(p, "clip_skip", opts.CLIP_stop_at_last_layers)),
            "eps_scaling_factor": lambda: opts.scaling_factor,
            "FP8 weight": lambda: opts.fp8_storage,
            "Cache FP16 weight for LoRA": lambda: opts.cache_fp16_weight,
        }
        written = {
            key: values.get(key, lambda: p.distilled_cfg_scale)() if uses else None
            for key, uses in main.items()
            if key not in params and loaded.get(key, uses) != uses
        }
        if written:
            params.update(written)
            script._ad_distilled_params = params
            script._ad_distilled_written = list(written)
    except Exception:  # noqa: BLE001 — the WebUI's own line, as before
        pass


def _rebind_img2img_sampler(p) -> None:
    """A main img2img makes its sampler once, before the first batch, bound to
    the model loaded then. After a tab's own checkpoint the WebUI can load the
    main model again as a new object, and the next batch was sampled with the
    old one: on AUTOMATIC1111 (a tab's checkpoint of another configuration)
    it was emptied and the job failed; on Forge Neo it still had the LoRAs of
    the last pass that used it, or of the image before, and stayed in memory.
    Made again
    for the model loaded now, only when the two differ. txt2img makes its
    sampler for every batch."""
    try:
        if not hasattr(p, "init_images"):
            return
        wrap = getattr(getattr(p, "sampler", None), "model_wrap", None)
        bound = getattr(wrap, "inner_model", None)
        model = p.sd_model
        if bound is None or model is None or bound is model:
            return
        from modules import sd_samplers

        p.sampler = sd_samplers.create_sampler(p.sampler_name, model)
    except Exception:  # noqa: BLE001 — the sampler stays as the host made it
        pass


def _blend_region(before, after, opacity: int):
    """Mix a region's result with the picture before that region, `opacity`
    percent of the result. Outside the mask the two pictures are already
    the same, so only the region changes. The image as it came back if that
    is not possible."""
    try:
        # Whole-picture inpaint can come back on a canvas rounded to 8 pixels.
        if before.size != after.size:
            before = before.resize(after.size)
        blended = Image.blend(
            before.convert("RGB"), after.convert("RGB"), opacity / 100
        )
    except Exception:  # noqa: BLE001 — keep the result as the host gave it
        return after
    blended.info.update(after.info)
    return blended


# ── Verbose diagnostic log (opt-in via Settings → ADetailer) ────────────────
# When "Verbose diagnostic log" is on, every ADetailer pass prints an ordered
# block to the console: all per-tab settings (grouped), what was detected
# (class / confidence / mask size), the fully-resolved prompt for each region,
# and timings + VRAM. Output goes STRAIGHT to stdout (not the module's rich
# `print`) because the lines contain [..] tokens rich would parse as markup.
_V_LINE = "─" * 66


def _ad_verbose() -> bool:
    try:
        return bool(shared.opts.data.get("ad_verbose_log", False))
    except Exception:  # noqa: BLE001
        return False


def _vprint(text: str) -> None:
    try:
        try:
            sys.stdout.write(text + "\n")
        except UnicodeEncodeError:
            # A console pipe in a legacy code page refuses the whole block:
            # draw the rules in ASCII and escape the rest it lacks.
            text = text.translate({0x2500: "-", 0x2550: "="})
            enc = getattr(sys.stdout, "encoding", None) or "ascii"
            sys.stdout.write(text.encode(enc, "backslashreplace").decode(enc) + "\n")
        sys.stdout.flush()
    except Exception:  # noqa: BLE001
        pass


def _vfmt(val: object) -> str:
    """Compact one-line rendering of a setting value for the log."""
    if isinstance(val, str):
        s = val.replace("\n", "\\n")
        return f"'{s[:400]}…'" if len(s) > 400 else f"'{s}'"
    if isinstance(val, float):
        return f"{val:g}"
    return str(val)


def _vwrap(label: str, parts: list[str], indent: int = 8) -> list[str]:
    """Render `parts` as one flowing 'a=1 | b=2 | …' line under `label`, wrapped
    at a readable width instead of one setting per line."""
    if not parts:
        return []
    pad = " " * indent
    body = textwrap.fill(
        " | ".join(parts),
        width=150,
        initial_indent=pad,
        subsequent_indent=pad,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return [label, body]


def _vram_str() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated() / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            return f"{used:.1f}/{total:.1f} GB"
    except Exception:  # noqa: BLE001
        pass
    return "n/a"


# Group the ~60 per-tab settings under readable headers for the dump. Any
# ALL_ARGS attr not listed here is still printed under "Other", so a
# newly-added field is never silently dropped from the log.
_VERBOSE_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Detection", ("ad_model", "ad_model_classes", "ad_model_classes_exclude",
                   "ad_model_classes_excluded", "ad_classes_sequential",
                   "ad_tab_enable", "ad_confidence", "ad_detection_resolution",
                   "ad_inpaint_indices")),
    ("Prompts", ("ad_prompt", "ad_negative_prompt", "ad_prompt_append",
                 "ad_negative_prompt_append", "ad_class_prompts", "ad_class_guard",
                 "ad_class_guard_weight", "ad_use_main_loras", "ad_use_lora_triggers",
                 "ad_strip_loras")),
    ("Mask", ("ad_use_bbox_mask", "ad_mask_filter_method", "ad_mask_k",
              "ad_mask_min_ratio", "ad_mask_max_ratio", "ad_x_offset", "ad_y_offset",
              "ad_dilate_erode", "ad_mask_merge_invert", "ad_mask_blur")),
    ("Inpainting", ("ad_denoising_strength", "ad_dynamic_denoise_power",
                    "ad_inpaint_masked_content",
                    "ad_inpaint_only_masked", "ad_inpaint_only_masked_padding",
                    "ad_use_inpaint_width_height", "ad_inpaint_width",
                    "ad_inpaint_height", "ad_use_resolution_scale",
                    "ad_resolution_scale", "ad_use_steps", "ad_steps",
                    "ad_use_cfg_scale", "ad_cfg_scale", "ad_use_sampler", "ad_sampler",
                    "ad_scheduler", "ad_use_noise_multiplier", "ad_noise_multiplier",
                    "ad_use_clip_skip", "ad_clip_skip", "ad_restore_face")),
    ("Model overrides", ("ad_use_checkpoint", "ad_checkpoint", "ad_use_vae", "ad_vae",
                         "ad_use_text_encoder", "ad_text_encoder")),
    ("ControlNet", ("ad_controlnet_model", "ad_controlnet_module",
                    "ad_controlnet_weight", "ad_controlnet_guidance_start",
                    "ad_controlnet_guidance_end")),
    ("Overrides", ("ad_apply_on_hires_only",)),
)


def _verbose_gen_header(p, arg_list) -> None:
    """Once per generation: size / seed / checkpoint / active-tab count + the
    global Settings → ADetailer options."""
    if not _ad_verbose():
        return
    try:
        active = sum(1 for a in arg_list if not a.need_skip())
        try:
            ckpt = shared.sd_model.sd_checkpoint_info.model_name
        except Exception:  # noqa: BLE001
            ckpt = "?"
        # With Skip img2img the host pass runs at a tiny size: show the width
        # and height set in img2img, which that mode keeps in p._ad_orig.
        size = getattr(p, "_ad_orig", p)
        lines = [
            "",
            f"[-] ADetailer verbose ═{_V_LINE}",
            f"      checkpoint={ckpt} | size={getattr(size, 'width', '?')}x"
            f"{getattr(size, 'height', '?')} | seed={getattr(p, 'seed', '?')} | "
            f"active tabs={active}",
        ]
        # Skip our own toggle and the three Settings-page UI elements (a divider,
        # a help blurb and the reset button) — they are not real settings and the
        # help blurb is a long HTML blob that would swamp the log.
        skip = {
            "ad_verbose_log",
            "ad_reset_divider",
            "ad_reset_info",
            "ad_reset_button",
        }
        glob = []
        try:
            for k, info in shared.opts.data_labels.items():
                sec = getattr(info, "section", None)
                if sec and sec[0] == "ADetailer" and k not in skip:
                    v = shared.opts.data.get(k, getattr(info, "default", None))
                    glob.append(f"{k}={_vfmt(v)}")
        except Exception:  # noqa: BLE001
            glob = []
        lines.extend(_vwrap("      global settings (Settings → ADetailer):", glob))
        _vprint("\n".join(lines))
    except Exception:  # noqa: BLE001
        pass


def _verbose_pass_header(args: ADetailerArgs, n: int, i: int) -> None:
    """Before detection: this tab's every setting, grouped by section."""
    if not _ad_verbose():
        return
    try:
        names = dict(ALL_ARGS)
        shown: set[str] = set()
        lines = [f"[-] ADetailer ── tab {n + 1} · image {i + 1} {_V_LINE[:34]}"]
        for title, attrs in _VERBOSE_SECTIONS:
            parts = []
            for attr in attrs:
                if not hasattr(args, attr):
                    continue
                shown.add(attr)
                label = names.get(attr, attr).replace("ADetailer ", "")
                parts.append(f"{label}={_vfmt(getattr(args, attr))}")
            lines.extend(_vwrap(f"    [{title}]", parts))
        extra = [
            f"{name.replace('ADetailer ', '')}={_vfmt(getattr(args, attr))}"
            for attr, name in ALL_ARGS
            if attr not in shown and hasattr(args, attr)
        ]
        lines.extend(_vwrap("    [Other]", extra))
        _vprint("\n".join(lines))
    except Exception:  # noqa: BLE001
        pass


def _verbose_detection(pred, masks, det_ms: float) -> None:
    if not _ad_verbose():
        return
    try:
        count = len(masks)
        classes = getattr(pred, "class_names", None) or []
        confs = getattr(pred, "confidences", None) or []
        _vprint(f"    [Detection result] {count} region(s) in {det_ms:.0f} ms")
        for j in range(count):
            cls = classes[j] if j < len(classes) else "-"
            conf = f"{float(confs[j]):.2f}" if j < len(confs) else "-"
            try:
                bb = masks[j].getbbox()
                dims = f"{bb[2] - bb[0]}x{bb[3] - bb[1]}px @({bb[0]},{bb[1]})" if bb else "empty"
            except Exception:  # noqa: BLE001
                dims = "?"
            _vprint(f"        [{j + 1}] class={cls} conf={conf} mask={dims}")
    except Exception:  # noqa: BLE001
        pass


def _verbose_pass_result(
    regions: list, det_ms: float, inpaint_ms: float, total_ms: float
) -> None:
    if not _ad_verbose():
        return
    try:
        for r in regions:
            j = r.get("j", 0)
            if r.get("skipped"):
                _vprint(f"        [{j + 1}] SKIPPED ([SKIP] token)")
                continue
            _vprint(
                f"        [{j + 1}] inpaint {r.get('inp_ms', 0):.0f} ms · "
                f"denoise={_vfmt(r.get('denoise'))} · "
                f"size={r.get('w', '?')}x{r.get('h', '?')}"
            )
            _vprint(f"            prompt: {_vfmt(r.get('pos', ''))}")
            _vprint(f"            negative: {_vfmt(r.get('neg', ''))}")
        _vprint(
            f"    [Timing] detection {det_ms:.0f} ms · inpaint {inpaint_ms:.0f} ms · "
            f"total {total_ms / 1000:.2f} s · VRAM {_vram_str()}"
        )
        _vprint(f"[-] ADetailer ══{_V_LINE}")
    except Exception:  # noqa: BLE001
        pass


class AfterDetailerScript(scripts.Script):
    def __init__(self):
        super().__init__()
        self.ultralytics_device = self.get_ultralytics_device()

        self.controlnet_ext = None

    def __repr__(self):
        return f"{self.__class__.__name__}(version={__version__})"

    def title(self):
        return ADETAILER

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        num_models = _max_tabs()
        _TABS_BUILT[:] = [num_models]
        ad_model_list = list(model_mapping.keys())
        sampler_names = [sampler.name for sampler in all_samplers]
        choices = _panel_choices()
        scheduler_names = choices["scheduler"]
        checkpoint_list = choices["checkpoint"]
        vae_list = choices["VAE"]
        text_encoders_list = choices["text encoder"]

        webui_info = WebuiInfo(
            ad_model_list=ad_model_list,
            sampler_names=sampler_names,
            scheduler_names=scheduler_names,
            t2i_button=txt2img_submit_button,
            i2i_button=img2img_submit_button,
            checkpoints_list=checkpoint_list,
            vae_list=vae_list,
            text_encoders_list=text_encoders_list,
            model_mapping=model_mapping,
            refresh_models=refresh_model_mapping,
            panel_choices=_panel_choices,
            scheduler_endings=_scheduler_endings(),
            lora_names=_lora_names,
            lora_aliases=_lora_aliases,
            reads_lyco=_reads_lyco_tags,
            sort_order=_sort_order_settings,
            main_prompt=img2img_prompt_box if is_img2img else txt2img_prompt_box,
            strip_comments=_strip_host_comments,
        )

        components, infotext_fields = adui(num_models, is_img2img, webui_info, script=self)

        self.infotext_fields = infotext_fields
        return components

    def init_controlnet_ext(self) -> None:
        if self.controlnet_ext is not None:
            return
        self.controlnet_ext = ControlNetExt()

        if controlnet_exists:
            try:
                self.controlnet_ext.init_controlnet()
            except ImportError:
                error = traceback.format_exc()
                print(
                    f"[-] ADetailer: ControlNetExt init failed:\n{error}",
                    file=sys.stderr,
                )

    def update_controlnet_args(self, p, args: ADetailerArgs) -> None:
        if self.controlnet_ext is None:
            self.init_controlnet_ext()

        if (
            self.controlnet_ext is not None
            and self.controlnet_ext.cn_available
            and args.ad_controlnet_model != "None"
        ):
            # A request (API) without a preprocessor: None lets the backend
            # pick the model's default, as the module dropdown does.
            module = args.ad_controlnet_module
            if "ad_controlnet_module" not in getattr(
                args, "__fields_set__", {"ad_controlnet_module"}
            ):
                module = None
            # For "Run ADetailer on an image": the WebUI has one ControlNet
            # script in txt2img and one in img2img.
            p._ad_img2img_tab = getattr(self, "is_img2img", True)
            self.controlnet_ext.update_scripts_args(
                p,
                model=args.ad_controlnet_model,
                module=module,
                weight=args.ad_controlnet_weight,
                guidance_start=args.ad_controlnet_guidance_start,
                guidance_end=args.ad_controlnet_guidance_end,
            )

    def _drop_api_default_tab(self, args: tuple) -> tuple:
        # An API request in the short form [{...}] (no enable / skip values), or
        # in the older one [true, {...}] (no skip value), leaves the host's
        # default 1st tab in the 3rd place: not a tab it sent, and it ran one
        # pass more (#485).
        default = getattr(self, "_ad_api_default_tab", None)
        if (
            len(args) > 2
            and (isinstance(args[0], dict) or isinstance(args[1], dict))
            and default is not None
        ):
            try:
                if args[2] == default:
                    return (*args[:2], *args[3:])
            except Exception:  # noqa: BLE001 -- keep every tab when unsure
                pass
        return args

    def is_ad_enabled(self, *args) -> bool:
        args = self._drop_api_default_tab(args)
        arg_list = [arg for arg in args if isinstance(arg, dict)]
        if not arg_list:
            return False

        ad_enabled = args[0] if isinstance(args[0], bool) else True

        not_none = False
        for arg in arg_list:
            try:
                adarg = ADetailerArgs(**arg)
            except ValueError:  # noqa: PERF203
                continue
            else:
                if not adarg.need_skip():
                    not_none = True
                    break
        return ad_enabled and not_none

    def set_skip_img2img(self, p, *args_) -> None:
        # The steps of the throwaway pass. Forge Neo's Bong Tangent schedule
        # divides by zero with one.
        scheduler = str(getattr(p, "scheduler", None) or "").replace("_", " ")
        steps = 2 if scheduler.casefold() == "bong tangent" else 1

        def throwaway_pass() -> None:
            p._ad_throwaway_steps = steps
            p.steps = steps
            p.sampler_name = "Euler"
            p.width = 128
            p.height = 128
            # Put back at the end of the job, with the values above: the Batch
            # tab, Loopback and SD upscale use p again.
            kept = {}
            # Forge Neo's "Preserve Aspect Ratio" (4): init() would write
            # another size on p, or a side of 0. "Just resize (latent
            # upscale)" (3): init() would encode the picture at its full size.
            if getattr(p, "resize_mode", 0) in (3, 4):
                kept["resize_mode"], p.resize_mode = p.resize_mode, 0
            # The WebUI's "Restore faces" would run on the throwaway picture,
            # and the parameters name it.
            if getattr(p, "restore_faces", None):
                kept["restore_faces"], p.restore_faces = p.restore_faces, False
            if kept:
                p._ad_kept = kept

        if getattr(p, "_ad_skip_img2img", False) and hasattr(p, "_ad_orig"):
            # The host uses p again (the Batch tab of img2img, a loop): it has
            # the user's values (postprocess() put them back), or that file's
            # own size ("Resize by") or PNG Info steps and sampler. Record
            # them and switch p back to the throwaway pass; values still at
            # the throwaway ones (a job that stopped) keep the recorded
            # settings. The host puts back steps and sampler together, so a
            # file's own Euler or one step counts as well.
            if (p.steps, p.sampler_name, p.width, p.height) != (steps, "Euler", 128, 128):
                orig = p._ad_orig
                resized = (p.width, p.height) != (128, 128)
                rewritten = (p.steps, p.sampler_name) != (steps, "Euler")
                p._ad_orig = SkipImg2ImgOrig(
                    steps=p.steps if rewritten else orig.steps,
                    sampler_name=(
                        p.sampler_name if rewritten else orig.sampler_name
                    ),
                    width=p.width if resized else orig.width,
                    height=p.height if resized else orig.height,
                )
                p.extra_generation_params.update(
                    {
                        "Steps": p._ad_orig.steps,
                        "Sampler": p._ad_orig.sampler_name,
                        "Size": f"{p._ad_orig.width}x{p._ad_orig.height}",
                    }
                )
            throwaway_pass()
            return

        if (
            hasattr(p, "_ad_skip_img2img")
            or not hasattr(p, "init_images")
            or not p.init_images
        ):
            return

        if len(args_) >= 2 and isinstance(args_[1], bool):
            p._ad_skip_img2img = args_[1]
        else:
            p._ad_skip_img2img = False

        if not p._ad_skip_img2img:
            return

        if is_img2img_inpaint(p):
            p._ad_disabled = True
            msg = "[-] ADetailer: img2img inpainting with skip img2img is not supported. (because it's buggy)"
            print(msg)
            return

        p._ad_orig = SkipImg2ImgOrig(
            steps=p.steps,
            sampler_name=p.sampler_name,
            width=p.width,
            height=p.height,
        )
        throwaway_pass()
        # The host writes the saved image's infotext from p. Its extra params
        # are merged after the core keys, so record the user's settings there;
        # p itself keeps the throwaway values, which later batch iterations
        # still need.
        p.extra_generation_params.update(
            {
                "Steps": p._ad_orig.steps,
                "Sampler": p._ad_orig.sampler_name,
                "Size": f"{p._ad_orig.width}x{p._ad_orig.height}",
            }
        )

    def get_args(self, p, *args_) -> list[ADetailerArgs]:
        args_ = self._drop_api_default_tab(args_)
        args = [arg for arg in args_ if isinstance(arg, dict)]

        if not args:
            message = f"[-] ADetailer: Invalid arguments passed to ADetailer: {args_!r}"
            raise ValueError(message)

        # "Use separate sampler" covers the sampler and the scheduler: when an
        # axis ticks it on a tab that had it off, the half the axes do not
        # set stays the main generation's, not the one left in the tab.
        def merged(tab, values):
            if values.get("ad_use_sampler") and not tab.get("ad_use_sampler"):
                same = {"ad_sampler": "Use same sampler", "ad_scheduler": "Use same scheduler"}
                values = {**same, **values}
            merged_tab = {**tab, **values}
            # A ControlNet model axis on a tab whose model is "None" or
            # "Passthrough": its hidden preprocessor holds "None", not a
            # choice. Left out, the backend picks the model's default (Forge
            # ran the cell without a preprocessor), as for a request.
            if (
                "ad_controlnet_model" in values
                and "ad_controlnet_module" not in values
                and tab.get("ad_controlnet_model") in ("None", "Passthrough")
                and tab.get("ad_controlnet_module") == "None"
            ):
                merged_tab.pop("ad_controlnet_module", None)
            return merged_tab

        if hasattr(p, "_ad_xyz"):
            args[0] = merged(args[0], p._ad_xyz)
        # The axes of the 2nd tab on; a tab this run does not have is skipped.
        for n, values in getattr(p, "_ad_xyz_tabs", {}).items():
            if n < len(args):
                args[n] = merged(args[n], values)

        all_inputs: list[ADetailerArgs] = []
        valid = False

        for n, arg_dict in enumerate(args, 1):
            try:
                inp = ADetailerArgs(**arg_dict)
            except ValueError:
                msg = f"[-] ADetailer: ValidationError when validating {ordinal(n)} arguments:"
                print(msg, arg_dict, file=sys.stderr)
                # An empty tab in its place: the parameters of the next one
                # would be saved as this one's.
                all_inputs.append(ADetailerArgs())
                continue

            all_inputs.append(inp)
            valid = True

        if not valid:
            msg = "[-] ADetailer: No valid arguments found."
            raise ValueError(msg)
        return all_inputs

    def extra_params(self, arg_list: list[ADetailerArgs]) -> dict:
        params = {}
        for n, args in enumerate(arg_list):
            params.update(args.extra_params(suffix=suffix(n)))
            # An empty or blank value makes AUTOMATIC1111's infotext parser
            # fail on paste ("Error parsing"); _clear_missing_class_prompts
            # (ui.py for the inpaint indices) pastes a missing key as empty
            # instead, which a blank value means anyway.
            for name in (
                "ADetailer prompt",
                "ADetailer negative prompt",
                "ADetailer prompt append",
                "ADetailer negative prompt append",
                "ADetailer class prompts",
                "ADetailer inpaint indices",
            ):
                key = name + suffix(n)
                if key in params and not str(params[key]).strip():
                    del params[key]
            # "ADetailer model hash": the short hash of the detector's file
            # (a MediaPipe detector has none). "ADetailer checkpoint hash":
            # the one the WebUI already knows for the tab's own checkpoint,
            # never worked out here. Without a hash the key is not written,
            # and no hash is ever the reason a generation fails.
            try:
                detector = None if args.is_mediapipe() else model_mapping.get(args.ad_model)
                add_model_hashes(params, n, detector)
            except Exception:  # noqa: BLE001
                pass
        params["ADetailer version"] = __version__
        # "Detailed region opacity", written only when it changes the result.
        try:
            opacity = int(round(float(opts.data.get("ad_region_opacity", 100))))
        except Exception:  # noqa: BLE001
            opacity = 100
        opacity = min(max(opacity, 0), 100)
        if opacity != 100:
            params["ADetailer region opacity"] = opacity
        # "Max inpaint size", written only when a limit is set and a tab it
        # applies to runs ("Inpaint only masked" without its own width/height).
        max_side = _max_inpaint_side()
        if max_side and any(
            not args.need_skip()
            and args.ad_inpaint_only_masked
            and not args.ad_use_inpaint_width_height
            for args in arg_list
        ):
            params["ADetailer max inpaint size"] = max_side
        # "1 megapixel" bbox size matching, written only when a tab it applies
        # to runs: "Inpaint only masked" without its own width/height and
        # without "Scale inpaint to bbox", which both take its place.
        if _megapixel_match_on() and any(
            not args.need_skip()
            and args.ad_inpaint_only_masked
            and not args.ad_use_inpaint_width_height
            and not args.ad_use_resolution_scale
            for args in arg_list
        ):
            params["ADetailer inpaint size match"] = "1 MP"
        return params

    @staticmethod
    def get_ultralytics_device() -> Any:
        # Forge Neo (>= neo-2.x) ships a slimmer `cmd_opts` Namespace that
        # doesn't expose `use_cpu`: fall back to an empty list when the
        # attribute is missing (or None) so the check just no-ops.
        use_cpu = getattr(shared.cmd_opts, "use_cpu", None) or []
        if isinstance(use_cpu, str):
            use_cpu = [use_cpu]
        if "adetailer" in use_cpu or "all" in use_cpu:
            return "cpu"
        # The whole WebUI on CPU: --cpu (Forge Neo), --always-cpu (Forge, reForge).
        if any(
            getattr(shared.cmd_opts, flag, False) is True
            for flag in ("cpu", "always_cpu")
        ):
            return "cpu"

        if platform.system() == "Darwin":
            return ""

        # novram: Forge Neo only (--novram); getattr keeps it off elsewhere.
        vram_args = ["lowvram", "medvram", "medvram_sdxl", "novram"]
        if any(getattr(cmd_opts, vram, False) for vram in vram_args):
            return "cpu"

        # AUTOMATIC1111's --device-id: the card the WebUI works on, where ""
        # is the first one. The torch.device itself, not its name: older
        # Ultralytics versions turn "cuda:1" into CUDA_VISIBLE_DEVICES, too
        # late to count, and still take the first card.
        device = getattr(sys.modules.get("modules.devices"), "device", None)
        index = getattr(device, "index", None) or 0
        if getattr(device, "type", None) == "cuda" and index > 0:
            return device

        return ""

    def prompt_blank_replacement(
        self, all_prompts: list[str], i: int, default: str
    ) -> str:
        if not all_prompts:
            return default
        if i < len(all_prompts):
            return all_prompts[i]
        j = i % len(all_prompts)
        return all_prompts[j]

    def _get_prompt(
        self,
        ad_prompt: str,
        all_prompts: list[str],
        i: int,
        default: str,
        replacements: list[PromptSR],
        append: str = "",
        include_loras_from: str = "",
        include_triggers: bool = False,
        strip_loras: bool = False,
        merge_loras: list[str] | None = None,
        wildcards: dict[str, str] | None = None,
    ) -> list[str]:
        prompts = _split_sep(ad_prompt)
        blank_replacement = self.prompt_blank_replacement(all_prompts, i, default)
        append_clean = append.strip().lstrip(",").strip()
        extra_loras = _extract_lora_tags(include_loras_from)
        # Trigger words live INSIDE the LoRA name as `<lora:name (trigger):w>`.
        # When `include_triggers` is on, we strip them out of `extra_loras` and
        # append them to the prompt as comma-separated tokens after the LoRA
        # tags themselves. See `_extract_lora_triggers` for the convention.
        extra_triggers = _extract_lora_triggers(extra_loras) if include_triggers else []
        # When given, only these are merged (the ones the selected styles do
        # not add again); the trigger phrases still come from every tag.
        if merge_loras is not None:
            extra_loras = merge_loras

        # An X/Y/Z S/R whose value writes [PROMPT] or [PROMPT=words]: the
        # token brings the main prompt, as it does typed in the tab. "\x00"
        # marks one that matched nothing, for _drop_empty_tokens.
        def written(match: re.Match) -> str:
            if match.group(1) is None:
                return blank_replacement
            return _filter_main_prompt(blank_replacement, match.group(1)) or "\x00"

        typed_pairs = replacements
        replacements = [
            pair._replace(r=_PROMPT_TOKEN_RE.sub(written, pair.r))
            if "[PROMPT" in pair.r else pair
            for pair in replacements
        ]
        wrote_tokens = replacements != list(typed_pairs)

        def brought(text: str) -> list:
            """``text``, with what each token in it brings in place of the
            token: (the text, whether the token chose some parts only)."""
            bits = _PROMPT_TOKEN_RE.split(text)
            for k in range(1, len(bits), 2):
                spec = bits[k]
                if spec is None:
                    bits[k] = (blank_replacement, False)
                    continue
                # [PROMPT=words] brings only some parts of the main prompt
                # (see _filter_main_prompt), [PROMPT] all of it.
                found = _filter_main_prompt(blank_replacement, spec)
                if not found and _ad_verbose():
                    _vprint(
                        f"[-] ADetailer: [PROMPT={spec}] matched no part "
                        "of the main prompt, left empty"
                    )
                bits[k] = (found or "\x00", True)
            return bits

        def with_main(text: str) -> tuple[str, bool, bool, list]:
            """A tab's prompt with what its tokens bring. The S/R is done
            here, on the text typed around the tokens (it leaves them alone)
            and on what they bring: between the two can come the weight of an
            AND part, which main_then_text puts last. Also returned: whether a
            token brought nothing, whether one can have brought a single part
            of an AND, and the S/R that match only across the two."""
            bits, across = brought(text), []
            for typed_pair, pair in zip(typed_pairs, replacements):
                tab_only = not getattr(pair, "main", False)
                if tab_only and pair.s:
                    apart = [bit[0] if isinstance(bit, tuple) else bit for bit in bits]
                    if "".join(apart).count(pair.s) != sum(x.count(pair.s) for x in apart):
                        across.append(pair)
                        continue
                replaced = []
                for bit in bits:
                    if not isinstance(bit, tuple):
                        # A token that the S/R writes brings its text too.
                        replaced += brought(bit.replace(typed_pair.s, typed_pair.r))
                    elif tab_only:
                        replaced.append((bit[0].replace(pair.s, pair.r), bit[1]))
                    else:
                        replaced.append(bit)
                bits = replaced
            chosen = any(bit[1] for bit in bits[1::2])
            and_part = chosen and bool(re.search(r"\bAND\b", blank_replacement))
            out = bits[0]
            for k in range(1, len(bits), 2):
                found, some = bits[k]
                # The parts [PROMPT=words] brings can be a single one of an AND.
                out += main_then_text(
                    found, bits[k + 1], k + 2 == len(bits), some and and_part
                )
            emptied = any(bit[0] == "\x00" for bit in bits[1::2])
            return out, emptied, and_part, across

        for n in range(len(prompts)):
            # A bare [SKIP] segment is a control token, not a prompt: leave it
            # exactly "[SKIP]" so the per-mask skip gate still matches it. Without
            # this, an "append" / LoRA-merge / strip step would turn it into
            # "[SKIP], <append>", defeating the skip and leaking a literal token.
            if re.match(r"^\s*\[SKIP\]\s*$", prompts[n]):
                prompts[n] = "[SKIP]"
                continue
            typed = prompts[n]
            was_and = emptied = False
            # The S/R of the tab only; one that also changed the main prompt
            # has already reached it, or it would replace twice there.
            later = [pair for pair in replacements if not getattr(pair, "main", False)]
            # A box that looks empty (a stray space or newline) is blank too.
            if not prompts[n].strip():
                prompts[n] = blank_replacement
            else:
                prompts[n], emptied, was_and, later = with_main(typed)
                if emptied:
                    # Only there: the weight or group, "(:1.2)" or "[]", and
                    # the comma an empty token leaves behind.
                    prompts[n] = _drop_empty_tokens(prompts[n])

            for pair in later:
                prompts[n] = prompts[n].replace(pair.s, pair.r)
            token_part = emptied or "[PROMPT=" in typed
            if wrote_tokens and "\x00" in prompts[n]:
                token_part = True
                prompts[n] = _drop_empty_tokens(prompts[n])
            # A part the S/R left without text is a blank one, as it is in the
            # parameters saved with the image. Not one that a [PROMPT=words]
            # token left empty.
            if typed.strip() and not token_part and not prompts[n].strip():
                prompts[n] = blank_replacement
                for pair in replacements:
                    if not getattr(pair, "main", False):
                        prompts[n] = prompts[n].replace(pair.s, pair.r)
            # A part the S/R turned into [SKIP] is the control token too.
            if replacements and re.match(r"^\s*\[SKIP\]\s*$", prompts[n]):
                prompts[n] = "[SKIP]"
                continue

            # Apply the always-appended suffix AFTER substitution so the
            # text the user typed there is literal — not subject to
            # [PROMPT]/replacement logic.
            added = [append_clean] if append_clean else []
            if append_clean:
                prompts[n] = append_to_prompt(prompts[n], append_clean, was_and)

            # The main prompt's values for the __name__ wildcards the tab
            # shares with it (see _main_wildcard_picks). Before the LoRA
            # steps: a LoRA the value brings is not merged a second time, and
            # "Strip LoRAs" removes it too.
            if wildcards:
                prompts[n] = _put_wildcard_values(prompts[n], wildcards)
                added = [_put_wildcard_values(text, wildcards) for text in added]

            # LoRA auto-inclusion: append LoRAs from the main prompt that
            # aren't already named in this segment (its own weight wins). The
            # order is preserved and duplicates skipped.
            if extra_loras:
                prompts[n] = _merge_lora_tags(prompts[n], extra_loras)

            # Trigger auto-append: only when the user opted in and the LoRA
            # names follow the `name (trigger):weight` convention. Duplicates
            # against the current prompt body are skipped (case-insensitive).
            if extra_triggers:
                added += _missing_triggers(prompts[n], extra_triggers)
                prompts[n] = _append_lora_triggers(
                    prompts[n], extra_triggers, was_and
                )

            # Strip LoRAs LAST so it wins over ad_use_main_loras when both are
            # set: the detailer pass gets a prompt free of <lora:...> tags, so
            # the main prompt's LoRAs don't bleed onto the detailed region.
            if strip_loras:
                prompts[n] = _strip_lora_tags(prompts[n])
            if "[class=" in prompts[n].lower():
                # For _apply_inline_class_prompts, which has only the prompt.
                known = self.__dict__.setdefault("_ad_added_texts", {})
                if len(known) > 200:
                    known.clear()
                # Also when nothing was added: the same text typed in the
                # prompt box is not the one of an earlier generation.
                text = added[0] if added else ""
                for trigger in added[1:]:
                    parts = was_and or bool(re.search(r"\bAND\b", prompts[n]))
                    text = append_to_prompt(text, trigger, parts) if text else trigger
                known[prompts[n]] = text, was_and
        return prompts

    def _main_prompts(self, p, negative: bool):
        """The main prompts of the job for a blank or [PROMPT] segment. The
        host has applied the selected styles to them and applies them again to
        the detailer pass: the prompt as typed instead, when those styles give
        back exactly the host's text, so the styles are applied once."""
        i = get_i(p)
        all_prompts = p.all_negative_prompts if negative else p.all_prompts
        typed = p.negative_prompt if negative else p.prompt
        try:
            styles = getattr(p, "styles", None) or []
            db = getattr(shared, "prompt_styles", None)
            if isinstance(typed, list) and typed:
                typed = typed[i % len(typed)]
            if styles and db is not None and isinstance(typed, str):
                apply = (
                    db.apply_negative_styles_to_prompt
                    if negative
                    else db.apply_styles_to_prompt
                )
                styled = self.prompt_blank_replacement(all_prompts, i, typed)
                # Without comments too: the WebUI removes them from the
                # styled text, also those of a style and a style's text
                # that lands on the line of a comment of the prompt.
                applied = apply(typed, styles)
                if styled in (applied, _strip_host_comments(applied)):
                    # Forge's styles strip the comments themselves.
                    return [_strip_host_comments(typed)]
                # The WebUI removed the prompt comments after styling: take
                # the text without them (by default the detailer pass runs
                # without the Comments script, so nothing strips them).
                stripped = _strip_host_comments(typed)
                if stripped != typed and apply(stripped, styles) == styled:
                    return [stripped]
                # Another extension changed the main prompt (a wildcard
                # drawn in all_prompts; Dynamic Prompts also leaves the
                # styled text in p.prompt): take the text the styles
                # wrap, found by styling a mark, and only when the styles
                # give back exactly the host's text from it. Anything
                # else is left as it is, never cut.
                mark = "\x00"
                for clean in (str, _strip_host_comments):
                    if mark in styled:
                        break
                    if clean(apply("", styles)) == styled:
                        return [""]
                    wrapped = clean(apply(mark, styles))
                    if wrapped.count(mark) != 1:
                        continue
                    head, tail = wrapped.split(mark)
                    inner = styled[len(head) : len(styled) - len(tail)]
                    if (
                        len(styled) >= len(head) + len(tail)
                        and styled.startswith(head)
                        and styled.endswith(tail)
                        and clean(apply(inner, styles)) == styled
                    ):
                        return [inner]
        except Exception:  # noqa: BLE001
            pass
        return all_prompts

    def _holds_styled_main(self, p, text: str, negative: bool) -> bool:
        """Whether ``text``, a region's prompt, holds the main prompt with the
        selected styles still in it: a style with a wildcard or with
        ``{prompt}`` twice, or a text another extension added after the
        styles, cannot be taken out of it (see get_prompt). The host would
        then apply the styles a second time. False when unsure."""
        try:
            db = shared.prompt_styles
            styles = getattr(p, "styles", None) or []
            field = "negative_prompt" if negative else "prompt"
            main = self.prompt_blank_replacement(
                getattr(p, f"all_{field}s", None) or [], get_i(p), ""
            )
            plain = self._main_prompts(p, negative)
            if not main.strip() or self.prompt_blank_replacement(plain, get_i(p), "") != main:
                return False
            apply = (
                db.apply_negative_styles_to_prompt if negative
                else db.apply_styles_to_prompt
            )
            typed = getattr(p, field, None)
            if apply("", styles) == "" or main == typed == apply(typed, styles):
                return False
            # A script can have written the whole prompt again without the
            # styles: some words of theirs, outside its wildcards and
            # variants, must be there.
            words = [
                word.strip()
                for word in re.split(
                    r"\{[^{}]*\}|__[^_]+(?:_[^_]+)*__|<[^<>]*>|[,\n]",
                    _strip_host_comments(apply("", styles)),
                )
            ]
            words = [word for word in words if re.search(r"\w", word)]
            if words and not any(word in main for word in words):
                return False
            return any(
                form.strip() and form.strip() in text
                for form in (main, _strip_host_comments(main), _strip_lora_tags(main))
            )
        except Exception:  # noqa: BLE001 — the host applies them, as before
            return False

    def get_prompt(
        self,
        p,
        args: ADetailerArgs,
        keep_comments: bool = False,
        reuse_tab: int | None = None,
    ) -> tuple[list[str], list[str]]:
        i = get_i(p)
        # Given the tab's number (the detailer pass gives it), a __name__
        # wildcard the main prompt also holds takes the value drawn there.
        picks: tuple[dict[str, str], dict[str, str]] = ({}, {})
        if reuse_tab is not None:
            picks = _main_wildcard_picks(p, args, reuse_tab)

        # The WebUI's Comments script removes the comments of the main
        # prompts, but by default the detailer pass runs without it: remove
        # them from the tab's own text here, before [SEP] splits it, with the
        # WebUI's own syntax and option. Kept only to record the text as typed.
        def own(text: str) -> str:
            return text if keep_comments else _strip_host_comments(text)

        prompt_sr = p._ad_xyz_prompt_sr if hasattr(p, "_ad_xyz_prompt_sr") else []

        # When ad_use_main_loras is on, the LoRAs in the main positive prompt
        # are auto-included in every ADetailer inpaint pass so the user
        # doesn't have to copy them by hand into ad_prompt.
        loras_source = ""
        if args.ad_use_main_loras:
            main_idx = min(i, len(p.all_prompts) - 1) if p.all_prompts else 0
            loras_source = (
                p.all_prompts[main_idx] if p.all_prompts else (p.prompt or "")
            )

        prompt = self._get_prompt(
            ad_prompt=own(args.ad_prompt),
            all_prompts=self._main_prompts(p, False),
            i=i,
            default=p.prompt,
            replacements=prompt_sr,
            append=own(args.ad_prompt_append),
            include_loras_from=loras_source,
            # Not with "Strip LoRAs", which wins over "Use LoRAs from main
            # prompt": the phrases go with the LoRAs they belong to.
            include_triggers=bool(
                args.ad_use_main_loras
                and args.ad_use_lora_triggers
                and not args.ad_strip_loras
            ),
            strip_loras=args.ad_strip_loras,
            merge_loras=_without_style_loras(_extract_lora_tags(loras_source), p),
            wildcards=picks[0],
        )
        # Triggers only make sense on the positive prompt — leaving the
        # negative pipeline unchanged keeps the negative prompt the exact
        # same shape it would have without this feature.
        negative_prompt = self._get_prompt(
            ad_prompt=own(args.ad_negative_prompt),
            all_prompts=self._main_prompts(p, True),
            i=i,
            default=p.negative_prompt,
            replacements=prompt_sr,
            append=own(args.ad_negative_prompt_append),
            strip_loras=args.ad_strip_loras,
            wildcards=picks[1],
        )

        return prompt, negative_prompt

    def get_seed(self, p) -> tuple[int, int]:
        i = get_i(p)

        if not p.all_seeds:
            seed = p.seed
        elif i < len(p.all_seeds):
            seed = p.all_seeds[i]
        else:
            j = i % len(p.all_seeds)
            seed = p.all_seeds[j]

        if not p.all_subseeds:
            subseed = p.subseed
        elif i < len(p.all_subseeds):
            subseed = p.all_subseeds[i]
        else:
            j = i % len(p.all_subseeds)
            subseed = p.all_subseeds[j]

        return seed, subseed

    def get_width_height(self, p, args: ADetailerArgs) -> tuple[int, int]:
        if args.ad_use_inpaint_width_height:
            width = args.ad_inpaint_width
            height = args.ad_inpaint_height
        elif hasattr(p, "_ad_orig"):
            width = p._ad_orig.width
            height = p._ad_orig.height
        else:
            width = p.width
            height = p.height

        return width, height

    def get_steps(self, p, args: ADetailerArgs) -> int:
        if args.ad_use_steps:
            return args.ad_steps
        if hasattr(p, "_ad_orig"):
            return p._ad_orig.steps
        return p.steps

    def get_cfg_scale(self, p, args: ADetailerArgs) -> float:
        return args.ad_cfg_scale if args.ad_use_cfg_scale else p.cfg_scale

    def get_sampler(self, p, args: ADetailerArgs) -> str:
        if args.ad_use_sampler:
            if args.ad_sampler == "Use same sampler":
                # Skip img2img replaced p.sampler_name with a placeholder.
                if hasattr(p, "_ad_orig"):
                    return p._ad_orig.sampler_name
                return p.sampler_name
            return args.ad_sampler

        if hasattr(p, "_ad_orig"):
            return p._ad_orig.sampler_name
        return p.sampler_name

    def get_scheduler(self, p, args: ADetailerArgs) -> dict[str, str]:
        "webui >= 1.9.0"
        if not args.ad_use_sampler:
            return {"scheduler": getattr(p, "scheduler", "Automatic")}

        if args.ad_scheduler == "Use same scheduler":
            value = getattr(p, "scheduler", "Automatic")
        else:
            value = args.ad_scheduler
        return {"scheduler": value}

    def get_override_settings(self, _p, args: ADetailerArgs) -> dict[str, Any]:
        d = {}

        # Settings > ADetailer "Upscaler for ADetailer's inpaint area". The host enlarges
        # the area a pass inpaints (the crop of "Inpaint only masked", or the
        # whole picture with a larger "Use separate width/height") with its
        # "Upscaler for img2img", and with it also enlarges the result back
        # when the area is bigger than the inpaint size: give the pass the
        # chosen one instead. The host puts its own back at the end of
        # process_images (pause_total_tqdm also drops the default it seeded),
        # so _paste_region_back (no script runner:
        # "Run ADetailer on an image") uses the host's own; a tab with a
        # ControlNet model gets a runner there, so the host's overlay uses the
        # chosen one.
        upscaler = (getattr(opts, "data", None) or {}).get("ad_crop_upscaler")
        if (
            isinstance(upscaler, str)
            and upscaler != AD_CROP_UPSCALER_WEBUI
            and _crop_upscaler_usable(upscaler)
        ):
            d["upscaler_for_img2img"] = upscaler

        if args.ad_use_clip_skip:
            d["CLIP_stop_at_last_layers"] = args.ad_clip_skip

        # Settings > ADetailer "With hires fix, detail with the hires
        # checkpoint": a tab without its own checkpoint details the picture
        # with the model that drew it, and on Forge / Forge Neo with the hires
        # VAE / text encoder choices, as the WebUI gives them to its hires pass.
        hires_modules = None
        if _own_checkpoint(args) is not None:
            d["sd_model_checkpoint"] = args.ad_checkpoint
        else:
            hires = _hires_checkpoint(_p)
            if hires is not None and _setting_frozen("sd_model_checkpoint"):
                # The host would refuse to set it: the main one, as before.
                if "ad_hires_checkpoint" not in _FROZEN_REPORTED:
                    _FROZEN_REPORTED.add("ad_hires_checkpoint")
                    sys.stderr.write(
                        "[-] ADetailer: the WebUI's settings are frozen, so the "
                        "hires fix checkpoint is not used; the main one is.\n"
                    )
            elif hires is not None:
                d["sd_model_checkpoint"] = hires
                hires_modules = _hires_modules(_p)

        if (
            args.ad_use_vae
            and args.ad_vae
            and args.ad_vae != "Use same VAE"
            and not _is_forge_modules()
        ):
            # "None", as in the WebUI's "SD VAE": the VAE inside the checkpoint.
            # A1111 / classic path honours sd_vae here. On Forge / Forge Neo the
            # VAE + text encoders are unified into forge_additional_modules
            # (sd_vae is deprecated there) — handled just below.
            d["sd_vae"] = args.ad_vae

        # Forge / Forge Neo: apply the per-pass VAE + text-encoder swap through the
        # override_settings contract (Forge applies it before the pass and restores
        # it after). This is the SAFE path: unlike a manual model reload it never
        # unloads the base model, so it can't leave the outer generation with an
        # unloaded "FakeInitialModel" checkpoint (root cause of the #3 beta crash).
        # If the running Forge build doesn't reload modules from override_settings
        # it simply no-ops — never a crash. None off Forge / when nothing changes.
        try:
            if hires_modules is None:
                _fmods = _forge_wanted_modules(args)
            else:
                # The tab's own VAE / text encoder swap starts from the hires ones.
                _fmods = _forge_wanted_modules(args, hires_modules)
        except Exception:  # noqa: BLE001 — never break the pass over this
            _fmods = None
        if _fmods is None:
            _fmods = hires_modules
        if _fmods is not None:
            d["forge_additional_modules"] = _fmods
        # With frozen settings the host refuses to set these for the pass and
        # every region failed with an error: the pass keeps the main value
        # instead, and the console says so once.
        for key in [k for k in d if _setting_frozen(k)]:
            del d[key]
            if key not in _FROZEN_REPORTED:
                _FROZEN_REPORTED.add(key)
                sys.stderr.write(
                    f"[-] ADetailer: the WebUI's settings are frozen, so the "
                    f"tab's own {key!a} is not used; the main one is.\n"
                )
        return d

    def get_initial_noise_multiplier(self, _p, args: ADetailerArgs) -> float | None:
        return args.ad_noise_multiplier if args.ad_use_noise_multiplier else None

    @staticmethod
    def _standalone_infotext_p(p):
        """A copy of the p-shell of "Run ADetailer on an image" and folder runs
        with what the WebUI's create_infotext also reads from a generation.
        Without it their previews, step images and masks were saved with no
        parameters and the console said "create_infotext failed" for each.
        save_image also names their files with it ([user], [denoising]). A
        copy, so the detailer pass itself reads the shell as before."""
        from types import SimpleNamespace

        q = SimpleNamespace(**vars(p))
        try:
            made_with, extra = _files_of_a_run(p._ad_pass_overrides())
            vars(q).update(made_with)
            q.extra_generation_params = {**q.extra_generation_params, **extra}
            _own_file_names()
        except Exception:  # noqa: BLE001 — a shell without them
            made_with = {}
        # Forge and Forge Neo just started: the shell got the WebUI's stand-in
        # for a model not loaded yet, and create_infotext reads model fields
        # it lacks. The model loaded since, else a stand-in with those fields.
        if type(getattr(q, "sd_model", None)).__name__ == "FakeInitialModel" or (
            made_with and made_with["sd_model"] is None
        ):
            try:
                live = None if made_with else shared.sd_model
            except Exception:  # noqa: BLE001
                live = None
            if live is None or type(live).__name__ == "FakeInitialModel":
                live = SimpleNamespace(
                    use_distilled_cfg_scale=False,
                    use_shift=False,
                    is_sd1=False,
                    tiling_enabled=False,
                    # Read when Neo's "Epsilon Scaling" is above 1.0.
                    model_config=SimpleNamespace(
                        model_type=SimpleNamespace(name="")
                    ),
                )
            q.sd_model = live
        # The steps, sampler and CFG of the pass, not the base values it had.
        try:
            vars(q).update(p._ad_pass_values())
            # Which the WebUI writes from here. Not in the pass's own dict.
            q.extra_generation_params = {
                **q.extra_generation_params, "Denoising strength": q.denoising_strength
            }
        except Exception:  # noqa: BLE001 — a shell without them
            pass
        defaults = {
            "main_prompt": p.all_prompts[0] if p.all_prompts else "",
            "main_negative_prompt": (
                p.all_negative_prompts[0] if p.all_negative_prompts else ""
            ),
            "is_using_inpainting_conditioning": False,
            "user": None,
            # Read when "Eta noise seed delta" is set (sd_samplers_common
            # is_sampler_using_eta_noise_seed_delta): None means the
            # sampler's own eta.
            "eta": None,
            "sampler": None,
            # Read by the [denoising] file-name token.
            "denoising_strength": None,
            "distilled_cfg_scale": 3.5,  # Forge's default
            "sd_model_name": None,
            "sd_model_hash": None,
            "sd_vae_name": None,
            "sd_vae_hash": None,
        }
        # The loaded checkpoint and VAE, as the WebUI writes them for its own
        # generations. Guarded: unknown on a WebUI that has none of these.
        try:
            info = shared.sd_model.sd_checkpoint_info
            defaults["sd_model_name"] = info.name_for_extra
            defaults["sd_model_hash"] = shared.sd_model.sd_model_hash
        except Exception:  # noqa: BLE001
            pass
        try:
            from modules import sd_vae

            defaults["sd_vae_name"] = sd_vae.get_loaded_vae_name()
            defaults["sd_vae_hash"] = sd_vae.get_loaded_vae_hash()
        except Exception:  # noqa: BLE001
            pass
        for key, value in defaults.items():
            if not hasattr(q, key):
                setattr(q, key, value)
        if not hasattr(q, "get_token_merging_ratio"):

            def get_token_merging_ratio(for_hr=False):  # noqa: ARG001
                # The detailer pass is an img2img pass with no ratio of its
                # own: the Settings' img2img one, else the base one.
                try:
                    return (
                        getattr(opts, "token_merging_ratio_img2img", 0)
                        or getattr(opts, "token_merging_ratio", 0)
                        or 0
                    )
                except Exception:  # noqa: BLE001
                    return 0

            q.get_token_merging_ratio = get_token_merging_ratio
        return q

    @staticmethod
    def infotext(p) -> str:
        try:
            # The current image's parameters, picked like save_image picks the
            # file name's prompt (the host's index is position + iteration *
            # batch size); image 0's were written into every file of a batch.
            i = get_i(p)
            if p.all_prompts:
                i %= len(p.all_prompts)
            if getattr(p, "_ad_standalone", False):
                p = AfterDetailerScript._standalone_infotext_p(p)
            prompts, negatives = p.all_prompts, {}
            if getattr(opts, "save_prompt_comments", False):
                # Forge Neo's Save Raw Comments: the prompts with their
                # comments, as in the final image.
                raw = getattr(p, "_all_prompts_c", None) or []
                raw_neg = getattr(p, "_all_negative_prompts_c", None) or []
                if len(raw) == len(raw_neg) == len(prompts or []) > 0:
                    prompts, negatives = raw, {"all_negative_prompts": raw_neg}
            return create_infotext(
                p, prompts, p.all_seeds, p.all_subseeds, None, 0, i, **negatives
            )
        except Exception as e:  # noqa: BLE001
            # create_infotext's positional signature has drifted across
            # WebUI/fork versions (TypeError), and a minimal p-shell (the
            # standalone preview run) may lack attrs it reads (AttributeError);
            # degrade to no ADetailer infotext rather than aborting the pass.
            # Log once so a genuine regression on the normal path is still
            # diagnosable (this only affects auxiliary preview/step images).
            print(
                f"[-] ADetailer: create_infotext failed ({e}); saving the "
                f"preview/step image without ADetailer infotext.",
                file=sys.stderr,
            )
            return ""

    def read_params_txt(self) -> str:
        params_txt = Path(paths.data_path, PARAMS_TXT)
        if params_txt.exists():
            return params_txt.read_text(encoding="utf-8")
        return ""

    def write_params_txt(self, content: str) -> None:
        params_txt = Path(paths.data_path, PARAMS_TXT)
        if params_txt.exists() and content:
            params_txt.write_text(content, encoding="utf-8")

    @staticmethod
    def script_args_copy(script_args):
        type_: type[list] | type[tuple] = type(script_args)
        result = []
        for arg in script_args:
            try:
                a = copy(arg)
            except Exception:  # noqa: BLE001 — the KeyError of a Gradio 3 file
                a = arg
            result.append(a)
        return type_(result)

    def script_filter(self, p, args: ADetailerArgs):
        script_runner = copy(p.scripts)
        script_args = self.script_args_copy(p.script_args)

        if script_runner is None:
            # Standalone / preview pass (p.scripts is None) — e.g. the
            # Detection-preview "also run ADetailer" path (issue #4) builds a
            # p-shell with no host ScriptRunner. Run the detailer with no
            # alwayson scripts instead of crashing on None.alwayson_scripts.
            return None, script_args

        # The copy would share the host's cache of ordered scripts
        # (callback_map) with the main runner, and the cache compares only
        # their number: give it its own, as _reduced_runner does.
        if isinstance(getattr(script_runner, "callback_map", None), dict):
            script_runner.callback_map = {}

        # Never in the pass: PiD would give back the region's crop, enlarged,
        # as the whole picture. In a new list: this one is the main runner's.
        if any(map(_is_pid, getattr(script_runner, "alwayson_scripts", None) or [])):
            script_runner.alwayson_scripts = [
                s for s in script_runner.alwayson_scripts if not _is_pid(s)
            ]

        # A null in a setting counts as its default: here and below.
        ad_only_selected_scripts = opts.data.get("ad_only_selected_scripts", True)
        if not ad_only_selected_scripts and ad_only_selected_scripts is not None:
            return script_runner, script_args

        ad_script_names_string = opts.data.get("ad_script_names", SCRIPT_DEFAULT)
        if ad_script_names_string is None:
            ad_script_names_string = SCRIPT_DEFAULT
        ad_script_names = ad_script_names_string.split(",") + BUILTIN_SCRIPT.split(",")
        script_names_set = {
            name
            for script_name in ad_script_names
            for name in (script_name, script_name.strip())
        }

        if args.ad_controlnet_model != "None":
            script_names_set.add("controlnet")

        filtered_alwayson = []
        for script_object in script_runner.alwayson_scripts:
            filepath = script_object.filename
            filename = Path(filepath).stem
            if filename in script_names_set or _is_lora_control(script_object):
                filtered_alwayson.append(script_object)

        script_runner.alwayson_scripts = filtered_alwayson
        return script_runner, script_args

    def disable_controlnet_units(
        self, script_args: Sequence[Any], runner: Any = None
    ) -> list[Any]:
        # The places of ControlNet's own arguments: a unit of an API request
        # is a dict there, and may leave "module" out.
        places = set()
        for script in getattr(runner, "alwayson_scripts", None) or []:
            start, end = getattr(script, "args_from", None), getattr(script, "args_to", None)
            if (
                Path(getattr(script, "filename", None) or "").stem == "controlnet"
                and start is not None
                and end is not None
            ):
                places.update(range(start, end))

        new_args = []
        for i, arg in enumerate(script_args):
            if "controlnet" in arg.__class__.__name__.lower():
                new = copy(arg)
                if hasattr(new, "enabled"):
                    new.enabled = False
                if hasattr(new, "input_mode"):
                    new.input_mode = getattr(new.input_mode, "SIMPLE", "simple")
                new_args.append(new)

            elif isinstance(arg, dict) and ("module" in arg or i in places):
                new = copy(arg)
                new["enabled"] = False
                new_args.append(new)

            else:
                new_args.append(arg)

        return new_args

    def get_i2i_p(
        self, p, args: ADetailerArgs, image: Image.Image
    ) -> StableDiffusionProcessingImg2Img:
        seed, subseed = self.get_seed(p)
        width, height = self.get_width_height(p, args)
        # Hires fix keeps p.width/height at the first-pass size, and with Skip
        # img2img the sliders only set the size of a pass that never ran; an
        # earlier tab with a separate size can have enlarged the image too. With
        # the whole picture inpainted the host resizes the image to the canvas,
        # so use the image's own size or it is shrunk (and stretched) to it.
        # Not for "Run ADetailer on an image", whose shell caps the canvas.
        if (
            not args.ad_inpaint_only_masked
            and not args.ad_use_inpaint_width_height
            and not getattr(p, "_ad_standalone", False)
            and image is not None
        ):
            width = max(64, image.width // 8 * 8)
            height = max(64, image.height // 8 * 8)
        steps = self.get_steps(p, args)
        cfg_scale = self.get_cfg_scale(p, args)
        initial_noise_multiplier = self.get_initial_noise_multiplier(p, args)
        sampler_name = self.get_sampler(p, args)
        override_settings = self.get_override_settings(p, args)

        version_args = {}
        if schedulers:
            version_args.update(self.get_scheduler(p, args))

        i2i = StableDiffusionProcessingImg2Img(
            init_images=[image],
            resize_mode=0,
            denoising_strength=args.ad_denoising_strength,
            mask=None,
            mask_blur=args.ad_mask_blur,
            inpainting_fill=args.inpainting_fill(),
            inpaint_full_res=args.ad_inpaint_only_masked,
            inpaint_full_res_padding=args.ad_inpaint_only_masked_padding,
            inpainting_mask_invert=0,
            initial_noise_multiplier=initial_noise_multiplier,
            sd_model=p.sd_model,
            outpath_samples=p.outpath_samples,
            outpath_grids=p.outpath_grids,
            prompt="",  # replace later
            negative_prompt="",
            styles=p.styles,
            seed=seed,
            subseed=subseed,
            subseed_strength=p.subseed_strength,
            seed_resize_from_h=p.seed_resize_from_h,
            seed_resize_from_w=p.seed_resize_from_w,
            sampler_name=sampler_name,
            batch_size=1,
            n_iter=1,
            steps=steps,
            cfg_scale=cfg_scale,
            width=width,
            height=height,
            restore_faces=args.ad_restore_face,
            tiling=p.tiling,
            extra_generation_params=copy_extra_params(p.extra_generation_params),
            do_not_save_samples=True,
            do_not_save_grid=True,
            override_settings=override_settings,
            **version_args,
        )

        # Forge / Forge Neo: keep the user's Distilled CFG Scale / Shift instead
        # of the host's 3.5 default. Other hosts have no such field, and an
        # unknown constructor keyword would fail there, so set the attribute.
        # A separate detailer checkpoint keeps the default: it may be another
        # model family, which reads the field as Flux guidance instead of
        # shift or the other way round. "Run ADetailer on an image" has the
        # field only from the preset of the family of the model that runs.
        if hasattr(p, "distilled_cfg_scale") and (
            "sd_model_checkpoint" not in override_settings
            or getattr(p, "_ad_standalone", False)
        ):
            i2i.distilled_cfg_scale = p.distilled_cfg_scale
        elif (
            hasattr(p, "hr_distilled_cfg")
            and _own_checkpoint(args) is None
            and "sd_model_checkpoint" in override_settings
        ):
            # The hires fix checkpoint (Settings > ADetailer): the values the
            # user gave its hires pass, made for that model. The tab's own CFG
            # scale wins.
            i2i.distilled_cfg_scale = p.hr_distilled_cfg
            hr_cfg = getattr(p, "hr_cfg", None)
            if (
                not args.ad_use_cfg_scale
                and isinstance(hr_cfg, (int, float))
                and not isinstance(hr_cfg, bool)
                and hr_cfg > 0
            ):
                i2i.cfg_scale = hr_cfg

        i2i.cached_c = [None, None]
        i2i.cached_uc = [None, None]
        # Not saved to config.json by the scripts' setup (Forge Neo's Refiner):
        # the settings hold the temporary values of this generation, which
        # would outlive a restart.
        save_again = _replace_settings_save(lambda *_args, **_kwargs: None)
        try:
            i2i.scripts, i2i.script_args = self.script_filter(p, args)
        finally:
            save_again()
        # Assigning script_args runs the scripts' setup, and the host's
        # built-in Sampler script (kept when "Apply only selected scripts" is
        # off) copies the main steps, sampler and scheduler onto the pass:
        # put back the ones ADetailer chose for it.
        i2i.steps = steps
        i2i.sampler_name = sampler_name
        if "scheduler" in version_args:
            i2i.scheduler = version_args["scheduler"]
        i2i._ad_disabled = True
        i2i._ad_inner = True

        if args.ad_controlnet_model != "Passthrough" and controlnet_type != "forge":
            i2i.script_args = self.disable_controlnet_units(i2i.script_args, i2i.scripts)

        if args.ad_controlnet_model not in ["None", "Passthrough"]:
            self.update_controlnet_args(i2i, args)
        elif args.ad_controlnet_model == "None":
            i2i.control_net_enabled = False
            # Forge's own ControlNet does not read that: it would still run
            # there ("Apply only selected scripts" off, or its name in the
            # list) with the main picture's units. Leave the script itself out,
            # in a new list (the runner's one can be the main generation's):
            # its hooks also empty what it keeps for the main pictures of the
            # next batches.
            if controlnet_type == "forge" and hasattr(i2i.scripts, "alwayson_scripts"):
                i2i.scripts.alwayson_scripts = [
                    script
                    for script in i2i.scripts.alwayson_scripts
                    if Path(getattr(script, "filename", None) or "").stem != "controlnet"
                ]

        # "Inpaint only masked" gets the whole picture back only through the
        # host's "Overlay original for inpaint" option: with it off the host
        # returns the bare crop, which then replaced the image. Setting the
        # option for the pass (override_settings) left it on in the settings
        # the WebUI saved meanwhile, and stopped ADetailer with frozen
        # settings: give the pass the host's overlay instead, as the option
        # does. Only a host that has the option (AUTOMATIC1111 1.8 and
        # later, Forge Neo) leaves the overlay out. After ControlNet: on
        # Forge, Forge Neo and reForge its backend gives the pass a new
        # script runner.
        if (
            args.ad_inpaint_only_masked
            and "overlay_inpaint" in getattr(opts, "data_labels", {})
            and not opts.data.get("overlay_inpaint", True)
        ):
            i2i._ad_paste_back = not _keep_host_overlay(i2i.scripts)

        return i2i

    @staticmethod
    def _pattern_folder(base: Path, p, seed, prompt: str, image) -> Path | None:
        """The folder inside `base` where the WebUI's "Directory name pattern"
        saves this image, None when it saves to no sub-folder."""
        if not getattr(opts, "save_to_dirs", False):
            return None
        namegen = images.FilenameGenerator(p, seed, prompt, image, basename="")
        pattern = getattr(opts, "directories_filename_pattern", "") or "[prompt_words]"
        dirname = namegen.apply(pattern).lstrip(" ").rstrip("\\ /")
        return base / dirname if dirname else None

    def save_image(
        self, p, image, *, condition: str, suffix: str, extension: str | None = None
    ) -> None:
        if not opts.data.get(condition, False):
            return
        if getattr(p, "_ad_standalone", False):
            p = self._standalone_infotext_p(p)

        info = self.infotext(p)
        orig = getattr(p, "_ad_orig", None)
        if orig is not None:
            # Skip img2img: the user's [steps] and [sampler] in the names, as in
            # the result's (see postprocess_image_after_composite).
            p = copy(p)
            p.steps, p.sampler_name = orig.steps, orig.sampler_name

        i = get_i(p)
        if p.all_prompts:
            i %= len(p.all_prompts)
            save_prompt = p.all_prompts[i]
        else:
            save_prompt = p.prompt
        seed, _ = self.get_seed(p)

        # Windows' "Copy as path" gives it in quotes.
        ad_save_images_dir = str(opts.data.get("ad_save_images_dir", "") or "")
        ad_save_images_dir = ad_save_images_dir.strip().strip('"').strip()

        if not ad_save_images_dir:
            ad_save_images_dir = p.outpath_samples

        # Route every non-final ADetailer image into the AD_EXTRA_SUBDIR
        # sub-folder, placed INSIDE the same date/pattern folder the final
        # image uses (e.g. <out>/2026-06-03/adetailer-steps/), NOT beside it.
        #
        # images.save_image() applies the `directories_filename_pattern`
        # (the "[date]" sub-dir) to whatever `path` we give it — so if we
        # passed it "<out>/adetailer-steps" it would produce
        # "<out>/adetailer-steps/<date>", the wrong nesting order. Instead we
        # resolve the date folder ourselves first (reusing Forge's own
        # FilenameGenerator + the same pattern, so it matches the final image
        # byte-for-byte), append AD_EXTRA_SUBDIR, and call save_image with
        # save_to_dirs=False so it doesn't add the date folder a second time.
        base_dir = Path(ad_save_images_dir)
        try:
            base_dir = (
                self._pattern_folder(base_dir, p, seed, save_prompt, image) or base_dir
            )
        except Exception as e:  # noqa: BLE001
            # Pattern API changed / unexpected shape: fall back to the
            # flat base dir. Worse layout, but never lose the image.
            print(
                f"[-] ADetailer: couldn't resolve the date sub-dir "
                f"({e}); saving '{AD_EXTRA_SUBDIR}' at the output root.",
                file=sys.stderr,
            )

        save_dir = base_dir / AD_EXTRA_SUBDIR
        try:
            save_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            # Fall back to the parent rather than losing the image if the
            # sub-folder can't be created (permissions, read-only mount, …).
            print(
                f"[-] ADetailer: couldn't create '{save_dir}' ({e}); "
                f"saving to the parent folder instead.",
                file=sys.stderr,
            )
            save_dir = base_dir

        try:
            images.save_image(
                image=image,
                path=str(save_dir),
                basename="",
                seed=seed,
                prompt=save_prompt,
                # A mask is saved as PNG: a lossy format blurs its edges.
                extension=extension or opts.samples_format,
                info=info,
                p=p,
                suffix=suffix,
                # We already resolved the date folder above; don't let
                # save_image append it again (that's what nested it wrong
                # before).
                save_to_dirs=False,
            )
        except Exception as e:  # noqa: BLE001
            # images.save_image builds its OWN FilenameGenerator from the
            # user's samples_filename_pattern; a non-default token reading a
            # p-attr the caller doesn't carry (e.g. the standalone-preview
            # p-shell) would raise here. This is an auxiliary preview/step
            # image, never the final result — skip it rather than abort the
            # whole (possibly successful) ADetailer pass.
            print(
                f"[-] ADetailer: couldn't save the '{suffix}' preview/step "
                f"image ({e}); skipping it and continuing.",
                file=sys.stderr,
            )

    def get_ad_model(self, name: str):
        if not _known_model(name):
            msg = f"[-] ADetailer: Model {name!r} not found. Available models: {list(model_mapping.keys())}"
            raise ValueError(msg)
        return model_mapping[name]

    def sort_bboxes(self, pred: PredictOutput) -> PredictOutput:
        # Settings > ADetailer "More sort orders" wins when it is not "Off";
        # "Off" or a value it does not know keeps "Sort bounding boxes by".
        more = opts.data.get("ad_bbox_sortby_more", BBOX_SORTBY_MORE[0])
        if isinstance(more, str) and more in BBOX_SORTBY_MORE[1:]:
            more_idx = len(BBOX_SORTBY) - 1 + BBOX_SORTBY_MORE.index(more)
            return sort_bboxes(pred, more_idx)
        sortby = opts.data.get("ad_bbox_sortby", BBOX_SORTBY[0])
        sortby_idx = BBOX_SORTBY.index(sortby) if sortby in BBOX_SORTBY else 0
        return sort_bboxes(pred, sortby_idx)

    def pred_preprocessing(self, p, pred: PredictOutput, args: ADetailerArgs):
        # Hand-picked detection numbers (e.g. "1,3,5") first, on the RAW detector
        # order — so the number the user reads on the numbered Detection preview
        # maps to the same detection here. No-op when the field is blank.
        _n_before = len(pred.bboxes)
        pred = filter_by_indices(pred, args.ad_inpaint_indices)
        # Debuggability: a non-blank filter that keeps NOTHING (e.g. the numbers
        # are out of range because this run detected fewer regions than the
        # preview) otherwise looks exactly like "nothing detected". Say so.
        if args.ad_inpaint_indices.strip() and _n_before and not pred.bboxes:
            # Route through sys.stdout, not the rich-shadowed print: the user's
            # value is echoed and could contain "[..]" that rich would treat as
            # markup. ASCII only (ascii(), no dash character), so a console
            # pipe in any legacy code page can print it.
            sys.stdout.write(
                f"[-] ADetailer: 'inpaint indices' "
                f"{args.ad_inpaint_indices!a} matched none of the {_n_before} "
                f"detection(s) this pass - nothing inpainted.\n"
            )
        elif (
            args.ad_inpaint_indices.strip()
            and _n_before
            and parse_indices(args.ad_inpaint_indices, _n_before) is None
        ):
            # A non-blank value with no readable number means "keep all": say
            # so, or it looks as if the filter had been applied. ascii(), not
            # repr(): such a value may be non-Latin text that a console pipe
            # in a legacy code page cannot encode.
            sys.stdout.write(
                f"[-] ADetailer: 'inpaint indices' "
                f"{args.ad_inpaint_indices!a} has no usable number, so every "
                f"detection is inpainted.\n"
            )
        pred = filter_by_ratio(
            pred, low=args.ad_mask_min_ratio, high=args.ad_mask_max_ratio
        )
        # The same region found twice (e.g. one face reported by two
        # overlapping boxes) is inpainted once. After the index filter, so the
        # numbers on the Detection preview still match, and after the area
        # limits: a box they take out must not drop the good one first. Off
        # (0) by default.
        try:
            max_overlap = float(opts.data.get("ad_drop_overlapping_detections", 0) or 0)
        except (TypeError, ValueError):
            max_overlap = 0.0
        _n_kept = len(pred.bboxes)
        pred = filter_overlapping(pred, max_overlap)
        if len(pred.bboxes) < _n_kept:
            sys.stdout.write(
                f"[-] ADetailer: dropped {_n_kept - len(pred.bboxes)} "
                f"overlapping detection(s) of the same region.\n"
            )
        # In the host's Inpaint only the detections in the painted area count,
        # so top k chooses among them (masks as inpainted) and Merge joins the
        # masks after that filter. Not Merge and Invert: its background is what
        # no detection covers, painted or not.
        painted = self.get_painted_area(p)
        in_painted_area = painted is not None
        if (
            in_painted_area
            and args.ad_mask_k
            and args.ad_mask_merge_invert != "Merge and Invert"
        ):
            masks, groups = mask_preprocess(
                pred.masks,
                kernel=args.ad_dilate_erode,
                x_offset=args.ad_x_offset,
                y_offset=args.ad_y_offset,
            )
            keep = self.inpaint_mask_filter(painted, masks)
            for name in ("bboxes", "masks", "confidences", "class_names"):
                values = getattr(pred, name)
                if values:
                    setattr(pred, name, [values[groups[k][0]] for k in keep])
        pred = filter_k_by(pred, k=args.ad_mask_k, by=args.ad_mask_filter_method)
        pred = self.sort_bboxes(pred)
        merge_later = in_painted_area and args.ad_mask_merge_invert == "Merge"
        masks, groups = mask_preprocess(
            pred.masks,
            kernel=args.ad_dilate_erode,
            x_offset=args.ad_x_offset,
            y_offset=args.ad_y_offset,
            merge_invert="None" if merge_later else args.ad_mask_merge_invert,
        )

        if in_painted_area:
            keep = self.inpaint_mask_filter(painted, masks)
            masks = [masks[k] for k in keep]
            groups = [groups[k] for k in keep]
        if merge_later:
            masks, joined = mask_preprocess(masks, merge_invert="Merge")
            groups = [[i for k in g for i in groups[k]] for g in joined]

        # Keep pred (bboxes / confidences / class_names) aligned with the FINAL
        # mask list. Erosion drops all-black masks, Merge collapses them, and the
        # img2img-inpaint intersection filter drops non-overlapping ones — each
        # shifts the count, but fix_p2 (dynamic denoise / resolution scale), auto
        # class-guard and inline [CLASS=] prompts all index pred by the SAME j as
        # masks[j]. No-op in the common case (one singleton group per mask).
        if len(groups) != len(pred.bboxes) or any(len(g) != 1 for g in groups):
            self._reindex_pred(pred, masks, groups)
        return masks

    @staticmethod
    def _reindex_pred(pred, masks, groups) -> None:
        """Rebuild pred's per-detection arrays so index j lines up with masks[j]
        after masks were dropped/merged. A one-source group keeps that detection;
        a merged group (>1 source) becomes a single entry — the UNION bbox, the
        max confidence, and the shared class name ("" when the merged sources
        have different classes, so the region is treated as class-less).
        ``pred.group_classes`` keeps each region's distinct classes, for the
        inline [CLASS=] blocks of a merged region that mixes classes."""

        def _union(boxes):
            return [
                min(b[0] for b in boxes),
                min(b[1] for b in boxes),
                max(b[2] for b in boxes),
                max(b[3] for b in boxes),
            ]

        if pred.confidences:
            pred.confidences = [
                max(pred.confidences[i] for i in g) for g in groups
            ]
        if pred.class_names:
            pred.group_classes = [
                list(dict.fromkeys(pred.class_names[i] for i in g)) for g in groups
            ]
            pred.class_names = [
                pred.class_names[g[0]]
                if len({pred.class_names[i] for i in g}) == 1
                else ""
                for g in groups
            ]
        pred.bboxes = [_union([pred.bboxes[i] for i in g]) for g in groups]
        pred.masks = masks

    @staticmethod
    def i2i_prompts_replace(
        i2i, prompts: list[str], negative_prompts: list[str], j: int
    ) -> None:
        i1 = min(j, len(prompts) - 1)
        i2 = min(j, len(negative_prompts) - 1)
        prompt = prompts[i1]
        negative_prompt = negative_prompts[i2]
        i2i.prompt = prompt
        i2i.negative_prompt = negative_prompt

    @staticmethod
    def compare_prompt(extra_params: dict[str, Any], processed, n: int = 0):
        # sys.stdout, not the rich print: a prompt can hold "[..]" that rich
        # would treat as markup. ascii(), so a console pipe in a legacy code
        # page can print any character of it.
        # A prompt that differs only by the comments the pass took out is not
        # printed: those comments are the user's own notes.
        def changed(typed, used):
            if typed == used:
                return False
            if isinstance(typed, str) and isinstance(used, str):
                return _strip_host_comments(typed).split() != used.split()
            return True

        pt = "ADetailer prompt" + suffix(n)
        if pt in extra_params and changed(extra_params[pt], processed.all_prompts[0]):
            sys.stdout.write(
                f"[-] ADetailer: applied {ordinal(n + 1)} ad_prompt: {processed.all_prompts[0]!a}\n"
            )

        ng = "ADetailer negative prompt" + suffix(n)
        if ng in extra_params and changed(
            extra_params[ng], processed.all_negative_prompts[0]
        ):
            sys.stdout.write(
                f"[-] ADetailer: applied {ordinal(n + 1)} ad_negative_prompt: {processed.all_negative_prompts[0]!a}\n"
            )

    @staticmethod
    def get_i2i_init_image(p, pp: PPImage):
        if is_skip_img2img(p):
            # An API batch can pass one init image per batch position; a
            # single one is repeated by the host.
            i = getattr(p, "batch_index", 0)
            if isinstance(i, int) and 0 <= i < len(p.init_images):
                image = p.init_images[i]
            else:
                image = p.init_images[0]
            # Settings > ADetailer "... keep the transparency of the picture":
            # the init image's alpha channel is kept on p, and
            # postprocess_image_after_composite puts it back on the result.
            # Off: nothing is kept; a picture without transparency: None.
            if (getattr(opts, "data", None) or {}).get(
                "ad_apply_keep_transparency", False
            ):
                # And the init image before and after it is filled, with the
                # colour, for the colours of its see-through pixels.
                p._ad_skip_fill = None
                try:
                    p._ad_skip_alpha = _transparency_of(image)
                    if p._ad_skip_alpha is not None and image.mode != "RGBA":
                        # LA and palette pictures are filled like RGBA ones.
                        image = image.convert("RGBA")
                except Exception:  # noqa: BLE001 — as with the option off
                    p._ad_skip_alpha = None
            # The host fills the transparent parts of the init image with its
            # img2img background colour only in a copy of its own; dropping
            # the alpha channel instead turned them black.
            if getattr(image, "mode", None) == "RGBA":
                try:
                    color = opts.img2img_background_color
                    flat = images.flatten(image, color)
                    if getattr(p, "_ad_skip_alpha", None) is not None:
                        p._ad_skip_fill = (image, flat, color)
                    image = flat
                except Exception:  # noqa: BLE001 — a host without them: as before
                    pass
            return image
        return pp.image

    def run_detailer_on_image(
        self, image, args: ADetailerArgs, save: bool = False, tab: int = 0
    ):
        """Run the ADetailer detect+inpaint pass on a standalone image, with NO
        base generation — powers the Detection-preview "also run ADetailer"
        option (issue #4). Builds a minimal p-shell that get_i2i_p reads its base
        settings from (the actual inpaint still runs on a REAL
        StableDiffusionProcessingImg2Img built by get_i2i_p), runs the detailer,
        and returns (result_image, status_str). Fully guarded — never raises."""
        # Also on the answer of a pass that fails: a folder counts from it
        # the pictures without a saved prompt.
        prompt_note = ""
        _keep_models_whole()
        # The parameters the picture came with: a result that still has them
        # was not given the pass's own, so its status reads no values from them.
        try:
            source_parameters = image.info.get("parameters")
        except Exception:  # noqa: BLE001
            source_parameters = None
        try:
            import random
            from types import SimpleNamespace

            # The standalone UI action owns the host queue lock and begins/ends
            # the job once, including for a whole folder. Never clear its
            # cancellation flags here: a request arriving between files must
            # remain visible to this pass and the folder loop.

            # Settings > ADetailer: the main prompt and negative prompt saved
            # in the picture, read before the transparency is filled (that
            # makes a new picture without them). Off: both stay empty.
            main_prompt, main_negative, prompt_note = "", "", ""
            from_image = False
            if (getattr(opts, "data", None) or {}).get(
                "ad_apply_prompt_from_image", False
            ):
                # On: the result records the main prompts used, also when
                # they are empty (no saved prompt, or it couldn't be read).
                from_image = True
                try:
                    saved = _prompts_saved_in_image(image)
                except Exception as e:  # noqa: BLE001 — as with the option off
                    saved = None
                    prompt_note = (
                        " The prompt saved in the image couldn't be read, so "
                        "the main prompt was empty."
                    )
                    line = (
                        f"[-] ADetailer: couldn't read the prompt saved in the "
                        f"image ({e}); the main prompt is empty.\n"
                    )
                else:
                    if saved is None:
                        prompt_note = (
                            " The image has no saved prompt, so the main "
                            "prompt was empty."
                        )
                        line = (
                            "[-] ADetailer: the image has no saved prompt; "
                            "the main prompt is empty.\n"
                        )
                if saved is not None:
                    main_prompt, main_negative = saved
                elif not getattr(self, "_ad_folder_run", False):
                    # A folder run says it once, at its end, with the count:
                    # not once for every photo, also when it couldn't be read.
                    sys.stderr.write(
                        line.encode("ascii", "backslashreplace").decode("ascii")
                    )

            # Settings > ADetailer: the result gets back the picture's alpha
            # channel; the pass still works on the filled picture. Off, or a
            # picture without transparency: as before.
            alpha = None
            if (getattr(opts, "data", None) or {}).get(
                "ad_apply_keep_transparency", False
            ):
                try:
                    alpha = _transparency_of(image)
                    if alpha is not None and image.mode != "RGBA":
                        # LA and palette pictures are filled like RGBA ones.
                        image = image.convert("RGBA")
                except Exception:  # noqa: BLE001 — as with the option off
                    alpha = None

            # The picture before and after it is filled, and the colour it is
            # filled with: its see-through pixels get their own colours back.
            source = filled = background = None

            def transparency_back(result, plain=False):
                # The result with the picture's transparency, and a note for
                # the answer when it couldn't be put back. `plain`: saved in a
                # file format without transparency, which shows the filled
                # colours under the alpha, as with the option off.
                try:
                    return _with_transparency(
                        result, alpha, source, filled,
                        None if plain else background,
                    ), ""
                except Exception as e:  # noqa: BLE001 — keep the filled result
                    msg = (
                        f"[-] ADetailer: couldn't put the transparency back "
                        f"on the result ({e}).\n"
                    )
                    sys.stderr.write(
                        msg.encode("ascii", "backslashreplace").decode("ascii")
                    )
                    return result, (
                        " The transparency couldn't be put back on the result "
                        "(see console)."
                    )

            # Fill transparency with the img2img background colour, as the
            # host does before img2img (dropping the alpha turned it black).
            if getattr(image, "mode", None) == "RGBA":
                try:
                    color = opts.img2img_background_color
                    flat = images.flatten(image, color)
                    if alpha is not None:
                        source, background = image, color
                    image = flat
                except Exception:  # noqa: BLE001 — a host without them: as before
                    pass
            image = ensure_pil_image(image, "RGB")
            filled = image
            w, h = image.size
            # The detailer inpaints at p.width/p.height whenever the user hasn't
            # set a separate inpaint size (get_width_height's fallback). Feeding
            # the FULL source resolution here makes it VAE-encode the whole image
            # — a large drop (e.g. a 97 MP upscale) asks for tens of GiB and
            # CUDA-OOMs. Cap the working size to a sane max side, keeping aspect,
            # floored to a multiple of 8 (min 64). With "inpaint only masked"
            # (the default) the final image stays full-res; only the per-face
            # regeneration resolution is capped. In the non-default "inpaint
            # whole picture" mode the output itself is produced at this capped
            # size — an accepted tradeoff to avoid OOM on an auxiliary preview.
            # Integer arithmetic, so the longest side of a large picture is
            # exactly 1024: with a float scale, 1288 * (1024 / 1288) is
            # 1023.99..., which became 1016. Up to 1024 the size is unscaled.
            max_side = 1024
            longest = max(w, h, max_side)
            w8 = max(64, (w * max_side // longest // 8) * 8)
            h8 = max(64, (h * max_side // longest // 8) * 8)

            sampler = "Euler a"
            try:
                if all_samplers:
                    sampler = all_samplers[0].name
            except Exception:  # noqa: BLE001
                pass
            # The base values the pass takes when the tab has no "Use separate
            # ..." of its own. A model with img2img values in the WebUI
            # (Forge Neo's preset, classic Forge's UI defaults) gets them,
            # and a Flux model Flux's values anyway (CFG 7 ran it with a real
            # negative pass: burnt and twice as slow, issue #9).
            steps, cfg_scale, scheduler = 28, 7.0, "Automatic"

            def values_of(family) -> dict:
                values = _img2img_preset_values(family)
                try:
                    if values.get("sampler") not in {s.name for s in all_samplers}:
                        values.pop("sampler", None)
                    labels = {getattr(s, "label", None) for s in schedulers}
                    if values.get("scheduler") not in labels:
                        values.pop("scheduler", None)
                except Exception:  # noqa: BLE001
                    values.pop("sampler", None)
                    values.pop("scheduler", None)
                return values

            family = _standalone_family(args)
            preset = values_of(family)
            steps = preset.get("steps", steps)
            cfg_scale = preset.get("cfg_scale", cfg_scale)
            sampler = preset.get("sampler", sampler)
            scheduler = preset.get("scheduler", scheduler)

            # Attribute access (not opts.data.get) so an UNCHANGED output dir
            # still resolves to its effective default (which lives in
            # data_labels, not the saved-config dict) — otherwise the "Save
            # result to outputs" option would land the file in <webui>/outputs
            # instead of the configured img2img folder. The global "Output
            # directory for images" comes first, as for the host's generations.
            outdir = getattr(opts, "outdir_samples", "") or getattr(
                opts, "outdir_img2img_samples", ""
            )
            outgrid = getattr(opts, "outdir_img2img_grids", "") or getattr(
                opts, "outdir_grids", ""
            )

            # Real random seeds, picked like the host does for -1. With -1 only
            # the first region was random: region j gets seed + j, so the
            # others always got the fixed seeds 0, 1, ...
            seed = int(random.randrange(4294967294))
            subseed = int(random.randrange(4294967294))
            # The tab's "ADetailer ..." parameters, as a generation where only
            # this tab (`tab`, 0-based) runs writes them: the pass copies them
            # into its own (get_i2i_p), so pasted back the result restores the
            # tab, not only the img2img pass. The tab ran, so it counts as
            # enabled. Guarded: without them the result keeps the pass's
            # parameters, as before.
            try:
                off = args.copy(update={"ad_model": "None"})
                ad_params = self.extra_params(
                    [*([off] * tab), args.copy(update={"ad_tab_enable": True})]
                )
            except Exception:  # noqa: BLE001
                ad_params = {}
            # A prompt saved with its comments (Forge Neo's Save Raw
            # Comments): the pass runs without the WebUI's Comments script,
            # so take them out here, with its syntax and option. The result
            # gets the saved text back as it was.
            pass_prompt = _strip_host_comments(main_prompt)
            pass_negative = _strip_host_comments(main_negative)
            p = SimpleNamespace(
                sd_model=shared.sd_model,
                prompt=pass_prompt,
                negative_prompt=pass_negative,
                all_prompts=[pass_prompt],
                all_negative_prompts=[pass_negative],
                # For Forge Neo's "Save Raw Comments" (see infotext).
                _all_prompts_c=[main_prompt],
                _all_negative_prompts_c=[main_negative],
                seed=seed,
                subseed=subseed,
                all_seeds=[seed],
                all_subseeds=[subseed],
                subseed_strength=0.0,
                seed_resize_from_h=0,
                seed_resize_from_w=0,
                iteration=0,
                batch_index=0,
                batch_size=1,
                n_iter=1,
                width=w8,
                height=h8,
                steps=steps,
                cfg_scale=cfg_scale,
                sampler_name=sampler,
                scheduler=scheduler,
                styles=[],
                tiling=False,
                restore_faces=False,
                outpath_samples=outdir,
                outpath_grids=outgrid,
                extra_generation_params=ad_params,
                scripts=None,
                script_args=[],
                override_settings={},
                _ad_standalone=True,
            )
            # What the pass runs with, for the parameters and the names of the
            # files of this run (see _standalone_infotext_p).
            p._ad_pass_values = lambda: {
                "steps": self.get_steps(p, args),
                "cfg_scale": self.get_cfg_scale(p, args),
                "sampler_name": self.get_sampler(p, args),
                "denoising_strength": args.ad_denoising_strength,
                **self.get_scheduler(p, args),
            }
            p._ad_pass_overrides = lambda: self.get_override_settings(p, args)
            # The preset's img2img Distilled CFG (Flux) or Shift (the models
            # that use one), as Forge Neo's img2img tab passes it; get_i2i_p
            # passes it on. Without it the host's default stays.
            if "distilled_cfg_scale" in preset:
                p.distilled_cfg_scale = preset["distilled_cfg_scale"]
            if family is None:
                # A model not loaded yet whose file does not tell its family:
                # asked again once the pass has loaded it.
                p._ad_late_values = values_of
            # A folder run warns about a tab's checkpoint of another model
            # family once for the whole folder, not once for every picture:
            # the tabs already warned stay on the script until the folder ends.
            if getattr(self, "_ad_folder_run", False):
                warned = getattr(self, "_ad_folder_family_warned", None)
                if not isinstance(warned, set):
                    warned = set()
                    self._ad_folder_family_warned = warned
                p._ad_family_warned = warned
                # The same for a tab whose detector could not be used.
                noted = getattr(self, "_ad_folder_detector_noted", None)
                if not isinstance(noted, set):
                    noted = set()
                    self._ad_folder_detector_noted = noted
                p._ad_detector_noted = noted
                # And for a LoRA a tab's detailer pass names more than once,
                # or does not apply.
                loras = getattr(self, "_ad_folder_lora_noted", None)
                if not isinstance(loras, set):
                    loras = set()
                    self._ad_folder_lora_noted = loras
                p._ad_repeated_lora_noted = loras

            # NB: PPImage is a typing Protocol (helper.py) and cannot be
            # instantiated — _postprocess_image_inner only ever reads/reassigns
            # pp.image, so a plain namespace is the correct carrier here.
            pp = SimpleNamespace(image=image)
            # The inner pass makes the host rewrite params.txt, which the
            # paste button reads with an empty prompt. Keep the user's last
            # generation there, as postprocess_image does. Guarded so it can
            # never cost the result.
            try:
                params_txt_existed = Path(paths.data_path, PARAMS_TXT).exists()
                params_txt_content = self.read_params_txt()
            except Exception:  # noqa: BLE001
                params_txt_existed, params_txt_content = True, ""
            # Regions that failed with a NaN error or another error, counted
            # by the inner pass, and whether the detector found anything at all.
            self._ad_nan_regions = 0
            self._ad_error_regions = 0
            self._ad_first_region_error = ""
            self._ad_family_note = ""
            self._ad_lora_note = ""
            self._ad_detector_note = ""
            self._ad_detected = False
            try:
                # As in postprocess_image: puts back the tab's override
                # options (Clip skip, VAE) that the host would leave set.
                with pause_total_tqdm():
                    # n=tab: the console lines and the -ad-preview / -ad-step
                    # file names name the tab the run was started from.
                    processed = self._postprocess_image_inner(p, pp, args, n=tab)
            finally:
                try:
                    if params_txt_existed:
                        self.write_params_txt(params_txt_content)
                    else:
                        # There was no last generation to keep: remove the
                        # record the inner pass has just created.
                        Path(paths.data_path, PARAMS_TXT).unlink(missing_ok=True)
                except Exception:  # noqa: BLE001
                    pass
                # Forge / Forge Neo: the main model's family, learnt now that
                # the pass may have loaded it. The calls before the pass can
                # find it not loaded yet, and a run with one region made none
                # after it. Never raises.
                _main_model_family()
            if not processed:
                # The picture handed back unchanged, with its transparency.
                back_note = ""
                if alpha is not None:
                    image, back_note = transparency_back(image)
                # Not state.stopping_generation: see _finish_despite_stop.
                if getattr(state, "interrupted", False) or getattr(
                    state, "skipped", False
                ):
                    return image, (
                        "ℹ️ Cancelled — image unchanged." + prompt_note + back_note
                    )
                if " skipped: its checkpoint " in getattr(self, "_ad_family_note", ""):
                    # The tab was skipped (_unloadable_tab_checkpoint): not
                    # "nothing detected". No image, as for a failed run.
                    return None, (
                        "⚠️ ADetailer did not run." + prompt_note + _family_status_note(self)
                    )
                if getattr(self, "_ad_nan_regions", 0):
                    # Detected, but the inpaint failed: not "nothing detected".
                    # No image, so a folder run counts the file as failed.
                    return None, (
                        "⚠️ ADetailer run failed: NaN error while inpainting."
                        + prompt_note
                        + _family_status_note(self)
                    )
                if getattr(self, "_ad_error_regions", 0):
                    # The same for any other error while inpainting.
                    reason = getattr(self, "_ad_first_region_error", "") or "see console"
                    return None, (
                        f"⚠️ ADetailer run failed: error while inpainting ({reason})."
                        + prompt_note
                        + _family_status_note(self)
                    )
                if getattr(self, "_ad_detector_note", ""):
                    # The detector could not be used at all: not "nothing
                    # detected". No image, so a folder run counts the file
                    # as failed and gives this reason.
                    return None, (
                        f"⚠️ ADetailer run failed: {self._ad_detector_note}"
                        + prompt_note
                    )
                if getattr(self, "_ad_detected", False):
                    # Found, but the detection numbers, the mask filters or
                    # [SKIP] left no region: not "nothing detected".
                    return image, (
                        "ℹ️ Detections found, but the detection numbers, mask "
                        "filters or [SKIP] left none to inpaint — image unchanged."
                    ) + prompt_note + back_note
                return image, (
                    "ℹ️ Nothing detected — image unchanged." + prompt_note + back_note
                )
            # Before the picture's prompts are put back below, which would
            # make a result that still has the picture's parameters look new.
            used_note = _used_values_note(pp.image, source_parameters)
            try:
                text = pp.image.info.get("parameters")
                if isinstance(text, str) and text and text != source_parameters:
                    pp.image.info["parameters"] = _with_network_hashes(
                        text, p.extra_generation_params
                    )
            except Exception:  # noqa: BLE001 — keep the pass's parameters
                pass
            if from_image:
                # The WebUI wrote the region's img2img prompt (the tab's) as
                # the result's main prompt: a next run on the result would
                # take it as the picture's own. Put back the picture's
                # prompts, read above, empty when there were none; the
                # parameters line is kept.
                try:
                    text = pp.image.info.get("parameters")
                    if isinstance(text, str) and text:
                        pp.image.info["parameters"] = _with_prompts_saved_in_image(
                            text, main_prompt, main_negative
                        )
                except Exception:  # noqa: BLE001 — keep the pass's parameters
                    pass
            status = (
                "✅ ADetailer pass complete."
                + used_note
                + prompt_note
                + _family_status_note(self)
                + _lora_status_note(self)
            )
            restored = False
            if alpha is not None:
                # After the parameters above, which the copy keeps.
                try:
                    plain = save and not _host_format_keeps_transparency(
                        opts.samples_format, pp.image.size
                    )
                except Exception:  # noqa: BLE001
                    plain = False
                pp.image, back_note = transparency_back(pp.image, plain)
                status += back_note
                restored = not back_note
            nan = getattr(self, "_ad_nan_regions", 0)
            if nan:
                # Other regions were detailed: say which part was not.
                status += (
                    f" {nan} region(s) failed with a NaN error and were left "
                    "unchanged (see console)."
                )
            failed = getattr(self, "_ad_error_regions", 0)
            if failed:
                status += (
                    f" {failed} region(s) failed with an error and were left "
                    "unchanged (see console)."
                )
            if save:
                # koblue's request (#4): also write the result to the outputs
                # folder, not just Gradio's temp dir. Guarded — a save failure
                # (e.g. a custom filename pattern reading a shell-absent attr)
                # never loses the result, which is still returned to the UI.
                try:
                    # Save into a dedicated folder that sits NEXT TO the txt2img
                    # / img2img output folders. resolve() follows the per-folder
                    # symlinks a launcher like Stability Matrix uses, so the
                    # folder lands in the real images dir (beside Img2Img /
                    # Text2Img), not buried in the raw package output; on a plain
                    # install it lands beside output/img2img-images. A global
                    # "Output directory for images" holds every generation, so
                    # the folder goes inside it.
                    global_out = getattr(opts, "outdir_samples", "")
                    if global_out:
                        parent = Path(global_out)
                    else:
                        base_out = getattr(opts, "outdir_img2img_samples", "") or "output"
                        try:
                            parent = Path(base_out).resolve().parent
                        except Exception:  # noqa: BLE001
                            parent = Path(base_out).parent
                    save_dir = str(parent / AD_APPLY_SUBDIR)
                    # The pass's own parameters, which the host put on the
                    # result: without them a PNG records the text "None". The
                    # host adds them only with "Write infotext to metadata" on;
                    # with it off, "" would write an empty .txt sidecar.
                    info = (getattr(pp.image, "info", None) or {}).get("parameters")
                    if info is None and getattr(opts, "enable_pnginfo", True):
                        info = ""
                    # Named with the completed copy of the shell, as the
                    # previews are ([user] file-name token), and the settings
                    # of the pass that made it ([sampler], [steps], [cfg]...).
                    # The prompt is for a sub-folder pattern such as [prompt].
                    named = self._standalone_infotext_p(p)
                    folder = {}
                    if "[seed" in str(getattr(opts, "directories_filename_pattern", "")):
                        # The seed for the folder only: given to save_image, it
                        # would change the names of the files too.
                        inside = self._pattern_folder(
                            Path(save_dir), named, seed, p.prompt, pp.image
                        )
                        if inside is not None:
                            save_dir, folder = str(inside), {"save_to_dirs": False}
                    images.save_image(
                        pp.image, save_dir, "", prompt=p.prompt,
                        extension=opts.samples_format,
                        p=named, info=info, **folder,
                    )
                    status += f" Saved to the '{AD_APPLY_SUBDIR}' folder."
                    # The WebUI's file format (Settings > Saving images) is
                    # kept: in one without transparency (JPEG) it says so.
                    if restored and not _host_format_keeps_transparency(
                        opts.samples_format, pp.image.size
                    ):
                        fmt = str(opts.samples_format)
                        status += (
                            " The saved file has no transparency: the WebUI "
                            f"writes '{fmt}' files without it."
                        )
                        if not getattr(self, "_ad_folder_run", False):
                            # A folder run says it once, with the count.
                            msg = (
                                "[-] ADetailer: the result was saved without its "
                                f"transparency: the WebUI writes '{fmt}' files "
                                "without it.\n"
                            )
                            sys.stderr.write(
                                msg.encode("ascii", "backslashreplace").decode("ascii")
                            )
                except Exception as e:  # noqa: BLE001
                    print(
                        f"[-] ADetailer: couldn't save the preview result ({e}).",
                        file=sys.stderr,
                    )
                    status += " (couldn't save — see console)"
            return pp.image, status
        except Exception as e:  # noqa: BLE001
            import traceback as _tb

            print(
                "[-] ADetailer: preview ADetailer run failed:\n" + _tb.format_exc(),
                file=sys.stderr,
            )
            return None, f"⚠️ ADetailer run failed: {e}" + prompt_note

    @staticmethod
    def get_each_tab_seed(seed: int, i: int):
        use_same_seed = shared.opts.data.get("ad_same_seed_for_each_tab", False)
        return seed if use_same_seed else seed + i

    @staticmethod
    def inpaint_mask_filter(
        img2img_mask: Image.Image, ad_mask: list[Image.Image]
    ) -> list[int]:
        # Return the INDICES of ad_mask entries that intersect the img2img
        # inpaint mask (not the masks themselves), so the caller can drop the
        # same entries from pred's parallel arrays and stay aligned.
        if ad_mask and img2img_mask.size != ad_mask[0].size:
            img2img_mask = img2img_mask.resize(ad_mask[0].size, resample=Image.LANCZOS)
        return [
            i for i, mask in enumerate(ad_mask) if has_intersection(img2img_mask, mask)
        ]

    def get_painted_area(self, p) -> Image.Image | None:
        """The host's inpaint mask on the picture the detections come from.
        None when there is none, or when "Only masked" did not say which part
        of the picture it cut out."""
        if not is_img2img_inpaint(p):
            return None
        if not is_inpaint_only_masked(p):
            return self.get_image_mask(p)
        # "Only masked": that part holds a margin around the painted area, also
        # with other faces, which the host covers with the original picture.
        cut = getattr(p, "paste_to", None)
        if not cut:
            return None
        mask = self.get_image_mask(p)
        # Forge Neo takes a mask of another size than the picture, and gives
        # the part on the picture.
        picture = (getattr(p, "init_images", None) or [None])[0]
        size = getattr(picture, "size", None) or mask.size
        if mask.size != size:
            mask = mask.resize(size, resample=Image.NEAREST)
        x, y, width, height = cut
        return mask.crop((x, y, x + width, y + height))

    @staticmethod
    def get_image_mask(p) -> Image.Image:
        mask = p.image_mask
        # Binarize first, as the host does: a mask drawn on a transparent
        # layer is in its alpha channel, which the conversion to L drops.
        # Soft inpainting sets p.mask_round = False (WebUI 1.8+, which added
        # the round argument too): the host then keeps a faint alpha.
        if isinstance(mask, Image.Image):
            if getattr(p, "mask_round", True):
                mask = create_binary_mask(mask)
            else:
                mask = create_binary_mask(mask, round=False)
        mask = ensure_pil_image(mask, "L")
        if getattr(p, "inpainting_mask_invert", False):
            mask = ImageChops.invert(mask)
        mask = create_binary_mask(mask)
        if is_inpaint_only_masked(p):
            # The host reads the painted area on the whole mask then, and does
            # not use the Resize mode: "Crop and resize" could cut the area
            # away, and Forge Neo's "Latent upscale" raises an error here.
            return mask

        width, height = p.width, p.height
        if is_skip_img2img(p) and hasattr(p, "init_images") and p.init_images:
            width, height = p.init_images[0].size
        return images.resize_image(p.resize_mode, mask, width, height)

    @staticmethod
    def get_dynamic_denoise_strength(
        denoise_strength: float,
        bbox: Sequence[Any],
        image_size: tuple[int, int],
        args: ADetailerArgs | None = None,
        steps: int | None = None,
    ):
        # Per-tab value wins when set (> 0); 0 falls back to the global
        # Settings value, so users who only set the global option are
        # unaffected and existing behavior is preserved.
        denoise_power = getattr(args, "ad_dynamic_denoise_power", 0) or 0
        if denoise_power == 0:
            denoise_power = opts.data.get("ad_dynamic_denoise_power", 0) or 0
        if denoise_power == 0:
            return denoise_strength

        try:
            modified_strength = dynamic_denoise_strength(
                denoise_power=denoise_power,
                denoise_strength=denoise_strength,
                bbox=bbox,
                image_size=image_size,
            )
        except ZeroDivisionError:
            # A negative power on a region covering the whole image is
            # 0 ** negative: keep the unmodified strength instead of aborting.
            return denoise_strength
        # Not below the smallest step of the slider: with the WebUI's "do
        # exactly the amount of steps the slider specifies" it divides the steps
        # by the strength, and one near zero gave a schedule of millions. Over
        # 1000, the model's own steps, some samplers (DDIM, UniPC) stop.
        least = 0.01
        if steps and getattr(opts, "img2img_fix_steps", False):
            least = max(least, steps / 990)
        modified_strength = max(modified_strength, min(denoise_strength, least))

        print(
            f"[-] ADetailer: dynamic denoising -- {denoise_strength:.2f} -> {modified_strength:.2f}"
        )

        return modified_strength

    @staticmethod
    def get_optimal_crop_image_size(
        inpaint_width: int, inpaint_height: int, bbox: Sequence[Any], p2=None
    ) -> tuple[int, int]:
        calculate_optimal_crop = (
            opts.data.get("ad_match_inpaint_bbox_size") or InpaintBBoxMatchMode.OFF.value
        )

        optimal_resolution: tuple[int, int] | None = None

        # Off
        if calculate_optimal_crop == InpaintBBoxMatchMode.OFF.value:
            return (inpaint_width, inpaint_height)

        # Strict (SDXL only)
        if calculate_optimal_crop == InpaintBBoxMatchMode.STRICT.value:
            if not _pass_is_sdxl(p2):
                msg = "[-] ADetailer: strict inpaint bounding box size matching is only available for SDXL. Use Free mode instead."
                print(msg)
                return (inpaint_width, inpaint_height)

            optimal_resolution = optimal_crop_size.sdxl(
                inpaint_width, inpaint_height, bbox
            )

        # Free
        elif calculate_optimal_crop == InpaintBBoxMatchMode.FREE.value:
            optimal_resolution = optimal_crop_size.free(
                inpaint_width, inpaint_height, bbox
            )

        # 1 megapixel: about 1024 x 1024 with the box's shape, for any model.
        elif calculate_optimal_crop == InpaintBBoxMatchMode.MEGAPIXEL.value:
            optimal_resolution = optimal_crop_size.megapixel(bbox)

        if optimal_resolution is None:
            msg = "[-] ADetailer: unsupported inpaint bounding box match mode. Original inpainting dimensions will be used."
            print(msg)
            return (inpaint_width, inpaint_height)

        # Only use optimal dimensions if they're different enough to current inpaint dimensions.
        if (
            abs(optimal_resolution[0] - inpaint_width) > inpaint_width * 0.1
            or abs(optimal_resolution[1] - inpaint_height) > inpaint_height * 0.1
        ):
            print(
                f"[-] ADetailer: inpaint dimensions optimized -- {inpaint_width}x{inpaint_height} -> {optimal_resolution[0]}x{optimal_resolution[1]}"
            )

        return optimal_resolution

    def _apply_inline_class_prompts(  # noqa: PLR0913, PLR0917
        self,
        p2,
        pred: PredictOutput,
        j: int,
        steps: int,
        inverted: bool = False,
        p=None,
        args: ADetailerArgs | None = None,
        reuse_wildcards: bool = False,
    ) -> str | None:
        """Resolve inline ``[CLASS=name]...[/CLASS]`` blocks in mask ``j``'s
        prompt against the class the detector found on that mask.

        Matching blocks are kept, blocks for other classes are dropped, and text
        outside any block is untouched. Works in both normal and sequential
        modes (the per-mask class comes straight from ``pred.class_names``), and
        is a guarded no-op — never a crash. A prompt with no ``[CLASS=`` tag is
        returned unchanged, so this only affects users who type the tags.
        With ``inverted`` (Merge and Invert) the mask is the background, which
        none of the detected classes describe, so every class block is dropped.
        A merged region (Merge) that mixes classes keeps the blocks of the
        classes it holds, and is skipped only when every one of them is.
        Given the generation ``p`` and the tab's ``args``, a region the blocks
        leave with no text of its own gets the main prompt, as a blank prompt
        does, instead of an empty one. A region its own block leaves with an
        empty prompt gives back that block as typed (for the console note of
        a [PROMPT=words] token that matched nothing); None otherwise.
        With ``reuse_wildcards`` (the detailer pass) that main prompt text
        takes the main prompt's wildcard values too, as the tab's prompt did.
        """
        try:
            cn = getattr(pred, "class_names", None)
            cls = cn[j] if (cn and len(cn) == steps and j < len(cn)) else None
            if inverted:
                # A comma never matches a tag name (tags are split on commas).
                cls = ","
            group = None
            if cls == "":
                gc = getattr(pred, "group_classes", None)
                if gc and len(gc) == steps and j < len(gc):
                    group = gc[j]
                    cls = group
            had_inline = isinstance(p2.prompt, str) and "[class=" in p2.prompt.lower()
            added, added_neg = (
                _strip_host_comments(getattr(args, box, "") or "")
                .strip().lstrip(",").strip()
                for box in ("ad_prompt_append", "ad_negative_prompt_append")
            )
            # As they are in the prompt: with the LoRA trigger words, and the
            # main prompt's values for their wildcards (see _get_prompt).
            in_prompt = getattr(self, "_ad_added_texts", {})
            added, brought = in_prompt.get(p2.prompt, (added, False))
            added_neg, brought_neg = in_prompt.get(p2.negative_prompt, (added_neg, False))
            # The blocks can leave a single part of an AND, with its weight, as
            # a [PROMPT=words] in them can bring one.
            was_and = had_inline and (brought or bool(re.search(r"\bAND\b", p2.prompt)))
            new_pos = _resolve_inline_class_prompt(p2.prompt, cls, added, brought)
            # A [SKIP] token surviving inline resolution — e.g. from a matching
            # `[CLASS=hand] [SKIP] [/CLASS]` block — means "skip this region"
            # even when base text is present. Normalise to a bare [SKIP] so the
            # loop's [SKIP] gate catches it and no literal token leaks into the
            # real SD prompt. Gated on `had_inline` so a normal prompt that just
            # happens to contain [SKIP] mid-text is left exactly as before.
            if had_inline and re.search(r"\[SKIP\]", new_pos, re.IGNORECASE):
                if group is None or all(
                    re.search(
                        r"\[SKIP\]",
                        _resolve_inline_class_prompt(p2.prompt, c),
                        re.IGNORECASE,
                    )
                    for c in group
                ):
                    p2.prompt = "[SKIP]"
                    return
                # A merged region that mixes classes is also another class's
                # region: one class's [SKIP] block does not skip it.
                new_pos = re.sub(r"\[SKIP\]", "", new_pos, flags=re.IGNORECASE)
                new_pos = re.sub(r"\s{2,}", " ", new_pos)
                new_pos = re.sub(r"(,\s*){2,}", ", ", new_pos)
                new_pos = new_pos.strip().strip(",").strip()
            p2.prompt = new_pos
            # The negative supports the same inline blocks, but only touch it when
            # it actually contains a tag — otherwise leave it byte-identical
            # (mirrors the positive's `had_inline` gate). The whitespace/comma tidy
            # below must NOT rewrite everyone's negative on every pass, or old
            # seeds stop reproducing bit-for-bit.
            neg = p2.negative_prompt
            had_inline_neg = isinstance(neg, str) and (
                "[class=" in neg.lower() or "[skip]" in neg.lower()
            )
            if had_inline_neg:
                new_neg = _resolve_inline_class_prompt(neg, cls, added_neg, brought_neg)
                # [SKIP] is a positive-prompt-only control token; a stray one from
                # a negative inline block is meaningless — drop it so it never
                # leaks into negative conditioning.
                new_neg = re.sub(r"\[SKIP\]", "", new_neg, flags=re.IGNORECASE)
                p2.negative_prompt = (
                    re.sub(r"\s{2,}", " ", new_neg).strip().strip(",").strip()
                )
            # "Use LoRAs from main prompt" skipped a LoRA (or trigger phrase)
            # the segment named anywhere, also inside a block this region just
            # dropped: add back the ones its prompt no longer names. A LoRA a
            # kept block names keeps that block's weight.
            if (
                had_inline
                and p is not None
                and args is not None
                and args.ad_use_main_loras
                and not args.ad_strip_loras
            ):
                i = get_i(p)
                main_idx = min(i, len(p.all_prompts) - 1) if p.all_prompts else 0
                extras = _extract_lora_tags(
                    p.all_prompts[main_idx] if p.all_prompts else (p.prompt or "")
                )
                p2.prompt = _merge_lora_tags(p2.prompt, _without_style_loras(extras, p))
                if args.ad_use_lora_triggers:
                    p2.prompt = _append_lora_triggers(
                        p2.prompt, _extract_lora_triggers(extras), was_and
                    )
            # No block matches this region and there is no text outside the
            # blocks (or [PROMPT] sits only in another class's block): decided
            # on the prompt as typed, with an X/Y/Z S/R applied as the pass
            # applies it, before the append text and LoRAs.
            if args is None:
                return
            blank = None
            typed_own = None
            for field, attr, k in (
                ("ad_prompt", "prompt", 0),
                ("ad_negative_prompt", "negative_prompt", 1),
            ):
                raw = _split_sep(_strip_host_comments(getattr(args, field)))
                raw = raw[min(j, len(raw) - 1)]
                # Around the [PROMPT] and [PROMPT=words] tokens, as the pass.
                bits = re.split(r"(\[PROMPT(?:=[^\]]*)?\])", raw)
                for pair in getattr(p, "_ad_xyz_prompt_sr", None) or []:
                    bits[0::2] = [b.replace(pair.s, pair.r) for b in bits[0::2]]
                raw = "".join(bits)
                if "[class=" not in raw.lower():
                    continue
                own = _resolve_inline_class_prompt(raw, cls)
                # The weight at the end of each part of an AND, as the WebUI
                # reads it, is not text (":0.7 AND :0.5").
                left = re.sub(
                    r":\s*[-+]?(?:\d+\.?|\d*\.\d+)\s*(?=\bAND\b|$)", "", own
                )
                # BREAK and AND (in capitals) separate prompts: not text.
                left = re.sub(r"\b(?:BREAK|AND)\b", "", left)
                left = re.sub(r"\[SKIP\]|[\s,]", "", left, flags=re.IGNORECASE)
                # A weight or group whose only content was a dropped block,
                # "(:1.2)" or "()", is not text either.
                left = _drop_empty_tokens(
                    re.sub(r"(?<=[(\[{])(?=[:)\]}])", "\x00", left)
                )
                if left:
                    if k == 0:
                        typed_own = own
                    continue
                if blank is None:
                    fields = {"ad_prompt": "", "ad_negative_prompt": ""}
                    # The append text comes with the main prompt: keep the
                    # blocks of this region's class there too. A [SKIP] still
                    # there is another class's (it would have skipped above).
                    for box in ("ad_prompt_append", "ad_negative_prompt_append"):
                        text = _strip_host_comments(getattr(args, box, "") or "")
                        if "[class=" in text.lower():
                            text = re.sub(r"\[SKIP\]", "", text, flags=re.IGNORECASE)
                            fields[box] = _resolve_inline_class_prompt(text, cls)
                    # -1: the tab's verbose line was already printed.
                    blank = self.get_prompt(
                        p,
                        args.copy(update=fields),
                        False,
                        -1 if reuse_wildcards else None,
                    )
                setattr(p2, attr, blank[k][0])
            if typed_own and not (p2.prompt or "").strip():
                return typed_own
        except Exception:  # noqa: BLE001
            return None
        return None

    def _apply_auto_class_guard(
        self,
        p2,
        args: ADetailerArgs,
        pred: PredictOutput,
        j: int,
        steps: int,
        seq_pass: bool = False,
    ) -> None:
        """Auto class-guard for mask ``j``.

        For the class the detector found on this mask, prepend that class name
        to the positive prompt and append every *other* class of the current
        detector model to the negative prompt, so a correctly-detected region
        is not regenerated as a different class.

        Opt-in via ``ad_class_guard``. In a sequential pass (``seq_pass``), the
        only place ``ad_class_prompts`` are applied, a manual entry for the
        detected class, or for the pass's class id, wins (auto is suppressed
        for that class). Skipped for a
        Merge and Invert mask, which is the background. For
        mediapipe_face_features, whose "face" holds the other parts, the face
        region gets no negatives and "face" is never a part's negative ("iris"
        and "eyes" never negate each other, and "iris" no other part). The
        whole thing degrades to a silent no-op — never a crash — for the
        class-less MediaPipe models and other class-less models, any per-mask
        misalignment, or on any WebUI where the class-name lookup fails
        (universal-WebUI compat).
        """
        if not getattr(args, "ad_class_guard", False):
            return
        if getattr(args, "ad_mask_merge_invert", "None") == "Merge and Invert":
            return
        try:
            names_full = get_model_class_names(str(self.get_ad_model(args.ad_model)))
            if not names_full:
                return
            cn = pred.class_names
            if not cn or len(cn) != steps or j >= len(cn):
                return
            detected = cn[j]
            if seq_pass:
                lines = _parse_class_prompts(
                    _strip_host_comments(args.ad_class_prompts)
                )
                if (
                    _class_prompt_for(lines, detected) is not None
                    # The pass's own class, as the sequential branch looks it
                    # up first: a line written for a class id such as "0".
                    or _class_prompt_for(lines, args.ad_model_classes) is not None
                ):
                    return  # manual per-class prompt wins
            if args.is_mediapipe_features():
                # "face" is the whole face, which holds the other parts: never
                # negate a part in the face region, nor "face" in a part's.
                # The iris lies inside "eyes": neither negates the other, and
                # the opt-in "iris" is never another part's negative.
                names_full = [
                    c for c in names_full
                    if c == detected
                    or (
                        detected != "face"
                        and c not in ("face", "iris")
                        and not (detected == "iris" and c == "eyes")
                    )
                ]

            pos, neg = build_class_guard(
                detected, names_full, getattr(args, "ad_class_guard_weight", 1.0)
            )
            if pos and not _has_token(p2.prompt, detected):
                p2.prompt = f"{pos}, {p2.prompt}" if p2.prompt.strip() else pos
            if neg:
                add = [
                    t for t in neg.split(", ") if not _has_token(p2.negative_prompt, t)
                ]
                if add:
                    joined = ", ".join(add)
                    p2.negative_prompt = (
                        f"{p2.negative_prompt}, {joined}"
                        if p2.negative_prompt.strip()
                        else joined
                    )
        except Exception:
            return

    def fix_p2(  # noqa: PLR0913
        self, p, p2, pp: PPImage, args: ADetailerArgs, pred: PredictOutput, j: int
    ):
        seed, subseed = self.get_seed(p)
        p2.seed = self.get_each_tab_seed(seed, j)
        p2.subseed = self.get_each_tab_seed(subseed, j)
        p2.denoising_strength = self.get_dynamic_denoise_strength(
            p2.denoising_strength, pred.bboxes[j], pp.image.size, args,
            getattr(p2, "steps", None),
        )

        p2.cached_c = [None, None]
        p2.cached_uc = [None, None]

        # Resolution priority:
        #   1. ad_use_inpaint_width_height (fixed) overrides everything.
        #   2. ad_use_resolution_scale: width/height = bbox_size * scale
        #      (rounded down to a multiple of 8 for SD compatibility, floor 64).
        #   3. Otherwise the existing get_optimal_crop_image_size heuristic
        #      runs as before.
        # 2 and 3 only apply with Inpaint only masked: in whole-picture mode the
        # host resizes the whole image to width x height, so keep that size.
        # With Merge and Invert the inpainted region is the inverted mask, not
        # the detections, so size the canvas from the mask. Dynamic denoise
        # above keeps the detection box (a full-frame box would give 0).
        size_bbox = pred.bboxes[j]
        if args.ad_mask_merge_invert == "Merge and Invert":
            _mask = getattr(p2, "image_mask", None)
            _mask_box = _mask.getbbox() if _mask is not None else None
            if _mask_box:
                size_bbox = list(_mask_box)
        if args.ad_use_inpaint_width_height:
            pass  # user-supplied fixed dimensions already on p2.
        elif not args.ad_inpaint_only_masked:
            pass  # whole-picture inpaint: keep the size get_i2i_p set.
        elif args.ad_use_resolution_scale:
            x1, y1, x2, y2 = size_bbox
            scale = float(args.ad_resolution_scale)
            scaled_w = max(64, int(round((x2 - x1) * scale)))
            scaled_h = max(64, int(round((y2 - y1) * scale)))
            # Round down to a multiple of 8 — Stable Diffusion's UNet requires
            # both dimensions to be /8 (and ideally /64). Going /8 here keeps
            # the canvas compatible with every model the user might have.
            p2.width = (scaled_w // 8) * 8 or 64
            p2.height = (scaled_h // 8) * 8 or 64
        else:
            p2.width, p2.height = self.get_optimal_crop_image_size(
                p2.width, p2.height, size_bbox, p2
            )
        # Settings > ADetailer "Max inpaint size": the sizes worked out above
        # (2 and 3) are capped, so a large detection scaled up does not run
        # out of video memory. 0 (the default) = no limit.
        if args.ad_inpaint_only_masked and not args.ad_use_inpaint_width_height:
            p2.width, p2.height = _cap_inpaint_size(
                p2.width, p2.height, _max_inpaint_side()
            )
        # Forge / Forge Neo: every size above, the user's own included, to the
        # multiple the model's VAE needs (16 with Flux.2, Qwen-Image 2.1, ...).
        size = (p2.width, p2.height)
        p2.width, p2.height = _fit_vae_size(*size, _vae_size_multiple(p2))
        # A whole picture redrawn goes back to its size after the pass
        # (_back_from_vae_size). Set for each region: p2 is used again after
        # one that fails.
        shrunk = not args.ad_inpaint_only_masked and size != (p2.width, p2.height)
        p2._ad_full_size = size if shrunk else None

    @rich_traceback
    def before_process(self, p, *args_):  # noqa: ARG002
        # Forge / Forge Neo, the hires button of the gallery: after a tab with
        # its own checkpoint, VAE or text encoder that model is still the one
        # loaded, and the button took it for the main one. Load the main one
        # first, also with ADetailer off now. Once: postprocess_image() calls
        # this again on a copy of p, with the model of the last pass loaded.
        # The next batches of Batch count: _main_for_next_hires_batch().
        if not getattr(p, "txt2img_upscale", False) or getattr(p, "_ad_main_back", False):
            return
        p._ad_main_back = True
        _load_main_for_hires_button(p)

    @rich_traceback
    def process(self, p, *args_):
        # An X/Y/Z cell shares the hashes dict of the cell before it: take out
        # what that cell's detailer passes added, before the WebUI writes this
        # cell's params.txt.
        restore_network_hashes(
            getattr(p, "extra_generation_params", None),
            getattr(self, "_ad_network_hashes", None),
        )
        _drop_distilled_cfg(self, getattr(p, "extra_generation_params", None))
        _keep_models_whole()
        p._ad_file_names = None  # an X/Y/Z cell is a copy of the one before
        if getattr(p, "_ad_disabled", False):
            return
        _note_job_vae()

        # The page's tabs, read again at each picture: in use from now on, so
        # that a field changed while the WebUI works goes to a copy
        # (on_widget_change). Generate marks them; the gallery's button and
        # Shift+Enter do not go through its click.
        if not getattr(p, "is_api", False):
            for arg in args_:
                if isinstance(arg, dict):
                    arg.setdefault("is_api", ())

        # An X/Y/Z "ADetailer model 1st" axis sets the 1st tab's detector for
        # this cell only (get_args merges it), also on a tab left on None:
        # checked as one more tab, so it can switch a cell on, never off.
        # The tabs get_args runs: without the default tab of a short API form.
        tabs = [arg for arg in self._drop_api_default_tab(args_) if isinstance(arg, dict)]
        xyz_tab = [{**tabs[0], **p._ad_xyz}] if tabs and hasattr(p, "_ad_xyz") else []
        # The same for the axes of the 2nd tab on.
        xyz_tab += [
            {**tabs[n], **values}
            for n, values in getattr(p, "_ad_xyz_tabs", {}).items()
            if n < len(tabs)
        ]
        # An "[ADetailer] Enable" axis replaces the checkbox for this cell. False is
        # the skip value: without it the tabs look like a short API form.
        enable = (p._ad_xyz_enable, False, *tabs) if hasattr(p, "_ad_xyz_enable") else args_
        xyz_cell = any(
            hasattr(p, name) for name in ("_ad_xyz", "_ad_xyz_tabs", "_ad_xyz_enable")
        )

        # Bypass before Skip img2img replaces the host's settings with a
        # throwaway 128px / one-step pass. Manual mode must preserve the
        # normal generation, including when Skip img2img remains checked.
        # Read once per job: the img2img Batch tab and Loopback reuse p, and a
        # file that an earlier one left on that pass must still be detailed.
        if not hasattr(p, "_ad_manual_mode"):
            p._ad_manual_mode = opts.data.get("ad_manual_mode", False)
        if p._ad_manual_mode:
            p._ad_disabled = True
            # An X/Y/Z grid cell shares this dict with the earlier cells: drop
            # what they wrote, or this image, which is not detailed, keeps it
            # (Steps, Sampler and Size are written only by Skip img2img).
            for key in [
                k for k in p.extra_generation_params if str(k).startswith("ADetailer ")
            ]:
                del p.extra_generation_params[key]
            if len(args_) >= 2 and args_[1] is True and getattr(p, "init_images", None):
                for key in ("Steps", "Sampler", "Size"):
                    p.extra_generation_params.pop(key, None)
            # Only when ADetailer would have run: switched off, it says nothing.
            if self.is_ad_enabled(*enable, *xyz_tab):
                print("[-] ADetailer: manual mode is ON, skipping auto-run.")
            return

        # Decided for each image: the img2img Batch tab reuses p for every
        # file, so one empty mask must not switch ADetailer off for the rest.
        p._ad_no_mask = False
        if is_img2img_inpaint(p) and is_all_black(self.get_image_mask(p)):
            p._ad_no_mask = True
            msg = (
                "[-] ADetailer: img2img inpainting with no mask -- adetailer disabled."
            )
            print(msg)
            # The Batch tab reuses this dict too: drop the previous file's
            # keys, or this file is saved as detailed although it was not.
            for key in [
                k for k in p.extra_generation_params if str(k).startswith("ADetailer ")
            ]:
                del p.extra_generation_params[key]
            return

        if not self.is_ad_enabled(*enable, *xyz_tab):
            p._ad_disabled = True
            # An API request whose only tab has a wrong value or key: get_args,
            # which says so, is never reached. Not for a tab that is off anyway.
            for n, tab in enumerate(tabs if enable[:1] != (False,) else [], 1):
                if tab.get("ad_model") == "None" or tab.get("ad_tab_enable") is False:
                    continue
                try:
                    ADetailerArgs(**tab)
                except ValueError:
                    msg = f"[-] ADetailer: ValidationError when validating {ordinal(n)} arguments:"
                    print(msg, tab, file=sys.stderr)
            if xyz_cell:
                # The earlier cells, sharing this dict, may have run: drop what
                # they wrote, as in manual mode above.
                for key in [
                    k for k in p.extra_generation_params if str(k).startswith("ADetailer ")
                ]:
                    del p.extra_generation_params[key]
                if len(args_) >= 2 and args_[1] is True and getattr(p, "init_images", None):
                    for key in ("Steps", "Sampler", "Size"):
                        p.extra_generation_params.pop(key, None)
            return

        self.set_skip_img2img(p, *args_)
        if getattr(p, "_ad_disabled", False):
            # case when img2img inpainting with skip img2img
            return

        # Forge / Forge Neo: the main model's family, learnt here too, where
        # the WebUI has just loaded the main model. With a Hires checkpoint
        # the detailer passes find the hires model loaded instead.
        _main_model_family()

        try:
            arg_list = self.get_args(p, *args_)
        except ValueError:
            # The cell's value is wrong for its only tab: it is not detailed.
            # Drop what the earlier cells wrote, as above. Not Steps, Sampler
            # and Size: Skip img2img has just written this cell's.
            if xyz_cell:
                for key in [
                    k for k in p.extra_generation_params if str(k).startswith("ADetailer ")
                ]:
                    del p.extra_generation_params[key]
            raise

        if hasattr(p, "_ad_xyz_prompt_sr"):
            self._record_xyz_prompt_sr(p, arg_list)

        extra_params = self.extra_params(arg_list)
        if getattr(p, "_ad_skip_img2img", False) is True:
            # The key of the Skip img2img checkbox's paste field: without it
            # PNG Info and Send to left the box as it was.
            extra_params["ADetailer skip img2img"] = True
        elif getattr(p, "init_images", None):
            # An img2img picture made without it says so too, or pasting it
            # left a ticked box ticked (txt2img pictures leave the box alone).
            extra_params["ADetailer skip img2img"] = False
        # An X/Y/Z grid cell is a shallow copy of p sharing this dict: drop the
        # earlier cell's keys this cell does not write, or a tab it skips (or a
        # field back at its default) keeps them in its saved images.
        for key in [
            k for k in p.extra_generation_params
            if str(k).startswith("ADetailer ") and k not in extra_params
        ]:
            del p.extra_generation_params[key]
        p.extra_generation_params.update(extra_params)

    def _record_xyz_prompt_sr(self, p, arg_list: list[ADetailerArgs]) -> None:
        """Put in `arg_list` the prompts an X/Y/Z Prompt S/R cell saves."""
        hidden = "\x04"  # a [SEP] a prompt comment hides: kept out of the split

        # Which [SEP] the pass splits on, asked to the host itself: each one
        # marked, the comments removed with the WebUI's own rules and option;
        # a mark the comments took was hidden. Only those are swapped for
        # `hidden`, so the parts below are the pass's own segments.
        def protect(typed: str) -> str:
            pieces = (typed or "").split("[SEP]")
            if len(pieces) == 1 or hidden in typed:
                return typed
            marked = pieces[0] + "".join(
                f"\x02{j}\x03" + piece for j, piece in enumerate(pieces[1:])
            )
            left = _strip_host_comments(marked)
            out = pieces[0]
            for j, piece in enumerate(pieces[1:]):
                out += ("[SEP]" if f"\x02{j}\x03" in left else hidden) + piece
            return out

        # A part is kept with its comments only when, without them, it gives
        # the pass's text (or nothing, as typed, and `blank`, what a blank part
        # pastes back as, is that text); else (an empty [PROMPT=...] that took
        # the line break ending a comment, a text the S/R removed next to one,
        # or the main prompt with the S/R on it) it is saved as the pass used it.
        def checked(
            parts: list[str], used: list[str], typed: str, blank: str
        ) -> list[str]:
            raw = _split_sep(typed or "")
            if not len(parts) == len(used) == len(raw):
                return parts

            def same(part: str, segment: str, own: str) -> bool:
                left = _strip_host_comments(part).split()
                if left == segment.split():
                    return True
                if left or _strip_host_comments(own).strip():
                    return False
                return segment.split() == blank.split()

            return [a if same(a, b, c) else b for a, b, c in zip(parts, used, raw)]

        # What a token brings on its own: "" when it matches nothing.
        def brings(token: str, field: str, bare: ADetailerArgs) -> str:
            alone = {"ad_prompt": "", "ad_negative_prompt": "", field: token}
            found = self.get_prompt(p, bare.copy(update=alone))
            return found[field == "ad_negative_prompt"][0]

        # A part a [PROMPT=words] token left empty would paste back as a
        # blank part (the whole main prompt): save it as typed, the S/R
        # applied around its tokens. So would a region whose [CLASS=...] block,
        # or whose text outside the blocks, was only such a token: there the
        # empty tokens stay as typed, and the others are the text they bring.
        def as_typed(parts: list[str], field: str, bare: ADetailerArgs) -> list[str]:
            raw = _split_sep(getattr(bare, field) or "")
            # First: the S/R's value can write a token too.
            raw = [_sr_around_tokens(text, p._ad_xyz_prompt_sr) for text in raw]
            parts = list(parts)
            for k, part in enumerate(parts):
                if k >= len(raw) or "[PROMPT=" not in raw[k]:
                    continue
                # Empty also when only a prompt comment is left: the pass
                # removes it.
                empty = not _strip_host_comments(part).strip()
                if empty or "[class=" in raw[k].lower():
                    text = raw[k] if empty else _strip_host_comments(raw[k])
                    bits = re.split(r"(\[PROMPT(?:=[^\]]*)?\])", text)
                    if not empty:
                        found = [brings(token, field, bare) for token in bits[1::2]]
                        if all(text.strip() for text in found):
                            continue
                        # The weight of the last part stays last, as in the pass.
                        out = bits[0]
                        for i, new in enumerate(found):
                            token, after = bits[2 * i + 1 : 2 * i + 3]
                            out += main_then_text(
                                new or token, after, i == len(found) - 1,
                                bool(new) and token != "[PROMPT]"
                                and " AND " in brings("[PROMPT]", field, bare),
                            )
                        text = out
                    parts[k] = text
            return parts

        # The text the tab adds goes before the weight of an AND part, and a part
        # that a token brought alone ("red hair:0.5") pastes back without its
        # AND: saved as typed, the token too, when only that gives the pass's
        # prompt back.
        def with_added(
            parts: list[str], field: str, tab: ADetailerArgs, pasted
        ) -> list[str]:
            which = field == "ad_negative_prompt"
            raw = _split_sep(getattr(tab, field) or "")
            if not any("[PROMPT=" in text for text in raw):
                return parts
            parts, used = list(parts), self.get_prompt(p, tab)[which]

            def gives(text: str, k: int) -> bool:
                again = self.get_prompt(pasted, tab.copy(update={field: text}))[which]
                return again[0].split() == used[k].split()

            for k in range(min(len(parts), len(raw), len(used))):
                if "[PROMPT=" in raw[k] and not gives(parts[k], k):
                    typed = _sr_around_tokens(raw[k], p._ad_xyz_prompt_sr)
                    if gives(typed, k):
                        parts[k] = typed
            return parts

        # A part that ends inside a comment still open ends its line before
        # [SEP]: on the same line, pasted back, the comment would hide the
        # [SEP] and the parts after it. The hidden ones go back as [SEP].
        def join(parts: list[str], typed: str) -> str:
            text = ""
            for k, part in enumerate(parts):
                if k:
                    open_end = "\x01" not in _strip_host_comments(parts[k - 1] + "\x01")
                    text += "\n[SEP] " if open_end else " [SEP] "
                text += part
            return text if hidden in (typed or "") else text.replace(hidden, "[SEP]")

        # Record every [SEP] segment, without the append text and the
        # LoRA options the parameters save on their own: pasted back,
        # they would be applied a second time. Every tab: the S/R
        # reaches each tab's prompt in the detailer pass.
        for tab in arg_list:
            positive = protect(tab.ad_prompt)
            negative = protect(tab.ad_negative_prompt)
            bare = tab.copy(
                update={
                    "ad_prompt": positive,
                    "ad_negative_prompt": negative,
                    "ad_prompt_append": "",
                    "ad_negative_prompt_append": "",
                    "ad_use_main_loras": False,
                    "ad_strip_loras": False,
                }
            )
            replaced_positive_prompt, replaced_negative_prompt = self.get_prompt(
                p, bare, keep_comments=True
            )
            used_positive_prompt, used_negative_prompt = self.get_prompt(p, bare)
            pasted = copy(p)  # without the axis
            pasted._ad_xyz_prompt_sr = []
            blank_positive, blank_negative = self.get_prompt(
                pasted, bare.copy(update={"ad_prompt": "", "ad_negative_prompt": ""})
            )
            replaced_positive_prompt = as_typed(
                checked(
                    replaced_positive_prompt, used_positive_prompt, positive,
                    blank_positive[0],
                ),
                "ad_prompt", bare,
            )
            replaced_negative_prompt = as_typed(
                checked(
                    replaced_negative_prompt, used_negative_prompt, negative,
                    blank_negative[0],
                ),
                "ad_negative_prompt", bare,
            )
            whole = tab.copy(
                update={"ad_prompt": positive, "ad_negative_prompt": negative}
            )
            replaced_positive_prompt = with_added(
                replaced_positive_prompt, "ad_prompt", whole, pasted
            )
            replaced_negative_prompt = with_added(
                replaced_negative_prompt, "ad_negative_prompt", whole, pasted
            )
            tab.ad_prompt = join(replaced_positive_prompt, tab.ad_prompt)
            tab.ad_negative_prompt = join(
                replaced_negative_prompt, tab.ad_negative_prompt
            )
            # The sequential passes replace it in the per-class lines too,
            # after the class name, which stays as typed.
            if tab.ad_class_prompts:
                lines = []
                for line in tab.ad_class_prompts.splitlines():
                    name, colon, rest = line.partition(":")
                    if colon:
                        # Around its [PROMPT=words] tokens, as above.
                        bits = re.split(r"(\[PROMPT(?:=[^\]]*)?\])", rest)
                        for pair in p._ad_xyz_prompt_sr:
                            bits[0::2] = [b.replace(pair.s, pair.r) for b in bits[0::2]]
                        rest = "".join(bits)
                    lines.append(name + colon + rest)
                tab.ad_class_prompts = "\n".join(lines)

    @staticmethod
    def _will_run_sequential(args: ADetailerArgs) -> bool:
        """True when the sequential-class branch in `_postprocess_image_inner`
        will engage for these args: sequential ON, a multiclass include
        filter (>1 class), and neither MediaPipe nor exclude/NOT mode nor
        Merge and Invert.

        Kept byte-for-byte in sync with that branch's guard so the outer save
        loop can decide whether step images are saved per-class (inside the
        branch) or per-tab (the normal path) — and avoid saving both.
        """
        if (
            not args.ad_classes_sequential
            or (args.is_mediapipe() and not args.is_mediapipe_features())
            or args.ad_model_classes_exclude
            or getattr(args, "ad_mask_merge_invert", "None") == "Merge and Invert"
        ):
            return False
        return len(parse_csv(args.ad_model_classes)) > 1

    def _postprocess_image_inner(
        self,
        p,
        pp: PPImage,
        args: ADetailerArgs,
        *,
        n: int = 0,
        _seq_label: str | None = None,
    ) -> bool:
        """
        Returns
        -------
            bool

            `True` if image was processed, `False` otherwise.

        Parameters
        ----------
        _seq_label : str | None
            Set by the sequential-class branch to a per-class label like
            ``"1-face"`` (1-based pass index + sanitised class name). When
            present, this call's mask preview is saved with that label in its
            filename, so EACH class pass produces its own preview file and the
            names line up with the per-class step images. ``None`` for normal /
            non-sequential calls, which keep the original per-tab preview
            suffix.
        """
        if state.interrupted or state.skipped:
            return False

        # Sequential class detection: split a multi-class include filter into
        # one detect+inpaint pass per class, in the order the user selected
        # them. Each pass operates on the output of the previous (pp.image is
        # mutated in place by the inner inpaint).
        # Merge and Invert runs as one pass: its inverted region is the
        # background of every selected class, not one class.
        if (
            args.ad_classes_sequential
            and (not args.is_mediapipe() or args.is_mediapipe_features())
            and not args.ad_model_classes_exclude
            and getattr(args, "ad_mask_merge_invert", "None") != "Merge and Invert"
        ):
            classes = parse_csv(args.ad_model_classes)
            if len(classes) > 1:
                # A name the detector does not have (from a preset, pasted
                # parameters or the API) would give a pass with no class
                # filter, repainting every class with that name's prompt.
                # Drop it, as the single-pass filter does; when no name is
                # known, one pass with the whole filter inpaints every class
                # once with the tab prompt, as in single-pass mode. Looked up
                # the same way detection looks them up.
                _names: list[str] = []
                if not args.is_mediapipe():
                    try:
                        with disable_safe_unpickle():
                            _model = str(self.get_ad_model(args.ad_model))
                            _names = get_model_class_names(_model)
                            if _names:
                                classes = [
                                    c for c in classes
                                    if resolve_class_ids(_model, [c])
                                ] or [",".join(classes)]
                    except Exception:  # noqa: BLE001
                        pass
                # Class-specific prompts: each class can have its own
                # positive/negative prompt that overrides the tab's default
                # for that pass only. Format documented in
                # _parse_class_prompts. The comments go first: a "|" inside
                # one would split the line.
                class_prompts = _parse_class_prompts(
                    _strip_host_comments(args.ad_class_prompts)
                )

                # Snapshot pp.image BEFORE any class pass so we can roll
                # back if the user presses Skip / Interrupt mid-sequential.
                # Without this, a half-finished result (some classes
                # applied, others skipped) would leak to the final image —
                # which is exactly what the user wanted to discard by
                # pressing Skip. Uses the stdlib `copy` (already imported
                # at module top) for consistency with the snapshot in the
                # outer postprocess_image.
                initial_image = copy(pp.image)
                # And the LoRA / embedding hashes of the tabs before this one.
                earlier_hashes = copy(getattr(p, "extra_generation_params", None))
                was_skipped = False

                is_processed = False
                for idx, cls in enumerate(classes):
                    # A1111's "stop after the current image" only sets
                    # stopping_generation: the classes left are part of that
                    # image and still run (see _finish_despite_stop).
                    if state.interrupted or state.skipped:
                        was_skipped = True
                        break
                    update: dict[str, Any] = {
                        "ad_model_classes": cls,
                        "ad_classes_sequential": False,
                        # The hand-picked "inpaint indices" number the FULL
                        # multi-class detection shown on the preview; each
                        # sequential pass re-detects a SINGLE class with its own
                        # 1-based order, so those numbers wouldn't map. Drop the
                        # filter here so sequential mode inpaints every detection
                        # of each class (the index filter is a non-sequential
                        # feature).
                        "ad_inpaint_indices": "",
                    }
                    if "," in cls:
                        # The whole filter, no name known: no per-class line
                        # applies to this pass, so none may switch the Auto
                        # class-guard off either, as in single-pass mode.
                        update["ad_class_prompts"] = ""
                    # Apply per-class prompt overrides if any. Empty strings
                    # leave the tab's default intact for that field. The line's
                    # class name matches regardless of case, like the filter.
                    entry = _class_prompt_for(class_prompts, cls)
                    # No names known: the id is never looked up or converted.
                    if (
                        entry is None
                        and _names
                        and cls.isdecimal()
                        and cls not in _names
                        and int(cls) < len(_names)
                    ):
                        # A class id (API, pasted parameters, a preset): its
                        # line is written with the detector's class name.
                        entry = _class_prompt_for(class_prompts, _names[int(cls)])
                    if entry is not None:
                        # So does a half that an X/Y/Z Prompt S/R empties
                        # (around the [PROMPT] tokens, as the pass applies it).
                        for field, text in zip(("ad_prompt", "ad_negative_prompt"), entry):
                            bits = re.split(r"(\[PROMPT(?:=[^\]]*)?\])", text)
                            for pair in getattr(p, "_ad_xyz_prompt_sr", None) or []:
                                bits[0::2] = [b.replace(pair.s, pair.r) for b in bits[0::2]]
                            if "".join(bits).strip():
                                update[field] = text
                    sub_args = args.copy(update=update)
                    # Per-class label shared by this pass's preview AND step
                    # files so their names line up: e.g. preview
                    # "-ad-preview-1-1-face" pairs with step "-ad-step-1-1-face".
                    safe_cls = re.sub(r"[^\w-]", "_", cls) or f"c{idx + 1}"
                    seq_label = f"{idx + 1}-{safe_cls}"
                    # Each class is a full detect+inpaint pass. `_seq_label`
                    # makes the child save THIS class's mask preview (one
                    # preview per pass, not one per tab).
                    cls_processed = self._postprocess_image_inner(
                        p, pp, sub_args, n=n, _seq_label=seq_label
                    )
                    is_processed |= cls_processed
                    # Save the cumulative image AFTER this class pass, so the
                    # user keeps one copy per correction — e.g. face-only,
                    # then face+hands — not just the tab's final result.
                    # Gated by the "Save intermediate steps" toggle. The outer
                    # postprocess_image loop skips its per-tab step save for
                    # sequential tabs (see `_will_run_sequential`), so these
                    # per-class files are the single source of steps and
                    # nothing is duplicated.
                    if cls_processed:
                        self.save_image(
                            p,
                            pp.image,
                            condition="ad_save_intermediate_steps",
                            suffix=f"-ad-step-{n + 1}-{seq_label}",
                        )

                # Late-skip catch: the last class's inpaint loop may have
                # set state.skipped after returning. Treat that the same
                # as breaking mid-loop.
                if was_skipped or state.interrupted or state.skipped:
                    pp.image = initial_image
                    # Nor are the prompts of the classes done so far.
                    drop_resolved_prompts(p, n)
                    # Nor their LoRAs and embeddings: back to the host's own
                    # hashes, then those of the earlier tabs, which are kept.
                    params = getattr(p, "extra_generation_params", None)
                    record = getattr(self, "_ad_network_hashes", None)
                    restore_network_hashes(params, record)
                    self._ad_network_hashes = merge_network_hashes(
                        params, earlier_hashes, record
                    )
                    print(
                        f"[-] ADetailer: sequential class pass on tab "
                        f"{n + 1} was skipped - rolled back to the "
                        f"pre-sequential image."
                    )
                    return False

                return is_processed

        i = get_i(p)

        i2i = self.get_i2i_p(p, args, pp.image)
        # Forge / Forge Neo: a tab whose own checkpoint cannot be loaded with
        # the main model's VAE file its pass would keep is skipped, before
        # anything is detected or loaded. The failed load left the WebUI
        # without a model and the whole generation was lost with it.
        skip_note = _unloadable_tab_checkpoint(
            p, args, n, getattr(i2i, "override_settings", None)
        )
        if skip_note:
            self._ad_family_note = skip_note
            return False
        # The same for one that already failed to load in this generation: the
        # next images do not wait for it, and for the main model, again.
        if _failed_to_load_before(p, n, i2i):
            return False
        # A __name__ wildcard the main prompt also holds takes the value drawn
        # there for this image. Asked for here, on the text the pass will use
        # (comments gone, X/Y/Z S/R applied, every [SEP] part, the append
        # text, the per-class prompts of a sequential pass, before the LoRA
        # options); get_prompt also records the X/Y/Z parameters, which keep
        # the tab's text as typed.
        ad_prompts, ad_negatives = self.get_prompt(p, args, False, n)
        # For the "ADetailer resolved prompt" parameters: the same texts
        # without those values, asked for only when the tab took some. A part
        # that differs had a wildcard ADetailer itself resolved.
        plain_prompts, plain_negatives = ad_prompts, ad_negatives
        try:
            if any(_main_wildcard_picks(p, args, -1)):
                plain_prompts, plain_negatives = self.get_prompt(p, args)
        except Exception:  # noqa: BLE001 -- unsure: no part counts as resolved
            pass
        # One entry per region, in order: its prompts and whether a wildcard
        # or variant in them was resolved (see keep_resolved_prompts).
        resolved_regions: list[list] = []
        # The LoRA / embedding hashes of the regions, for the image only if
        # the pass is kept.
        region_hashes: dict[str, Any] = {}
        # What a script of the pass can draw in them: Dynamic Prompts' variant
        # and wildcard marks, and its own ones of Settings > Dynamic Prompts.
        draw_marks = list(_DYNAMIC_PROMPTS_MARKS[:2])
        try:
            for key in ("dp_parser_variant_start", "dp_parser_wildcard_wrap"):
                mark = opts.data.get(key)
                if isinstance(mark, str) and mark.strip():
                    draw_marks.append(mark.strip())
        except Exception:  # noqa: BLE001 -- the usual marks
            pass

        def took_main_value(plain: list[str], own: list[str], j: int) -> bool:
            # Region j's [SEP] part, as i2i_prompts_replace picks it.
            try:
                return (
                    plain is not own
                    and plain[min(j, len(plain) - 1)] != own[min(j, len(own) - 1)]
                )
            except Exception:  # noqa: BLE001
                return False
        # A [PROMPT=words] token that left the whole prompt empty: said
        # once per tab and generation, also without the verbose log.
        # The same for a region its own [CLASS=...] block leaves empty, below.
        def say_empty(note: str) -> None:
            if note:
                noted = getattr(p, "_ad_empty_prompt_noted", None)
                if not isinstance(noted, set):
                    noted = set()
                    p._ad_empty_prompt_noted = noted
                if n not in noted:
                    noted.add(n)
                    # sys.stdout, not the rich print: a token can hold a
                    # "[" that rich would read as markup.
                    sys.stdout.write(note + "\n")

        typed_prompt = _sr_around_tokens(
            getattr(args, "ad_prompt", "") or "", getattr(p, "_ad_xyz_prompt_sr", None) or []
        )
        say_empty(_empty_prompt_note(typed_prompt, ad_prompts, n))

        is_mediapipe = args.is_mediapipe()

        _v = _ad_verbose()
        _t_pass = time.perf_counter()
        _verbose_pass_header(args, n, i)
        _t_det = time.perf_counter()

        if is_mediapipe:
            pred = mediapipe_predict(
                args.ad_model,
                pp.image,
                args.ad_confidence,
                classes=args.ad_model_classes,
                exclude_classes=(
                    args.ad_model_classes_excluded
                    if args.ad_model_classes_exclude
                    else ""
                ),
            )

        else:
            ad_model = self.get_ad_model(args.ad_model)
            with disable_safe_unpickle():
                pred = ultralytics_predict(
                    ad_model,
                    image=pp.image,
                    confidence=args.ad_confidence,
                    device=self.ultralytics_device,
                    classes=args.ad_model_classes,
                    exclude_classes=(
                        args.ad_model_classes_excluded
                        if args.ad_model_classes_exclude
                        else ""
                    ),
                    use_bbox_mask=args.ad_use_bbox_mask,
                    imgsz=args.ad_detection_resolution,
                    # The detector stays loaded until the WebUI job ends.
                    keep_loaded=True,
                )

        _det_ms = (time.perf_counter() - _t_det) * 1000

        if pred.preview is None:
            _verbose_detection(pred, [], _det_ms)
            note = getattr(pred, "note", "")
            if note:
                # The detector could not be used at all (for example a model
                # that is not a detection model): not "nothing detected".
                # Said once per tab and generation; the answer of "Run
                # ADetailer on an image" repeats it.
                self._ad_detector_note = note
                noted = getattr(p, "_ad_detector_noted", None)
                if not isinstance(noted, set):
                    noted = set()
                    p._ad_detector_noted = noted
                if n not in noted:
                    noted.add(n)
                    line = f"[-] ADetailer: tab {n + 1} inpaints nothing: {note}\n"
                    sys.stderr.write(
                        line.encode("ascii", "backslashreplace").decode("ascii")
                    )
                return False
            print(
                f"[-] ADetailer: nothing detected on image {i + 1} with {ordinal(n + 1)} settings."
            )
            return False

        self._ad_detected = True
        masks = self.pred_preprocessing(p, pred, args)
        _verbose_detection(pred, masks, _det_ms)
        # The picture with the detection boxes goes to the WebUI's live
        # preview (and the progress API), unless Settings > ADetailer "Hide
        # detection boxes from the live preview" is on: then the preview keeps
        # its last picture until the inpainting steps replace it.
        try:
            hide_boxes = bool(opts.data.get("ad_hide_live_preview_boxes", False))
        except Exception:  # noqa: BLE001
            hide_boxes = False
        if not hide_boxes:
            shared.state.assign_current_image(pred.preview)

        # Save the mask preview. In a sequential-class run each pass saves
        # its OWN preview (labelled by class via `_seq_label`) so the user
        # gets one preview per correction — matching the per-class step
        # images. Non-sequential calls use a CARDINAL per-tab suffix so the
        # preview file PAIRS with its step file: `-ad-preview-N` lines up with
        # `-ad-step-N` (previously the ordinal `suffix()` gave `-ad-preview-2nd`
        # against `-ad-step-2`, which didn't match). Everything lands in the
        # adetailer-steps/ sub-folder, so per-class previews no longer clutter
        # the main gallery folder.
        if _seq_label is not None:
            preview_suffix = f"-ad-preview-{n + 1}-{_seq_label}"
        else:
            preview_suffix = f"-ad-preview-{n + 1}"
        self.save_image(
            p,
            pred.preview,
            condition="ad_save_previews",
            suffix=preview_suffix,
        )
        # Settings > ADetailer "Show detection previews in the results
        # gallery": keep this preview, with the parameters of its image, for
        # postprocess(), which adds it after the generated images. Not for an
        # API request (no extra images in the response) or a standalone run
        # (Detection preview, Run ADetailer on an image: their own output),
        # nor with a script of the Script menu (SD upscale, Prompt matrix...):
        # it reads processed.images by position. The host's ScriptRunner.run
        # takes script_args[0] as the chosen script, 0 or None = None.
        try:
            chosen = (getattr(p, "script_args", None) or [0])[0]
            to_gallery = (
                bool(opts.data.get("ad_gallery_previews", False))
                and not getattr(p, "is_api", False)
                and not getattr(p, "_ad_standalone", False)
                and int(0 if chosen is None else chosen) == 0
            )
        except Exception:  # noqa: BLE001
            to_gallery = False
        if to_gallery:
            gallery_previews = getattr(p, "_ad_gallery_previews", None)
            if not isinstance(gallery_previews, list):
                gallery_previews = []
                p._ad_gallery_previews = gallery_previews
            if len(gallery_previews) < _GALLERY_PREVIEWS_MAX:
                gallery_previews.append((pred.preview, self.infotext(p)))
            elif not getattr(p, "_ad_gallery_previews_full", False):
                # Once per generation; the others are not kept in memory.
                p._ad_gallery_previews_full = True
                print(
                    f"[-] ADetailer: the results gallery shows the first "
                    f"{_GALLERY_PREVIEWS_MAX} detection previews of this "
                    f"generation; turn on 'Save mask previews' to save them all."
                )

        steps = len(masks)
        processed = None
        # A standalone job starts at the host's "not counted yet" value (-1).
        state.job_count = max(state.job_count, 0) + steps

        if is_mediapipe:
            print(f"mediapipe: {steps} detected.")

        _regions: list = []
        _inpaint_ms = 0.0
        region_errors = 0
        # Settings → ADetailer → "Detailed region opacity": 100 (the default,
        # also when it cannot be read) keeps each region as inpainted.
        try:
            region_opacity = int(round(float(opts.data.get("ad_region_opacity", 100))))
        except Exception:  # noqa: BLE001
            region_opacity = 100
        region_opacity = min(max(region_opacity, 0), 100)
        # process_images(p2) gives the WebUI's prompt hijack a new dict with
        # only this pass's "TI hashes"; the next batch of a same-prompt
        # generation reuses its cached conds and copies that dict into the
        # main parameters. Put the main pass's dict back after each region
        # (AUTOMATIC1111, reForge; nothing to do where there is none).
        _hijack = getattr(sys.modules.get("modules.sd_hijack"), "model_hijack", None)
        _hijack_params = getattr(_hijack, "extra_generation_params", None)
        # Forge and Forge Neo keep that dict, with "TI" and "Emphasis", on the model.
        _model = getattr(shared, "sd_model", None)
        _model_params = getattr(_model, "extra_generation_params", None)
        p2 = copy(i2i)
        for j in range(steps):
            # The host resets Skip when process_images starts another batch
            # (one made while it starts: see _finish_despite_stop).
            # Stop before that happens so the outer sequential pass can still
            # observe cancellation and roll back, and a folder run can stop.
            if state.interrupted or state.skipped:
                # `processed` may still hold the half-denoised output of the
                # mask that was just cancelled. Discard the pass, exactly as the
                # host-returned-no-images path below does, so it never reaches
                # the final image or a standalone/folder save.
                processed = None
                break
            p2.image_mask = masks[j]
            p2.init_images[0] = ensure_pil_image(p2.init_images[0], "RGB")
            # Whole-picture inpaint returns the previous region at the canvas
            # size: keep the mask on the same grid as the image it goes with
            # (Forge Neo asserts a uniform scale in steps of 0.25 between them).
            if p2.image_mask.size != p2.init_images[0].size:
                p2.image_mask = p2.image_mask.resize(
                    p2.init_images[0].size, resample=Image.LANCZOS
                )
            self.i2i_prompts_replace(p2, ad_prompts, ad_negatives, j)

            # Resolve inline [CLASS=name]…[/CLASS] blocks against this mask's
            # detected class BEFORE the [SKIP] check, so `[CLASS=hand] [SKIP]
            # [/CLASS]` skips only hand regions.
            own_block = self._apply_inline_class_prompts(
                p2,
                pred,
                j,
                steps,
                getattr(args, "ad_mask_merge_invert", "None") == "Merge and Invert",
                p,
                args,
                True,
            )
            if isinstance(own_block, str):
                say_empty(_empty_prompt_note(own_block, [""], n))

            if re.match(r"^\s*\[SKIP\]\s*$", p2.prompt):
                if _v:
                    _regions.append({"j": j, "skipped": True})
                # Keeps its place among the regions' resolved prompts.
                resolved_regions.append(
                    ["[SKIP]", getattr(p2, "negative_prompt", ""), False, False]
                )
                continue

            # A blur too wide for a small region leaves nothing of its mask to
            # redraw, and when it turns black, with "Inpaint only masked", the
            # host redraws the whole picture at the inpaint size. Give that
            # region a smaller one. From i2i: p2 is used again for the next.
            region_blur = getattr(i2i, "mask_blur", None)
            if region_blur is not None:
                visible_blur = visible_mask_blur(
                    p2.image_mask, region_blur, _soft_inpaints(p2)
                )
                if visible_blur is None:
                    print(
                        f"[-] ADetailer: tab {n + 1}, region {j + 1} not "
                        "inpainted: its mask is empty."
                    )
                    resolved_regions.append(
                        [p2.prompt, getattr(p2, "negative_prompt", ""), False, False]
                    )
                    continue
                if visible_blur != region_blur:
                    print(
                        f"[-] ADetailer: tab {n + 1}, region {j + 1}: mask blur "
                        f"{region_blur} hides a region this small, "
                        f"{visible_blur} used for it."
                    )
                p2.mask_blur = region_blur = visible_blur

            self._apply_auto_class_guard(
                p2, args, pred, j, steps, _seq_label is not None
            )

            self.fix_p2(p, p2, pp, args, pred, j)

            # The host adds the selected styles after Strip LoRAs, a style's
            # <lora:...> included, and by default the pass runs without the
            # Comments script, which would remove a comment written in a
            # style: apply them here instead, where the host would, and strip
            # those too. From i2i: p2 is reused after a NaN.
            ad_styles = getattr(i2i, "styles", None) or []
            if ad_styles:
                p2.styles = ad_styles
                try:
                    db = shared.prompt_styles
                    strip_loras = getattr(args, "ad_strip_loras", False)
                    commented = any(
                        _strip_host_comments(text) != text
                        for text in (
                            db.apply_styles_to_prompt("", ad_styles),
                            db.apply_negative_styles_to_prompt("", ad_styles),
                        )
                    )
                    # The main prompt this region took can still hold the
                    # styles, when get_prompt() could not take them out.
                    done = self._holds_styled_main(p, p2.prompt, False)
                    done_neg = self._holds_styled_main(p, p2.negative_prompt, True)
                    if strip_loras or commented or done or done_neg:
                        styled = (
                            p2.prompt if done
                            else db.apply_styles_to_prompt(p2.prompt, ad_styles)
                        )
                        styled_neg = (
                            p2.negative_prompt if done_neg
                            else db.apply_negative_styles_to_prompt(
                                p2.negative_prompt, ad_styles
                            )
                        )
                        if commented:
                            styled = _strip_host_comments(styled)
                            styled_neg = _strip_host_comments(styled_neg)
                        if strip_loras:
                            styled = _strip_lora_tags(styled)
                            styled_neg = _strip_lora_tags(styled_neg)
                        p2.prompt = styled
                        p2.negative_prompt = styled_neg
                        p2.styles = []
                except Exception:  # noqa: BLE001 — the host applies them, as before
                    pass

            # The same LoRA more than once in this region's final prompt (the
            # tab's own tag next to the one [PROMPT], a blank prompt, the
            # append text or a style brings): the host would load it once per
            # tag. Said once per generation, tab and LoRA; nothing is changed.
            _repeated_lora_note(p, p2, n, getattr(i2i, "scripts", None))

            # "Save inpaint masks": the mask this region is inpainted with, after
            # every mask setting, kept here and saved once the region is
            # inpainted (a region that fails or is cancelled saves none).
            region_mask = None
            try:
                if opts.data.get("ad_save_inpaint_masks", False):
                    region_mask = p2.image_mask.convert("L")
            except Exception:  # noqa: BLE001 — no mask file, the pass goes on
                region_mask = None

            if _v:
                _reg = {
                    "j": j,
                    "pos": p2.prompt,
                    "neg": p2.negative_prompt,
                    "denoise": getattr(p2, "denoising_strength", None),
                    "w": getattr(p2, "width", "?"),
                    "h": getattr(p2, "height", "?"),
                }
                _t_inp = time.perf_counter()

            # The picture before this region, for "Match the colors of each
            # inpainted region" (not when the host's own color correction is
            # on: it already matched the region).
            region_before = None
            try:
                if opts.data.get("ad_match_region_colors", False) and not opts.data.get(
                    "img2img_color_correction", False
                ):
                    region_before = (p2.init_images[0], p2.image_mask)
            except Exception:  # noqa: BLE001 — no color match, the pass goes on
                region_before = None
            # The picture before this region, for "Detailed region opacity".
            region_start = p2.init_images[0] if region_opacity < 100 else None

            # With no wildcard or variant in this region's final prompts
            # (nothing changes them from here to process_images), the region
            # runs without the Dynamic Prompts script, whose Magic Prompt
            # rewrote it. From i2i: p2 is reused after a NaN.
            pass_scripts = getattr(i2i, "scripts", None)
            if pass_scripts is not None:
                p2.scripts = _without_dynamic_prompts(pass_scripts, p2)
                if _v and p2.scripts is not pass_scripts:
                    _vprint(
                        f"[-] ADetailer: tab {n + 1}, region {j + 1}: Dynamic "
                        "Prompts not run, no wildcard or variant in the prompts."
                    )

            # The region's prompts as the host is handed them, with the
            # styles it will add: what the host used is compared with them
            # below. A region that fails keeps these, and its place.
            region_prompts = [
                p2.prompt,
                getattr(p2, "negative_prompt", ""),
                took_main_value(plain_prompts, ad_prompts, j),
                took_main_value(plain_negatives, ad_negatives, j),
            ]
            region_styles = list(getattr(p2, "styles", None) or [])
            resolved_regions.append(region_prompts)

            # Forge / Forge Neo: the main model's family, learnt while it is
            # still the model loaded (see _warn_other_family_modules).
            _main_model_family()
            # And the model the pass starts with, for _unapplied_lora_note.
            pass_model = _pass_model()
            anima_reference = _anima_reference_off(p2)
            # "Save init images when using img2img": the pass's are the
            # half-done picture, one for each region, also in txt2img.
            init_images = _option_off("save_init_img")
            references = _save_references(p)
            waiting = getattr(pass_model, "ini_latent", None)
            if not getattr(p, "_ad_model_changed", False):
                _save_stitched_references(p, pass_model)
            # Read by before_process_batch(); here for a pass outside a job
            # or a WebUI that never calls it.
            if not getattr(p, "_ad_main_distilled", None):
                p._ad_main_distilled = _distilled_cfg_uses(pass_model)
            # For before_process_batch().
            p._ad_pass_ran = True
            stitched_undo = _stitched_references_in_pass(p, p2)
            _lora_control_in_pass(p2)
            late_undo = _late_model_values(p, i2i, p2, args)
            stop_again = _finish_despite_stop(p2)
            # Forge Neo ends a pass cancelled before its first step with the
            # last latent of the job: not that of the main image, whose size
            # may not fit (see the cancel below). Back after the pass when it
            # left none, for the next main image cancelled as early.
            last_latent = getattr(state, "current_latent", None)
            if last_latent is not None:
                state.current_latent = None
            halfway = False
            hook = _controlnet_hook(p2)
            try:
                try:
                    processed = process_images(p2)
                finally:
                    if stop_again is not None:
                        stop_again()
                    if late_undo is not None:
                        late_undo()
                    if stitched_undo is not None:
                        stitched_undo()
                    for put_back in (init_images, anima_reference):
                        if put_back is not None:
                            put_back()
                    _restore_references(references)
                    if last_latent is not None and state.current_latent is None:
                        state.current_latent = last_latent
                    _drop_waiting_crop(waiting)
                    if _pass_model() is not pass_model:
                        p._ad_model_changed = True
                        if getattr(p, "_ad_standalone", False):
                            _forget_stitched_references()
                    _keep_distilled_cfg(self, p)
            except NansException as e:
                _drop_controlnet_hook(hook)
                msg = f"[-] ADetailer: 'NansException' occurred with {ordinal(n + 1)} settings.\n{e}"
                print(msg, file=sys.stderr)
                self._ad_nan_regions = getattr(self, "_ad_nan_regions", 0) + 1
                # p2 is reused for the next region: undo what fix_p2 derived
                # from its own previous values, or they would be applied twice,
                # and the host's colour correction of the failed region, which
                # its init() would otherwise keep for the next one.
                p2.denoising_strength = i2i.denoising_strength
                p2.width, p2.height = i2i.width, i2i.height
                p2.color_corrections = None
                continue
            except Exception as e:
                # Forge Neo returns no latent when a cancel lands before the
                # first sampling step and then fails on it. The user cancelled,
                # so discard the pass instead of reporting a failure.
                halfway = _load_stopped_halfway(e)
                _drop_controlnet_hook(hook)
                if not (state.interrupted or state.skipped):
                    model_lost = halfway or _model_lost()
                    # Any other error (out of memory, a model that fails to load, ...)
                    # fails this region only: it is left unchanged and the
                    # next regions and tabs still run, keeping the regions
                    # already detailed (as in the otacoo/ADetailer-Classic
                    # fork, commit a876156). The full traceback once per
                    # pass, then one short line per region.
                    self._ad_error_regions = getattr(self, "_ad_error_regions", 0) + 1
                    if not region_errors:
                        try:
                            from modules import errors as _errors

                            _errors.display(e, f"ADetailer tab {n + 1}, region {j + 1}")
                        except Exception:  # noqa: BLE001 — no host helper
                            import traceback as _tb

                            _tb.print_exception(type(e), e, e.__traceback__)
                    region_errors += 1
                    # One line: an error text from torch or CUDA often has several.
                    detail = (str(e).strip().splitlines() or [""])[0]
                    detail = detail.encode("ascii", "replace").decode("ascii")[:160]
                    if not getattr(self, "_ad_first_region_error", ""):
                        self._ad_first_region_error = f"{type(e).__name__}: {detail}"
                    sys.stderr.write(
                        f"[-] ADetailer: region {j + 1} of tab {n + 1} failed "
                        f"({type(e).__name__}: {detail}); left unchanged, "
                        + (
                            "and so are the others: the model of the tab did not load.\n"
                            if model_lost
                            else "going on with the next one.\n"
                        )
                    )
                    try:
                        from modules import devices as _devices

                        getattr(_devices, "torch_gc", lambda: None)()
                    except Exception:  # noqa: BLE001
                        pass
                    # As after a NaN error: p2 is reused for the next region.
                    for name in ("denoising_strength", "width", "height"):
                        if hasattr(i2i, name):
                            setattr(p2, name, getattr(i2i, name))
                    p2.color_corrections = None
                    if model_lost:
                        # The same files would fail again for every region.
                        break
                    continue
                # The missing latent is how Forge Neo ends a cancelled pass: no
                # error to name. Any other one is told, as the cancel hides it.
                cancelled = "[-] ADetailer: region cancelled"
                if not (isinstance(e, TypeError) and "NoneType" in str(e)):
                    detail = (str(e).strip().splitlines() or [""])[0]
                    detail = detail.encode("ascii", "replace").decode("ascii")[:160]
                    cancelled += f"; meanwhile it failed ({type(e).__name__}: {detail})"
                # Not print(): rich would parse "[...]" in the message.
                sys.stderr.write(f"{cancelled}.\n")
                processed = None
                break
            finally:
                # A tab's own checkpoint of another family that kept the main
                # model's VAE / text encoder files: once per generation and tab.
                family_note = _warn_other_family_modules(
                    p, args, n, getattr(p2, "override_settings", None)
                )
                if family_note:
                    self._ad_family_note = family_note
                _main_model_after_failed_load(
                    p, n, i2i, said=bool(family_note), halfway=halfway
                )
                p2.close()
                if isinstance(_hijack_params, dict):
                    try:
                        _hijack.extra_generation_params = _hijack_params
                    except Exception:  # noqa: BLE001
                        pass
                if isinstance(_model_params, dict):
                    try:
                        _model.extra_generation_params = _model_params
                    except Exception:  # noqa: BLE001
                        pass

            if _v:
                _reg["inp_ms"] = (time.perf_counter() - _t_inp) * 1000
                _inpaint_ms += _reg["inp_ms"]
                _regions.append(_reg)

            if state.interrupted or state.skipped:
                # Cancelled while THIS region was being inpainted: the host still
                # returns its half-denoised latent. Discard the pass here too, or
                # the last (or only) region would slip past the check above.
                processed = None
                break

            if not processed.images:
                processed = None
                break

            # A LoRA of this region's prompt that the WebUI did not apply
            # (no such LoRA, a tag it does not read, or one that does not
            # fit the checkpoint of the pass): said once per generation,
            # tab and LoRA. Nothing is changed.
            lora_note = _unapplied_lora_note(p, p2, n, pass_model)
            if lora_note:
                self._ad_lora_note = lora_note

            if getattr(p2, "_ad_paste_back", False):
                processed.images[0] = _paste_region_back(p2, processed.images[0])
            if getattr(p2, "_ad_full_size", None):
                processed.images[0] = _back_from_vae_size(
                    p2, processed.images[0], args.ad_mask_blur
                )

            if region_before is not None:
                processed.images[0] = _match_region_colors(
                    region_before[0],
                    processed.images[0],
                    region_before[1],
                    args.ad_inpaint_only_masked_padding,
                    args.ad_mask_blur if region_blur is None else region_blur,
                )

            if region_start is not None:
                processed.images[0] = _blend_region(
                    region_start, processed.images[0], region_opacity
                )

            # Not for "Run ADetailer on an image" and folder runs, which printed
            # no such line before their shell got the tab's parameters: they
            # keep printing none.
            if not getattr(p, "_ad_standalone", False):
                self.compare_prompt(p.extra_generation_params, processed, n=n)
            # The prompts the host really used for this region: counted as
            # resolved when the one handed over held a wildcard or variant
            # and a script of the pass (Dynamic Prompts, the "wildcards"
            # extension) drew it. Not for a LoRA tag the host added to it
            # (Settings > Extra Networks "Add network to prompt").
            note_used_prompts(
                region_prompts,
                processed,
                region_styles,
                getattr(shared, "prompt_styles", None),
                _strip_host_comments,
                draw_marks,
            )
            # Named like the preview of this pass plus the region number. A
            # failed save never stops the pass.
            if region_mask is not None:
                try:
                    mask_label = (
                        f"{n + 1}-{_seq_label}" if _seq_label is not None else f"{n + 1}"
                    )
                    self.save_image(
                        p,
                        region_mask,
                        condition="ad_save_inpaint_masks",
                        suffix=f"-ad-mask-{mask_label}-{j + 1}",
                        extension="png",
                    )
                except Exception as e:  # noqa: BLE001
                    print(
                        f"[-] ADetailer: couldn't save the inpaint mask ({e}); "
                        f"skipping it and continuing.",
                        file=sys.stderr,
                    )
            # The image is saved with the main pass's "Lora hashes" and "TI
            # hashes": add those of this pass, or a LoRA or an embedding used
            # only in the ADetailer prompt is missing there (as in the
            # diffus-me/adetailer fork, commit 2a8c7ee). Below, once the pass
            # is kept: a cancelled one leaves nothing in the image.
            merge_network_hashes(
                region_hashes, getattr(p2, "extra_generation_params", None)
            )
            p2 = copy(i2i)
            p2.init_images = [processed.images[0]]

        if _v:
            _verbose_pass_result(
                _regions,
                _det_ms,
                _inpaint_ms,
                (time.perf_counter() - _t_pass) * 1000,
            )

        if processed is not None and (state.interrupted or state.skipped):
            # A cancel can still slip past the per-region checks: a region that
            # raised NansException `continue`s over them, and if it was the last
            # one the loop simply ends. The cancelled pass must not be kept.
            processed = None

        if processed is not None:
            pp.image = _back_to_overlay_size(p, processed.images[0], pp.image.size)
            self._ad_network_hashes = merge_network_hashes(
                getattr(p, "extra_generation_params", None),
                region_hashes,
                getattr(self, "_ad_network_hashes", None),
            )
            # "ADetailer resolved prompt": written only for a tab where a
            # wildcard or variant was resolved. Not for "Run ADetailer on an
            # image" and folder runs: their pass runs no script that draws
            # one, and their result keeps the parameters the host gave it.
            if not getattr(p, "_ad_standalone", False):
                keep_resolved_prompts(p, n, resolved_regions)
            return True

        return False

    def before_process_batch(self, p, *args_, **kwargs):  # noqa: ARG002
        # A new batch of the job (Batch count): the "ADetailer resolved
        # prompt" keys still in the parameters are those of the last image of
        # the batch before. Taken out before the WebUI saves this batch's
        # "before highres fix" copies, which it writes while it samples. A
        # WebUI that never calls this hook loses nothing: postprocess_image()
        # takes them out for the image itself.
        start_resolved_prompts(p)
        # Skip img2img: back to the throwaway pass, for this batch to sample
        # (see postprocess_image_after_composite).
        if hasattr(p, "_ad_throwaway_steps"):
            p.steps, p.sampler_name = p._ad_throwaway_steps, "Euler"
        # The same for the LoRA / embedding hashes of its detailer passes: the
        # WebUI writes this batch's own only after this hook, if it has any.
        restore_network_hashes(
            getattr(p, "extra_generation_params", None),
            getattr(self, "_ad_network_hashes", None),
        )
        _drop_distilled_cfg(self, getattr(p, "extra_generation_params", None))
        # The main model, which the WebUI has just loaded: at the first pass the
        # checkpoint of the hires fix can still be the one loaded. Not so on
        # Forge Neo with the gallery's hires button and a "Hires Checkpoint"
        # other than the main one: it does not load the main model then, and
        # this is the one left loaded, the same that it names in "Model".
        if p is not None:
            p._ad_main_distilled = _distilled_cfg_uses(_pass_model())
        # The passes of the batch before may have changed what the WebUI keeps
        # for the whole job, or made it load the main model again just now.
        # Not for the first batch: the Batch tab of img2img uses `p` again.
        if getattr(p, "_ad_pass_ran", False):
            p._ad_pass_ran = False
            model_changed = getattr(p, "_ad_model_changed", False)
            p._ad_model_changed = False
            if kwargs.get("batch_number"):
                _rebind_img2img_sampler(p)
                _token_merging_again(p)
                _tiling_again(p)
                _restore_references(getattr(p, "_ad_references", None))
                if model_changed:
                    _restore_stitched_references(p)
        if p is not None:
            p._ad_file_names = None
        # The first batch of a job: init() has just run.
        if not kwargs.get("batch_number"):
            _encode_waiting_photo(p)

    @rich_traceback
    def postprocess_image(self, p, pp: PPImage, *args_):
        # The previous image's detailer passes added their LoRA / embedding
        # hashes to this dict, which this image shares: list only its own.
        restore_network_hashes(
            getattr(p, "extra_generation_params", None),
            getattr(self, "_ad_network_hashes", None),
        )
        # The same for the prompts its passes resolved.
        start_resolved_prompts(p)
        # As in process(): an X/Y/Z axis may give the 1st tab its detector.
        tabs = [arg for arg in self._drop_api_default_tab(args_) if isinstance(arg, dict)]
        xyz_tab = [{**tabs[0], **p._ad_xyz}] if tabs and hasattr(p, "_ad_xyz") else []
        xyz_tab += [
            {**tabs[n], **values}
            for n, values in getattr(p, "_ad_xyz_tabs", {}).items()
            if n < len(tabs)
        ]
        enable = (p._ad_xyz_enable, False, *tabs) if hasattr(p, "_ad_xyz_enable") else args_
        if (
            getattr(p, "_ad_disabled", False)
            or getattr(p, "_ad_no_mask", False)
            or not self.is_ad_enabled(*enable, *xyz_tab)
        ):
            return

        _note_file_names(p)
        # Manual mode is decided once per generation, in process(): read here
        # again, a change made mid-job left a Skip img2img image at the
        # throwaway size or the other scripts stopped for the next batches.
        pp.image = self.get_i2i_init_image(p, pp)
        if is_skip_img2img(p):
            # The WebUI's img2img color correction, applied right after this
            # hook, holds the colours of the init image as the throwaway pass
            # got it, cropped to 128x128. The init image itself needs none, and
            # each region has had its own in its pass.
            p.color_corrections = None
        pp.image = ensure_pil_image(pp.image, "RGB")
        init_image = copy(pp.image)
        arg_list = self.get_args(p, *args_)
        if hasattr(p, "_ad_xyz_prompt_sr"):
            # The host saves this image with these parameters: record its own
            # prompts. process() had only the first image's main prompt, from
            # before a wildcard script resolved it. On copies: the pass
            # applies the S/R itself.
            record = [tab.copy() for tab in arg_list]
            self._record_xyz_prompt_sr(p, record)
            written = self.extra_params(record)
            own = {}
            for n in range(len(record)):
                for name in ("ADetailer prompt", "ADetailer negative prompt"):
                    key = name + suffix(n)
                    own[key] = written.get(key)
                    if key in written:
                        p.extra_generation_params[key] = written[key]
                    else:
                        p.extra_generation_params.pop(key, None)
            if get_i(p) == 0:
                # For postprocess(): None where the first image has no key.
                p._ad_xyz_first_prompts = own
        params_txt_content = self.read_params_txt()
        _verbose_gen_header(p, arg_list)

        if need_call_postprocess(p):
            dummy = Processed(p, [], p.seed, "")
            # Its own list: on Forge the default one is shared by all results
            # and lives as long as the WebUI. AUTOMATIC1111 has none.
            if isinstance(getattr(dummy, "extra_images", None), list):
                dummy.extra_images = []
            with preserve_prompts(p):
                p.scripts.postprocess(copy(p), dummy)
            # A script that hands over its pictures only once (Forge Neo's
            # PiD) has just given them to the stand-in: postprocess() passes
            # them on to the real result, with their parameters.
            handed_over = getattr(dummy, "extra_images", None)
            if isinstance(handed_over, list) and handed_over:
                kept = getattr(p, "_ad_script_extras", None) or ([], [])
                pictures, texts = _pictures_not_in(
                    kept[0], handed_over, getattr(dummy, "infotexts", None) or []
                )
                kept[0].extend(pictures)
                kept[1].extend(texts)
                p._ad_script_extras = kept

        # The detailer passes overwrite the main image's Soft Inpainting
        # overlay, which the host applies after this hook: put it back.
        soft_inpaint_state = _save_soft_inpaint_state(p)
        # A tab that raises (a missing model, out of memory) must still
        # restart the scripts shut down above and restore params.txt.
        try:
            is_processed = False
            first_image = pp.image
            try:
                with CNHijackRestore(), pause_total_tqdm(), cn_allow_script_control():
                    for n, args in enumerate(arg_list):
                        if args.need_skip():
                            continue
                        # Per-tab "Apply only on hires.fix" toggle — if on, run only
                        # during the post-hires-upscale postprocess call. See helper
                        # for the full decision matrix.
                        if _should_skip_for_hires_only(p, args):
                            continue
                        tab_processed = self._postprocess_image_inner(p, pp, args, n=n)
                        is_processed |= tab_processed
                        # The pass has just loaded the tab's own checkpoint, and
                        # with it the WebUI worked out its hash: written now when
                        # it was not known as the generation started.
                        if tab_processed:
                            add_model_hashes(getattr(p, "extra_generation_params", None), n)
                        # Save the image right after THIS tab finished its inpaint
                        # pass(es), so the user gets one file per ADetailer stage and
                        # can roll back to a previous one if the next pass spoils it.
                        # Sequential-class tabs are EXCLUDED here: they already save
                        # one step image per class inside `_postprocess_image_inner`,
                        # and the last of those equals this tab's final image — saving
                        # again would just duplicate it. Saved with Skip img2img too:
                        # a step is a detailer result, unlike the -ad-before image,
                        # which is then the init image.
                        if (
                            tab_processed
                            and not self._will_run_sequential(args)
                        ):
                            self.save_image(
                                p,
                                pp.image,
                                condition="ad_save_intermediate_steps",
                                suffix=f"-ad-step-{n + 1}",
                            )
            except BaseException:
                # The picture that an earlier tab, or class, already changed.
                is_processed |= pp.image is not first_image
                raise
            finally:
                if is_processed and not is_skip_img2img(p):
                    self.save_image(
                        p, init_image,
                        condition="ad_save_images_before", suffix="-ad-before",
                    )
        finally:
            _restore_soft_inpaint_state(soft_inpaint_state)
            if need_call_process(p):
                _main_model_for_next_batch(p)
                with preserve_prompts(p):
                    copy_p = copy(p)
                    # Its own parameters: a script's process() writes there
                    # again (Dynamic Prompts' Template, from the prompts it
                    # has already resolved) and p's images would keep it.
                    copy_p.extra_generation_params = copy(p.extra_generation_params)
                    # And its own list of the images a script attaches (Forge's
                    # ControlNet adds its preview again): p's list already has
                    # the job's own.
                    if isinstance(getattr(copy_p, "extra_result_images", None), list):
                        copy_p.extra_result_images = []
                    # And its own count of the files Forge Neo's ControlNet has
                    # taken from its batch folder, one step back: this extra
                    # process() reads again the file of the image just made,
                    # and p's next image gets the file it gets without ADetailer.
                    taken = getattr(p, "_cnet_batch_dir_idx", None)
                    if isinstance(taken, dict):
                        copy_p._cnet_batch_dir_idx = {
                            unit: max(n - 1, 0) for unit, n in taken.items()
                        }
                    p.scripts.before_process(copy_p)
                    p.scripts.process(copy_p)
                # After Image Stitch's own process(), run just above.
                if getattr(p, "_ad_model_changed", False):
                    _forget_stitched_references()

            self.write_params_txt(params_txt_content)
            _main_for_next_hires_batch(p)
            _main_model_for_job_vae()

    def postprocess_image_after_composite(self, p, pp: PPImage, *args_):  # noqa: ARG002
        # Skip img2img: [steps] and [sampler] in the name of the file or of the
        # folder, which the WebUI makes now, are the user's.
        orig = getattr(p, "_ad_orig", None)
        if orig is not None:
            p.steps, p.sampler_name = orig.steps, orig.sampler_name
        # Settings > ADetailer "... keep the transparency of the picture" with
        # Skip img2img: the init image's alpha channel, kept by
        # get_i2i_init_image, goes back on the result here, after the WebUI's
        # own last steps (colour correction) and right before it saves the
        # image. Nothing kept (the option off, no Skip img2img, a picture
        # without transparency, the detailer's own passes): nothing is touched.
        alpha = getattr(p, "_ad_skip_alpha", None)
        if alpha is None:
            return
        source, filled, background = getattr(p, "_ad_skip_fill", None) or (
            None, None, None
        )
        # A file format without transparency (JPEG) shows the filled colours
        # under the alpha, as with the option off: the WebUI drops the alpha
        # in the file it saves, and also in the API's answer and in the
        # gallery's Save button, which use that format even when the job
        # saves nothing.
        fmt = str(getattr(opts, "samples_format", "png"))
        try:
            lossy = not _host_format_keeps_transparency(fmt, pp.image.size)
            try:
                saved = p.save_samples()
            except Exception:  # noqa: BLE001 — a WebUI without that method
                saved = not getattr(p, "do_not_save_samples", False)
            plain = bool(saved) and lossy
        except Exception:  # noqa: BLE001
            lossy = plain = False
        try:
            # Once: the img2img Batch tab reuses p for the next file.
            p._ad_skip_alpha = None
            p._ad_skip_fill = None
            pp.image = _with_transparency(
                pp.image, alpha, source, filled, None if lossy else background
            )
        except Exception as e:  # noqa: BLE001 — keep the filled result
            msg = (
                f"[-] ADetailer: couldn't put the transparency back on the "
                f"result ({e}).\n"
            )
            sys.stderr.write(msg.encode("ascii", "backslashreplace").decode("ascii"))
            return
        # The WebUI's file format (Settings > Saving images) is kept: in one
        # without transparency (JPEG) the job says so once, in the console and
        # in the WebUI's own notes under the results.
        try:
            if getattr(p, "_ad_skip_alpha_noted", False) or not plain:
                return
            p._ad_skip_alpha_noted = True
            note = (
                "ADetailer: the Skip img2img result is saved without its "
                f"transparency: the WebUI writes '{fmt}' files without it."
            )
            sys.stderr.write(
                f"[-] {note}\n".encode("ascii", "backslashreplace").decode("ascii")
            )
            p.comment(note)
        except Exception:  # noqa: BLE001 — the note must never cost the result
            pass

    def postprocess(self, p, processed, *args_):  # noqa: ARG002
        # The real result (it has images), not the stand-in one of
        # postprocess_image(): the "ADetailer resolved prompt" keys of the
        # job's last image do not stay in the parameters for what reads them
        # after the job with the first image's prompt and seed.
        if getattr(processed, "images", None):
            end_resolved_prompts(p)
            # And an X/Y/Z Prompt S/R cell's own prompts, written for each
            # image: those of the first one, as the grid's prompt and seed.
            first = getattr(p, "_ad_xyz_first_prompts", None)
            if first and get_i(p) > 0:
                for key, value in first.items():
                    if value is None:
                        p.extra_generation_params.pop(key, None)
                    else:
                        p.extra_generation_params[key] = value
        # Skip img2img: the host copied the size, steps and sampler of the
        # throwaway pass from p into the result, whose JSON is the "info" of an
        # API answer and what Save writes in log.csv. p gets the user's back
        # too: with the Batch tab, SD upscale cut the next file in tiles of
        # 128x128.
        orig = getattr(p, "_ad_orig", None)
        if orig is not None:
            for name in ("width", "height", "steps", "sampler_name"):
                if getattr(processed, "images", None):
                    setattr(processed, name, getattr(orig, name))
                setattr(p, name, getattr(orig, name))
            for name, value in (getattr(p, "_ad_kept", None) or {}).items():
                setattr(p, name, value)
            p._ad_kept = None
        # The pictures that another script gave to the stand-in result of
        # postprocess_image() belong to the real one: that has images. Their
        # parameters come after those of the images, as without ADetailer.
        kept = getattr(p, "_ad_script_extras", None)
        if (
            kept
            and getattr(processed, "images", None)
            and isinstance(getattr(processed, "extra_images", None), list)
        ):
            p._ad_script_extras = None
            pictures, kept_texts = _pictures_not_in(processed.extra_images, *kept)
            processed.extra_images.extend(pictures)
            texts = getattr(processed, "infotexts", None)
            if isinstance(texts, list):
                missing = len(processed.images) - len(texts)
                texts.extend([getattr(processed, "info", "") or ""] * missing)
                texts.extend(kept_texts)

        # Settings > ADetailer "Show detection previews in the results
        # gallery": add the previews kept during the job after the generated
        # images (and the grid), each with its own parameters at the same
        # index, so the gallery, Send to and Save read the right ones. They
        # are not saved to disk.
        previews = getattr(p, "_ad_gallery_previews", None)
        if not previews:
            return
        images_list = getattr(processed, "images", None)
        infotexts = getattr(processed, "infotexts", None)
        # postprocess_image() calls the scripts' postprocess with an empty
        # stand-in result on a copy of p: leave the list for the real one.
        if not isinstance(images_list, list) or not images_list:
            return
        p._ad_gallery_previews = []
        p._ad_gallery_previews_full = False
        if getattr(p, "is_api", False) or not isinstance(infotexts, list):
            return
        # A script of the Script menu reads processed.images by position
        # (SD upscale joins its tiles in order): add nothing, also in doubt.
        # 0 or None = None, as in the host's ScriptRunner.run.
        try:
            chosen = (getattr(p, "script_args", None) or [0])[0]
            if int(0 if chosen is None else chosen) != 0:
                return
        except Exception:  # noqa: BLE001
            return
        info = getattr(processed, "info", "") or ""
        # AUTOMATIC1111 returns inpainting masks with no parameters of their
        # own: fill those places, or the previews would read the wrong ones.
        if len(infotexts) < len(images_list):
            infotexts.extend([info] * (len(images_list) - len(infotexts)))
        # Right after the images' parameters: those another script added for
        # its processed.extra_images (Forge Neo's PiD) stay after them, as
        # the gallery shows images + extra_images.
        start = len(images_list)
        for k, (image, text) in enumerate(previews):
            text = text or info
            try:
                if text and getattr(opts, "enable_pnginfo", True):
                    image.info["parameters"] = text
            except Exception:  # noqa: BLE001
                pass
            images_list.append(image)
            infotexts.insert(start + k, text)


def _pictures_not_in(present, pictures, texts):
    """The ``pictures`` that are not already in ``present``, with their
    ``texts``. Forge Neo's PiD keeps its list on p since its update of
    2026-12-26: it gives the same pictures again to each stand-in result (made
    with a copy of p) and to the real one."""
    seen = {id(picture) for picture in present}
    new = [n for n, picture in enumerate(pictures) if id(picture) not in seen]
    if len(texts) != len(pictures):  # not one text per picture: as they are
        return [pictures[n] for n in new], (list(texts) if new else [])
    return [pictures[n] for n in new], [texts[n] for n in new]


def _own_checkpoint(args: ADetailerArgs) -> "str | None":
    """The tab's own "Use separate checkpoint" choice, or None when it has none."""
    if (
        args.ad_use_checkpoint
        and args.ad_checkpoint
        and args.ad_checkpoint not in ("None", "Use same checkpoint")
    ):
        return args.ad_checkpoint
    return None


def _hires_checkpoint(p) -> "str | None":
    """Settings > ADetailer "With hires fix, detail with the hires checkpoint":
    the checkpoint the hires fix pass of ``p`` ran with, or None when the
    option is off, without hires fix (img2img, "Run ADetailer on an image")
    or when hires fix used the main checkpoint ("Use same checkpoint", where
    the WebUI sets no ``hr_checkpoint_info``)."""
    if not (getattr(opts, "data", None) or {}).get("ad_hires_checkpoint", False):
        return None
    if not getattr(p, "enable_hr", False):
        return None
    title = getattr(getattr(p, "hr_checkpoint_info", None), "title", None)
    return title if isinstance(title, str) and title else None


def _hires_modules(p) -> "list | None":
    """Forge / Forge Neo: the VAE / text encoder files the WebUI gives the hires
    fix pass of ``p`` ("Hires VAE / Text Encoder"), resolved and sorted as its
    ``modules_change`` does, or None when it keeps the main ones ("Use same
    choices", or a WebUI without the field). An empty list is "Built-in"."""
    choices = getattr(p, "hr_additional_modules", None)
    if not isinstance(choices, list) or "Use same choices" in choices:
        return None
    try:
        import modules_forge.main_entry as _fme  # Forge only

        module_list = getattr(_fme, "module_list", None)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(module_list, dict):
        return None
    names = [Path(str(choice)).name for choice in choices]
    return sorted((module_list[name] for name in names if name in module_list), key=str)


# Forge / Forge Neo model families, named after the engine the WebUI loads a
# checkpoint with. The VAE and text encoders of SD 1.5, SD 2 and SDXL fit no
# other family: with another family's files a pass is broken or fails.
_CLIP_FAMILIES = frozenset({"sd1", "sd2", "sdxl"})
_FAMILY_NAMES = {
    "sd1": "SD 1.5", "sd2": "SD 2", "sdxl": "SDXL", "flux": "Flux",
    "chroma": "Chroma", "zimage": "Z-Image", "anima": "Anima",
    "lumina": "Lumina", "qwen": "Qwen-Image", "wan": "Wan",
}
# Family of each main checkpoint (by file), learnt while it was the model loaded.
_MAIN_FAMILY_SEEN = {}


def _model_family(model) -> "str | None":
    """Family of a model Forge / Forge Neo loaded, from its engine (SDXL, SD 1.5
    and SD 2 by the engine's own flags, the others by the engine's module:
    flux, chroma, zimage, anima, ...). None on the other WebUIs, for the
    placeholder of a model that failed to load, or when unknown."""
    try:
        module = str(getattr(type(model), "__module__", "") or "")
        prefix = "backend.diffusion_engine."
        if not module.startswith(prefix):
            return None
        for flag, family in (("is_sdxl", "sdxl"), ("is_sd2", "sd2"), ("is_sd1", "sd1")):
            if getattr(model, flag, False) is True:
                return family
        name = module[len(prefix):]
        return {"sd15": "sd1", "sd20": "sd2"}.get(name, name) or None
    except Exception:  # noqa: BLE001
        return None


def _standalone_family(args: ADetailerArgs) -> "str | None":
    """Forge / Forge Neo: family of the model "Run ADetailer on an image" runs
    its pass with: the tab's own checkpoint (read from its file's header) or
    the main one. None on the other WebUIs or when unknown."""
    try:
        own = _own_checkpoint(args)
        info = modules.sd_models.checkpoint_aliases.get(own) if own is not None else None
        # The host drops a checkpoint it cannot find, and the pass leaves a
        # frozen one out (get_override_settings): then the main one runs.
        if info is not None and not _setting_frozen("sd_model_checkpoint"):
            facts = _model_file_facts(getattr(info, "filename", None))
            return facts[0] if facts else None
        family = _main_model_family()
        if family:
            return family
        # The main checkpoint the settings ask for is not loaded yet (the
        # WebUI loads it at the pass): not the model still loaded, which can
        # be the one picked before, but the header of its file.
        params = modules.sd_models.model_data.forge_loading_parameters
        facts = _model_file_facts(getattr(params.get("checkpoint_info"), "filename", None))
        return facts[0] if facts else None
    except Exception:  # noqa: BLE001
        return None


# What "Run ADetailer on an image" gives a Flux model when the WebUI's
# settings have no value for it (the steps on classic Forge): Forge's own
# values for Flux. The sampler, scheduler and CFG of classic Forge's UI
# defaults and Forge Neo's preset come first. CFG 1 runs it without the
# negative pass, as Flux dev expects.
_FLUX_STANDALONE = {"steps": 20, "cfg_scale": 1.0, "sampler": "Euler", "scheduler": "Simple"}
# Forge Neo's preset (one per model family, the values its txt2img and img2img
# tabs take: in Settings > presets up to 2.33, in its Preset Editor from 2.34)
# of each model family, by the family's name.
# SD 2, Chroma and the families without a preset keep the base values.
_NEO_PRESETS = {
    "sd1": "sd", "sdxl": "xl", "flux": "flux", "flux2": "klein",
    "qwen": "qwen", "qwen21": "qwen21", "lumina": "lumina", "zimage": "zit",
    "wan": "wan", "anima": "anima", "pid": "pid", "krea": "krea",
    "moss_image": "moss",
}
# The img2img options of a preset, by value: "<preset>_i2i_<suffix>" (from
# Forge Neo 2.34 the fields of the preset's `i2i`). The Distilled CFG field is
# the Shift of the models that use one.
_PRESET_I2I_OPTIONS = (
    ("sampler", "sampler"),
    ("scheduler", "scheduler"),
    ("steps", "step"),
    ("cfg_scale", "cfg"),
    ("distilled_cfg_scale", "dcfg"),
)


def _neo_preset_i2i(arch: str):
    """Forge Neo 2.34 and later: the img2img values of the preset chosen in
    the WebUI when it is one of this architecture, else of its default one.
    None on the other versions and WebUIs, whose values are options."""
    try:
        import modules_forge.main_entry as _fme  # Forge only

        # Read here: the WebUI fills both when it builds its UI.
        presets = getattr(_fme, "ALL_PRESETS", None)
        preset = presets.get(opts.forge_preset) if isinstance(presets, dict) else None
        if getattr(preset, "arch", None) != arch:
            defaults = getattr(_fme, "DEFAULTS", None)
            preset = defaults.get(arch) if isinstance(defaults, dict) else None
        return getattr(preset, "i2i", None)
    except Exception:  # noqa: BLE001
        return None


def _img2img_preset_values(family) -> dict:
    """The base values of a "Run ADetailer on an image" pass with a model of
    ``family``: the img2img values of the WebUI's preset for that family
    (Forge Neo's preset, classic Forge's UI defaults, as their img2img tab
    gets them; a value of 0 or less there means "keep"), and for a Flux
    model without one, Forge's values for Flux. Only the values found: empty
    for any other model, or a WebUI without these settings."""
    values = dict(_FLUX_STANDALONE) if family == "flux" else {}
    preset = _NEO_PRESETS.get(family) if isinstance(family, str) else None
    if not preset:
        return values
    i2i = _neo_preset_i2i(preset)
    for key, suffix in _PRESET_I2I_OPTIONS:
        try:
            if i2i is None:
                value = getattr(opts, f"{preset}_i2i_{suffix}", None)
            else:
                # Two fields from 2.34 on: only Flux has the Distilled CFG.
                if suffix == "dcfg" and preset != "flux":
                    suffix = "shift"  # noqa: PLW2901
                value = getattr(i2i, suffix, None)
        except Exception:  # noqa: BLE001
            continue
        if key in ("sampler", "scheduler"):
            if isinstance(value, str) and value.strip():
                values[key] = value.strip()
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            values[key] = int(value) if key == "steps" else float(value)
    return values


def _used_values_note(image, source=None) -> str:
    """The values the pass of "Run ADetailer on an image" ran with, for its
    status: " Used: denoise 0.6, 20 steps, CFG scale 1, Euler (Beta)." Read
    from the parameters the WebUI wrote on the result (the last region
    redrawn), so they are the real ones, the tab's own options included.
    Empty when the result has none, or still has ``source``, the parameters
    of the picture it started from (those are not the pass's)."""
    try:
        text = image.info.get("parameters")
        if not isinstance(text, str) or not text or text == source:
            return ""
        line = text.strip().splitlines()[-1]

        def field(key):
            found = re.search(rf"(?:^|, ){re.escape(key)}: ([^,]+)", line)
            return found.group(1).strip() if found else ""

        def number(key):
            value = field(key)
            try:
                return f"{float(value):g}"
            except ValueError:
                return value

        parts = []
        if field("Denoising strength"):
            parts.append(f"denoise {number('Denoising strength')}")
        if field("Steps"):
            parts.append(f"{field('Steps')} steps")
        if field("CFG scale"):
            parts.append(f"CFG scale {number('CFG scale')}")
        sampler, schedule = field("Sampler"), field("Schedule type")
        if sampler:
            show = schedule and schedule != "Automatic"
            parts.append(f"{sampler} ({schedule})" if show else sampler)
        return f" Used: {', '.join(parts)}." if parts else ""
    except Exception:  # noqa: BLE001 — the status keeps its first sentence
        return ""


def _main_model_family() -> "str | None":
    """Forge / Forge Neo: family of the main checkpoint (the one the WebUI's
    settings load). Learnt while the model loaded is exactly the one the
    settings ask for (the WebUI's own check before it reloads); after a pass
    that loaded another model, the family learnt before. None when unknown."""
    try:
        data = modules.sd_models.model_data
        params = data.forge_loading_parameters
        key = getattr(params.get("checkpoint_info"), "filename", None)
        if not key:
            return None
        if data.forge_hash and data.forge_hash == str(params):
            family = _model_family(data.sd_model)
            if family:
                if len(_MAIN_FAMILY_SEEN) >= 32:
                    _MAIN_FAMILY_SEEN.clear()
                _MAIN_FAMILY_SEEN[key] = family
            return family
        return _MAIN_FAMILY_SEEN.get(key)
    except Exception:  # noqa: BLE001 — not Forge, or the API differs
        return None


# What to do with a VAE file of the main model kept outside a folder named VAE.
_MOVE_MAIN_VAE = (
    "move the main model's VAE file into a folder named VAE (such as "
    "models/VAE) and pick it again in the WebUI's 'VAE / Text Encoder' list"
)
_NO_CHOICE_TAKES_OUT_VAE = (
    "no choice of the tab takes out a file that is not in a folder named VAE, "
    "and the WebUI can read it after the tab's."
)


def _main_file_folder(module) -> str:
    """How _forge_wanted_modules tells a file of the main model, by its
    folder alone: "te" (taken out by "None" or a file in the tab's 'Use
    separate text encoder'), "vae" (by Automatic or a file in 'Use separate
    VAE'), "" (by no choice of the tab)."""
    where = str(module).replace("\\", "/").lower()
    if "text_encoder" in where or "text encoder" in where:
        return "te"
    if "/vae/" in where or Path(where).parent.name.lower() == "vae":
        return "vae"
    return ""


def _stuck_main_files(named) -> "tuple[list, list, str]":
    """Among `named`, files of the main model a pass keeps, those no choice
    of the tab takes out (_main_file_folder): (the names of the VAE files,
    the names of the others, the advice to move the others, "" without
    them). Only reads the headers of the files."""
    stuck_vae, stuck_other, unread = [], [], False
    for module in named:
        if _main_file_folder(module):
            continue
        kept_facts = _model_file_facts(module)
        if kept_facts and kept_facts[1] is not None:
            stuck_vae.append(Path(str(module)).name)
        else:
            stuck_other.append(Path(str(module)).name)
            unread = unread or kept_facts is None
    take_out = ""
    if stuck_other:
        it = "it" if len(stuck_other) == 1 else "them"
        take_out = (
            f"No choice of the tab takes out "
            f"{', '.join(stuck_other)}, not in a folder named "
            f"text_encoder{' or VAE' if unread else ''}: move {it} into "
            "a folder named text_encoder (such as models/text_encoder"
            f"{'; a VAE file into models/VAE' if unread else ''}) and "
            f"pick {it} again in the WebUI's 'VAE / Text Encoder' list. "
            "From there the tab's 'Use separate text encoder' with "
            f"\"None (use detailer checkpoint's own)\" takes {it} out"
            f"{' (a VAE file: Use separate VAE with Automatic or a file)' if unread else ''}."
        )
    return stuck_vae, stuck_other, take_out


def _warn_other_family_modules(p, args: ADetailerArgs, n: int, override) -> str:
    """Forge / Forge Neo, after a pass of tab ``n`` with its own checkpoint:
    when that checkpoint and the main one are of different families, one of
    them SD 1.5 / SD 2 / SDXL, and the pass kept VAE / text encoder files of
    the main model, say so once per generation and tab. The same when the
    tab's checkpoint did not even load with those files (its family is then
    unknown). A warning only: the pass already ran. Returns the console line,
    or "" (also when unsure)."""
    try:
        own = _own_checkpoint(args)
        override = override if isinstance(override, dict) else {}
        # The host drops a checkpoint it cannot find: then the main one ran.
        if own is None or override.get("sd_model_checkpoint") != own:
            return ""
        warned = getattr(p, "_ad_family_warned", None)
        if not isinstance(warned, set):
            warned = set()
            p._ad_family_warned = warned
        if n in warned:
            return ""
        main = _main_model_family()
        data = modules.sd_models.model_data
        loaded = data.sd_model
        tab = _model_family(loaded)
        # No model, or the host's placeholder (Forge leaves None, Forge Neo
        # its FakeInitialModel): the tab's checkpoint did not load, so its
        # family is unknown. With the main model's files kept that is the
        # usual outcome (an SDXL checkpoint does not load with Flux's VAE).
        # The main model's family is not needed to say so.
        failed = (
            not tab
            and (loaded is None or type(loaded).__name__ == "FakeInitialModel")
            and bool(getattr(data, "forge_loading_parameters", None))
        )
        if not failed and (
            not main or not tab or main == tab or not ({main, tab} & _CLIP_FAMILIES)
        ):
            return ""
        main_modules = list(getattr(shared.opts, "forge_additional_modules", []) or [])
        used = override.get("forge_additional_modules", main_modules)
        kept = [Path(str(m)).name for m in used or [] if m in main_modules]
        # A VAE file picked in the tab is read after the main model's and
        # takes its place (as _unloadable_tab_checkpoint counts it). When the
        # last VAE of the list is such a file, with the latent channels of
        # the family that loaded, the main model's VAE files before it are
        # not what the pass used: they are not named, and the advice that
        # put the tab's file there is not given again.
        own_vae = None
        # Whether the tab's 'Use separate VAE' holds a file, and whether one
        # with the channels of the family that loaded is in the list.
        vae_chosen = bool(getattr(args, "ad_use_vae", False)) and getattr(
            args, "ad_vae", None
        ) not in (None, "", "None", "Use same VAE", "Automatic")
        has_own = False
        if not failed and _VAE_CHANNELS.get(tab):
            rival = False
            for module in used or []:
                vae_facts = _model_file_facts(module)
                if vae_facts is None:
                    own_vae = None  # not readable: it could be a VAE too
                elif vae_facts[1] is not None:
                    fits = module not in main_modules and vae_facts[1] == _VAE_CHANNELS[tab]
                    own_vae = module if fits else None
                    has_own = has_own or fits
                    # The place in this list is not the order of reading:
                    # Forge Neo sorts the files by path before it reads them
                    # (modules_forge.main_entry.modules_change), and the last
                    # VAE read is the one the checkpoint is left with. A VAE
                    # of the main model that the checkpoint loads with too
                    # (the same channels, or a layout not read here) can be
                    # that one, wherever it is in the list. Not one saved
                    # with a checkpoint's prefix for a family of other
                    # channels: Forge Neo lays it only over an SD 1.5 / SDXL
                    # checkpoint (backend/loader.py, replace_state_dict,
                    # "VAE format 0").
                    if module in main_modules and (
                        vae_facts[1] == _VAE_CHANNELS[tab]
                        or (
                            vae_facts[1] <= 0
                            and (_VAE_CHANNELS[tab] == 4 or str(module) not in _PREFIXED_VAES)
                        )
                    ):
                        rival = True
            if rival:
                own_vae = None
        named = [m for m in used or [] if m in main_modules]
        folder = _main_file_folder

        if own_vae is not None:
            named = [m for m in named if (_model_file_facts(m) or (None, None))[1] is None]
            kept = [Path(str(m)).name for m in named]
        if not kept:
            return ""
        warned.add(n)
        # The files named that no choice of the tab takes out: advice on
        # "None" or Automatic, once followed, would leave them there and come
        # again. What is left to do is to move them where the tab reaches.
        reach = {folder(m) for m in named}
        stuck_vae, stuck_other, take_out = _stuck_main_files(named)
        # Only such files are kept: "None" and Automatic would take out nothing.
        only_stuck = bool(stuck_other) and not (stuck_vae or reach - {""})
        if failed:
            family = f" ({_FAMILY_NAMES.get(main, main)})" if main else ""
            # What to give the tab depends on its checkpoint's family, which
            # only the header of its file can say here. Automatic and "None"
            # suit a checkpoint with its VAE and text encoders inside (SD 1.5
            # / SDXL); a Flux file is often the transformer alone and gets
            # the advice of _unloadable_tab_checkpoint; unknown: both.
            try:
                info = modules.sd_models.checkpoint_aliases.get(own)
                facts = _model_file_facts(getattr(info, "filename", None))
            except Exception:  # noqa: BLE001 — no such list: unknown
                facts = None
            own_family = facts[0] if facts else None
            automatic = (
                "'Use separate text encoder' with \"None (use detailer "
                "checkpoint's own)\" and 'Use separate VAE' with Automatic."
            )
            # As in _unloadable_tab_checkpoint: Automatic takes out the main
            # model's VAE files only from a folder named VAE. One kept
            # anywhere else (--vae-dirs) would stay, and the load would fail
            # again: a VAE file picked in the tab is read after it.
            picked = ""
            for module in used or []:
                kept_facts = _model_file_facts(module) if module in main_modules else None
                where = str(module).replace("\\", "/").lower()
                if (
                    kept_facts and kept_facts[1] is not None
                    and "/vae/" not in where
                    and Path(where).parent.name.lower() != "vae"
                ):
                    picked = (
                        "VAE file (4 latent channels) in the tab's 'Use separate "
                        "VAE' (Automatic would keep the main model's file, which "
                        "is not in a folder named VAE), and set 'Use separate text "
                        "encoder' to \"None (use detailer checkpoint's own)\"."
                    )
            # That advice already followed: the tab has such a VAE file and
            # the main model's is still in the list, where no choice of the
            # tab takes it out. Forge Neo sorts the files by path before it
            # reads them (modules_forge.main_entry.modules_change), so the
            # main model's can still be the last one read. What is left to
            # do is to move that file into a folder named VAE.
            moved = ""
            channels = _VAE_CHANNELS.get(own_family) or 4
            if picked and vae_chosen and any(
                m not in main_modules
                and (_model_file_facts(m) or (None, None))[1] == channels
                for m in used or []
            ):
                moved = (
                    f"{_MOVE_MAIN_VAE}: the tab's 'Use separate VAE' already "
                    f"has a VAE file with {channels} latent channels, but "
                    f"{_NO_CHOICE_TAKES_OUT_VAE}"
                )
                if channels == 4 and any(folder(m) == "te" for m in named):
                    moved += (
                        " Also set 'Use separate text encoder' to \"None (use "
                        "detailer checkpoint's own)\"."
                    )
            # As in _unloadable_tab_checkpoint: a file of the main model that
            # no choice of the tab takes out is told to be moved only for a
            # checkpoint of another family (or of one the header does not
            # tell): one of the main model's family loads with those files.
            # And it is told first: a VAE file picked in the tab before that
            # leaves the main model's one in the list, Forge Neo can read it
            # after the tab's, and the load fails again with the generation.
            first = ""
            if own_family and main and own_family == main:
                take_out = ""
            elif picked and not moved:
                first = f"first {_MOVE_MAIN_VAE}: {_NO_CHOICE_TAKES_OUT_VAE}"
                picked = ""
            if _VAE_CHANNELS.get(own_family) == 4:
                advice = f"give the tab its own: {automatic}"
                if picked:
                    advice = f"pick an {_FAMILY_NAMES.get(own_family, own_family)} {picked}"
                if moved:
                    advice = moved
            elif _VAE_CHANNELS.get(own_family) == 16 and moved:
                advice = (
                    f"{moved} A checkpoint file without text encoders inside "
                    "also needs its family's, and a tab can pick only one file: "
                    "use a checkpoint that holds them."
                )
            elif _VAE_CHANNELS.get(own_family) == 16:
                advice = (
                    "give the tab that family's files. Pick a "
                    f"{_FAMILY_NAMES.get(own_family, own_family)} VAE file (16 "
                    "latent channels, such as ae.safetensors) in the tab's 'Use "
                    "separate VAE'. A checkpoint file without text encoders "
                    "inside also needs its family's, and a tab can pick only "
                    "one file: use a checkpoint that holds them."
                )
            else:
                advice = (
                    "give the tab that family's files. For an SD 1.5 / SDXL "
                    f"checkpoint: {automatic} For a Flux one, or any whose file "
                    "holds no VAE: a VAE file of its family in the tab's 'Use "
                    "separate VAE', not Automatic."
                )
                if picked:
                    advice = (
                        "give the tab that family's files. For an SD 1.5 / SDXL "
                        f"checkpoint: pick its family's {picked} For a Flux "
                        "one, or any whose file holds no VAE: a VAE file of its "
                        "family in the tab's 'Use separate VAE', not Automatic."
                    )
                if moved:
                    advice = (
                        "give the tab that family's files. For an SD 1.5 / SDXL "
                        f"checkpoint: {moved} For a Flux one, or any whose file "
                        "holds no VAE: a VAE file of its family in the tab's "
                        "'Use separate VAE', not Automatic."
                    )
            # As in the line of a checkpoint that loaded: a file no choice of
            # the tab takes out is told to be moved, and "None" and Automatic
            # are not told again when they would take out nothing.
            if first:
                advice = " ".join(text for text in (first, take_out, f"Then {advice}") if text)
            elif take_out and only_stuck and _VAE_CHANNELS.get(own_family) == 4:
                advice = take_out[0].lower() + take_out[1:]
            elif take_out and only_stuck and not _VAE_CHANNELS.get(own_family):
                advice = (
                    "give the tab that family's files. For an SD 1.5 / SDXL "
                    f"checkpoint: {take_out} For a Flux one, or any whose file "
                    "holds no VAE: a VAE file of its family in the tab's 'Use "
                    "separate VAE', not Automatic."
                )
            elif take_out:
                advice = f"{advice} {take_out}"
            line = (
                f"[-] ADetailer: tab {n + 1}'s checkpoint {own!a} could not be "
                f"loaded while the pass kept the main model's{family} VAE / "
                f"text encoder files "
                f"({', '.join(kept)}). If the checkpoint is of another model "
                f"family, {advice}"
            )
        else:
            advice = (
                "Give the tab its own: 'Use separate text encoder' with \"None "
                "(use detailer checkpoint's own)\" and 'Use separate VAE' with "
                "Automatic."
            )
            # As above and in _unloadable_tab_checkpoint: Automatic takes out
            # the main model's VAE files only from a folder named VAE. One
            # kept anywhere else (--vae-dirs) would stay with Automatic too:
            # a VAE file picked in the tab is read after it.
            if own_vae is not None:
                # Already picked, and it fits: what is left is the main
                # model's other files. Automatic here would bring back the
                # main model's VAE, so the VAE choice is not named.
                advice = (
                    "Set the tab's 'Use separate text encoder' to \"None (use "
                    "detailer checkpoint's own)\"; its 'Use separate VAE' "
                    "already has a VAE file of the checkpoint's family."
                )
            for module in ([] if own_vae is not None else used or []):
                kept_facts = _model_file_facts(module) if module in main_modules else None
                where = str(module).replace("\\", "/").lower()
                if (
                    kept_facts and kept_facts[1] is not None
                    and "/vae/" not in where
                    and Path(where).parent.name.lower() != "vae"
                ):
                    which = (
                        f"an {_FAMILY_NAMES.get(tab, tab)} VAE file (4 latent channels)"
                        if _VAE_CHANNELS.get(tab) == 4
                        else "a VAE file of the checkpoint's family"
                    )
                    advice = (
                        f"Pick {which} in the tab's 'Use separate VAE' "
                        "(Automatic would keep the main model's file, which is "
                        "not in a folder named VAE), and set 'Use separate text "
                        "encoder' to \"None (use detailer checkpoint's own)\"."
                    )
            if stuck_vae and has_own and vae_chosen:
                advice = (
                    "The tab's 'Use separate VAE' already has a VAE file of the "
                    "checkpoint's family, but no choice of the tab takes out "
                    f"the main model's VAE file ({', '.join(stuck_vae)}), not in a "
                    "folder named VAE, and the WebUI can read it after the "
                    "tab's. Move it into a folder named VAE (such as "
                    "models/VAE) and pick it again in the WebUI's 'VAE / Text "
                    "Encoder' list: the tab's file then takes its place."
                )
                if "te" in reach:
                    advice += (
                        " Also set the tab's 'Use separate text encoder' to "
                        "\"None (use detailer checkpoint's own)\"."
                    )
            if take_out:
                advice = take_out if only_stuck else f"{advice} {take_out}"
            line = (
                f"[-] ADetailer: tab {n + 1} uses checkpoint {own!a} "
                f"({_FAMILY_NAMES.get(tab, tab)}) but the main model is "
                f"{_FAMILY_NAMES.get(main, main)}, and the pass kept the main "
                f"model's VAE / text encoder files ({', '.join(kept)}): the result "
                f"can be broken or fail. {advice}"
            )
        line = line.encode("ascii", "replace").decode("ascii")
        sys.stderr.write(line + "\n")
        return line
    except Exception:  # noqa: BLE001 — a warning never breaks the pass
        return ""


def _lora_status_note(script) -> str:
    """The answer of "Run ADetailer on an image" repeats, in short, the
    warning of _unapplied_lora_note if the run gave it."""
    if not getattr(script, "_ad_lora_note", ""):
        return ""
    return " ⚠️ A LoRA in the tab's prompt was not applied by the WebUI (see console)."


def _family_status_note(script) -> str:
    """The answer of "Run ADetailer on an image" repeats the warning of
    _warn_other_family_modules, or the skipped tab of
    _unloadable_tab_checkpoint, if the run gave it."""
    if not getattr(script, "_ad_family_note", ""):
        return ""
    if " skipped: its checkpoint " in script._ad_family_note:
        if "choice of the tab takes out" in script._ad_family_note:
            # A file of the main model that no choice of the tab takes out:
            # a choice of the tab alone would not be enough.
            return (
                " ⚠️ The tab was skipped: its checkpoint cannot be loaded with "
                "the VAE file of the pass, and no choice of the tab takes out "
                "some files of the main model. First move them into the folder "
                "the console names and pick them again (see console)."
            )
        if " with the VAE file chosen in the tab " in script._ad_family_note:
            return (
                " ⚠️ The tab was skipped: its checkpoint cannot be loaded with "
                "the VAE file chosen in the tab. Choose another one in Use "
                "separate VAE (see console)."
            )
        if "'Use separate VAE' with Automatic" not in script._ad_family_note:
            # A checkpoint with a 16-channel VAE: Automatic is not its remedy.
            return (
                " ⚠️ The tab was skipped: its checkpoint cannot be loaded with "
                "the main model's VAE file, which the pass would keep. Pick a "
                "VAE file of the checkpoint's family in the tab's Use separate "
                "VAE (see console)."
            )
        return (
            " ⚠️ The tab was skipped: its checkpoint cannot be loaded with the "
            "main model's VAE file, which the pass would keep. Give the tab "
            "its own: Use separate VAE with Automatic (see console)."
        )
    if "could not be loaded" in script._ad_family_note:
        if "choice of the tab takes out" in script._ad_family_note:
            # As the console line says since it tells such files apart.
            return (
                " ⚠️ The tab's checkpoint could not be loaded while the pass "
                "kept the main model's VAE / text encoder files, and no choice "
                "of the tab takes out some of them: if it is of another model "
                "family, move them into the folder the console names and pick "
                "them again (see console)."
            )
        return (
            " ⚠️ The tab's checkpoint could not be loaded while the pass kept "
            "the main model's VAE / text encoder files: if it is of another "
            "model family, give the tab its own (see console)."
        )
    return (
        " ⚠️ The tab's checkpoint is of another model family than the main "
        "model and the pass kept the main model's VAE / text encoder files: "
        "the result can be broken (see console)."
    )


# Forge / Forge Neo: latent channels of the VAE each family's engine builds
# (AutoencoderKL, from the WebUI's own config of the family). A VAE file with
# another number cannot be loaded into it. Only the families checked there.
_VAE_CHANNELS = {
    "sd1": 4, "sd2": 4, "sdxl": 4,
    "flux": 16, "chroma": 16, "zimage": 16, "lumina": 16,
}
# What the header of each model file says (by path, modification time, size).
_FILE_FACTS_SEEN = {}
# The files (by path) whose last header read was a VAE saved with the
# "first_stage_model." prefix of a checkpoint (_model_file_facts gives 0).
_PREFIXED_VAES = set()


def _model_file_facts(path) -> "tuple | None":
    """What the header of a .safetensors / .sft file says, read without
    loading a tensor (8 bytes little-endian with the header's length, then
    JSON with the tensor names and shapes): the family of the checkpoint in it
    ("sd1", "sdxl", "flux", or None when it is not surely one of them, by the
    keys the WebUI itself tells them apart with), and the latent channels of
    the VAE the file gives as a Forge additional module (None without a VAE,
    0 for a VAE of another layout or one saved with the "first_stage_model."
    prefix of a checkpoint). None when the header cannot be read:
    another format (.ckpt, .gguf), no file, a broken one."""
    try:
        import json

        path = str(path)
        if not path.lower().endswith((".safetensors", ".sft")):
            return None
        stat = Path(path).stat()
        seen = (path, stat.st_mtime_ns, stat.st_size)
        if seen in _FILE_FACTS_SEEN:
            return _FILE_FACTS_SEEN[seen]
        if len(_FILE_FACTS_SEEN) >= 64:
            _FILE_FACTS_SEEN.clear()
        _FILE_FACTS_SEEN[seen] = None  # also for a header that cannot be read
        with Path(path).open("rb") as file:
            size = int.from_bytes(file.read(8), "little")
            if not 2 <= size <= min(stat.st_size - 8, 100_000_000):
                return None
            header = json.loads(file.read(size))
        if not isinstance(header, dict):
            return None

        def shape(name: str) -> list:
            entry = header.get(name)
            dims = entry.get("shape") if isinstance(entry, dict) else None
            if isinstance(dims, list) and all(type(d) is int for d in dims):
                return dims
            return []

        # A file with the UNet / transformer alone has bare names: the WebUI
        # adds the prefix (backend.loader.preprocess_state_dict).
        prefix = "model.diffusion_model."
        if not any(str(k).startswith((prefix, "net.")) for k in header):
            prefix = ""
        family = None
        cross = shape(prefix + "input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight")
        first = shape(prefix + "input_blocks.0.0.weight")
        out = shape(prefix + "out.2.weight")
        label = shape(prefix + "label_emb.0.0.weight")
        proj = shape(prefix + "input_blocks.4.1.proj_in.weight")
        flux_marks = (
            prefix + "double_blocks.0.img_attn.norm.key_norm.scale",
            prefix + "double_blocks.0.img_attn.norm.key_norm.weight",
        )
        # Flux.2, Chroma, Lumina 2 / Z-Image, Wan: other engines. A Flux
        # model in Nunchaku (SVDQ) format, which Forge Neo loads with its
        # Flux engine, has other names inside: not read as Flux here.
        not_flux = (
            "double_stream_modulation_img.lin.weight",
            "distilled_guidance_layer.0.norms.0.scale",
            "distilled_guidance_layer.norms.0.scale",
            "cap_embedder.1.weight", "head.modulation",
            "single_transformer_blocks.0.mlp_fc1.qweight",
        )
        if (
            len(cross) == 2 and len(first) == 4 and first[0] == 320
            and len(out) == 4 and out[0] == 4
        ):
            if cross[1] == 2048 and len(label) == 2 and label[1] == 2816 and len(proj) == 2:
                family = "sdxl"
            elif cross[1] == 768 and (prefix + "label_emb.0.0.weight") not in header and len(proj) == 4:
                family = "sd1"
        elif (
            any(mark in header for mark in flux_marks)
            and (prefix + "img_in.weight") in header
            and not any((prefix + name) in header for name in not_flux)
        ):
            family = "flux"

        vae = None
        conv_in = shape("decoder.conv_in.weight")
        _PREFIXED_VAES.discard(path)
        if "first_stage_model.decoder.conv_in.weight" in header:
            _PREFIXED_VAES.add(path)
            # A VAE saved with a checkpoint's prefix: the WebUI lays it over
            # the VAE of an SD 1.5 / SDXL checkpoint, whatever VAE file came
            # before it (backend.loader.replace_state_dict, "VAE format 0").
            vae = 0
        elif "decoder.conv_in.weight" in header:
            vae = conv_in[1] if len(conv_in) == 4 else 0
        elif "decoder.middle.0.residual.0.gamma" in header:
            vae = 0
        _FILE_FACTS_SEEN[seen] = (family, vae)
        return _FILE_FACTS_SEEN[seen]
    except Exception:  # noqa: BLE001 — unknown, never an error
        return None


def _unloadable_tab_checkpoint(p, args: ADetailerArgs, n: int, override) -> str:
    """Forge / Forge Neo, before a pass of tab ``n``: the console line that
    says the tab is skipped, when the checkpoint of its pass cannot be loaded
    with the VAE file the pass would give it; "" otherwise, also when unsure.
    That file is one of the main model's that a tab with its own checkpoint
    would keep, or the one chosen in the tab's 'Use separate VAE', for the
    tab's own checkpoint or, without one, for the main checkpoint (which the
    WebUI loads again with the tab's files). The WebUI replaces the
    checkpoint's VAE with that file and builds the VAE of the checkpoint's
    family: with another number of latent channels (4 for SD 1.5 / SDXL, 16
    for Flux) the load fails, the WebUI is left without a model and the whole
    generation fails with it. Decided on the files' headers and, for a file
    kept from the main model, on the family of that model, learnt while it
    was loaded (before its first load: read from the header of its file, and
    then every file must be readable): nothing is loaded or unloaded here.
    The line is written once per generation and tab, in the console and in
    the WebUI's notes under the results."""
    try:
        own = _own_checkpoint(args)
        override = override if isinstance(override, dict) else {}
        # Forge / Forge Neo only: the other WebUIs have no such parameters.
        params = modules.sd_models.model_data.forge_loading_parameters
        main = _main_model_family()
        # Whether the main model was loaded with its files in this session.
        learnt = bool(main)
        if own is not None:
            # The host drops a checkpoint it cannot find: then the main one runs.
            if override.get("sd_model_checkpoint") != own:
                return ""
            info = modules.sd_models.checkpoint_aliases.get(own)
            facts = _model_file_facts(getattr(info, "filename", None))
        elif "sd_model_checkpoint" in override or "forge_additional_modules" not in override:
            # The hires fix checkpoint: not checked. The main checkpoint with
            # the main model's own files: nothing is loaded again.
            return ""
        else:
            # The main checkpoint, loaded again with the files of the tab.
            facts = _model_file_facts(
                getattr(params.get("checkpoint_info"), "filename", None)
            )
            if facts and main and facts[0] != main:
                return ""
        tab = facts[0] if facts else None
        tab_channels = _VAE_CHANNELS.get(tab)
        if not tab_channels:
            return ""
        if not main:
            # Not yet ("Run ADetailer on an image" right after the WebUI
            # started): the header of the main checkpoint's file says its
            # family as surely as the tab's own does.
            facts = _model_file_facts(
                getattr(params.get("checkpoint_info"), "filename", None)
            )
            main = facts[0] if facts else None
        main_channels = _VAE_CHANNELS.get(main)
        main_modules = list(getattr(shared.opts, "forge_additional_modules", []) or [])
        used = override.get("forge_additional_modules", main_modules)
        kept_vae = own_vae = own_channels = None
        for module in used or []:
            kept = module in main_modules
            facts = _model_file_facts(module)
            if facts is None:
                # Not readable. One of the main model's files changes nothing
                # when that model is of a family with other channels: it
                # loaded with the file, so a VAE in it has its channels. Any
                # other file could hold a VAE the checkpoint loads with.
                if (
                    not kept or not learnt
                    or not main_channels or main_channels == tab_channels
                ):
                    return ""
            elif facts[1] is not None:
                # In any order of the files: every VAE among them has other
                # channels than the checkpoint's family; one kept from the
                # main model, the channels that model was loaded with.
                if facts[1] <= 0 or facts[1] == tab_channels:
                    return ""
                if not kept:
                    own_vae, own_channels = module, facts[1]
                elif facts[1] != main_channels:
                    return ""
                else:
                    kept_vae = module
        if kept_vae is None and own_vae is None:
            return ""
        # The main model's files kept that no choice of the tab takes out,
        # by their folder (as _forge_wanted_modules tells them). A choice of
        # the tab alone could take the skip away while such a file stays:
        # Forge Neo reads the files sorted by path, so it can read it after
        # the tab's, the load fails and the whole generation with it. The
        # line then says first to move it, as _warn_other_family_modules does.
        # Only for a checkpoint of another family than the main model: one of
        # the same family loads with those files (a text encoder of the main
        # model is its own, and "None" would take it out and fail the pass),
        # so the remedy is the tab's choice alone.
        stuck_vae, take_out = [], ""
        if main and tab != main:
            stuck_vae, _stuck_other, take_out = _stuck_main_files(
                [m for m in used or [] if m in main_modules]
            )
        if own_vae is not None:
            # Chosen in the tab: the remedy is another choice there. Automatic
            # only for a family whose checkpoints hold a VAE of their own.
            name = _FAMILY_NAMES.get(tab, tab)
            advice = (
                f"Choose a VAE file for {name} ({tab_channels} latent channels) "
                "in the tab's 'Use separate VAE'"
                + (", or Automatic for the checkpoint's own." if tab_channels == 4 else ".")
            )
        elif tab_channels == 16:
            # Not Automatic: a checkpoint of these families is often the
            # transformer alone, and without a VAE file, or with "None" for
            # the text encoders, its load fails just the same.
            advice = (
                f"Pick a {_FAMILY_NAMES.get(tab, tab)} VAE file (16 latent "
                "channels, such as ae.safetensors) in the tab's 'Use separate "
                "VAE'. A checkpoint file without text encoders inside also "
                "needs its family's, and a tab can pick only one file: use "
                "a checkpoint that holds them."
            )
        else:
            advice = (
                "Give the tab its own: 'Use separate VAE' with Automatic and "
                "'Use separate text encoder' with \"None (use detailer "
                "checkpoint's own)\"."
            )
            # Automatic takes out the main model's VAE files that
            # _forge_wanted_modules tells by their folder ("VAE"). One kept
            # anywhere else (--vae-dirs) would stay, and the tab would still
            # be skipped: a VAE file picked in the tab is read after it.
            where = str(kept_vae).replace("\\", "/").lower()
            if (
                not stuck_vae
                and "/vae/" not in where
                and Path(where).parent.name.lower() != "vae"
            ):
                advice = (
                    f"Pick an {_FAMILY_NAMES.get(tab, tab)} VAE file (4 latent "
                    "channels) in the tab's 'Use separate VAE' (Automatic would "
                    "keep the main model's file, which is not in a folder named "
                    "VAE), and set 'Use separate text encoder' to \"None (use "
                    "detailer checkpoint's own)\"."
                )
        if stuck_vae or take_out:
            first = f"First {_MOVE_MAIN_VAE}: {_NO_CHOICE_TAKES_OUT_VAE}" if stuck_vae else ""
            advice = " ".join(
                text for text in (first, take_out, f"Then {advice[0].lower()}{advice[1:]}") if text
            )
        if own_vae is None:
            line = (
                f"[-] ADetailer: tab {n + 1} skipped: its checkpoint {own!a} "
                f"({_FAMILY_NAMES.get(tab, tab)}) cannot be loaded with the main "
                f"model's ({_FAMILY_NAMES.get(main, main)}) VAE file "
                f"({Path(str(kept_vae)).name}), which the pass would keep, and the "
                f"whole generation would fail with it. {advice}"
            )
        else:
            name = _FAMILY_NAMES.get(tab, tab)
            which = f"{own!a} ({name})" if own is not None else f"(the main one, {name})"
            line = (
                f"[-] ADetailer: tab {n + 1} skipped: its checkpoint {which} "
                "cannot be loaded with the VAE file chosen in the tab "
                f"({Path(str(own_vae)).name}: {own_channels} latent channels), "
                f"and the whole generation would fail with it. {advice}"
            )
        line = line.encode("ascii", "replace").decode("ascii")
        warned = getattr(p, "_ad_family_warned", None)
        if not isinstance(warned, set):
            warned = set()
            p._ad_family_warned = warned
        if n not in warned:
            warned.add(n)
            sys.stderr.write(line + "\n")
            # And in the WebUI's own notes under the results of txt2img and
            # img2img, where the picture came out without the tab's work and
            # only the console said why. Once too: the next pictures of the
            # generation do not repeat it.
            try:
                p.comment(line[len("[-] "):])
            except Exception:  # noqa: BLE001 — the note must never cost the skip
                pass
        return line
    except Exception:  # noqa: BLE001 — in doubt the pass runs, as before
        return ""


def _is_forge_modules() -> bool:
    """True on Forge / Forge Neo, where VAE + text encoders are unified into the
    ``forge_additional_modules`` opts list (so the classic ``sd_vae`` key is
    deprecated there)."""
    try:
        return "forge_additional_modules" in shared.opts.data
    except Exception:  # noqa: BLE001
        return False


def _lora_names() -> list[str]:
    """The LoRA names the WebUI lists now, for the panel's subject guide.

    The built-in LoRA extension of AUTOMATIC1111, Forge, Forge Neo and
    reForge is the module ``networks``, with ``available_networks`` keyed by
    the name a ``<lora:name:weight>`` tag takes. Found in sys.modules, never
    imported, and only read (no disk scan). Without it, or with another
    module of that name, the list is empty. Never raises."""
    try:
        available = getattr(sys.modules.get("networks"), "available_networks", None)
        if not isinstance(available, dict):
            return []
        return [name for name in list(available) if isinstance(name, str) and name]
    except Exception:  # noqa: BLE001 — a guide's menu is not worth an error
        return []


def _lora_aliases() -> dict[str, str]:
    """The other names a ``<lora:name:weight>`` tag can take on this WebUI,
    for the subject guide: the keys of ``available_network_aliases`` of the
    module ``networks`` (a LoRA's alias, by default the name written in its
    file), without the ones the WebUI refuses as an alias because two files
    share them (``forbidden_network_aliases``, lower case). The guide does
    not warn about such a name. Each with the name of the file it stands for
    (``.name`` of the LoRA it gives, the key of ``available_networks``), or
    itself when the WebUI does not tell it: the guide then knows that an
    alias and the file name are one LoRA. Only read; without them, empty.
    Never raises."""
    try:
        module = sys.modules.get("networks")
        aliases = getattr(module, "available_network_aliases", None)
        if not isinstance(aliases, dict):
            return {}
        forbidden = getattr(module, "forbidden_network_aliases", None)
        if not isinstance(forbidden, (dict, set, frozenset, list, tuple)):
            forbidden = ()
        found = {}
        for name in list(aliases):
            if isinstance(name, str) and name and name.lower() not in forbidden:
                file = getattr(aliases.get(name), "name", None)
                found[name] = file if isinstance(file, str) and file else name
        return found
    except Exception:  # noqa: BLE001 — then the guide compares with the list alone
        return {}


def _reads_lyco_tags() -> bool:
    """True when this WebUI surely reads a ``<lyco:name:weight>`` tag as a
    LoRA tag, for the subject guide: AUTOMATIC1111 (and reForge) registers
    "lyco" as another name of the LoRA network in ``modules.extra_networks``;
    Forge and Forge Neo do not, and skip such a tag. Found in sys.modules, as
    _repeated_lora_note asks it, and only read. False when it cannot tell.
    Never raises."""
    try:
        host = sys.modules.get("modules.extra_networks")
        known = {**host.extra_network_aliases, **host.extra_network_registry}
        return known.get("lora") is not None and known.get("lyco") is known["lora"]
    except Exception:  # noqa: BLE001 — unknown: the guide tells the lyco tag
        return False


def _sort_order_settings() -> tuple[Any, Any]:
    """Settings > ADetailer "Sort bounding boxes by" and "More sort orders",
    as sort_bboxes reads them. Only read: the subject guide's status says
    when the detections will not be taken from left to right."""
    return (
        opts.data.get("ad_bbox_sortby", BBOX_SORTBY[0]),
        opts.data.get("ad_bbox_sortby_more", BBOX_SORTBY_MORE[0]),
    )


def _get_forge_text_encoders() -> list:
    """Text-encoder module names for the per-pass "separate text encoder" option:
    the files in a folder named text_encoder and, when the WebUI tells which
    ones are VAEs, all the others too (``--text-encoder-dirs`` takes any folder,
    such as ComfyUI's ``clip``).
    Forge / Forge Neo only; returns ``[]`` everywhere else so the dropdown only
    offers the pass-through / "None" choices. Fully guarded (never raises)."""
    names: list = []
    try:
        from modules.sd_vae import vae_dict as vaes
    except Exception:  # noqa: BLE001 — unknown: by the folder alone
        vaes = None
    try:
        import modules_forge.main_entry as _fme  # Forge / Forge Neo only

        module_list = getattr(_fme, "module_list", None)
        if isinstance(module_list, dict):
            for name, path in module_list.items():
                folder = _main_file_folder(path)
                if folder == "te" or (
                    not folder and isinstance(vaes, dict) and name not in vaes
                ):
                    names.append(str(name))
    except Exception:  # noqa: BLE001 — not Forge, or the API differs
        names = []

    if not names:
        try:
            te_dir = Path(paths.models_path) / "text_encoder"
            if te_dir.is_dir():
                names = sorted(
                    f.name
                    for f in te_dir.iterdir()
                    if f.suffix.lower()
                    in {".safetensors", ".pt", ".ckpt", ".bin", ".gguf"}
                )
        except Exception:  # noqa: BLE001
            names = []
    return names


def _forge_wanted_modules(args: ADetailerArgs, base: "list | None" = None) -> "list | None":
    """Target ``forge_additional_modules`` for this detailer pass, or ``None`` if
    not on Forge / nothing to change. Forge unifies VAE + text encoders into one
    module list; start from the live list (or ``base``, the hires fix modules)
    and swap only the requested pieces."""
    te_choice = args.ad_text_encoder
    want_te = bool(
        args.ad_use_text_encoder and te_choice and te_choice != "Use same text encoder"
    )
    # "None" keeps the main VAE here: without it a checkpoint that has none inside
    # (most Flux files) does not load. "Automatic" takes it out.
    want_vae = bool(
        args.ad_use_vae
        and args.ad_vae
        and args.ad_vae not in ("None", "Use same VAE")
    )
    if not (want_te or want_vae):
        return None

    try:
        import modules_forge.main_entry as _fme  # Forge only
    except Exception:  # noqa: BLE001
        return None

    if base is None:
        base = list(getattr(shared.opts, "forge_additional_modules", []) or [])
    else:
        base = list(base)
    module_list = getattr(_fme, "module_list", {}) or {}

    def _resolve(name: str):
        if name in module_list:
            return module_list[name]
        for _n, _pth in module_list.items():
            if _n == name or str(_pth) == name or Path(str(_pth)).name == name:
                return _pth
        print(
            f"[-] ADetailer: text-encoder/VAE '{name}' not found in Forge's "
            f"module list; the detailer step keeps the base module for that slot.",
            file=sys.stderr,
        )
        return None

    def _is_te(path: str) -> bool:
        p = str(path).replace("\\", "/").lower()
        return "text_encoder" in p or "text encoder" in p

    def _is_vae(path: str) -> bool:
        p = str(path).replace("\\", "/").lower()
        return "/vae/" in p or Path(p).parent.name.lower() == "vae"

    result = list(base)

    if want_te:
        # "None (...)" drops the TE with no replacement; a real name is added.
        if str(te_choice).startswith("None"):
            result = [m for m in result if not _is_te(str(m))]
        else:
            resolved = _resolve(te_choice)
            if resolved:
                result = [m for m in result if not _is_te(str(m))]
                # A main one in a folder with another name is still there.
                if str(resolved) not in map(str, result):
                    result.append(resolved)

    if want_vae:
        if args.ad_vae == "Automatic":
            # A dropdown choice, not a file: drop the base VAE so the detailer
            # checkpoint uses its own, as "Automatic" does on AUTOMATIC1111.
            result = [m for m in result if not _is_vae(str(m))]
        else:
            resolved = _resolve(args.ad_vae)
            if resolved:
                result = [m for m in result if not _is_vae(str(m))]
                result.append(resolved)

    if sorted(map(str, result)) == sorted(map(str, base)):
        return None
    return result


def on_after_component(component, **_kwargs):
    global txt2img_submit_button, img2img_submit_button
    global txt2img_prompt_box, img2img_prompt_box
    if getattr(component, "elem_id", None) == "txt2img_generate":
        txt2img_submit_button = component
        return

    if getattr(component, "elem_id", None) == "img2img_generate":
        img2img_submit_button = component
        return

    # The main prompt boxes, for the subject guide: an input of its button,
    # so that it can tell when a LoRA is in the main prompt too. Never an
    # output. A WebUI without these ids leaves them None.
    if getattr(component, "elem_id", None) == "txt2img_prompt":
        txt2img_prompt_box = component
        return

    if getattr(component, "elem_id", None) == "img2img_prompt":
        img2img_prompt_box = component


def _reset_adetailer_settings() -> str:
    """Reset every option registered under the ADetailer Settings section
    back to its declared default.

    Walks `shared.opts.data_labels` once and resets only entries whose
    section identifier matches `("ADetailer", ADETAILER)` — so unrelated
    options (sd_model_checkpoint, sampler choices, etc.) are left alone.

    Returns a short human-readable status string. The click handler ignores
    the return value (the page reload that follows wipes the gradio state
    anyway) but we keep it for log readability.
    """
    reset_count = 0
    skipped_count = 0
    for key, info in list(shared.opts.data_labels.items()):
        # Skip entries that aren't ours (e.g. core/other-extension settings).
        if not info.section or info.section[0] != "ADetailer":
            continue
        # Skip non-savable entries (HTML/divider rows, the reset button itself).
        if getattr(info, "do_not_save", False):
            skipped_count += 1
            continue
        try:
            current = shared.opts.data.get(key, info.default)
            if current == info.default:
                continue  # already at default
            # `run_callbacks=False`: defaults are inert; we don't want side
            # effects (e.g. reload prompts) firing for every key we touch.
            if shared.opts.set(key, info.default, run_callbacks=False):
                reset_count += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[ADetailer] reset: skipped '{key}' ({exc})")

    try:
        shared.opts.save(shared.config_filename)
    except Exception as exc:  # noqa: BLE001
        print(f"[ADetailer] reset: save failed ({exc})")
        return f"Reset {reset_count} options (save failed: {exc})"

    print(
        f"[ADetailer] reset complete - {reset_count} option(s) restored to "
        f"defaults ({skipped_count} skipped)."
    )
    return f"Reset {reset_count} option(s) to defaults."


def _make_reset_settings_button(**kwargs):  # noqa: ANN003
    """Component factory for the 'Reset ADetailer settings' button.

    Forge Neo's Settings page builds widgets via `comp(label=..., value=...,
    elem_id=..., **args)` — `gr.Button` doesn't accept a `label` kwarg, so
    we drop it here and use the OptionInfo `default` as the visible button
    text. The click handler runs the Python reset and triggers a full page
    reload so every Settings widget re-reads its (now-default) value from
    `shared.opts`.

    The browser-side `confirm()` gates the destructive action. Gradio calls
    Python with whatever the JS callback returns, so returning a value can't
    cancel it: on Cancel the callback throws instead, which rejects its
    promise before Gradio sends the request (no Python invocation, no reload).
    """
    elem_id = kwargs.pop("elem_id", "setting_ad_reset_button")
    label_text = kwargs.pop("value", None) or kwargs.pop("label", None) or (
        "🔄 Reset ADetailer settings to defaults"
    )
    btn = gr.Button(
        value=label_text,
        elem_id=elem_id,
        elem_classes=["ad-settings-reset-btn"],
        variant="stop",
    )
    btn.click(
        fn=_reset_adetailer_settings,
        inputs=[],
        outputs=[],
        _js=(
            "() => {"
            "  if (!confirm('Reset ALL ADetailer settings to their defaults?"
            "\\n\\nThis cannot be undone. The page will reload after reset.')) {"
            "    throw new Error('ADetailer reset cancelled'); "
            "  }"
            "  setTimeout(() => { location.reload(); }, 800);"
            "  return [];"
            "}"
        ),
    )
    return btn


def on_ui_settings():
    section = ("ADetailer", ADETAILER)
    shared.opts.add_option(
        "ad_max_models",
        shared.OptionInfo(
            default=4,
            label="Max tabs",
            component=gr.Slider,
            component_args={"minimum": 1, "maximum": 15, "step": 1},
            section=section,
        ).needs_reload_ui(),
    )

    shared.opts.add_option(
        "ad_show_guide_tab",
        shared.OptionInfo(
            default=False,
            label="Show the ADetailer Guide tab (top tab bar)",
            component=gr.Checkbox,
            section=section,
        )
        .info("Adds a '📖 ADetailer Guide' tab next to Settings with the full option reference")
        .needs_reload_ui(),
    )

    shared.opts.add_option(
        "ad_verbose_log",
        shared.OptionInfo(
            default=False,
            label="Verbose diagnostic log",
            component=gr.Checkbox,
            section=section,
        ).info(
            "Prints an ordered block to the console for every pass: all per-tab "
            "settings, what was detected (class / confidence / mask size), the "
            "resolved prompt for each region, and timings + VRAM. Off by default"
        ),
    )

    shared.opts.add_option(
        "ad_extra_models_dir",
        shared.OptionInfo(
            default="",
            label="Extra paths to scan adetailer models separated by vertical bars(|)",
            component=gr.Textbox,
            # As the WebUI's own folders: hidden and refused by the WebUI's
            # setter on a WebUI started with --hide-ui-dir-config.
            component_args=getattr(shared, "hide_dirs", None),
            section=section,
        )
        .info("eg. path\\to\\models|C:\\path\\to\\models|another/path/to/models")
        .needs_reload_ui(),
    )

    shared.opts.add_option(
        "ad_save_images_dir",
        shared.OptionInfo(
            default="",
            label="Output directory for adetailer images",
            component=gr.Textbox,
            component_args=getattr(shared, "hide_dirs", None),
            section=section,
        ),
    )

    shared.opts.add_option(
        "ad_save_previews",
        shared.OptionInfo(default=False, label="Save mask previews", section=section),
    )

    shared.opts.add_option(
        "ad_gallery_previews",
        shared.OptionInfo(
            default=False,
            label="Show detection previews in the results gallery",
            section=section,
        ).info(
            "Adds the picture with the detection boxes of every ADetailer pass after the generated images, with the parameters of its image, up to 32 per generation. They are not saved to disk and API responses do not include them. They are not shown while a script of the Script menu is selected"
        ),
    )

    shared.opts.add_option(
        "ad_hide_live_preview_boxes",
        shared.OptionInfo(
            default=False,
            label="Hide detection boxes from the live preview",
            section=section,
        ).info(
            "While ADetailer works, the live preview no longer shows the picture with the boxes it detected; it keeps its last picture until the inpainting steps replace it. The Detection preview button and 'Save mask previews' are not affected"
        ),
    )

    shared.opts.add_option(
        "ad_save_inpaint_masks",
        shared.OptionInfo(
            default=False, label="Save inpaint masks", section=section
        ).info(
            "Saves the black and white mask each region is inpainted with, after every mask setting. Files use suffix '-ad-mask-N-K' (tab N, K-th region inpainted)"
        ),
    )

    shared.opts.add_option(
        "ad_match_region_colors",
        shared.OptionInfo(
            default=False,
            label="Match the colors of each inpainted region to the picture",
            section=section,
        ).info(
            "After each region is inpainted, its colors are matched to the same area of the picture before the pass, as 'Apply color correction to img2img results' does, but only for ADetailer. Helps when a face comes out with another tint"
        ),
    )

    shared.opts.add_option(
        "ad_region_opacity",
        shared.OptionInfo(
            default=100,
            label="Detailed region opacity",
            component=gr.Slider,
            component_args={"minimum": 0, "maximum": 100, "step": 1},
            section=section,
        ).info(
            "How much of each inpainted region is kept, in percent. 100 = the full result, as usual; lower values mix it with the picture before that region, for a softer change"
        ),
    )

    shared.opts.add_option(
        "ad_save_images_before",
        shared.OptionInfo(
            default=False, label="Save images before ADetailer", section=section
        ),
    )

    shared.opts.add_option(
        "ad_save_intermediate_steps",
        shared.OptionInfo(
            default=False,
            label="Save intermediate step images (one per tab pass)",
            section=section,
        ).info(
            "When enabled, save the image after each ADetailer tab completes — so you keep a copy after the 1st pass (e.g. face), another after the 2nd (e.g. hands), and so on. Useful for rolling back when the last pass spoils something. Files use suffix '-ad-step-N'."
        ),
    )

    shared.opts.add_option(
        "ad_manual_mode",
        shared.OptionInfo(
            default=False,
            label="Manual mode — don't auto-run ADetailer after generation",
            section=section,
        ).info(
            "When enabled, ADetailer no longer runs automatically after each generation. The image goes straight to the gallery untouched. To apply ADetailer to a finished image, use 'Run ADetailer on an image' in any ADetailer tab, which works while this option is on, or send the image to img2img and disable this option. Useful when you want to review the generated image first and only run ADetailer on the ones worth refining."
        ),
    )

    shared.opts.add_option(
        "ad_apply_prompt_from_image",
        shared.OptionInfo(
            default=False,
            label="Run ADetailer on an image uses the prompt saved in the image",
            section=section,
        ).info(
            "For every picture of 'Run ADetailer on an image', also in a folder batch, the main prompt and negative prompt become the ones the WebUI saved in that picture, so an empty tab prompt or [PROMPT] reuses them as in a normal generation. Only the two prompts are taken, not the seed, sampler or size. A picture without saved parameters, or pasted from the clipboard, keeps an empty main prompt. Off = the main prompt is always empty"
        ),
    )

    shared.opts.add_option(
        "ad_apply_keep_transparency",
        shared.OptionInfo(
            default=False,
            label="Run ADetailer on an image and Skip img2img keep the transparency of the picture",
            section=section,
        ).info(
            "For a picture with transparent parts, such as a character on an empty background, also in a folder batch, the result gets the picture's transparency back. The same in the img2img tab with ADetailer's Skip img2img ticked, also in its Batch tab; on Forge Neo, a Batch tab file whose sides are not multiples of the WebUI's Resolution Step setting (64 by default) is resized by the WebUI first and comes out without its transparency. ADetailer still works on the picture with its transparent parts filled with the img2img background color. The saved file keeps the transparency only in a file format that has it, such as PNG: a JPEG has none, and AUTOMATIC1111 also saves WebP without it. Off = the transparent parts stay filled"
        ),
    )

    shared.opts.add_option(
        "ad_only_selected_scripts",
        shared.OptionInfo(
            default=True,
            label="Apply only selected scripts to ADetailer",
            section=section,
        ),
    )

    textbox_args = {
        "placeholder": "comma-separated list of script names",
        "interactive": True,
    }

    shared.opts.add_option(
        "ad_script_names",
        shared.OptionInfo(
            default=SCRIPT_DEFAULT,
            label="Script names to apply to ADetailer (separated by comma)",
            component=gr.Textbox,
            component_args=textbox_args,
            section=section,
        ),
    )

    shared.opts.add_option(
        "ad_bbox_sortby",
        shared.OptionInfo(
            default="None",
            label="Sort bounding boxes by",
            component=gr.Radio,
            component_args={"choices": BBOX_SORTBY},
            section=section,
        ),
    )

    shared.opts.add_option(
        "ad_bbox_sortby_more",
        shared.OptionInfo(
            default="Off",
            label="More sort orders (overrides Sort bounding boxes by)",
            component=gr.Radio,
            component_args={"choices": BBOX_SORTBY_MORE},
            section=section,
        ).info(
            "Any choice other than Off is used instead of 'Sort bounding boxes by', for example to give the first part of a [SEP] prompt to the face on the right. Off keeps 'Sort bounding boxes by'"
        ),
    )

    shared.opts.add_option(
        "ad_drop_overlapping_detections",
        shared.OptionInfo(
            default=0.0,
            label="Drop overlapping detections (max overlap, 0 = off)",
            component=gr.Slider,
            component_args={"minimum": 0.0, "maximum": 0.95, "step": 0.05},
            section=section,
        ).info(
            "When two detections of the same class overlap more than this (intersection over union), only the more confident one is inpainted, so the same face found twice is not inpainted twice. A much smaller box inside a bigger one, like the eyes in a face, is kept. 0 = off; about 0.4 to 0.6 = recommended (the built-in YOLO detectors already drop same-class boxes overlapping more than 0.7)"
        ),
    )

    shared.opts.add_option(
        "ad_same_seed_for_each_tab",
        shared.OptionInfo(
            default=False,
            label="Use same seed for each tab in adetailer",
            section=section,
        ),
    )

    shared.opts.add_option(
        "ad_dynamic_denoise_power",
        shared.OptionInfo(
            default=0,
            label="Power scaling for dynamic denoise strength based on bounding box size",
            component=gr.Slider,
            component_args={"minimum": -10, "maximum": 10, "step": 0.01},
            section=section,
        ).info(
            "Smaller areas get higher denoising, larger areas less. Maximum denoise strength is set by 'Inpaint denoising strength'. 0 = disabled; 1 = linear; 2-4 = recommended"
        ),
    )

    shared.opts.add_option(
        "ad_match_inpaint_bbox_size",
        shared.OptionInfo(
            default=InpaintBBoxMatchMode.OFF.value,  # Off
            component=gr.Radio,
            component_args={"choices": INPAINT_BBOX_MATCH_MODES},
            label="Try to match inpainting size to bounding box size, if 'Use separate width/height' is not set",
            section=section,
        ).info(
            "Strict is for SDXL only, and matches exactly to trained SDXL resolutions. Free works with any model, but will use potentially unsupported dimensions. 1 megapixel works with any model: about 1024x1024 pixels with the shape of the box (from 1:4 to 4:1), sides in multiples of 64, made for SDXL, Flux and newer models; with SD1.5 models it takes about four times the time and video memory."
        ),
    )

    shared.opts.add_option(
        "ad_max_inpaint_side",
        shared.OptionInfo(
            default=0,
            label="Max inpaint size, pixels per side (0 = no limit)",
            component=gr.Slider,
            component_args={"minimum": 0, "maximum": 4096, "step": 64},
            section=section,
        ).info(
            "With 'Inpaint only masked' and without 'Use separate width/height', a region whose inpaint size would have a side longer than this is inpainted smaller, with the same shape, so 'Scale inpaint to bbox' on a large detection does not run out of video memory. 0 = no limit"
        ),
    )

    shared.opts.add_option(
        "ad_crop_upscaler",
        shared.OptionInfo(
            default=AD_CROP_UPSCALER_WEBUI,
            label="Upscaler for ADetailer's inpaint area",
            component=gr.Dropdown,
            component_args=_crop_upscaler_choices,
            section=section,
        ).info(
            "Enlarges the area ADetailer inpaints when it is smaller than the inpaint size (the crop of 'Inpaint only masked', or the whole picture with a larger 'Use separate width/height'), and with 'Inpaint only masked' the result back to the crop's size when the crop is bigger. The first choice uses the WebUI's 'Upscaler for img2img', as before"
        ),
    )

    shared.opts.add_option(
        "ad_hires_checkpoint",
        shared.OptionInfo(
            default=False,
            label="With hires fix, detail with the hires checkpoint",
            section=section,
        ).info(
            "When txt2img uses hires fix with a 'Hires checkpoint' other than 'Use same checkpoint', the tabs without their own checkpoint detail the upscaled picture with that hires checkpoint instead of the main one. On Forge and Forge Neo its hires VAE / text encoder choices come with it, and a tab's own VAE or text encoder still replaces them. Tabs with their own checkpoint keep it. No effect without hires fix, in img2img and in 'Run ADetailer on an image'. Off = the main checkpoint, as before"
        ),
    )

    # Fork addition: persist last-used widget values across WebUI restarts.
    shared.opts.add_option(
        "ad_remember_last_settings",
        shared.OptionInfo(
            default=True,
            label="Remember last-used settings between restarts",
            section=section,
        ).info(
            "When enabled, ADetailer's tab settings (detector, prompts, denoise, padding, etc.) are saved on every Generate click and restored at the next WebUI start. Cache file: extensions/&lt;this-extension&gt;/user_state.json. Disable to always start with the extension's defaults."
        ),
    )

    # Fork addition (F916): start with the main panel switched on. Applied in
    # on_ui_tabs by aaaaaa.ui.apply_enable_at_startup (see there for the order
    # with Settings > Defaults and the API).
    shared.opts.add_option(
        "ad_enable_at_startup",
        shared.OptionInfo(
            default="Off",
            label="Enable ADetailer at startup",
            component=gr.Radio,
            component_args={"choices": list(ENABLE_AT_STARTUP_CHOICES)},
            section=section,
        )
        .info(
            "Starts the ADetailer panel already switched on in the chosen tabs. Off keeps the WebUI's own Settings > Defaults. Any other choice wins over Defaults for the on or off state of those tabs. API requests are not affected"
        )
        .needs_reload_ui(),
    )

    # Fork addition: small divider + helper text before the reset button so
    # users understand what the destructive control below does. Both rows are
    # `do_not_save=True` already (OptionHTML/OptionDiv set the flag in their
    # ctor), so they don't add anything to the saved config.
    #
    # COMPATIBILITY (issue #2): `OptionDiv` is a Forge / Forge Neo class;
    # A1111 vanilla's `modules.options` doesn't ship it (A1111 1.10 does ship
    # `OptionHTML`). Guard both so the extension still loads on any host — on
    # A1111 we simply skip the cosmetic divider; the help block and the Reset
    # button itself (a plain `OptionInfo`, below) still register and work.
    #
    # CRITICAL (Forge): `OptionDiv` / `OptionHTML` do NOT set `.section` in
    # their ctor (only `OptionInfo.__init__` accepts a `section` kwarg), so
    # `opts.reorder()` would crash on `item.section[1]` at startup. Set the
    # section manually right after construction.
    if OptionDiv is not None:
        reset_divider = OptionDiv()
        reset_divider.section = section
        shared.opts.add_option("ad_reset_divider", reset_divider)

    _OptionHTML = getattr(shared, "OptionHTML", None)
    if _OptionHTML is not None:
        reset_help = _OptionHTML(
            "Reset ADetailer settings — restores every option on this "
            "page (max tabs, save paths, bbox sort, manual mode, remember-last, "
            "etc.) to the value declared in the extension's source. Per-tab "
            "widget values saved in user_state.json are kept. To reset them, "
            "use Reset in the ADetailer panel; with Remember last-used settings "
            "enabled, the defaults are saved on the next Generate click."
        )
        reset_help.section = section
        shared.opts.add_option("ad_reset_info", reset_help)
    # The button itself. `OptionInfo` is used directly (not OptionHTML) so we
    # control `do_not_save` and pass our factory as `component`. The default
    # value doubles as the visible button label inside `_make_reset_settings_button`.
    reset_info = shared.OptionInfo(
        default="🔄 Reset ADetailer settings to defaults",
        label="",
        component=_make_reset_settings_button,
        section=section,
    )
    # Critical: without this, the framework would try to save a "string"
    # value for the button on every Settings → Apply, and on reload it would
    # restore that string as the button's label, gradually drifting from the
    # source-defined text. `do_not_save` also short-circuits `opts.set()`.
    reset_info.do_not_save = True
    shared.opts.add_option("ad_reset_button", reset_info)


# xyz_grid


class PromptSR(NamedTuple):
    s: str
    r: str
    # Set by the "(AD 1st and main prompt)" axis, which also replaced it in
    # the main prompt.
    main: bool = False


def set_value(p, x: Any, xs: Any, *, field: str, tab: int = 0):
    if tab:
        # The axes of the 2nd tab on: kept by the tab's index (1 = 2nd), the
        # 1st tab's dict below stays as it was.
        if not hasattr(p, "_ad_xyz_tabs"):
            p._ad_xyz_tabs = {}
        values = p._ad_xyz_tabs.setdefault(tab, {})
    else:
        if not hasattr(p, "_ad_xyz"):
            p._ad_xyz = {}
        values = p._ad_xyz
    values[field] = x
    # A tab uses its own steps, CFG scale, sampler, scheduler or noise
    # multiplier only with its "Use separate ..." box ticked: an axis for one
    # of them ticks it for the cell, or every cell of the grid came out the
    # same (get_args keeps the main sampler or scheduler for the other half).
    use = {
        "ad_steps": "ad_use_steps",
        "ad_cfg_scale": "ad_use_cfg_scale",
        "ad_sampler": "ad_use_sampler",
        "ad_scheduler": "ad_use_sampler",
        "ad_noise_multiplier": "ad_use_noise_multiplier",
    }.get(field)
    if use:
        values[use] = True


def set_enable(p, x: Any, xs: Any):
    # "[ADetailer] Enable": switches ADetailer on or off for this cell,
    # whatever its checkbox says, to compare with and without it.
    p._ad_xyz_enable = str(x).strip().lower() in ("true", "1", "yes", "on")


def search_and_replace_prompt(p, x: Any, xs: Any, replace_in_main_prompt: bool):
    if replace_in_main_prompt:
        p.prompt = p.prompt.replace(xs[0], x)
        p.negative_prompt = p.negative_prompt.replace(xs[0], x)

    if not hasattr(p, "_ad_xyz_prompt_sr"):
        p._ad_xyz_prompt_sr = []
    p._ad_xyz_prompt_sr.append(PromptSR(s=xs[0], r=x, main=replace_in_main_prompt))


def make_axis_on_xyz_grid():
    xyz_grid = None
    for script in scripts.scripts_data:
        if script.script_class.__module__ == "xyz_grid.py":
            xyz_grid = script.module
            break

    if xyz_grid is None:
        return

    model_list = _XYZ_MODEL_LIST
    model_list[:] = ["None", *model_mapping.keys()]
    xyz_samplers = [sampler.name for sampler in all_samplers]
    xyz_schedulers = [scheduler.label for scheduler in schedulers]

    axis = [
        xyz_grid.AxisOption(
            "[ADetailer] ADetailer model 1st",
            str,
            partial(set_value, field="ad_model"),
            choices=lambda: model_list,
        ),
        xyz_grid.AxisOption(
            "[ADetailer] ADetailer prompt 1st",
            str,
            partial(set_value, field="ad_prompt"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] ADetailer negative prompt 1st",
            str,
            partial(set_value, field="ad_negative_prompt"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Prompt S/R (AD 1st)",
            str,
            partial(search_and_replace_prompt, replace_in_main_prompt=False),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Prompt S/R (AD 1st and main prompt)",
            str,
            partial(search_and_replace_prompt, replace_in_main_prompt=True),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Mask erosion / dilation 1st",
            int,
            partial(set_value, field="ad_dilate_erode"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Inpaint denoising strength 1st",
            float,
            partial(set_value, field="ad_denoising_strength"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] CFG scale 1st",
            float,
            partial(set_value, field="ad_cfg_scale"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Inpaint only masked 1st",
            str,
            partial(set_value, field="ad_inpaint_only_masked"),
            choices=lambda: ["True", "False"],
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Inpaint only masked padding 1st",
            int,
            partial(set_value, field="ad_inpaint_only_masked_padding"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] ADetailer sampler 1st",
            str,
            partial(set_value, field="ad_sampler"),
            choices=lambda: xyz_samplers,
        ),
        xyz_grid.AxisOption(
            "[ADetailer] ADetailer scheduler 1st",
            str,
            partial(set_value, field="ad_scheduler"),
            choices=lambda: xyz_schedulers,
        ),
        xyz_grid.AxisOption(
            "[ADetailer] noise multiplier 1st",
            float,
            partial(set_value, field="ad_noise_multiplier"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] ControlNet model 1st",
            str,
            partial(set_value, field="ad_controlnet_model"),
            choices=lambda: ["None", "Passthrough", *get_cn_models()],
        ),
        # Added after the axes above, whose labels the saved grids and
        # presets use: keep those as they are.
        xyz_grid.AxisOption(
            "[ADetailer] Enable",
            str,
            set_enable,
            choices=lambda: ["False", "True"],
        ),
    ]

    # The most used fields, for every tab: the 1st tab gets the ones it had
    # no axis for, the 2nd tab on all of them. The Prompt S/R axes above
    # already reach every tab's prompt.
    per_tab = [
        ("ADetailer model", str, "ad_model", lambda: model_list),
        ("ADetailer prompt", str, "ad_prompt", None),
        ("ADetailer negative prompt", str, "ad_negative_prompt", None),
        ("Detection confidence threshold", float, "ad_confidence", None),
        ("Mask erosion / dilation", int, "ad_dilate_erode", None),
        ("Inpaint mask blur", int, "ad_mask_blur", None),
        ("Inpaint denoising strength", float, "ad_denoising_strength", None),
        ("Inpaint only masked padding", int, "ad_inpaint_only_masked_padding", None),
        ("CFG scale", float, "ad_cfg_scale", None),
        ("Steps", int, "ad_steps", None),
    ]
    first_tab = {"ad_confidence", "ad_mask_blur", "ad_steps"}
    # Read before the Settings are built: an option never saved is still at
    # the default the "Max tabs" setting gives the UI.
    for tab in range(_max_tabs()):
        for name, type_, field, choices in per_tab:
            if tab == 0 and field not in first_tab:
                continue
            axis.append(
                xyz_grid.AxisOption(
                    f"[ADetailer] {name} {ordinal(tab + 1)}",
                    type_,
                    partial(set_value, field=field, tab=tab),
                    choices=choices,
                )
            )

    # Newer axes go here, after every axis above: an API request picks an
    # axis by its place in the list, and those places must stay.
    axis.append(
        xyz_grid.AxisOption(
            "[ADetailer] Masked content 1st",
            str,
            partial(set_value, field="ad_inpaint_masked_content"),
            choices=lambda: list(INPAINT_MASKED_CONTENT),
        )
    )

    # By label: a UI reload after a larger "Max tabs" adds only the new tabs.
    labels = {x.label for x in xyz_grid.axis_options}
    xyz_grid.axis_options.extend(x for x in axis if x.label not in labels)


def on_before_ui():
    new_page()  # before the tabs read their saved settings
    try:
        make_axis_on_xyz_grid()
    except Exception:
        error = traceback.format_exc()
        print(
            f"[-] ADetailer: xyz_grid error:\n{error}",
            file=sys.stderr,
        )


# api


def add_api_endpoints(_: gr.Blocks, app: FastAPI):
    @app.get("/adetailer/v1/version")
    async def version():
        return {"version": __version__}

    @app.get("/adetailer/v1/schema")
    async def schema():
        if hasattr(ADetailerArgs, "model_json_schema"):
            return ADetailerArgs.model_json_schema()
        return ADetailerArgs.schema()

    @app.get("/adetailer/v1/ad_model")
    async def ad_model():
        return {"ad_model": list(model_mapping)}


def on_ui_tabs():
    """Register the standalone "📖 ADetailer Guide" top-level tab (appears in the
    main tab bar, near Settings). Fully guarded — a failure here returns no tab
    and never blocks the extension from loading. Universal: `on_ui_tabs` is a
    core callback on A1111 / Forge / Forge Neo / reForge."""
    # "Enable ADetailer at startup": here, not in adui(), because this
    # callback runs after the txt2img / img2img script UIs are built (the API
    # keeps its default "off") and before the WebUI applies Settings >
    # Defaults. Guarded on its own so the Guide tab below still builds.
    try:
        apply_enable_at_startup(shared.opts.data.get("ad_enable_at_startup", "Off"))
    except Exception as e:  # noqa: BLE001
        print(f"[-] ADetailer: couldn't apply 'Enable ADetailer at startup' ({e}).", file=sys.stderr)
    try:
        # Opt-in: off by default. Toggle via Settings -> ADetailer -> "Show the
        # ADetailer Guide tab" (needs a UI reload to apply, since tabs are built
        # once at startup).
        if not shared.opts.data.get("ad_show_guide_tab", False):
            return []
        from aaaaaa.ui import build_guide_blocks

        return [(build_guide_blocks(), "ADetailer Guide", "adetailer_guide")]
    except Exception as e:  # noqa: BLE001
        print(f"[-] ADetailer: couldn't build the Guide tab ({e}).", file=sys.stderr)
        return []


_INFOTEXT_MODEL_KEY = re.compile(r"ADetailer model( \d+(?:st|nd|rd|th))?")

# The value of each key the infotext leaves out: extra_params drops these at
# their defaults. Values that only apply when their "use separate ..." toggle
# is on (steps, sampler, checkpoint, ...) are not listed; the toggle is enough.
# The last three are always written by this extension, but images made with
# upstream ADetailer or older builds leave them out.
_INFOTEXT_PASTE_DEFAULTS = {
    "ADetailer classes sequential": "False",
    "ADetailer prompt": "",
    "ADetailer negative prompt": "",
    "ADetailer prompt append": "",
    "ADetailer negative prompt append": "",
    "ADetailer class prompts": "",
    "ADetailer class guard": "False",
    "ADetailer use main loras": "False",
    "ADetailer strip loras": "False",
    "ADetailer detection resolution": "0",
    "ADetailer mask only top k": "0",
    "ADetailer mask min ratio": "0.0",
    "ADetailer mask max ratio": "1.0",
    "ADetailer x offset": "0",
    "ADetailer y offset": "0",
    "ADetailer mask merge invert": "None",
    "ADetailer dynamic denoise power": "0.0",
    "ADetailer use inpaint width height": "False",
    "ADetailer use separate steps": "False",
    "ADetailer use separate CFG scale": "False",
    "ADetailer use separate checkpoint": "False",
    "ADetailer use separate VAE": "False",
    "ADetailer use separate text encoder": "False",
    "ADetailer use separate sampler": "False",
    "ADetailer use separate noise multiplier": "False",
    "ADetailer use separate CLIP skip": "False",
    "ADetailer restore face": "False",
    "ADetailer ControlNet model": "None",
    "ADetailer apply on hires only": "False",
    "ADetailer use bbox mask": "False",
    "ADetailer use resolution scale": "False",
    "ADetailer inpaint masked content": "original",
}
# Keys that the infotext leaves out at their defaults only while the key on
# the left is written: the scheduler of a separate sampler, the settings of a
# ControlNet model (a missing module there means "None"), and the model of a
# "use separate ..." whose menu was empty or that an API request left out.
_INFOTEXT_PASTE_DEPENDENT_DEFAULTS = {
    "ADetailer use separate checkpoint": {"ADetailer checkpoint": "Use same checkpoint"},
    "ADetailer use separate VAE": {"ADetailer VAE": "Use same VAE"},
    "ADetailer use separate text encoder": {
        "ADetailer text encoder": "Use same text encoder"
    },
    "ADetailer use separate sampler": {"ADetailer scheduler": "Use same scheduler"},
    "ADetailer ControlNet model": {
        "ADetailer ControlNet module": "None",
        "ADetailer ControlNet weight": "1.0",
        "ADetailer ControlNet guidance start": "0.0",
        "ADetailer ControlNet guidance end": "1.0",
    },
}


def _scheduler_endings() -> list[list[str | None]]:
    """The endings the WebUI takes off a sampler name at Generate, per
    scheduler (label, name, aliases), in its order. Empty below WebUI 1.9."""
    return [
        [x.label, getattr(x, "name", None), *(getattr(x, "aliases", None) or ())]
        for x in schedulers
    ]


def _panel_choices() -> dict[str, list[str]]:
    """What the panel's "Use separate ..." dropdowns offer, read now: the
    WebUI's own refresh buttons add names after the panel was built."""
    try:
        checkpoints = modules.sd_models.checkpoint_tiles(use_short=True)
    except TypeError:
        # Pre-1.6 WebUI forks lack the `use_short` kwarg — fall back.
        checkpoints = modules.sd_models.checkpoint_tiles()
    return {
        "checkpoint": checkpoints,
        "VAE": modules.shared_items.sd_vae_items(),
        "text encoder": _get_forge_text_encoders(),
        "scheduler": [x.label for x in schedulers],
    }


def _model_file(name: str) -> tuple[str, str]:
    """The file name of a listed or pasted model, without its folder and
    extension, and the hash written after it ("" without one)."""
    path, tag = re.match(r"(?s)(.*?)\s*(?:\[([0-9a-fA-F]+)\])?\s*\Z", name).groups()
    file = path.replace("\\", "/").rpartition("/")[2]
    return re.sub(r"\.(?:safetensors|ckpt|pth?|gguf)\Z", "", file), (tag or "").lower()


def _paste_known_choices(params: dict, sfx: str, skipped: set) -> None:
    """A checkpoint, VAE, text encoder, scheduler or ControlNet model of the
    pasted tab that its dropdown does not offer: as Load, the same model listed
    with or without its hash, else the dropdown's first choice and a console
    line. Nothing for a list that is empty or cannot be read. Never raises."""
    try:
        cn_models = None
        if f"ADetailer ControlNet model{sfx}" in params:
            cn_models = get_cn_models(fresh=True)
    except Exception:  # noqa: BLE001
        cn_models = None
    try:
        choices = _panel_choices()
    except Exception:  # noqa: BLE001
        choices = {}
    try:
        for label, toggle, same, names in (
            ("checkpoint", "checkpoint", ["Use same checkpoint"],
             choices.get("checkpoint")),
            ("VAE", "VAE", ["Use same VAE"], choices.get("VAE")),
            ("text encoder", "text encoder",
             ["Use same text encoder", "None (use detailer checkpoint's own)"],
             choices.get("text encoder")),
            ("scheduler", "sampler", ["Use same scheduler"],
             choices.get("scheduler")),
            ("ControlNet model", None, ["None", "Passthrough"], cn_models),
        ):
            key = f"ADetailer {label}{sfx}"
            value = params.get(key)
            if (
                not names
                or key in skipped
                or not isinstance(value, str)
                or value in (*same, *names)
                or (
                    toggle
                    and str(params.get(f"ADetailer use separate {toggle}{sfx}")) != "True"
                )
            ):
                continue
            found = []
            if label in ("checkpoint", "ControlNet model"):
                found = [name for name in names if _same_model(value, name)]
                if not found and label == "checkpoint":
                    # The same file in another folder, or named without its
                    # extension: the WebUI finds it too. Not with another hash.
                    file, tag = _model_file(value)
                    listed = [(name, *_model_file(name)) for name in names]
                    found = [
                        name for name, other, its in listed
                        if other == file and (not tag or not its or tag == its)
                    ]
            elif label == "scheduler":
                # Its other names run too: the API takes them.
                found = [x[0] for x in _scheduler_endings() if value in x]
            if found:
                if len(found) == 1:
                    params[key] = found[0]
                continue
            params[key] = same[0]
            module = f"ADetailer ControlNet module{sfx}"
            if label == "ControlNet model" and module not in skipped:
                params[module] = "None"
            sys.stdout.write(
                f"[-] ADetailer: the {label} {value!a} of the pasted "
                f"{sfx.strip() or '1st'} tab is not in this WebUI: "
                f"that tab uses {same[0]!a} instead.\n"
            )
        # Its preprocessor too, as Load: with the ControlNet model the tab
        # already has, no .change corrects it.
        model = params.get(f"ADetailer ControlNet model{sfx}")
        key = f"ADetailer ControlNet module{sfx}"
        module = params.get(key)
        if cn_models and isinstance(model, str) and module and key not in skipped:
            menu = on_cn_model_update(model, module, keep_none=True)
            if menu["visible"] and menu["value"] != module:
                params[key] = menu["value"]
                if str(module).lower() != "none":
                    sys.stdout.write(
                        f"[-] ADetailer: the ControlNet module {module!a} of the "
                        f"pasted {sfx.strip() or '1st'} tab is not in this WebUI: "
                        f"that tab uses {menu['value']!a} instead.\n"
                    )
    except Exception:  # noqa: BLE001
        return


def _clear_missing_class_prompts(_infotext: str, params: dict) -> None:
    """``infotext_pasted`` callback (PNG Info, Send to, the paste button).

    The infotext leaves out keys that hold their defaults (empty prompts and
    class prompts, unticked toggles, ...), and the WebUI keeps a field
    unchanged when its key is missing. For every tab whose detector is in the
    pasted parameters, a missing key therefore means its default. Pasted
    parameters with a detector installed here also switch ADetailer itself
    on: the infotext never writes "ADetailer enable". Keys listed in
    "Disregard fields from pasted infotext" are left alone. Not a Gradio
    event, so index-safe; never raises. The API's infotext field does not
    run it.
    """
    try:
        skipped = set(getattr(shared.opts, "infotext_skip_pasting", None) or [])
        detector = False
        for key in list(params):
            match = _INFOTEXT_MODEL_KEY.fullmatch(str(key))
            if not match:
                continue
            sfx = match.group(1) or ""
            if sfx and int(re.search(r"\d+", sfx)[0]) > _tabs_in_panel():
                # A tab the panel does not have: nothing takes its values, and
                # it does not switch ADetailer on.
                if str(params[key]) != "None":
                    sys.stdout.write(
                        f"[-] ADetailer: the pasted {sfx.strip()} tab is left out: "
                        f"the ADetailer panel has {_tabs_in_panel()} "
                        '("Max tabs" in Settings > ADetailer, then Reload UI).\n'
                    )
                continue
            # A detector not installed here would fail Generate for this tab
            # and the later ones: as Load does, the tab keeps its detector
            # and classes, and this detector does not switch ADetailer on.
            model = str(params[key])
            missing = model != "None" and bool(model_mapping) and (
                not _known_model(model)
            )
            detector = detector or (model != "None" and not missing)
            # The original ADetailer's name for it up to v24.9.0, always by area.
            top_k = "ADetailer mask only top k" + sfx
            old_top_k = params.get("ADetailer mask only top k largest" + sfx)
            if old_top_k is not None and top_k not in params and top_k not in skipped:
                params[top_k] = old_top_k
                by = "ADetailer method to decide top k masks" + sfx
                if by not in params and by not in skipped:
                    params[by] = "Area"
            defaults = dict(_INFOTEXT_PASTE_DEFAULTS)
            for written, extra in _INFOTEXT_PASTE_DEPENDENT_DEFAULTS.items():
                if written + sfx in params:
                    defaults.update(extra)
            for name, default in defaults.items():
                if name + sfx not in params and name + sfx not in skipped:
                    params[name + sfx] = default
            # An old combined sampler name ("DPM++ 2M Karras", from WebUI < 1.9
            # or the API's default) is not a choice of the sampler dropdown:
            # split it as Load splits it, as the WebUI does at Generate, into
            # the sampler plus the scheduler the WebUI ran it with. Without
            # schedulers (WebUI < 1.9) it is a choice. A sampler this WebUI
            # does not have (another WebUI's sampler, an alias) ran as the
            # first sampler at Generate while the dropdown showed it blank:
            # as Load, the tab takes the first sampler and the console says
            # so (pasting has no status line).
            sampler = params.get("ADetailer sampler" + sfx)
            if (
                str(params.get("ADetailer use separate sampler" + sfx)) == "True"
                and isinstance(sampler, str)
                and "ADetailer sampler" + sfx not in skipped
            ):
                names = [s.name for s in all_samplers]
                if sampler != "Use same sampler" and sampler not in names and names:
                    base, label = split_sampler_name(sampler, _scheduler_endings())
                    keep_scheduler = "ADetailer scheduler" + sfx in skipped
                    if base not in names:
                        params["ADetailer sampler" + sfx] = names[0]
                        sys.stdout.write(
                            f"[-] ADetailer: the sampler {sampler!a} of the pasted "
                            f"{sfx.strip() or '1st'} tab is not in this WebUI: "
                            f"that tab uses {names[0]!a} instead.\n"
                        )
                    elif not keep_scheduler:
                        # Kept whole when the scheduler is not pasted: split,
                        # it would lose it. The WebUI splits it at Generate.
                        params["ADetailer sampler" + sfx] = base
                    if label and not keep_scheduler:
                        params["ADetailer scheduler" + sfx] = label
            _paste_known_choices(params, sfx, skipped)
            if missing:
                # Without its detector key the tab's detector, class filter
                # and detection numbers are left alone and the tab is
                # switched off. ASCII only, for a console in any code page.
                del params[key]
                sys.stdout.write(
                    f"[-] ADetailer: the detector {model!a} of the pasted "
                    f"{sfx.strip() or '1st'} tab is not installed: that tab "
                    "keeps its detector and classes.\n"
                )
        if detector and "ADetailer enable" not in params and (
            "ADetailer enable" not in skipped
        ):
            params["ADetailer enable"] = "True"
    except Exception:  # noqa: BLE001
        return


script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_model_loaded(_job_vae_again)
script_callbacks.on_after_component(on_after_component)
script_callbacks.on_app_started(add_api_endpoints)
script_callbacks.on_before_ui(on_before_ui)
script_callbacks.on_ui_tabs(on_ui_tabs)
if hasattr(script_callbacks, "on_infotext_pasted"):
    script_callbacks.on_infotext_pasted(_clear_missing_class_prompts)
