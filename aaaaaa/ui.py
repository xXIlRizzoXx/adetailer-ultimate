from __future__ import annotations

import threading
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gradio as gr

from aaaaaa.conditional import InputAccordion, schedulers
from aaaaaa.jobs import wrap_adetailer_detection, wrap_adetailer_job
from adetailer import ADETAILER, __version__
from adetailer.args import ALL_ARGS, INPAINT_MASKED_CONTENT, MASK_MERGE_INVERT
from adetailer.classes import (
    MEDIAPIPE_FACE_FEATURES_MODEL,
    get_model_class_names,
    is_yoloe_model,
)
from adetailer.persistence import load_state, save_tab_state
from adetailer.presets import (
    delete_preset,
    export_presets_json,
    get_preset,
    get_preset_names,
    import_presets_json,
    is_valid_name,
    library_unreadable,
    rename_preset,
    save_preset,
    take_recovery_note,
    wait_for_library,
)
from adetailer.subject_guide import (
    DEFAULT_WEIGHT,
    GUIDE_ATTRS,
    GUIDE_MODES,
    GUIDE_SUBJECTS,
    NO_LORA,
    PEOPLE_CHOICES,
    build_subject_guide,
    host_comment_marks,
    lora_choices,
    md_plain,
)
from controlnet_ext import controlnet_exists, controlnet_type, get_cn_models
from controlnet_ext.common import anytest_choices, default_cn_module

if controlnet_type == "forge":
    from lib_controlnet import global_state

    def _forge_preprocessors() -> dict[str, list[str]]:
        kinds = {
            "inpaint": "Inpaint",
            "lineart": "Lineart",
            "openpose": "OpenPose",
            "tile": "Tile",
            "scribble": "Scribble",
            "depth": "Depth",
        }
        found = {
            key: list(global_state.get_filtered_preprocessors(tag))
            for key, tag in kinds.items()
        }
        # Forge Neo keeps the first answer. The extensions loaded after this one
        # still add their preprocessors: the WebUI's ControlNet missed them.
        forget = getattr(
            getattr(global_state, "get_sorted_preprocessors", None), "cache_clear", None
        )
        if forget is not None:
            forget()
        return found

    cn_module_choices = _forge_preprocessors()
else:
    cn_module_choices = {
        "inpaint": [
            "inpaint_global_harmonious",
            "inpaint_only",
            "inpaint_only+lama",
        ],
        "lineart": [
            "lineart_coarse",
            "lineart_realistic",
            "lineart_anime",
            "lineart_anime_denoise",
        ],
        "openpose": ["openpose_full", "dw_openpose_full"],
        "tile": ["tile_resample", "tile_colorfix", "tile_colorfix+sharp"],
        "scribble": ["t2ia_sketch_pidi"],
        "depth": ["depth_midas", "depth_hand_refiner"],
    }

union = list(chain.from_iterable(cn_module_choices.values()))
cn_module_choices["union"] = union
# Anytest models start with no preprocessor (the crop as it is): "None" on
# Forge, "none" on AUTOMATIC1111. Last: anytest_depth is a depth model.
cn_module_choices["anytest"] = anytest_choices(
    union, "None" if controlnet_type == "forge" else "none"
)


def _refresh_forge_preprocessors() -> None:
    """The preprocessors again, when the panel is built: also those of the
    extensions loaded after this one."""
    found = _forge_preprocessors()
    every = list(chain.from_iterable(found.values()))
    cn_module_choices.update(found, union=every, anytest=anytest_choices(every, "None"))


def _apply_exif_orientation(im):
    """Rotate a user-supplied image to upright per its EXIF orientation tag.

    Phone/camera photos store the sensor orientation as a tag (274) instead of
    rotating the pixels; a detector fed the un-rotated pixels sees a sideways
    face and misses it (or finds garbage). This mirrors Gradio's own upload
    guard exactly — it only acts when the tag says "rotated" and
    ``exif_transpose`` clears the tag, so it is a strict no-op on images Gradio
    (or anyone else) already transposed. Two cases Pillow 9.5 (AUTOMATIC1111)
    would turn twice: a TIFF, which Pillow turns itself while it reads the
    pixels, and a second orientation in the XMP data, which stays behind.
    Guarded: returns the image unchanged on anything unexpected (e.g. a numpy
    array)."""
    try:
        import re

        from PIL import Image as _PImg
        from PIL import ImageOps

        if not isinstance(im, _PImg.Image):
            return im
        if im.format == "TIFF":
            im.load()
            upright = im
        elif im.getexif().get(274, 1) != 1:
            upright = ImageOps.exif_transpose(im)
        else:
            return im
        for key in ("XML:com.adobe.xmp", "xmp"):
            xmp = upright.info.get(key)
            if isinstance(xmp, str):
                xmp = re.sub(r'(tiff:Orientation(?:="|>))[0-9]', r"\g<1>1", xmp)
            elif isinstance(xmp, bytes):
                xmp = re.sub(rb'(tiff:Orientation(?:="|>))[0-9]', rb"\g<1>1", xmp)
            else:
                continue
            upright.info[key] = xmp
        return upright
    except Exception:  # noqa: BLE001
        pass
    return im


def _gray16_to_8bit(im):
    """Scale a 16-bit grayscale picture (a scan) down to 8 bits.

    Pillow's convert cuts every value over 255 instead, so such a picture
    became almost white. Its 16-bit PNG has the mode "I" in Pillow 9.5
    (AUTOMATIC1111) and "I;16" in later ones. Every other picture, one whose
    values do not go over 255 included, is returned unchanged."""
    try:
        if im.mode != "I" and not im.mode.startswith("I;16"):
            return im
        import numpy as np
        from PIL import Image as _PImg

        values = np.asarray(im).astype("int64")
        if not 255 < values.max() <= 65535:
            return im
        gray = _PImg.fromarray(((values.clip(0) + 128) // 257).astype("uint8"))
        # The PNG's transparent colour, if any, is one of the 16-bit values.
        clear = im.info.get("transparency")
        if isinstance(clear, int):
            gray.putalpha(_PImg.fromarray(((values != clear) * 255).astype("uint8")))
        # The saved prompt and the other notes, as convert keeps them.
        gray.info = {k: v for k, v in im.info.items() if k != "transparency"}
        return gray
    except Exception:  # noqa: BLE001 -- as before
        return im


class Widgets(SimpleNamespace):
    def tolist(self):
        return [getattr(self, attr) for attr in ALL_ARGS.attrs]


@dataclass
class WebuiInfo:
    ad_model_list: list[str]
    sampler_names: list[str]
    scheduler_names: list[str]
    t2i_button: gr.Button
    i2i_button: gr.Button
    checkpoints_list: list[str]
    vae_list: list[str]
    # Forge / Forge Neo only: available text-encoder modules for the per-pass
    # "separate text encoder" option. Empty on A1111 (no such concept there), so
    # the dropdown just offers the pass-through / "None" choices — index-safe.
    text_encoders_list: list[str] = field(default_factory=list)
    model_mapping: dict[str, str] = field(default_factory=dict)
    # Reads the detector folders again and returns the detector names (the
    # 🔄 button next to the detector menu). None: the names in model_mapping.
    refresh_models: Any = None
    # Reads the lists of the "Use separate ..." dropdowns again: a dict.
    panel_choices: Any = None
    # The endings the WebUI takes off a sampler name, per scheduler (label,
    # name, aliases), for a restart's split_sampler_name. Empty: labels only.
    scheduler_endings: list[list[str | None]] = field(default_factory=list)
    # For the guide "several subjects, one LoRA each" (subject_guide_ui).
    # lora_names(): the LoRA names the WebUI knows, [] when it has no LoRA
    # list. sort_order(): the values of "Sort bounding boxes by" and "More
    # sort orders". main_prompt: this side's main prompt box, only read.
    # strip_comments(text): the text without the WebUI's prompt comments.
    # lora_aliases(): the other names a LoRA tag can take on this WebUI (a
    # dict: each with the name of its LoRA file, or a list). reads_lyco():
    # True when the WebUI surely reads a <lyco:...> tag as a LoRA tag.
    # None: the guide works without it.
    lora_names: Any = None
    lora_aliases: Any = None
    sort_order: Any = None
    main_prompt: Any = None
    strip_comments: Any = None
    reads_lyco: Any = None


def gr_interactive(value: bool = True):
    return gr.update(interactive=value)


def _read_git_short_hash() -> str:
    """Best-effort: return the current commit's 7-char short hash by
    reading `<extension_root>/.git/HEAD` and following the ref chain.

    Falls back to an empty string if anything goes wrong (e.g. the user
    installed from a downloaded zip with no .git directory, or the
    HEAD/ref files are corrupt). Used by the accordion header overlay
    so the user can tell at a glance which commit they have installed —
    the overlay auto-updates the next time `adui()` rebuilds the panel
    after a `git pull`.

    Implementation note: avoids `subprocess` so this is cheap (just two
    file reads) and works on any platform without needing `git` on PATH.
    """
    try:
        # Walk up from aaaaaa/ui.py to the extension root (which has .git).
        ext_root = Path(__file__).resolve().parent.parent
        git_dir = ext_root / ".git"
        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            return ""
        head = head_file.read_text(encoding="utf-8").strip()
        if not head:
            return ""
        if head.startswith("ref: "):
            # Symbolic ref → resolve to actual hash.
            ref_name = head[5:].strip()
            ref_file = git_dir / ref_name
            if ref_file.is_file():
                return ref_file.read_text(encoding="utf-8").strip()[:7]
            # Packed refs fallback (after `git gc`).
            packed = git_dir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == ref_name:
                        return parts[0][:7]
            return ""
        # Detached HEAD — `head` itself is the full hash.
        return head[:7]
    except OSError:
        return ""


def _build_overlay_text() -> str:
    """Assemble the top-right header overlay text:
    `ADetailer Ultimate · v<version> · <git-short>`

    The git short-hash is appended only when readable, so packaged
    installs without a .git directory degrade to the brand+version form.
    """
    git_short = _read_git_short_hash()
    base = f"ADetailer Ultimate · v{__version__}"
    if git_short:
        return f"{base} · {git_short}"
    return base


# In-extension user guide — rendered as a dedicated top-level "ADetailer Guide"
# tab (see `build_guide_blocks` here + the `on_ui_tabs` callback in
# scripts/!adetailer.py): an intro, a table of contents, and one collapsible
# section per topic. Deliberately English-only reference text — like the
# technical vocabulary it is NOT a translation key, so the markdown formatting
# here does NOT fall under the single-plain-block i18n rule. Keep it in sync
# with README.md when features change. Items marked (new) are fork additions.

_GUIDE_INTRO_MD = """\
# 📖 ADetailer Guide

ADetailer automatically finds parts of an image — faces, hands, eyes, whole subjects… — and re-generates just those regions at higher quality, with no manual inpainting. It runs **after** your normal generation, on the finished image.

Everything is optional: turn ADetailer on, pick a detector, and the defaults already work. Expand a topic below to read about it. Controls marked **(new)** are additions of this fork.
"""

_GUIDE_SECTIONS: list[tuple[str, str]] = [
    (
        "🚀 Getting started",
        """
- **Enable ADetailer** — the checkbox on the accordion header turns it on for this generation.
- **ADetailer detector** — the dropdown below the Preset library and the Copy / Paste settings buttons in each tab. This is the model that finds what to fix (a face model, hand model, a segmentation or MediaPipe model…). `None` disables that tab.
- **Tabs (1st, 2nd, …)** — each numbered tab is an independent detector + its own settings, and they run **in order** (e.g. tab 1 = faces, tab 2 = hands). Change how many tabs you have in `Settings → ADetailer`.
- **Enable this tab** — the checkbox at the top of each tab. On a fresh setup only the 1st tab is switched on: tick it in the 2nd and later tabs, or they are skipped even with a detector picked. The green "Nx Tabs" pill next to the ADetailer title counts the tabs switched on.
- **First run:** enable ADetailer, pick `face_yolov8n.pt` in the detector dropdown, and generate — every face is detected and re-detailed automatically.
- Sections of a tab — a blue bar marks the settings of the pass (Inpaint prompts, Detection, Mask Preprocessing, Inpainting), an amber bar the tools that work on a picture (Detection preview, Run ADetailer on an image) and a grey bar the preset library file. The detector and ControlNet controls sit under their own small labels, Detector and ControlNet.
""",
    ),
    (
        "🔎 Choosing a detector",
        """
- **YOLO models** (`face_yolov8n`, `hand_yolov8n`, `person_yolov8n`, …) — fast detectors. The `n`/`s`/`m` suffix is size; `n` is fastest, larger is more accurate.
- **Segmentation vs box** — segmentation models give a precise mask shape; box-only models give a rectangle. You can force the rectangle with *Use bbox as mask* (see Mask preprocessing).
- **Multi-class models** — a model that knows several classes (e.g. a person/face/hand model, or a custom one) shows the **CLASSES** dropdown so you can pick which parts to detail.
- **MediaPipe** — `mediapipe_face_mesh` and `..._eyes_only` detect faces/eyes by landmarks. They need no `.pt` model, but MediaPipe's own small model files (`face_landmarker.task` for these two) are downloaded into `adetailer/_mediapipe_models/` on first use; on an offline machine, place them there by hand (the console names each missing file and its URL).
- **MediaPipe face features (new)** — `mediapipe_face_features` treats the face as classes **eyes, mouth, nose, eyebrows, face, iris**; pick all, some, or just one in the CLASSES dropdown. The iris gives one mask per eye and is found only when you pick it, never with no class picked.
- **YOLO-World (`…-world`)** — open vocabulary: type comma-separated words in the classes field to detect almost anything you can name.
- YOLOE (yoloe in the file name, such as yoloe-11s-seg.pt) — works like YOLO-World: type comma-separated words in the same classes field. Left empty, it finds the classes saved in its file. The prompt-free ones (-pf in the name) are ordinary detectors with their own CLASSES list. The first detection with typed words makes the Ultralytics library download its text model (about 600 MB, or about 254 MB for YOLOE-26), and these detections are slow. If the words cannot be given to the detector, the console says why and that tab inpaints nothing; when the clip package is missing, for YOLO-World too, that line gives the pip command that installs it.
- Models that are not detectors — an OBB model (rotated boxes), a classification model or a semantic segmentation model picked as the detector inpaints nothing: the console says why in one line, and the Detection preview and Run ADetailer on an image say it in their status. Use a detection or segmentation model; pose models work too.
- **Custom models** — drop a `.pt` into your ADetailer models folder. If its classes don't appear, add a sidecar file `<model>.names.json` shaped like `{"names": {"0": "face", "1": "hand"}}`.
- **More detectors** — larger face and hand models, `person_yolov8m-seg` and a clothing model (`deepfashion2_yolov8s-seg`, 13 clothing classes) are on the Bingsu/adetailer page on Hugging Face; community detectors for eyes, hair, feet and more are on Civitai and Hugging Face (search for "ADetailer"). A `.pt` can contain code: use only files from sources you trust.
- **Model file safety** — a `.pt` detector is a pickle file, and loading one can run code stored in it. ADetailer reads only `.pt` detectors (no `.safetensors`) and, like the original ADetailer, loads them with AUTOMATIC1111's safe-unpickle check switched off, because that check does not accept the Python classes a YOLO model contains (Forge Neo has no such check). So a scanner or site warning about a YOLO `.pt` is common and proves neither that the file is harmful nor that it is safe: download detectors only from sources you trust (the bundled ones come from the Bingsu/adetailer page on Hugging Face). On AUTOMATIC1111 with the check on, a `<model>.names.json` beside a custom model lets the panel list its classes without opening the file.
""",
    ),
    (
        "🎯 Detection settings",
        """
- **Detection model confidence threshold** — how sure the detector must be. Lower finds more (and more false) detections.
- **Detection resolution (0 = default) (new)** — run the detector at a higher internal resolution to catch **small or distant** parts. 0 keeps the detector's own size, the one it was trained at: 640 for the bundled models, 1024 for some others. Only a value above that size helps (e.g. 1024 for a 640 model); a lower one can miss parts. Higher finds more but uses more VRAM and time. The single-tab *Detection preview* honours it too.
- **ADetailer detector CLASSES** — for multi-class models, choose which parts to detail. Empty = all of them.
- **Exclude selected (NOT)** — invert the choice: detail everything **except** the selected classes.
- **Process classes sequentially** — one detect+inpaint pass per selected class, in the order you clicked them. Required for per-class prompts.
- **Method to filter / Mask only the top k** — keep only the `k` biggest or most-confident detections; `0` keeps all.
""",
    ),
    (
        "🖌️ Mask preprocessing",
        """
- **Use bbox as mask (segmentation models)** — inpaint the rectangle instead of the tight segmentation shape, giving the region more room to blend. No effect on box-only detectors.
- **Mask erosion (−) / dilation (+)** — shrink or grow the detected mask.
- **Mask x / y offset** — nudge the mask left/right or up/down.
- **Mask merge mode** — None: inpaint each mask separately; Merge: merge all masks into one and inpaint it as a single region, also when they do not touch; Merge and Invert: merge all masks, invert, then inpaint the area outside the detections (skipped when the detections cover the whole image).
""",
    ),
    (
        "✍️ Prompts",
        """
- **Prompt / Negative prompt** — text used for the detail pass. Leave blank to reuse the main prompt.
- **Prompt append / Negative prompt append** — add a few words to the end without retyping the whole prompt.
- **Per-class prompts** — a different prompt (and optional negative) per class. One line each: `classname: positive | negative`. Works with **Process classes sequentially** on and 2+ classes selected.
- **Inline `[CLASS=name] … [/CLASS]` (new)** — write class-specific text right inside the prompt, e.g. `portrait [CLASS=hand] five fingers [/CLASS]`. Each detected region keeps only the blocks matching its class; text outside blocks applies to every region. Works in **normal and sequential** mode, the tag can list several classes (`[CLASS=face,eyes]`), and `[CLASS=hand] [SKIP] [/CLASS]` skips only that class. Needs a class-aware detector; inert unless you type the tags.
- **Auto class-guard (new)** — for each detected region, adds its own class name to the positive and every **other** class of the model to the negative, so a detected part isn't re-drawn as a different one. Your per-class prompts always override it. **Class-guard emphasis** weights the added class name (1.0 = plain).
- **Use LoRAs from main prompt** (+ **Append LoRA triggers from name**) — copy the LoRA tags (and their trigger words) from the main prompt into the detail pass.
- **Strip LoRAs from the detailer prompt (new)** — remove all `<lora:…>` / `<lyco:…>` tags from the detail prompt so the main prompt's LoRAs don't bleed onto the region. Wins over *Use LoRAs from main prompt* when both are on.
- The same LoRA twice — the WebUI loads a LoRA once for each tag in a prompt (classic Forge loads two identical tags once). The same LoRA in the main prompt and in a tab that has its own prompt is not doubled, because the tab's prompt takes the place of the main one. It is doubled when the tab's final prompt names it twice, for example with [PROMPT] plus a tag of a LoRA that the main prompt already has, or with one more in Prompt append or in a selected Style: the console then says so once per generation, tab and LoRA. Keep one tag.
""",
    ),
    (
        "🎨 Inpainting",
        """
- **Inpaint denoising strength** — how much the region changes. Lower keeps the original shape; higher redraws more. ~0.3–0.5 is typical; low values help a detected class keep looking like itself.
- **Dynamic denoise by area (new)** — automatically gives smaller detected regions more denoise. `0` = use the global Settings value; `2`–`4` is a good range.
- Masked content — what fills the region before it is redrawn, as in the WebUI's own inpaint. Original (the default) keeps it as it is; fill paints it with the colours around it; latent noise and latent nothing redraw it from scratch and need a denoising strength of about 0.8 or more.
- **Inpaint mask blur** — soften the mask edge for smoother blending.
- **Inpaint only masked** (+ padding) — regenerate just the region at full detail (recommended), keeping some surrounding context.
- **Separate inpaint width/height** or **scale** — set the working resolution of the region.
""",
    ),
    (
        "⚙️ Per-pass overrides (optional)",
        """
Use different settings **only** for the detail pass; each is off (inherits the main generation) by default.
- **Detailer checkpoint / VAE** — run the detail pass with a different model / VAE.
- **Separate text encoder** — Forge / Forge Neo only; use a different text encoder for the detail pass (e.g. an SDXL detailer under a different base).
- **Sampler / scheduler / steps / CFG scale / CLIP skip** — per-pass sampling settings.
- **Why the detail pass runs fewer steps** — it is an img2img pass, and img2img runs only about steps × denoising strength (30 steps at 0.4 denoise ≈ 12), also with *Use separate steps*. To run the full number, turn on the WebUI option `Settings → img2img → With img2img, do exactly the amount of steps the slider specifies` (Forge Neo: *During img2img, do exactly the number of Steps the slider specifies*). It applies to every img2img generation, not only to ADetailer.
- **Apply only on hires. fix** — run this tab only when hires.fix is on.
- With hires fix, detail with the hires checkpoint (Settings → ADetailer, off by default) — after a txt2img hires fix with its own Hires checkpoint, the tabs without their own checkpoint detail the upscaled picture with that checkpoint instead of the main one; on Forge and Forge Neo with the hires VAE / text encoder choices, the Hires Distilled CFG Scale and the Hires CFG Scale. Tabs with their own checkpoint keep it. No effect without hires fix, in img2img and in Run ADetailer on an image.
- A checkpoint of another model family — on Forge and Forge Neo, when a tab's own checkpoint is of another family than the main model (one of them SD 1.5, SD 2 or SDXL) and its pass kept the main model's VAE or text encoder files, the console warns once per generation and tab (in a folder batch of Run ADetailer on an image, once for the whole folder), and a single Run ADetailer on an image also says it in its status line: give the tab Use separate text encoder with None (use detailer checkpoint's own) and Use separate VAE with Automatic, or, when the line says that Automatic would keep the main model's VAE file, a VAE file of the checkpoint's family in Use separate VAE. When the line says that Use separate VAE already has a VAE file of the checkpoint's family, set only the text encoder; the line is not printed when no other file of the main model is kept. When the line says that no choice of the tab takes out a file of the main model, move that file into the folder the line names and pick it again in the WebUI's VAE / Text Encoder list. When the tab's checkpoint cannot be loaded at all with those files, the console says that instead, and on Forge Neo the whole generation can then fail; the next point says when ADetailer prevents it.
- A tab skipped for its checkpoint — on Forge and Forge Neo, before a tab's pass ADetailer reads the header of the safetensors files and skips the tab when its checkpoint cannot be loaded with the VAE file of the pass: a VAE file kept from the main model (an SD 1.5 or SDXL checkpoint in the tab with the VAE file of a Flux main model, or a Flux checkpoint in the tab with the VAE file of an SDXL main model), or the VAE file chosen in the tab's own Use separate VAE. The other tabs run and the picture is saved, instead of the whole generation failing. The console and the text under the results say what to set in the tab, or first to move a file of the main model into the VAE or text encoder folder they name, and Run ADetailer on an image says that ADetailer did not run. In any doubt (a ckpt or GGUF file, a checkpoint whose family is not recognised, the hires fix checkpoint) nothing is skipped. Only the VAE file is checked: a Flux checkpoint without text encoders inside still fails in a tab, so use one that holds them.
""",
    ),
    (
        "🧰 Preview & run-on-image tools",
        """
Two sibling tools sit right after each tab's **Detection** section (roughly the middle of the tab, above Mask preprocessing and Inpainting):
- **Detection preview** — drop an image to see what the detector would find (boxes), without generating. The single-tab preview honours this tab's **Detection resolution**. **Combine all tabs** overlays every tab's detector at once (that combined view uses each detector's own size).
- Show labels — the checkbox next to 🔍 Run detection preview. Untick it to see only the boxes and masks, without the class names, scores and numbers; the boxes can still be clicked. It is on by default and the browser remembers it. The download button of the preview always saves the picture with the labels.
- Share of the image on the labels — each label of the Detection preview ends with the share of the picture its box takes, for example #1 face 12.3%, and with Combine all tabs #1 1:face 0.90 12.3%. It is the value Mask min area ratio and Mask max area ratio compare: 12.3% is 0.123 and 0.4% is 0.004. It always has one decimal and is cut down, never rounded up (a box at 11.68% reads 11.6%), so the value read on a box keeps that box when set as the minimum; as the maximum, set one step more (11.6% is 0.117). Unticking Show labels hides it too.
- **Run ADetailer on an image** — drop a finished image and run the full detect + inpaint pass on it, without regenerating. Optional **Save result to outputs** writes to a dedicated `ADetailer-Inpaint` folder; click the result to enlarge it.
- **Batch a whole folder (new)** — paste a **folder path** in that same tool to detail every image inside it in one go; each result is always saved: to the `ADetailer-Inpaint` folder or, with **📁 Save results in the source folder instead** ticked, beside each source image as `name-ad` (a new file — originals are never overwritten; `name-ad-1`, `name-ad-2`… if the name is taken). A folder path takes priority over a single dropped image.
- Keep the transparency — turn on Settings → ADetailer → Run ADetailer on an image and Skip img2img keep the transparency of the picture: a cut-out picture is still detailed with its transparent parts filled with the img2img background color, then the result gets its transparency back, also in a folder batch, and in img2img with Skip img2img ticked (also in its Batch tab; on Forge Neo, a Batch tab file whose sides are not multiples of the WebUI's Resolution Step setting, 64 by default, is resized by the WebUI first and comes out without its transparency). The saved file keeps it only in a file format that has it, such as PNG (and WebP on Forge Neo); with JPEG, or WebP on AUTOMATIC1111, the saved file has none, and the status (with Skip img2img, the text under the results) and the console say so.
- Many pictures, each with its own prompt — turn on Settings → ADetailer → Run ADetailer on an image uses the prompt saved in the image, leave the tab's prompt empty (or use [PROMPT]) and use Run ADetailer on an image with a folder path: each picture gets the prompt and negative prompt the WebUI saved in it (the PNG text, or the EXIF comment of a JPEG or WebP). Only the two prompts are taken, not the seed, sampler or size, and a picture without saved parameters, such as one pasted from the clipboard, keeps an empty main prompt. With the option off, Run ADetailer on an image and its folder batch start every picture with an empty prompt and negative prompt and use only the tab's. Another way, which can also take each picture's seed, sampler and steps: use img2img → Batch with its PNG info option on (Append png info to prompts; on Forge Neo, Append PNG Info) and Prompt and Negative prompt ticked under Parameters to take from png info, leave the main prompt and the tab's prompt empty, and tick Skip img2img in ADetailer.
""",
    ),
    (
        "💾 Presets, copy/paste & saving",
        """
- **Preset library** — save / load / rename / delete a whole tab's settings by name; **export / import** the library as a file to move it between machines.
- **Copy settings / Paste settings** — clone one tab's settings into another.
- **Remember last-used settings between restarts** (`Settings → ADetailer`) — restore your last setup after a restart.
- **Enable ADetailer at startup** (`Settings → ADetailer`) — start with ADetailer already switched on in txt2img, img2img or both (Off by default). Any choice but Off wins over the WebUI's Settings → Defaults for that on/off state; API requests are not affected.
- **Save images before ADetailer** (`Settings → ADetailer`) — also saves each image as it was before ADetailer changed it (file name ending in `-ad-before`), to compare checkpoints or LoRAs. To switch it from the top of the page, add `ad_save_images_before` to `Settings → User interface → Quicksettings list` (on Forge Neo, `User Interface → Quicksettings List`), then apply and reload the UI.
- Show detection previews in the results gallery (Settings → ADetailer, off by default) — adds the picture with the detection boxes of every ADetailer pass after the generated images, with the parameters of its image, up to 32 per generation. It does not save them to disk (Save mask previews does) and API responses do not include them. They are not shown while a script of the Script menu (X/Y/Z plot, SD upscale...) is selected.
- **Reset ADetailer settings** (`Settings → ADetailer`) — restore factory defaults.
- **Where files go** — intermediate step/preview files land in an `adetailer-steps/` sub-folder; the standalone *Run/Batch* results go in a top-level `ADetailer-Inpaint/` folder next to your normal outputs, unless a folder batch uses *Save results in the source folder instead*, which writes beside each source image.
""",
    ),
    (
        "🛠️ Fixing common problems",
        """
- **The wrong thing gets regenerated** (e.g. one part redrawn as another) — keep denoise low and turn on **Auto class-guard**, or write **per-class prompts** / **inline `[CLASS=]`** so each class stays itself.
- **Small or distant faces are missed** — raise **Detection resolution** above the detector's own size (e.g. 1024 for the bundled 640 models), and/or lower the confidence threshold.
- **The face no longer looks like the character** — lower **Inpaint denoising strength**.
- Same face from a reference picture — in img2img (not Inpaint), enable one unit of the WebUI's own ControlNet section, tick Upload independent control image, drop the reference face there and pick an IP-Adapter preprocessor and model (for example an ip-adapter-plus-face model for SDXL); switch the other units off. In the ADetailer tab set ControlNet model to Passthrough, so the pass uses the WebUI's units, and tick Skip img2img, so only the detected faces change (in txt2img the unit changes the main image too). With several tabs on, set Passthrough in each. A ControlNet model picked in the tab replaces the WebUI's units, so the two do not go together. AUTOMATIC1111 needs the sd-webui-controlnet extension; Forge and Forge Neo have ControlNet built in. On anime checkpoints the SDXL IP-Adapter models can spoil the picture even without ADetailer: try the unit alone first and lower its weight to about 0.5-0.7.
- **A style LoRA bleeds onto the detailed region** — turn on **Strip LoRAs from the detailer prompt**.
- **The mask is too tight / edges show** — use **bbox as mask** or **dilation**, and increase **mask blur**.
- **The same face is detailed twice** (two boxes on one face) — set **Drop overlapping detections** (`Settings → ADetailer`) to about 0.6.
- **Small, distant or background faces get detailed too** — raise **Mask min area ratio**. It is the detection box's share of the whole image: 0.01 = 1%, 0.05 = 5%, and a box half as wide and half as tall as the image is 0.25, not 0.5. **Mask only the top k** with the method set to area keeps only the k biggest (1 = the main subject), and **Inpaint only these detections** keeps just the numbered boxes you pick in the Detection preview.
- **ADetailer and a face-swap extension (ReActor, roop…) run in the wrong order** — in `Settings → Callbacks`, set **script_postprocess_image callback priority**: entries listed there run first, in that order. Put the face-swap entry before ADetailer's (the one ending in `!adetailer.py/script_postprocess_image/AfterDetailerScript`) to detail the swapped face, or ADetailer's first for the opposite; apply and restart the WebUI. This only works when the other extension changes the image in that same step: one that works in the later postprocess step always runs after ADetailer.
- **A face comes out with another tint, or its box shows** — turn on **Match the colors of each inpainted region to the picture** (`Settings → ADetailer`) and increase **mask blur**.
- **CUDA out of memory** — lower the inpaint resolution; for many images use **batch count**, not batch size; drop the `--cuda-malloc` / `--cuda-stream` / `--pin-shared-memory` launch flags; turn off on-the-fly LoRA patching if your UI has it; or set **Max inpaint size** (`Settings → ADetailer`), e.g. to 1024, so a scaled-up region is inpainted smaller.
""",
    ),
    (
        "🔡 Special tokens (advanced)",
        """
These go inside the tab's **Prompt** field:
- **`[SEP]`** — split the prompt so each detected region (1st, 2nd, …) gets its own part.
- **`[SKIP]`** — skip a region entirely. On its own it skips all; inside a class block (`[CLASS=hand] [SKIP] [/CLASS]`) it skips only that class.
- **`[PROMPT]`** — insert the main generation prompt at that spot.
- [PROMPT=eyes,hair] — insert only the parts of the main prompt (the parts between its commas, new lines, BREAK and AND) that name one of these words, with their weights, e.g. close-up, [PROMPT=eyes] brings green eyes when a wildcard picked them for this image. A minus sign drops parts instead: [PROMPT=-dress] brings all the rest. Words match whole, in any case, and an underscore counts as a space; the numbers of the weights are not searched. With plain words it never brings the main prompt's LoRAs (Use LoRAs from main prompt adds them); with only minus words it keeps them (Strip LoRAs from the detailer prompt removes them). When no part matches, it adds nothing. [PROMPT=] brings the whole main prompt, like [PROMPT].
- Wildcards — a wildcard of Dynamic Prompts or of the wildcards extension in the tab's prompt, negative prompt or Prompt append that the main prompt also holds takes the value drawn there for each image, e.g. the same eye colour, instead of a new draw. A wildcard that is not in the main prompt is drawn as before, so use one of those to get a different value on purpose. When the value cannot be read for sure, the prompt is left as it is and Verbose diagnostic log says why.
- **A different prompt or LoRA for each face** — set `Settings → ADetailer → Sort bounding boxes by` to *Position (left to right)* and leave *More sort orders* on Off (or pick another order there, such as right to left), then write one part per face, e.g. `smiling woman <lora:style_a:0.8> [SEP] old man, grey beard [SEP] [SKIP]`. Each face is a pass of its own, so a LoRA in one part is used only for that face; faces beyond the last part get the last part (`[SKIP]` here leaves them as they are).
- Guide: several subjects, one LoRA each — the closed box above the tabs of the ADetailer panel writes that prompt for people, so there is no token to remember. Pick What to redraw (Whole person (outline), Face only, or Whole person, then face (2 tabs)), give each row a LoRA, a weight and a few words, and press ✨ Fill the tabs: it switches ADetailer on and fills the 1st tab (with the last choice, the 2nd too) with the detector, one part per subject separated by [SEP] with a last [SKIP], and the settings that keep the parts in order, with Inpaint denoising strength at 0.6. The prompt those tabs had is replaced. The subjects are the biggest people in the picture, as many as the last filled row or People in the picture says, counted from left to right, and a row left empty leaves that person as they are. The status under the button says what was done and what to check: the order needs Settings → ADetailer → Sort bounding boxes by on Position (left to right), which the guide does not change, and a LoRA that is also in the main prompt acts on the whole picture. The subjects are easier to recognise when the main prompt already describes them (colours, clothes, who is on the left and who on the right) without their LoRAs. Up to 4 subjects; the guide's own choices are not saved, and everything it fills can be edited afterwards.
""",
    ),
    (
        "✨ What's new in this fork",
        """
Highlights added on top of upstream ADetailer:
- **Class filtering** (pick which parts), **Exclude (NOT)** mode, **sequential** per-class passes, and **per-class prompts**.
- **Auto class-guard**, **inline `[CLASS=]`** prompts, **Strip LoRAs**, **LoRAs + triggers from the main prompt**.
- **HD Detection resolution**, **Dynamic denoise by area**, **per-pass text encoder** (Forge/Neo).
- **MediaPipe face-features** detector (eyes/mouth/nose/eyebrows/face/iris).
- **Run ADetailer on an image** and **batch a whole folder** without regenerating.
- **Preset library** with export/import, **copy/paste between tabs**, **remembered settings**, and this guide.
- Built to work across **A1111, Forge, Forge Neo and reForge**.
""",
    ),
]


def build_guide_blocks():
    """Build the standalone "📖 ADetailer Guide" top-level tab: an intro, a
    table of contents, and one collapsible section per topic. Reference
    documentation (English); static — no event listeners — so it is fully
    isolated from the main UI wiring. Returns a `gr.Blocks` for `on_ui_tabs`.
    """
    with gr.Blocks(analytics_enabled=False) as blocks:
        with gr.Column(elem_classes=["ad-guide-tab"]):
            gr.Markdown(_GUIDE_INTRO_MD, elem_classes=["ad-guide"])
            toc = "\n".join(f"1. {title}" for title, _ in _GUIDE_SECTIONS)
            gr.Markdown(
                "### Contents\n" + toc, elem_classes=["ad-guide", "ad-guide-toc"]
            )
            for i, (title, body) in enumerate(_GUIDE_SECTIONS):
                with gr.Accordion(
                    title, open=(i == 0), elem_classes=["ad-guide-section"]
                ):
                    gr.Markdown(body.strip(), elem_classes=["ad-guide"])
    return blocks


def _md_safe(text: str) -> str:
    """A value of a preset, shown as plain text in a gr.Markdown.

    A preset can come from someone else's library, and Gradio's sanitizer
    keeps images: `<img src=...>` or `![](...)` would make the browser call
    that server as soon as the preset is picked. A link needs a click, so it
    stays as it is.
    """
    return text.replace("<", "&lt;").replace(">", "&gt;").replace("![", "!\\[")


_PREVIEW_TEXTS = {
    "ad_model", "ad_model_classes", "ad_model_classes_excluded",
    "ad_prompt", "ad_negative_prompt", "ad_class_prompts",
}


def _format_preset_preview(name: str | None):
    """Build a compact markdown summary of a preset's contents for the
    live preview area below the preset dropdown.

    Triggers on every preset_dropdown.change event so the user can flip
    through saved presets and read a one-glance summary before deciding
    whether to Load.

    Returns a `gr.update(...)` rather than a raw string so the function
    also controls the markdown container's visibility — when there's
    nothing to show, the container hides entirely (avoiding an empty
    styled box between the preset row and the detector section).

    `[SEP]` and `[PROMPT]` tokens are flagged in the rendered preview
    because they will be expanded at generation time against the main
    txt2img/img2img prompt — the user is warned to expect different
    final prompts than what they see here verbatim.
    """
    from adetailer.presets import get_preset

    # Every value as typed, none of its characters read as Markdown:
    # "__eyecolor__" is a wildcard, not bold text.
    if not (name or "").strip() or name.strip() == PRESET_NONE:
        return gr.update(value="", visible=False)
    data = get_preset(name)
    if not data and library_unreadable():
        return gr.update(value="_(the preset file could not be read)_", visible=True)
    if not data:
        return gr.update(
            value=f"_(preset '{md_plain(name)}' not found on disk)_", visible=True
        )
    # A file written by hand can hold a null, a list or a number for a text.
    data = {
        k: v if isinstance(v, str) or k not in _PREVIEW_TEXTS
        else "" if v is None else str(v)
        for k, v in data.items()
    }

    def _trunc(s: str, n: int = 140) -> str:
        s = (s or "").strip()
        return s if len(s) <= n else s[: n - 1].rstrip() + "…"

    def _flag_tokens(s: str) -> str:
        # Wrap [SEP]/[PROMPT]/[PROMPT=words] in backticks so they're visually
        # distinct — note to the user that these are placeholders, not literals.
        # A code span shows its text as it is, so only the rest is protected;
        # a token with a < or > (a LoRA) stays plain, with them escaped.
        import re

        parts = re.split(
            r"((?:\[SEP\]|\[PROMPT\]|\[PROMPT=[^\]`<>&\r\n]*\])+)", s or ""
        )
        return "".join(
            f"`{part}`" if i % 2 else md_plain(part) for i, part in enumerate(parts)
        )

    pos = _flag_tokens(_trunc(data.get("ad_prompt", "")))
    neg = _flag_tokens(_trunc(data.get("ad_negative_prompt", "")))
    model = md_plain((data.get("ad_model") or "").strip()) or "_(not set)_"
    classes = md_plain((data.get("ad_model_classes") or "").strip())
    excluded = md_plain((data.get("ad_model_classes_excluded") or "").strip())
    seq = bool(data.get("ad_classes_sequential", False))

    lines: list[str] = [f"**Preview — {md_plain(name)}**"]
    lines.append(f"- **Detector:** {model}")
    if classes:
        lines.append(f"- **Classes (include):** {classes}")
    if excluded:
        lines.append(f"- **Classes (exclude):** {excluded}")
    if seq:
        lines.append("- **Sequential class detection:** on")
    if pos:
        lines.append(f"- **Prompt:** {pos}")
    if neg:
        lines.append(f"- **Negative:** {neg}")
    # Per-class prompts (fork feature) — flag presence without dumping all.
    class_prompts = (data.get("ad_class_prompts") or "").strip()
    if class_prompts:
        first_classes = [
            md_plain(line.split(":", 1)[0].strip())
            for line in class_prompts.splitlines()
            if ":" in line
        ][:5]
        lines.append(
            "- **Class-specific prompts:** "
            + (", ".join(first_classes) if first_classes else "_(set)_")
        )
    import re

    if "[SEP]" in (data.get("ad_prompt", "") + data.get("ad_negative_prompt", "")) or any(
        token in data.get("ad_prompt", "") + data.get("ad_negative_prompt", "")
        for token in ("[PROMPT]",)
    ) or re.search(
        # Only a closed [PROMPT=words] is a token.
        r"\[PROMPT=[^\]]*\]",
        data.get("ad_prompt", "") + data.get("ad_negative_prompt", ""),
    ):
        lines.append(
            "- _`[SEP]` / `[PROMPT]` tokens will be expanded against the main prompt at generation time._"
        )
    return gr.update(value="\n".join(lines), visible=True)


def ordinal(n: int) -> str:
    d = {1: "st", 2: "nd", 3: "rd"}
    return str(n) + ("th" if 11 <= n % 100 <= 13 else d.get(n % 10, "th"))


def suffix(n: int, c: str = " ") -> str:
    return "" if n == 0 else c + ordinal(n + 1)


# What an emptied dropdown of a tab counts as. Gradio 3 empties one left with a
# search text in it (a click outside the menu) and sends None, which
# ADetailerArgs refuses: the whole tab was skipped, also with the option the
# dropdown belongs to off. Only here: a null in an API request stays an error.
# The detector too: get_args leaves a tab without one out, and the tabs after
# it were written in the parameters, and restored, one place too early.
_EMPTIED_DROPDOWNS = {
    "ad_model": "None",
    "ad_sampler": "Use same sampler",
    "ad_scheduler": "Use same scheduler",
    "ad_controlnet_model": "None",
}


def _emptied_value(attr: str, cn_model_name: str | None = None):
    if attr == "ad_controlnet_module":
        # The model's default, as when the model is picked.
        return on_cn_model_update(cn_model_name)["value"]
    return _EMPTIED_DROPDOWNS.get(attr)


# The copies on_widget_change made of the states of the last generations, with
# those states: id -> (state, its copy).
_STATE_COPIES: dict[int, tuple[dict, dict]] = {}
_STATE_COPIES_LOCK = threading.Lock()


def _state_copy(state: dict) -> dict:
    """A copy of a tab's state, which a generation is using, for the changes
    made after it. Load, Paste, Reset and pasted parameters change many fields
    together, each with a call of its own that gets the same state: they share
    one copy. With a copy each, only the fields of the last call stayed."""
    with _STATE_COPIES_LOCK:
        while "is_api" in state:
            made = _STATE_COPIES.get(id(state))
            if made is None or made[0] is not state:
                while len(_STATE_COPIES) >= 100:
                    _STATE_COPIES.pop(next(iter(_STATE_COPIES)))
                copied = {k: v for k, v in state.items() if k != "is_api"}
                made = _STATE_COPIES[id(state)] = (state, copied)
            state = made[1]
    return state


def on_widget_change(state: dict, value: Any, *, attr: str):
    if "is_api" in state:
        state = _state_copy(state)
    if value is None:
        value = _emptied_value(attr, state.get("ad_controlnet_model"))
    state[attr] = value
    return state


def on_generate_click(
    state: dict, *values: Any, mode: str = "txt2img", tab_index: int = 0
):
    for attr, value in zip(ALL_ARGS.attrs, values):
        if value is None:
            value = _emptied_value(attr, state.get("ad_controlnet_model"))  # noqa: PLW2901
        state[attr] = value
    state["is_api"] = ()
    # Best-effort persistence: stash the just-clicked values so they come
    # back as the defaults at next WebUI start. The (mode, tab_index)
    # pair scopes the persisted state by pipeline so txt2img and img2img
    # don't overwrite each other. Never raise — see adetailer.persistence
    # for the swallowed-error policy.
    written = save_tab_state(mode, tab_index, state)
    # Diagnostic log (console) — show exactly what each active tab persisted on
    # this Generate, so saved settings are visible/auditable in the log (paired
    # with the restore log in one_ui_group). Only logs tabs really written (not
    # with "Remember last-used settings" off or a failed save) with a real
    # detector, to avoid noise. Plain print → index-safe. !a writes any
    # non-ASCII character as an escape, so a console in any code page prints it.
    if written and state.get("ad_model") and state.get("ad_model") != "None":
        _cls = (
            state.get("ad_model_classes_excluded")
            if state.get("ad_model_classes_exclude")
            else state.get("ad_model_classes")
        )
        _mode_word = "NOT/exclude" if state.get("ad_model_classes_exclude") else "include"
        print(
            f"[-] ADetailer: saved tab {tab_index + 1} ({mode}) - "
            f"detector={state.get('ad_model')!a}, classes[{_mode_word}]={_cls!a}"
        )
    return state


def split_sampler_name(
    name: str, scheduler_endings: list[list[str | None]]
) -> tuple[str, str | None]:
    """Split a sampler name as the WebUI does at Generate.

    The name loses each scheduler it ends with (label, name or alias, in the
    WebUI's order); the last one lost is the scheduler, returned by its label
    (None when the name ends with none). The rest is the sampler, which must
    still be the exact name of one of the WebUI's samplers. Load does the
    same in _wire_presets; a restart and pasted parameters use this.
    """
    sampler, scheduler = name, None
    for endings in scheduler_endings:
        for ending in endings:
            if ending and sampler.endswith(" " + ending):
                sampler = sampler[: -len(ending) - 1]
                scheduler = endings[0]
                break
    return sampler, scheduler


def _sv(saved: dict[str, Any], attr: str, default):
    """Saved value for `attr` if present, else `default`."""
    return saved.get(attr, default) if attr in saved else default


def on_ad_model_update(
    model: str,
    current_selection: list | None = None,
    model_mapping: dict[str, str] | None = None,
    *,
    current_include: str | None = None,
    current_exclude: bool = False,
    current_excluded: str | None = None,
):
    """Return updates for (textbox, dropdown, exclude-checkbox, excluded-textbox).

    The dropdown and exclude checkbox stay visible so the layout is
    predictable across model changes. They're populated with the model's
    class names when applicable, empty otherwise.

    - YOLO-World (and YOLOE with text prompts): ALSO shows the free-text
      textbox (open-vocabulary),
      preserving values restored by presets or PNG infotext. The exclude
      checkbox is hidden and off and its excluded list is emptied: World
      always detects the typed classes.
    - Other multiclass YOLO: dropdown populated from model.names. Any
      current selections that are still valid in the new model are
      preserved — this is what lets Copy/Paste between tabs keep the
      class-filter state when the detector matches. Include/exclude mode
      and its backing CSV are preserved on programmatic detector changes.
    - MediaPipe / None: dropdown shown but empty.
    """
    if (
        not model
        or model == "None"
        or (
            model.lower().startswith("mediapipe")
            and model != MEDIAPIPE_FACE_FEATURES_MODEL
        )
    ):
        return (
            gr.update(visible=False, value=""),
            gr.update(visible=True, choices=[], value=[]),
            gr.update(visible=True, value=False),
            gr.update(value=""),
        )

    if "-world" in model or is_yoloe_model(model):
        return (
            gr.update(
                visible=True,
                value=current_include or "",
                placeholder="Comma separated class names to detect, ex: 'person,cat'. Empty: YOLO-World looks for its 80 COCO classes, YOLOE for the classes saved in the model.",
            ),
            gr.update(visible=True, choices=[], value=[]),
            gr.update(visible=False, value=False),
            gr.update(value=""),
        )

    mapping = model_mapping or {}
    path = (
        model if model == MEDIAPIPE_FACE_FEATURES_MODEL else mapping.get(model, "")
    )
    names = get_model_class_names(path) if path else []
    # Presets/PNG infotext update the backing fields directly; the old UI-only
    # dropdown may still describe a different detector. Read the active CSV
    # when supplied, using the selection only for older callers.
    csv = current_excluded if current_exclude else current_include
    requested = (
        [s.strip() for s in csv.split(",") if s.strip()]
        if csv is not None
        else (current_selection or [])
    )
    # Preserve requested values if metadata could not be read; silently
    # erasing the filter would mean "detect every class". A name in another
    # case maps to the model's own name, as in resolve_class_ids (an exact
    # match wins; one matching several different names is dropped). A class id
    # ("1") detection accepts is kept as written; the MediaPipe face features
    # match names only. A number that cannot be converted is dropped like
    # any unknown name.
    distinct = list(dict.fromkeys(names))
    folded = [n.casefold() for n in distinct]

    def _is_id(s: str) -> bool:
        if model == MEDIAPIPE_FACE_FEATURES_MODEL or not s.isdecimal():
            return False
        try:
            return int(s) < len(names)
        except ValueError:  # not a usable number
            return False

    preserved = list(
        dict.fromkeys(
            s
            if not names or s in names or _is_id(s)
            else distinct[folded.index(s.casefold())]
            for s in requested
            if not names or s in names or _is_id(s) or folded.count(s.casefold()) == 1
        )
    )
    # Also feed the preserved classes into the hidden backing textbox.
    # Keep the backing field in the same response as the dropdown so it
    # does not have to wait for a subsequent `.change` callback. Without this the
    # textbox would stay empty even though the dropdown shows the preserved
    # tokens (e.g. after Copy/Paste or re-selecting the same model), desyncing
    # the filter. Respect the current NOT toggle when choosing its CSV field.
    csv = ",".join(preserved)
    return (
        gr.update(visible=False, value="" if current_exclude else csv),
        gr.update(
            visible=True, choices=list(dict.fromkeys([*names, *preserved])), value=preserved
        ),
        gr.update(visible=True, value=current_exclude),
        gr.update(value=csv if current_exclude else ""),
    )


def _restored_tab_updates(
    state: dict[str, Any], attrs: list[str], model_mapping: dict[str, str] | None = None
) -> list:
    """Restore a snapshot together with its detector's class UI.

    The visible class selection and its choices travel alongside
    the saved values in the same Load/Paste/Reset response.
    """
    updates = {
        attr: gr.update(value=state[attr]) if attr in state else gr.update()
        for attr in attrs
    }
    dropdown_update = gr.update()
    if "ad_model" in state:
        model = state.get("ad_model") or "None"
        world = "-world" in model or is_yoloe_model(model)
        exclude = bool(state.get("ad_model_classes_exclude", False))
        csv = state.get(
            "ad_model_classes_excluded" if exclude else "ad_model_classes", ""
        ) or ""
        selected = list(dict.fromkeys(c.strip() for c in csv.split(",") if c.strip()))
        path = (
            model
            if model == MEDIAPIPE_FACE_FEATURES_MODEL
            else (model_mapping or {}).get(model, "")
        )
        names = get_model_class_names(path) if path and not world else []
        if world or model == "None" or (
            model.lower().startswith("mediapipe")
            and model != MEDIAPIPE_FACE_FEATURES_MODEL
        ):
            selected = []
            names = []
        dropdown_update = gr.update(
            choices=list(dict.fromkeys([*names, *selected])),
            value=selected,
            visible=True,
        )
        # Preserve unknown saved tokens if a model's metadata is unavailable;
        # silently erasing them would turn a narrow filter into "all classes".
        updates["ad_model_classes"] = gr.update(
            value=state.get("ad_model_classes", ""), visible=world
        )
        # YOLO-World has no NOT mode: keep its checkbox hidden and off.
        updates["ad_model_classes_exclude"] = gr.update(
            value=exclude and not world, visible=not world
        )
        updates["ad_model_classes_excluded"] = gr.update(
            value="" if world else state.get("ad_model_classes_excluded", "")
        )
    return [*(updates[attr] for attr in attrs), dropdown_update]


_CLASS_FILTER_DEFAULTS = {
    "ad_model_classes": "",
    "ad_model_classes_exclude": False,
    "ad_model_classes_excluded": "",
}


class _BoolInfotextKey(str):
    """The infotext key of a checkbox that is also an input of the script.

    The WebUI's API turns the text of such a field into the checkbox's type
    with bool(), and bool("False") is True. Called with the parameters, like
    a paste field that is a function, it gives a real bool, or None when the
    key is missing. It stays a str: "Disregard fields from pasted infotext"
    lists only the keys that are strings.
    """

    def __call__(self, params: dict[str, Any]) -> bool | None:
        value = params.get(str(self))
        return None if value is None else str(value).strip() == "True"


def _skipped_infotext_keys() -> set[str]:
    """Keys the user asked the WebUI to disregard when pasting infotext.

    The WebUI drops them before paste handlers run, so a missing key can
    also mean "leave this field alone".
    """
    try:
        from modules import shared

        return set(getattr(shared.opts, "infotext_skip_pasting", None) or [])
    except Exception:  # noqa: BLE001
        return set()


def _class_filter_infotext_fields(
    w: Widgets, n: int, model_mapping: dict[str, str] | None = None
) -> list[tuple[Any, Any]]:
    """Paste handlers for tab `n`'s class filter, including its selection.

    Infotext leaves out class-filter keys that hold their defaults, and the
    WebUI keeps a field unchanged when its key is missing, so a pasted image
    could inherit the tab's previous filter. When the tab's detector is in
    the infotext, a missing key means its default. The UI-only selection is
    pasted from the same values: the detector may not change, and then
    nothing else would update it.
    """
    names = dict(ALL_ARGS)
    model_key = names["ad_model"] + suffix(n)

    def read(params: dict[str, Any]) -> dict[str, Any] | None:
        if model_key not in params:
            return None
        skipped = _skipped_infotext_keys()
        state = {"ad_model": str(params[model_key])}
        for attr, default in _CLASS_FILTER_DEFAULTS.items():
            key = names[attr] + suffix(n)
            if key in skipped:
                state[attr] = None  # leave the field as it is
                continue
            value = params.get(key, default)
            if attr == "ad_model_classes_exclude":
                # YOLO-World has no NOT mode: its checkbox stays off.
                value = str(value).strip().lower() == "true" and not (
                    "-world" in state["ad_model"] or is_yoloe_model(state["ad_model"])
                )
            elif attr == "ad_model_classes_excluded" and (
                "-world" in state["ad_model"] or is_yoloe_model(state["ad_model"])
            ):
                value = ""  # nor an excluded list
            state[attr] = value
        return state

    def field(attr: str):
        def paste(params: dict[str, Any]):
            state = read(params)
            return None if state is None else state[attr]

        return paste

    def selection(params: dict[str, Any]):
        state = read(params)
        if state is None or None in state.values():
            return None
        return _restored_tab_updates(state, [], model_mapping)[-1]

    return [
        *((getattr(w, attr), field(attr)) for attr in _CLASS_FILTER_DEFAULTS),
        (w.ad_model_classes_dropdown, selection),
    ]


_TAB_PASTE_ATTRS = ("ad_tab_enable", "ad_inpaint_indices")


def _tab_infotext_fields(w: Widgets, n: int) -> list[tuple[Any, Any]]:
    """Paste handlers for tab `n`'s enable flag and detection numbers.

    Infotext never writes "ADetailer tab enable" (it only lists enabled tabs)
    and leaves out empty inpaint indices, and the WebUI keeps a field
    unchanged when its key is missing. Extra tabs start disabled, so a pasted
    tab stayed off and an old detection-number filter stayed in place. When
    the tab's detector is in the infotext, the tab was enabled and a missing
    indices key means empty. An image made with ADetailer lists the detector
    of every tab that ran, so a tab missing from it is switched off.
    """
    names = dict(ALL_ARGS)
    model_key = names["ad_model"] + suffix(n)

    def pasted(params: dict[str, Any], attr: str) -> bool:
        return (
            model_key in params
            and str(params[model_key]) != "None"
            and names[attr] + suffix(n) not in _skipped_infotext_keys()
        )

    def enable(params: dict[str, Any]):
        if pasted(params, "ad_tab_enable"):
            return True
        if (
            "ADetailer version" in params
            and model_key not in params
            and not {model_key, names["ad_tab_enable"] + suffix(n)}
            & _skipped_infotext_keys()
        ):
            return False  # this tab did not run for the pasted image
        return None

    def indices(params: dict[str, Any]):
        if not pasted(params, "ad_inpaint_indices"):
            return None  # leave the field as it is
        return str(params.get(names["ad_inpaint_indices"] + suffix(n), ""))

    return [(w.ad_tab_enable, enable), (w.ad_inpaint_indices, indices)]


def _sync_class_dropdown(selected: list[str] | None, exclude: bool, model: str):
    # World classes live in a separate free-text field. Loading/resetting its
    # empty fixed-class dropdown must never erase that open vocabulary.
    if model and ("-world" in model or is_yoloe_model(model)):
        return gr.update(), gr.update()
    csv = ",".join(selected or [])
    return ("" if exclude else csv), (csv if exclude else "")


def on_cn_model_update(
    cn_model_name: str | None,
    current_module: str | None = None,
    keep_none: bool = False,
):
    # The model list matches its type in any case (OpenPoseXL2): so does this.
    # None: an emptied dropdown (_EMPTIED_DROPDOWNS).
    cn_model_name = (cn_model_name or "None").lower().replace("inpaint_depth", "depth")
    cn_model_name = cn_model_name.replace("any-test", "anytest")
    cn_model_name = cn_model_name.replace("any_test", "anytest")
    for t in cn_module_choices:
        if t in cn_model_name:
            choices = cn_module_choices[t]
            # Keep a module that fits the model: Load, Paste and infotext
            # paste set the model and its module together, and this handler
            # runs after them. Forge lists "None" (no preprocessor) first: a
            # new model gets its default instead, as on AUTOMATIC1111, and
            # "None" picked afterwards stays (only a restart keeps it here).
            fits = current_module in choices and (
                keep_none or current_module != "None"
            )
            value = current_module if fits else default_cn_module(t, choices)
            return gr.update(visible=True, choices=choices, value=value)
    return gr.update(visible=False, choices=["None"], value="None")


def elem_id(item_id: str, n: int, is_img2img: bool) -> str:
    tab = "img2img" if is_img2img else "txt2img"
    suf = suffix(n, "_")
    return f"script_{tab}_adetailer_{item_id}{suf}"


def state_init(w: Widgets) -> dict[str, Any]:
    return {attr: getattr(w, attr).value for attr in ALL_ARGS.attrs}


def adui(
    num_models: int,
    is_img2img: bool,
    webui_info: WebuiInfo,
    script=None,
):
    states = []
    infotext_fields = []
    eid = partial(elem_id, n=0, is_img2img=is_img2img)

    # Load per-tab saved state from disk once per UI build. Scoped by
    # mode (txt2img vs img2img) so each pipeline has its own last-used
    # values. The dict is passed down into one_ui_group so each widget
    # can read its previous value as a default.
    saved_state = load_state("img2img" if is_img2img else "txt2img")
    if not is_img2img:  # built first: once is enough
        wait_for_library()
        if controlnet_type == "forge":
            _refresh_forge_preprocessors()

    with InputAccordion(
        value=False,
        elem_id=eid("ad_main_accordion"),
        label=ADETAILER,
        visible=True,
    ) as ad_enable:
        # Version "about" badge — CSS pulls it out of normal flow and overlays
        # it onto the accordion header. Lives inside the accordion content so
        # it's automatically hidden when the accordion is collapsed.
        # Format: brand prefix + __version__ + current git short-hash.
        # Increment the plus revision with each improvement round. The hash
        # identifies the installed commit and
        # refreshes whenever adui() rebuilds the panel after a `git pull`.
        gr.Markdown(
            _build_overlay_text(),
            elem_id=eid("ad_version"),
            elem_classes=["ad-version-overlay"],
        )

        with gr.Row():
            ad_skip_img2img = gr.Checkbox(
                label="Skip img2img",
                value=False,
                visible=is_img2img,
                elem_id=eid("ad_skip_img2img"),
            )

        infotext_fields.append((ad_enable, "ADetailer enable"))
        infotext_fields.append(
            (ad_skip_img2img, _BoolInfotextKey("ADetailer skip img2img"))
        )

        # The guide "several subjects, one LoRA each", above the tabs it
        # fills. Components only: its button is wired at the very end.
        try:
            subject_guide = subject_guide_ui(is_img2img, _guide_lora_names(webui_info))
        except Exception as e:  # noqa: BLE001 — never break the UI build
            subject_guide = None
            print(f"[-] ADetailer: the subject guide was not built: {type(e).__name__}")

        # Shared clipboard for per-tab copy/paste. Tuple of (source_tab_idx,
        # list_of_values_in_copyable_attrs_order). source_tab_idx == -1 means
        # "clipboard empty" — paste buttons stay disabled until the first copy.
        clipboard_state = gr.State((-1, []))

        all_widgets: list[Widgets] = []
        all_copy_btns: list[gr.Button] = []
        all_paste_btns: list[gr.Button] = []
        all_paste_options: list[tuple] = []
        all_presets: list[tuple] = []

        with gr.Group(), gr.Tabs():
            for n in range(num_models):
                with gr.Tab(ordinal(n + 1)):
                    (
                        w,
                        copy_btn,
                        paste_btn,
                        preset_widgets,
                        state,
                        infofields,
                        paste_options,
                    ) = one_ui_group(
                        n=n,
                        is_img2img=is_img2img,
                        webui_info=webui_info,
                        saved_tab_state=saved_state.get(str(n), {}),
                    )

                all_widgets.append(w)
                all_copy_btns.append(copy_btn)
                all_paste_btns.append(paste_btn)
                all_paste_options.append(paste_options)
                all_presets.append(preset_widgets)
                states.append(state)
                infotext_fields.extend(infofields)

        # Second pass: now that every tab's widgets + buttons exist, wire the
        # cross-tab copy/paste handlers. We need refs to ALL paste buttons to
        # update their labels when ANY tab does a copy, so this can't be done
        # inside one_ui_group.
        _wire_copy_paste(
            all_widgets, all_copy_btns, all_paste_btns, clipboard_state, num_models,
            model_mapping=webui_info.model_mapping,
            all_paste_options=all_paste_options,
            all_status_mds=[p[7] for p in all_presets],
            panel_choices=webui_info.panel_choices,
        )
        try:
            _cn_models = get_cn_models()
        except Exception:  # noqa: BLE001 — never break the UI build
            _cn_models = None
        _wire_presets(
            all_widgets,
            all_presets,
            all_paste_btns,
            clipboard_state,
            num_models,
            model_mapping=webui_info.model_mapping,
            # What a fresh build shows (sampler_names[1] in inpainting()).
            first_sampler=(
                webui_info.sampler_names[0] if webui_info.sampler_names else None
            ),
            sampler_names=webui_info.sampler_names,
            scheduler_names=webui_info.scheduler_names,
            # The endings the WebUI takes off a sampler name, per scheduler.
            scheduler_endings=[
                [x.label, getattr(x, "name", None), *(getattr(x, "aliases", None) or ())]
                for x in schedulers
            ],
            # What the override dropdowns offer (inpainting(), controlnet()).
            checkpoint_names=webui_info.checkpoints_list,
            vae_names=webui_info.vae_list,
            text_encoder_names=webui_info.text_encoders_list,
            cn_model_names=_cn_models,
            # Load finds a detector added since the start, as Generate does.
            refresh_models=webui_info.refresh_models,
            panel_choices=webui_info.panel_choices,
        )
        # Cross-tab Detection-preview wiring (also a post-loop "second pass"):
        # lets each tab's "Combine all tabs" checkbox run every tab's detector.
        _wire_detection_previews(all_widgets, webui_info, num_models, script)
        _wire_model_refresh(all_widgets, webui_info, num_models)
        # The panel's last listener, so that the ones above keep their order:
        # the one .click of the subject guide's button.
        if subject_guide is not None:
            try:
                _wire_subject_guide(
                    subject_guide, ad_enable, all_widgets, num_models, webui_info
                )
            except Exception as e:  # noqa: BLE001 — never break the UI build
                # Hidden rather than shown with a button that does nothing.
                subject_guide.components[0].visible = False
                print(
                    "[-] ADetailer: the subject guide's button was not wired: "
                    f"{type(e).__name__}"
                )

        # The full user guide lives in its own top-level "ADetailer Guide" tab
        # (opt-in, off by default — see the on_ui_tabs gate + the
        # ad_show_guide_tab setting). Leave a small, non-invasive pointer that is
        # accurate whether the tab is on or off. Static markdown only (no event
        # listeners) → index-safe. Single plain-text line (no inline markdown) so
        # it stays translatable.
        gr.Markdown(
            "📖 A full guide to every option is available as its own top tab — "
            "turn on \"Show the ADetailer Guide tab\" in Settings → ADetailer to "
            "display it.",
            elem_classes=["ad-guide-pointer"],
        )

    # Kept for "Enable ADetailer at startup" (apply_enable_at_startup). The
    # accordion is built switched off on purpose: see that function.
    _MAIN_ACCORDIONS["img2img" if is_img2img else "txt2img"] = ad_enable

    # What the host's API gives the 1st tab when a request leaves it out. A
    # request in the short form [{...}] (no enable / skip values), or [true,
    # {...}] (no skip value), leaves it in the 3rd place, where is_ad_enabled /
    # get_args find and drop it.
    if script is not None and states:
        try:
            script._ad_api_default_tab = states[0].value
        except Exception:  # noqa: BLE001 -- never break the UI build
            pass

    # components: [bool, bool, dict, dict, ...]
    components = [ad_enable, ad_skip_img2img, *states]
    return components, infotext_fields


# "Enable ADetailer at startup" (Settings -> ADetailer): which modes start with
# the main ADetailer panel switched on.
ENABLE_AT_STARTUP_CHOICES = ("Off", "txt2img", "img2img", "Both")
_ENABLE_AT_STARTUP_MODES = {
    "txt2img": ("txt2img",),
    "img2img": ("img2img",),
    "Both": ("txt2img", "img2img"),
}
# The main accordion adui() built last for each mode ("txt2img" / "img2img").
_MAIN_ACCORDIONS: dict[str, Any] = {}


def apply_enable_at_startup(choice: Any) -> list[str]:
    """Switch the main ADetailer panel on in the modes `choice` names, and
    return those modes.

    Called from the on_ui_tabs callback, which every supported WebUI runs
    AFTER building the txt2img and img2img script UIs and BEFORE it applies
    Settings > Defaults (ui-config.json). So:
    - the API keeps its default "off": it takes the script defaults from the
      UI as built (Forge Neo records them right after ui(); A1111 calls ui()
      again), never from this later change, so a request that does not ask
      for ADetailer does not run it;
    - a switched-on panel opts out of ui-config.json, the same flag the
      per-tab settings use, so the "off" that ui-config.json already holds
      for every user cannot switch it back off. With "Off" (the default)
      nothing changes and Settings > Defaults works as before.
    An unknown value counts as "Off", with one console line. Plain attribute
    changes, no Gradio listener. Never raises.
    """
    accordions = dict(_MAIN_ACCORDIONS)
    _MAIN_ACCORDIONS.clear()
    if not isinstance(choice, str) or choice not in ENABLE_AT_STARTUP_CHOICES:
        print(
            f"[-] ADetailer: unknown 'Enable ADetailer at startup' value {choice!a},"
            " using Off."
        )
        return []
    done = []
    for mode in _ENABLE_AT_STARTUP_MODES.get(choice, ()):
        acc = accordions.get(mode)
        if acc is None:
            continue
        try:
            acc.value = True
            inner = getattr(acc, "accordion", None)
            if inner is not None:
                inner.open = True
                # Forge Neo's own Defaults add this class to an open panel.
                classes = getattr(inner, "elem_classes", None)
                if isinstance(classes, list) and "input-accordion-open" not in classes:
                    classes.append("input-accordion-open")
                inner.do_not_save_to_config = True
            acc.do_not_save_to_config = True
            done.append(mode)
        except Exception:  # noqa: BLE001 - never break the UI build
            continue
    return done


def _chip_spot(first, box, size, image_size, taken):
    """Top-left corner (x, y) for a ``size`` (w, h) label chip of ``box``
    (x1, y1, x2, y2) that keeps it clear of the chips already drawn: ``taken``
    holds their [x0, y0, x1, y1] and gets this chip's too. ``first`` is the
    chip's usual spot and is kept whenever it is free and inside the image, so
    a preview without crowded boxes is drawn as before. Otherwise the chip takes
    the first free spot next to the box: above it, inside one of its corners,
    below it, beside it, or above or below it just past a chip in the way; when
    no spot is free, the one that covers the least of the other chips. Every
    spot is moved inside the image (left or up, as far as it takes); a chip
    larger than the image starts at its left or top edge, so that the start of
    the label, the number, is the part that shows. Only the chips near the box
    are compared,
    and with more than 40 of them (hundreds of boxes, as at a confidence near
    0) the chip keeps its usual spot, so such a preview stays quick. Plain
    arithmetic, no fonts."""
    w, h = size
    img_w, img_h = image_size
    x1, y1, x2, y2 = box

    def inside(sx, sy):
        # Inside the image; a chip larger than the image starts at its edge.
        return max(0, min(sx, img_w - w)), max(0, min(sy, img_h - h))

    fixed = (
        first,
        (x1, y1 - h), (x1 + 2, y1 + 2), (x1 + 2, y2 - h - 2), (x1, y2 + 2),
        (x2 - w - 2, y1 + 2), (x2 - w, y1 - h), (x2 - w, y2 + 2),
        (x1 - w - 2, y1), (x2 + 2, y1),
    )
    # Every spot, before and after it is moved inside the image, lies in the
    # area these fixed spots span: a chip that does not touch that area can be
    # neither in the way of a spot nor the chip a spot slides past.
    corners = fixed + tuple(inside(*s) for s in fixed)
    left, right = min(c[0] for c in corners), max(c[0] for c in corners) + w
    top, bottom = min(c[1] for c in corners), max(c[1] for c in corners) + h
    near = [
        r for r in taken
        if r[0] <= right and left <= r[2] and r[1] <= bottom and top <= r[3]
    ]

    def spots():
        yield from fixed
        for y in (y1 - h, y2 + 2):
            for r in near:
                if r[1] < y + h and y < r[3]:
                    yield from (
                        (x, y) for x in (r[2] + 1, r[0] - w - 1) if x1 - w < x < x2
                    )

    if len(near) > 40:
        x, y = inside(*first)
    else:
        best = None
        for sx, sy in spots():
            x, y = inside(sx, sy)
            cover = sum(
                max(0, min(x + w, r[2]) - max(x, r[0]))
                * max(0, min(y + h, r[3]) - max(y, r[1]))
                for r in near
            )
            if best is None or cover < best[0]:
                best = (cover, x, y)
            if not cover:
                break
        _cover, x, y = best
    taken.append([x, y, x + w, y + h])
    return x, y


def _draw_detection_numbers(img, bboxes, class_names=None):
    """Overlay a bold 1-based ordinal (#1, #2, …) on each detection box, in RAW
    detector order — the same order the ``ad_inpaint_indices`` filter uses — so a
    user can read a number off the single-tab Detection preview and type it to
    keep only that region. With ``class_names`` (parallel to ``bboxes``) the
    chip also names the class ("#1 eyes"): it sits where a MediaPipe plot writes
    its label, and hides it. A chip that would cover an earlier one moves next
    to its box (see _chip_spot). The chip ends with the box's share of the
    picture ("#1 12.3%", "#1 eyes 0.4%"), worked out as the "Mask min/max area
    ratio" filter does, so the value read here can be set on those sliders
    (12.3% = 0.123). Cosmetic and fully guarded: any failure (bad font,
    bad box) returns the image unchanged rather than breaking the preview."""
    try:
        from PIL import ImageDraw, ImageFont

        try:
            from adetailer.mask import bbox_ratio_label
        except Exception:  # noqa: BLE001 - the chips are drawn without the area
            bbox_ratio_label = None

        out = img.convert("RGB")
        draw = ImageDraw.Draw(out)
        fsize = max(15, out.height // 40)
        font = None
        for _fname in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
            try:
                font = ImageFont.truetype(_fname, fsize)
                break
            except Exception:  # noqa: BLE001
                continue
        if font is None:
            try:
                font = ImageFont.load_default(size=fsize)  # Pillow >= 10.1
            except Exception:  # noqa: BLE001
                font = ImageFont.load_default()
        taken = []  # the chips drawn so far, kept clear of each other
        for j, box in enumerate(bboxes):
            try:
                x1, y1, x2, y2 = (int(v) for v in box[:4])
            except Exception:  # noqa: BLE001
                continue
            label = f"#{j + 1}"
            name = ""
            if class_names and j < len(class_names) and class_names[j]:
                name = f"{class_names[j]}"
                label += f" {name}"
            # " 12.3%": the box's share of the picture ("" when not worked out).
            area = bbox_ratio_label(box, out.size) if bbox_ratio_label else ""
            area = f" {area}" if area else ""
            label += area
            try:
                tb = draw.textbbox((0, 0), label, font=font)
            except Exception:  # noqa: BLE001
                # The bitmap fallback font (Pillow < 10.1, no TrueType font
                # found) is Latin-1 only: keep the number, drop the name.
                label = f"#{j + 1}" + area
                name = ""
                tb = draw.textbbox((0, 0), label, font=font)
            # A chip wider than the picture (a long class name on a narrow,
            # tall one) ran past the right edge, where the share is: the name
            # is cut ("#1 left_ey... 3.0%") to the most letters that fit, and
            # left out when not even one does. Found by halving, to measure
            # a long name only a few times.
            if name and tb[2] - tb[0] + 8 > out.width:
                low, high = 0, len(name) - 1
                while True:
                    cut = (low + high + 1) // 2
                    short = f" {name[:cut].rstrip()}..." if cut else ""
                    label = f"#{j + 1}" + short + area
                    tb = draw.textbbox((0, 0), label, font=font)
                    if low == high:
                        break
                    if tb[2] - tb[0] + 8 <= out.width:
                        low = cut
                    else:
                        high = cut - 1
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            # Just inside the box's top-left corner, unless a chip is there.
            lx, ly = _chip_spot(
                (x1 + 2, y1 + 2), (x1, y1, x2, y2), (tw + 8, th + 7), out.size, taken
            )
            # Solid dark chip + bright number so it reads over any preview colour.
            draw.rectangle([lx, ly, lx + tw + 8, ly + th + 7], fill=(0, 0, 0))
            # A font draws its text tb[0] right of and tb[1] below the point it
            # is given, more at a larger size: start it 4 and 3 px inside the chip.
            draw.text((lx + 4 - tb[0], ly + 3 - tb[1]), label, fill=(255, 255, 0), font=font)
        return out
    except Exception:  # noqa: BLE001
        return img


def _wire_detection_previews(all_widgets, webui_info, num_models, script=None):
    """Wire every tab's Detection-preview button AFTER all tabs exist, so the
    per-tab "Combine all tabs" checkbox can run EVERY configured tab's detector
    on one image and overlay all the boxes.

    Index-safe by construction: registers exactly ONE ``.click`` per tab — the
    same count the old per-tab wiring inside ``one_ui_group`` had, just
    relocated here (mirrors ``_wire_copy_paste`` / ``_wire_presets``). The net
    number of Gradio event listeners is unchanged, so Forge's gallery buttons
    (wired after the scripts' UI) keep their fn_index and don't break. The
    checkbox has NO listener of its own; it is only read as an ``inputs`` value.
    """
    model_mapping = webui_info.model_mapping
    tab_colors = [
        (255, 64, 64),
        (64, 200, 64),
        (64, 160, 255),
        (255, 200, 0),
        (210, 64, 255),
        (0, 210, 210),
    ]

    def _preview_boxes_json(img, bboxes, plain=""):
        """The boxes of a single-tab Detection preview, for javascript/picker.js:
        the picture's size and each box as [x1, y1, x2, y2] in its pixels, in
        the order of the numbers drawn on it (box k is detection number k + 1).
        ``bboxes`` None (Combine all tabs) leaves the boxes out: nothing to
        click. ``plain`` (see _plain_picture), when given, is the same picture
        without labels, shown by picker.js while "Show labels" is off.
        An empty string when they cannot be read: the preview then works as
        before, with the numbers typed by hand."""
        try:
            import json

            data = {"w": int(img.width), "h": int(img.height)}
            if bboxes is not None:
                data["boxes"] = [[round(float(v), 1) for v in box[:4]] for box in bboxes]
            if plain:
                data["plain"] = plain
            return json.dumps(data)
        except Exception:  # noqa: BLE001
            return ""

    def _plain_picture(plain, size):
        """The preview picture without labels (only its boxes and masks), as a
        JPEG data URL for the "Show labels" switch of javascript/picker.js. At
        most 2048 px a side, to keep the page light: it is only shown at the
        preview's size. An empty string when there is none, it does not have
        the ``size`` of the labelled picture, or it cannot be encoded: the
        switch then does nothing."""
        try:
            if plain is None or tuple(plain.size) != tuple(size):
                return ""
            import base64
            import io

            pic = plain.convert("RGB")
            if max(pic.size) > 2048:
                pic = pic.copy()
                pic.thumbnail((2048, 2048))
            buf = io.BytesIO()
            pic.save(buf, format="JPEG", quality=90)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(
                "ascii"
            )
        except Exception:  # noqa: BLE001
            return ""

    def _mediapipe_plain(image, pred):
        """A MediaPipe preview without labels: only mediapipe_face_features
        writes its class names on the picture; redraw it without them."""
        if not getattr(pred, "class_names", None):
            return pred.preview
        try:
            from adetailer.mediapipe import draw_preview

            return draw_preview(image.convert("RGB").copy(), pred.bboxes, pred.masks)
        except Exception:  # noqa: BLE001
            return None

    def _predict(
        image, model_name, classes_csv, exclude_csv, exclude_mode, confidence, imgsz=0,
        plain=False,
    ):
        """Run one detector. Returns (PredictOutput | None, error_str | None).
        `imgsz` (0 = the detector's own size) is the optional HD detection resolution; it
        only affects ultralytics models — mediapipe ignores it. `plain` also asks
        an ultralytics model for its picture without labels (preview_plain)."""
        if not model_name or model_name == "None":
            return None, "no model"
        try:
            if model_name.lower().startswith("mediapipe"):
                from adetailer.mediapipe import mediapipe_predict

                return (
                    mediapipe_predict(
                        model_name,
                        image,
                        float(confidence),
                        classes=classes_csv or "",
                        exclude_classes=(exclude_csv if exclude_mode and exclude_csv else ""),
                    ),
                    None,
                )
            from adetailer.ultralytics import ultralytics_predict

            path = model_mapping.get(model_name, "")
            if not path:
                return None, f"path not found for '{model_name}'"
            try:
                from aaaaaa.helper import disable_safe_unpickle

                cm = disable_safe_unpickle()
            except Exception:  # noqa: BLE001
                from contextlib import nullcontext

                cm = nullcontext()
            with cm:
                pred = ultralytics_predict(
                    path,
                    image=image,
                    confidence=float(confidence),
                    # The script's detector device, as the real pass uses:
                    # "cpu" for --use-cpu adetailer / --lowvram / --medvram.
                    device=getattr(script, "ultralytics_device", "") or "",
                    classes=classes_csv or "",
                    exclude_classes=(exclude_csv if exclude_mode and exclude_csv else ""),
                    imgsz=int(imgsz or 0),
                    **({"plain_preview": True} if plain else {}),
                )
            note = getattr(pred, "note", "")
            if note:
                # The detector could not be used at all (for example a model
                # that is not a detection model): its reason is the answer,
                # not "No detections", with one line in the console.
                import sys as _sys

                line = f"[-] ADetailer: {note}"
                print(
                    line.encode("ascii", "backslashreplace").decode("ascii"),
                    file=_sys.stderr,
                )
                return None, note
            return pred, None
        except Exception as e:  # noqa: BLE001 — surface to the UI
            return None, str(e)

    def _make_handler(tab_idx):
        def _run(image, combine, run_inpaint, save, *flat):
            if image is None:
                return None, "⚠️ Drop an image into the Input box first."
            image = _apply_exif_orientation(image)
            per_tab = [flat[i * 5 : (i + 1) * 5] for i in range(num_models)]

            # "Also run ADetailer": run the FULL detect+inpaint pass on the
            # input image using THIS tab's settings, without regenerating
            # (issue #4). This tab's full ADetailerArgs are appended to `flat`
            # after the per-tab detector fields; rebuild them and hand off to
            # the script. run_detailer_on_image is guarded end-to-end.
            if run_inpaint:
                if script is None:
                    return None, "⚠️ ADetailer run isn't available here."
                from adetailer.args import ADetailerArgs

                arg_vals = dict(zip(list(ALL_ARGS.attrs), flat[num_models * 5 :]))
                # An emptied dropdown (see _EMPTIED_DROPDOWNS): not an error of
                # the settings, as the classes below would call it.
                if arg_vals.get("ad_model") is None:
                    return None, "⚠️ Pick a detector model first."
                try:
                    for attr in [a for a, v in arg_vals.items() if v is None]:
                        arg_vals[attr] = _emptied_value(
                            attr, arg_vals.get("ad_controlnet_model")
                        )
                    # is_api's pre-validator resolves the () sentinel to False
                    # (a plain False would be inverted to True); () is exactly
                    # what a real UI generation pass sends, so this is parity.
                    args_obj = ADetailerArgs(
                        **arg_vals,
                        is_api=(),
                    )
                except Exception as e:  # noqa: BLE001
                    return None, f"⚠️ Couldn't read this tab's settings: {e}"
                if not args_obj.ad_model or args_obj.ad_model == "None":
                    return None, "⚠️ Pick a detector model first."
                return script.run_detailer_on_image(
                    image, args_obj, save=save, tab=tab_idx
                )

            # A cut-out: its see-through part filled as "Run ADetailer on an
            # image" fills it. The colours left under it gave the detector
            # faces that the run does not see, and other numbers.
            if getattr(image, "mode", None) == "RGBA":
                try:
                    from modules import images as _images
                    from modules import shared as _host

                    image = _images.flatten(image, _host.opts.img2img_background_color)
                except Exception:  # noqa: BLE001 — with those colours, as before
                    pass
                image = image.convert("RGB")

            # Single-tab: reuse the rich ultralytics/mediapipe plot (class
            # labels + confidence baked in by the detector's own plotter).
            if not combine:
                model_name, classes_csv, exclude_csv, exclude_mode, confidence = per_tab[
                    tab_idx
                ]
                if not model_name or model_name == "None":
                    return None, "⚠️ Pick a detector model first."
                # HD preview: honour THIS tab's "Detection resolution" so the
                # single-tab preview reflects what the real pass will detect.
                # Combine-all-tabs stays at each detector's own size — it only has the 5
                # detector fields per tab, not each tab's full args. 0 = default.
                imgsz = 0
                try:
                    _full = flat[num_models * 5 :]
                    _i = list(ALL_ARGS.attrs).index("ad_detection_resolution")
                    imgsz = int(_full[_i] or 0)
                except Exception:  # noqa: BLE001
                    imgsz = 0
                pred, err = _predict(
                    image, model_name, classes_csv, exclude_csv, exclude_mode,
                    confidence, imgsz, plain=True,
                )
                if err:
                    return None, f"⚠️ Preview failed: {err}"
                n = len(pred.bboxes) if pred and pred.bboxes else 0
                if (pred is None or pred.preview is None) and n == 0:
                    return None, "ℹ️ No detections."
                _preview = pred.preview
                if _preview is not None and pred and pred.bboxes:
                    # The same picture without labels, for "Show labels".
                    _plain = getattr(pred, "preview_plain", None)
                    if _plain is None and model_name.lower().startswith("mediapipe"):
                        _plain = _mediapipe_plain(image, pred)
                    _plain = _plain_picture(_plain, _preview.size)
                    # Number each box (#1, #2, …) so the user can pick which to
                    # inpaint via the "Inpaint only these detections" field.
                    _preview = _draw_detection_numbers(
                        _preview, pred.bboxes, getattr(pred, "class_names", None)
                    )
                    # The boxes, for javascript/picker.js: clicking one on the
                    # preview writes its number into that field.
                    return (
                        _preview,
                        f"✅ {n} detection(s). Click the boxes to choose which to inpaint.",
                        _preview_boxes_json(_preview, pred.bboxes, _plain),
                    )
                return _preview, f"✅ {n} detection(s)."

            # Combined: overlay every configured tab's detections on one
            # canvas. For SEGMENTATION models we tint the real mask SHAPE (not
            # just the bbox square) so the analysed part is shown in full;
            # box-only models fall back to a filled rectangle. Readable labels
            # (tab# + class name + confidence on a filled background) go on top.
            from PIL import Image as _PILImage
            from PIL import ImageDraw, ImageFont

            try:
                from adetailer.mask import bbox_ratio_label
            except Exception:  # noqa: BLE001 - the labels go without the area
                bbox_ratio_label = None

            targets = [
                i for i in range(num_models) if per_tab[i][0] and per_tab[i][0] != "None"
            ]
            if not targets:
                return None, "⚠️ No tab has a detector model selected."

            # Run each tab's detector once; collect its results.
            results = []  # (tab_idx, color, bboxes, confs, names, masks)
            summary = []
            total = 0
            for i in targets:
                model_name, classes_csv, exclude_csv, exclude_mode, confidence = per_tab[i]
                pred, err = _predict(
                    image, model_name, classes_csv, exclude_csv, exclude_mode, confidence
                )
                if err:
                    summary.append(f"Tab{i + 1}: ERR ({err})")
                    continue
                bboxes = (pred.bboxes if pred else None) or []
                results.append(
                    (
                        i,
                        tab_colors[i % len(tab_colors)],
                        bboxes,
                        (pred.confidences if pred else None) or [],
                        getattr(pred, "class_names", None) or [],
                        (pred.masks if pred else None) or [],
                    )
                )
                total += len(bboxes)
                summary.append(f"Tab{i + 1}: {len(bboxes)}")

            # Every detector failed: that is not "no detections" (as with a
            # single tab, report the failure and its reason).
            if not results:
                return None, "⚠️ Preview failed — " + " | ".join(summary)
            if total == 0:
                return (
                    image.convert("RGB"),
                    "ℹ️ No detections across tabs — " + " | ".join(summary),
                )

            # Pass 1: tint each region with its tab colour using the detector's
            # mask (real seg shape, or bbox rectangle for box-only models) at
            # ~43% opacity via alpha compositing.
            canvas = image.convert("RGBA")
            for _i, color, _bb, _cf, _nm, masks in results:
                for m in masks:
                    if m is None:
                        continue
                    try:
                        alpha = m.convert("L").point(lambda v: v * 110 // 255)
                        tint = _PILImage.new("RGBA", canvas.size, color + (0,))
                        tint.putalpha(alpha)
                        canvas = _PILImage.alpha_composite(canvas, tint)
                    except Exception:  # noqa: BLE001 — cosmetic; skip a bad mask
                        continue
            canvas = canvas.convert("RGB")

            # Pass 2: box outlines, then readable labels on top of the tints.
            draw = ImageDraw.Draw(canvas)
            fsize = max(15, canvas.height // 45)
            line_w = max(3, canvas.height // 320)
            font = None
            for _fname in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
                try:
                    font = ImageFont.truetype(_fname, fsize)
                    break
                except Exception:  # noqa: BLE001
                    continue
            if font is None:
                try:
                    font = ImageFont.load_default(size=fsize)  # Pillow >= 10.1
                except Exception:  # noqa: BLE001
                    font = ImageFont.load_default()

            # Every outline first, then every label: drawn together, the
            # outline of a later box (3 px or wider) ran across earlier labels.
            for _i, color, bboxes, _cf, _nm, _masks in results:
                for box in bboxes:
                    x1, y1, x2, y2 = [int(v) for v in box[:4]]
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
            # The picture so far, with tints and outlines but no labels: shown
            # by picker.js while "Show labels" is off.
            plain = _plain_picture(canvas, canvas.size)
            taken = []  # the labels drawn so far, kept clear of each other
            for i, color, bboxes, confs, names, _masks in results:
                for j, box in enumerate(bboxes):
                    x1, y1, x2, y2 = [int(v) for v in box[:4]]
                    cls = names[j] if j < len(names) else f"T{i + 1}"
                    c = confs[j] if j < len(confs) else None
                    # "#<det> <tab>:<class> <conf>" — the leading #N is this tab's
                    # 1-based detection number (what the ad_inpaint_indices field
                    # for this tab expects); tabs are also colour-coded. Last,
                    # the box's share of the picture, as on the single-tab
                    # numbers: the "Mask min/max area ratio" value (12.3% = 0.123).
                    area = (
                        bbox_ratio_label(box, canvas.size) if bbox_ratio_label else ""
                    )
                    area = f" {area}" if area else ""
                    label = f"#{j + 1} {i + 1}:{cls}" + (
                        f" {c:.2f}" if c is not None else ""
                    ) + area
                    try:
                        tb = draw.textbbox((0, 0), label, font=font)
                    except Exception:  # noqa: BLE001
                        # The bitmap fallback font (Pillow < 10.1, no TrueType
                        # font found) is Latin-1 only: keep the numbers, drop
                        # the name.
                        label = f"#{j + 1} {i + 1}" + (
                            f" {c:.2f}" if c is not None else ""
                        ) + area
                        tb = draw.textbbox((0, 0), label, font=font)
                    # A label wider than the picture, as for the single-tab
                    # numbers: the class name is cut ("#1 2:left_ey... 0.90
                    # 3.0%") to the most letters that fit, then left out, then
                    # the confidence too.
                    if tb[2] - tb[0] + 8 > canvas.width:
                        head = f"#{j + 1} {i + 1}"
                        conf = f" {c:.2f}" if c is not None else ""
                        low = 0
                        # Never below 0: a class without a name ("") would
                        # leave the search with no end.
                        high = (
                            max(len(str(cls)) - 1, 0)
                            if label.startswith(head + ":")
                            else 0
                        )
                        while True:
                            cut = (low + high + 1) // 2
                            short = f":{str(cls)[:cut].rstrip()}..." if cut else ""
                            label = head + short + conf + area
                            tb = draw.textbbox((0, 0), label, font=font)
                            fits = tb[2] - tb[0] + 8 <= canvas.width
                            if low == high:
                                if fits or not conf:
                                    break
                                conf = ""
                            elif fits:
                                low = cut
                            else:
                                high = cut - 1
                    tw, th = tb[2] - tb[0], tb[3] - tb[1]
                    ly = y1 - th - 7 if (y1 - th - 7) >= 0 else y1 + 2
                    lx, ly = _chip_spot(
                        (x1, ly), (x1, y1, x2, y2), (tw + 8, th + 7), canvas.size, taken
                    )
                    draw.rectangle([lx, ly, lx + tw + 8, ly + th + 7], fill=color)
                    # The text inside the chip, as for the single-tab numbers.
                    draw.text((lx + 4 - tb[0], ly + 3 - tb[1]), label, fill=(255, 255, 255), font=font)

            return (
                canvas,
                f"✅ {total} detection(s) across {len(targets)} tab(s) — "
                + " | ".join(summary),
                # No boxes: each number belongs to its own tab, nothing to pick.
                _preview_boxes_json(canvas, None, plain) if plain else "",
            )

        # Two thin wrappers over the one _run body, one per dedicated button.
        # They bake the branch constants so _run's *flat layout is untouched:
        # _detect -> detection only, _apply -> full detect+inpaint.
        def _detect(image, combine, *flat):
            # A third value, the clickable boxes, comes only from a single-tab
            # preview with detections (Combine all tabs gives only its picture
            # without labels); every other answer clears them.
            image, status, *boxes = _run(image, combine, False, False, *flat)
            return image, status, (boxes[0] if boxes else "")

        # Cap how many result thumbnails we hand back to the gallery: a huge
        # folder would otherwise base64 hundreds of full-res images into the
        # browser and freeze the tab. Every result is still written to disk.
        _batch_gallery_cap = 30

        def _run_folder(folder, same_folder, *flat):
            # Settings > ADetailer "...uses the prompt saved in the image":
            # while the folder runs, the pass leaves out its console line for
            # each picture without a saved prompt; the folder prints one line
            # with their count at its end. Guarded: a script without the
            # attribute just prints its lines as before.
            try:
                script._ad_folder_run = True
            except Exception:  # noqa: BLE001
                pass
            try:
                return _run_folder_files(folder, same_folder, *flat)
            finally:
                try:
                    script._ad_folder_run = False
                    # The tabs warned about a checkpoint of another model
                    # family: the next folder warns again.
                    script._ad_folder_family_warned = None
                    # And those told that their detector could not be used.
                    script._ad_folder_detector_noted = None
                    # And those told that their pass names a LoRA twice.
                    script._ad_folder_lora_noted = None
                except Exception:  # noqa: BLE001
                    pass

        def _run_folder_files(folder, same_folder, *flat):
            """Batch: run the full detect+inpaint pass on EVERY image in
            `folder`. Each result is saved to the ADetailer-Inpaint outputs folder,
            or — when ``same_folder`` is on — beside its source file as
            ``<name>-ad`` (a new file; originals are kept, existing ``-ad`` inputs
            skipped). Reuses the single-image _run per file and is fully guarded,
            so one unreadable file never aborts the batch. Returns (gallery,
            status)."""
            import re as _re
            from pathlib import Path as _Path

            # The status is Markdown: a path in it is shown as typed.

            # Recognise this tool's own outputs: "<name>-ad" or "<name>-ad-<n>".
            _AD_OUT_RE = _re.compile(r"-ad(?:-\d+)?$", _re.IGNORECASE)

            try:
                base = _Path(folder)
                is_dir = base.is_dir()
            except Exception:  # noqa: BLE001
                return None, f"⚠️ Invalid folder path: {md_plain(folder)}"
            if not is_dir:
                return None, f"⚠️ Folder not found: {md_plain(folder)}"

            exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
            try:
                images = sorted(
                    f
                    for f in base.iterdir()
                    if f.is_file() and f.suffix.lower() in exts
                )
                # In same-folder mode our own outputs land here as name-ad /
                # name-ad-N; skip them so a re-run doesn't reprocess them, and
                # count them so the status says why they were left out.
                files = [
                    f for f in images if not (same_folder and _AD_OUT_RE.search(f.stem))
                ]
            except Exception as e:  # noqa: BLE001
                return None, f"⚠️ Couldn't read the folder: {md_plain(e)}"
            earlier = len(images) - len(files)
            if not files:
                if earlier:
                    # Shown as Markdown: no angle brackets in these texts.
                    return None, (
                        f"ℹ️ No images to detail: the {earlier} image(s) in that "
                        "folder end in -ad, -ad-1, -ad-2… like earlier results, "
                        "so they were skipped."
                    )
                return None, "ℹ️ No images found in that folder."

            from PIL import Image as _PILImage

            def _gc():
                # Reclaim VRAM between images so a long batch doesn't fragment
                # the card (helps on tight GPUs). Guarded: a no-op on any WebUI
                # that doesn't expose modules.devices.torch_gc.
                try:
                    from modules import devices

                    devices.torch_gc()
                except Exception:  # noqa: BLE001
                    pass

            def _webp_lossless(path):
                # Pillow does not report it, so read the source's RIFF chunks:
                # the image chunk is "VP8L" (lossless) or "VP8 " (lossy); an
                # extended file puts VP8X / ICCP / ALPH chunks before it.
                try:
                    with open(path, "rb") as fh:
                        head = fh.read(12)
                        if head[:4] != b"RIFF" or head[8:12] != b"WEBP":
                            return False
                        while True:
                            chunk = fh.read(8)
                            if len(chunk) < 8 or chunk[:4] in (b"VP8 ", b"ANMF"):
                                return False
                            if chunk[:4] == b"VP8L":
                                return True
                            size = int.from_bytes(chunk[4:8], "little")
                            fh.seek(size + (size & 1), 1)
                except OSError:
                    return False

            def _keeps_alpha(ext):
                # Whether Pillow writes the alpha channel in a file with this
                # extension: a tiny transparent picture is written to memory
                # and read back (JPEG refuses it, BMP drops it).
                try:
                    import io as _io

                    _buf = _io.BytesIO()
                    _PILImage.new("RGBA", (2, 2)).save(
                        _buf, format=_PILImage.registered_extensions()[ext]
                    )
                    _buf.seek(0)
                    with _PILImage.open(_buf) as _back:
                        return (
                            _back.mode in ("RGBA", "LA", "PA")
                            or "transparency" in _back.info
                        )
                except Exception:  # noqa: BLE001
                    return False

            gallery = []
            saved = 0
            unchanged = 0
            cancelled = 0
            not_saved = 0
            failed = 0
            run_failed = 0
            # Settings > ADetailer "...uses the prompt saved in the image":
            # pictures it found no prompt in (the pass says so in its answer,
            # also when it then fails or is cancelled).
            no_prompt = 0
            # Settings > ADetailer "...keep the transparency of the picture":
            # results saved in a file format without transparency.
            no_alpha = 0

            def _without_prompt_note(st):
                # A failed pass's answer as the reason of the folder's
                # summary, without that note (the summary counts it). What
                # the answer says after the note stays: a tab skipped for
                # its checkpoint, the warning about the tab's checkpoint.
                for note in (
                    " The image has no saved prompt,",
                    " The prompt saved in the image couldn't be read,",
                ):
                    st = st.replace(note + " so the main prompt was empty.", "")
                return st

            first_error = ""
            interrupted = False
            # _run's answers that depend only on the tab's settings, so they
            # are the same for every file: report them instead of a batch.
            settings_errors = (
                "⚠️ ADetailer run isn't available",
                "⚠️ Couldn't read this tab's settings",
                "⚠️ Pick a detector",
            )
            for f in files:
                # The whole folder runs as one host job. Its wrapper clears
                # stale flags once before entering this loop; an Interrupt/Skip
                # during any image remains visible to the next iteration.
                try:
                    from modules import shared as _sh

                    # AUTOMATIC1111's Interrupt sets only stopping_generation
                    # ("stop after the current image") when job_count > 1 and its
                    # default "interrupt after current" option is on. Honour it
                    # between files as well.
                    if (
                        _sh.state.interrupted
                        or _sh.state.skipped
                        or getattr(_sh.state, "stopping_generation", False)
                    ):
                        interrupted = True
                        break
                except Exception:  # noqa: BLE001
                    pass
                try:
                    with _PILImage.open(f) as _im:
                        # Opened straight from disk (not via Gradio), so honour
                        # the EXIF orientation ourselves or a rotated photo won't
                        # be detected.
                        im = _gray16_to_8bit(_apply_exif_orientation(_im))
                        # Keep transparency: the pass fills it with the WebUI's
                        # img2img background colour (a plain RGB convert
                        # turned it black).
                        im = im.convert(
                            "RGBA"
                            if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
                            else "RGB"
                        )
                        # Keep the source's colour profile for a copy saved
                        # beside it. Only an RGB profile matches the RGB result.
                        _icc = _im.info.get("icc_profile")
                        if not (isinstance(_icc, bytes) and _icc[16:20] == b"RGB "):
                            _icc = None
                    if same_folder:
                        # Detail WITHOUT the built-in ADetailer-Inpaint save
                        # (save=False), then write the result beside the source as
                        # <name>-ad.<ext> — originals are kept.
                        img, st = _run(im, False, True, False, *flat)
                        if img is None:
                            st = st if isinstance(st, str) else ""
                            if st.startswith(settings_errors):
                                return (gallery or None), st
                            run_failed += 1
                            no_prompt += "so the main prompt was empty" in st
                            first_error = first_error or _without_prompt_note(st)
                            continue
                        st = st if isinstance(st, str) else ""
                        no_prompt += "so the main prompt was empty" in st
                        if st.startswith("ℹ️ Cancelled"):  # cancelled -> not written
                            cancelled += 1
                        elif st.startswith("ℹ️"):  # nothing detected -> not written
                            unchanged += 1
                        else:
                            # NEVER overwrite an existing file — an original in
                            # this folder may already be named "<x>-ad", and prior
                            # runs leave their own outputs. Find the first free
                            # "<name>-ad[-N]" slot so no existing file is clobbered.
                            dst = f.with_name(f"{f.stem}-ad{f.suffix}")
                            _n = 1
                            _no_name = ""
                            try:
                                while dst.exists() and _n <= 9999:
                                    dst = f.with_name(f"{f.stem}-ad-{_n}{f.suffix}")
                                    _n += 1
                                if dst.exists():
                                    _no_name = "no free '-ad' file name left."
                            except OSError as e:  # "File name too long"
                                _no_name = str(e)
                            # Console lines in ASCII (as in adetailer/classes.py):
                            # a path a legacy code page lacks would make print
                            # raise and count the file again as unreadable.
                            if _no_name:
                                not_saved += 1  # gave up finding a free name
                                msg = (
                                    f"[-] ADetailer: couldn't save the result for "
                                    f"{f.name}: {_no_name}"
                                )
                                print(msg.encode("ascii", "backslashreplace").decode("ascii"))
                            else:
                                # The pass's parameters, the tab's ADetailer keys
                                # included, which the WebUI puts on the result
                                # only with "Write infotext to metadata" on. They
                                # are written as the WebUI writes its own: a PNG
                                # text chunk, the EXIF comment of a JPEG or WebP,
                                # nothing for BMP and TIFF.
                                _info = (getattr(img, "info", None) or {}).get("parameters")
                                if not isinstance(_info, str) or not _info:
                                    _info = None
                                try:
                                    from modules import shared as _host

                                    if not getattr(_host.opts, "enable_pnginfo", True):
                                        _info = None
                                except Exception:  # noqa: BLE001 — no setting: the result decides
                                    pass
                                _ext = f.suffix.lower()
                                # A result with the picture's transparency
                                # (Settings > ADetailer) in a file format
                                # without it is saved filled, as with the
                                # option off, and counted: filled with the
                                # WebUI's img2img background colour, as the
                                # pass filled the picture, since the result
                                # has the picture's own colours under its
                                # see-through pixels.
                                _out, _lost = img, False
                                if getattr(img, "mode", None) in (
                                    "RGBA", "LA", "PA"
                                ) and not _keeps_alpha(_ext):
                                    _out, _lost = img.convert("RGB"), True
                                    try:
                                        from modules import images as _images
                                        from modules import shared as _host

                                        _out = _images.flatten(
                                            img.convert("RGBA"),
                                            _host.opts.img2img_background_color,
                                        )
                                    except Exception:  # noqa: BLE001 — as before
                                        pass
                                try:
                                    _kw = {"icc_profile": _icc} if _icc else {}
                                    if f.suffix.lower() in {".jpg", ".jpeg"}:
                                        _out.save(dst, quality=95, subsampling=0, **_kw)
                                    elif f.suffix.lower() == ".webp":
                                        # Pillow's default is lossy at quality 80:
                                        # a lossless source stays lossless, a
                                        # lossy one gets the JPEG copy's 95.
                                        _q = (
                                            {"lossless": True}
                                            if _webp_lossless(f)
                                            else {"quality": 95}
                                        )
                                        _out.save(dst, **_q, **_kw)
                                    else:
                                        if _info and _ext == ".png":
                                            from PIL import PngImagePlugin

                                            _kw["pnginfo"] = PngImagePlugin.PngInfo()
                                            _kw["pnginfo"].add_text("parameters", _info)
                                        _out.save(dst, **_kw)
                                    saved += 1
                                    no_alpha += _lost
                                    if _info and _ext in {".jpg", ".jpeg", ".webp"}:
                                        # The WebUI's own way (piexif, which it
                                        # ships): the copy is written first and
                                        # only a complete new file replaces it (a
                                        # rewrite in place would empty it), so a
                                        # failure here only leaves it without them.
                                        _tmp = dst.with_name(dst.name + ".tmp")
                                        _made = False
                                        try:
                                            import io as _io

                                            import piexif
                                            import piexif.helper

                                            _with = _io.BytesIO()
                                            piexif.insert(
                                                piexif.dump({
                                                    "Exif": {
                                                        piexif.ExifIFD.UserComment: piexif.helper.UserComment.dump(
                                                            _info, encoding="unicode"
                                                        )
                                                    }
                                                }),
                                                dst.read_bytes(),
                                                _with,
                                            )
                                            # "x": never over a file already there.
                                            with open(_tmp, "xb") as _fh:
                                                _made = True
                                                _fh.write(_with.getvalue())
                                            _tmp.replace(dst)
                                        except Exception as e:  # noqa: BLE001 — keep the copy
                                            if _made:
                                                try:
                                                    _tmp.unlink()
                                                except OSError:
                                                    pass
                                            msg = (
                                                f"[-] ADetailer: saved {dst.name} without "
                                                f"its parameters ({e})."
                                            )
                                            print(msg.encode("ascii", "backslashreplace").decode("ascii"))
                                except Exception as e:  # noqa: BLE001 — keep the result
                                    not_saved += 1
                                    msg = f"[-] ADetailer: couldn't save {dst} ({e})."
                                    print(msg.encode("ascii", "backslashreplace").decode("ascii"))
                        if len(gallery) < _batch_gallery_cap:
                            gallery.append(img)
                        continue
                    # Default: save=True -> run_detailer_on_image writes to the
                    # ADetailer-Inpaint folder; its inpaint branch is itself
                    # guarded end-to-end and never raises.
                    img, st = _run(im, False, True, True, *flat)
                    if img is None:
                        st = st if isinstance(st, str) else ""
                        if st.startswith(settings_errors):
                            return (gallery or None), st
                        run_failed += 1
                        no_prompt += "so the main prompt was empty" in st
                        first_error = first_error or _without_prompt_note(st)
                        continue
                    st = st if isinstance(st, str) else ""
                    no_prompt += "so the main prompt was empty" in st
                    # run_detailer_on_image reports "ℹ️ …unchanged" when nothing
                    # was detected (not written); "✅ … (couldn't save …)" when it
                    # detailed the image but the disk write failed; a plain "✅ …"
                    # when it was detailed AND written. Categorise by that so the
                    # summary is honest about what actually hit disk.
                    if st.startswith("ℹ️ Cancelled"):
                        cancelled += 1
                    elif st.startswith("ℹ️"):
                        unchanged += 1
                    elif "couldn't save" in st:
                        not_saved += 1
                    else:
                        saved += 1
                        no_alpha += "The saved file has no transparency" in st
                    if len(gallery) < _batch_gallery_cap:
                        gallery.append(img)
                except Exception:  # noqa: BLE001 — skip a bad file, keep going
                    failed += 1
                finally:
                    _gc()

            # "ADetailer-Inpaint" mirrors AD_APPLY_SUBDIR in scripts/!adetailer.py
            # (that file isn't importable here — its name starts with "!").
            have = saved + unchanged + not_saved + cancelled
            dest_txt = (
                "beside each source file as name-ad"
                if same_folder
                else "saved to the 'ADetailer-Inpaint' folder"
            )
            # A cancel during the last file ends the loop before its stop check.
            interrupted = interrupted or bool(cancelled)
            if interrupted:
                head = "⏹️ Batch interrupted"
            elif not saved and (not_saved or run_failed or (failed and not unchanged)):
                # Nothing was written: every file that needed work failed or
                # could not be saved, also beside files left unchanged.
                # Unreadable files count only when none was left unchanged.
                head = "⚠️ Batch failed"
            else:
                head = "✅ Batch done"
            attempted = have + run_failed + failed
            scope = f"{attempted}/{len(files)}" if interrupted else f"{len(files)}"
            status = (
                f"{head} — {scope} image(s): {saved} detailed and "
                f"{dest_txt}"
            )
            if unchanged:
                status += f", {unchanged} left unchanged (nothing to inpaint)"
            if cancelled:
                status += f", {cancelled} cancelled (left unchanged)"
            if not_saved:
                status += f", {not_saved} detailed but not saved (see console)"
            if no_alpha:
                status += (
                    f", {no_alpha} saved without their transparency (their file "
                    "format has none)"
                )
                import sys as _sys

                # One line for the whole folder, without file names.
                print(
                    f"[-] ADetailer: {no_alpha} image(s) of the folder were saved "
                    "without their transparency: their file format has none.",
                    file=_sys.stderr,
                )
            if run_failed:
                # The answer's own "(see console)" would be said twice.
                reason = first_error.removeprefix("⚠️").strip()
                reason = reason.replace(" (see console)", "").rstrip(".")
                status += f", {run_failed} failed ({reason} — see console)"
            if failed:
                status += f", {failed} skipped (unreadable)"
            if no_prompt:
                status += (
                    f", {no_prompt} without a saved prompt that could be read"
                    " (main prompt left empty)"
                )
                import sys as _sys

                # One line for the whole folder, without file names.
                print(
                    f"[-] ADetailer: {no_prompt} image(s) of the folder had no "
                    "saved prompt that could be read; their main prompt was empty.",
                    file=_sys.stderr,
                )
            if earlier:
                status += (
                    f", {earlier} skipped as earlier results"
                    " (name ending in -ad, -ad-1, -ad-2…)"
                )
            if have > len(gallery):
                status += f" — showing the first {len(gallery)} in the gallery"
            status += "."
            return (gallery or None), status

        def _apply(image, folder, same_folder, save, *flat):
            # ad_apply_output is a gr.Gallery, so results are ALWAYS a list
            # (None -> clears the gallery on error / nothing detected). A folder
            # path takes priority over the single dropped image.
            folder = (folder or "").strip().strip('"').strip("'")
            if folder:
                # A WebUI started with --hide-ui-dir-config (a shared one) blocks
                # its own folder batches. Do the same, before touching the path,
                # so the answer doesn't tell whether a folder exists either.
                try:
                    from modules import shared as _sh

                    hide_dirs = getattr(
                        getattr(_sh, "cmd_opts", None), "hide_ui_dir_config", False
                    )
                except Exception:  # noqa: BLE001 — no host flag: nothing to respect
                    hide_dirs = False
                if hide_dirs:
                    return (
                        None,
                        "⚠️ Folder batch is disabled: the WebUI was started with --hide-ui-dir-config.",
                    )
                return _run_folder(folder, same_folder, *flat)
            img, status = _run(image, False, True, save, *flat)
            return ([img] if img is not None else None), status

        return _detect, _apply

    for i, w in enumerate(all_widgets):
        # Shared tail read by BOTH buttons: every tab's 5 detector fields (so
        # "Combine all tabs" can reach them) + THIS tab's full ADetailerArgs in
        # ALL_ARGS order (so the apply branch can rebuild the args). Read as
        # inputs only — adds NO .change listener (index-safe).
        tail = []
        for t in all_widgets:
            tail += [
                t.ad_model,
                t.ad_model_classes,
                t.ad_model_classes_excluded,
                t.ad_model_classes_exclude,
                t.ad_confidence,
            ]
        tail += w.tolist()

        detect_fn, apply_fn = _make_handler(i)
        # One dedicated button per sub-accordion. Two per-tab .click handlers are
        # index-safe: the host gallery's send-to buttons don't depend on
        # ADetailer's listener count (which already scales 1-15x with the "max
        # models" slider). The checkboxes stay listener-free. No `queue=`: they
        # follow the app's queue, which is on by default everywhere; a forced
        # queue=True stops a Gradio 3 WebUI started with --no-gradio-queue.
        w.ad_preview_btn.click(
            fn=wrap_adetailer_detection(detect_fn),
            inputs=[w.ad_preview_input, w.ad_preview_all_tabs, *tail],
            outputs=[w.ad_preview_output, w.ad_preview_status, w.ad_preview_boxes],
        )
        w.ad_apply_btn.click(
            fn=wrap_adetailer_job(apply_fn),
            inputs=[
                w.ad_apply_input,
                w.ad_apply_folder,
                w.ad_apply_same_folder,
                w.ad_apply_save,
                *tail,
            ],
            outputs=[w.ad_apply_output, w.ad_apply_status],
        )


# Copy/paste includes EVERY ADetailer arg by default — user explicitly
# requested this. Keeping the exclusion mechanism in place (empty for now)
# so it's a one-line revert if we ever want to carve out exceptions.
_COPY_EXCLUDE_ATTRS: frozenset[str] = frozenset()

# Sentinel "no preset selected" entry. Lives as the first choice in every
# preset dropdown so the user can switch back to a clean state without
# losing the saved presets.
PRESET_NONE = "(none)"

# Every preset dropdown built in this process (txt2img and img2img), as weak
# references so that a rebuilt UI does not keep the old one alive.
_PRESET_DROPDOWNS: list = []


def _sync_preset_choices(names: list[str]) -> None:
    # A browser reload is served the page config Gradio built at startup, which
    # holds each dropdown's own choices list: update those lists in place so a
    # reload lists every saved preset. Gradio 3 keeps plain strings, Gradio 4
    # (label, value) pairs. Best effort: a failure keeps the old list.
    for ref in list(_PRESET_DROPDOWNS):
        try:
            dd = ref()
            if dd is None:
                _PRESET_DROPDOWNS.remove(ref)
                continue
            cur = dd.choices
            if isinstance(cur, list) and cur:
                cur[:] = (
                    [(n, n) for n in names]
                    if isinstance(cur[0], (tuple, list))
                    else list(names)
                )
        except Exception:  # noqa: BLE001 — never cost the action its result
            pass


# Every detector dropdown built in this process, as weak references (see
# _PRESET_DROPDOWNS), so the 🔄 button can update the page config too.
_MODEL_DROPDOWNS: list = []


def _model_choices(names: list[str], n: int) -> list[str]:
    # As one_ui_group builds them: "None" last on the 1st tab, first after.
    return [*names, "None"] if n == 0 else ["None", *names]


def _set_startup_value(dd, value: Any, prop: str = "value") -> None:
    # What a browser reload shows in `dd`. The tab's state reads the menu
    # itself; the page reads the config made from it at startup, which holds
    # the list of choices itself (see _sync_preset_choices) but its own value.
    setattr(dd, prop, value)
    try:
        from modules import shared

        components = shared.demo.config["components"]
    except (ImportError, AttributeError, KeyError, TypeError):
        return
    for component in components:
        if component["id"] == dd._id and component["props"].get("elem_id") == dd.elem_id:
            component["props"][prop] = value


def _sync_model_choices(dropdowns: list, names: list[str]) -> None:
    # A browser reload is served the page config built at startup: update each
    # detector dropdown's own choices list in place, as _sync_preset_choices
    # does, so a reload lists the refreshed detectors. The detector the tab
    # started with comes back too: one that is gone gives way to the tab's
    # first choice, as in the open page. Best effort.
    for dd in dropdowns:
        try:
            cur = dd.choices
            if not isinstance(cur, list) or not cur:
                continue
            first = "None" in (cur[0] if isinstance(cur[0], (tuple, list)) else [cur[0]])
            new = ["None", *names] if first else [*names, "None"]
            pairs = isinstance(cur[0], (tuple, list))
            cur[:] = [(x, x) for x in new] if pairs else new
            if isinstance(dd.value, str) and dd.value not in new:
                _set_startup_value(dd, new[0])
                if new[0] != "None":  # as one_ui_group does at a restart
                    # The class fields as this detector's own .change leaves
                    # them: no filter, its classes in the menu, and the boxes
                    # that a YOLO-World detector shows or hides.
                    widgets, updates = getattr(dd, "ad_class_filter", ((), None))
                    for widget, update in zip(widgets, updates(new[0]) if widgets else ()):
                        for prop in ("value", "visible", "choices"):
                            if prop in update:
                                found = update[prop]
                                if prop == "choices" and pairs:
                                    found = [
                                        c if isinstance(c, tuple) else (c, c) for c in found
                                    ]
                                _set_startup_value(widget, found, prop)
        except Exception:  # noqa: BLE001 — never cost the action its result
            pass


def _added_model_update(update, model, n: int, model_mapping) -> Any:
    # A detector found since the menus were built (🔄, Load, Generate, an API
    # request, a paste), or removed by a 🔄 and put back, may not be one of
    # this menu's choices: list the detectors, as 🔄 does, or Gradio 4 shows
    # a value that is not a choice empty.
    if (
        model_mapping
        and isinstance(model, str)
        and model != "None"
        and model in model_mapping
    ):
        return gr.update(choices=_model_choices(list(model_mapping), n), value=model)
    return update


class _ModelInfotextKey(str):
    """The infotext key of a tab's detector. With the key alone the WebUI
    sends only the value, and on Gradio 4 a detector added after the menu was
    built left the menu empty, though Generate used it. A str, as
    _BoolInfotextKey is, for "Disregard fields from pasted infotext"."""

    def __new__(cls, n: int, model_mapping):
        key = super().__new__(cls, dict(ALL_ARGS)["ad_model"] + suffix(n))
        key.tab, key.model_mapping = n, model_mapping
        return key

    def __call__(self, params: dict[str, Any]):
        model = params.get(str(self))
        if model is None:
            return None  # leave the field as it is
        return _added_model_update(str(model), str(model), self.tab, self.model_mapping)


# The dropdowns whose lists can grow while the WebUI runs: their name in
# WebuiInfo.panel_choices() and the choices before it.
_GROWING_DROPDOWNS = {
    "ad_checkpoint": ("checkpoint", ["Use same checkpoint"]),
    "ad_vae": ("VAE", ["Use same VAE"]),
    "ad_text_encoder": (
        "text encoder",
        ["Use same text encoder", "None (use detailer checkpoint's own)"],
    ),
    "ad_controlnet_model": ("ControlNet model", ["None", "Passthrough"]),
}


def _choices_now(attr: str, panel_choices) -> list[str]:
    """What the dropdown would offer if it was built now. Empty when that is
    not known. Never raises."""
    if attr not in _GROWING_DROPDOWNS:
        return []
    name, head = _GROWING_DROPDOWNS[attr]
    try:
        names = (
            get_cn_models(fresh=True)
            if attr == "ad_controlnet_model"
            else panel_choices()[name]
        )
        return [*head, *names]
    except Exception:  # noqa: BLE001
        return []


# The dropdowns whose menu got the choices of now in some tab.
_GROWN_MENUS: set[str] = set()


def _menu_update(attr: str, value: Any, built: list[str], panel_choices):
    """The update that shows `value` in one of _GROWING_DROPDOWNS, with the
    choices of now when it is not among those the panel was built with. Once a
    menu got them every value brings them: a name can have got its hash since,
    and that menu no longer has it as it was. None: the value alone will do."""
    known = value in built
    if known and attr not in _GROWN_MENUS:
        return None
    now = _choices_now(attr, panel_choices)
    # Also one that got its hash since another tab's menu got it.
    listed = known or value in now or (
        isinstance(value, str) and any(_same_model(value, name) for name in now)
    )
    if not now or not listed:
        return None
    _GROWN_MENUS.add(attr)
    return gr.update(choices=list(dict.fromkeys([*now, value])), value=value)


def _built_choices(dropdown) -> list[str]:
    # Gradio 4 keeps each choice as (label, value).
    return [
        c[1] if isinstance(c, (tuple, list)) else c
        for c in getattr(dropdown, "choices", None) or []
    ]


class _ChoiceInfotextKey(str):
    """The infotext key of one of _GROWING_DROPDOWNS. A model added since the
    panel was built, or whose name got its hash since, comes with the choices
    of now, or Gradio 4 shows it empty. A str, as _ModelInfotextKey."""

    def __new__(cls, attr: str, n: int, built: list[str], panel_choices):
        key = super().__new__(cls, dict(ALL_ARGS)[attr] + suffix(n))
        key.attr, key.built, key.panel_choices = attr, built, panel_choices
        return key

    def __call__(self, params: dict[str, Any]):
        value = params.get(str(self))
        if value is None:
            return None  # leave the field as it is
        value = str(value)
        update = _menu_update(self.attr, value, self.built, self.panel_choices)
        return value if update is None else update


def _wire_model_refresh(all_widgets, webui_info, num_models):
    """The 🔄 button next to each tab's detector menu: read the detector
    folders again and update the menu of every tab.

    One .click per tab, wired after every tab exists so it can update them all
    (like _wire_detection_previews). A tab keeps its detector while it is
    still installed; otherwise it takes the tab's first choice, as at startup.
    """
    dropdowns = [w.ad_model for w in all_widgets[:num_models]]

    def one_per_output(updates):
        # With "Max tabs" at 1 there is one output, and Gradio wraps what it
        # gets in a list by itself: a list here would reach the menu as its
        # value.
        return updates[0] if len(updates) == 1 else updates

    def refresh(*current):
        try:
            if callable(webui_info.refresh_models):
                names = list(webui_info.refresh_models())
            else:
                names = list(webui_info.model_mapping)
        except Exception:  # noqa: BLE001 — keep the menus as they are
            return one_per_output([gr.update() for _ in current])
        live = [ref() for ref in list(_MODEL_DROPDOWNS)]
        _sync_model_choices([dd for dd in live if dd is not None], names)
        updates = []
        for n, value in enumerate(current):
            choices = _model_choices(names, n)
            keep = value if value in choices else choices[0]
            updates.append(gr.update(choices=choices, value=keep))
        return one_per_output(updates)

    for w in all_widgets[:num_models]:
        w.ad_model_refresh.click(
            fn=refresh, inputs=dropdowns, outputs=dropdowns, queue=False
        )


# One plain block, without inline markdown, so that it stays translatable.
_SUBJECT_GUIDE_INTRO = (
    "Pick a LoRA and a few words for each subject, then press the button. The "
    "guide fills the 1st tab (and the 2nd with the last choice of What to redraw): detector, "
    "one prompt part per subject, and the settings that keep the parts in order. "
    "The prompt those tabs had is replaced, and their Inpaint denoising strength "
    "is set to 0.6. The subjects are the biggest people "
    "in the picture, as many as People in the picture below says, counted from "
    "left to right: Subject 1 is the leftmost of them. This needs Settings → "
    "ADetailer → Sort bounding boxes by set to Position (left to right): the "
    "status under the button says when it is not. Leave a row empty to leave "
    "that subject as it is. The subjects are easier to recognise when the main "
    "prompt already describes them: colours, clothes, who is on the left and who "
    "on the right. Keep these LoRAs out of the main prompt. Everything "
    "can be edited afterwards."
)
_SUBJECT_GUIDE_PEOPLE_INFO = (
    "How many people the guide counts: the biggest ones, from left to right. "
    "Auto counts up to the last row filled. Set it when the picture has more "
    "people than rows filled: the rows then go to the leftmost of the people "
    "counted, not to the biggest ones."
)
_SUBJECT_GUIDE_MODE_INFO = (
    "Whole person redraws each person inside their outline, so body and "
    "clothes follow the LoRA too. Face only redraws the faces. The last choice "
    "redraws each person on the 1st tab and then their face on the 2nd."
)


def _no_latex(markdown: Any) -> dict:
    """``latex_delimiters=[]`` for a gr.Markdown that quotes a typed text: no
    formula is looked for in it. Gradio 3.41 reads "$...$" as a formula in
    the page it has drawn, where a "$" written as a character reference is a
    "$" again, so a name such as a$b$c would not be shown as typed. Empty on
    a Gradio whose Markdown has no such parameter."""
    import inspect

    try:
        params = inspect.signature(markdown).parameters
    except (TypeError, ValueError):
        return {}
    return {"latex_delimiters": []} if "latex_delimiters" in params else {}


# Every LoRA menu of the subject guide built in this process (txt2img and
# img2img), as weak references (see _PRESET_DROPDOWNS), so the guide's button
# can update the page config too.
_GUIDE_LORA_DROPDOWNS: list = []


def _sync_lora_choices(dropdowns: list, choices: list[str]) -> bool:
    # A browser reload is served the page config built at startup: update each
    # LoRA menu's own choices list in place, as _sync_model_choices does for
    # the detectors, so a reload lists the LoRAs the last click listed. Gradio
    # 3 keeps plain strings, Gradio 4 (label, value) pairs. Best effort: True
    # when every menu given was updated.
    done = True
    for dd in dropdowns:
        try:
            cur = dd.choices
            if not isinstance(cur, list) or not cur:
                done = False
                continue
            cur[:] = (
                [(x, x) for x in choices]
                if isinstance(cur[0], (tuple, list))
                else list(choices)
            )
        except Exception:  # noqa: BLE001 — never cost the action its result
            done = False
    return done


@contextmanager
def _hidden_if_unfinished(box):
    """Hide `box` when what is built inside it raises: the panel goes on
    without the guide, and half a box (rows without their button) would
    stay on screen."""
    try:
        yield
    except Exception:
        try:
            box.visible = False
        except Exception:  # noqa: BLE001 — the first error is the one to tell
            pass
        raise


def _subject_row_id(eid, row: int, field: str) -> str:
    """The elem_id of a field of the guide's subject row `row` (1-4)."""
    return eid(f"ad_subject_guide_{field}_{row}")


def _guide_lora_names(webui_info, which: str = "lora_names") -> list[str] | dict[str, str]:
    """The LoRA names the WebUI knows now; [] when it cannot tell. With
    "lora_aliases", the other names a tag can take there: a dict of each
    one with its LoRA file when the WebUI tells them (build_subject_guide)."""
    try:
        reader = getattr(webui_info, which, None)
        names = reader() if callable(reader) else []
        if isinstance(names, dict):
            return {
                name: file
                for name, file in list(names.items())
                if isinstance(name, str) and isinstance(file, str)
            }
        return [name for name in names if isinstance(name, str)]
    except Exception:  # noqa: BLE001 — the menus then offer "None" and typing
        return []


def subject_guide_ui(is_img2img: bool, lora_names: list[str]) -> SimpleNamespace:
    """The closed box "Guide: several subjects, one LoRA each": what to
    redraw, how many people to count, four subject rows (LoRA, weight,
    words), the button and a status.

    Service components only: none is in ALL_ARGS or in what adui returns, so
    they stay out of the script's arguments, the infotext, the presets,
    user_state.json and the API, and each one opts out of ui-config.json.
    No listener here: the button's one .click is _wire_subject_guide.
    """
    eid = partial(elem_id, n=0, is_img2img=is_img2img)
    choices = lora_choices(lora_names)
    # lora_choices: the list the menus show (see _wire_subject_guide).
    guide = SimpleNamespace(loras=[], weights=[], words=[], lora_choices=list(choices))
    with gr.Accordion(
        "Guide: several subjects, one LoRA each",
        open=False,
        elem_id=eid("ad_subject_guide"),
        elem_classes=["ad-subject-guide"],
    ) as accordion, _hidden_if_unfinished(accordion):
        intro = gr.Markdown(_SUBJECT_GUIDE_INTRO, elem_classes=["ad-subject-guide-intro"])
        guide.mode = gr.Radio(
            label="What to redraw",
            choices=list(GUIDE_MODES),
            value=GUIDE_MODES[0],
            info=_SUBJECT_GUIDE_MODE_INFO,
            elem_id=eid("ad_subject_guide_mode"),
        )
        # Without it the tab keeps as many of the biggest people as the last
        # filled row says: with two people and one row, the bigger one.
        guide.people = gr.Radio(
            label="People in the picture",
            choices=list(PEOPLE_CHOICES),
            value=PEOPLE_CHOICES[0],
            info=_SUBJECT_GUIDE_PEOPLE_INFO,
            elem_id=eid("ad_subject_guide_people"),
        )
        for i in range(1, GUIDE_SUBJECTS + 1):
            # The rows explain themselves (label, example, the text above):
            # no info line and no tooltip of their own.
            row_id = partial(_subject_row_id, eid, i)
            with gr.Row():
                guide.loras.append(
                    gr.Dropdown(
                        label=f"Subject {i} LoRA",
                        # A list of its own for each menu.
                        choices=list(choices),
                        value=NO_LORA,
                        # A LoRA added since the start can be typed, and a
                        # WebUI without a LoRA list still takes a name.
                        allow_custom_value=True,
                        scale=2,
                        elem_id=row_id("lora"),
                    )
                )
                guide.weights.append(
                    gr.Slider(
                        label=f"Subject {i} weight",
                        minimum=0.0,
                        maximum=2.0,
                        step=0.05,
                        value=DEFAULT_WEIGHT,
                        scale=1,
                        elem_id=row_id("weight"),
                    )
                )
                guide.words.append(
                    gr.Textbox(
                        label=f"Subject {i} words",
                        value="",
                        lines=1,
                        placeholder="woman, red hair, green dress",
                        scale=3,
                        elem_id=row_id("words"),
                    )
                )
        guide.button = gr.Button(
            value="✨ Fill the tabs", elem_id=eid("ad_subject_guide_fill")
        )
        # A class of its own: "ad-preset-status" lines fade after a few
        # seconds (preset-status-fade.js), and this one has to stay readable.
        guide.status = gr.Markdown(
            value="",
            elem_id=eid("ad_subject_guide_status"),
            elem_classes=["ad-subject-guide-status"],
            **_no_latex(gr.Markdown),
        )
    guide.components = [
        accordion, intro, guide.mode, guide.people, *guide.loras, *guide.weights,
        *guide.words, guide.button, guide.status,
    ]
    # Choices of the moment, not settings: the WebUI's ui-config.json tracks
    # labelled components by label and would bring them back at every start.
    for component in guide.components:
        try:
            component.do_not_save_to_config = True
        except Exception:  # noqa: BLE001 — never break UI build over a flag
            pass
    try:
        _GUIDE_LORA_DROPDOWNS.extend(weakref.ref(d) for d in guide.loras)
    except Exception:  # noqa: BLE001 — then only a reload shows an old list
        pass
    return guide


def _wire_subject_guide(guide, ad_enable, all_widgets, num_models, webui_info):
    """The guide's "Fill the tabs" button: its one .click.

    Called last in adui(), after every other listener of the panel, so those
    keep their order. It reads the guide's choices, "Enable this tab" of every
    tab, the prompt of the tabs it can write (the 1st, and the 2nd when there
    is one: also to tell when the 2nd is left on with the parts of an earlier
    fill) and, when the WebUI gave it, the main prompt (never written). It
    writes the status, "Enable ADetailer", the GUIDE_ATTRS of those tabs with
    their classes menu, and the choices of the four LoRA menus (only when the
    WebUI's list changed since they were last written). What to write
    is decided by build_subject_guide; a setting it leaves out, and every
    setting when it only has something to say, gets an update that changes
    nothing.
    """
    tabs = list(all_widgets[:num_models])
    targets = tabs[:2]
    attrs = list(GUIDE_ATTRS)
    model_mapping = webui_info.model_mapping
    main_prompt = getattr(webui_info, "main_prompt", None)
    inputs = [
        guide.mode,
        guide.people,
        *(c for row in zip(guide.loras, guide.weights, guide.words) for c in row),
        *(w.ad_tab_enable for w in tabs),
        *(w.ad_prompt for w in targets),
        *([main_prompt] if main_prompt is not None else []),
    ]
    outputs = [
        guide.status,
        ad_enable,
        *(getattr(w, attr) for w in targets for attr in attrs),
        *(w.ad_model_classes_dropdown for w in targets),
        *guide.loras,
    ]
    # ad_enable, the tabs' settings and their classes menus.
    n_settings = 1 + len(targets) * (len(attrs) + 1)

    # The list this side's menus show: the one they were built with, then the
    # last one a click wrote.
    shown = [list(getattr(guide, "lora_choices", None) or [])]

    def menus(names):
        # The LoRAs the WebUI lists now (no disk scan). Choices only: the
        # value stays what the user picked or typed.
        if not names:
            return [gr.update() for _ in guide.loras]
        choices = lora_choices(names)
        if choices == shown[0]:
            # The list the menus already show: with thousands of LoRAs,
            # sending it again four times is megabytes at every click.
            return [gr.update() for _ in guide.loras]
        # A page reload is served the lists the components hold: without
        # this it would bring the menus back to the list of the start-up.
        live = [ref() for ref in list(_GUIDE_LORA_DROPDOWNS)]
        mine = {id(dd) for dd in guide.loras}
        _sync_lora_choices(
            [dd for dd in live if dd is not None and id(dd) not in mine], choices
        )
        if _sync_lora_choices(list(guide.loras), choices):
            # Only then is the new list what a reloaded page shows too.
            shown[0] = choices
        return [gr.update(choices=list(choices)) for _ in guide.loras]

    def fill(mode=None, people=None, *values):
        # A new update for every output: Gradio 4 empties an update dict in
        # place while it sends it, so a shared one would reach only the first.
        try:
            names = _guide_lora_names(webui_info)
            n = GUIDE_SUBJECTS * 3
            subjects = [values[i : i + 3] for i in range(0, n, 3)]
            rest = values[n:]
            enabled = rest[: len(tabs)]
            old_prompts = rest[len(tabs) : len(tabs) + len(targets)]
            main = None
            if main_prompt is not None and len(rest) > len(tabs) + len(targets):
                main = rest[len(tabs) + len(targets)]
            strip = getattr(webui_info, "strip_comments", None)
            if isinstance(main, str) and callable(strip):
                # The WebUI reads the LoRAs of the main prompt without its
                # comments: a tag in a comment acts nowhere.
                try:
                    main = strip(main)
                except Exception:  # noqa: BLE001 — the text as typed
                    pass
            try:
                sort, more = webui_info.sort_order()
            except Exception:  # noqa: BLE001 — the status then says "not readable"
                sort = more = None
            try:
                reads_lyco = webui_info.reads_lyco() is True
            except Exception:  # noqa: BLE001 — unknown: a lyco tag is told
                reads_lyco = False
            result = build_subject_guide(
                mode,
                subjects,
                installed_models=list(model_mapping or ()),
                num_tabs=len(tabs),
                sort_order=sort,
                more_sort_order=more,
                enabled_tabs=enabled,
                old_prompts=old_prompts,
                main_prompt=main,
                people=people,
                # Only the comment marks of this WebUI are told ("#" alone
                # on AUTOMATIC1111), and none with prompt comments off.
                comment_marks=host_comment_marks(
                    getattr(webui_info, "strip_comments", None)
                ),
                # A name the WebUI does not know is told (a translated
                # "None", a typing mistake); one typed in another letter
                # case or with its file ending is written as listed.
                lora_names=names,
                lora_aliases=_guide_lora_names(webui_info, "lora_aliases"),
                # Forge and Forge Neo skip a <lyco:...> tag: told unless this
                # WebUI surely reads it.
                reads_lyco=reads_lyco,
            )
            if not result.tabs:
                return [
                    _md_safe(result.status),
                    *(gr.update() for _ in range(n_settings)),
                    *menus(names),
                ]
            widget_updates = []
            classes_updates = []
            for i in range(len(targets)):
                state = result.tabs.get(i)
                if state is None:
                    widget_updates.extend(gr.update() for _ in attrs)
                    classes_updates.append(gr.update())
                    continue
                # The way of Load preset: the values with their classes menu.
                restored = _restored_tab_updates(dict(state), attrs, model_mapping)
                if "ad_model" in state:
                    at = attrs.index("ad_model")
                    restored[at] = _added_model_update(
                        restored[at], state["ad_model"], i, model_mapping
                    )
                widget_updates.extend(restored[:-1])
                classes_updates.append(restored[-1])
            return [
                _md_safe(result.status),
                gr.update(value=True),
                *widget_updates,
                *classes_updates,
                *menus(names),
            ]
        except Exception as e:  # noqa: BLE001 — a guide never costs the panel
            # The kind of error and where, not its text: that can hold a
            # full path of this PC, and console lines end up in bug reports.
            tb = e.__traceback__
            while tb is not None and tb.tb_next is not None:
                tb = tb.tb_next
            where = (
                f"{tb.tb_frame.f_code.co_name}, line {tb.tb_lineno}"
                if tb is not None
                else "an unknown place"
            )
            print(
                "[-] ADetailer: the subject guide could not fill the tabs: "
                f"{type(e).__name__} in {where}"
            )
            return [
                "⚠️ The guide could not fill the tabs "
                f"({type(e).__name__}): nothing was changed. The console says "
                "where it stopped.",
                *(gr.update() for _ in range(len(outputs) - 1)),
            ]

    guide.button.click(fn=fill, inputs=inputs, outputs=outputs, queue=False)


def _copyable_attrs() -> list[str]:
    return [a for a in ALL_ARGS.attrs if a not in _COPY_EXCLUDE_ATTRS]


def _wire_copy_paste(
    all_widgets: list[Widgets],
    all_copy_btns: list[gr.Button],
    all_paste_btns: list[gr.Button],
    clipboard_state: gr.State,
    num_models: int,
    model_mapping: dict[str, str] | None = None,
    all_paste_options: list[tuple] | None = None,
    all_status_mds: list | None = None,
    panel_choices: Any = None,
) -> None:
    attrs = _copyable_attrs()

    def as_generate(values) -> dict[str, Any]:
        # An emptied dropdown (see _EMPTIED_DROPDOWNS), as Generate reads it.
        state = dict(zip(attrs, values))
        for attr in [a for a, v in state.items() if v is None]:
            state[attr] = _emptied_value(attr, state.get("ad_controlnet_model"))
        return state

    # Wire each Copy button: capture this tab's values into clipboard_state and
    # update all paste-button labels in one event.
    for src_idx in range(num_models):
        src_widget_refs = [getattr(all_widgets[src_idx], a) for a in attrs]

        def _make_copy_fn(idx: int):
            def _copy_fn(*values):
                new_clip = (idx, list(values))
                # Short post-Copy label (was "📥 Paste settings from Nth tab
                # here" — 36 chars, overflowed the 160px min_width and the
                # 📥 emoji rendered weirdly in Chromium). Shorter form
                # fits cleanly + keeps the emoji legible.
                label = f"\U0001F4E5 Paste from {ordinal(idx + 1)} tab"
                paste_updates = []
                for j in range(num_models):
                    if j == idx:
                        paste_updates.append(
                            gr.update(
                                value="\U0001F4E5 Paste settings",
                                interactive=False,
                            )
                        )
                    else:
                        paste_updates.append(
                            gr.update(value=label, interactive=True)
                        )
                return (new_clip, *paste_updates)

            return _copy_fn

        all_copy_btns[src_idx].click(
            fn=_make_copy_fn(src_idx),
            inputs=src_widget_refs,
            outputs=[clipboard_state, *all_paste_btns],
            queue=False,
        )

    # Wire each Paste button: read clipboard_state and apply to this tab's
    # widgets. No-op if clipboard is empty or paste is on the source tab.
    # The UI-only ad_model_classes_dropdown isn't part of ALL_ARGS, so we
    # restore its detector-specific choices and include/exclude selection
    # explicitly and append it to the outputs.
    #
    # The tab's "Swap with the copied tab" and "Paste into every tab"
    # checkboxes widen the scope, like "Reset every tab" does for Reset:
    # still ONE .click per tab (index-safe). Gradio output lists are static,
    # so the outputs always span every tab, and a tab the paste does not
    # reach gets gr.update() no-ops. Swap also reads this tab's current
    # values, which go to the copied tab, and then empties the clipboard: the
    # copy no longer matches either tab.
    options = all_paste_options or [(None, None)] * num_models
    status_mds = list(all_status_mds or [])
    all_widget_refs = [
        getattr(all_widgets[i], a) for i in range(num_models) for a in attrs
    ]
    all_dropdowns = [_w.ad_model_classes_dropdown for _w in all_widgets]

    for dst_idx in range(num_models):
        dst_widget_refs = [getattr(all_widgets[dst_idx], a) for a in attrs]
        swap_cb, all_cb = options[dst_idx]

        def _make_paste_fn(idx: int, n_attrs: int):
            def _paste_fn(clipboard, swap=False, to_all=False, *current):
                source_idx, values = clipboard
                clip_update = gr.update()
                paste_updates = [gr.update() for _ in range(num_models)]
                status_updates = [gr.update() for _ in status_mds]
                targets: dict[int, dict[str, Any]] = {}
                if (
                    0 <= source_idx < num_models
                    and source_idx != idx
                    and len(values) == n_attrs
                ):
                    copied = as_generate(values)
                    if swap and to_all:
                        if status_updates:
                            status_updates[idx] = (
                                "Tick only one: Swap with the copied tab "
                                "or Paste into every tab."
                            )
                    elif to_all:
                        targets = {
                            i: copied for i in range(num_models) if i != source_idx
                        }
                        if status_updates:
                            status_updates[idx] = (
                                "\U0001F4E5 Pasted into every tab."
                            )
                    elif swap:
                        if len(current) == n_attrs:
                            targets = {
                                idx: copied,
                                source_idx: as_generate(current),
                            }
                            clip_update = (-1, [])
                            paste_updates = [
                                gr.update(
                                    value="\U0001F4E5 Paste settings",
                                    interactive=False,
                                )
                                for _ in range(num_models)
                            ]
                            if status_updates:
                                for a, b in ((idx, source_idx), (source_idx, idx)):
                                    status_updates[a] = (
                                        f"\U0001F501 Swapped with the "
                                        f"{ordinal(b + 1)} tab."
                                    )
                    else:
                        targets = {idx: copied}
                        if status_updates:
                            # No old message left there: the warning below is
                            # told from it by preset-status-fade.js.
                            status_updates[idx] = ""
                # A detector removed since the Copy (🔄 no longer lists it)
                # would fail the pass: as Load does, the tab keeps its
                # detector and class filter. A copy for each tab: "Paste into
                # every tab" gives them all the same dict.
                for i, state in list(targets.items()):
                    model = state.get("ad_model")
                    if (
                        model_mapping
                        and "ad_model" in state
                        and (
                            not isinstance(model, str)
                            or (model != "None" and model not in model_mapping)
                        )
                    ):
                        targets[i] = {
                            k: v for k, v in state.items()
                            if k not in ("ad_model", *_CLASS_FILTER_DEFAULTS)
                        }
                        if not status_updates:
                            continue
                        if swap:
                            other = source_idx if i == idx else idx
                            status_updates[i] = (
                                f"⚠️ Swapped with the {ordinal(other + 1)} tab, "
                                f"but the detector '{model}' is not installed: "
                                "this tab keeps its detector and classes."
                            )
                        elif to_all:
                            status_updates[idx] = (
                                "⚠️ Pasted into every tab, but the detector "
                                f"'{model}' is not installed: the tabs keep "
                                "their detector and classes."
                            )
                        else:
                            status_updates[idx] = (
                                f"⚠️ Pasted, but the detector '{model}' is not "
                                "installed: the tab keeps its detector and classes."
                            )
                # Flattened tab-major to match all_widget_refs. Built
                # separately for each tab: Gradio 4 pops "value" out of an
                # update dict in place, so shared dicts would reach only the
                # first tab.
                widget_updates = []
                dropdown_updates = []
                for i in range(num_models):
                    if i in targets:
                        restored = _restored_tab_updates(
                            targets[i], attrs, model_mapping
                        )
                        if "ad_model" in attrs:
                            k = attrs.index("ad_model")
                            restored[k] = _added_model_update(
                                restored[k],
                                targets[i].get("ad_model"),
                                i,
                                model_mapping,
                            )
                        # A model added since the panel was built brings the
                        # choices of now, as Load does.
                        for attr in _GROWING_DROPDOWNS:
                            update = attr in targets[i] and _menu_update(
                                attr,
                                targets[i][attr],
                                _built_choices(getattr(all_widgets[i], attr)),
                                panel_choices,
                            )
                            if update:
                                restored[attrs.index(attr)] = update
                        widget_updates.extend(restored[:-1])
                        dropdown_updates.append(restored[-1])
                    else:
                        widget_updates.extend(gr.update() for _ in attrs)
                        dropdown_updates.append(gr.update())
                return [
                    clip_update,
                    *paste_updates,
                    *status_updates,
                    *widget_updates,
                    *dropdown_updates,
                ]

            return _paste_fn

        all_paste_btns[dst_idx].click(
            fn=_make_paste_fn(dst_idx, len(attrs)),
            inputs=(
                [clipboard_state, swap_cb, all_cb, *dst_widget_refs]
                if swap_cb is not None and all_cb is not None
                else [clipboard_state]
            ),
            outputs=[
                clipboard_state,
                *all_paste_btns,
                *status_mds,
                *all_widget_refs,
                *all_dropdowns,
            ],
            queue=False,
        )


def _without_hash(name: str) -> str:
    head, sep, tail = name.rpartition(" [")
    if sep and len(tail) > 1 and tail.endswith("]") and all(
        c in "0123456789abcdefABCDEF" for c in tail[:-1]
    ):
        return head
    return name


def _same_model(a: str, b: str) -> bool:
    # A checkpoint's short name gains " [hash]" once the WebUI first loads
    # it, and ControlNet names carry it on some WebUIs only: a name
    # without its hash is the same model. Two different hashes are not.
    bare = _without_hash(a)
    return bare == _without_hash(b) and (bare == a or _without_hash(b) == b)


def _wire_presets(
    all_widgets: list[Widgets],
    all_presets: list[tuple],
    all_paste_btns: list[gr.Button],
    clipboard_state: gr.State,
    num_models: int,
    model_mapping: dict[str, str] | None = None,
    first_sampler: str | None = None,
    sampler_names: list[str] | None = None,
    scheduler_names: list[str] | None = None,
    checkpoint_names: list[str] | None = None,
    vae_names: list[str] | None = None,
    text_encoder_names: list[str] | None = None,
    cn_model_names: list[str] | None = None,
    scheduler_endings: list[list[str | None]] | None = None,
    refresh_models: Any = None,
    panel_choices: Any = None,
) -> None:
    """Wire each tab's preset Load/Save/Delete/Rename/Reset buttons.

    Layout reminder — each entry of `all_presets` is the 10-tuple returned
    from one_ui_group: (dropdown, load_btn, rename_btn, delete_btn,
    name_box, save_btn, reset_btn, status_md, reset_all_cb, preview_md).

    Saving / deleting / renaming from any tab refreshes ALL tabs'
    dropdown choices; each other tab keeps its selection.
    Load applies a saved preset to THIS tab's widgets
    (including the UI-only classes dropdown). Reset rolls widgets back to
    their pydantic defaults AND clears the preset+clipboard state for a
    fresh start — for this tab alone, or for every tab when that tab's
    "Reset every tab" checkbox is ticked.
    """
    from adetailer.args import ADetailerArgs

    attrs = list(ALL_ARGS.attrs)
    all_dropdowns = [p[0] for p in all_presets]
    try:
        _PRESET_DROPDOWNS.extend(weakref.ref(d) for d in all_dropdowns)
    except TypeError:  # cannot be weakly referenced: no reload refresh
        pass
    # Cross-tab refs for the "Reset every tab" scope. Reset is the only handler
    # that can reach outside its own tab, so these are built once here and used
    # as its static output list; per-tab wiring below still uses the narrow refs.
    all_name_boxes = [p[4] for p in all_presets]
    all_status_mds = [p[7] for p in all_presets]
    all_previews = [p[9] for p in all_presets]
    all_classes_dds = [_w.ad_model_classes_dropdown for _w in all_widgets]
    all_widget_refs = [
        getattr(all_widgets[i], a) for i in range(num_models) for a in attrs
    ]

    # Pydantic field defaults — used by the Reset handler to roll widgets
    # back to a pristine state. Falls back to None for any attr that
    # somehow isn't on the schema (defensive — shouldn't happen).
    _defaults = {
        a: ADetailerArgs.__fields__[a].default
        for a in attrs
        if a in ADetailerArgs.__fields__
    }

    # What Load checks on its own: the detector and the lists that depend on
    # this WebUI.
    _CHECKED_BELOW = {
        "ad_model", "ad_checkpoint", "ad_vae", "ad_text_encoder", "ad_sampler",
        "ad_scheduler", "ad_controlnet_model",
    }

    def _refresh_dropdowns_update(
        current: list,
        idx: int | None = None,
        selected: str | None = None,
        renamed: tuple[str, str] | None = None,
    ) -> list:
        # PRESET_NONE is always the first entry so the user has a no-op
        # option to switch the dropdown back to "nothing selected".
        # Every tab gets the new choices but keeps its own selection (`current`,
        # one value per tab): only the acting tab `idx` takes `selected`, a tab
        # showing a renamed preset follows its new name, and a preset that no
        # longer exists falls back to PRESET_NONE. A library that cannot be
        # read right now lists no names: every menu then stays as it is.
        if library_unreadable():
            return [gr.update() for _ in current]
        names = [PRESET_NONE] + get_preset_names()
        _sync_preset_choices(names)
        updates = []
        for i, value in enumerate(current):
            if renamed and value == renamed[0]:
                value = renamed[1]
            if i == idx and selected is not None:
                value = selected
            updates.append(
                gr.update(choices=names, value=(value if value in names else PRESET_NONE))
            )
        return updates

    def _is_none(selected: str | None) -> bool:
        return not selected or selected == PRESET_NONE

    def _unreadable_status(done: str) -> str:
        return (
            f"⚠️ The preset file could not be read, so nothing was {done}: "
            "check user_presets.json in the extension folder."
        )

    # The choices of the override dropdowns, as the UI build makes them
    # (inpainting(), controlnet()); a list that is not given is not checked.
    # A scheduler list is empty on a WebUI without schedulers (dropdown hidden).
    _override_choices = [
        (attr, label, [*head, *names], by_name)
        for attr, label, head, names, by_name in (
            ("ad_checkpoint", "checkpoint", ["Use same checkpoint"], checkpoint_names, True),
            ("ad_vae", "VAE", ["Use same VAE"], vae_names, False),
            (
                "ad_text_encoder", "text encoder",
                ["Use same text encoder", "None (use detailer checkpoint's own)"],
                text_encoder_names, False,
            ),
            ("ad_scheduler", "scheduler", ["Use same scheduler"], scheduler_names or None, False),
            ("ad_controlnet_model", "ControlNet model", ["None", "Passthrough"], cn_model_names, True),
        )
        if names is not None
    ]

    for idx in range(num_models):
        (
            dropdown,
            load_btn,
            rename_btn,
            delete_btn,
            name_box,
            save_btn,
            reset_btn,
            status_md,
            reset_all_cb,
            _preview_md,
        ) = all_presets[idx]
        widget_refs = [getattr(all_widgets[idx], a) for a in attrs]

        # LOAD: pull the selected preset from disk, apply its values to this
        # tab's widgets — including the UI-only classes dropdown (parsed
        # from the preset's ad_model_classes CSV). No-op if (none) or the
        # preset name is missing.
        dst_classes_dd = all_widgets[idx].ad_model_classes_dropdown

        def _make_load(idx: int, n_attrs: int):
            def _load(selected: str | None):
                if _is_none(selected):
                    return ["", *(gr.update() for _ in range(n_attrs)), gr.update()]
                preset = get_preset(selected)
                if not preset:
                    return [
                        _unreadable_status("loaded")
                        if library_unreadable()
                        else f"⚠️ Preset '{md_plain(selected)}' not found.",
                        *(gr.update() for _ in range(n_attrs)),
                        gr.update(),
                    ]
                # Up to plus.11 a detector menu left empty was saved as a null.
                if "ad_model" in preset and preset["ad_model"] is None:
                    preset = {**preset, "ad_model": "None"}
                # A preset saved by an older version lacks the settings added
                # since: those take their defaults instead of keeping the tab's
                # current values. "Enable this tab" is left as it is, and so are
                # the override dropdowns whose default is None (not one of their
                # choices): their "Use separate …" checkbox still resets. The
                # sampler's schema default is not one of its choices either: a
                # missing sampler takes the first sampler, as on a fresh build.
                filled = {
                    a: v
                    for a, v in _defaults.items()
                    if a != "ad_tab_enable" and v is not None
                }
                if first_sampler:
                    filled["ad_sampler"] = first_sampler
                # A preset saved right after an older Reset holds the schema
                # defaults that Reset set: None in the override dropdowns and a
                # sampler that is not one of the choices ("DPM++ 2M Karras").
                # They show as on a fresh build. With "Use separate sampler"
                # ticked the name is split the way the WebUI runs it, into a
                # sampler plus its scheduler ("DPM++ 2M" and "Karras"); a name
                # that does not split into two choices takes the first sampler
                # below.
                state = {**filled, **preset}
                # A file written by hand can hold values the pass refuses (a
                # list for a text, a percentage for 0-1): Generate would skip
                # the tab. Each of them counts as missing and the status names
                # it; a null is a missing value too. The detector and the
                # lists checked against this WebUI's choices have their own
                # rules below.
                _wrong = []
                for attr in attrs:
                    if attr not in preset or attr in _CHECKED_BELOW:
                        continue
                    _value, _error = preset[attr], None
                    if _value is not None:
                        _value, _error = ADetailerArgs.__fields__[attr].validate(
                            _value, {}, loc=attr
                        )
                    if _error:
                        _wrong.append(attr)
                    if not _error and _value is not None:
                        state[attr] = _value
                    elif attr in filled:
                        state[attr] = filled[attr]
                    else:
                        state.pop(attr)
                for attr, same in (
                    ("ad_checkpoint", "Use same checkpoint"),
                    ("ad_vae", "Use same VAE"),
                    ("ad_text_encoder", "Use same text encoder"),
                ):
                    # Also when the preset ticks its box without a name: the tab
                    # kept the one it had.
                    _ticked = state.get(attr.replace("ad_", "ad_use_", 1))
                    if state.get(attr) is None and (attr in state or _ticked):
                        state[attr] = same
                _name = state.get("ad_sampler")
                if (
                    state.get("ad_use_sampler")
                    and sampler_names
                    and isinstance(_name, str)
                    and _name not in ("Use same sampler", *sampler_names)
                ):
                    # As the WebUI does at Generate: the name loses each
                    # scheduler it ends with (label, name or alias, in the
                    # WebUI's order), the last one lost is the scheduler, and
                    # the rest must be the exact name of one of its samplers.
                    _sampler, _scheduler = _name, None
                    for _endings in scheduler_endings or [[x] for x in scheduler_names or ()]:
                        for _ending in _endings:
                            if _ending and _sampler.endswith(" " + _ending):
                                _sampler = _sampler[: -len(_ending) - 1]
                                _scheduler = _endings[0]
                                break
                    if _scheduler:
                        state["ad_scheduler"] = _scheduler
                    if _sampler in sampler_names:
                        state["ad_sampler"] = _sampler
                # A ticked sampler this WebUI does not have (another WebUI's
                # sampler, an alias, a name that does not split) ran as the
                # first sampler at Generate, with only a console warning, while
                # the image's parameters named it: it takes the first sampler
                # and the status says so. Without a scheduler list the names
                # the WebUI splits are not known, so a ticked one is kept.
                _lost_sampler = None
                if (
                    first_sampler
                    and sampler_names
                    and (scheduler_names is not None or not state.get("ad_use_sampler"))
                    and state.get("ad_sampler") not in ("Use same sampler", *sampler_names)
                ):
                    if state.get("ad_use_sampler"):
                        _lost_sampler = f"sampler '{_name}'"
                    state["ad_sampler"] = first_sampler
                # A checkpoint, VAE, text encoder, scheduler or ControlNet
                # model this WebUI does not have (a preset moved with
                # Export/Import, a file deleted or renamed) looked empty on
                # Gradio 4 and was swapped by the WebUI at Generate, while the
                # image's parameters named it: it takes the dropdown's first
                # choice ("Use same …", "None"), as after a restart.
                # One added since the panel was built brings the choices of now.
                _missing = [_lost_sampler] if _lost_sampler else []
                for attr, label, choices, by_name in _override_choices:
                    _value = state.get(attr)
                    if attr not in state or _value in choices:
                        continue
                    _now = _choices_now(attr, panel_choices)
                    if _value in _now:
                        continue
                    for _options in (choices, _now):
                        _found = [
                            c for c in _options
                            if by_name and isinstance(_value, str) and _same_model(_value, c)
                        ]
                        if _found:
                            break
                    if len(_found) == 1:
                        state[attr] = _found[0]
                    elif not _found:
                        _missing.append(f"{label} '{_value}'")
                        state[attr] = choices[0]
                        if attr == "ad_controlnet_model":
                            state["ad_controlnet_module"] = "None"
                # Its preprocessor too, as at a restart: with the ControlNet
                # model the tab already has, no .change corrects it, the menu
                # was empty on Gradio 4 and Forge ran without ControlNet.
                _lost_module = None
                if cn_model_names is not None and "ad_controlnet_model" in state:
                    _module = state.get("ad_controlnet_module")
                    _menu = on_cn_model_update(
                        state["ad_controlnet_model"], _module, keep_none=True
                    )
                    if _menu["visible"] and _menu["value"] != _module:
                        state["ad_controlnet_module"] = _menu["value"]
                        # "None" or "none": no preprocessor chosen.
                        if str(_module).lower() != "none":
                            _lost_module = _module
                status = f"✅ Loaded '{md_plain(selected)}'."
                # A detector that is not installed here (a preset moved with
                # Export/Import, a model deleted or renamed) would fail the
                # pass: the tab keeps its detector and class filter instead.
                _model = state.get("ad_model")
                # A detector added while the WebUI runs: read the detector
                # folders again first, as Generate does (model_mapping is
                # updated in place).
                _names = None
                if (
                    model_mapping
                    and isinstance(_model, str)
                    and _model != "None"
                    and _model not in model_mapping
                    and callable(refresh_models)
                ):
                    try:
                        _names = list(refresh_models())
                    except Exception:  # noqa: BLE001 — never cost Load its result
                        _names = None
                    if _model not in model_mapping:
                        _names = None
                if model_mapping and (
                    not isinstance(_model, str)
                    or (_model != "None" and _model not in model_mapping)
                ):
                    for attr in ("ad_model", *_CLASS_FILTER_DEFAULTS):
                        state.pop(attr, None)
                    status = (
                        f"⚠️ Loaded '{md_plain(selected)}', but its detector '{_model}' is "
                        "not installed: the tab keeps its detector and classes."
                    )
                if _missing:
                    _uses = "\"Use same …\" or \"None\""
                    if _lost_sampler:
                        _uses = (
                            f"\"{first_sampler}\", {_uses}" if len(_missing) > 1
                            else f"\"{first_sampler}\""
                        )
                    _note = (
                        f"does not have its {', '.join(_missing)}: the tab uses "
                        f"{_uses} there instead."
                    )
                    status = (
                        f"{status} This WebUI also {_note}"
                        if status.startswith("⚠️")
                        else f"⚠️ Loaded '{md_plain(selected)}', but this WebUI {_note}"
                    )
                if _lost_module:
                    _note = (
                        f"does not offer its ControlNet module '{_lost_module}' for "
                        f"that model: the tab uses '{state['ad_controlnet_module']}'."
                    )
                    status = (
                        f"{status} This WebUI also {_note}"
                        if status.startswith("⚠️")
                        else f"⚠️ Loaded '{md_plain(selected)}', but this WebUI {_note}"
                    )
                # A tab that keeps its own class filter loses nothing of it.
                if "ad_model" not in state:
                    _wrong = [a for a in _wrong if a not in _CLASS_FILTER_DEFAULTS]
                if _wrong:
                    _note = f"values that are not valid: {', '.join(_wrong)}."
                    status = (
                        f"{status} It also left out the preset's {_note}"
                        if status.startswith("⚠️")
                        else f"⚠️ Loaded '{md_plain(selected)}', but left out its {_note}"
                    )
                    _filter = (
                        "ad_model_classes_excluded"
                        if state.get("ad_model_classes_exclude")
                        else "ad_model_classes"
                    )
                    if _filter in _wrong:
                        status += " Without its class filter, the tab details every class."
                updates = _restored_tab_updates(state, attrs, model_mapping)
                for attr, _label, choices, _by_name in _override_choices:
                    _update = (
                        attr in state and attr in _GROWING_DROPDOWNS
                        and _menu_update(attr, state[attr], choices, panel_choices)
                    )
                    if _update:
                        updates[attrs.index(attr)] = _update
                if _names is not None:
                    # Its menu lists the detectors read now, as after 🔄 (on
                    # Gradio 4 a value that is not a choice shows empty).
                    live = [ref() for ref in list(_MODEL_DROPDOWNS)]
                    _sync_model_choices([dd for dd in live if dd is not None], _names)
                    updates[attrs.index("ad_model")] = gr.update(
                        choices=_model_choices(_names, idx), value=_model
                    )
                else:
                    updates[attrs.index("ad_model")] = _added_model_update(
                        updates[attrs.index("ad_model")],
                        state.get("ad_model"),
                        idx,
                        model_mapping,
                    )
                # It names what the preset says: a value of the preset.
                return [_md_safe(status), *updates]

            return _load

        load_btn.click(
            fn=_make_load(idx, len(attrs)),
            inputs=dropdown,
            outputs=[status_md, *widget_refs, dst_classes_dd],
            queue=False,
        )

        # SAVE: capture current widget values and write a new preset. Refresh
        # every tab's dropdown so the preset becomes selectable everywhere; the
        # other tabs keep their selection (every dropdown is also an input).
        # A preset saved over the one a tab shows keeps that tab's dropdown
        # value, so its .change never fires: refresh those previews here.
        def _make_save(idx: int):
            def _save(name: str, *values):
                values, current = values[: len(attrs)], values[len(attrs) :]
                keep_previews = [gr.update() for _ in all_previews]
                name = (name or "").strip()
                if not name:
                    return [
                        "⚠️ Enter a preset name first.",
                        *_refresh_dropdowns_update(current),
                        *keep_previews,
                    ]
                if not is_valid_name(name):
                    return [
                        f"⚠️ Invalid preset name '{md_plain(name)}'.",
                        *_refresh_dropdowns_update(current),
                        *keep_previews,
                    ]
                state_dict = {a: v for a, v in zip(attrs, values)}
                # An emptied dropdown (see _EMPTIED_DROPDOWNS), as Generate
                # reads it.
                for attr in [a for a, v in state_dict.items() if v is None]:
                    state_dict[attr] = _emptied_value(
                        attr, state_dict.get("ad_controlnet_model")
                    )
                ok = save_preset(name, state_dict)
                note = take_recovery_note()
                if not ok:
                    return [
                        _unreadable_status("saved")
                        if library_unreadable()
                        else f"⚠️ Could not save preset '{md_plain(name)}'. Check disk space and folder permissions."
                        + (f" {note}" if note else ""),
                        *_refresh_dropdowns_update(current),
                        *keep_previews,
                    ]
                dd_updates = _refresh_dropdowns_update(current, idx, selected=name)
                return [
                    f"✅ Saved preset '{md_plain(name)}'." + (f" ⚠️ {note}" if note else ""),
                    *dd_updates,
                    # One fresh update per tab: Gradio 4 pops "value" out of
                    # an update dict in place, so tabs cannot share one.
                    *(
                        _format_preset_preview(name)
                        if u.get("value") == name
                        else gr.update()
                        for u in dd_updates
                    ),
                ]

            return _save

        save_btn.click(
            fn=_make_save(idx),
            inputs=[name_box, *widget_refs, *all_dropdowns],
            outputs=[status_md, *all_dropdowns, *all_previews],
            queue=False,
        )

        # DELETE: remove this tab's selected preset; refresh dropdowns.
        def _make_delete(idx: int):
            def _delete(*current):
                selected = current[idx]
                if _is_none(selected):
                    return ["⚠️ Pick a preset first.", *_refresh_dropdowns_update(current)]
                ok = delete_preset(selected)
                if not ok:
                    return [
                        _unreadable_status("deleted")
                        if library_unreadable()
                        else f"⚠️ Could not delete preset '{md_plain(selected)}'. It may be missing or the preset file is not writable.",
                        *_refresh_dropdowns_update(current),
                    ]
                return [
                    f"\U0001F5D1 Deleted '{md_plain(selected)}'.",
                    *_refresh_dropdowns_update(current, idx, selected=PRESET_NONE),
                ]

            return _delete

        delete_btn.click(
            fn=_make_delete(idx),
            inputs=all_dropdowns,
            outputs=[status_md, *all_dropdowns],
            queue=False,
        )

        # RENAME: take this tab's selected preset and the value of
        # the 'Preset name to save' textbox; rename the preset on disk
        # to the new name and refresh every tab's dropdown so each tab
        # that showed the old name points at the renamed entry.
        def _make_rename(idx: int):
            def _rename(new_name: str, *current):
                selected = current[idx]
                if _is_none(selected):
                    return [
                        "⚠️ Pick a preset first.",
                        *_refresh_dropdowns_update(current),
                    ]
                new_name = (new_name or "").strip()
                if not new_name:
                    return [
                        "⚠️ Enter the new name in the 'Preset name to save' box first.",
                        *_refresh_dropdowns_update(current),
                    ]
                ok, msg = rename_preset(selected, new_name)
                if not ok:
                    return [
                        _unreadable_status("renamed")
                        if library_unreadable()
                        else f"⚠️ Rename failed: {md_plain(msg)}.",
                        *_refresh_dropdowns_update(current),
                    ]
                return [
                    f"✏️ Renamed '{md_plain(selected)}' → '{md_plain(new_name)}'.",
                    *_refresh_dropdowns_update(current, renamed=(selected, new_name)),
                ]

            return _rename

        rename_btn.click(
            fn=_make_rename(idx),
            inputs=[name_box, *all_dropdowns],
            outputs=[status_md, *all_dropdowns],
            queue=False,
        )

        # RESET: roll a tab back to a pristine state. Per target tab:
        # - All ALL_ARGS widgets (detector, classes, prompts, denoise,
        #   padding, sampler, ControlNet, ...) -> pydantic defaults
        # - UI-only classes multi-select dropdown -> empty
        # - Preset library: dropdown back to (none), name box emptied, status set
        # The global clipboard is wiped either way: state -> (-1, []), and every
        # paste button on every tab returns to "📥 Paste settings" disabled.
        #
        # Scope comes from this tab's "Reset every tab" checkbox: unticked resets
        # only this tab (unchanged behaviour), ticked resets all of them. Gradio
        # output lists are static, so the outputs always span every tab and
        # non-target tabs simply receive gr.update() no-ops. Still ONE .click per
        # tab, exactly as before → index-safe.
        def _make_reset(idx: int):
            def _reset(reset_all: bool):
                targets = set(range(num_models)) if reset_all else {idx}
                note = (
                    "\U0001F195 All tabs reset to defaults."
                    if reset_all
                    else "\U0001F195 Tab reset to defaults."
                )
                status_updates = [
                    note if i in targets else gr.update() for i in range(num_models)
                ]
                dd_updates = [
                    gr.update(value=PRESET_NONE) if i in targets else gr.update()
                    for i in range(num_models)
                ]
                name_updates = [
                    "" if i in targets else gr.update() for i in range(num_models)
                ]
                paste_updates = [
                    gr.update(value="\U0001F4E5 Paste settings", interactive=False)
                    for _ in range(num_models)
                ]
                # Flattened tab-major to match all_widget_refs exactly. Build the
                # restored updates separately for EACH target tab: Gradio 4 pops
                # "value" out of an update dict in place while post-processing
                # it, so one set of dicts shared by several tabs reaches every
                # tab after the first without a value and leaves it unchanged.
                # "Enable this tab" follows the build default (only the first
                # tab on), not the schema default, as on a fresh setup. So do
                # the override dropdowns: their schema default None is not one
                # of their choices and would blank them; a fresh build shows
                # their first choice. The sampler's schema default is not one
                # of its choices either: a fresh build shows the first sampler.
                widget_updates = []
                classes_updates = []
                for i in range(num_models):
                    if i in targets:
                        restored = _restored_tab_updates(
                            {
                                **_defaults,
                                "ad_checkpoint": "Use same checkpoint",
                                "ad_vae": "Use same VAE",
                                "ad_text_encoder": "Use same text encoder",
                                "ad_sampler": first_sampler or _defaults.get("ad_sampler"),
                                "ad_tab_enable": i == 0,
                            },
                            attrs,
                            model_mapping,
                        )
                        widget_updates.extend(restored[:-1])
                        classes_updates.append(restored[-1])
                    else:
                        widget_updates.extend(gr.update() for _ in attrs)
                        classes_updates.append(gr.update())
                return [
                    *status_updates,
                    *dd_updates,
                    *name_updates,
                    (-1, []),  # clipboard_state (global)
                    *paste_updates,
                    *widget_updates,
                    *classes_updates,
                ]

            return _reset

        reset_btn.click(
            fn=_make_reset(idx),
            inputs=[reset_all_cb],
            outputs=[
                *all_status_mds,
                *all_dropdowns,
                *all_name_boxes,
                clipboard_state,
                *all_paste_btns,
                *all_widget_refs,
                *all_classes_dds,
            ],
            queue=False,
        )


# Gradio 4's DownloadButton downloads the value it holds when it is clicked,
# before the server has written this click's file: the first Export got
# nothing and later ones the previous file. Download the file this click
# wrote, then clear the value so the button itself never serves an old one.
# a['click']() is the anchor's click(), spelled so that grepping this file
# for event registrations still counts only real ones.
_EXPORT_JS = (
    "(f) => { if (f && f.url) { const a = document.createElement('a'); "
    "a.href = f.url; a.download = f.orig_name || 'adetailer-ultimate-presets.json'; "
    "document.body.appendChild(a); a['click'](); a.remove(); } return null; }"
)

# Gradio 3 has no DownloadButton. There the click puts the library into the
# status, base64 in an HTML comment the page does not show, and this
# front-end step saves it as a file and takes it out of the status again, so
# the file never goes back to the server. Same file name as on Gradio 4.
_EXPORT_MARK = "adetailer-export:"
_EXPORT_BLOB_JS = (
    "(s) => { const m = typeof s === 'string' && "
    "s.match(/\\n*<!-- adetailer-export:([A-Za-z0-9+\\/=]*) -->/); "
    "if (!m) return s; "
    "try { const bin = atob(m[1]); const bytes = new Uint8Array(bin.length); "
    "for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i); "
    "const url = URL.createObjectURL(new Blob([bytes], { type: 'application/json' })); "
    "const a = document.createElement('a'); a.href = url; "
    "a.download = 'adetailer-ultimate-presets.json'; "
    "document.body.appendChild(a); a['click'](); a.remove(); "
    "setTimeout(() => URL.revokeObjectURL(url), 60000); "
    "return s.replace(m[0], ''); } catch (e) { "
    "return '\u26a0\ufe0f Export could not save the file in this browser. "
    "Back up user_presets.json from the extension folder instead.'; } }"
)


def _front_end_js_key(button: Any) -> "str | None":
    """Name of the parameter that gives an event a front-end step: `_js` on
    Gradio 3, `js` on Gradio 4. None when the button has no such event."""
    import inspect

    try:
        params = inspect.signature(getattr(button, "click")).parameters
    except (TypeError, ValueError, AttributeError):
        return None
    return next((k for k in ("_js", "js") if k in params), None)


def _drop_refused_values(saved: dict[str, Any], n: int) -> None:
    """Take out of a remembered tab the values the pass refuses (a file written
    by hand, a menu left empty): they skipped the tab at every Generate. The
    defaults are used, as Load does."""
    from adetailer.args import ADetailerArgs

    # Up to plus.11 a detector menu left empty was saved as a null: "None", and
    # not the first detector.
    if "ad_model" in saved and saved["ad_model"] is None:
        saved["ad_model"] = "None"
    wrong = []
    for attr, value in list(saved.items()):
        if attr not in ADetailerArgs.__fields__:
            continue
        error = None
        if value is not None:
            value, error = ADetailerArgs.__fields__[attr].validate(  # noqa: PLW2901
                value, {}, loc=attr
            )
        if error:
            wrong.append(attr)
        if error or value is None:
            del saved[attr]
        else:
            saved[attr] = value
    if wrong:
        print(
            f"[-] ADetailer: tab {n + 1} - saved values that are not valid, the "
            f"defaults are used: {', '.join(wrong)}"
        )


def one_ui_group(
    n: int,
    is_img2img: bool,
    webui_info: WebuiInfo,
    saved_tab_state: "dict[str, Any] | None" = None,
):
    w = Widgets()
    eid = partial(elem_id, n=n, is_img2img=is_img2img)

    # Without the classes when they are not text (a user_state.json edited by
    # hand): split below, a list stopped the whole panel at every start.
    saved = {
        attr: value for attr, value in (saved_tab_state or {}).items()
        if isinstance(value, str)
        or attr not in ("ad_model_classes", "ad_model_classes_excluded")
    }
    _drop_refused_values(saved, n)
    sv = partial(_sv, saved)

    model_choices = (
        [*webui_info.ad_model_list, "None"]
        if n == 0
        else ["None", *webui_info.ad_model_list]
    )

    # Top of the tab content — all directly visible, no accordion wrapping.
    # Layout reorganised 2026-05-16:
    #   - Enable this tab           (sits alone at the top)
    #   - Preset library export / import (accordion, collapsed default) —
    #     was previously at the BOTTOM of the preset block; moved here so
    #     it sits above the daily-use preset controls.
    #   - Preset library            (dropdown + load/rename/delete row,
    #                                then name-textbox + save + reset row)
    #   - Copy / Paste settings     (moved DOWN from the top — now sits
    #                                directly under the preset name-to-save
    #                                row so all "tab-state operations" are
    #                                grouped together)
    #   - Preset status + preview   (just below Copy/Paste)
    with gr.Row(variant="compact"):
        w.ad_tab_enable = gr.Checkbox(
            label=f"Enable this tab ({ordinal(n + 1)})",
            # Default: only the 1st tab is enabled; extra tabs start OFF (they
            # have no detector yet). Saved/last-used state still wins via sv().
            value=sv("ad_tab_enable", n == 0),
            visible=True,
            elem_id=eid("ad_tab_enable"),
        )

    # Export / Import preset library — power-user controls, collapsed by
    # default. Uses the compact gr.DownloadButton + gr.UploadButton pair
    # instead of two big gr.File drop-zones so the accordion stays tiny
    # vertically when expanded.
    with gr.Accordion(
        "Preset library export / import",
        open=False,
        elem_id=eid("ad_preset_io_accordion"),
        elem_classes=["ad-sec", "ad-sec-library"],
    ):
        with gr.Row(variant="compact"):
            # gr.DownloadButton needs Gradio 4 (Forge / Forge Neo). AUTOMATIC1111
            # ships Gradio 3, which lacks it — a hard reference crashed the whole
            # ADetailer tab at build there (#2). Fall back to a plain Button so the
            # tab still loads. A Button would show a returned path as its label,
            # so on Gradio 3 the export handlers below send the library in the
            # status and a front-end step saves it (_EXPORT_BLOB_JS).
            _DownloadButton = getattr(gr, "DownloadButton", None)
            if _DownloadButton is not None:
                preset_export_btn = _DownloadButton(
                    # Short label per user request 2026-05-18 — the previous
                    # "Export to JSON" wrapped on two lines until the CSS
                    # nowrap rule was extended; the user then asked for a
                    # tighter label outright. Emoji kept to mirror the
                    # Import button's 📥 marker visually.
                    label="\U0001F4E4 Export",
                    elem_id=eid("ad_preset_export_btn"),
                    scale=0,
                    min_width=160,
                )
            else:
                preset_export_btn = gr.Button(
                    value="\U0001F4E4 Export",
                    elem_id=eid("ad_preset_export_btn"),
                    scale=0,
                    min_width=160,
                )
            # Gradio 3: a front-end step saves the file (_EXPORT_BLOB_JS).
            _export_js_key = (
                _front_end_js_key(preset_export_btn) if _DownloadButton is None else None
            )
            if _DownloadButton is None and _export_js_key is None:
                # No way to save a file: marks the fallback for its tooltip
                # (javascript/button-tooltips.js). Plain attribute set.
                preset_export_btn.elem_classes = ["ad-export-unavailable"]
            preset_import_btn = gr.UploadButton(
                label="\U0001F4E5 Import",
                file_types=[".json"],
                elem_id=eid("ad_preset_import_btn"),
                scale=0,
                min_width=110,
            )
            preset_import_overwrite = gr.Checkbox(
                label="Overwrite on conflict",
                value=False,
                scale=1,
                elem_id=eid("ad_preset_import_overwrite"),
            )
        preset_io_status = gr.Markdown(
            value="",
            elem_id=eid("ad_preset_io_status"),
            elem_classes=["ad-preset-status"],
        )

    # Preset library — load/save/delete/rename named tab configurations.
    # Shared storage across tabs; cross-tab dropdown refresh on save/delete
    # is wired in _wire_presets().
    initial_presets = [PRESET_NONE] + get_preset_names()
    gr.Markdown("Preset library", elem_classes=["ad-section-label"])
    with gr.Row(variant="compact"):
        preset_dropdown = gr.Dropdown(
            choices=initial_presets,
            value=PRESET_NONE,
            label="Saved presets" + suffix(n),
            show_label=False,
            interactive=True,
            scale=4,
            elem_id=eid("ad_preset_dropdown"),
        )
        # A selection, not a setting: kept out of the host's ui-config.json,
        # as "Reset every tab" below, or every start showed a preset the tab
        # had not loaded.
        try:
            preset_dropdown.do_not_save_to_config = True
        except Exception:  # noqa: BLE001 — never break UI build over a flag
            pass
        preset_load_btn = gr.Button(
            value="\U0001F4C2 Load",
            elem_id=eid("ad_preset_load"),
            scale=0,
            min_width=90,
        )
        preset_rename_btn = gr.Button(
            value="✏️ Rename",
            elem_id=eid("ad_preset_rename"),
            scale=0,
            min_width=110,
        )
        preset_delete_btn = gr.Button(
            value="\U0001F5D1 Delete",
            elem_id=eid("ad_preset_delete"),
            scale=0,
            min_width=100,
        )
    with gr.Row(variant="compact", elem_classes=["ad-preset-save-row"]):
        preset_name_box = gr.Textbox(
            value="",
            placeholder="Preset name to save (letters, digits, basic punctuation)",
            show_label=False,
            scale=4,
            elem_id=eid("ad_preset_name"),
        )
        preset_save_btn = gr.Button(
            value="\U0001F4BE Save preset",
            elem_id=eid("ad_preset_save"),
            scale=0,
            min_width=130,
        )
        preset_reset_btn = gr.Button(
            value="\U0001F195 Reset",
            elem_id=eid("ad_preset_reset"),
            scale=0,
            min_width=90,
        )
        # Scope switch for the Reset button next to it: off = this tab only
        # (the long-standing behaviour), on = every ADetailer tab at once
        # (requested 2026-07-17 — a single control to reset the whole panel).
        # A checkbox rather than a second button on purpose: a button would be
        # a new Gradio event listener, and those shift dependency indices and
        # break Forge's gallery JS (learned the hard way 2026-06-04). A plain
        # component with no listener of its own is index-safe; _wire_presets
        # just reads it as an extra input to the existing .click.
        preset_reset_all = gr.Checkbox(
            label="Reset every tab",
            value=False,
            scale=0,
            min_width=140,
            elem_id=eid("ad_preset_reset_all"),
        )
        # Transient scope switch, not a setting: keep the host WebUI's
        # ui-config.json from freezing it on across restarts (it tracks
        # labelled components by label). Plain attribute set → index-safe.
        try:
            preset_reset_all.do_not_save_to_config = True
        except Exception:  # noqa: BLE001 — never break UI build over a flag
            pass

    # Copy / Paste settings — inter-tab clipboard. Moved here from the top
    # of the tab so it sits directly under the preset name-to-save row,
    # grouping all tab-state copying operations (Save preset, Reset, Copy,
    # Paste) in one visual block. The `.ad-tab-clipboard-row` class adds
    # a margin-top so the buttons don't touch the textbox above them
    # (user reported the rows were rendering with zero spacing in Forge
    # Neo).
    with gr.Row(variant="compact", elem_classes=["ad-tab-clipboard-row"]):
        copy_btn = gr.Button(
            value="\U0001F4CB Copy settings",
            elem_id=eid("ad_copy_settings"),
            scale=0,
            min_width=160,
        )
        paste_btn = gr.Button(
            value="\U0001F4E5 Paste settings",
            elem_id=eid("ad_paste_settings"),
            interactive=False,
            scale=0,
            min_width=160,
        )
        # Scope switches for the Paste button next to them, like "Reset every
        # tab": no listener of their own, the existing Paste .click reads them
        # (_wire_copy_paste). Index-safe. Transient, not settings: kept out of
        # ui-config.json, ALL_ARGS, presets and infotext.
        paste_swap = gr.Checkbox(
            label="Swap with the copied tab",
            value=False,
            scale=0,
            min_width=190,
            elem_id=eid("ad_paste_swap"),
        )
        paste_all = gr.Checkbox(
            label="Paste into every tab",
            value=False,
            scale=0,
            min_width=170,
            elem_id=eid("ad_paste_all"),
        )
        for _transient in (paste_swap, paste_all):
            try:
                _transient.do_not_save_to_config = True
            except Exception:  # noqa: BLE001 — never break UI build over a flag
                pass

    preset_status = gr.Markdown(
        value="",
        elem_id=eid("ad_preset_status"),
        elem_classes=["ad-preset-status"],
    )

    # Live preview of what the currently-highlighted preset contains — updates
    # on dropdown change BEFORE the user clicks Load. Shows the prompts (with
    # [SEP]/[PROMPT] tokens flagged so the user knows whether they will be
    # expanded against the main prompt), the detector, and a class summary.
    # Hidden by default so it doesn't render an empty styled box between
    # the preset row and the detector section when no preset is selected
    # — visibility is flipped on by `_format_preset_preview` when there's
    # content to show.
    preset_preview = gr.Markdown(
        value="",
        visible=False,
        elem_id=eid("ad_preset_preview"),
        elem_classes=["ad-preset-preview"],
        **_no_latex(gr.Markdown),
    )
    preset_dropdown.change(
        fn=_format_preset_preview,
        inputs=preset_dropdown,
        outputs=preset_preview,
        queue=False,
    )

    # Wire Export (DownloadButton) and Import (UploadButton) locally.
    # DownloadButton: click handler returns a file path as the button's
    # `value`; the front-end step after it (_EXPORT_JS) downloads that file.
    # UploadButton: upload event yields the path of the uploaded file via
    # the button's `inputs` value.
    def _do_export() -> Any:
        """Click handler for the export DownloadButton. Writes the current
        preset library to a temp file and returns its path, for the
        download, together with the status line."""
        import tempfile
        from pathlib import Path

        if _DownloadButton is None and _export_js_key is None:
            return gr.update(), _do_export_status()
        if library_unreadable():
            # Not an empty backup reported as a good one. The front-end step
            # finds nothing to download.
            return gr.update(), (
                "⚠️ The preset file could not be read, so nothing was exported: "
                "check user_presets.json in the extension folder."
            )
        if _DownloadButton is None:
            # Gradio 3 fallback Button: a path would become its label. Leave
            # the button as it is; the library goes in the status for
            # _EXPORT_BLOB_JS, when that step can run.
            import base64

            token = base64.b64encode(export_presets_json().encode("utf-8")).decode(
                "ascii"
            )
            return gr.update(), f"{_do_export_status()}\n\n<!-- {_EXPORT_MARK}{token} -->"
        payload = export_presets_json()
        try:
            # A folder of its own: in the shared one the file can be another
            # user's.
            tmp_dir = Path(tempfile.mkdtemp(prefix="adetailer-"))
            out = tmp_dir / "adetailer-ultimate-presets.json"
            out.write_text(payload, encoding="utf-8")
        except OSError as e:
            return gr.update(), (
                "⚠️ Nothing was exported: the temporary file could not be written "
                f"({type(e).__name__}). user_presets.json in the extension folder "
                "has the same content."
            )
        return str(out), _do_export_status()

    def _do_export_status() -> str:
        if _DownloadButton is None and _export_js_key is None:
            return (
                "⚠️ Export as a download needs Gradio 4 (Forge / Forge Neo). "
                "On this WebUI, back up user_presets.json from the extension "
                "folder instead."
            )
        return f"✅ Exported **{len(get_preset_names())}** preset(s)."

    def _do_import(
        uploaded_path: Any, overwrite: bool, selected: str | None = None
    ) -> tuple[Any, str, Any]:
        """Accept Gradio 4 paths and Gradio 3 temporary-file wrappers.

        Also refreshes the preview of the selected preset, which an import
        may have replaced without changing the dropdown's value."""
        if not uploaded_path:
            return gr.update(), "_no file received._", gr.update()
        if not isinstance(uploaded_path, (str, Path)):
            uploaded_path = getattr(uploaded_path, "name", uploaded_path)
        import json

        try:
            # Decoded as the library file itself is (adetailer/json_file.py):
            # UTF-8 with or without a byte-order mark, or UTF-16/32.
            with open(uploaded_path, "rb") as f:
                raw = f.read()
            payload = raw.decode(json.detect_encoding(raw))
        except (OSError, UnicodeError, TypeError) as e:
            return gr.update(), f"_could not read file: {e}_", gr.update()
        added, replaced, skipped = import_presets_json(
            payload, overwrite=overwrite
        )
        parts: list[str] = []
        if added:
            parts.append(f"➕ **{added}** added")
        if replaced:
            parts.append(f"\U0001F501 **{replaced}** replaced")
        if skipped:
            parts.append(
                f"⏭ **{len(skipped)}** not imported (name conflict, invalid name, or file not writable)"
            )
        if not parts:
            msg = "_no presets imported (file empty, invalid, or all names skipped)._"
        else:
            msg = " · ".join(parts)
        note = take_recovery_note()
        if note:
            msg += f" · ⚠️ {note}"
        if library_unreadable():
            # Its names are not known now: the menu and the preview stay.
            if skipped and not (added or replaced):
                msg = (
                    "⚠️ The preset file could not be read, so nothing was imported: "
                    "check user_presets.json in the extension folder."
                )
            return gr.update(), msg, gr.update()
        names = [PRESET_NONE] + get_preset_names()
        _sync_preset_choices(names)
        try:
            preview = _format_preset_preview(selected)
        except Exception:  # noqa: BLE001 — a malformed preset must not cost the status
            preview = gr.update()
        return gr.update(choices=names), msg, preview

    # DownloadButton wiring: the click refreshes the button's `value` AND the
    # status line; the front-end-only step then downloads that value. Gradio 3
    # names the parameter `_js`; its step saves the file sent in the status.
    # Without a front-end step, a no-op step keeps the same two registrations
    # (index-safe).
    _export_then = (
        {
            "fn": None,
            "inputs": preset_export_btn,
            "outputs": preset_export_btn,
            "js": _EXPORT_JS,
        }
        if _DownloadButton is not None
        else {
            "fn": None,
            "inputs": preset_io_status,
            "outputs": preset_io_status,
            _export_js_key: _EXPORT_BLOB_JS,
        }
        if _export_js_key is not None
        else {"fn": None}
    )
    preset_export_btn.click(
        fn=_do_export,
        inputs=None,
        outputs=[preset_export_btn, preset_io_status],
        queue=False,
    ).then(queue=False, **_export_then)
    # UploadButton fires `.upload` when the user picks/drops a file; the
    # button's value (the upload path) is included in `inputs`.
    preset_import_btn.upload(
        fn=_do_import,
        inputs=[preset_import_btn, preset_import_overwrite, preset_dropdown],
        outputs=[preset_dropdown, preset_io_status, preset_preview],
        queue=False,
    )

    # Saved model name may refer to a model the user deleted between sessions.
    # Fall back to the default first choice if it's not in current choices.
    _saved_model = sv("ad_model", model_choices[0])
    if _saved_model not in model_choices:
        _saved_model = model_choices[0]
        # The class filter belongs to the detector that is gone: the one in
        # its place would show it and still detail every class. On "None" it
        # does nothing and waits for the detector picked next.
        if _saved_model != "None":
            sv = partial(_sv, {**saved, **_CLASS_FILTER_DEFAULTS})

    # Group label, like "Preset library" above: a plain gr.Markdown with no
    # event, so the listeners and Forge's fn_index stay as they are.
    gr.Markdown("Detector", elem_classes=["ad-section-label"])
    with gr.Group():
        with gr.Row():
            w.ad_model = gr.Dropdown(
                label="ADetailer detector" + suffix(n),
                choices=model_choices,
                value=_saved_model,
                visible=True,
                type="value",
                elem_id=eid("ad_model"),
                info="Select a model to use for detection.",
            )
            # Wired in _wire_model_refresh, after every tab exists.
            w.ad_model_refresh = gr.Button(
                value="\U0001F504",
                elem_id=eid("ad_model_refresh"),
                elem_classes=["tool", "ad-model-refresh"],
                scale=0,
                min_width=40,
            )
        _MODEL_DROPDOWNS.append(weakref.ref(w.ad_model))

        # For a RESTORED YOLO-World detector, on_ad_model_update has NOT run yet
        # (it fires on ad_model.change, not at initial render), so its world
        # branch — which makes this free-text box visible — never executed.
        # Mirror it here: when the saved detector is YOLO-World the box must be
        # VISIBLE at startup. Two reasons: (1) the user actually sees their
        # restored open-vocabulary classes instead of a blank; (2) the
        # client-side class mirror (javascript/class-sync.js) treats a HIDDEN
        # ad_model_classes as a normal detector's backing field and would sync
        # the empty dropdown over it, wiping the saved world classes. A visible
        # box makes the JS visibility guard correctly leave it untouched — a
        # robust signal that does not depend on reading transient dropdown state.
        # A YOLOE detector with text prompts is handled the same way.
        _is_world_saved = bool(_saved_model) and (
            "-world" in _saved_model or is_yoloe_model(_saved_model)
        )
        with gr.Row():
            w.ad_model_classes = gr.Textbox(
                label="ADetailer detector CLASSES (YOLO-World / YOLOE)" + suffix(n),
                value=sv("ad_model_classes", ""),
                visible=_is_world_saved,
                elem_id=eid("ad_model_classes"),
            )
            # Restore the saved class filter into the VISIBLE dropdown on load.
            # The dropdown is UI-only (not in ALL_ARGS): its backing values live
            # in the hidden ad_model_classes / ad_model_classes_excluded
            # textboxes, which ARE restored from user_state.json. But Gradio
            # `.change` events don't fire on initial render, so on_ad_model_update
            # never runs at startup — leaving this dropdown empty even though the
            # filter was saved. Worse, the first interaction could then sync the
            # empty dropdown back over the restored textbox, silently wiping the
            # user's classes. Fix: pre-seed `choices`/`value` here from the saved
            # model (+ any saved selection) so the class list is visible AND the
            # filter is preserved across restarts.
            # Seed the dropdown's FULL class list at build via
            # get_model_class_names so EVERY class is selectable immediately at
            # startup — even when NO class filter was saved. Previously this ran
            # only for tabs that had restored a filter, so a tab whose detector
            # was already a multiclass model (e.g. it was the last-used detector)
            # but with no classes picked showed an EMPTY dropdown: you had to
            # switch detector and switch back to make the classes appear
            # (reported 2026-07-17). Now it seeds whenever the saved detector is a
            # class-based model (any multiclass YOLO or mediapipe_face_features),
            # so the classes show straight away with the saved selection (if any)
            # pre-applied. get_model_class_names reads the `.names.json`/`.json`
            # sidecar first (fast, no .pt load) and is lru_cached; the (rarer) .pt
            # fallback only happens for a sidecar-less model, and this runs once
            # per tab for its own saved detector — so startup cost stays bounded.
            # Index-safe: only an existing widget's initial values change, no
            # event listener is added.
            _saved_exclude = bool(sv("ad_model_classes_exclude", False))
            _saved_classes_csv = (
                sv("ad_model_classes_excluded", "")
                if _saved_exclude
                else sv("ad_model_classes", "")
            )
            _wanted_classes = [
                c.strip() for c in (_saved_classes_csv or "").split(",") if c.strip()
            ]
            if (
                _saved_model
                and _saved_model != "None"
                and (
                    not _saved_model.lower().startswith("mediapipe")
                    or _saved_model == MEDIAPIPE_FACE_FEATURES_MODEL
                )
                and "-world" not in _saved_model
                and not is_yoloe_model(_saved_model)
            ):
                try:
                    if _saved_model == MEDIAPIPE_FACE_FEATURES_MODEL:
                        _full_classes = get_model_class_names(_saved_model)
                    else:
                        _mpath = webui_info.model_mapping.get(_saved_model, "")
                        _full_classes = (
                            get_model_class_names(_mpath) if _mpath else []
                        )
                except Exception:  # noqa: BLE001
                    _full_classes = []
                # Full list first; append any saved token not in it so the value
                # stays a subset of the choices (Gradio requirement). Falls back
                # to the saved tokens only if the full list couldn't be read.
                _dd_choices: list[str] = list(
                    dict.fromkeys([*(_full_classes or []), *_wanted_classes])
                )
                _dd_value: list[str] = list(dict.fromkeys(_wanted_classes))
            elif _saved_model == "None":
                # The filter of a detector that is gone waits for the next one:
                # class-sync.js copies an empty menu over it as the page loads.
                _dd_choices = _dd_value = list(dict.fromkeys(_wanted_classes))
            else:
                _dd_choices = []
                _dd_value = []

            # Diagnostic log (console) — surfaces, at every UI build / WebUI
            # restart, exactly which detector + classes each tab restored from
            # user_state.json. Confirms persistence is working and, crucially,
            # flags when a SAVED detector is no longer present in the current
            # model list (so it fell back to the default) — the usual reason a
            # tab "resets" on restart. Plain print → index-safe. ASCII only (!a),
            # or a console in a legacy code page could not build the panel.
            # The class filter is named as the saved-tab line names it: NOT
            # mode is marked, and a YOLO-World tab, which has no NOT mode,
            # shows the classes typed in its free-text box.
            _saved_model_raw = saved.get("ad_model")
            if _saved_model_raw and _saved_model_raw != _saved_model:
                # From the file: the tab itself may start without this filter.
                _not = bool(saved.get("ad_model_classes_exclude"))
                _mode_word = "NOT/exclude" if _not else "include"
                _gone_csv = saved.get(
                    "ad_model_classes_excluded" if _not else "ad_model_classes"
                )
                _gone_classes = [
                    c.strip() for c in (_gone_csv or "").split(",") if c.strip()
                ]
                print(
                    f"[-] ADetailer: tab {n + 1} - saved detector "
                    f"{_saved_model_raw!a} is NOT in the current model list; "
                    f"fell back to {_saved_model!a}. (saved classes[{_mode_word}]: "
                    f"{_gone_classes!a})"
                )
            elif _saved_model_raw and _saved_model_raw != "None":
                _not = _saved_exclude and not _is_world_saved  # as the checkbox
                _mode_word = "NOT/exclude" if _not else "include"
                _restored_classes = (
                    sv("ad_model_classes", "") if _is_world_saved else _dd_value
                )
                print(
                    f"[-] ADetailer: tab {n + 1} restored - detector="
                    f"{_saved_model!a}, classes[{_mode_word}]={_restored_classes!a}"
                )

            # UI-only dropdown: not in ALL_ARGS. It syncs into ad_model_classes
            # (CSV) for the include path or ad_model_classes_excluded for exclude.
            # Info text added 2026-05-18 per user UX feedback: the dropdown is
            # NOT auto-populated when a multiclass model is chosen; the user
            # must opt in by selecting classes. Make the "empty = all" default
            # explicit so people don't think the empty dropdown means "no
            # detection will happen".
            w.ad_model_classes_dropdown = gr.Dropdown(
                label="ADetailer detector CLASSES" + suffix(n),
                info="If empty, ALL classes the model produces are inpainted. Select to narrow down to specific classes.",
                choices=_dd_choices,
                value=_dd_value,
                multiselect=True,
                visible=True,
                elem_id=eid("ad_model_classes_dropdown"),
            )

        with gr.Row(variant="compact", elem_classes=["ad-2up-row"]):
            # Hidden and off for a saved YOLO-World detector, which has no NOT
            # mode (mirrors on_ad_model_update's world branch).
            w.ad_model_classes_exclude = gr.Checkbox(
                label="Exclude selected (NOT)" + suffix(n),
                value=sv("ad_model_classes_exclude", False) and not _is_world_saved,
                visible=not _is_world_saved,
                elem_id=eid("ad_model_classes_exclude"),
            )
            w.ad_classes_sequential = gr.Checkbox(
                label="Process classes sequentially" + suffix(n),
                value=sv("ad_classes_sequential", False),
                visible=True,
                elem_id=eid("ad_classes_sequential"),
            )
            # Mirror of the dropdown when exclude=True; hidden, used as the
            # backing arg in ALL_ARGS. Empty for a saved YOLO-World detector,
            # like its NOT checkbox above.
            w.ad_model_classes_excluded = gr.Textbox(
                value="" if _is_world_saved else sv("ad_model_classes_excluded", ""),
                visible=False,
                elem_id=eid("ad_model_classes_excluded"),
            )

        # What a removed detector takes with it (_sync_model_choices).
        w.ad_model.ad_class_filter = (
            [
                w.ad_model_classes, w.ad_model_classes_dropdown,
                w.ad_model_classes_exclude, w.ad_model_classes_excluded,
            ],
            lambda model: on_ad_model_update(model, [], webui_info.model_mapping),
        )

        def _on_ad_model_update(model, selected, include, exclude, excluded):
            return on_ad_model_update(
                model, selected, webui_info.model_mapping,
                current_include=include, current_exclude=exclude,
                current_excluded=excluded,
            )

        # .change also covers PNG infotext/Send-to and preset updates. Include
        # the backing CSVs so those restored values cannot be replaced by an
        # old dropdown selection or a forced switch out of NOT mode.
        w.ad_model.change(
            _on_ad_model_update,
            inputs=[
                w.ad_model, w.ad_model_classes_dropdown, w.ad_model_classes,
                w.ad_model_classes_exclude, w.ad_model_classes_excluded,
            ],
            outputs=[
                w.ad_model_classes,
                w.ad_model_classes_dropdown,
                w.ad_model_classes_exclude,
                w.ad_model_classes_excluded,
            ],
            queue=False,
        )

        # NOTE: deliberately NOT queue=False here. With queue=False each
        # selection fires an independent, unordered request; selecting two
        # classes quickly (face then hand) could let the earlier "face"
        # response land last and overwrite "face,hand", silently dropping the
        # 2nd class. Going through the queue serialises the syncs so the final
        # value wins. We do NOT add a `.input` handler — adding a Gradio event
        # handler shifts dependency indices and breaks Forge's gallery JS
        # (learned the hard way 2026-06-04). Same 2 handlers as before, just
        # without queue=False → index-safe.
        #
        # Queueing costs LATENCY, though, and that latency was a real bug
        # (2026-07-17): while the queue is busy — a batch run, say — this sync
        # can sit unprocessed for minutes, so a generation started in the
        # meantime submits the stale hidden value. Empty means "inpaint every
        # class", so the user silently got classes they never selected.
        # javascript/class-sync.js now mirrors the dropdown into these hidden
        # fields client-side, instantly, which removes the race outright; these
        # two handlers stay as the backstop, computing the identical CSV.
        w.ad_model_classes_dropdown.change(
            _sync_class_dropdown,
            inputs=[w.ad_model_classes_dropdown, w.ad_model_classes_exclude, w.ad_model],
            outputs=[w.ad_model_classes, w.ad_model_classes_excluded],
        )
        w.ad_model_classes_exclude.change(
            _sync_class_dropdown,
            inputs=[w.ad_model_classes_dropdown, w.ad_model_classes_exclude, w.ad_model],
            outputs=[w.ad_model_classes, w.ad_model_classes_excluded],
        )

    with gr.Accordion(
        "Inpaint prompts",
        open=False,
        elem_id=eid("ad_prompts_accordion"),
        elem_classes=["ad-sec", "ad-sec-setting"],
    ):
        with gr.Row(elem_id=eid("ad_toprow_prompt"), elem_classes=["ad-prompt-row"]):
            w.ad_prompt = gr.Textbox(
                value=sv("ad_prompt", ""),
                label="ad_prompt" + suffix(n),
                show_label=False,
                lines=3,
                placeholder="ADetailer prompt"
                + suffix(n)
                + "\nIf blank, the main prompt is used.",
                elem_id=eid("ad_prompt"),
            )

        with gr.Row(elem_id=eid("ad_toprow_prompt_append"), elem_classes=["ad-prompt-row"]):
            w.ad_prompt_append = gr.Textbox(
                value=sv("ad_prompt_append", ""),
                label="ad_prompt_append" + suffix(n),
                show_label=False,
                lines=1,
                placeholder="Always appended to the prompt above (e.g. 'detailed eyes, sharp pupils')",
                elem_id=eid("ad_prompt_append"),
            )

        with gr.Row(elem_id=eid("ad_toprow_negative_prompt"), elem_classes=["ad-prompt-row"]):
            w.ad_negative_prompt = gr.Textbox(
                value=sv("ad_negative_prompt", ""),
                label="ad_negative_prompt" + suffix(n),
                show_label=False,
                lines=2,
                placeholder="ADetailer negative prompt"
                + suffix(n)
                + "\nIf blank, the main negative prompt is used.",
                elem_id=eid("ad_negative_prompt"),
            )

        with gr.Row(elem_id=eid("ad_toprow_negative_prompt_append"), elem_classes=["ad-prompt-row"]):
            w.ad_negative_prompt_append = gr.Textbox(
                value=sv("ad_negative_prompt_append", ""),
                label="ad_negative_prompt_append" + suffix(n),
                show_label=False,
                lines=1,
                placeholder="Always appended to the negative prompt above",
                elem_id=eid("ad_negative_prompt_append"),
            )

        # Class-specific prompts: pairs with Sequential class detection so
        # each class in the sequential queue can override the tab's prompt /
        # negative prompt with its own. Lines that don't match the syntax
        # are silently ignored. Empty entries fall back to the tab defaults.
        with gr.Row(elem_id=eid("ad_toprow_class_prompts"), elem_classes=["ad-prompt-row"]):
            w.ad_class_prompts = gr.Textbox(
                value=sv("ad_class_prompts", ""),
                label="ad_class_prompts" + suffix(n),
                show_label=False,
                # 5 visible lines so the multi-line placeholder example
                # (4 lines: format intro + 'Example:' label + 2 sample
                # entries) fits without scrolling. Bumped from 4 on
                # 2026-05-18 per user UX feedback.
                lines=5,
                placeholder=(
                    "Per-class prompt overrides for Sequential class detection.\n"
                    "Format (one per line): classname: positive_prompt | negative_prompt\n"
                    "Example:\n"
                    "  face: detailed face, sharp eyes\n"
                    "  hand: five fingers | blurry hands, extra fingers"
                ),
                elem_id=eid("ad_class_prompts"),
            )

        with gr.Row(variant="compact", elem_classes=["ad-2up-row"]):
            w.ad_class_guard = gr.Checkbox(
                label="Auto class-guard" + suffix(n),
                info=(
                    "For each detected region, adds its class name to the "
                    "positive prompt and every other class of the current "
                    "detector model to the negative prompt, so a correct "
                    "detection is not regenerated as a different class. Your "
                    "per-class prompts override it. Works with any class-based "
                    "detector including mediapipe face-features; no effect on "
                    "class-less detectors (the other mediapipe face-box models)."
                ),
                value=sv("ad_class_guard", False),
                visible=True,
                elem_id=eid("ad_class_guard"),
            )
            w.ad_class_guard_weight = gr.Slider(
                label="Class-guard emphasis" + suffix(n),
                info=(
                    "Weight applied to the class name added to the positive "
                    "prompt, e.g. 1.2 gives (face:1.20). 1.0 = no emphasis. "
                    "Only used when Auto class-guard is on."
                ),
                minimum=0.5,
                maximum=2.0,
                step=0.05,
                value=sv("ad_class_guard_weight", 1.0),
                visible=True,
                elem_id=eid("ad_class_guard_weight"),
            )

        with gr.Row(variant="compact", elem_classes=["ad-2up-row"]):
            w.ad_use_main_loras = gr.Checkbox(
                label="Use LoRAs from main prompt" + suffix(n),
                value=sv("ad_use_main_loras", False),
                visible=True,
                elem_id=eid("ad_use_main_loras"),
            )
            # Sub-toggle: only relevant when ad_use_main_loras is on, but kept
            # always visible so the user can preset it and it appears next to
            # its parent. The script-side wiring already guards on both flags.
            w.ad_use_lora_triggers = gr.Checkbox(
                label="Append LoRA triggers from name" + suffix(n),
                info="Expects the convention <lora:name (trigger):weight>",
                value=sv("ad_use_lora_triggers", False),
                visible=True,
                elem_id=eid("ad_use_lora_triggers"),
            )

        with gr.Row():
            w.ad_strip_loras = gr.Checkbox(
                label="Strip LoRAs from the detailer prompt" + suffix(n),
                info=(
                    "Removes <lora:...> tags from the prompt sent to the "
                    "detailer, so LoRAs in the main prompt don't bleed onto the "
                    "detailed region. Runs last, so it wins over Use LoRAs from "
                    "main prompt when both are on."
                ),
                value=sv("ad_strip_loras", False),
                visible=True,
                elem_id=eid("ad_strip_loras"),
            )

        # Hires-only toggle on its own row below the LoRA checkboxes — keeps
        # related top-level prompt/pipeline toggles in the same visual area
        # of the tab without needing an accordion expansion. Hidden in
        # img2img (no hires.fix concept there) — symmetric with the
        # existing `ad_skip_img2img` widget which is shown only in img2img.
        # Even when hidden the widget still exists in the components list,
        # so its value (read from persistence/preset) is honoured by the
        # runtime check — see `_should_skip_for_hires_only`.
        with gr.Row(variant="compact"):
            w.ad_apply_on_hires_only = gr.Checkbox(
                label="Apply only on hires.fix" + suffix(n),
                info="Run this tab only when hires.fix is on, on the upscaled image. With hires.fix off this tab is skipped. No effect in img2img.",
                value=sv("ad_apply_on_hires_only", False),
                visible=not is_img2img,
                elem_id=eid("ad_apply_on_hires_only"),
            )

    with gr.Group():
        with gr.Accordion(
            "Detection",
            open=False,
            elem_id=eid("ad_detection_accordion"),
            elem_classes=["ad-sec", "ad-sec-setting"],
        ):
            detection(w, n, is_img2img, saved)

        # Two sibling sub-accordions inside one group: a detection-only preview
        # and the full "run ADetailer on an image" tool (issue #4). Each has its
        # OWN Input / Run button / Output; settings are shared automatically
        # because both handlers read the same per-tab detector fields + tolist().
        with gr.Group():
            with gr.Accordion(
                "Detection preview",
                open=False,
                elem_id=eid("ad_preview_accordion"),
                elem_classes=["ad-sec", "ad-sec-tool"],
            ):
                gr.Markdown(
                    "Drop or paste an image and press the button to run the "
                    "detector with the current settings (classes, NOT, "
                    "confidence) and outline the detected regions with bounding "
                    "boxes — detection only, no inpainting. To actually run "
                    "ADetailer on an image, use \"Run ADetailer on an image\" "
                    "below.",
                    elem_classes=["ad-preview-hint"],
                )
                with gr.Row():
                    w.ad_preview_input = gr.Image(
                        label="Input",
                        type="pil",
                        # Not Gradio's "RGB", which drops a cut-out's alpha
                        # channel before _run can fill it.
                        image_mode="RGBA",
                        interactive=True,
                        elem_id=eid("ad_preview_input"),
                    )
                    w.ad_preview_output = gr.Image(
                        label="Detections",
                        type="pil",
                        interactive=False,
                        elem_id=eid("ad_preview_output"),
                    )
                with gr.Row():
                    w.ad_preview_btn = gr.Button(
                        "🔍 Run detection preview",
                        elem_id=eid("ad_preview_btn"),
                        scale=0,
                        min_width=200,
                    )
                    # Component only — NO listener of its own (read purely as an
                    # input by the preview button's .click, wired later in
                    # _wire_detection_previews). When on, the button runs EVERY
                    # configured tab's detector and overlays all boxes at once.
                    w.ad_preview_all_tabs = gr.Checkbox(
                        label="🔁 Combine all tabs",
                        value=False,
                        scale=0,
                        min_width=220,
                        elem_classes=["ad-preview-combine"],
                        elem_id=eid("ad_preview_all_tabs"),
                    )
                    w.ad_preview_status = gr.Markdown(
                        value="",
                        elem_id=eid("ad_preview_status"),
                        elem_classes=["ad-preview-status"],
                    )
                    # Component only — NO listener of its own: the preview
                    # button's .click writes a single-tab preview's boxes here
                    # (JSON), and javascript/picker.js reads them to make the
                    # boxes clickable. Hidden by CSS, so it still renders on
                    # Gradio 4; no label, so the WebUI keeps nothing of it in
                    # ui-config.json.
                    w.ad_preview_boxes = gr.Textbox(
                        value="",
                        show_label=False,
                        elem_id=eid("ad_preview_boxes"),
                        elem_classes=["ad-preview-boxes"],
                    )

            with gr.Accordion(
                "Run ADetailer on an image",
                open=False,
                elem_id=eid("ad_apply_accordion"),
                elem_classes=["ad-sec", "ad-sec-tool"],
            ):
                gr.Markdown(
                    "Drop or paste an image and press the button to run the full "
                    "ADetailer detect + inpaint pass on it — using this tab's "
                    "detector, detailer checkpoint, prompt, LoRAs, text encoder "
                    "and VAE — without regenerating the base image. Handy for "
                    "trying different detailer setups on a finished picture "
                    "(requested in #4). Or paste a folder path below to batch-"
                    "process every image inside it, saving each result.",
                    elem_classes=["ad-preview-hint"],
                )
                with gr.Row():
                    # RGBA keeps a cut-out's transparency for the pass, which
                    # fills it like the WebUI's img2img (RGB turned it black).
                    w.ad_apply_input = gr.Image(
                        label="Input",
                        type="pil",
                        image_mode="RGBA",
                        interactive=True,
                        elem_id=eid("ad_apply_input"),
                    )
                    # A gr.Gallery (not gr.Image) for the result: on Forge Neo's
                    # Gradio 4.40 gr.Image has NO fullscreen button, but a Gallery
                    # enlarges the image to fill the window on click (allow_preview,
                    # default True) — exactly like a normal generated image, which
                    # is what koblue asked for in #4. Every param below exists on
                    # BOTH Gradio 3.41.2 (A1111) and 4.40 (Forge/Neo); `interactive`
                    # is omitted (4.x-only, and redundant for a display gallery).
                    w.ad_apply_output = gr.Gallery(
                        label="Result",
                        columns=1,
                        rows=1,
                        object_fit="contain",
                        preview=True,
                        show_download_button=True,
                        elem_id=eid("ad_apply_output"),
                    )
                with gr.Row(elem_classes=["ad-apply-folder-row"]):
                    # Batch mode: point this at a folder of finished images and
                    # the Run button below details EVERY image in it, saving each
                    # result. A folder path here wins over the single image above.
                    # Listener-free input (no .change) and it reuses the existing
                    # Run button, so it adds no event — index-safe.
                    w.ad_apply_folder = gr.Textbox(
                        label="Or batch a whole folder (optional)",
                        placeholder="Paste a folder path to detail every image inside it",
                        info="Runs on every image in this folder and saves each result to the ADetailer-Inpaint outputs folder (or beside each source, see below). Leave empty to use the single image above; if both are set, the folder wins.",
                        lines=1,
                        max_lines=1,
                        interactive=True,
                        elem_id=eid("ad_apply_folder"),
                    )
                    # A one-off path, not a setting: keep the host WebUI's
                    # ui-config.json (Settings -> Defaults -> Apply) from freezing
                    # it as a startup default, which would turn every single-image
                    # run into a folder batch. Plain attribute set -> index-safe.
                    try:
                        w.ad_apply_folder.do_not_save_to_config = True
                    except Exception:  # noqa: BLE001 — never break UI build over a flag
                        pass
                    # Batch-only save destination toggle: write each result NEXT TO
                    # its source file as name-ad instead of the ADetailer-Inpaint
                    # folder. Listener-free input (no .change), read by the same Run
                    # button — index-safe, adds no ALL_ARGS field.
                    w.ad_apply_same_folder = gr.Checkbox(
                        label="📁 Save results in the source folder instead",
                        value=False,
                        info="Batch only: write each result beside its source file as name-ad (a new file), instead of the ADetailer-Inpaint folder. Existing files are NEVER overwritten — if the name is taken it uses name-ad-1, name-ad-2, and so on — so your originals are always kept. Files already ending in -ad, -ad-1, -ad-2 and so on are skipped (the status counts them), so re-runs don't reprocess earlier results.",
                        elem_id=eid("ad_apply_same_folder"),
                    )
                with gr.Row():
                    w.ad_apply_btn = gr.Button(
                        "✨ Run ADetailer on this image",
                        elem_id=eid("ad_apply_btn"),
                        scale=0,
                        min_width=240,
                    )
                    # "Save result to outputs": listener-free input — index-safe.
                    # Writes the result to your outputs folder instead of only
                    # Gradio's temp dir (koblue's request, #4).
                    w.ad_apply_save = gr.Checkbox(
                        label="💾 Save result to outputs",
                        value=False,
                        scale=0,
                        min_width=210,
                        elem_classes=["ad-preview-combine"],
                        elem_id=eid("ad_apply_save"),
                    )
                    w.ad_apply_status = gr.Markdown(
                        value="",
                        elem_id=eid("ad_apply_status"),
                        elem_classes=["ad-preview-status"],
                        **_no_latex(gr.Markdown),
                    )

        with gr.Accordion(
            "Mask Preprocessing",
            open=False,
            elem_id=eid("ad_mask_preprocessing_accordion"),
            elem_classes=["ad-sec", "ad-sec-setting"],
        ):
            mask_preprocessing(w, n, is_img2img, saved)

        with gr.Accordion(
            "Inpainting",
            open=False,
            elem_id=eid("ad_inpainting_accordion"),
            elem_classes=["ad-sec", "ad-sec-setting"],
        ):
            inpainting(w, n, is_img2img, webui_info, saved)

    gr.Markdown("ControlNet", elem_classes=["ad-section-label"])
    with gr.Group():
        controlnet(w, n, is_img2img, saved)

    # Opt every persistence-managed widget OUT of the host WebUI's
    # ui-config.json. Forge/A1111's modules/ui_loadsave.py tracks each
    # labelled component BY LABEL and, on every restart, OVERRIDES its value
    # with whatever it froze in ui-config.json — which silently defeated
    # "Remember last-used settings": it forced the detector back to the first
    # model (e.g. face_yolov8n.pt) and emptied the CLASSES dropdown, no matter
    # what user_state.json had saved. ui_loadsave honours a per-component
    # `do_not_save_to_config` flag (ui_loadsave.py: `if getattr(obj,
    # "do_not_save_to_config", False): return`), so setting it makes our
    # persistence the single source of truth for these widgets. Covers all
    # ALL_ARGS widgets (detector, classes textboxes, confidence, prompts,
    # denoise, …) plus the UI-only visible classes dropdown. Plain attribute
    # set → NO Gradio listener added → index-safe.
    for _persisted in (*w.tolist(), w.ad_model_classes_dropdown):
        try:
            _persisted.do_not_save_to_config = True
        except Exception:  # noqa: BLE001 — never break UI build over a flag
            pass

    # The "Detection preview" and "Run ADetailer on an image" buttons' .click
    # handlers are wired LATER, in _wire_detection_previews(), AFTER every tab's
    # widgets exist — so the per-tab "Combine all tabs" checkbox can feed every
    # tab's detector settings into one handler and overlay all the boxes on a
    # single image. This mirrors how _wire_copy_paste / _wire_presets do
    # cross-tab wiring. Index-safe: these two per-tab .click handlers add NO
    # .change listener and don't disturb Forge's gallery send-to buttons, whose
    # fn_index doesn't depend on ADetailer's .click count (that count already
    # scales 1-15x with the max-models slider).

    state = gr.State(lambda: state_init(w))
    # The host's API takes each script input's .value, read once at startup,
    # as the default for a tab a request leaves out: keep the remembered
    # settings out of it, as on a fresh setup (only the 1st tab on, with the
    # first detector). A page load still fills the UI's state from the restored
    # widgets through the lambda. Attribute only: no Gradio listener is added.
    if saved:
        state.value = {"ad_model": model_choices[0], "ad_tab_enable": n == 0}

    for attr in ALL_ARGS.attrs:
        widget = getattr(w, attr)
        on_change = partial(on_widget_change, attr=attr)
        widget.change(fn=on_change, inputs=[state, widget], outputs=state, queue=False)

    all_inputs = [state, *w.tolist()]
    target_button = webui_info.i2i_button if is_img2img else webui_info.t2i_button
    target_button.click(
        fn=partial(
            on_generate_click,
            mode="img2img" if is_img2img else "txt2img",
            tab_index=n,
        ),
        inputs=all_inputs,
        outputs=state,
        queue=False,
    )

    infotext_fields = [
        (getattr(w, attr), name + suffix(n))
        for attr, name in ALL_ARGS
        if attr not in _CLASS_FILTER_DEFAULTS
        and attr not in _TAB_PASTE_ATTRS
        and attr != "ad_model"
        and attr not in _GROWING_DROPDOWNS
    ]
    infotext_fields.extend(
        (
            getattr(w, attr),
            _ChoiceInfotextKey(
                attr, n, _built_choices(getattr(w, attr)), webui_info.panel_choices
            ),
        )
        for attr in _GROWING_DROPDOWNS
    )
    infotext_fields.append(
        (w.ad_model, _ModelInfotextKey(n, webui_info.model_mapping))
    )
    infotext_fields.extend(
        _class_filter_infotext_fields(w, n, webui_info.model_mapping)
    )
    infotext_fields.extend(_tab_infotext_fields(w, n))

    preset_widgets = (
        preset_dropdown,
        preset_load_btn,
        preset_rename_btn,
        preset_delete_btn,
        preset_name_box,
        preset_save_btn,
        preset_reset_btn,
        preset_status,
        preset_reset_all,
        preset_preview,
    )
    return (
        w, copy_btn, paste_btn, preset_widgets, state, infotext_fields,
        (paste_swap, paste_all),
    )


def detection(
    w: Widgets, n: int, is_img2img: bool, saved: dict[str, Any] | None = None
):
    eid = partial(elem_id, n=n, is_img2img=is_img2img)
    sv = partial(_sv, saved or {})

    with gr.Row(elem_classes=["ad-2col-row"]):
        with gr.Column(variant="compact"):
            w.ad_confidence = gr.Slider(
                label="Detection model confidence threshold" + suffix(n),
                minimum=0.0,
                maximum=1.0,
                step=0.01,
                value=sv("ad_confidence", 0.3),
                visible=True,
                elem_id=eid("ad_confidence"),
            )
            w.ad_detection_resolution = gr.Slider(
                label="Detection resolution (0 = default)" + suffix(n),
                info=(
                    "Detector inference resolution. 0 keeps the detector's own "
                    "size, the one it was trained at (640 for the bundled models, "
                    "1024 for some others). A value above that size finds smaller "
                    "or more distant parts but uses more VRAM and time; a lower "
                    "value can miss parts."
                ),
                minimum=0,
                maximum=1536,
                step=64,
                value=sv("ad_detection_resolution", 0),
                visible=True,
                elem_id=eid("ad_detection_resolution"),
            )
            w.ad_mask_filter_method = gr.Radio(
                choices=["Area", "Confidence"],
                value=sv("ad_mask_filter_method", "Area"),
                label="Method to filter top k masks by (confidence or area)"
                + suffix(n),
                visible=True,
                elem_id=eid("ad_mask_filter_method"),
            )
            w.ad_mask_k = gr.Slider(
                label="Mask only the top k (0 to disable)" + suffix(n),
                minimum=0,
                maximum=10,
                step=1,
                value=sv("ad_mask_k", 0),
                visible=True,
                elem_id=eid("ad_mask_k"),
            )

        with gr.Column(variant="compact"):
            w.ad_mask_min_ratio = gr.Slider(
                label="Mask min area ratio" + suffix(n),
                minimum=0.0,
                maximum=1.0,
                step=0.001,
                value=sv("ad_mask_min_ratio", 0.0),
                visible=True,
                elem_id=eid("ad_mask_min_ratio"),
            )
            w.ad_mask_max_ratio = gr.Slider(
                label="Mask max area ratio" + suffix(n),
                minimum=0.0,
                maximum=1.0,
                step=0.001,
                value=sv("ad_mask_max_ratio", 1.0),
                visible=True,
                elem_id=eid("ad_mask_max_ratio"),
            )
            w.ad_inpaint_indices = gr.Textbox(
                label="Inpaint only these detections, e.g. 1,3,5 (blank = all)"
                + suffix(n),
                info="The numbers are the ones shown on the Detection preview boxes. Two-step flow: run the Detection preview to see the numbers, type the ones you want to keep here (single numbers or ranges like 1-3), then generate. Blank inpaints every detection. The numbers only line up if the detector, confidence and detection resolution are the same between the preview and the run. Ignored in Process classes sequentially mode (each class is detailed in full there).",
                value=sv("ad_inpaint_indices", ""),
                placeholder="1,3,5",
                visible=True,
                elem_id=eid("ad_inpaint_indices"),
            )


def mask_preprocessing(
    w: Widgets, n: int, is_img2img: bool, saved: dict[str, Any] | None = None
):
    eid = partial(elem_id, n=n, is_img2img=is_img2img)
    sv = partial(_sv, saved or {})

    with gr.Group():
        with gr.Row(elem_classes=["ad-2col-row"]):
            with gr.Column(variant="compact"):
                w.ad_x_offset = gr.Slider(
                    label="Mask x(→) offset" + suffix(n),
                    minimum=-512,
                    maximum=512,
                    step=1,
                    value=sv("ad_x_offset", 0),
                    visible=True,
                    elem_id=eid("ad_x_offset"),
                )
                w.ad_y_offset = gr.Slider(
                    label="Mask y(↑) offset" + suffix(n),
                    minimum=-512,
                    maximum=512,
                    step=1,
                    value=sv("ad_y_offset", 0),
                    visible=True,
                    elem_id=eid("ad_y_offset"),
                )

            with gr.Column(variant="compact"):
                w.ad_dilate_erode = gr.Slider(
                    label="Mask erosion (-) / dilation (+)" + suffix(n),
                    minimum=-256,
                    maximum=256,
                    step=4,
                    value=sv("ad_dilate_erode", 4),
                    visible=True,
                    elem_id=eid("ad_dilate_erode"),
                )

        with gr.Row():
            w.ad_mask_merge_invert = gr.Radio(
                label="Mask merge mode" + suffix(n),
                choices=MASK_MERGE_INVERT,
                value=sv("ad_mask_merge_invert", "None"),
                elem_id=eid("ad_mask_merge_invert"),
                info="None: do nothing, Merge: merge masks, Merge and Invert: merge all masks and invert",
            )

        with gr.Row(variant="compact"):
            # Forces the bbox to be used as the mask even when the detection
            # model provides a per-pixel segmentation mask. Useful for seg
            # models that produce overly-tight masks where the inpaint needs
            # more padding around the subject for natural-looking blending.
            w.ad_use_bbox_mask = gr.Checkbox(
                label="Use bbox as mask (segmentation models)" + suffix(n),
                info="Force the rectangular bounding box as the inpaint mask, even when the detector produced a precise per-pixel segmentation mask. No effect on bbox-only detectors.",
                value=sv("ad_use_bbox_mask", False),
                visible=True,
                elem_id=eid("ad_use_bbox_mask"),
            )


def inpainting(  # noqa: PLR0915
    w: Widgets,
    n: int,
    is_img2img: bool,
    webui_info: WebuiInfo,
    saved: dict[str, Any] | None = None,
):
    eid = partial(elem_id, n=n, is_img2img=is_img2img)
    sv = partial(_sv, saved or {})

    with gr.Group():
        with gr.Row(elem_classes=["ad-2up-row"]):
            w.ad_mask_blur = gr.Slider(
                label="Inpaint mask blur" + suffix(n),
                minimum=0,
                maximum=256,
                step=1,
                value=sv("ad_mask_blur", 4),
                visible=True,
                elem_id=eid("ad_mask_blur"),
            )

            w.ad_denoising_strength = gr.Slider(
                label="Inpaint denoising strength" + suffix(n),
                minimum=0.0,
                maximum=1.0,
                step=0.01,
                value=sv("ad_denoising_strength", 0.4),
                visible=True,
                elem_id=eid("ad_denoising_strength"),
            )

        with gr.Row():
            w.ad_dynamic_denoise_power = gr.Slider(
                label="Dynamic denoise by area" + suffix(n),
                info=(
                    "Scales this tab's denoise by the detected region's size — "
                    "smaller regions get more denoise. 0 = use the global "
                    "Settings value (off unless set there); 2-4 is a good range."
                ),
                minimum=0.0,
                maximum=8.0,
                step=0.1,
                value=sv("ad_dynamic_denoise_power", 0.0),
                visible=True,
                elem_id=eid("ad_dynamic_denoise_power"),
            )

        with gr.Row():
            w.ad_inpaint_masked_content = gr.Radio(
                label="Masked content" + suffix(n),
                info=(
                    "What fills the region before it is redrawn. Original keeps "
                    "it as it is (the usual choice). Latent noise and latent "
                    "nothing redraw it from scratch and need a denoising "
                    "strength of about 0.8 or more."
                ),
                choices=INPAINT_MASKED_CONTENT,
                value=sv("ad_inpaint_masked_content", "original"),
                visible=True,
                elem_id=eid("ad_inpaint_masked_content"),
            )

        with gr.Row(elem_classes=["ad-2col-row"]):
            with gr.Column(variant="compact"):
                w.ad_inpaint_only_masked = gr.Checkbox(
                    label="Inpaint only masked" + suffix(n),
                    value=sv("ad_inpaint_only_masked", True),
                    visible=True,
                    elem_id=eid("ad_inpaint_only_masked"),
                )
                w.ad_inpaint_only_masked_padding = gr.Slider(
                    label="Inpaint only masked padding, pixels" + suffix(n),
                    minimum=0,
                    maximum=512,
                    step=4,
                    value=sv("ad_inpaint_only_masked_padding", 32),
                    visible=True,
                    elem_id=eid("ad_inpaint_only_masked_padding"),
                )

                w.ad_inpaint_only_masked.change(
                    gr_interactive,
                    inputs=w.ad_inpaint_only_masked,
                    outputs=w.ad_inpaint_only_masked_padding,
                    queue=False,
                )

            with gr.Column(variant="compact"):
                w.ad_use_inpaint_width_height = gr.Checkbox(
                    label="Use separate width/height" + suffix(n),
                    value=sv("ad_use_inpaint_width_height", False),
                    visible=True,
                    elem_id=eid("ad_use_inpaint_width_height"),
                )

                w.ad_inpaint_width = gr.Slider(
                    label="inpaint width" + suffix(n),
                    minimum=64,
                    maximum=2048,
                    step=4,
                    value=sv("ad_inpaint_width", 512),
                    visible=True,
                    elem_id=eid("ad_inpaint_width"),
                )

                w.ad_inpaint_height = gr.Slider(
                    label="inpaint height" + suffix(n),
                    minimum=64,
                    maximum=2048,
                    step=4,
                    value=sv("ad_inpaint_height", 512),
                    visible=True,
                    elem_id=eid("ad_inpaint_height"),
                )

                w.ad_use_inpaint_width_height.change(
                    lambda value: (gr_interactive(value), gr_interactive(value)),
                    inputs=w.ad_use_inpaint_width_height,
                    outputs=[w.ad_inpaint_width, w.ad_inpaint_height],
                    queue=False,
                )

                # Scale-based resolution: alternative to absolute width/height,
                # computes the inpaint canvas as `bbox_size * multiplier` so
                # the canvas always exceeds the source bbox. Mutually exclusive
                # with `Use separate width/height` (the fixed-dim toggle wins).
                w.ad_use_resolution_scale = gr.Checkbox(
                    label="Scale inpaint to bbox" + suffix(n),
                    info="Use bbox_size × scale as the inpaint canvas. Overridden by 'Use separate width/height' when both are on.",
                    value=sv("ad_use_resolution_scale", False),
                    visible=True,
                    elem_id=eid("ad_use_resolution_scale"),
                )
                w.ad_resolution_scale = gr.Slider(
                    label="Inpaint resolution scale" + suffix(n),
                    minimum=0.5,
                    maximum=8.0,
                    step=0.05,
                    value=sv("ad_resolution_scale", 1.5),
                    visible=True,
                    elem_id=eid("ad_resolution_scale"),
                )
                # Disable the slider unless the toggle is on, so the UI
                # makes the binding obvious.
                w.ad_use_resolution_scale.change(
                    lambda value: gr_interactive(value),
                    inputs=w.ad_use_resolution_scale,
                    outputs=w.ad_resolution_scale,
                    queue=False,
                )

        with gr.Row(elem_classes=["ad-2col-row"]):
            with gr.Column(variant="compact"):
                w.ad_use_steps = gr.Checkbox(
                    label="Use separate steps" + suffix(n),
                    value=sv("ad_use_steps", False),
                    visible=True,
                    elem_id=eid("ad_use_steps"),
                )

                w.ad_steps = gr.Slider(
                    label="ADetailer steps" + suffix(n),
                    minimum=1,
                    maximum=150,
                    step=1,
                    value=sv("ad_steps", 28),
                    visible=True,
                    elem_id=eid("ad_steps"),
                )

                w.ad_use_steps.change(
                    gr_interactive,
                    inputs=w.ad_use_steps,
                    outputs=w.ad_steps,
                    queue=False,
                )

            with gr.Column(variant="compact"):
                w.ad_use_cfg_scale = gr.Checkbox(
                    label="Use separate CFG scale" + suffix(n),
                    value=sv("ad_use_cfg_scale", False),
                    visible=True,
                    elem_id=eid("ad_use_cfg_scale"),
                )

                w.ad_cfg_scale = gr.Slider(
                    label="ADetailer CFG scale" + suffix(n),
                    minimum=0.0,
                    maximum=30.0,
                    step=0.5,
                    value=sv("ad_cfg_scale", 7.0),
                    visible=True,
                    elem_id=eid("ad_cfg_scale"),
                )

                w.ad_use_cfg_scale.change(
                    gr_interactive,
                    inputs=w.ad_use_cfg_scale,
                    outputs=w.ad_cfg_scale,
                    queue=False,
                )

        with gr.Row(elem_classes=["ad-2col-row"]):
            with gr.Column(variant="compact"):
                w.ad_use_checkpoint = gr.Checkbox(
                    label="Use separate checkpoint" + suffix(n),
                    value=sv("ad_use_checkpoint", False),
                    visible=True,
                    elem_id=eid("ad_use_checkpoint"),
                )

                ckpts = ["Use same checkpoint", *webui_info.checkpoints_list]
                _saved_ckpt = sv("ad_checkpoint", ckpts[0])
                if _saved_ckpt not in ckpts:
                    # As Load: the name gained (or lost) its " [hash]" since.
                    _found = [
                        c for c in ckpts
                        if isinstance(_saved_ckpt, str) and _same_model(_saved_ckpt, c)
                    ]
                    _saved_ckpt = _found[0] if len(_found) == 1 else ckpts[0]

                w.ad_checkpoint = gr.Dropdown(
                    label="ADetailer checkpoint" + suffix(n),
                    choices=ckpts,
                    value=_saved_ckpt,
                    visible=True,
                    elem_id=eid("ad_checkpoint"),
                )

            with gr.Column(variant="compact"):
                w.ad_use_vae = gr.Checkbox(
                    label="Use separate VAE" + suffix(n),
                    value=sv("ad_use_vae", False),
                    visible=True,
                    elem_id=eid("ad_use_vae"),
                )

                vaes = ["Use same VAE", *webui_info.vae_list]
                _saved_vae = sv("ad_vae", vaes[0])
                if _saved_vae not in vaes:
                    _saved_vae = vaes[0]

                w.ad_vae = gr.Dropdown(
                    label="ADetailer VAE" + suffix(n),
                    choices=vaes,
                    value=_saved_vae,
                    visible=True,
                    elem_id=eid("ad_vae"),
                )

        # Per-pass text encoder (Forge / Forge Neo). Lets the detailer step use
        # a different text encoder than the base generation — e.g. drop a ZiT
        # (Z-Image) encoder so an SDXL detailer checkpoint can run (issue #3).
        # Index-safe: mirrors the checkpoint/VAE pair — the checkbox has NO
        # grey-out .change() of its own, so only the uniform per-ALL_ARGS
        # listener is added. On A1111 the encoders list is empty and the whole
        # thing is a harmless no-op (guarded again at override time).
        with gr.Row(), gr.Column(variant="compact"):
            w.ad_use_text_encoder = gr.Checkbox(
                label="Use separate text encoder (Forge/Forge Neo)" + suffix(n),
                value=sv("ad_use_text_encoder", False),
                visible=True,
                elem_id=eid("ad_use_text_encoder"),
            )

            tes = [
                "Use same text encoder",
                "None (use detailer checkpoint's own)",
                *webui_info.text_encoders_list,
            ]
            _saved_te = sv("ad_text_encoder", tes[0])
            if _saved_te not in tes:
                _saved_te = tes[0]

            w.ad_text_encoder = gr.Dropdown(
                label="ADetailer text encoder" + suffix(n),
                choices=tes,
                value=_saved_te,
                visible=True,
                elem_id=eid("ad_text_encoder"),
            )

        with gr.Row(), gr.Column(variant="compact"):
            w.ad_use_sampler = gr.Checkbox(
                label="Use separate sampler" + suffix(n),
                value=sv("ad_use_sampler", False),
                visible=True,
                elem_id=eid("ad_use_sampler"),
            )

            sampler_names = [
                "Use same sampler",
                *webui_info.sampler_names,
            ]
            _saved_sampler = sv("ad_sampler", sampler_names[1])
            # A ticked old name such as "DPM++ 2M Karras" is split as Load
            # splits it, as the WebUI does at Generate, into the sampler plus
            # the scheduler the WebUI ran it with; the fallback below would
            # silently drop the scheduler.
            _split_scheduler = None
            _ticked_name = None
            if (
                sv("ad_use_sampler", False)
                and isinstance(_saved_sampler, str)
                and _saved_sampler not in sampler_names
            ):
                _ticked_name = _saved_sampler
                _saved_sampler, _split_scheduler = split_sampler_name(
                    _saved_sampler,
                    getattr(webui_info, "scheduler_endings", None)
                    or [[x] for x in webui_info.scheduler_names or ()],
                )
            if _saved_sampler not in sampler_names:
                _saved_sampler = sampler_names[1]
                # A ticked sampler this WebUI does not have (another WebUI's
                # sampler, an alias) ran as the first sampler at Generate: as
                # Load, the tab shows the first sampler and says so. Plain
                # print, ASCII only (!a), as the saved-detector line below.
                if _ticked_name is not None:
                    print(
                        f"[-] ADetailer: tab {n + 1} - saved sampler "
                        f"{_ticked_name!a} is NOT in this WebUI's samplers; "
                        f"uses {_saved_sampler!a} instead."
                    )

            with gr.Row(elem_classes=["ad-2up-row"]):
                w.ad_sampler = gr.Dropdown(
                    label="ADetailer sampler" + suffix(n),
                    choices=sampler_names,
                    value=_saved_sampler,
                    visible=True,
                    elem_id=eid("ad_sampler"),
                )

                scheduler_names = [
                    "Use same scheduler",
                    *webui_info.scheduler_names,
                ]
                _saved_scheduler = _split_scheduler or sv("ad_scheduler", scheduler_names[0])
                if _saved_scheduler not in scheduler_names:
                    _saved_scheduler = scheduler_names[0]

                w.ad_scheduler = gr.Dropdown(
                    label="ADetailer scheduler" + suffix(n),
                    choices=scheduler_names,
                    value=_saved_scheduler,
                    visible=len(scheduler_names) > 1,
                    elem_id=eid("ad_scheduler"),
                )

                w.ad_use_sampler.change(
                    lambda value: (gr_interactive(value), gr_interactive(value)),
                    inputs=w.ad_use_sampler,
                    outputs=[w.ad_sampler, w.ad_scheduler],
                    queue=False,
                )

        with gr.Row(elem_classes=["ad-2col-row"]):
            with gr.Column(variant="compact"):
                w.ad_use_noise_multiplier = gr.Checkbox(
                    label="Use separate noise multiplier" + suffix(n),
                    value=sv("ad_use_noise_multiplier", False),
                    visible=True,
                    elem_id=eid("ad_use_noise_multiplier"),
                )

                w.ad_noise_multiplier = gr.Slider(
                    label="Noise multiplier for img2img" + suffix(n),
                    minimum=0.5,
                    maximum=1.5,
                    step=0.01,
                    value=sv("ad_noise_multiplier", 1.0),
                    visible=True,
                    elem_id=eid("ad_noise_multiplier"),
                )

                w.ad_use_noise_multiplier.change(
                    gr_interactive,
                    inputs=w.ad_use_noise_multiplier,
                    outputs=w.ad_noise_multiplier,
                    queue=False,
                )

            with gr.Column(variant="compact"):
                w.ad_use_clip_skip = gr.Checkbox(
                    label="Use separate CLIP skip" + suffix(n),
                    value=sv("ad_use_clip_skip", False),
                    visible=True,
                    elem_id=eid("ad_use_clip_skip"),
                )

                w.ad_clip_skip = gr.Slider(
                    label="ADetailer CLIP skip" + suffix(n),
                    minimum=1,
                    maximum=12,
                    step=1,
                    value=sv("ad_clip_skip", 1),
                    visible=True,
                    elem_id=eid("ad_clip_skip"),
                )

                w.ad_use_clip_skip.change(
                    gr_interactive,
                    inputs=w.ad_use_clip_skip,
                    outputs=w.ad_clip_skip,
                    queue=False,
                )

        with gr.Row(), gr.Column(variant="compact"):
            w.ad_restore_face = gr.Checkbox(
                label="Restore faces after ADetailer" + suffix(n),
                value=sv("ad_restore_face", False),
                elem_id=eid("ad_restore_face"),
            )


def controlnet(
    w: Widgets, n: int, is_img2img: bool, saved: dict[str, Any] | None = None
):
    eid = partial(elem_id, n=n, is_img2img=is_img2img)
    sv = partial(_sv, saved or {})
    cn_models = ["None", "Passthrough", *get_cn_models()]
    _saved_cn = sv("ad_controlnet_model", "None")
    if _saved_cn not in cn_models:
        _saved_cn = "None"
    # .change does not fire at the first render, so show a restored model's
    # module dropdown with its choices here, as on_cn_model_update would.
    _saved_module = sv("ad_controlnet_module", "None")
    _module_init = {"visible": False, "choices": ["None"], "value": _saved_module}
    try:
        _upd = on_cn_model_update(_saved_cn, _saved_module, keep_none=True)
        if _upd.get("visible"):
            _module_init = {k: _upd[k] for k in ("visible", "choices", "value")}
    except Exception:  # noqa: BLE001 — never break the UI build
        pass

    # `ad-cn-row` class added 2026-05-18 — user reported the stacked
    # dropdowns/sliders inside the two columns were visually stuck
    # together (no breathing room). The CSS rule in style.css adds a
    # 10px margin-top between siblings inside each column.
    with gr.Row(variant="panel", elem_classes=["ad-cn-row"]):
        with gr.Column(variant="compact"):
            w.ad_controlnet_model = gr.Dropdown(
                label="ControlNet model" + suffix(n),
                choices=cn_models,
                value=_saved_cn,
                visible=True,
                type="value",
                interactive=controlnet_exists,
                elem_id=eid("ad_controlnet_model"),
            )

            w.ad_controlnet_module = gr.Dropdown(
                label="ControlNet module" + suffix(n),
                choices=_module_init["choices"],
                value=_module_init["value"],
                visible=_module_init["visible"],
                type="value",
                interactive=controlnet_exists,
                elem_id=eid("ad_controlnet_module"),
            )

            w.ad_controlnet_weight = gr.Slider(
                label="ControlNet weight" + suffix(n),
                minimum=0.0,
                maximum=1.0,
                step=0.01,
                value=sv("ad_controlnet_weight", 1.0),
                visible=True,
                interactive=controlnet_exists,
                elem_id=eid("ad_controlnet_weight"),
            )

            w.ad_controlnet_model.change(
                on_cn_model_update,
                inputs=[w.ad_controlnet_model, w.ad_controlnet_module],
                outputs=w.ad_controlnet_module,
                queue=False,
            )

        with gr.Column(variant="compact"):
            w.ad_controlnet_guidance_start = gr.Slider(
                label="ControlNet guidance start" + suffix(n),
                minimum=0.0,
                maximum=1.0,
                step=0.01,
                value=sv("ad_controlnet_guidance_start", 0.0),
                visible=True,
                interactive=controlnet_exists,
                elem_id=eid("ad_controlnet_guidance_start"),
            )

            w.ad_controlnet_guidance_end = gr.Slider(
                label="ControlNet guidance end" + suffix(n),
                minimum=0.0,
                maximum=1.0,
                step=0.01,
                value=sv("ad_controlnet_guidance_end", 1.0),
                visible=True,
                interactive=controlnet_exists,
                elem_id=eid("ad_controlnet_guidance_end"),
            )
