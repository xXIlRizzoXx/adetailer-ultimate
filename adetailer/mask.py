from __future__ import annotations

import re
import unicodedata
from enum import IntEnum
from functools import partial, reduce
from math import dist
from typing import Any, TypeVar

import cv2
import numpy as np
from PIL import Image, ImageChops

from adetailer.args import MASK_MERGE_INVERT
from adetailer.common import PredictOutput, ensure_pil_image


class SortBy(IntEnum):
    NONE = 0
    LEFT_TO_RIGHT = 1
    CENTER_TO_EDGE = 2
    AREA = 3
    RIGHT_TO_LEFT = 4
    TOP_TO_BOTTOM = 5
    AREA_SMALL_TO_LARGE = 6
    CONFIDENCE = 7


class MergeInvert(IntEnum):
    NONE = 0
    MERGE = 1
    MERGE_INVERT = 2


T = TypeVar("T", int, float)


def _dilate(arr: np.ndarray, value: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (value, value))
    return cv2.dilate(arr, kernel, iterations=1)


def _erode(arr: np.ndarray, value: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (value, value))
    return cv2.erode(arr, kernel, iterations=1)


def dilate_erode(img: Image.Image, value: int) -> Image.Image:
    """
    The dilate_erode function takes an image and a value.
    If the value is positive, it dilates the image by that amount.
    If the value is negative, it erodes the image by that amount.

    Parameters
    ----------
        img: PIL.Image.Image
            the image to be processed
        value: int
            kernel size of dilation or erosion

    Returns
    -------
        PIL.Image.Image
            The image that has been dilated or eroded
    """
    if value == 0:
        return img

    arr = np.array(img)
    arr = _dilate(arr, value) if value > 0 else _erode(arr, -value)

    return Image.fromarray(arr)


def offset(img: Image.Image, x: int = 0, y: int = 0) -> Image.Image:
    """
    The offset function takes an image and offsets it by a given x(→) and y(↑) value.

    Parameters
    ----------
        mask: Image.Image
            Pass the mask image to the function
        x: int
            →
        y: int
            ↑

    Returns
    -------
        PIL.Image.Image
            A new image that is offset by x and y
    """
    # Mask regions that leave the canvas must disappear, not wrap around onto
    # unrelated pixels at the opposite edge (ImageChops.offset is circular).
    shifted = Image.new(img.mode, img.size, 0)
    shifted.paste(img, (x, -y))
    return shifted


def is_all_black(img: Image.Image | np.ndarray) -> bool:
    if isinstance(img, Image.Image):
        img = np.array(ensure_pil_image(img, "L"))
    return cv2.countNonZero(img) == 0


def _blurred_share(mask: np.ndarray, blur: int, least: float) -> float:
    """How much of ``mask`` is still at ``least`` (0 to 255) or above once the
    host has blurred it."""
    # A wide blur is slow and its result smooth: worked out on a smaller copy.
    step = max(1, blur // 8)
    h, w = mask.shape
    small = mask.astype(np.float32)
    if step > 1:
        size = (max(1, round(w / step)), max(1, round(h / step)))
        small = cv2.resize(small, size, interpolation=cv2.INTER_AREA)
    area = float(small.sum()) / 255
    size = 2 * int(2.5 * blur / step + 0.5) + 1
    blurred = cv2.GaussianBlur(small, (size, size), blur / step)
    return float((blurred >= least).sum()) / area


def visible_mask_blur(
    img: Image.Image, blur: int, soft: bool = False
) -> int | None:
    """The mask blur the host can use for this mask: ``blur``, or a smaller
    one when it would leave less than a quarter of a small mask above half.
    The host redraws only that: the region stayed as it was, and with a mask
    turned all black ("Inpaint only masked") the host redraws the whole picture
    instead. ``soft``: with Soft Inpainting it redraws the faint parts too, and
    only a black mask is a problem. None when the mask is black without any
    blur."""
    mask = np.array(ensure_pil_image(img, "L"))
    if is_all_black(mask):
        return None
    # Half is 128: the host rounds to 8 bits, once or twice.
    least = 1.5 if soft else 130
    while blur > 0 and _blurred_share(mask, blur, least) < 0.25:
        blur = blur * 3 // 4
    return blur


def has_intersection(im1: Any, im2: Any) -> bool:
    arr1 = np.array(ensure_pil_image(im1, "L"))
    arr2 = np.array(ensure_pil_image(im2, "L"))
    return not is_all_black(cv2.bitwise_and(arr1, arr2))


def bbox_area(bbox: list[T]) -> T:
    return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])


def mask_preprocess(
    masks: list[Image.Image],
    kernel: int = 0,
    x_offset: int = 0,
    y_offset: int = 0,
    merge_invert: int | MergeInvert | str = MergeInvert.NONE,
) -> tuple[list[Image.Image], list[list[int]]]:
    """
    The mask_preprocess function takes a list of masks and preprocesses them.
    It dilates and erodes the masks, and offsets them by x_offset and y_offset.

    Parameters
    ----------
        masks: list[Image.Image]
            A list of masks
        kernel: int
            kernel size of dilation or erosion
        x_offset: int
            →
        y_offset: int
            ↑

    Returns
    -------
        tuple[list[Image.Image], list[list[int]]]
            The processed masks, and — parallel to them — the SOURCE index groups
            each output mask came from (into the input `masks`). Normally a
            singleton `[i]`; erosion can drop an all-black mask (that source index
            disappears) and Merge / Merge-and-Invert collapse the survivors into
            one mask whose group lists every merged source index. The caller uses
            the groups to keep its bbox / confidence / class_names arrays aligned
            with the processed masks.
    """
    if not masks:
        return [], []

    groups = [[i] for i in range(len(masks))]

    if x_offset != 0 or y_offset != 0:
        masks = [offset(m, x_offset, y_offset) for m in masks]

    if kernel != 0:
        masks = [dilate_erode(m, kernel) for m in masks]

    if kernel != 0 or x_offset != 0 or y_offset != 0:
        # An offset can now move a region completely outside the image, just
        # as erosion can remove it. Drop its metadata together with its mask.
        kept = [k for k, m in enumerate(masks) if not is_all_black(m)]
        masks = [masks[k] for k in kept]
        groups = [groups[k] for k in kept]

    merged = mask_merge_invert(masks, mode=merge_invert)
    if len(merged) != len(masks):
        # Merge / Merge-and-Invert collapsed every surviving mask into one.
        groups = [[i for g in groups for i in g]] if merged else []
    if len(merged) == 1 and is_all_black(merged[0]):
        # Merge and Invert of detections that fill the whole frame leaves
        # nothing to inpaint. The host treats a blank mask as "no mask" and
        # would repaint the entire image, so return no mask at all.
        return [], []
    return merged, groups


# Bbox sorting
def _key_left_to_right(bbox: list[T]) -> T:
    """
    Left to right

    Parameters
    ----------
    bbox: list[int] | list[float]
        list of [x1, y1, x2, y2]
    """
    return bbox[0]


def _key_center_to_edge(bbox: list[T], *, center: tuple[float, float]) -> float:
    """
    Center to edge

    Parameters
    ----------
    bbox: list[int] | list[float]
        list of [x1, y1, x2, y2]
    image: Image.Image
        the image
    """
    bbox_center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    return dist(center, bbox_center)


def _key_area(bbox: list[T]) -> T:
    """
    Large to small

    Parameters
    ----------
    bbox: list[int] | list[float]
        list of [x1, y1, x2, y2]
    """
    return -bbox_area(bbox)


def _key_right_to_left(bbox: list[T]) -> T:
    """Right to left, by the right edge of [x1, y1, x2, y2]."""
    return -bbox[2]


def _key_top_to_bottom(bbox: list[T]) -> T:
    """Top to bottom, by the top edge of [x1, y1, x2, y2]."""
    return bbox[1]


def sort_bboxes(
    pred: PredictOutput[T], order: int | SortBy = SortBy.NONE
) -> PredictOutput[T]:
    if order == SortBy.NONE or len(pred.bboxes) <= 1:
        return pred

    if order == SortBy.LEFT_TO_RIGHT:
        key = _key_left_to_right
    elif order == SortBy.CENTER_TO_EDGE:
        width, height = pred.preview.size
        center = (width / 2, height / 2)
        key = partial(_key_center_to_edge, center=center)
    elif order == SortBy.AREA:
        key = _key_area
    elif order == SortBy.RIGHT_TO_LEFT:
        # The mirror of left to right: by the right edge.
        key = _key_right_to_left
    elif order == SortBy.TOP_TO_BOTTOM:
        key = _key_top_to_bottom
    elif order == SortBy.AREA_SMALL_TO_LARGE:
        key = bbox_area
    elif order == SortBy.CONFIDENCE:
        # Without one score per box (e.g. a detector that gives none) the
        # order is kept as it is.
        if not pred.confidences or len(pred.confidences) != len(pred.bboxes):
            return pred
        key = None
    else:
        raise RuntimeError

    items = len(pred.bboxes)
    if key is None:
        # Most confident first; equal scores keep the detector's order.
        idx = sorted(range(items), key=lambda i: -pred.confidences[i])
    else:
        idx = sorted(range(items), key=lambda i: key(pred.bboxes[i]))
    pred.bboxes = [pred.bboxes[i] for i in idx]
    pred.masks = [pred.masks[i] for i in idx]
    if pred.confidences:
        pred.confidences = [pred.confidences[i] for i in idx]
    if pred.class_names:
        pred.class_names = [pred.class_names[i] for i in idx]
    return pred


# Filter by ratio
def bbox_ratio(bbox: list[T], orig_area: int) -> float:
    """The share of the image a box takes (0.12 = 12%): the value the "Mask
    min area ratio" and "Mask max area ratio" filter compares."""
    return bbox_area(bbox) / orig_area


def is_in_ratio(bbox: list[T], low: float, high: float, orig_area: int) -> bool:
    # A box can run past the right or bottom edge (MediaPipe faces): a face
    # that fills the picture went over 1.0, the highest maximum, and was dropped.
    return low <= min(bbox_ratio(bbox, orig_area), 1.0) <= high


def bbox_ratio_label(bbox: list[T], image_size: tuple[int, int]) -> str:
    """bbox_ratio as the short percentage the Detection preview writes next to
    a box's number, for a picture of ``image_size`` (width, height). Always one
    decimal, cut down (never rounded up) to a step of the "Mask min/max area
    ratio" sliders (0.001 = 0.1%): a box at 11.68% reads "11.6%". So the value
    read, set as the minimum (11.6% = 0.116), keeps its own box, and set as
    the maximum plus one step (0.117) keeps it too. "100%" for a box as large
    as the picture, "<0.1%" for a box smaller than one step. An empty string
    when it cannot be worked out (a broken box, an empty picture)."""
    try:
        width, height = image_size
        ratio = bbox_ratio(bbox, width * height)
        if not 0 <= ratio < float("inf"):
            return ""
        # The steps of the sliders the box holds: the largest count with
        # steps / 1000 <= ratio, compared as is_in_ratio compares a slider
        # set to that step. ratio * 1000 alone can land a hair on either
        # side of a step (0.116 * 1000 is not always 116), so it is checked.
        steps = int(ratio * 1000)
        while steps / 1000 > ratio:
            steps -= 1
        while (steps + 1) / 1000 <= ratio:
            steps += 1
        if steps == 0:
            text = "<0.1" if ratio > 0 else "0"
        elif steps == 1000:
            text = "100"
        else:
            text = f"{steps // 10}.{steps % 10}"
    except Exception:
        # Cosmetic: the label is then drawn without it.
        return ""
    return text + "%"


def filter_by_ratio(
    pred: PredictOutput[T], low: float, high: float
) -> PredictOutput[T]:
    if not pred.bboxes:
        return pred

    w, h = pred.preview.size
    orig_area = w * h
    items = len(pred.bboxes)
    idx = [i for i in range(items) if is_in_ratio(pred.bboxes[i], low, high, orig_area)]
    pred.bboxes = [pred.bboxes[i] for i in idx]
    pred.masks = [pred.masks[i] for i in idx]
    pred.confidences = [pred.confidences[i] for i in idx]
    if pred.class_names:
        pred.class_names = [pred.class_names[i] for i in idx]
    return pred


def parse_indices(spec: str, n: int) -> list[int] | None:
    """Parse a 1-based selection string into sorted, de-duped 0-based indices
    within ``[0, n)``.

    Accepts comma-, semicolon- or space-separated single numbers and inclusive
    ranges, e.g. ``"1,3,5"``, ``"1 3 5"`` or ``"1-3,5"``. A ``#`` is ignored, so
    the labels drawn on the Detection preview (``"#2"``, ``"#1-#3"``) work too.
    Spaces around a range dash are ignored; tokens that aren't a positive int
    or an ``a-b`` range are skipped; indices outside ``[1, n]`` are dropped.
    Full-width digits and the CJK punctuation an IME types (``"1，3"``,
    ``"1、3"``, ``"1～3"``, ``"1ー3"``, ``"1・3"``) work like their ASCII forms,
    and so does a doubled range dash (``"1--3"``, ``"1——3"``).
    Returns ``None`` when the string contains no usable
    number at all — the caller treats that (and a blank string) as "keep all".
    An in-range parse that resolves to nothing (e.g. only out-of-range numbers)
    returns an empty list, i.e. "keep none".
    """
    seen: set[int] = set()
    order: list[int] = []
    found_any = False
    # An IME may type full-width digits and CJK punctuation: NFKC makes the
    # full-width digits, commas, semicolons, "#", "-" and "~" ASCII, then
    # the tilde, wave dash, hyphen/en/em dashes, minus sign and Japanese
    # long-vowel mark U+30FC become the range dash, and the list comma U+3001
    # and the Japanese middle dot U+30FB separate like ",".
    spec = unicodedata.normalize("NFKC", spec)
    spec = re.sub(r"[~\u301c\u2010-\u2015\u2212\u30fc]", "-", spec)
    # Glue "1 - 3" into "1-3" BEFORE splitting on whitespace, so a spaced range
    # stays a range instead of becoming the two numbers 1 and 3.
    spec = re.sub(r"\s*-\s*", "-", spec.replace("#", ""))
    for tok in re.split(r"[,;\s\u3001\u30fb]+", spec):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok[1:]:  # inclusive range like "2-4" (a leading "-" is not a range)
            a, _, b = tok.partition("-")
            try:
                # A doubled dash ("1--3", or "1——3" as a Chinese IME types it)
                # is still a range: detection numbers are never negative.
                lo, hi = int(a), int(b.lstrip("-"))
            except ValueError:
                continue
            found_any = True
            if lo > hi:
                lo, hi = hi, lo
            # Only existing detections can match. Clip BEFORE iterating so a
            # pasted range such as "1-999999999999" cannot stall generation.
            values: range | tuple[int, ...] = range(max(1, lo), min(n, hi) + 1)
        else:
            try:
                v = int(tok)
            except ValueError:
                continue
            found_any = True
            values = (v,)
        for one in values:
            i = one - 1  # 1-based -> 0-based
            if 0 <= i < n and i not in seen:
                seen.add(i)
                order.append(i)
    if not found_any:
        return None
    return sorted(order)


def filter_by_indices(pred: PredictOutput[T], spec: str) -> PredictOutput[T]:
    """Keep only the detections whose 1-based number appears in ``spec``.

    The numbers refer to the RAW detector order (the order shown by the numbered
    Detection preview), so this must run BEFORE any ratio/top-k/sort step. A
    blank or unparseable spec is a no-op (all detections kept).
    """
    if not spec or not spec.strip() or not pred.bboxes:
        return pred
    keep = parse_indices(spec, len(pred.bboxes))
    if keep is None:  # nothing parseable -> keep all
        return pred
    pred.bboxes = [pred.bboxes[i] for i in keep]
    pred.masks = [pred.masks[i] for i in keep]
    if pred.confidences:
        pred.confidences = [pred.confidences[i] for i in keep]
    if pred.class_names:
        pred.class_names = [pred.class_names[i] for i in keep]
    return pred


def bbox_iou(a: list[T], b: list[T]) -> float:
    """Intersection over union of two [x1, y1, x2, y2] boxes (0.0 to 1.0)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = bbox_area(a) + bbox_area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def filter_overlapping(pred: PredictOutput[T], max_overlap: float) -> PredictOutput[T]:
    """Drop a detection whose box overlaps a more confident one of the same
    class by MORE than ``max_overlap`` (intersection over union), so the same
    face found twice is inpainted once. ``0`` (or less) turns it off.

    Intersection over union, not "share of the smaller box": eyes inside a
    face cover a small part of the face box, so they are kept. Only boxes of
    the same class are compared, because two classes the user asked for (a
    face and a hand on it) are different regions with their own prompts; a
    detector without class names (MediaPipe) counts as one class. Without
    usable confidences, or on a tie, the earlier detection wins. The kept
    detections stay in detector order and every parallel list stays aligned.
    """
    n = len(pred.bboxes)
    if max_overlap <= 0 or n <= 1:
        return pred
    confs = pred.confidences if len(pred.confidences) == n else None
    classes = pred.class_names if len(pred.class_names) == n else None
    order = sorted(range(n), key=lambda i: -confs[i]) if confs else range(n)
    kept: list[int] = []
    for i in order:
        if not any(
            (classes is None or classes[i] == classes[k])
            and bbox_iou(pred.bboxes[i], pred.bboxes[k]) > max_overlap
            for k in kept
        ):
            kept.append(i)
    if len(kept) == n:
        return pred
    keep = sorted(kept)
    pred.bboxes = [pred.bboxes[i] for i in keep]
    pred.masks = [pred.masks[i] for i in keep]
    if confs:
        pred.confidences = [confs[i] for i in keep]
    if classes:
        pred.class_names = [classes[i] for i in keep]
    return pred


def filter_k_largest(pred: PredictOutput[T], k: int = 0) -> PredictOutput[T]:
    if not pred.bboxes or k == 0:
        return pred
    areas = [bbox_area(bbox) for bbox in pred.bboxes]
    # Stable: on a tie the earlier detection wins, as in filter_overlapping.
    idx = sorted(range(len(areas)), key=lambda i: -areas[i])[:k]
    pred.bboxes = [pred.bboxes[i] for i in idx]
    pred.masks = [pred.masks[i] for i in idx]
    pred.confidences = [pred.confidences[i] for i in idx]
    if pred.class_names:
        pred.class_names = [pred.class_names[i] for i in idx]
    return pred


def filter_k_most_confident(pred: PredictOutput[T], k: int = 0) -> PredictOutput[T]:
    if not pred.bboxes or not pred.confidences or k == 0:
        return pred
    # Stable, as above: the MediaPipe landmark detectors give every detection the
    # same score, and their order must stay.
    idx = sorted(range(len(pred.confidences)), key=lambda i: -pred.confidences[i])[:k]
    pred.bboxes = [pred.bboxes[i] for i in idx]
    pred.masks = [pred.masks[i] for i in idx]
    pred.confidences = [pred.confidences[i] for i in idx]
    if pred.class_names:
        pred.class_names = [pred.class_names[i] for i in idx]
    return pred


def filter_k_by(
    pred: PredictOutput[T], k: int = 0, by: str = "Area"
) -> PredictOutput[T]:
    if by == "Area":
        return filter_k_largest(pred, k)
    if by == "Confidence":
        return filter_k_most_confident(pred, k)
    raise RuntimeError


# Merge / Invert
def mask_merge(masks: list[Image.Image]) -> list[Image.Image]:
    arrs = [np.array(m) for m in masks]
    arr = reduce(cv2.bitwise_or, arrs)
    return [Image.fromarray(arr)]


def mask_invert(masks: list[Image.Image]) -> list[Image.Image]:
    return [ImageChops.invert(m) for m in masks]


def mask_merge_invert(
    masks: list[Image.Image], mode: int | MergeInvert | str
) -> list[Image.Image]:
    if isinstance(mode, str):
        mode = MASK_MERGE_INVERT.index(mode)

    if mode == MergeInvert.NONE or not masks:
        return masks

    if mode == MergeInvert.MERGE:
        return mask_merge(masks)

    if mode == MergeInvert.MERGE_INVERT:
        merged = mask_merge(masks)
        return mask_invert(merged)

    raise RuntimeError
