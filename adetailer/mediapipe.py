from __future__ import annotations

import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image, ImageDraw

from adetailer import PredictOutput
from adetailer.classes import FACE_FEATURE_CLASSES, parse_csv
from adetailer.common import (
    create_bbox_from_mask,
    create_mask_from_bbox,
    _short_path,
    _without_folders,
    describe_file,
    say_progress,
)

# --- Model assets (new MediaPipe "tasks" API) -------------------------------
# Recent MediaPipe wheels — notably the Python 3.13 builds Forge Neo ships —
# DROPPED the legacy `solutions` API (FaceMesh / FaceDetection) entirely, leaving
# only the new `tasks` API. So these detectors now run on `tasks` (FaceLandmarker
# / FaceDetector), downloading the small model assets on first use, and fall back
# to the old `solutions` API when it IS still present (older mediapipe on
# Python < 3.13) and the download isn't available — universal-WebUI compat.
_MODEL_DIR = Path(__file__).resolve().parent / "_mediapipe_models"
# (filename, url, min_valid_bytes) — the min size is a floor (~80% of the real
# asset) used to reject truncated / interleaved / corrupt downloads instead of
# caching a >1 KB but broken file forever. Real sizes: .task ~3.76 MB, .tflite
# ~0.23 MB.
_FACE_LANDMARKER_ASSET = (
    "face_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    3_000_000,
)
_FACE_DETECTOR_ASSET = (
    "blaze_face_short_range.tflite",
    "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
    200_000,
)

# Feature -> the FaceLandmarksConnections constant name(s) whose vertices build
# each convex-hull sub-polygon (left+right kept separate so a mask never bridges
# across the face). Same 468/478 FaceMesh topology as the old FACEMESH_* sets.
_FEATURE_TASK_GROUPS: dict[str, list[tuple[str, ...]]] = {
    "eyes": [("FACE_LANDMARKS_LEFT_EYE",), ("FACE_LANDMARKS_RIGHT_EYE",)],
    "mouth": [("FACE_LANDMARKS_LIPS",)],
    "nose": [("FACE_LANDMARKS_NOSE",)],
    "eyebrows": [("FACE_LANDMARKS_LEFT_EYEBROW",), ("FACE_LANDMARKS_RIGHT_EYEBROW",)],
    "face": [("FACE_LANDMARKS_FACE_OVAL",)],
}
# Classes detected only when picked by name, never with an empty selection:
# the iris lies inside "eyes", so "all" would inpaint the eye area twice.
_OPT_IN_FEATURES = frozenset({"iris"})
# "iris", per eye: (iris ring connections, iris centre landmark, eye contour
# connections). The iris points (468-477) exist only in the 478-point tasks
# FaceLandmarker output. The legacy solutions FaceMesh gives 468 points, so
# there, or when the ring constants are missing, the iris is simply not found.
_IRIS_EYES = (
    ("FACE_LANDMARKS_LEFT_IRIS", 473, "FACE_LANDMARKS_LEFT_EYE"),
    ("FACE_LANDMARKS_RIGHT_IRIS", 468, "FACE_LANDMARKS_RIGHT_EYE"),
)
# Old `solutions` FACEMESH_* constant names, for the fallback path.
_FEATURE_SOLUTION_GROUPS: dict[str, list[tuple[str, ...]]] = {
    "eyes": [("FACEMESH_LEFT_EYE",), ("FACEMESH_RIGHT_EYE",)],
    "mouth": [("FACEMESH_LIPS",)],
    "nose": [("FACEMESH_NOSE",)],
    "eyebrows": [("FACEMESH_LEFT_EYEBROW",), ("FACEMESH_RIGHT_EYEBROW",)],
    "face": [("FACEMESH_FACE_OVAL",)],
}
# Hard-coded nose landmark indices (468-point FaceMesh topology, all < 468). Last
# resort when neither the tasks connections nor the solutions FACEMESH_NOSE
# constant is available.
_FACEMESH_NOSE_FALLBACK = frozenset(
    {
        1, 2, 4, 5, 6, 19, 94, 168, 195, 197,  # midline: nasion -> bridge -> tip
        45, 48, 64, 97, 98, 115, 220,  # left ala / wing
        275, 278, 294, 326, 327, 344, 440,  # right ala / wing
    }
)


# The model assets whose download failed in this session.
_DOWNLOAD_FAILED: set[str] = set()
# The incomplete model files that could not be removed, already told.
_STUCK_SAID: set[str] = set()
# The same for those that are large enough but did not load.
_BROKEN_SAID: set[str] = set()
# When each of them was last told as missing: (generation, time.monotonic()).
_MISSING_SAID: dict[str, tuple[str | None, float]] = {}
# Without a WebUI to ask which generation runs, and outside a job (the
# detection preview): one short line a minute.
_MISSING_SAID_EVERY = 60.0


def _generation() -> str | None:
    """The running generation, as the WebUI names it: the time its job began
    (the same for every image of a batch, a new one at each Generate and each
    ADetailer job). Read only if the WebUI has loaded modules.shared itself,
    never imported from here; None outside a WebUI."""
    try:
        return str(sys.modules["modules.shared"].state.job_timestamp)
    except Exception:  # noqa: BLE001
        return None


def _no_job() -> bool:
    """True when the WebUI says that no job runs. The detection preview does
    not begin one, so there the job time is still the one of the last
    generation. False when it cannot be told."""
    try:
        state = sys.modules["modules.shared"].state
        return state.job == "" and state.job_count == 0
    except Exception:  # noqa: BLE001
        return False


def _say_still_missing(name: str) -> None:
    """The short reminder of a model that could not be obtained: once per
    generation and model (once a minute in the detection preview), so a later
    picture without faces and a detector without its model do not look the
    same in the console."""
    generation = _generation()
    now = time.monotonic()
    said = _MISSING_SAID.get(name)
    if said is not None:
        if generation is not None and generation == said[0] and not _no_job():
            return
        if (generation is None or generation == said[0]) and (
            now - said[1] < _MISSING_SAID_EVERY
        ):
            return
    _MISSING_SAID[name] = (generation, now)
    print(
        f"[-] ADetailer: MediaPipe model {name!r} is still missing (see the"
        " message above): without it this detector may find nothing.",
        file=sys.stderr,
    )


def _say_stuck(name: str, dst: Path, *, broken: bool = False) -> None:
    """An incomplete model file (or, with broken, one that did not load) that
    cannot be removed: told once per session and model, then with the short
    reminder."""
    told = _BROKEN_SAID if broken else _STUCK_SAID
    if name in told:
        _say_still_missing(name)
        return
    told.add(name)
    _MISSING_SAID[name] = (_generation(), time.monotonic())
    # As "adetailer/adetailer/_mediapipe_models/<file>", never the full path.
    try:
        short = _short_path(_MODEL_DIR.parent.parent, dst)
    except Exception:  # noqa: BLE001
        short = name
    what = "did not load (damaged or incomplete)" if broken else "is incomplete"
    print(
        f"[-] ADetailer: MediaPipe model file {short!r} {what} and"
        " could not be removed (read-only or in use by another program)."
        " Remove or replace it manually to use this detector.",
        file=sys.stderr,
    )


def _ensure_model(name: str, url: str, min_bytes: int = 1024) -> str | None:
    """Return the local path to a tasks model asset, downloading it on first use.

    Cached under ``adetailer/_mediapipe_models/`` (git-ignored; survives updates).
    Fully guarded — returns None if the file is absent and can't be fetched, so
    the caller degrades to the solutions fallback / an empty result instead of
    crashing. Users can also drop the file into that folder manually.

    ``min_bytes`` is the smallest size a valid asset can be: a cached OR freshly
    downloaded file below it is treated as truncated/corrupt (rejected, not
    installed) so a broken download never gets cached forever.
    """
    dst = _MODEL_DIR / name
    incomplete = False
    try:
        if dst.exists():
            if dst.stat().st_size >= min_bytes:
                # The file is there (again): a later failure is told anew.
                _DOWNLOAD_FAILED.discard(name)
                _STUCK_SAID.discard(name)
                return str(dst)
            # A previously-cached-but-corrupt file: drop it so we re-fetch.
            try:
                dst.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                # Read-only, or held by another program: a download could not
                # take its place either, so none is tried.
                _say_stuck(name, dst)
                return None
            _STUCK_SAID.discard(name)
            incomplete = True
            # A file was there (put by hand, too small): its removal and the
            # failure of the download that follows are told, as the first time.
            _DOWNLOAD_FAILED.discard(name)
        else:
            # No file (a stuck one was removed by hand): a later file that
            # is stuck is told anew.
            _STUCK_SAID.discard(name)
            _BROKEN_SAID.discard(name)
    except Exception:  # noqa: BLE001
        return None
    try:
        _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    except Exception:  # noqa: BLE001
        # An extension folder that this user cannot write to.
        return _not_obtained(name, url)

    # Unique temp name (per process) so two concurrent first-use downloads can't
    # interleave into one shared .part and produce a >min_bytes but corrupt file.
    import os

    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.part")
    ok = False
    # Said only when the file is really fetched: a model already in the
    # folder returned above, without a line.
    # After a failed attempt the next ones (one per image of a batch, without
    # a connection) are tried without this line and without the error line.
    host = urlparse(url).hostname or url
    why = " (the saved copy was incomplete)" if incomplete else ""
    if name not in _DOWNLOAD_FAILED:
        say_progress(
            "[-] ADetailer: trying to download MediaPipe model"
            f" {name!r} from {host}{why}..."
        )
    started = time.monotonic()
    # Prefer requests (robust SSL/proxy handling inside the WebUI); fall back to
    # urllib. The WebUI process has working HTTPS (it downloads the YOLO models
    # the same way).
    try:
        import requests

        with requests.get(url, timeout=(10, 180), stream=True) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    if chunk:
                        f.write(chunk)
        ok = True
    except Exception:  # noqa: BLE001
        try:
            import urllib.request

            urllib.request.urlretrieve(url, tmp)  # noqa: S310
            ok = True
        except Exception:  # noqa: BLE001
            ok = False

    if ok:
        try:
            if tmp.stat().st_size >= min_bytes:
                tmp.replace(dst)
                _DOWNLOAD_FAILED.discard(name)
                say_progress(
                    f"[-] ADetailer: downloaded MediaPipe model {name!r}"
                    f" ({describe_file(str(dst), started)})."
                )
                return str(dst)
        except Exception:  # noqa: BLE001
            pass
    try:
        tmp.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass
    return _not_obtained(name, url)


def _not_obtained(name: str, url: str) -> None:
    """Say, in the console, that a model file could not be had."""
    if name in _DOWNLOAD_FAILED:
        _say_still_missing(name)
        return None
    _DOWNLOAD_FAILED.add(name)
    _MISSING_SAID[name] = (_generation(), time.monotonic())
    # The folder as "adetailer/adetailer/_mediapipe_models", never the full
    # path: it holds the user name, and console lines end up pasted in public
    # bug reports.
    try:
        folder = _short_path(_MODEL_DIR.parent.parent, _MODEL_DIR)
    except Exception:  # noqa: BLE001
        folder = _MODEL_DIR.name
    print(
        f"[-] ADetailer: couldn't obtain MediaPipe model {name!r}. Place it in "
        f"the {folder!r} folder of this extension manually (from {url}) to use"
        " this detector.",
        file=sys.stderr,
    )
    return None


# One FaceLandmarker per (confidence, max_faces) — created lazily and REUSED
# across detect() calls (IMAGE running mode allows it). This avoids reloading the
# ~3.7 MB model (and re-emitting MediaPipe's init logs) for every image in a
# batch. Never closed (a WebUI keeps a couple of these for its lifetime).
_LANDMARKER_CACHE: dict[tuple[float, int], object] = {}


def _discard_model(path: str) -> None:
    """Delete a cached model asset that failed to load (corrupt / truncated but
    over the size floor) so the NEXT run re-downloads it, instead of returning the
    same broken file forever until the user manually clears the folder. Told: the
    file may have been put there by hand, and the image only looks like one without
    a face."""
    name = Path(path).name
    try:
        Path(path).unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        _say_stuck(name, Path(path), broken=True)
        return
    print(
        f"[-] ADetailer: MediaPipe model file {name!r} did not load (damaged or"
        " incomplete), so it was removed. The next detection downloads it again.",
        file=sys.stderr,
    )


def _release_tuple(installed: str) -> tuple[int, int, int]:
    """The numeric release part of a version string, padded to 3 numbers.

    Only the leading "N.N.N" counts: a pre/post/dev suffix ("1.0.0rc1",
    "1.0.0b2", "1.0.0.post1", "1.0.0.dev3") must not change the numbers.
    Gluing the suffix digits onto the last number turned "1.0.0rc1" into
    (1, 0, 1). A pre-release of 1.0.1 ("1.0.1rc1") gives (1, 0, 1) on purpose:
    it already carries the 1.0.1 native bridge, so it stays on the safe side.
    Raises ValueError when the string does not start with a number.
    """
    match = re.match(r"\s*v?(\d+(?:\.\d+)*)", installed)
    if match is None:
        raise ValueError(f"not a version: {installed!r}")
    nums = [int(p) for p in match.group(1).split(".")[:3]]
    nums += [0] * (3 - len(nums))
    return (nums[0], nums[1], nums[2])


@lru_cache(maxsize=1)
def _tasks_api_aborts() -> bool:
    """True when the installed MediaPipe's `tasks` API is known to ABORT the whole
    process on this platform instead of raising a catchable error.

    MediaPipe 1.0.1 (2026-08-14) rebuilt the tasks API on a raw ctypes bridge into
    the native library. On macOS-arm64 that bridge aborts while CREATING a
    FaceDetector / FaceLandmarker, which takes the entire WebUI down with it: a
    native abort is not a Python exception, so the `except Exception` around
    create_from_options below cannot catch it. Evidence: this fork's CI
    (macos-latest, Python 3.10-3.14) was green on mediapipe 1.0.0 and aborts on
    1.0.1 inside FaceDetector.create_from_options, while the identical call on
    Windows + mediapipe 1.0.1 + Python 3.13 completes normally.

    Deliberately narrow — macOS only, mediapipe >= 1.0.1 only. On every other
    platform, and on the 0.10.x line install.py pins, this returns False and the
    detectors behave exactly as before.
    """
    if sys.platform != "darwin":
        return False
    try:
        from importlib.metadata import version

        installed = version("mediapipe")
        current = _release_tuple(installed)
    except Exception:  # noqa: BLE001
        return False
    if current < (1, 0, 1):
        return False
    print(
        f"[-] ADetailer: MediaPipe {installed} aborts the process on macOS when"
        " creating a face detector, so the MediaPipe detectors are disabled to"
        " keep the WebUI alive. Install a supported build with:"
        ' pip install "mediapipe<1.0"',
        file=sys.stderr,
    )
    return True


# Set once the console has said that MediaPipe cannot be loaded.
_UNAVAILABLE_REPORTED = False


def _report_mediapipe_unavailable(exc: BaseException) -> None:
    """Say once per session that MediaPipe cannot be loaded (not installed, or
    a broken install): the detectors then find nothing, which otherwise looked
    exactly like an image without a face."""
    global _UNAVAILABLE_REPORTED
    if _UNAVAILABLE_REPORTED:
        return
    _UNAVAILABLE_REPORTED = True
    # Windows names the full path of a library that does not load.
    detail = _without_folders(str(exc))
    reason = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    msg = (
        f"[-] ADetailer: MediaPipe could not be loaded ({reason}), so the"
        " MediaPipe detectors may find nothing until it is"
        " fixed (reinstall mediapipe in the WebUI's environment)."
    )
    try:
        # ASCII only, so a console in a legacy code page can print it.
        print(msg.encode("ascii", "backslashreplace").decode("ascii"), file=sys.stderr)
    except Exception:  # noqa: BLE001
        pass


def _native_library_error() -> BaseException | None:
    """The error that keeps MediaPipe's native library from loading, if any.

    Current MediaPipe wheels load that library only when a detector is created,
    so a library that cannot load passes the import above and makes
    create_from_options fail, just like a corrupt model asset. Called only after
    such a failure, to tell the two apart. Older wheels load their native code
    at import (already reported there) and have no such loader: None."""
    try:
        import importlib

        bindings = importlib.import_module(
            "mediapipe.tasks.python.core.mediapipe_c_bindings"
        )
        load = bindings.load_raw_library
    except Exception:  # noqa: BLE001
        return None
    try:
        load()  # the same call create_from_options makes first
    except Exception as e:  # noqa: BLE001
        return e
    return None


def _get_face_landmarker(confidence: float, max_faces: int):
    key = (round(float(confidence), 3), int(max_faces))
    if key in _LANDMARKER_CACHE:
        return _LANDMARKER_CACHE[key]
    if _tasks_api_aborts():
        return None
    try:
        from mediapipe.tasks.python import BaseOptions, vision
    except Exception as e:  # noqa: BLE001
        _report_mediapipe_unavailable(e)
        return None
    path = _ensure_model(*_FACE_LANDMARKER_ASSET)
    if not path:
        return None
    try:
        # Bytes, not the path: on Windows MediaPipe's native loader cannot open
        # a path with a non-ASCII character (e.g. an accented user name).
        landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=Path(path).read_bytes()),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=int(max_faces),
                min_face_detection_confidence=float(confidence),
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
        )
    except Exception:  # noqa: BLE001
        err = _native_library_error()
        if err is not None:  # MediaPipe itself cannot run: keep the asset
            _report_mediapipe_unavailable(err)
            return None
        _discard_model(path)  # corrupt asset -> re-download next time
        return None
    _LANDMARKER_CACHE[key] = landmarker
    return landmarker


# One FaceDetector per confidence — cached and reused for the same reason as the
# landmarker above (IMAGE mode is stateless per detect(), so a batch of images
# reuses one detector instead of reloading blaze_face + re-logging per image).
_DETECTOR_CACHE: dict[float, object] = {}


def _get_face_detector(confidence: float):
    key = round(float(confidence), 3)
    if key in _DETECTOR_CACHE:
        return _DETECTOR_CACHE[key]
    if _tasks_api_aborts():
        return None
    try:
        from mediapipe.tasks.python import BaseOptions, vision
    except Exception as e:  # noqa: BLE001
        _report_mediapipe_unavailable(e)
        return None
    path = _ensure_model(*_FACE_DETECTOR_ASSET)
    if not path:
        return None
    try:
        # Bytes, not the path (non-ASCII paths, see _get_face_landmarker).
        detector = vision.FaceDetector.create_from_options(
            vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_buffer=Path(path).read_bytes()),
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=float(confidence),
            )
        )
    except Exception:  # noqa: BLE001
        err = _native_library_error()
        if err is not None:  # MediaPipe itself cannot run: keep the asset
            _report_mediapipe_unavailable(err)
            return None
        _discard_model(path)  # corrupt asset -> re-download next time
        return None
    _DETECTOR_CACHE[key] = detector
    return detector


def _run_face_mesh(
    image: Image.Image, confidence: float, max_faces: int = 20
) -> list[np.ndarray]:
    """Detect faces and return one ``(N, 2)`` int array of pixel-space landmark
    points per face. Prefers the tasks FaceLandmarker; falls back to the legacy
    solutions FaceMesh when tasks isn't usable. Empty list if neither works."""
    w, h = image.size
    arr = np.array(image)

    landmarker = _get_face_landmarker(confidence, max_faces)
    if landmarker is not None:
        try:
            import mediapipe as mp

            res = landmarker.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
            )
        except Exception:  # noqa: BLE001
            res = None
        if res is not None:
            faces = getattr(res, "face_landmarks", None) or []
            return [
                np.array([[p.x * w, p.y * h] for p in face], dtype=int)
                for face in faces
            ]

    # Legacy solutions fallback (older mediapipe that still ships `solutions`).
    try:
        import mediapipe as mp

        mp_face_mesh = mp.solutions.face_mesh
        with mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=max_faces,
            min_detection_confidence=confidence,
        ) as face_mesh:
            pred = face_mesh.process(arr)
        if pred.multi_face_landmarks is None:
            return []
        return [
            np.array([[lm.x * w, lm.y * h] for lm in f.landmark], dtype=int)
            for f in pred.multi_face_landmarks
        ]
    except Exception:  # noqa: BLE001
        return []


@lru_cache(maxsize=8)
def _feature_indices(feature: str) -> tuple[tuple[int, ...], ...]:
    """Vertex-index tuples, one per convex-hull sub-polygon of ``feature``
    (e.g. "eyes" -> (left_eye_idx, right_eye_idx)). Topology-constant, so this is
    cached. Source order: tasks FaceLandmarksConnections -> solutions FACEMESH_*
    -> hard-coded nose. Sub-polygons with < 3 unique points are dropped."""
    polys: list[tuple[int, ...]] = []

    # 1) tasks connections (present on modern mediapipe)
    conns = None
    try:
        from mediapipe.tasks.python import vision

        conns = vision.FaceLandmarksConnections
    except Exception:  # noqa: BLE001
        conns = None
    if conns is not None:
        for subgroup in _FEATURE_TASK_GROUPS.get(feature, []):
            verts: set[int] = set()
            for name in subgroup:
                group = getattr(conns, name, None)
                if group:
                    for c in group:
                        verts.add(int(c.start))
                        verts.add(int(c.end))
            if len(verts) >= 3:
                polys.append(tuple(sorted(verts)))
        if polys:
            return tuple(polys)

    # 2) legacy solutions constants
    try:
        import mediapipe as mp

        mp_face_mesh = mp.solutions.face_mesh
        for subgroup in _FEATURE_SOLUTION_GROUPS.get(feature, []):
            arrs: list[np.ndarray] = []
            for name in subgroup:
                group = getattr(mp_face_mesh, name, None)
                if group is not None:
                    arrs.append(np.array(list(group)).flatten())
            if arrs:
                idx = np.unique(np.concatenate(arrs))
                if idx.size >= 3:
                    polys.append(tuple(int(v) for v in idx))
        if polys:
            return tuple(polys)
    except Exception:  # noqa: BLE001
        pass

    # 3) hard-coded nose (last resort)
    if feature == "nose":
        return (tuple(sorted(_FACEMESH_NOSE_FALLBACK)),)
    return ()


@lru_cache(maxsize=1)
def _iris_parts() -> tuple[tuple[tuple[int, ...], int, tuple[int, ...]], ...]:
    """Per eye with an iris ring: (ring indices, centre index, eye contour
    indices, () when the contour constant is missing). Empty when the tasks
    FaceLandmarksConnections or its iris constants are not available."""
    try:
        from mediapipe.tasks.python import vision

        conns = vision.FaceLandmarksConnections
    except Exception:  # noqa: BLE001
        return ()

    def verts(name: str) -> tuple[int, ...]:
        found: set[int] = set()
        for c in getattr(conns, name, None) or []:
            found.add(int(c.start))
            found.add(int(c.end))
        return tuple(sorted(found))

    parts = []
    for ring_name, centre, eye_name in _IRIS_EYES:
        ring = verts(ring_name)
        if ring:
            parts.append((ring, centre, verts(eye_name)))
    return tuple(parts)


def _iris_masks(points: np.ndarray, size: tuple[int, int]) -> list[Image.Image]:
    """One mask per eye: a circle over the whole iris (centre = the iris centre
    landmark, else the mean of the ring; radius = mean distance to the ring),
    cut to the eye contour so a half-closed eyelid is left alone; none for a
    closed or almost closed eye. The whole circle when the contour constant
    is missing. Landmarks past the count (468-point
    solutions output) are skipped, so the iris is then simply not found."""
    n_pts = points.shape[0]
    out: list[Image.Image] = []
    for ring_idx, centre_idx, eye_idx in _iris_parts():
        ring = points[[i for i in ring_idx if i < n_pts]].astype(float)
        if not len(ring):
            continue
        centre = (
            points[centre_idx].astype(float) if centre_idx < n_pts else ring.mean(0)
        )
        radius = float(np.linalg.norm(ring - centre, axis=1).mean())
        cx, cy = centre
        mask = Image.new("L", size, "black")
        ImageDraw.Draw(mask).ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius), fill="white"
        )
        if eye_idx:
            eye = [i for i in eye_idx if i < n_pts]
            hull = (
                cv2.convexHull(points[eye]).reshape(-1).tolist()
                if len(eye) >= 3
                else []
            )
            # A closed eye (its contour a line, < 3 hull points) has no iris
            # to show, and an almost closed one too: no mask, rather than the
            # circle on the eyelid.
            if len(hull) < 6:
                continue
            # Almost closed: the opening above the iris centre is under 20%
            # of the iris, or under 15% of the circle is left. That share is
            # drawn 4x larger, around the circle only, so the edge rows PIL
            # fills whole do not count as an open eye.
            xy = np.array(hull, dtype=float).reshape(-1, 2)
            # The opening is measured across the eye, not down the image
            # column: the contour is turned around the iris centre so the
            # line through its two farthest points (the eye corners) lies flat.
            far = np.linalg.norm(xy[:, None] - xy[None], axis=2)
            a, b = np.unravel_index(int(far.argmax()), far.shape)
            dx, dy = xy[b] - xy[a]
            if dx < 0 or (dx == 0 and dy < 0):
                dx, dy = -dx, -dy
            ang = np.arctan2(dy, dx)
            rot = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
            flat = (xy - centre) @ rot.T + centre
            ys = []
            for (x0, y0), (x1, y1) in zip(flat, np.roll(flat, -1, axis=0)):
                if min(x0, x1) <= cx <= max(x0, x1):
                    if x0 == x1:
                        ys += [y0, y1]
                    else:
                        ys.append(y0 + (cx - x0) * (y1 - y0) / (x1 - x0))
            if not ys or max(ys) - min(ys) < 0.2 * 2 * radius:
                continue
            k = 4
            ox, oy = cx - radius - 1, cy - radius - 1
            side = int(np.ceil((2 * radius + 2) * k)) + 1

            def big_xy(x: float, y: float, ox=ox, oy=oy, k=k) -> tuple[float, float]:
                # A pixel's centre, 4x larger, in the box around the circle.
                return ((x - ox) * k + k / 2, (y - oy) * k + k / 2)

            big_circle = Image.new("L", (side, side), "black")
            ImageDraw.Draw(big_circle).ellipse(
                (*big_xy(cx - radius, cy - radius), *big_xy(cx + radius, cy + radius)),
                fill="white",
            )
            big_eye = Image.new("L", (side, side), "black")
            ImageDraw.Draw(big_eye).polygon(
                [big_xy(x, y) for x, y in xy], fill="white"
            )
            big = np.array(big_circle) > 0
            if np.count_nonzero(big & (np.array(big_eye) > 0)) < 0.15 * np.count_nonzero(big):
                continue
            eye_mask = Image.new("L", size, "black")
            ImageDraw.Draw(eye_mask).polygon(hull, fill="white")
            cut = np.minimum(np.array(mask), np.array(eye_mask))
            mask = Image.fromarray(cut)
        out.append(mask)
    return out


def _hull_polys(points: np.ndarray, feature: str) -> list[list[int]]:
    """Convex-hull outlines (flat [x0,y0,x1,y1,...]) for ``feature`` on one face's
    landmark ``points``. Skips indices past the landmark count (468-vs-478 drift)
    and sub-polygons with < 3 points."""
    n_pts = points.shape[0]
    out: list[list[int]] = []
    for idx_tuple in _feature_indices(feature):
        idx = np.array(idx_tuple, dtype=int)
        idx = idx[idx < n_pts]
        if idx.size < 3:
            continue
        flat = cv2.convexHull(points[idx]).reshape(-1).tolist()
        # A face so small that every landmark of this feature rounds to the same
        # pixel yields a 1-point hull; ImageDraw.polygon() would raise on < 2
        # points. Drop it so only this sub-polygon is skipped, never the whole
        # image's result (each flat point is 2 coords -> need >= 6 for a triangle).
        if len(flat) >= 6:
            out.append(flat)
    return out


def _import_mediapipe_without_sounddevice() -> None:
    """Import MediaPipe the first time without its optional `sounddevice` import.

    MediaPipe's audio tasks import `sounddevice` when it is installed, and that
    import starts PortAudio: on Windows it interrupted audio playing in other
    programs and listed python.exe as using the microphone (upstream issue
    #508). ADetailer uses no audio, and MediaPipe handles a missing
    `sounddevice` (its audio recorder then raises only when used). So it is
    blocked during this import only, and the previous state is put back at
    once, so other extensions can still import it afterwards. Nothing changes
    when MediaPipe or `sounddevice` is already imported. Errors are left to the
    detectors, which import MediaPipe again and report them."""
    if "mediapipe" in sys.modules or "sounddevice" in sys.modules:
        return
    sys.modules["sounddevice"] = None  # type: ignore[assignment]  # import -> ImportError
    try:
        import mediapipe  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    finally:
        if sys.modules.get("sounddevice", False) is None:
            del sys.modules["sounddevice"]


def mediapipe_predict(
    model_type: str,
    image: Image.Image,
    confidence: float = 0.3,
    classes: str = "",
    exclude_classes: str = "",
) -> PredictOutput:
    mapping = {
        "mediapipe_face_short": lambda img, conf: mediapipe_face_detection(0, img, conf),
        "mediapipe_face_full": lambda img, conf: mediapipe_face_detection(1, img, conf),
        "mediapipe_face_mesh": mediapipe_face_mesh,
        "mediapipe_face_mesh_eyes_only": mediapipe_face_mesh_eyes_only,
        "mediapipe_face_features": lambda img, conf: mediapipe_face_features(
            img, conf, classes=classes, exclude_classes=exclude_classes
        ),
    }
    if model_type in mapping:
        try:
            _import_mediapipe_without_sounddevice()
            # MediaPipe takes RGB data only; Gradio 4 hands a GIF over as a
            # palette or grayscale image, which then found nothing.
            if image.mode != "RGB":
                image = image.convert("RGB")
            return mapping[model_type](image, confidence)
        except Exception:  # noqa: BLE001
            return PredictOutput()
    msg = f"[-] ADetailer: Invalid mediapipe model type: {model_type}, Available: {list(mapping.keys())!r}"
    raise RuntimeError(msg)


def _unclamp_edge_boxes(detector, arr: np.ndarray, bboxes: list[list[float]]) -> None:
    """Fit the box of a face cut by the left or top edge to its visible part.

    The tasks FaceDetector clamps such a box's origin to 0 but keeps its full
    width and height, so the box slid past the face onto the neck or the
    background. Detect once more on a copy padded with black on those sides,
    where the whole face fits, and take the matching face's box, shifted back
    and starting at the edge the face is cut by. Other boxes, and an edge box
    without a match, are left as they are."""
    pad_l = int(max((b[2] - b[0] for b in bboxes if b[0] <= 0), default=0))
    pad_t = int(max((b[3] - b[1] for b in bboxes if b[1] <= 0), default=0))
    if pad_l <= 0 and pad_t <= 0:
        return
    try:
        import mediapipe as mp

        padded = np.ascontiguousarray(
            np.pad(arr, ((pad_t, 0), (pad_l, 0), (0, 0)), mode="constant")
        )
        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=padded))
        found = []
        for d in res.detections:
            bb = d.bounding_box
            x1 = float(bb.origin_x) - pad_l
            y1 = float(bb.origin_y) - pad_t
            found.append([x1, y1, x1 + float(bb.width), y1 + float(bb.height)])
    except Exception:  # noqa: BLE001
        return
    for i, (x1, y1, x2, y2) in enumerate(bboxes):
        if x1 > 0 and y1 > 0:
            continue
        # A re-detected face cut by the same edge (give or take a tenth of the
        # box) whose visible part's centre lies in this box (a face more than
        # half outside has its full centre outside the image); the one nearest
        # its centre.
        best = None
        for f in found:
            cx, cy = (max(f[0], 0) + f[2]) / 2, (max(f[1], 0) + f[3]) / 2
            if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                continue
            if (x1 <= 0 and f[0] > (x2 - x1) / 10) or (
                y1 <= 0 and f[1] > (y2 - y1) / 10
            ):
                continue  # another face that is not cut by that edge
            dist = (cx - (x1 + x2) / 2) ** 2 + (cy - (y1 + y2) / 2) ** 2
            if best is None or dist < best[0]:
                best = (dist, f)
        if best is not None:
            f = best[1]
            # Still touching the edge the detector saw the face cut by, and
            # inside the image: the re-detected box of a face that fills the
            # frame can run past the far edge, and with an area ratio over 1.0
            # the "Mask max area ratio" filter dropped the face.
            bboxes[i] = [
                0.0 if x1 <= 0 else max(f[0], 0.0),
                0.0 if y1 <= 0 else max(f[1], 0.0),
                min(f[2], float(arr.shape[1])),
                min(f[3], float(arr.shape[0])),
            ]


def _clip_boxes(bboxes: list[list[float]], size: tuple[int, int]) -> None:
    """Keep the boxes inside the image. The part of a face past an edge counted
    in its area: for "Dynamic denoise by area", the largest faces ("Mask only
    the top k", the sorting) and "Mask max area ratio"."""
    width, height = size
    for box in bboxes:
        box[0::2] = [min(max(x, 0.0), float(width)) for x in box[0::2]]
        box[1::2] = [min(max(y, 0.0), float(height)) for y in box[1::2]]


def mediapipe_face_detection(
    model_type: int, image: Image.Image, confidence: float = 0.3
) -> PredictOutput[float]:
    """Face bounding-box detector. Uses the tasks FaceDetector (blaze short-range;
    the tasks API ships only that model, so both short/full map to it), falling
    back to the legacy solutions FaceDetection with ``model_selection`` when
    available."""
    img_width, img_height = image.size
    arr = np.array(image)

    # --- tasks FaceDetector (preferred) ---
    detections = None
    detector = _get_face_detector(confidence)
    if detector is not None:
        try:
            import mediapipe as mp

            res = detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
            )
            detections = res.detections
        except Exception:  # noqa: BLE001
            detections = None

    if detections is not None:
        bboxes = []
        confidences = []
        for d in detections:
            bb = d.bounding_box
            x1 = float(bb.origin_x)
            y1 = float(bb.origin_y)
            bboxes.append([x1, y1, x1 + float(bb.width), y1 + float(bb.height)])
            confidences.append(
                float(d.categories[0].score) if getattr(d, "categories", None) else 1.0
            )
        if not bboxes:
            return PredictOutput()
        _unclamp_edge_boxes(detector, arr, bboxes)
        _clip_boxes(bboxes, image.size)
        masks = create_mask_from_bbox(bboxes, image.size)
        preview = draw_preview(image.convert("RGB").copy(), bboxes, masks)
        return PredictOutput(
            bboxes=bboxes, masks=masks, confidences=confidences, preview=preview
        )

    # --- legacy solutions fallback ---
    try:
        import mediapipe as mp

        mp_face_detection = mp.solutions.face_detection
        draw_util = mp.solutions.drawing_utils
        with mp_face_detection.FaceDetection(
            model_selection=model_type, min_detection_confidence=confidence
        ) as face_detector:
            pred = face_detector.process(arr)
        if pred.detections is None:
            return PredictOutput()
        preview_array = arr.copy()
        bboxes = []
        confidences = []
        for detection in pred.detections:
            draw_util.draw_detection(preview_array, detection)
            bbox = detection.location_data.relative_bounding_box
            x1 = bbox.xmin * img_width
            y1 = bbox.ymin * img_height
            x2 = x1 + bbox.width * img_width
            y2 = y1 + bbox.height * img_height
            # `solutions` Detection.score is a repeated-float container: take the
            # scalar so confidences stays a list[float] (matches the tasks path).
            score = detection.score
            confidences.append(float(score[0]) if len(score) else 1.0)
            bboxes.append([x1, y1, x2, y2])
        _clip_boxes(bboxes, image.size)
        masks = create_mask_from_bbox(bboxes, image.size)
        return PredictOutput(
            bboxes=bboxes,
            masks=masks,
            confidences=confidences,
            preview=Image.fromarray(preview_array),
        )
    except Exception:  # noqa: BLE001
        return PredictOutput()


def mediapipe_face_mesh(
    image: Image.Image, confidence: float = 0.3
) -> PredictOutput[int]:
    """Whole-face detector: one convex-hull mask over all landmarks per face."""
    faces = _run_face_mesh(image, confidence)
    if not faces:
        return PredictOutput()

    masks: list[Image.Image] = []
    confidences: list[float] = []
    for points in faces:
        hull = cv2.convexHull(points).reshape(-1).tolist()
        mask = Image.new("L", image.size, "black")
        if len(hull) >= 6:  # need >= 3 points, else polygon() raises
            ImageDraw.Draw(mask).polygon(hull, fill="white")
        if mask.getbbox() is None:
            continue
        masks.append(mask)
        confidences.append(1.0)  # FaceMesh gives no per-face score

    if not masks:
        return PredictOutput()
    bboxes = create_bbox_from_mask(masks, image.size)
    preview = draw_preview(image.convert("RGB").copy(), bboxes, masks)
    return PredictOutput(
        bboxes=bboxes, masks=masks, confidences=confidences, preview=preview
    )


def mediapipe_face_mesh_eyes_only(
    image: Image.Image, confidence: float = 0.3
) -> PredictOutput[int]:
    """Eyes-only detector: one mask (left+right eye hulls) per face."""
    faces = _run_face_mesh(image, confidence)
    if not faces:
        return PredictOutput()

    masks: list[Image.Image] = []
    confidences: list[float] = []
    for points in faces:
        mask = Image.new("L", image.size, "black")
        draw = ImageDraw.Draw(mask)
        for hull in _hull_polys(points, "eyes"):
            draw.polygon(hull, fill="white")
        if mask.getbbox() is None:
            continue
        masks.append(mask)
        confidences.append(1.0)

    if not masks:
        return PredictOutput()
    bboxes = create_bbox_from_mask(masks, image.size)
    preview = draw_preview(image.convert("RGB").copy(), bboxes, masks)
    return PredictOutput(
        bboxes=bboxes, masks=masks, confidences=confidences, preview=preview
    )


def mediapipe_face_features(
    image: Image.Image,
    confidence: float = 0.3,
    classes: str = "",
    exclude_classes: str = "",
) -> PredictOutput[int]:
    """Multi-class facial-feature detector: one precise landmark-group mask per
    detected face per REQUESTED feature class (eyes, mouth, nose, eyebrows,
    face, iris). ``class_names`` is parallel to bboxes/masks, so the CLASSES
    filter, Auto class-guard, sequential passes and the combined
    Detection-Preview labels all light up. Empty include selection means ALL
    features except the opt-in "iris", which gives one mask per eye."""
    requested = {c.casefold() for c in parse_csv(classes)}
    excluded = {c.casefold() for c in parse_csv(exclude_classes)}
    wanted = [
        f
        for f in FACE_FEATURE_CLASSES
        if (f in requested if requested else f not in _OPT_IN_FEATURES)
        and f not in excluded
    ]
    if not wanted:
        return PredictOutput()

    faces = _run_face_mesh(image, confidence)
    if not faces:
        return PredictOutput()

    bboxes: list[list[int]] = []
    masks: list[Image.Image] = []
    confidences: list[float] = []
    class_names: list[str] = []

    for points in faces:
        for feature in wanted:
            if feature == "iris":
                # One mask per eye, so "Position (left to right)" with [SEP]
                # can prompt each eye on its own; Merge joins them again.
                feature_masks = _iris_masks(points, image.size)
            else:
                mask = Image.new("L", image.size, "black")
                draw = ImageDraw.Draw(mask)
                for hull in _hull_polys(points, feature):
                    draw.polygon(hull, fill="white")
                feature_masks = [mask]
            for mask in feature_masks:
                # Per-mask bbox keeps all four lists strictly parallel: a feature
                # that produced no polygon yields an all-black mask -> getbbox()
                # None -> dropped together with its conf/class, never desyncing.
                bbox = mask.getbbox()
                if bbox is None:
                    continue
                bboxes.append(list(bbox))
                masks.append(mask)
                confidences.append(1.0)  # FaceMesh gives no per-part score
                class_names.append(feature)

    if not masks:
        return PredictOutput()

    preview = draw_preview(
        image.convert("RGB").copy(), bboxes, masks, class_names=class_names
    )
    return PredictOutput(
        bboxes=bboxes,
        masks=masks,
        confidences=confidences,
        class_names=class_names,
        preview=preview,
    )


def draw_preview(
    preview: Image.Image,
    bboxes: list[list[int]],
    masks: list[Image.Image],
    class_names: list[str] | None = None,
) -> Image.Image:
    red = Image.new("RGB", preview.size, "red")
    for mask in masks:
        masked = Image.composite(red, preview, mask)
        preview = Image.blend(preview, masked, 0.25)

    draw = ImageDraw.Draw(preview)
    for i, bbox in enumerate(bboxes):
        draw.rectangle(bbox, outline="red", width=2)
        if class_names and i < len(class_names):
            draw.text((bbox[0] + 2, bbox[1] + 2), class_names[i], fill="red")

    return preview
