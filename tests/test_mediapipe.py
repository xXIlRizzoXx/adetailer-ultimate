import io
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image, ImageDraw

from adetailer import mediapipe as detector
from adetailer.mediapipe import mediapipe_predict


@pytest.mark.integration
@pytest.mark.parametrize(
    "model_name",
    [
        "mediapipe_face_short",
        "mediapipe_face_full",
        "mediapipe_face_mesh",
        "mediapipe_face_mesh_eyes_only",
        "mediapipe_face_features",
    ],
)
def test_mediapipe(sample_image2: Image.Image, model_name: str):
    result = mediapipe_predict(model_name, sample_image2)
    if result.preview is None:
        # mediapipe_predict swallows every failure and returns an empty result, so
        # asserting only "if preview is not None" made this test pass silently on a
        # completely broken MediaPipe stack — a green run proved nothing. Skipping
        # keeps the suite green where MediaPipe genuinely cannot run, but says so
        # out loud in the pytest summary instead of hiding it as a pass.
        pytest.skip(f"{model_name}: MediaPipe returned no result in this environment")

    assert len(result.bboxes) > 0
    assert len(result.masks) > 0
    assert len(result.confidences) > 0
    assert len(result.bboxes) == len(result.masks) == len(result.confidences)


@pytest.mark.parametrize(
    ("platform", "version", "expected"),
    [
        ("darwin", "0.10.35", False),
        ("darwin", "1.0.0", False),
        ("darwin", "1.0.1", True),
        ("darwin", "1.1.0", True),
        # Pre/post/dev suffixes must not be glued onto the last number:
        # "1.0.0rc1" used to parse as (1, 0, 1) and wrongly disable MediaPipe.
        ("darwin", "1.0.0rc1", False),
        ("darwin", "1.0.0a1", False),
        ("darwin", "1.0.0b2", False),
        ("darwin", "1.0.0.dev3", False),
        ("darwin", "1.0.0.post1", False),
        ("darwin", "0.10.35rc9", False),
        ("darwin", "1.0", False),
        ("darwin", "1.0.1rc1", True),
        ("darwin", "1.0.1.post1", True),
        ("darwin", "not-a-version", False),
        ("win32", "1.0.1", False),
        ("linux", "1.0.1", False),
    ],
)
def test_tasks_api_platform_guard(monkeypatch, platform, version, expected):
    # Bypass the memoized wrapper so platform fixtures cannot pollute later tests.
    monkeypatch.setattr(detector, "sys", SimpleNamespace(platform=platform, stderr=None))
    monkeypatch.setattr("importlib.metadata.version", lambda _: version)
    assert detector._tasks_api_aborts.__wrapped__() is expected


def test_unsafe_tasks_api_never_downloads_or_constructs_detector(monkeypatch):
    monkeypatch.setattr(detector, "_tasks_api_aborts", lambda: True)
    monkeypatch.setattr(detector, "_LANDMARKER_CACHE", {})
    monkeypatch.setattr(detector, "_DETECTOR_CACHE", {})
    download = Mock(side_effect=AssertionError("Unsafe detector must not initialize"))
    monkeypatch.setattr(detector, "_ensure_model", download)
    assert detector._get_face_detector(0.3) is None
    assert detector._get_face_landmarker(0.3, 1) is None
    download.assert_not_called()


@pytest.mark.parametrize(
    ("include", "exclude", "expected"),
    [
        ("", "", ["eyes", "mouth", "nose", "eyebrows", "face"]),
        ("mouth,eyes", "", ["eyes", "mouth"]),
        ("", "eyes,mouth", ["nose", "eyebrows", "face"]),
        ("MOUTH", "mouth", []),
    ],
)
def test_face_features_filters_keep_masks_and_labels_aligned(
    monkeypatch, include, exclude, expected
):
    monkeypatch.setattr(detector, "_run_face_mesh", lambda *_: [object()])
    monkeypatch.setattr(
        detector, "_hull_polys", lambda *_: [[(2, 2), (8, 2), (8, 8), (2, 8)]]
    )
    result = detector.mediapipe_face_features(
        Image.new("RGB", (12, 12)), classes=include, exclude_classes=exclude
    )
    assert result.class_names == expected
    assert len(result.bboxes) == len(result.masks) == len(result.confidences) == len(expected)
    assert all(mask.getbbox() == tuple(box) for mask, box in zip(result.masks, result.bboxes))


@pytest.mark.parametrize(
    ("include", "expected"), [("hands", []), ("eye,lips", []), ("eyes,Hand", ["eyes"])]
)
def test_face_features_find_nothing_for_names_they_do_not_have(
    monkeypatch, capsys, include, expected
):
    # As the README says: unlike a YOLO model, which ignores such a name and
    # detects every class, the face features detect nothing for it, silently.
    mesh = Mock(return_value=[object()])
    monkeypatch.setattr(detector, "_run_face_mesh", mesh)
    monkeypatch.setattr(
        detector, "_hull_polys", lambda *_: [[(2, 2), (8, 2), (8, 8), (2, 8)]]
    )
    result = detector.mediapipe_face_features(Image.new("RGB", (12, 12)), classes=include)
    assert result.class_names == expected
    assert mesh.called is bool(expected)
    assert capsys.readouterr().out == ""


def _fake_tasks_api(seen):
    """A fake `mediapipe.tasks.python` whose loader, like MediaPipe's native one
    on Windows, cannot open a model asset by a path with non-ASCII characters."""

    class BaseOptions:
        def __init__(self, model_asset_path=None, model_asset_buffer=None):
            seen["path"], seen["buffer"] = model_asset_path, model_asset_buffer

    def create_from_options(options):
        path = seen["path"]
        if path is not None and not str(path).isascii():
            raise FileNotFoundError(f"Unable to open file at {path}")
        return object()

    factory = SimpleNamespace(create_from_options=create_from_options)
    vision = SimpleNamespace(
        FaceDetector=factory,
        FaceLandmarker=factory,
        FaceDetectorOptions=seen.update,
        FaceLandmarkerOptions=seen.update,
        RunningMode=SimpleNamespace(IMAGE=0),
    )
    return SimpleNamespace(BaseOptions=BaseOptions, vision=vision)


@pytest.mark.parametrize("which", ["detector", "landmarker"])
def test_model_asset_in_non_ascii_folder_loads_and_is_kept(
    monkeypatch, tmp_path, which
):
    # A WebUI installed under a user or folder name with an accented or CJK
    # character: the asset failed to load, was deleted as "corrupt" and was
    # downloaded again on every call, while nothing was ever detected.
    asset = tmp_path / "café_日本" / "model.bin"
    asset.parent.mkdir()
    asset.write_bytes(b"x" * 4096)
    seen = {}
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", _fake_tasks_api(seen))
    monkeypatch.setattr(detector, "_tasks_api_aborts", lambda: False)
    monkeypatch.setattr(detector, "_ensure_model", lambda *_: str(asset))
    monkeypatch.setattr(detector, "_DETECTOR_CACHE", {})
    monkeypatch.setattr(detector, "_LANDMARKER_CACHE", {})

    if which == "detector":
        assert detector._get_face_detector(0.3) is not None
        assert seen["min_detection_confidence"] == 0.3
    else:
        assert detector._get_face_landmarker(0.3, 20) is not None
        assert seen["min_face_detection_confidence"] == 0.3
    assert asset.exists()
    assert seen["buffer"] == asset.read_bytes()


@pytest.mark.parametrize("which", ["detector", "landmarker"])
def test_a_detector_already_made_is_used_again_only_at_its_own_confidence(
    monkeypatch, tmp_path, which
):
    # With the confidence left out of what the cache asks for, a tab at 0.7
    # got the detector of the tab at 0.3 before it, and no test looked.
    asset = tmp_path / "model.bin"
    asset.write_bytes(b"x")
    seen = {}
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", _fake_tasks_api(seen))
    _fresh_detectors(monkeypatch)
    monkeypatch.setattr(detector, "_ensure_model", lambda *_: str(asset))
    get, option = {
        "detector": (detector._get_face_detector, "min_detection_confidence"),
        "landmarker": (
            lambda confidence: detector._get_face_landmarker(confidence, 20),
            "min_face_detection_confidence",
        ),
    }[which]

    low = get(0.3)
    assert seen[option] == 0.3
    high = get(0.7)
    assert seen[option] == 0.7
    assert high is not low
    assert get(0.3) is low
    assert get(0.7) is high


def test_the_landmarker_already_made_is_not_used_for_another_number_of_faces(
    monkeypatch, tmp_path
):
    asset = tmp_path / "model.bin"
    asset.write_bytes(b"x")
    seen = {}
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", _fake_tasks_api(seen))
    _fresh_detectors(monkeypatch)
    monkeypatch.setattr(detector, "_ensure_model", lambda *_: str(asset))

    one = detector._get_face_landmarker(0.3, 1)
    assert detector._get_face_landmarker(0.3, 20) is not one
    assert seen["num_faces"] == 20
    assert detector._get_face_landmarker(0.3, 1) is one


def _block_mediapipe(monkeypatch):
    """Make every `import mediapipe...` fail, as with MediaPipe missing or broken."""
    for name in [k for k in sys.modules if k == "mediapipe" or k.startswith("mediapipe.")]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "mediapipe", None)


def _fresh_detectors(monkeypatch):
    monkeypatch.setattr(detector, "_tasks_api_aborts", lambda: False)
    monkeypatch.setattr(detector, "_LANDMARKER_CACHE", {})
    monkeypatch.setattr(detector, "_DETECTOR_CACHE", {})
    monkeypatch.setattr(detector, "_UNAVAILABLE_REPORTED", False)


# The face landmarker models and the face detector models report the error
# each from their own loader: a session with only one family, and a mixed one
# that still reports it once.
_REPORT_SESSIONS = [
    ("mediapipe_face_mesh", "mediapipe_face_mesh_eyes_only", "mediapipe_face_features"),
    ("mediapipe_face_short", "mediapipe_face_full"),
    (
        "mediapipe_face_mesh",
        "mediapipe_face_mesh",
        "mediapipe_face_short",
        "mediapipe_face_features",
    ),
]


@pytest.mark.parametrize("models", _REPORT_SESSIONS)
def test_mediapipe_that_cannot_be_loaded_is_reported_once(monkeypatch, capsys, models):
    # With MediaPipe missing or broken, every MediaPipe detector found nothing
    # and the console only said "nothing detected", exactly as for an image
    # without a face. It still finds nothing and never crashes, but says why.
    _block_mediapipe(monkeypatch)
    _fresh_detectors(monkeypatch)
    download = Mock(side_effect=AssertionError("no model download without MediaPipe"))
    monkeypatch.setattr(detector, "_ensure_model", download)

    image = Image.new("RGB", (64, 64))
    for model in models:
        result = mediapipe_predict(model, image)
        assert result.preview is None
        assert result.bboxes == []

    err = capsys.readouterr().err
    assert err.count("MediaPipe could not be loaded") == 1
    assert "ModuleNotFoundError" in err
    download.assert_not_called()


def test_missing_model_asset_is_not_reported_as_a_broken_mediapipe(
    monkeypatch, capsys
):
    # MediaPipe loads but its model asset cannot be obtained (the download code
    # says so itself), and the legacy `solutions` API is gone, as in current
    # MediaPipe: this is not a MediaPipe that cannot be loaded.
    monkeypatch.setitem(sys.modules, "mediapipe", ModuleType("mediapipe"))
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", _fake_tasks_api({}))
    _fresh_detectors(monkeypatch)
    monkeypatch.setattr(detector, "_ensure_model", lambda *_: None)

    image = Image.new("RGB", (64, 64))
    for model in ("mediapipe_face_mesh", "mediapipe_face_short"):
        assert mediapipe_predict(model, image).bboxes == []
    assert "could not be loaded" not in capsys.readouterr().err


def test_mediapipe_load_error_prints_on_a_legacy_code_page(monkeypatch):
    # The reason can name a file or folder with non-Latin characters; on a
    # console in a legacy code page the line must still print.
    out = io.TextIOWrapper(
        io.BytesIO(), encoding="cp1252", errors="strict", write_through=True
    )
    monkeypatch.setattr(sys, "stderr", out)
    monkeypatch.setattr(detector, "_UNAVAILABLE_REPORTED", False)

    detector._report_mediapipe_unavailable(ImportError("DLL load failed: \u9854"))

    assert b"MediaPipe could not be loaded (ImportError: DLL load failed: \\u9854)" in (
        out.buffer.getvalue()
    )


def _native_library_api(monkeypatch, load_raw_library, create_error=None):
    """A MediaPipe laid out like 0.10.3x: the import is pure Python and the
    native library loads only when create_from_options calls
    ``mediapipe_c_bindings.load_raw_library()``."""
    bindings = ModuleType("mediapipe.tasks.python.core.mediapipe_c_bindings")
    bindings.load_raw_library = load_raw_library

    def create_from_options(options):
        load_raw_library()
        if create_error is not None:
            raise create_error
        return object()

    api = _fake_tasks_api({})
    api.vision.FaceDetector = SimpleNamespace(create_from_options=create_from_options)
    api.vision.FaceLandmarker = api.vision.FaceDetector
    monkeypatch.setitem(sys.modules, "mediapipe", ModuleType("mediapipe"))
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", api)
    monkeypatch.setitem(sys.modules, bindings.__name__, bindings)
    _fresh_detectors(monkeypatch)


def _model_assets(monkeypatch, tmp_path):
    """Both model assets already downloaded; returns {name: path}."""
    assets = {}
    for name, _url, _min in (
        detector._FACE_LANDMARKER_ASSET,
        detector._FACE_DETECTOR_ASSET,
    ):
        assets[name] = tmp_path / name
        assets[name].write_bytes(b"x" * 4096)
    monkeypatch.setattr(detector, "_ensure_model", lambda name, *_: str(assets[name]))
    return assets


@pytest.mark.parametrize("models", _REPORT_SESSIONS)
def test_mediapipe_native_library_that_cannot_load_is_reported_and_keeps_assets(
    monkeypatch, tmp_path, capsys, models
):
    # Current MediaPipe imports fine and loads its native library only when a
    # detector is created. When that library could not load, every detector
    # found nothing without a word, and the valid model assets were deleted as
    # corrupt and downloaded again at every detection.
    def load_raw_library(signatures=()):
        msg = "Could not find module 'libmediapipe.dll' (or one of its dependencies)"
        raise FileNotFoundError(msg)

    _native_library_api(monkeypatch, load_raw_library)
    assets = _model_assets(monkeypatch, tmp_path)

    image = Image.new("RGB", (64, 64))
    for model in models:
        result = mediapipe_predict(model, image)
        assert result.preview is None
        assert result.bboxes == []

    err = capsys.readouterr().err
    assert err.count("MediaPipe could not be loaded") == 1
    assert "FileNotFoundError" in err
    assert "libmediapipe" in err
    assert all(path.exists() for path in assets.values())


@pytest.mark.parametrize("which", ["detector", "landmarker"])
@pytest.mark.parametrize("bindings", ["current", "older wheel"])
def test_corrupt_model_asset_is_still_discarded_and_not_reported(
    monkeypatch, tmp_path, capsys, which, bindings
):
    # The native library loads but the asset does not: it is still deleted so
    # that the next detection downloads it again, and MediaPipe itself is not
    # reported as broken. Older wheels have no native loader to ask.
    _native_library_api(
        monkeypatch, lambda signatures=(): object(), ValueError("corrupt model")
    )
    if bindings == "older wheel":
        monkeypatch.setitem(
            sys.modules, "mediapipe.tasks.python.core.mediapipe_c_bindings", None
        )
    assets = _model_assets(monkeypatch, tmp_path)

    if which == "detector":
        assert detector._get_face_detector(0.3) is None
        name = detector._FACE_DETECTOR_ASSET[0]
    else:
        assert detector._get_face_landmarker(0.3, 20) is None
        name = detector._FACE_LANDMARKER_ASSET[0]
    assert not assets[name].exists()
    assert "could not be loaded" not in capsys.readouterr().err


def _broken_asset(monkeypatch, tmp_path, which):
    """A saved model file large enough but damaged, read by the real
    _ensure_model, without a connection: (file, one detection)."""
    model_dir = tmp_path / "some user" / "adetailer" / "adetailer" / "_mediapipe_models"
    model_dir.mkdir(parents=True)
    _native_library_api(
        monkeypatch, lambda signatures=(): object(), ValueError("corrupt model")
    )
    monkeypatch.setattr(detector, "_MODEL_DIR", model_dir)
    monkeypatch.setattr(detector, "_DOWNLOAD_FAILED", set())
    monkeypatch.setattr(detector, "_MISSING_SAID", {})
    monkeypatch.setattr(detector, "_STUCK_SAID", set())
    monkeypatch.setattr(detector, "_BROKEN_SAID", set(), raising=False)
    asked = _fake_requests(monkeypatch, error=OSError("unreachable"))
    asset, model = {
        "detector": (detector._FACE_DETECTOR_ASSET, "mediapipe_face_short"),
        "landmarker": (detector._FACE_LANDMARKER_ASSET, "mediapipe_face_mesh"),
    }[which]
    placed = model_dir / asset[0]
    placed.write_bytes(b"x" * asset[2])
    image = Image.new("RGB", (64, 64))

    def detect():
        assert mediapipe_predict(model, image).bboxes == []

    return placed, detect, asked


@pytest.mark.parametrize("which", ["detector", "landmarker"])
def test_a_damaged_model_file_is_not_removed_in_silence(
    monkeypatch, tmp_path, capsys, which
):
    # A file put by hand, damaged but as large as a real one: it was deleted
    # without a line, and the image looked like one without a face.
    placed, detect, asked = _broken_asset(monkeypatch, tmp_path, which)

    detect()

    captured = capsys.readouterr()
    assert not placed.exists()
    assert captured.err == (
        f"[-] ADetailer: MediaPipe model file {placed.name!r} did not load"
        " (damaged or incomplete), so it was removed. The next detection"
        " downloads it again.\n"
    )
    assert captured.out == ""
    assert asked == []
    # The next one: the download, told as for any missing file.
    detect()
    captured = capsys.readouterr()
    assert "trying to download MediaPipe model" in captured.out
    assert "couldn't obtain MediaPipe model" in captured.err
    assert "did not load" not in captured.err


@pytest.mark.parametrize("which", ["detector", "landmarker"])
def test_a_damaged_model_file_that_cannot_be_removed_is_told_once(
    monkeypatch, tmp_path, capsys, which
):
    # Read-only or held by another program: every image looked like one
    # without a face, for good, without a line.
    placed, detect, asked = _broken_asset(monkeypatch, tmp_path, which)
    state = _fake_webui_job(monkeypatch, "20260101100000")
    locked = [True]
    unlink = detector.Path.unlink

    def no_unlink(self, *args, **kwargs):
        if locked[0] and self.name == placed.name:
            raise PermissionError(13, "Permission denied", str(self))
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(detector.Path, "unlink", no_unlink)
    told = (
        "[-] ADetailer: MediaPipe model file"
        f" 'adetailer/adetailer/_mediapipe_models/{placed.name}' did not load"
        " (damaged or incomplete) and could not be removed (read-only or in"
        " use by another program). Remove or replace it manually to use this"
        " detector.\n"
    )

    for n in range(3):
        detect()
        assert capsys.readouterr().err == (told if n == 0 else "")
    # The next generation: the short reminder, once.
    state.job_timestamp = "20260101100500"
    for n in range(2):
        detect()
        err = capsys.readouterr().err
        assert err.count("is still missing") == (1 if n == 0 else 0)
        assert "did not load" not in err
    assert placed.exists()
    assert asked == []

    # Taken out by hand, then another damaged copy: told anew.
    locked[0] = False
    placed.unlink()
    detect()
    capsys.readouterr()
    placed.write_bytes(b"x" * 4_000_000)
    locked[0] = True
    detect()
    assert capsys.readouterr().err == told


class _ClampingFaceDetector:
    """A stub tasks FaceDetector for a 200x200 image and one face per entry of
    ``faces`` (true x, y, width, height, score). Like MediaPipe's, it clamps the
    origin of a face cut by the left or top edge to 0 and keeps the full width
    and height. On a padded copy it finds the faces shifted by the padding
    (and by ``jitter``, as a real detector's boxes move a little), finds nothing
    (``padded="none"``) or fails (``padded="raise"``)."""

    def __init__(self, faces, padded="find", jitter=(0, 0)):
        self.faces, self.padded, self.calls = faces, padded, 0
        self.jitter = jitter

    def detect(self, data):
        self.calls += 1
        pad_y, pad_x = data.shape[0] - 200, data.shape[1] - 200
        if pad_x or pad_y:
            if self.padded == "raise":
                msg = "detect failed"
                raise RuntimeError(msg)
            if self.padded == "none":
                return SimpleNamespace(detections=[])
            pad_x, pad_y = pad_x + self.jitter[0], pad_y + self.jitter[1]
        return SimpleNamespace(
            detections=[
                SimpleNamespace(
                    bounding_box=SimpleNamespace(
                        origin_x=max(0, x + pad_x),
                        origin_y=max(0, y + pad_y),
                        width=w,
                        height=h,
                    ),
                    categories=[SimpleNamespace(score=score)],
                )
                for x, y, w, h, score in self.faces
            ]
        )


def _run_face_short(monkeypatch, stub):
    fake_mp = ModuleType("mediapipe")
    fake_mp.Image = lambda image_format, data: data
    fake_mp.ImageFormat = SimpleNamespace(SRGB="srgb")
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    def get_detector(confidence):
        assert confidence == 0.4
        return stub

    monkeypatch.setattr(detector, "_get_face_detector", get_detector)
    return mediapipe_predict("mediapipe_face_short", Image.new("RGB", (200, 200)), 0.4)


@pytest.mark.parametrize(
    ("faces", "expected"),
    [
        # cut by the left edge
        ([(-40, 50, 100, 100, 0.9)], [[0, 50, 60, 150]]),
        # cut by the top edge
        ([(50, -30, 100, 100, 0.9)], [[50, 0, 150, 70]]),
        # cut by both
        ([(-20, -30, 100, 100, 0.9)], [[0, 0, 80, 70]]),
        # more than half outside: the centre of the full face is outside too
        ([(-60, 50, 100, 100, 0.9)], [[0, 50, 40, 150]]),
        ([(50, -70, 100, 100, 0.9)], [[50, 0, 150, 30]]),
        ([(-60, -60, 100, 100, 0.9)], [[0, 0, 40, 40]]),
        # two faces cut by the left edge, each keeps its own box
        (
            [(-40, 10, 80, 80, 0.9), (-10, 110, 60, 60, 0.8)],
            [[0, 10, 40, 90], [0, 110, 50, 170]],
        ),
    ],
)
def test_face_box_cut_by_the_left_or_top_edge_fits_the_visible_face(
    monkeypatch, faces, expected
):
    # The box of such a face slid past it (onto the neck or the background) by
    # the part outside the image, and that area was inpainted with the face.
    stub = _ClampingFaceDetector(faces)
    result = _run_face_short(monkeypatch, stub)
    assert result.bboxes == expected
    assert result.confidences == [face[4] for face in faces]
    assert [m.getbbox() for m in result.masks] == [
        (x1, y1, x2 + 1, y2 + 1) for x1, y1, x2, y2 in expected
    ]
    assert result.preview is not None
    assert stub.calls == 2


def test_face_box_cut_by_the_left_edge_and_touching_the_top_fits_the_face(
    monkeypatch,
):
    # The box touches both edges, so it is matched on both, but the face is cut
    # only by the left one: a re-detected box a few pixels lower still matches,
    # and the box still reaches the top edge the detector saw the face touch.
    stub = _ClampingFaceDetector([(-40, 0, 100, 100, 0.9)], jitter=(0, 3))
    result = _run_face_short(monkeypatch, stub)
    assert result.bboxes == [[0, 0, 60, 103]]
    assert stub.calls == 2


def test_a_face_box_never_runs_past_the_image(monkeypatch):
    # The part of a face past the right or bottom edge counted in its area:
    # such a face was the largest one and got the weakest denoise.
    from adetailer.common import PredictOutput

    stub = _ClampingFaceDetector([(150, 20, 80, 80, 0.7), (20, 160, 60, 60, 0.6)])
    result = _run_face_short(monkeypatch, stub)
    assert isinstance(result, PredictOutput)
    assert result.bboxes == [[150, 20, 200, 100], [20, 160, 80, 200]]


def test_face_boxes_away_from_the_left_and_top_edges_are_unchanged(monkeypatch):
    # Inside the image, or cut by the right or bottom edge: one detection, and
    # the box ends at that edge.
    faces = [(40, 50, 60, 60, 0.8), (150, 20, 80, 80, 0.7), (20, 160, 60, 60, 0.6)]
    stub = _ClampingFaceDetector(faces)
    result = _run_face_short(monkeypatch, stub)
    assert result.bboxes == [
        [40, 50, 100, 110],
        [150, 20, 200, 100],
        [20, 160, 80, 200],
    ]
    assert result.confidences == [0.8, 0.7, 0.6]
    assert stub.calls == 1


def test_a_face_that_fills_the_frame_past_its_far_edges_is_kept(monkeypatch):
    from adetailer.mask import filter_by_ratio

    stub = _ClampingFaceDetector([(4, 6, 205, 205, 0.9)])
    result = _run_face_short(monkeypatch, stub)
    assert result.bboxes == [[4, 6, 200, 200]]
    assert filter_by_ratio(result, 0.0, 1.0).bboxes == [[4, 6, 200, 200]]
    # A lower maximum still leaves it out.
    assert filter_by_ratio(result, 0.0, 0.9).bboxes == []


class _GrowingFaceDetector(_ClampingFaceDetector):
    """Like _ClampingFaceDetector, but on the padded copy, where the whole face
    fits, it sees the face larger (``grown``: true x, y, width, height), as the
    real detector does with a face that fills the frame."""

    def __init__(self, face, grown):
        super().__init__([face])
        self.grown = grown

    def detect(self, data):
        if data.shape[:2] != (200, 200):
            self.faces = [(*self.grown, 0.9)]
        return super().detect(data)


@pytest.mark.parametrize(
    ("face", "grown"),
    [
        # cut by the top edge, re-detected past the bottom one
        ((20, 0, 180, 180, 0.9), (0, -20, 200, 230)),
        # cut by the left edge, re-detected past the right one
        ((0, 20, 180, 180, 0.9), (-20, 0, 230, 200)),
    ],
)
def test_frame_filling_edge_face_box_stays_inside_the_image(
    monkeypatch, face, grown
):
    # The fitted box ran past the far edge of the image: its area ratio went
    # over 1.0, the highest "Mask max area ratio", and the face was dropped.
    from adetailer.mask import filter_by_ratio

    stub = _GrowingFaceDetector(face, grown)
    result = _run_face_short(monkeypatch, stub)
    assert result.bboxes == [[0, 0, 200, 200]]
    assert stub.calls == 2
    assert filter_by_ratio(result, 0.0, 1.0).bboxes == [[0, 0, 200, 200]]


@pytest.mark.parametrize("padded", ["find", "none", "raise"])
def test_edge_face_box_falls_back_to_the_detector_box(monkeypatch, padded):
    # A face inside the image stays as it is, in its place and with its score,
    # and is not taken for the edge face although it lies in the edge face's
    # box; when the padded copy finds no match or fails, the edge box is kept.
    faces = [(40, 50, 60, 60, 0.8), (-40, 50, 100, 100, 0.9)]
    result = _run_face_short(monkeypatch, _ClampingFaceDetector(faces, padded))
    edge = [0, 50, 60, 150] if padded == "find" else [0, 50, 100, 150]
    assert result.bboxes == [[40, 50, 100, 110], edge]
    assert result.confidences == [0.8, 0.9]
    assert len(result.masks) == 2


@pytest.mark.parametrize(
    ("model", "target"),
    [
        ("mediapipe_face_short", "mediapipe_face_detection"),
        ("mediapipe_face_full", "mediapipe_face_detection"),
        ("mediapipe_face_mesh", "mediapipe_face_mesh"),
        ("mediapipe_face_mesh_eyes_only", "mediapipe_face_mesh_eyes_only"),
        ("mediapipe_face_features", "mediapipe_face_features"),
    ],
)
def test_every_mediapipe_detector_gets_an_rgb_image(monkeypatch, model, target):
    # On Gradio 4 WebUIs a GIF dropped into the Detection preview arrives as a
    # palette ("P") image. An RGB image is handed over as it is.
    seen = []

    def fake(*args, **kwargs):
        seen.extend(a for a in args if isinstance(a, Image.Image))
        return detector.PredictOutput()

    monkeypatch.setattr(detector, target, fake)
    mediapipe_predict(model, Image.new("P", (16, 8)))
    assert [(img.mode, img.size) for img in seen] == [("RGB", (16, 8))]

    rgb = Image.new("RGB", (16, 8))
    mediapipe_predict(model, rgb)
    assert seen[1] is rgb


@pytest.mark.parametrize("mode", ["P", "L", "RGBA"])
def test_face_in_a_gif_or_grayscale_image_is_detected(monkeypatch, mode):
    # MediaPipe takes only 3-channel RGB data and refused the 2-D array of a
    # palette or grayscale image, so every MediaPipe detector found nothing.
    stub = _ClampingFaceDetector([(40, 50, 60, 60, 0.8)])
    fake_mp = ModuleType("mediapipe")

    def mp_image(image_format, data):
        if data.ndim != 3 or data.shape[2] != 3:
            msg = "Pixel data size is too small"
            raise ValueError(msg)
        return data

    fake_mp.Image = mp_image
    fake_mp.ImageFormat = SimpleNamespace(SRGB="srgb")
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    monkeypatch.setattr(detector, "_get_face_detector", lambda *_: stub)

    image = Image.new("RGB", (200, 200), "white").convert(mode)
    result = mediapipe_predict("mediapipe_face_short", image)
    assert result.bboxes == [[40, 50, 100, 110]]
    assert result.confidences == [0.8]
    assert result.preview is not None


# MediaPipe's audio tasks import `sounddevice` when it is installed, and that
# import starts PortAudio: on Windows it interrupted audio in other programs
# and listed python.exe as using the microphone (upstream issue #508).
_MEDIAPIPE_INIT = """
try:
    import sounddevice
except ImportError:  # what MediaPipe's audio recorder does
    sounddevice = None
{extra}
"""


@pytest.fixture
def audio_packages(tmp_path, monkeypatch):
    """A fake `mediapipe` that imports `sounddevice` like the real one, and a
    fake `sounddevice`, both importable from tmp_path; any loaded copy is
    hidden for the test and put back afterwards."""
    names = ("mediapipe", "sounddevice")
    saved = {
        k: v
        for k, v in sys.modules.items()
        if any(k == n or k.startswith(n + ".") for n in names)
    }
    for k in saved:
        del sys.modules[k]
    monkeypatch.syspath_prepend(str(tmp_path))
    _fresh_detectors(monkeypatch)
    monkeypatch.setattr(
        detector, "_ensure_model", Mock(side_effect=AssertionError("no download"))
    )
    (tmp_path / "sounddevice.py").write_text("PORTAUDIO_STARTED = True\n")

    def write_mediapipe(extra=""):
        (tmp_path / "mediapipe").mkdir(exist_ok=True)
        (tmp_path / "mediapipe" / "__init__.py").write_text(
            _MEDIAPIPE_INIT.format(extra=extra)
        )

    yield write_mediapipe
    for k in [
        k for k in sys.modules if any(k == n or k.startswith(n + ".") for n in names)
    ]:
        del sys.modules[k]
    sys.modules.update(saved)


@pytest.mark.parametrize("model", ["mediapipe_face_short", "mediapipe_face_mesh"])
def test_mediapipe_is_imported_without_starting_sounddevice(audio_packages, model):
    audio_packages()

    mediapipe_predict(model, Image.new("RGB", (8, 8)))

    assert "mediapipe" in sys.modules
    assert sys.modules["mediapipe"].sounddevice is None
    assert "sounddevice" not in sys.modules
    # Not left blocked: another extension can still import it afterwards.
    import sounddevice

    assert sounddevice.PORTAUDIO_STARTED


def test_sounddevice_already_imported_by_another_extension_is_left_alone(
    audio_packages,
):
    audio_packages()
    import sounddevice

    mediapipe_predict("mediapipe_face_short", Image.new("RGB", (8, 8)))

    assert sys.modules["sounddevice"] is sounddevice
    assert sys.modules["mediapipe"].sounddevice is sounddevice


def test_mediapipe_that_fails_to_import_does_not_leave_sounddevice_blocked(
    audio_packages, capsys
):
    audio_packages(extra="raise RuntimeError('broken mediapipe')")

    # The error is left to the detectors, which report it.
    detector._import_mediapipe_without_sounddevice()

    assert "mediapipe" not in sys.modules
    assert "sounddevice" not in sys.modules
    import sounddevice

    assert sounddevice.PORTAUDIO_STARTED
    # The whole detector still finds nothing and says why, as before.
    del sys.modules["sounddevice"]
    result = mediapipe_predict("mediapipe_face_short", Image.new("RGB", (8, 8)))
    assert result.bboxes == []
    assert "broken mediapipe" in capsys.readouterr().err


def test_face_features_iris_is_the_last_class():
    # Appended at the end: the order of the five older classes (dropdown,
    # sequential passes, saved presets) stays as it was.
    from adetailer.classes import (
        FACE_FEATURE_CLASSES,
        MEDIAPIPE_FACE_FEATURES_MODEL,
        get_model_class_names,
    )

    expected = ["eyes", "mouth", "nose", "eyebrows", "face", "iris"]
    assert expected == FACE_FEATURE_CLASSES
    assert get_model_class_names(MEDIAPIPE_FACE_FEATURES_MODEL) == expected


def _square(box):
    mask = Image.new("L", (32, 24), "black")
    mask.paste(255, box)
    return mask


@pytest.mark.parametrize(
    ("include", "exclude", "expected"),
    [
        # No class picked: the five classes of before, never the iris, so the
        # eye area is not inpainted twice.
        ("", "", ["eyes", "mouth", "nose", "eyebrows", "face"]),
        ("", "face", ["eyes", "mouth", "nose", "eyebrows"]),
        # Picked by name: one iris mask per eye; the eyes stay one mask.
        ("iris", "", ["iris", "iris"]),
        ("eyes,iris", "", ["eyes", "iris", "iris"]),
        ("IRIS", "iris", []),
    ],
)
def test_face_features_iris_is_opt_in_with_one_mask_per_eye(
    monkeypatch, include, exclude, expected
):
    monkeypatch.setattr(detector, "_run_face_mesh", lambda *_: [object()])
    monkeypatch.setattr(
        detector,
        "_hull_polys",
        lambda *_: [[2, 2, 8, 2, 8, 8, 2, 8], [20, 2, 26, 2, 26, 8, 20, 8]],
    )
    monkeypatch.setattr(
        detector,
        "_iris_masks",
        lambda *_: [_square((3, 3, 7, 7)), _square((21, 3, 25, 7))],
    )
    result = detector.mediapipe_face_features(
        Image.new("RGB", (32, 24)), classes=include, exclude_classes=exclude
    )
    assert result.class_names == expected
    assert len(result.bboxes) == len(result.masks) == len(result.confidences) == len(expected)
    assert all(mask.getbbox() == tuple(box) for mask, box in zip(result.masks, result.bboxes))
    iris = [box for box, name in zip(result.bboxes, result.class_names) if name == "iris"]
    if iris:
        assert iris == [[3, 3, 7, 7], [21, 3, 25, 7]]


def _fake_connections(monkeypatch, **groups):
    """A fake `mediapipe` whose tasks FaceLandmarksConnections has only the
    given groups (name -> list of (start, end)) and no legacy solutions."""
    conns = SimpleNamespace(
        **{
            name: [SimpleNamespace(start=a, end=b) for a, b in pairs]
            for name, pairs in groups.items()
        }
    )
    vision = ModuleType("mediapipe.tasks.python.vision")
    vision.FaceLandmarksConnections = conns
    python = ModuleType("mediapipe.tasks.python")
    python.vision = vision
    tasks = ModuleType("mediapipe.tasks")
    tasks.python = python
    mp = ModuleType("mediapipe")
    mp.tasks = tasks
    for name, module in {
        "mediapipe": mp,
        "mediapipe.tasks": tasks,
        "mediapipe.tasks.python": python,
        "mediapipe.tasks.python.vision": vision,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    detector._feature_indices.cache_clear()
    cache = getattr(detector, "_iris_parts", None)
    if cache is not None:
        cache.cache_clear()


_LEFT_EYE = [(263, 249), (249, 390), (390, 373), (373, 263)]
_RIGHT_EYE = [(33, 7), (7, 163), (163, 144), (144, 33)]
_LEFT_IRIS = [(474, 475), (475, 476), (476, 477), (477, 474)]
_RIGHT_IRIS = [(469, 470), (470, 471), (471, 472), (472, 469)]
_ALL_GROUPS = {
    "FACE_LANDMARKS_LEFT_EYE": _LEFT_EYE,
    "FACE_LANDMARKS_RIGHT_EYE": _RIGHT_EYE,
    "FACE_LANDMARKS_LEFT_IRIS": _LEFT_IRIS,
    "FACE_LANDMARKS_RIGHT_IRIS": _RIGHT_IRIS,
}


@pytest.fixture
def _clean_feature_cache():
    def clear():
        detector._feature_indices.cache_clear()
        cache = getattr(detector, "_iris_parts", None)
        if cache is not None:
            cache.cache_clear()

    clear()
    yield
    clear()


def _half_closed_eyes(count=478):
    """A fake face: two flat eye openings (12 px high) over irises of radius
    10, as in a half-closed eye. Image left: the face's right eye."""
    points = np.zeros((count, 2), dtype=int)
    for dx, eye, ring, centre in (
        (0, (33, 7, 163, 144), (469, 470, 471, 472), 468),
        (60, (263, 249, 390, 373), (474, 475, 476, 477), 473),
    ):
        cx, cy = 30 + dx, 50
        eye_xy = ((cx - 20, cy), (cx, cy - 6), (cx + 20, cy), (cx, cy + 6))
        ring_xy = ((cx + 10, cy), (cx, cy - 10), (cx - 10, cy), (cx, cy + 10))
        for i, xy in (*zip(eye, eye_xy), *zip(ring, ring_xy), (centre, (cx, cy))):
            if i < count:
                points[i] = xy
    return points


def _iris_result(monkeypatch, groups, points):
    _fake_connections(monkeypatch, **groups)
    monkeypatch.setattr(detector, "_run_face_mesh", lambda *_: [points])
    return detector.mediapipe_face_features(Image.new("RGB", (128, 100)), classes="iris")


def _eye_area(cx):
    area = Image.new("L", (128, 100), "black")
    ImageDraw.Draw(area).polygon(
        [(cx - 20, 50), (cx, 44), (cx + 20, 50), (cx, 56)], fill="white"
    )
    return np.array(area) > 0


@pytest.mark.usefixtures("_clean_feature_cache")
def test_iris_parts_pair_each_ring_with_its_centre_and_eye(monkeypatch):
    _fake_connections(monkeypatch, **_ALL_GROUPS)
    assert detector._iris_parts() == (
        ((474, 475, 476, 477), 473, (249, 263, 373, 390)),
        ((469, 470, 471, 472), 468, (7, 33, 144, 163)),
    )


@pytest.mark.usefixtures("_clean_feature_cache")
def test_iris_mask_covers_the_iris_but_never_leaves_the_eye(monkeypatch):
    result = _iris_result(monkeypatch, _ALL_GROUPS, _half_closed_eyes())
    assert result.class_names == ["iris", "iris"]
    assert len(result.masks) == len(result.bboxes) == 2
    for mask, box in zip(result.masks, result.bboxes):
        cx = 90 if box[0] > 64 else 30
        arr = np.array(mask) > 0
        assert arr[50, cx]  # the iris centre
        assert arr[50, cx - 9]
        assert arr[50, cx + 9]  # the iris edge, left and right
        # A circle, not the diamond through the 4 ring points: the area
        # between two ring points is covered too.
        assert arr[47, cx + 8]
        # Cut to the eye opening: nothing on the eyelids.
        assert not (arr & ~_eye_area(cx)).any()
        assert list(mask.getbbox()) == box


@pytest.mark.usefixtures("_clean_feature_cache")
def test_iris_mask_is_the_whole_circle_without_the_eye_contour(monkeypatch):
    groups = {k: v for k, v in _ALL_GROUPS.items() if "IRIS" in k}
    result = _iris_result(monkeypatch, groups, _half_closed_eyes())
    assert result.class_names == ["iris", "iris"]
    for mask, box in zip(result.masks, result.bboxes):
        cx = 90 if box[0] > 64 else 30
        arr = np.array(mask) > 0
        assert arr[50, cx]
        assert arr[42, cx]
        assert arr[58, cx]  # above and below the lids
        assert arr[45, cx + 6]  # inside the circle, outside the diamond
        assert mask.getbbox() == (cx - 10, 40, cx + 11, 61)


def _eyes_open(points, half_height):
    # The eye openings of _half_closed_eyes, `half_height` px above and below
    # the centre line (0 = a closed eye, its contour on one row).
    out = points.copy()
    for eye in ((33, 7, 163, 144), (263, 249, 390, 373)):
        out[eye[1], 1] = 50 - half_height
        out[eye[3], 1] = 50 + half_height
    return out


@pytest.mark.usefixtures("_clean_feature_cache")
@pytest.mark.parametrize(
    ("half_height", "found"),
    [
        (0, 0),  # closed: no circle on the eyelid
        (1, 0),  # almost closed: under 15% of the circle left
        (3, 2),  # open enough: one iris per eye
        (6, 2),
    ],
)
def test_iris_mask_of_a_closed_or_almost_closed_eye(monkeypatch, half_height, found):
    points = _eyes_open(_half_closed_eyes(), half_height)
    result = _iris_result(monkeypatch, _ALL_GROUPS, points)
    assert result.class_names == ["iris"] * found
    assert len(result.masks) == len(result.bboxes) == found


def _flat_lid_eyes(radius, top, bottom):
    # Whole-pixel landmarks: two eye openings with flat lids on rows `top`
    # and `bottom`, over irises of `radius` centred on row 50.
    points = np.zeros((478, 2), dtype=int)
    for dx, eye, ring, centre in (
        (0, (33, 7, 163, 144), (469, 470, 471, 472), 468),
        (60, (263, 249, 390, 373), (474, 475, 476, 477), 473),
    ):
        cx, cy = 30 + dx, 50
        eye_xy = ((cx - 20, top), (cx + 20, top), (cx + 20, bottom), (cx - 20, bottom))
        ring_xy = (
            (cx + radius, cy), (cx, cy - radius), (cx - radius, cy), (cx, cy + radius)
        )
        for i, xy in (*zip(eye, eye_xy), *zip(ring, ring_xy), (centre, (cx, cy))):
            points[i] = xy
    return points


@pytest.mark.usefixtures("_clean_feature_cache")
@pytest.mark.parametrize(
    ("radius", "top", "bottom", "found"),
    [
        # Lids 1 px apart (radius 8) or 2 px apart (radius 10): the rows PIL
        # fills whole on the lids are no open eye, so no mask.
        (8, 50, 51, 0),
        (8, 49, 51, 0),
        (10, 49, 51, 0),
        # Half open and open: one iris per eye.
        (8, 46, 54, 2),
        (8, 40, 60, 2),
    ],
)
def test_iris_mask_of_an_eye_with_flat_lids(monkeypatch, radius, top, bottom, found):
    result = _iris_result(monkeypatch, _ALL_GROUPS, _flat_lid_eyes(radius, top, bottom))
    assert result.class_names == ["iris"] * found
    assert len(result.masks) == len(result.bboxes) == found


def _tilted(points, degrees):
    # The eyes of _flat_lid_eyes turned around their iris centres, as with a
    # tilted head; whole-pixel landmarks like the real ones.
    out = points.astype(float)
    t = np.radians(degrees)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    for idx, centre in (
        ((33, 7, 163, 144, 469, 470, 471, 472), 468),
        ((263, 249, 390, 373, 474, 475, 476, 477), 473),
    ):
        c = out[centre].copy()
        out[list(idx)] = (out[list(idx)] - c) @ rot.T + c
    return np.rint(out).astype(int)


@pytest.mark.usefixtures("_clean_feature_cache")
@pytest.mark.parametrize("degrees", [45, 60, 90])
def test_iris_mask_of_a_closed_eye_on_a_tilted_head(monkeypatch, degrees):
    # Lids 2 px apart: still no mask when the head is tilted, although the
    # image column through the iris centre crosses the eye far longer.
    points = _tilted(_flat_lid_eyes(8, 49, 51), degrees)
    result = _iris_result(monkeypatch, _ALL_GROUPS, points)
    assert result.class_names == []


@pytest.mark.usefixtures("_clean_feature_cache")
@pytest.mark.parametrize("degrees", [0, 30, 45, 60, 90])
@pytest.mark.parametrize("radius", [2, 8])
def test_iris_mask_of_a_half_closed_eye_on_a_tilted_head(monkeypatch, degrees, radius):
    # Lids half the iris radius above and below its centre: one iris per eye
    # at any tilt.
    half = max(1, radius // 2)
    points = _tilted(_flat_lid_eyes(radius, 50 - half, 50 + half), degrees)
    result = _iris_result(monkeypatch, _ALL_GROUPS, points)
    assert result.class_names == ["iris", "iris"]


@pytest.mark.usefixtures("_clean_feature_cache")
@pytest.mark.parametrize(
    ("half_width", "half_height", "found"),
    [
        # Tall enough over the centre, but the opening covers under 15% of
        # the circle (radius 6): counted whole, its edge pixels made it more.
        (2, 4, 0),
        (4, 2, 0),
        (6, 4, 1),
    ],
)
def test_iris_share_left_is_not_inflated_by_edge_pixels(
    monkeypatch, half_width, half_height, found
):
    monkeypatch.setattr(
        detector, "_iris_parts", lambda: (((469, 470, 471, 472), 468, (7, 33, 144, 163)),)
    )
    points = np.zeros((478, 2), dtype=int)
    cx, cy, r = 30, 50, 6
    eye_xy = (
        (cx - half_width, cy), (cx, cy - half_height),
        (cx + half_width, cy), (cx, cy + half_height),
    )
    ring_xy = ((cx + r, cy), (cx, cy - r), (cx - r, cy), (cx, cy + r))
    for i, xy in (*zip((33, 7, 163, 144), eye_xy), *zip((469, 470, 471, 472), ring_xy)):
        points[i] = xy
    points[468] = (cx, cy)
    assert len(detector._iris_masks(points, (64, 100))) == found


@pytest.mark.usefixtures("_clean_feature_cache")
def test_iris_centre_falls_back_to_the_ring_mean(monkeypatch):
    monkeypatch.setattr(
        detector, "_iris_parts", lambda: (((469, 470, 471, 472), 999, ()),)
    )
    (mask,) = detector._iris_masks(_half_closed_eyes(), (128, 100))
    assert mask.getbbox() == (20, 40, 41, 61)


@pytest.mark.usefixtures("_clean_feature_cache")
@pytest.mark.parametrize(
    ("groups", "count"),
    [
        # mediapipe without the iris constants: no error, no iris.
        ({k: v for k, v in _ALL_GROUPS.items() if "IRIS" not in k}, 478),
        # Constants present but only 468 landmarks (the legacy solutions
        # FaceMesh has no iris points): no error, no iris.
        (_ALL_GROUPS, 468),
    ],
)
def test_iris_is_simply_not_found_without_iris_landmarks(monkeypatch, groups, count):
    _fake_connections(monkeypatch, **groups)
    monkeypatch.setattr(
        detector, "_run_face_mesh", lambda *_: [_half_closed_eyes(count)]
    )
    image = Image.new("RGB", (128, 100))
    assert detector.mediapipe_face_features(image, classes="iris").class_names == []
    result = detector.mediapipe_face_features(image, classes="eyes,iris")
    assert result.class_names == ["eyes"]


# The face mesh corners of the fake faces below: the outline of the face, its
# eyes (the right one is on the left of the image) and its mouth.
_LIPS = [(61, 146), (146, 91), (91, 181), (181, 61)]
_MESH_CORNERS = [
    ((10, 152, 234, 454), 0, 0, 30),
    ((33, 7, 163, 144), -12, -8, 4),
    ((263, 249, 390, 373), 12, -8, 4),
    ((61, 146, 91, 181), 0, 15, 5),
]


def _mesh_face(cx, cy, count):
    """The landmarks, 0..1 as MediaPipe gives them, of a face around pixel
    (cx, cy) of a 200x100 image. Half a pixel in, as they are cut to integers."""
    points = [(cx, cy)] * count
    for ids, dx, dy, r in _MESH_CORNERS:
        x, y = cx + dx, cy + dy
        for i, xy in zip(ids, ((x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r))):
            points[i] = xy
    return [SimpleNamespace(x=(x + 0.5) / 200, y=(y + 0.5) / 100) for x, y in points]


@pytest.fixture(params=["tasks", "solutions"])
def _fake_face_mesh(request, monkeypatch, _clean_feature_cache):
    """A fake MediaPipe, with the current or the legacy API, that finds two
    faces and a third one with every landmark on the same pixel."""
    count = 478 if request.param == "tasks" else 468
    dot = [SimpleNamespace(x=0.5, y=0.5)] * count
    faces = [_mesh_face(40, 40, count), _mesh_face(150, 60, count), dot]
    if request.param == "tasks":
        _fake_connections(monkeypatch, **_ALL_GROUPS, FACE_LANDMARKS_LIPS=_LIPS)
        fake_mp = sys.modules["mediapipe"]
        fake_mp.Image = lambda image_format, data: data
        fake_mp.ImageFormat = SimpleNamespace(SRGB="srgb")

        def detect(data):
            assert data.shape == (100, 200, 3)
            return SimpleNamespace(face_landmarks=faces)

        landmarker = SimpleNamespace(detect=detect)
    else:

        class FaceMesh:
            def __init__(self, static_image_mode, max_num_faces, min_detection_confidence):
                assert static_image_mode
                assert min_detection_confidence == 0.4

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

            def process(self, data):
                assert data.shape == (100, 200, 3)
                found = [SimpleNamespace(landmark=face) for face in faces]
                return SimpleNamespace(multi_face_landmarks=found)

        fake_mp = ModuleType("mediapipe")
        fake_mp.solutions = SimpleNamespace(
            face_mesh=SimpleNamespace(
                FaceMesh=FaceMesh,
                FACEMESH_LEFT_EYE=_LEFT_EYE,
                FACEMESH_RIGHT_EYE=_RIGHT_EYE,
                FACEMESH_LIPS=_LIPS,
            )
        )
        monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
        for name in ("mediapipe.tasks", "mediapipe.tasks.python"):
            monkeypatch.setitem(sys.modules, name, None)
        landmarker = None

    # The path the WebUIs use today: without this the tab's confidence could be
    # lost there and only the legacy one would tell.
    def get_landmarker(confidence, _max_faces):
        assert confidence == 0.4
        return landmarker

    monkeypatch.setattr(detector, "_get_face_landmarker", get_landmarker)


@pytest.mark.usefixtures("_fake_face_mesh")
def test_face_mesh_finds_each_face_where_it_is():
    # mediapipe_predict swallows every error: a detector that is broken, or
    # that mixes up x and y, only looks like "nothing detected" or a mask in
    # the wrong place.
    result = mediapipe_predict("mediapipe_face_mesh", Image.new("RGB", (200, 100)), 0.4)

    assert result.bboxes == [[10, 10, 71, 71], [120, 30, 181, 91]]
    assert [mask.getbbox() for mask in result.masks] == [tuple(b) for b in result.bboxes]
    # The whole face, not its outline.
    assert [m.getpixel(c) for m, c in zip(result.masks, [(40, 40), (150, 60)])] == [255, 255]
    assert result.confidences == [1.0, 1.0]
    assert result.preview.size == (200, 100)


@pytest.mark.usefixtures("_fake_face_mesh")
def test_face_features_detect_at_the_confidence_of_the_tab():
    # _fake_face_mesh accepts only 0.4, which is not the default.
    result = mediapipe_predict(
        "mediapipe_face_features", Image.new("RGB", (200, 100)), 0.4, classes="eyes"
    )

    assert result.class_names == ["eyes", "eyes"]


@pytest.mark.usefixtures("_fake_face_mesh")
def test_face_mesh_eyes_only_covers_the_two_eyes_of_each_face():
    result = mediapipe_predict(
        "mediapipe_face_mesh_eyes_only", Image.new("RGB", (200, 100)), 0.4
    )

    assert result.bboxes == [[24, 28, 57, 37], [134, 48, 167, 57]]
    assert [mask.getbbox() for mask in result.masks] == [tuple(b) for b in result.bboxes]
    for mask, (cx, cy) in zip(result.masks, [(40, 40), (150, 60)]):
        # Both eyes, but neither what is between them nor the mouth.
        spots = [(cx - 12, cy - 8), (cx + 12, cy - 8), (cx, cy - 8), (cx, cy + 15)]
        assert [mask.getpixel(spot) for spot in spots] == [255, 255, 0, 0]
    assert result.confidences == [1.0, 1.0]
    assert result.preview.size == (200, 100)


@pytest.mark.parametrize(
    ("model", "selection"), [("mediapipe_face_short", 0), ("mediapipe_face_full", 1)]
)
def test_the_legacy_face_detector_puts_the_box_on_the_face(monkeypatch, model, selection):
    box = SimpleNamespace(xmin=0.1, ymin=0.2, width=0.3, height=0.5)
    face = SimpleNamespace(
        score=[0.7], location_data=SimpleNamespace(relative_bounding_box=box)
    )

    class FaceDetection:
        def __init__(self, model_selection, min_detection_confidence):
            assert (model_selection, min_detection_confidence) == (selection, 0.4)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def process(self, data):
            assert data.shape == (100, 200, 3)
            return SimpleNamespace(detections=[face])

    fake_mp = ModuleType("mediapipe")
    fake_mp.solutions = SimpleNamespace(
        face_detection=SimpleNamespace(FaceDetection=FaceDetection),
        drawing_utils=SimpleNamespace(draw_detection=lambda *_: None),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    monkeypatch.setattr(detector, "_get_face_detector", lambda *_: None)

    result = mediapipe_predict(model, Image.new("RGB", (200, 100)), 0.4)

    assert result.bboxes == [pytest.approx([20, 20, 80, 70])]
    assert result.masks[0].getpixel((50, 45)) == 255
    assert result.confidences == [0.7]
    assert result.preview.size == (200, 100)


def _fake_requests(monkeypatch, body=None, error=None):
    """A stand-in for requests.get that serves `body` (or raises `error`);
    returns the list of URLs asked for. urllib, the fallback, fails too, so
    no test reaches the network."""
    asked = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, _size):
            yield body

    def get(url, **_kwargs):
        asked.append(url)
        if error is not None:
            raise error
        return Response()

    fake = ModuleType("requests")
    fake.get = get
    monkeypatch.setitem(sys.modules, "requests", fake)

    def no_urllib(*_a, **_k):
        raise OSError("no network in tests")

    monkeypatch.setattr("urllib.request.urlretrieve", no_urllib)
    return asked


_ASSET = ("face_landmarker.task", "https://example.com/models/face_landmarker.task", 1000)


def test_mediapipe_model_download_is_announced(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(detector, "_MODEL_DIR", tmp_path)
    asked = _fake_requests(monkeypatch, body=b"x" * 1_500_000)

    path = detector._ensure_model(*_ASSET)

    assert path == str(tmp_path / "face_landmarker.task")
    assert asked == [_ASSET[1]]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "[-] ADetailer: trying to download MediaPipe model 'face_landmarker.task'"
        " from example.com..."
    )
    assert lines[1].startswith(
        "[-] ADetailer: downloaded MediaPipe model 'face_landmarker.task' (1.5 MB, "
    )
    assert len(lines) == 2


def test_mediapipe_model_already_there_says_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(detector, "_MODEL_DIR", tmp_path)
    (tmp_path / "face_landmarker.task").write_bytes(b"x" * 2000)
    asked = _fake_requests(monkeypatch, body=b"x" * 2000)

    assert detector._ensure_model(*_ASSET) == str(tmp_path / "face_landmarker.task")
    assert asked == []
    assert capsys.readouterr().out == ""


def test_mediapipe_incomplete_model_download_says_why(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(detector, "_MODEL_DIR", tmp_path)
    (tmp_path / "face_landmarker.task").write_bytes(b"x" * 10)
    _fake_requests(monkeypatch, body=b"x" * 2000)

    detector._ensure_model(*_ASSET)

    out = capsys.readouterr().out
    assert (
        "trying to download MediaPipe model 'face_landmarker.task' from"
        " example.com (the saved copy was incomplete)..."
    ) in out


def test_mediapipe_incomplete_file_put_by_hand_is_not_removed_in_silence(
    tmp_path, monkeypatch, capsys
):
    # After a failed download the user puts the file in the folder by hand,
    # but an incomplete one: it is removed, and the lines say so again.
    monkeypatch.setattr(detector, "_MODEL_DIR", tmp_path)
    monkeypatch.setattr(detector, "_DOWNLOAD_FAILED", set(), raising=False)
    _fake_requests(monkeypatch, error=OSError("unreachable"))
    assert detector._ensure_model(*_ASSET) is None
    capsys.readouterr()

    placed = tmp_path / "face_landmarker.task"
    placed.write_bytes(b"x" * 10)
    assert detector._ensure_model(*_ASSET) is None

    captured = capsys.readouterr()
    assert not placed.exists()
    assert captured.out.splitlines() == [
        "[-] ADetailer: trying to download MediaPipe model 'face_landmarker.task'"
        " from example.com (the saved copy was incomplete)..."
    ]
    assert "couldn't obtain MediaPipe model 'face_landmarker.task'" in captured.err


def test_mediapipe_incomplete_file_that_cannot_be_removed_is_told(
    tmp_path, monkeypatch, capsys
):
    # An incomplete file put by hand, read-only or held by another program:
    # the detector found nothing, at every call, without a line.
    model_dir = tmp_path / "some user" / "extensions" / "adetailer" / "adetailer"
    model_dir = model_dir / "_mediapipe_models"
    model_dir.mkdir(parents=True)
    placed = model_dir / "face_landmarker.task"
    placed.write_bytes(b"x" * 10)
    monkeypatch.setattr(detector, "_MODEL_DIR", model_dir)
    monkeypatch.setattr(detector, "_DOWNLOAD_FAILED", set(), raising=False)
    monkeypatch.setattr(detector, "_MISSING_SAID", {}, raising=False)
    monkeypatch.setattr(detector, "_STUCK_SAID", set(), raising=False)
    asked = _fake_requests(monkeypatch, body=b"x" * 2000)
    state = _fake_webui_job(monkeypatch, "20260101100000")
    locked = [True]
    unlink = detector.Path.unlink

    def no_unlink(self, *args, **kwargs):
        if locked[0] and self.name == placed.name:
            raise PermissionError(13, "Permission denied", str(self))
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(detector.Path, "unlink", no_unlink)

    # A batch of three: the full line once, with the short path of the file.
    for n in range(3):
        assert detector._ensure_model(*_ASSET) is None
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == (
            "[-] ADetailer: MediaPipe model file"
            " 'adetailer/adetailer/_mediapipe_models/face_landmarker.task' is"
            " incomplete and could not be removed (read-only or in use by"
            " another program). Remove or replace it manually to use this"
            " detector.\n"
            if n == 0
            else ""
        )
        assert captured.err.isascii()
        assert str(tmp_path) not in captured.err
        assert "some user" not in captured.err
    # The next generations: the short reminder, once each.
    for timestamp in ("20260101100500", "20260101101000"):
        state.job_timestamp = timestamp
        for n in range(2):
            assert detector._ensure_model(*_ASSET) is None
            captured = capsys.readouterr()
            assert captured.err.splitlines() == ([_STILL_MISSING] if n == 0 else [])
            assert captured.out == ""
    # The file cannot be replaced either: no download was tried.
    assert asked == []
    assert placed.read_bytes() == b"x" * 10
    assert list(model_dir.iterdir()) == [placed]

    # Once the file can be removed, it is fetched again as before, and a
    # later file that is stuck is told anew.
    locked[0] = False
    state.job_timestamp = "20260101102000"
    assert detector._ensure_model(*_ASSET) == str(placed)
    assert asked == [_ASSET[1]]
    assert "(the saved copy was incomplete)" in capsys.readouterr().out
    placed.write_bytes(b"x" * 10)
    locked[0] = True
    assert detector._ensure_model(*_ASSET) is None
    assert "is incomplete and could not be removed" in capsys.readouterr().err
    assert asked == [_ASSET[1]]


def test_mediapipe_stuck_file_is_told_anew_after_it_was_removed_by_hand(
    tmp_path, monkeypatch, capsys
):
    # A stuck incomplete file is told; the user removes it by hand, without a
    # connection (the download fails); then another incomplete copy that is
    # stuck is placed: it got the short reminder only, never the full line.
    model_dir = tmp_path / "extensions" / "adetailer" / "adetailer"
    model_dir = model_dir / "_mediapipe_models"
    model_dir.mkdir(parents=True)
    placed = model_dir / "face_landmarker.task"
    placed.write_bytes(b"x" * 10)
    monkeypatch.setattr(detector, "_MODEL_DIR", model_dir)
    monkeypatch.setattr(detector, "_DOWNLOAD_FAILED", set(), raising=False)
    monkeypatch.setattr(detector, "_MISSING_SAID", {}, raising=False)
    monkeypatch.setattr(detector, "_STUCK_SAID", set(), raising=False)
    asked = _fake_requests(monkeypatch, error=OSError("unreachable"))
    state = _fake_webui_job(monkeypatch, "20260101100000")
    locked = [True]
    unlink = detector.Path.unlink

    def no_unlink(self, *args, **kwargs):
        if locked[0] and self.name == placed.name:
            raise PermissionError(13, "Permission denied", str(self))
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(detector.Path, "unlink", no_unlink)
    stuck = "is incomplete and could not be removed"

    assert detector._ensure_model(*_ASSET) is None
    assert stuck in capsys.readouterr().err
    assert asked == []

    # Removed by hand, as the line asks; the download fails and is told.
    locked[0] = False
    placed.unlink()
    locked[0] = True
    state.job_timestamp = "20260101100500"
    assert detector._ensure_model(*_ASSET) is None
    captured = capsys.readouterr()
    assert "couldn't obtain MediaPipe model 'face_landmarker.task'" in captured.err
    assert stuck not in captured.err
    assert asked == [_ASSET[1]]

    # Another incomplete copy that cannot be removed: the full line again,
    # once, then the short reminder.
    placed.write_bytes(b"x" * 10)
    state.job_timestamp = "20260101101000"
    assert detector._ensure_model(*_ASSET) is None
    captured = capsys.readouterr()
    assert stuck in captured.err
    assert _STILL_MISSING not in captured.err
    assert detector._ensure_model(*_ASSET) is None
    assert capsys.readouterr().err == ""
    state.job_timestamp = "20260101101500"
    assert detector._ensure_model(*_ASSET) is None
    assert capsys.readouterr().err.splitlines() == [_STILL_MISSING]
    assert asked == [_ASSET[1]]


def test_mediapipe_failed_download_has_no_downloaded_line(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(detector, "_MODEL_DIR", tmp_path)
    _fake_requests(monkeypatch, error=OSError("unreachable"))

    assert detector._ensure_model(*_ASSET) is None

    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        "[-] ADetailer: trying to download MediaPipe model 'face_landmarker.task'"
        " from example.com..."
    ]
    assert "couldn't obtain MediaPipe model" in captured.err


def test_mediapipe_failed_download_is_announced_once_per_model(
    tmp_path, monkeypatch, capsys
):
    # Without a connection the model is asked for again at every image of a
    # batch: the attempt and the error line are told once, and a later
    # download that works is still told.
    monkeypatch.setattr(detector, "_MODEL_DIR", tmp_path)
    monkeypatch.setattr(detector, "_DOWNLOAD_FAILED", set(), raising=False)
    asked = _fake_requests(monkeypatch, error=OSError("unreachable"))

    assert detector._ensure_model(*_ASSET) is None
    captured = capsys.readouterr()
    assert "trying to download" in captured.out
    assert "couldn't obtain MediaPipe model" in captured.err

    for _ in range(3):
        assert detector._ensure_model(*_ASSET) is None
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""
    assert len(asked) == 4

    # Another model has its own line.
    other = ("face_detector.tflite", "https://example.com/face_detector.tflite", 1000)
    assert detector._ensure_model(*other) is None
    assert "'face_detector.tflite' from example.com..." in capsys.readouterr().out

    # The connection is back: the download is told, and the model is no
    # longer remembered as failed.
    _fake_requests(monkeypatch, body=b"x" * 2000)
    assert detector._ensure_model(*_ASSET) == str(tmp_path / "face_landmarker.task")
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("[-] ADetailer: downloaded MediaPipe model")
    assert _ASSET[0] not in detector._DOWNLOAD_FAILED


def _fake_webui_job(monkeypatch, timestamp):
    """A stand-in for the WebUI's modules.shared with a running job."""
    state = SimpleNamespace(job_timestamp=timestamp)
    shared = ModuleType("modules.shared")
    shared.state = state
    monkeypatch.setitem(sys.modules, "modules.shared", shared)
    return state


_STILL_MISSING = (
    "[-] ADetailer: MediaPipe model 'face_landmarker.task' is still missing"
    " (see the message above): without it this detector may find nothing."
)


def test_mediapipe_missing_model_is_recalled_once_per_generation(
    tmp_path, monkeypatch, capsys
):
    # After the first error the next generations showed only "nothing
    # detected", the same as a picture without faces. Each generation now has
    # one short line per model: not one per image of the batch.
    monkeypatch.setattr(detector, "_MODEL_DIR", tmp_path)
    monkeypatch.setattr(detector, "_DOWNLOAD_FAILED", set(), raising=False)
    monkeypatch.setattr(detector, "_MISSING_SAID", {}, raising=False)
    _fake_requests(monkeypatch, error=OSError("unreachable"))
    state = _fake_webui_job(monkeypatch, "20260101100000")

    # First generation, a batch of three: the full line, once.
    for n in range(3):
        assert detector._ensure_model(*_ASSET) is None
        err = capsys.readouterr().err
        assert ("couldn't obtain MediaPipe model" in err) == (n == 0)
        assert "still missing" not in err

    for timestamp in ("20260101100500", "20260101101000"):
        state.job_timestamp = timestamp
        assert detector._ensure_model(*_ASSET) is None
        captured = capsys.readouterr()
        assert captured.err.splitlines() == [_STILL_MISSING]
        assert captured.out == ""
        for _ in range(2):
            assert detector._ensure_model(*_ASSET) is None
            captured = capsys.readouterr()
            assert (captured.out, captured.err) == ("", "")

    # Another model has its own lines.
    other = ("face_detector.tflite", "https://example.com/face_detector.tflite", 1000)
    assert detector._ensure_model(*other) is None
    assert "couldn't obtain MediaPipe model 'face_detector.tflite'" in (
        capsys.readouterr().err
    )
    state.job_timestamp = "20260101102000"
    assert detector._ensure_model(*other) is None
    assert detector._ensure_model(*_ASSET) is None
    lines = capsys.readouterr().err.splitlines()
    assert lines == [_STILL_MISSING.replace(_ASSET[0], other[0]), _STILL_MISSING]
    assert all(line.isascii() for line in lines)


def test_mediapipe_missing_model_is_recalled_once_a_minute_without_a_webui(
    tmp_path, monkeypatch, capsys
):
    # No WebUI to ask which generation runs (or one without job_timestamp):
    # the short line comes at most once a minute.
    monkeypatch.setattr(detector, "_MODEL_DIR", tmp_path)
    monkeypatch.setattr(detector, "_DOWNLOAD_FAILED", set(), raising=False)
    monkeypatch.setattr(detector, "_MISSING_SAID", {}, raising=False)
    _fake_requests(monkeypatch, error=OSError("unreachable"))
    monkeypatch.setitem(sys.modules, "modules.shared", ModuleType("modules.shared"))
    now = [1000.0]
    monkeypatch.setattr(detector.time, "monotonic", lambda: now[0])

    assert detector._ensure_model(*_ASSET) is None
    assert "couldn't obtain MediaPipe model" in capsys.readouterr().err

    now[0] += 59
    assert detector._ensure_model(*_ASSET) is None
    assert capsys.readouterr().err == ""

    now[0] += 2
    assert detector._ensure_model(*_ASSET) is None
    assert capsys.readouterr().err.splitlines() == [_STILL_MISSING]

    now[0] += 30
    assert detector._ensure_model(*_ASSET) is None
    assert capsys.readouterr().err == ""


def test_mediapipe_missing_model_is_recalled_once_a_minute_in_the_preview(
    tmp_path, monkeypatch, capsys
):
    # The detection preview runs outside a job: the WebUI keeps the job time
    # of the last generation, so every preview after the first message was
    # silent, as a picture without faces. No job running: one line a minute.
    monkeypatch.setattr(detector, "_MODEL_DIR", tmp_path)
    monkeypatch.setattr(detector, "_DOWNLOAD_FAILED", set(), raising=False)
    monkeypatch.setattr(detector, "_MISSING_SAID", {}, raising=False)
    _fake_requests(monkeypatch, error=OSError("unreachable"))
    state = _fake_webui_job(monkeypatch, "20260101100000")
    state.job, state.job_count = "", 0
    now = [1000.0]
    monkeypatch.setattr(detector.time, "monotonic", lambda: now[0])

    assert detector._ensure_model(*_ASSET) is None
    assert "couldn't obtain MediaPipe model" in capsys.readouterr().err

    steps = ((10, []), (51, [_STILL_MISSING]), (30, []), (31, [_STILL_MISSING]))
    for wait, lines in steps:
        now[0] += wait
        assert detector._ensure_model(*_ASSET) is None
        assert capsys.readouterr().err.splitlines() == lines


def test_mediapipe_missing_model_is_recalled_once_in_a_long_generation(
    tmp_path, monkeypatch, capsys
):
    # A batch that lasts many minutes is one generation: one line, not one a
    # minute. The next generation and a preview after it have their own.
    monkeypatch.setattr(detector, "_MODEL_DIR", tmp_path)
    monkeypatch.setattr(detector, "_DOWNLOAD_FAILED", set(), raising=False)
    monkeypatch.setattr(detector, "_MISSING_SAID", {}, raising=False)
    _fake_requests(monkeypatch, error=OSError("unreachable"))
    state = _fake_webui_job(monkeypatch, "20260101100000")
    state.job, state.job_count = "Batch 1 out of 4", 4
    now = [1000.0]
    monkeypatch.setattr(detector.time, "monotonic", lambda: now[0])

    assert detector._ensure_model(*_ASSET) is None
    assert "couldn't obtain MediaPipe model" in capsys.readouterr().err
    for _ in range(5):
        now[0] += 120
        assert detector._ensure_model(*_ASSET) is None
        assert capsys.readouterr().err == ""

    state.job_timestamp = "20260101103000"
    for n in range(5):
        now[0] += 120
        assert detector._ensure_model(*_ASSET) is None
        assert capsys.readouterr().err.splitlines() == [_STILL_MISSING][n:]

    # The job is over: a preview says it again (the last line is minutes old)
    # and the one after it does not.
    state.job, state.job_count = "", 0
    now[0] += 5
    assert detector._ensure_model(*_ASSET) is None
    assert capsys.readouterr().err.splitlines() == [_STILL_MISSING]
    now[0] += 5
    assert detector._ensure_model(*_ASSET) is None
    assert capsys.readouterr().err == ""


def test_mediapipe_failed_download_names_the_folder_without_its_full_path(
    tmp_path, monkeypatch, capsys
):
    # The full path holds the user name, and console lines end up pasted in
    # public bug reports: the folder is named from the extension folder down.
    model_dir = tmp_path / "some user" / "extensions" / "adetailer" / "adetailer"
    model_dir = model_dir / "_mediapipe_models"
    monkeypatch.setattr(detector, "_MODEL_DIR", model_dir)
    monkeypatch.setattr(detector, "_DOWNLOAD_FAILED", set(), raising=False)
    _fake_requests(monkeypatch, error=OSError("unreachable"))

    assert detector._ensure_model(*_ASSET) is None

    err = capsys.readouterr().err
    assert err == (
        "[-] ADetailer: couldn't obtain MediaPipe model 'face_landmarker.task'."
        " Place it in the 'adetailer/adetailer/_mediapipe_models' folder of this"
        " extension manually (from https://example.com/models/face_landmarker.task)"
        " to use this detector.\n"
    )
    assert str(tmp_path) not in err
    assert "some user" not in err


def test_mediapipe_failed_download_is_told_again_after_the_file_was_there(
    tmp_path, monkeypatch, capsys
):
    # The error line comes once per session and model, but a file that was
    # there in between (put by hand, then removed) starts the count again.
    monkeypatch.setattr(detector, "_MODEL_DIR", tmp_path)
    monkeypatch.setattr(detector, "_DOWNLOAD_FAILED", set(), raising=False)
    _fake_requests(monkeypatch, error=OSError("unreachable"))

    assert detector._ensure_model(*_ASSET) is None
    assert "couldn't obtain MediaPipe model" in capsys.readouterr().err
    assert detector._ensure_model(*_ASSET) is None
    assert capsys.readouterr().err == ""

    placed = tmp_path / "face_landmarker.task"
    placed.write_bytes(b"x" * 2000)
    assert detector._ensure_model(*_ASSET) == str(placed)
    assert _ASSET[0] not in detector._DOWNLOAD_FAILED

    placed.rename(tmp_path / "moved.task")
    assert detector._ensure_model(*_ASSET) is None
    captured = capsys.readouterr()
    assert "trying to download" in captured.out
    assert "couldn't obtain MediaPipe model" in captured.err


@pytest.mark.parametrize(
    ("error", "said"),
    [
        # Windows names the whole path of a library that does not load.
        (
            FileNotFoundError(
                "Could not find module 'C:\\Users\\some one\\webui\\venv\\Lib\\"
                "site-packages\\mediapipe\\libmediapipe.dll' (or one of its"
                " dependencies). Try using the full path."
            ),
            "(FileNotFoundError: Could not find module 'libmediapipe.dll' (or one of"
            " its dependencies). Try using the full path.)",
        ),
        (
            ImportError(
                "cannot import name 'vision' from 'mediapipe'"
                " (/home/someone/webui/mediapipe/__init__.py)"
            ),
            "(ImportError: cannot import name 'vision' from 'mediapipe' (__init__.py))",
        ),
        # Every line of the text, not only the first.
        (
            OSError("cannot load\nC:\\Users\\someone\\a.dll"),
            "(OSError: cannot load\na.dll)",
        ),
        # A text without a path stays as it is.
        (
            ModuleNotFoundError("No module named 'mediapipe'"),
            "(ModuleNotFoundError: No module named 'mediapipe')",
        ),
    ],
)
def test_the_mediapipe_load_error_names_files_without_their_folders(
    monkeypatch, capsys, error, said
):
    import adetailer.ultralytics as module

    monkeypatch.setattr(module, "_known_folders", lambda _p: ["C:\\Users\\some one"])
    monkeypatch.setattr(detector, "_UNAVAILABLE_REPORTED", False)

    detector._report_mediapipe_unavailable(error)

    err = capsys.readouterr().err
    assert f"MediaPipe could not be loaded {said}, so the" in err
    assert "some" not in err
    assert "Users" not in err


def test_the_mediapipe_load_error_is_said_without_its_text_when_it_cannot_be_cleaned(
    monkeypatch, capsys
):
    import adetailer.ultralytics as module

    def broken(*_args):
        raise RuntimeError

    monkeypatch.setattr(module, "_file_names_only", broken)
    monkeypatch.setattr(detector, "_UNAVAILABLE_REPORTED", False)

    detector._report_mediapipe_unavailable(OSError("C:\\Users\\someone\\a.dll"))

    err = capsys.readouterr().err
    assert "MediaPipe could not be loaded (OSError), so the" in err
    assert "someone" not in err


def test_a_folder_that_cannot_be_written_is_said_like_a_failed_download(
    tmp_path, monkeypatch, capsys
):
    # An extension installed by another user: no region was ever found, and
    # the console did not say why.
    (tmp_path / "file").write_text("x")
    monkeypatch.setattr(detector, "_MODEL_DIR", tmp_path / "file" / "_mediapipe_models")
    monkeypatch.setattr(detector, "_DOWNLOAD_FAILED", set(), raising=False)
    _fake_requests(monkeypatch, error=AssertionError("nothing to download to"))
    assert detector._ensure_model(*_ASSET) is None
    assert "couldn't obtain MediaPipe model" in capsys.readouterr().err
