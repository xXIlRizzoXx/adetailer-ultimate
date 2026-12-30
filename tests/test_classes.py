"""Class-name lookup: caching and sidecar reading (offline, no real models)."""

import codecs
import io
import sys
from types import ModuleType, SimpleNamespace

import pytest

from adetailer.classes import get_model_class_names, resolve_class_ids


@pytest.fixture(autouse=True)
def _fresh_cache():
    get_model_class_names.cache_clear()
    yield
    get_model_class_names.cache_clear()


def _fake_ultralytics(monkeypatch, load):
    """Install a fake `ultralytics` whose YOLO(path) calls `load(path)`."""
    module = ModuleType("ultralytics")
    module.calls = []

    class YOLO:
        def __init__(self, path):
            module.calls.append(path)
            self.names = load(path)

    module.YOLO = YOLO
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    return module


def _unreadable(path):
    raise RuntimeError("this .pt cannot be read")


def _fake_host(monkeypatch):
    """A WebUI that refuses to read a detector file in the panel (as on
    AUTOMATIC1111)."""
    import torch

    cmd_opts = SimpleNamespace(disable_safe_unpickle=False)
    modules = ModuleType("modules")
    modules.shared = SimpleNamespace(cmd_opts=cmd_opts)
    modules.safe = SimpleNamespace(
        load=lambda *args, **kwargs: None, unsafe_torch_load=torch.load
    )
    monkeypatch.setitem(sys.modules, "modules", modules)
    monkeypatch.setitem(sys.modules, "modules.shared", modules.shared)
    monkeypatch.setitem(sys.modules, "modules.safe", modules.safe)
    monkeypatch.setattr(torch, "load", modules.safe.load)
    return cmd_opts


def test_failed_lookup_is_retried_and_success_is_cached(tmp_path, monkeypatch):
    pt = tmp_path / "multi.pt"
    pt.write_bytes(b"x")
    attempts = []

    def load(path):
        attempts.append(path)
        if len(attempts) == 1:
            raise RuntimeError("transient load failure")
        return {0: "face", 1: "hand"}

    fake = _fake_ultralytics(monkeypatch, load)

    assert get_model_class_names(str(pt)) == []
    assert get_model_class_names(str(pt)) == ["face", "hand"]
    assert resolve_class_ids(str(pt), ["hand"]) == [1]
    # Found names are still cached: no further .pt loads.
    assert len(fake.calls) == 2


def test_a_class_name_with_spaces_around_it_can_be_filtered(tmp_path):
    # The menu shows it like the others; the filter read it without the
    # spaces, found no such class and every class was detailed.
    pt = tmp_path / "spaces.pt"
    pt.write_bytes(b"x")
    pt.with_suffix(".names.json").write_text('["face", "hand ", " 3"]', encoding="utf-8")
    assert resolve_class_ids(str(pt), ["hand"]) == [1]
    assert resolve_class_ids(str(pt), ["Hand"]) == [1]
    assert resolve_class_ids(str(pt), ["3"]) == [2]
    # The panel looks for the pasted or loaded filter in these.
    assert get_model_class_names(str(pt)) == ["face", "hand", "3"]


def test_detection_reads_names_the_ui_lookup_could_not(tmp_path, monkeypatch):
    # AUTOMATIC1111: the UI's lookup of a .pt without a sidecar comes back
    # empty, and detection's lookup reads the real names. The UI's empty
    # result must not be reused by detection.
    pt = tmp_path / "multi.pt"
    pt.write_bytes(b"x")
    cmd_opts = _fake_host(monkeypatch)

    def load(path):
        if not cmd_opts.disable_safe_unpickle:
            raise AttributeError("the host would not read this file")
        return {0: "face", 1: "hand"}

    fake = _fake_ultralytics(monkeypatch, load)

    # UI: nothing readable, and the .pt is never read there, so the host
    # prints no error report.
    assert get_model_class_names(str(pt)) == []
    assert get_model_class_names(str(pt)) == []
    assert len(fake.calls) == 0

    # Detection: the real names, so a class filter works.
    cmd_opts.disable_safe_unpickle = True
    assert resolve_class_ids(str(pt), ["hand"]) == [1]
    assert get_model_class_names(str(pt)) == ["face", "hand"]

    # Back in the UI: the names found by detection are reused.
    cmd_opts.disable_safe_unpickle = False
    assert get_model_class_names(str(pt)) == ["face", "hand"]
    assert len(fake.calls) == 1


def test_sidecar_added_after_a_refused_ui_lookup_is_read(tmp_path, monkeypatch):
    # AUTOMATIC1111: the UI lookup found no sidecar and the CLASSES dropdown
    # came up empty; a sidecar written afterwards is read on the next lookup,
    # and the UI never loads the .pt there.
    pt = tmp_path / "multi.pt"
    pt.write_bytes(b"x")
    _fake_host(monkeypatch)
    fake = _fake_ultralytics(monkeypatch, _unreadable)

    assert get_model_class_names(str(pt)) == []
    assert len(fake.calls) == 0

    # An unrelated <model>.json (e.g. model-manager metadata) is not a class
    # list: still nothing, and the .pt is still not loaded.
    (tmp_path / "multi.json").write_bytes(b'{"modelId": 1}')
    assert get_model_class_names(str(pt)) == []
    assert len(fake.calls) == 0

    (tmp_path / "multi.names.json").write_bytes(b'["face","hand"]')
    assert get_model_class_names(str(pt)) == ["face", "hand"]
    assert resolve_class_ids(str(pt), ["hand"]) == [1]
    assert len(fake.calls) == 0


def test_ui_lookup_never_hands_the_pt_to_a_refusing_host(tmp_path, monkeypatch):
    # AUTOMATIC1111: reading a .pt without a sidecar while the panel was built
    # made the host print an error report with a traceback at every start, and
    # no names came of it.
    pt = tmp_path / "multi.pt"
    pt.write_bytes(b"x")
    cmd_opts = _fake_host(monkeypatch)

    def load(path):
        if not cmd_opts.disable_safe_unpickle:
            raise AssertionError("the host would print its error report")
        return {0: "face", 1: "hand"}

    fake = _fake_ultralytics(monkeypatch, load)

    assert get_model_class_names(str(pt)) == []
    assert fake.calls == []

    # Detection reads the real names once; the UI then reuses them.
    cmd_opts.disable_safe_unpickle = True
    assert resolve_class_ids(str(pt), ["hand"]) == [1]
    cmd_opts.disable_safe_unpickle = False
    assert get_model_class_names(str(pt)) == ["face", "hand"]
    assert len(fake.calls) == 1


def test_ui_reads_the_pt_where_the_webui_allows_it(tmp_path, monkeypatch):
    # A WebUI that lets the UI read the detector file: the UI keeps reading
    # class names from a .pt without a sidecar, as before.
    pt = tmp_path / "multi.pt"
    pt.write_bytes(b"x")
    modules = ModuleType("modules")
    modules.shared = SimpleNamespace(cmd_opts=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "modules", modules)
    monkeypatch.setitem(sys.modules, "modules.shared", modules.shared)
    fake = _fake_ultralytics(monkeypatch, lambda path: {0: "face", 1: "hand"})

    assert get_model_class_names(str(pt)) == ["face", "hand"]
    assert len(fake.calls) == 1


@pytest.mark.parametrize("host", ["host-a", "host-b"])
def test_ui_reads_the_pt_on_other_webuis(tmp_path, monkeypatch, host):
    # Another WebUI that lets the UI read the detector file: the UI must keep
    # reading class names from a .pt without a sidecar there, or the CLASSES
    # dropdown stays empty until a generation has run.
    import torch

    pt = tmp_path / "multi.pt"
    pt.write_bytes(b"x")
    cmd_opts = _fake_host(monkeypatch)
    safe = sys.modules["modules.safe"]
    monkeypatch.setattr(torch, "load", safe.unsafe_torch_load)
    if host == "host-b":
        monkeypatch.delitem(sys.modules, "modules.safe")
        monkeypatch.delattr(sys.modules["modules"], "safe")
    fake = _fake_ultralytics(monkeypatch, lambda path: {0: "face", 1: "hand"})

    assert cmd_opts.disable_safe_unpickle is False
    assert get_model_class_names(str(pt)) == ["face", "hand"]
    assert len(fake.calls) == 1

    if host == "host-a":
        # The same lookup on a WebUI that refuses the read (AUTOMATIC1111):
        # only a sidecar is read again, never the .pt.
        get_model_class_names.cache_clear()
        monkeypatch.setattr(torch, "load", safe.load)
        assert get_model_class_names(str(pt)) == []
        assert len(fake.calls) == 1


def test_the_readme_says_only_automatic1111_waits_for_the_first_detection():
    # The README sentence saying that the CLASSES dropdown lists a .pt's
    # class names only after the first detection is about AUTOMATIC1111: it
    # must not follow the classic Forge / Forge Neo sentence, where it read
    # as if those hosts, which list them straight away, waited too. From
    # plus.9 beta 1 AUTOMATIC1111 lists them straight away as well, which the
    # same sentence says, keeping the wait for plus.8.
    import re
    from pathlib import Path

    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    paragraph = next(
        line for line in readme.splitlines()
        if line.startswith("- On AUTOMATIC1111, a detector without this file")
    )
    assert "Classic Forge" in paragraph
    assert paragraph.count("after its first detection") == 1
    before = paragraph[: paragraph.index("after its first detection")]
    hosts = re.findall(r"AUTOMATIC1111|classic Forge|Forge Neo|reForge", before, re.I)
    assert hosts
    assert hosts[-1] == "AUTOMATIC1111", hosts
    after = paragraph[paragraph.index("after its first detection"):]
    assert "in plus.8" in after.split(",", 1)[0]
    assert "from plus.9, it lists them straight away" in after


def test_sidecar_added_after_names_were_found_waits_for_a_restart(
    tmp_path, monkeypatch
):
    # The README promises a sidecar added while the WebUI runs only while no
    # names were found: once a generation has read the .pt, the names found
    # are cached for the session, so adding a sidecar needs a restart.
    pt = tmp_path / "multi.pt"
    pt.write_bytes(b"x")
    cmd_opts = _fake_host(monkeypatch)

    def load(path):
        if not cmd_opts.disable_safe_unpickle:
            raise AttributeError("the host would not read this file")
        return {0: "class0", 1: "class1"}

    _fake_ultralytics(monkeypatch, load)

    assert get_model_class_names(str(pt)) == []  # UI lookup
    cmd_opts.disable_safe_unpickle = True  # detection's lookup
    assert get_model_class_names(str(pt)) == ["class0", "class1"]
    cmd_opts.disable_safe_unpickle = False

    (tmp_path / "multi.names.json").write_bytes(b'["face","hand"]')
    assert get_model_class_names(str(pt)) == ["class0", "class1"]
    get_model_class_names.cache_clear()  # a restart
    assert get_model_class_names(str(pt)) == ["face", "hand"]


@pytest.mark.parametrize(
    "payload",
    [
        b'["face","hand"]',
        codecs.BOM_UTF8 + b'["face","hand"]',
        '["face","hand"]'.encode("utf-16"),
    ],
    ids=["utf-8", "utf-8-bom", "utf-16"],
)
def test_sidecar_is_read_in_the_encodings_windows_writes(
    tmp_path, monkeypatch, payload
):
    # Windows PowerShell 5.1 writes UTF-16 with `>` and a UTF-8 byte-order
    # mark with -Encoding UTF8. The sidecar exists for models whose .pt
    # cannot be read, so the .pt fallback finds nothing here.
    pt = tmp_path / "x.pt"
    pt.write_bytes(b"x")
    (tmp_path / "x.names.json").write_bytes(payload)
    _fake_ultralytics(monkeypatch, _unreadable)

    assert get_model_class_names(str(pt)) == ["face", "hand"]
    assert resolve_class_ids(str(pt), ["hand"]) == [1]


def test_undecodable_sidecar_falls_through_to_the_next_one(tmp_path, monkeypatch):
    pt = tmp_path / "x.pt"
    pt.write_bytes(b"x")
    # ANSI (cp1252) text with a non-ASCII character is not valid UTF-8.
    (tmp_path / "x.names.json").write_bytes('["caf\xe9"]'.encode("cp1252"))
    (tmp_path / "x.json").write_bytes(b'["face","hand"]')
    _fake_ultralytics(monkeypatch, _unreadable)

    assert get_model_class_names(str(pt)) == ["face", "hand"]


def test_names_json_wins_over_a_valid_older_json(tmp_path, monkeypatch):
    # The older <model>.json works alone; a <model>.names.json added next to it
    # is the one read after the refresh button, which clears the names found.
    pt = tmp_path / "x.pt"
    pt.write_bytes(b"x")
    (tmp_path / "x.json").write_bytes(b'["face","hand"]')
    fake = _fake_ultralytics(monkeypatch, _unreadable)

    assert get_model_class_names(str(pt)) == ["face", "hand"]

    (tmp_path / "x.names.json").write_bytes(b'["eyes","mouth"]')
    get_model_class_names.cache_clear()
    assert get_model_class_names(str(pt)) == ["eyes", "mouth"]
    assert resolve_class_ids(str(pt), ["mouth"]) == [1]
    assert len(fake.calls) == 0


def test_undecodable_legacy_json_does_not_raise(tmp_path, monkeypatch):
    # An unrelated <model>.json (e.g. model-manager metadata) in cp1252.
    pt = tmp_path / "x.pt"
    pt.write_bytes(b"x")
    (tmp_path / "x.json").write_bytes('{"description": "caf\xe9"}'.encode("cp1252"))
    _fake_ultralytics(monkeypatch, lambda path: {0: "face"})

    assert get_model_class_names(str(pt)) == ["face"]


def test_class_names_match_regardless_of_case(tmp_path, monkeypatch, capsys):
    # An API call or an old preset may send "Face" for the model's "face"; it
    # used to match nothing, so the class filter was dropped silently.
    pt = tmp_path / "x.pt"
    pt.write_bytes(b"x")
    (tmp_path / "x.names.json").write_bytes(b'["face","hand","Eye","eye"]')
    _fake_ultralytics(monkeypatch, _unreadable)

    assert resolve_class_ids(str(pt), ["Face", "HAND"]) == [0, 1]
    # An exact match wins over a case-insensitive one.
    assert resolve_class_ids(str(pt), ["eye", "Eye"]) == [3, 2]
    assert capsys.readouterr().out == ""

    # Unknown, out-of-range and ambiguous entries are dropped and named.
    assert resolve_class_ids(str(pt), ["hands", "9", "EYE", "face"]) == [0]
    assert "hands, 9, EYE" in capsys.readouterr().out


@pytest.mark.parametrize("names_known", [True, False])
def test_a_digit_that_int_rejects_is_an_unknown_class(
    tmp_path, monkeypatch, capsys, names_known
):
    # "²" and "①" are digits to str.isdigit() but not to int(), and a number
    # that cannot be converted is refused too: such a class from the API, a
    # preset or pasted parameters is dropped like any other unknown class.
    pt = tmp_path / "x.pt"
    if names_known:
        pt.write_bytes(b"x")
        (tmp_path / "x.names.json").write_bytes(b'["face","hand"]')
    _fake_ultralytics(monkeypatch, _unreadable)
    bad = ["²", "①", "1" * 5000]

    assert resolve_class_ids(str(pt), ["face", *bad]) == ([0] if names_known else [])
    out = capsys.readouterr().out
    if names_known:
        assert "ignored: \\xb2, \\u2460, 111" in out
    else:
        assert out == ""
    # Decimal digits of other scripts are still ids, as before.
    assert resolve_class_ids(str(pt), ["１"]) == [1]


def test_class_not_found_line_prints_on_a_legacy_code_page(tmp_path, monkeypatch):
    # Console output redirected to a file or pipe in a legacy code page
    # (cp1252 here): a non-Latin class name from a preset, pasted parameters
    # or the API, or a non-ASCII model file name, could not be printed, and
    # the error stopped ADetailer for the image.
    out = io.TextIOWrapper(
        io.BytesIO(), encoding="cp1252", errors="strict", write_through=True
    )
    monkeypatch.setattr(sys, "stdout", out)
    _fake_ultralytics(monkeypatch, _unreadable)
    pt = tmp_path / "x.pt"
    pt.write_bytes(b"x")
    (tmp_path / "x.names.json").write_bytes(b'["face","hand"]')
    other = tmp_path / "x\u9854.pt"
    other.write_bytes(b"x")
    (tmp_path / "x\u9854.names.json").write_bytes(b'["face","hand"]')

    assert resolve_class_ids(str(pt), ["face", "\u9854"]) == [0]
    assert resolve_class_ids(str(other), ["hands"]) == []

    # Other characters are escaped; ASCII names print as they are.
    printed = out.buffer.getvalue()
    assert b"class not found in x.pt, ignored: \\u9854" in printed
    assert b"class not found in x\\u9854.pt, ignored: hands" in printed


# --- Class names read from a checkpoint's metadata (AUTOMATIC1111) ---------

_RAN: list = []


def _side_effect(*args):
    """Stands for code a pickle could name: reading the names must never call
    it."""
    _RAN.append(args)
    return args


def _fake_checkpoint(path, monkeypatch, *, names, ema=False, old_format=False):
    """Write a .pt laid out like torch.save's zip: <dir>/data.pkl, the weights
    in <dir>/data/<n> (referenced by persistent id), and a version entry. The
    pickle names a model class of a module only present while it is written,
    a tensor rebuild function, and a function that must never run. Like a
    real nn.Module the model holds an OrderedDict, which the pickle fills
    item by item (SETITEMS) on whatever stands for that class."""
    import pickle
    import zipfile
    from collections import OrderedDict

    tasks = ModuleType("ultralytics.nn.tasks")
    rebuild = ModuleType("torch_like._utils")
    side = ModuleType("side_effects")
    side.run = _side_effect

    class DetectionModel:
        pass

    class Storage:
        pass

    def _rebuild_tensor(*args):
        return args

    DetectionModel.__module__ = tasks.__name__
    DetectionModel.__qualname__ = "DetectionModel"
    tasks.DetectionModel = DetectionModel
    Storage.__module__ = rebuild.__name__
    Storage.__qualname__ = "FloatStorage"
    rebuild.FloatStorage = Storage
    _rebuild_tensor.__module__ = rebuild.__name__
    _rebuild_tensor.__qualname__ = "_rebuild_tensor_v2"
    rebuild._rebuild_tensor_v2 = _rebuild_tensor

    class Tensor:
        def __init__(self, key):
            self.key = key

        def __reduce__(self):
            return (_rebuild_tensor, (Storage(), 0, (2,), (1,)))

    class Hook:
        def __reduce__(self):
            return (_side_effect, ("ran",))

    def model(n):
        m = DetectionModel.__new__(DetectionModel)
        m.__dict__.update({
            "training": False,
            "_parameters": {"w": Tensor(n)},
            "_modules": OrderedDict([("0", Tensor(n))]),
            "names": names,
            "yaml": {"nc": len(names) if names else 0},
            "hook": Hook(),
        })
        return m

    class Pickler(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, Storage):
                return ("storage", Storage, "0", "cpu", 2)
            return None

    _side_effect.__module__ = side.__name__
    _side_effect.__qualname__ = "run"
    for name, module in [
        ("ultralytics", ModuleType("ultralytics")),
        ("ultralytics.nn", ModuleType("ultralytics.nn")),
        (tasks.__name__, tasks),
        ("torch_like", ModuleType("torch_like")),
        (rebuild.__name__, rebuild),
        (side.__name__, side),
    ]:
        monkeypatch.setitem(sys.modules, name, module)

    ckpt = {
        "date": "2024-01-01",
        "version": "8.0.0",
        "model": model(0),
        "ema": model(1) if ema else None,
        "train_args": {"imgsz": 640},
    }
    if ema:
        ckpt["model"].names = ["wrong"]
    buf = io.BytesIO()
    Pickler(buf, protocol=2).dump(ckpt)
    if old_format:
        path.write_bytes(buf.getvalue())
        return
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("multi/data.pkl", buf.getvalue())
        z.writestr("multi/data/0", b"\0" * 8)
        z.writestr("multi/version", b"3\n")


@pytest.mark.parametrize(
    ("names", "ema"),
    [
        ({0: "face", 1: "hand"}, False),
        ({"0": "face", "1": "hand"}, True),
        (["face", "hand"], False),
    ],
    ids=["dict", "ema-string-keys", "list"],
)
def test_ui_reads_class_names_from_the_checkpoint_on_automatic1111(
    tmp_path, monkeypatch, names, ema
):
    # AUTOMATIC1111: the panel cannot load a .pt without a sidecar (the host
    # refuses it and prints "Error verifying pickled file ... may be
    # malicious"), so the CLASSES dropdown stayed empty until a detection. The
    # names are now read from the checkpoint's metadata, and neither the host's
    # torch.load nor Ultralytics is called, nor anything the file names.
    import torch

    pt = tmp_path / "multi.pt"
    _fake_checkpoint(pt, monkeypatch, names=names, ema=ema)
    _fake_host(monkeypatch)

    def refused(*args, **kwargs):
        raise AssertionError("the host would print its error report")

    monkeypatch.setattr(torch, "load", refused)
    sys.modules["modules.safe"].load = refused
    fake = _fake_ultralytics(monkeypatch, refused)
    _RAN.clear()

    assert get_model_class_names(str(pt)) == ["face", "hand"]
    assert resolve_class_ids(str(pt), ["hand"]) == [1]
    assert fake.calls == []
    assert _RAN == []

    # The file does name code that an ordinary unpickling would run.
    import pickle
    import zipfile

    class Plain(pickle.Unpickler):
        def persistent_load(self, pid):
            return None

    with zipfile.ZipFile(pt) as z, z.open("multi/data.pkl") as f:
        Plain(f).load()
    assert _RAN


@pytest.mark.parametrize(
    "case", ["no-names", "gap-in-ids", "old-format", "not-a-zip", "too-big"]
)
def test_checkpoint_without_usable_names_gives_none(tmp_path, monkeypatch, case):
    # Anything the reader does not recognize gives no names (as before, the
    # dropdown then fills after the first detection), never an error.
    from adetailer import classes

    pt = tmp_path / "multi.pt"
    if case == "not-a-zip":
        pt.write_bytes(b"not a checkpoint")
    else:
        _fake_checkpoint(
            pt, monkeypatch,
            names={0: "face", 2: "hand"} if case == "gap-in-ids"
            else None if case == "no-names" else {0: "face"},
            old_format=case == "old-format",
        )
    if case == "too-big":
        monkeypatch.setattr(classes, "_MAX_CHECKPOINT_PICKLE", 16)
    _fake_host(monkeypatch)
    fake = _fake_ultralytics(monkeypatch, _unreadable)
    _RAN.clear()

    assert get_model_class_names(str(pt)) == []
    assert fake.calls == []
    assert _RAN == []


def _checkpoint_with_pickle(path, stream):
    import zipfile

    with zipfile.ZipFile(path, "w") as z:
        z.writestr("x/data.pkl", stream)


@pytest.mark.parametrize(
    "put",
    [b"r" + (1 << 22).to_bytes(4, "little"), b"p%d\n" % (1 << 22)],
    ids=["LONG_BINPUT", "PUT"],
)
def test_memo_index_of_a_checkpoint_asks_for_no_memory(tmp_path, monkeypatch, put):
    # The Unpickler grows its memo table to the index it is handed (16 bytes
    # each), whatever the size of the stream: a 9-byte pickle, within the size
    # limit, could ask for tens of GB as soon as the detector was picked.
    import tracemalloc

    pt = tmp_path / "memo.pt"
    _checkpoint_with_pickle(pt, b"\x80\x02N" + put + b".")
    _fake_host(monkeypatch)
    fake = _fake_ultralytics(monkeypatch, _unreadable)

    tracemalloc.start()
    try:
        assert get_model_class_names(str(pt)) == []
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < 16 * 1024 * 1024  # 67 MB without the check, at this index
    assert fake.calls == []


def test_checkpoint_with_a_large_memo_keeps_its_names(tmp_path, monkeypatch):
    # Past 255 entries a real pickle writes LONG_BINPUT too, and a name may
    # hold the byte of that opcode: only the opcodes themselves are read.
    names = {i: f"r\xff\uffff{i}" for i in range(300)}
    pt = tmp_path / "many.pt"
    _fake_checkpoint(pt, monkeypatch, names=names)
    _fake_host(monkeypatch)
    fake = _fake_ultralytics(monkeypatch, _unreadable)

    assert get_model_class_names(str(pt)) == list(names.values())
    assert fake.calls == []


@pytest.mark.parametrize(
    "stream",
    [b"", b"\x80\x02", b"\x80\x02X\xff\xff\xff\x7fabc.", b"\x80\x02\xff."],
    ids=["empty", "no-stop", "length-past-the-end", "unknown-opcode"],
)
def test_checkpoint_with_a_broken_pickle_gives_none(tmp_path, monkeypatch, stream):
    pt = tmp_path / "broken.pt"
    _checkpoint_with_pickle(pt, stream)
    _fake_host(monkeypatch)
    fake = _fake_ultralytics(monkeypatch, _unreadable)

    assert get_model_class_names(str(pt)) == []
    assert fake.calls == []


def test_ui_still_loads_the_pt_where_the_webui_allows_it(tmp_path, monkeypatch):
    # Elsewhere (Forge Neo, classic Forge) the names keep coming from
    # Ultralytics, as before: the checkpoint reader is only the fallback.
    pt = tmp_path / "multi.pt"
    _fake_checkpoint(pt, monkeypatch, names={0: "class0", 1: "class1"})
    modules = ModuleType("modules")
    modules.shared = SimpleNamespace(cmd_opts=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "modules", modules)
    monkeypatch.setitem(sys.modules, "modules.shared", modules.shared)
    fake = _fake_ultralytics(monkeypatch, lambda path: {0: "face", 1: "hand"})

    assert get_model_class_names(str(pt)) == ["face", "hand"]
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "sidecar",
    [
        # Only the classes one needs, with their own numbers.
        b'{"names": {"0": "face", "2": "hand"}}',
        b'{"0": "face", "2": "hand"}',
        # A place without a name moved the names after it one down.
        b'{"names": {"0": "face", "1": null, "2": "hand"}}',
        b'{"names": ["face", null, "hand"]}',
        b'["face", null, "hand"]',
        # Numbered from 1, and a number that is not a class.
        b'{"names": {"1": "face", "2": "hand"}}',
        b'{"1": "face", "2": "hand"}',
        b'{"-1": "face", "0": "hand"}',
        b'{"0": "face", "1000000000": "hand"}',
    ],
)
def test_a_sidecar_with_missing_classes_is_not_used(
    tmp_path, monkeypatch, capsys, sidecar
):
    # The names were packed one after the other: "hand" (class 2) selected
    # class 1, another part, without a word.
    pt = tmp_path / "parts.pt"
    pt.write_bytes(b"x")
    (tmp_path / "parts.names.json").write_bytes(sidecar)
    names = {0: "face", 1: "eyes", 2: "hand"}
    _fake_ultralytics(monkeypatch, lambda path: names)

    assert get_model_class_names(str(pt)) == ["face", "eyes", "hand"]
    assert resolve_class_ids(str(pt), ["hand"]) == [2]
    assert resolve_class_ids(str(pt), ["2"]) == [2]
    out = capsys.readouterr().out
    assert out.count("parts.names.json is not used") == 1
    assert out.isascii()
    assert str(tmp_path) not in out


def test_a_sidecar_with_missing_classes_is_named_once(tmp_path, monkeypatch, capsys):
    # Names that were not found are looked up again each time: one line until
    # the refresh button, which reads the file again.
    pt = tmp_path / "parts.pt"
    pt.write_bytes(b"x")
    (tmp_path / "parts.names.json").write_bytes(b'{"0": "face", "2": "hand"}')
    _fake_ultralytics(monkeypatch, _unreadable)

    for _ in range(3):
        assert get_model_class_names(str(pt)) == []
    assert capsys.readouterr().out.count("is not used") == 1
    get_model_class_names.cache_clear()
    assert get_model_class_names(str(pt)) == []
    assert capsys.readouterr().out.count("is not used") == 1


def test_the_older_json_with_missing_classes_is_skipped_without_a_message(
    tmp_path, monkeypatch, capsys
):
    # <model>.json is often another program's file.
    pt = tmp_path / "parts.pt"
    pt.write_bytes(b"x")
    (tmp_path / "parts.json").write_bytes(b'{"2024": "a note", "2025": "another"}')
    _fake_ultralytics(monkeypatch, lambda path: {0: "face"})

    assert get_model_class_names(str(pt)) == ["face"]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "sidecar",
    [
        b'{"names": {"2": "hand", "0": "face", "1": "eyes"}}',
        b'{"2": "hand", "0": "face", "1": "eyes"}',
        b'{"names": ["face", "eyes", "hand"]}',
        b'["face", "eyes", "hand"]',
    ],
)
def test_a_sidecar_with_every_class_is_read_in_any_order(
    tmp_path, monkeypatch, capsys, sidecar
):
    pt = tmp_path / "parts.pt"
    pt.write_bytes(b"x")
    (tmp_path / "parts.names.json").write_bytes(sidecar)
    _fake_ultralytics(monkeypatch, _unreadable)

    assert get_model_class_names(str(pt)) == ["face", "eyes", "hand"]
    assert resolve_class_ids(str(pt), ["hand"]) == [2]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        ('["1","2","3"]', {"1": [0], "2": [1], "3": [2], "0": [0]}),
        # Digits in A-Z order, as a dataset's folders are listed.
        ('["0","1","10","2"]', {"0": [0], "1": [1], "10": [2], "2": [3], "3": [3]}),
        # Unchanged: names that are no numbers, or are their own number.
        ('["face","hand","eye"]', {"1": [1], "2": [2]}),
        ('["0","1","2"]', {"0": [0], "1": [1], "2": [2]}),
    ],
)
def test_a_class_named_with_a_number_is_found_by_its_name(
    tmp_path, monkeypatch, capsys, names, expected
):
    # The class "1" picked in the menu was read as the class number 1, which
    # is another class of such a detector.
    pt = tmp_path / "x.pt"
    pt.write_bytes(b"x")
    (tmp_path / "x.names.json").write_text(names, encoding="utf-8")
    _fake_ultralytics(monkeypatch, _unreadable)

    assert {t: resolve_class_ids(str(pt), [t]) for t in expected} == expected
    assert capsys.readouterr().out == ""


def test_classes_with_the_same_name_are_selected_together(tmp_path, monkeypatch, capsys):
    # "left hand" and "right hand" both renamed "hand": the filter took the
    # first one only, and "Hand" none, so every class was inpainted.
    pt = tmp_path / "x.pt"
    pt.write_bytes(b"x")
    (tmp_path / "x.names.json").write_bytes(b'["hand","face","hand","Eye","eye"]')
    _fake_ultralytics(monkeypatch, _unreadable)

    assert resolve_class_ids(str(pt), ["hand"]) == [0, 2]
    assert resolve_class_ids(str(pt), ["Hand"]) == [0, 2]
    assert resolve_class_ids(str(pt), ["hand", "face"]) == [0, 2, 1]
    # A number is still that class alone.
    assert resolve_class_ids(str(pt), ["2"]) == [2]
    assert capsys.readouterr().out == ""
    # Names that differ stay ambiguous.
    assert resolve_class_ids(str(pt), ["EYE"]) == []
    assert "ignored: EYE" in capsys.readouterr().out
