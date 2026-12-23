"""What the detailer passes leave behind for the next image of the job.

Whole generations on the stand-in host of tests/test_saved_parameters.py: the
real postprocess_image(), detailer pass and before_process_batch() of
scripts/!adetailer.py, with what the WebUI keeps outside `p` faked as
AUTOMATIC1111 and Forge Neo have it. No WebUI, no model.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from tests.test_saved_parameters import _Host, _host_before_process_batch, _tab

_PHOTO, _CROP = object(), object()


# ── Forge Neo: the reference pictures of an edit model ──────────────────────


def _forge_neo(monkeypatch, latents=(), **state):
    """Forge Neo's backend.args, whose dynamic_args is one class for all."""
    class dynamic_args:  # noqa: N801 — the host's name
        ref_latents = list(latents)
        image_slots = state.get("image_slots")
        moss_reference_method = state.get("method")
        moss_ref_kv = state.get("kv")

        @classmethod
        def reset(cls):
            # As the host does every time it loads a model.
            cls.ref_latents.clear()
            cls.image_slots = cls.moss_reference_method = cls.moss_ref_kv = None

    monkeypatch.setitem(sys.modules, "backend.args", SimpleNamespace(dynamic_args=dynamic_args))
    return dynamic_args


def _klein(dynamic):
    # get_learned_conditioning of Flux.2 Klein, with "[Klein] Enable Reference".
    dynamic.ref_latents = [_CROP]


def _emptied(dynamic):
    # Anima with its reference off, as during the pass: the same list, emptied.
    dynamic.ref_latents.clear()


def _own_checkpoint(dynamic):
    # The tab's checkpoint is loaded, then its prompt encoded.
    dynamic.reset()
    dynamic.ref_latents = [_CROP]


@pytest.mark.parametrize("fails", [(), (0,), (0, 1)])
@pytest.mark.parametrize("left_by_pass", [_klein, _emptied, _own_checkpoint])
@pytest.mark.parametrize("main", [[], [_PHOTO]])
def test_the_next_image_keeps_the_references_of_the_main_generation(
    monkeypatch, main, left_by_pass, fails
):
    # The main generation reuses its cached conds for the next image with the
    # same prompt, and only encoding a prompt writes the references: the next
    # image was drawn with the face crop of the last pass as its reference
    # ([] = txt2img), or without the user's photo.
    dynamic = _forge_neo(monkeypatch, main)
    seen = []

    def on_pass():
        seen.append(list(dynamic.ref_latents))
        left_by_pass(dynamic)

    job = _Host([_tab(), _tab()], on_pass=on_pass, fails=fails)
    job.start()
    job.image_parameters()

    assert len(seen) == 4  # two tabs, two faces
    assert dynamic.ref_latents == main
    # Another image of the same batch, then the next batch.
    job.image_parameters(1)
    assert dynamic.ref_latents == main
    _host_before_process_batch(job, 1)
    assert dynamic.ref_latents == main


def test_a_cancelled_pass_gives_the_references_back(monkeypatch):
    dynamic = _forge_neo(monkeypatch, [_PHOTO])
    job = _Host([_tab()], on_pass=lambda: _klein(dynamic), cancel_at=0)
    job.start()
    job.image_parameters()

    assert dynamic.ref_latents == [_PHOTO]


def test_run_adetailer_on_an_image_gives_the_references_back(monkeypatch):
    # The next Generate may still have the conds of the one before in cache.
    dynamic = _forge_neo(monkeypatch, [_PHOTO])
    job = _Host([_tab()], on_pass=lambda: _klein(dynamic), standalone=True)
    args = job.script.get_args(job.p, True, False, *job.tabs)[0]

    assert job.script._postprocess_image_inner(
        job.p, SimpleNamespace(image=job.image), args
    )
    assert dynamic.ref_latents == [_PHOTO]


def test_the_references_of_a_reloaded_main_model_come_back_for_the_next_batch(monkeypatch):
    # After a tab with its own checkpoint the host loads the main model again
    # as the next batch starts, which empties the references.
    dynamic = _forge_neo(monkeypatch, [_PHOTO], image_slots=[7], method="index", kv="main")

    def on_pass():
        _own_checkpoint(dynamic)
        dynamic.image_slots, dynamic.moss_reference_method = [1, 2], "offset"
        dynamic.moss_ref_kv = "crop"

    job = _Host([_tab()], on_pass=on_pass)
    job.start()
    for batch in (1, 2):
        job.image_parameters()
        # The model works the last one out again from the references.
        assert (dynamic.image_slots, dynamic.moss_reference_method, dynamic.moss_ref_kv) == (
            [7], "index", None,
        )
        dynamic.reset()
        _host_before_process_batch(job, batch)
        assert dynamic.ref_latents == [_PHOTO]
        assert (dynamic.image_slots, dynamic.moss_reference_method) == ([7], "index")


def test_a_new_job_does_not_get_the_references_of_the_job_before(monkeypatch):
    # The Batch tab of img2img runs every file with the same p.
    dynamic = _forge_neo(monkeypatch, [_PHOTO])
    job = _Host([_tab()], on_pass=lambda: _klein(dynamic))
    job.start()
    job.image_parameters()

    other = object()
    dynamic.ref_latents = [other]
    _host_before_process_batch(job, 0)
    assert dynamic.ref_latents == [other]
    # Nothing found in this file's first image: no pass ran since.
    _host_before_process_batch(job, 1)
    assert dynamic.ref_latents == [other]


def test_a_crop_that_a_pass_encoded_but_never_used_is_dropped(monkeypatch):
    # Cancelled or failed between the two: the crop waits on the model, and
    # the next prompt encoded (the next Generate) would take it as reference.
    dynamic = _forge_neo(monkeypatch)
    model = SimpleNamespace(ini_latent=None)
    monkeypatch.setitem(
        sys.modules, "modules.sd_models",
        SimpleNamespace(model_data=SimpleNamespace(sd_model=model)),
    )

    def on_pass():
        model.ini_latent = _CROP

    job = _Host([_tab()], on_pass=on_pass, fails=(0, 1))
    job.start()
    job.image_parameters()
    assert (model.ini_latent, dynamic.ref_latents) == (None, [])

    # A pass that lost the model it started with: never an error of its own.
    def unload():
        sys.modules["modules.sd_models"].model_data.sd_model = None

    model.ini_latent = _PHOTO
    job = _Host([_tab()], on_pass=unload)
    job.start()
    job.image_parameters()
    assert len(job.passes) == 2
    sys.modules["modules.sd_models"].model_data.sd_model = model

    # What was there before the pass is the main generation's: it stays.
    model.ini_latent = _PHOTO
    job = _Host([_tab()])
    job.start()
    job.image_parameters()
    assert model.ini_latent is _PHOTO


@pytest.mark.parametrize(
    "backend",
    [None, SimpleNamespace(), SimpleNamespace(dynamic_args={}),
     SimpleNamespace(dynamic_args=SimpleNamespace(ref_latents=None))],
)
def test_a_webui_without_references_is_left_alone(monkeypatch, backend):
    if backend is None:
        monkeypatch.delitem(sys.modules, "backend.args", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "backend.args", backend)
    before = repr(backend)
    job = _Host([_tab()])
    job.start()
    job.image_parameters()
    _host_before_process_batch(job, 1)

    assert len(job.passes) == 2
    assert repr(backend) == before


# ── AUTOMATIC1111: the sampler of a main img2img ────────────────────────────


class _Model:
    def __init__(self, **attributes):
        self.device = "cuda"
        vars(self).update(attributes)


def _sampler(name, model):
    # KDiffusionSampler: bound to the model at the moment it is made.
    return SimpleNamespace(
        name=name, model_wrap=SimpleNamespace(inner_model=model)
    )


def _a1111_img2img(monkeypatch, *, create=_sampler, same_configuration=False, img2img=True):
    """A main job on AUTOMATIC1111 with one checkpoint kept in memory, whose
    tab has its own checkpoint: the pass empties the main model (device
    "meta") and loads a new one, unless both have the same configuration."""
    made = []

    def create_sampler(name, model):
        made.append((name, model))
        return create(name, model)

    samplers = SimpleNamespace(create_sampler=create_sampler)
    monkeypatch.setitem(sys.modules, "modules", SimpleNamespace(sd_samplers=samplers))
    monkeypatch.setitem(sys.modules, "modules.sd_samplers", samplers)
    main = _Model()

    def reload_model_weights():
        if not same_configuration:
            job.p.sd_model.device = "meta"
            job.p.sd_model = _Model()

    job = _Host([_tab()], on_pass=reload_model_weights)
    job.start()
    job.p.sd_model = main
    job.p.sampler_name = "Euler a"
    # init(), once per job, before the first batch.
    job.p.sampler = _sampler("Euler a", main)
    if img2img:
        job.p.init_images = [job.image]

    def batch(n):
        if n:
            reload_model_weights()
        _host_before_process_batch(job, n)

    return job, batch, made


def test_an_img2img_batch_after_a_tab_checkpoint_samples_with_the_loaded_model(monkeypatch):
    # The second image was sampled with the emptied model: "Tensor on device
    # meta is not on the expected device", and the whole job was lost.
    job, batch, made = _a1111_img2img(monkeypatch)
    for n in range(3):
        batch(n)
        bound = job.p.sampler.model_wrap.inner_model
        assert bound is job.p.sd_model
        assert bound.device == "cuda"
        assert job.p.sampler.name == "Euler a"
        job.image_parameters()
    assert [name for name, _model in made] == ["Euler a", "Euler a"]


@pytest.mark.parametrize("case", ["same configuration", "txt2img", "first batch", "no pass", "Forge"])
def test_a_sampler_that_still_fits_is_left_alone(monkeypatch, case):
    # Another extension may have changed it.
    job, batch, made = _a1111_img2img(
        monkeypatch,
        same_configuration=case == "same configuration",
        img2img=case != "txt2img",
    )
    own = job.p.sampler
    if case != "no pass":
        job.image_parameters()
    if case == "Forge":
        # Its samplers do not run the model they were made with.
        job.p.sd_model.forge_objects = object()
        _host_before_process_batch(job, 1)
    else:
        batch(0 if case == "first batch" else 1)

    assert job.p.sampler is own
    assert made == []


def _no_such_sampler(_name, _model):
    msg = "bad sampler name"
    raise AssertionError(msg)


@pytest.mark.parametrize("case", ["fails", "no function", "no sampler", "unknown sampler"])
def test_a_sampler_that_cannot_be_made_again_never_stops_the_batch(monkeypatch, case):
    job, batch, _made = _a1111_img2img(
        monkeypatch, create=_no_such_sampler if case == "fails" else _sampler
    )
    if case == "no function":
        monkeypatch.setitem(sys.modules, "modules", SimpleNamespace(sd_samplers=SimpleNamespace()))
    if case == "no sampler":
        job.p.sampler = None
    if case == "unknown sampler":
        job.p.sampler = SimpleNamespace()
    own = job.p.sampler
    job.image_parameters()
    job.p.extra_generation_params["ADetailer resolved prompt"] = "green eyes"

    batch(1)

    assert job.p.sampler is own
    # The rest of the hook ran.
    assert "ADetailer resolved prompt" not in job.p.extra_generation_params
