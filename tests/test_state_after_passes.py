"""What the detailer passes leave behind for the next image of the job.

Whole generations on the stand-in host of tests/test_saved_parameters.py: the
real postprocess_image(), detailer pass and before_process_batch() of
scripts/!adetailer.py, with what the WebUI keeps outside `p` faked as
AUTOMATIC1111 and Forge Neo have it. No WebUI, no model.
"""

from __future__ import annotations

import gc
import re
import sys
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tests.test_pipeline import _script_filter_of
from tests.test_saved_parameters import _Host, _host_before_process_batch, _host_line, _tab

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


def test_the_picture_of_a_pid_generation_comes_back_for_the_next_batch(monkeypatch):
    # PiD as the main model in img2img: init(), once per job, gives the model
    # the picture and the strength. The tab's checkpoint empties both, and the
    # next batch stopped: "'NoneType' object has no attribute 'clone'".
    dynamic = _forge_neo(monkeypatch)
    dynamic.lq_latent = main = ["picture", "strength"]

    def empty():
        dynamic.lq_latent = [None, None]

    def on_pass():
        empty()
        dynamic.lq_latent[0] = "crop"

    job = _Host([_tab()], on_pass=on_pass)
    job.start()
    for batch in (1, 2):
        job.image_parameters()
        assert dynamic.lq_latent == main
        empty()  # the main model is loaded again
        _host_before_process_batch(job, batch)
        assert dynamic.lq_latent == ["picture", "strength"]


def test_a_tall_pid_picture_comes_back_whole(monkeypatch):
    # Over 2048 pixels of height Forge Neo samples PiD in windows and leaves
    # the slice of the last one in place of the picture.
    dynamic = _forge_neo(monkeypatch)
    dynamic.lq_latent = ["slice", "strength"]
    dynamic.context_handler = SimpleNamespace(orig_lq_latent="picture")

    def on_pass():
        dynamic.lq_latent, dynamic.context_handler = [None, None], None

    job = _Host([_tab()], on_pass=on_pass)
    job.p.init_images = [job.image]
    job.start()
    job.image_parameters()
    dynamic.lq_latent = [None, None]
    _host_before_process_batch(job, 1)
    assert dynamic.lq_latent == ["picture", "strength"]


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


def _a1111_img2img(monkeypatch, *, create=_sampler, same_configuration=False, img2img=True, **model):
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
    main = _Model(**model)

    def reload_model_weights():
        if not same_configuration:
            job.p.sd_model.device = "meta"
            job.p.sd_model = _Model(**model)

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


@pytest.mark.parametrize("case", ["same configuration", "txt2img", "first batch", "no pass"])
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
    batch(0 if case == "first batch" else 1)

    assert job.p.sampler is own
    assert made == []


def test_a_forge_img2img_batch_samples_with_the_model_loaded_again(monkeypatch):
    # Forge Neo: the sampler reads the LoRAs from the model
    # it was made with. The second image was drawn with the model loaded
    # before the tab's checkpoint and the LoRAs of the last pass.
    job, batch, made = _a1111_img2img(monkeypatch, forge_objects="new")
    for n in range(3):
        batch(n)
        # process_images_inner: the LoRAs of the main prompt.
        job.p.sd_model.forge_objects = f"main prompt, image {n}"
        assert job.p.sampler.model_wrap.inner_model.forge_objects == f"main prompt, image {n}"
        job.p.sd_model.forge_objects = "tab"
        job.image_parameters()
    assert len(made) == 2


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


# ── Forge Neo: the pictures of Image Stitch ─────────────────────────────────


class _Engine(SimpleNamespace):
    """A model loaded, which a weak reference can follow as the host's."""


class _NeoWithImageStitch:
    """Forge Neo with an edit model, as far as its references go: the loaded
    model holds the pictures Image Stitch encoded, a prompt that is encoded
    copies them where the sampling reads them, and a prompt found in the
    cache does not. ``tab``: the loading parameters of the tab's pass, and
    whether its model takes references."""

    def __init__(self, monkeypatch, tab):
        self.tab = tab
        self.dynamic = _forge_neo(monkeypatch)
        neo = self

        class ModelData(SimpleNamespace):
            # The model of the settings, loaded or not.
            forge_loading_parameters = property(lambda _self: neo.wanted)

        self.data = ModelData(sd_model=None)
        monkeypatch.setitem(
            sys.modules, "modules.sd_models", SimpleNamespace(model_data=self.data)
        )
        self.wanted, self.loaded = ("main", True), None
        self.cache = {}  # the class's own, shared by the generations
        self.stitched = 0  # pictures encoded
        self.encoded = []  # main prompts encoded

        class ImageStitch:  # the host's own process()
            cached_parameters = None

            @staticmethod
            def process(p):
                pictures = neo.pictures if neo.loaded[1] else []
                key = (neo.wanted, tuple(map(id, pictures))) if pictures else None
                if ImageStitch.cached_parameters == key:
                    return
                p.cache = neo.cache = {}
                neo.data.sd_model.ref_latents.clear()
                ImageStitch.cached_parameters = key
                neo.data.sd_model.ref_latents.extend(pictures)
                neo.stitched += len(pictures)

        self.stitch = ImageStitch

    def reload(self):
        if self.loaded != self.wanted:
            self.dynamic.reset()
            self.data.sd_model = _Engine(ref_latents=[], ini_latent=None)
            self.loaded = self.wanted
            self.data.forge_hash = str(self.wanted)

    def encode(self, prompt, cache):
        if cache.get("key") != (prompt, self.wanted):
            cache["key"] = (prompt, self.wanted)
            self.dynamic.ref_latents = list(self.data.sd_model.ref_latents)
            return True
        return False

    def on_pass(self):
        main, self.wanted = self.wanted, self.tab or self.wanted
        self.reload()
        self.encode("face", {})
        self.wanted = main

    def job(self, **host):
        job = _Host([_tab()], on_pass=self.on_pass, **host)
        host_globals = job.script.postprocess_image.__globals__
        host_globals["scripts"].scripts_data.append(SimpleNamespace(script_class=self.stitch))
        host_globals["preserve_prompts"] = lambda _p: nullcontext()
        host_globals["Processed"] = lambda *_args: SimpleNamespace()
        return job

    def generate(self, prompts, pictures):
        """The references each image of the job was drawn with."""
        self.pictures = pictures
        job = self.job()
        job.p.seed = 1
        job.p.cache = self.cache
        job.p.scripts = SimpleNamespace(
            before_process=lambda _p: None, postprocess=lambda _p, _processed: None,
            process=self.stitch.process,
        )
        self.reload()
        job.start()
        self.stitch.process(job.p)
        seen = []
        for n, prompt in enumerate(prompts):
            self.reload()
            _host_before_process_batch(job, n)
            if self.encode(prompt, job.p.cache):
                self.encoded.append(prompt)
            seen.append(list(self.dynamic.ref_latents))
            job.image_parameters()
        assert len(job.passes) == 2 * len(prompts)
        return seen


# A tab's own VAE or text encoder, its own SDXL checkpoint, and none.
_TAB_MODELS = [("main + own VAE", True), ("SDXL", False), None]


@pytest.mark.parametrize("tab", _TAB_MODELS)
def test_the_image_stitch_pictures_stay_for_the_next_images(monkeypatch, tab):
    # Image Stitch did not notice that the main model was loaded again: the
    # next images were drawn without its pictures, until they were changed.
    neo = _NeoWithImageStitch(monkeypatch, tab)
    photo = [_PHOTO]

    assert neo.generate(["a girl", "a girl", "a cat"], photo) == [photo] * 3
    assert neo.generate(["a cat"], photo) == [photo]
    assert neo.generate(["a dog", "a girl"], photo) == [photo] * 2
    if tab is None:
        # Nothing was loaded again, and nothing is encoded again.
        assert neo.stitched == 1


@pytest.mark.parametrize("tab", _TAB_MODELS)
def test_pictures_taken_out_of_image_stitch_leave_the_next_generation(monkeypatch, tab):
    # The prompt in cache was encoded with the picture: Image Stitch must
    # still see that its pictures changed, and drop it.
    neo = _NeoWithImageStitch(monkeypatch, tab)
    assert neo.generate(["a girl"], [_PHOTO]) == [[_PHOTO]]
    assert neo.generate(["a girl"], []) == [[]]
    assert neo.encoded == ["a girl", "a girl"]
    # And without pictures nothing is dropped, generation after generation.
    neo.generate(["a girl"], [])
    assert neo.stitch.cached_parameters is None


@pytest.mark.parametrize("tab", _TAB_MODELS[:2])
def test_run_adetailer_on_an_image_leaves_the_image_stitch_pictures(monkeypatch, tab):
    # The generation before has no model of a tab: one would already have made
    # Image Stitch forget its pictures, whatever the run on an image does.
    neo = _NeoWithImageStitch(monkeypatch, None)
    assert neo.generate(["a girl"], [_PHOTO]) == [[_PHOTO]]
    assert neo.stitch.cached_parameters

    neo.tab = tab
    job = neo.job(standalone=True)
    args = job.script.get_args(job.p, True, False, *job.tabs)[0]
    neo.reload()
    job.script._postprocess_image_inner(job.p, SimpleNamespace(image=job.image), args)

    neo.tab = None
    assert neo.generate(["a cat"], [_PHOTO]) == [[_PHOTO]]


class _NeoTabs(_NeoWithImageStitch):
    """The same with one model per tab, None for the main one, and the pass's
    own setup_conds(), which the host calls once the model is loaded."""

    def __init__(self, monkeypatch, tabs, *, fails=(), own_hook=False):
        super().__init__(monkeypatch, None)
        self.tabs, self.fails, self.own_hook = tabs, fails, own_hook
        self.passes = []  # (tab, the references its region was redrawn with)
        self.p2, self.p2s, self.hooked = None, [], 0

    def on_pass(self):
        region = len(self.passes)
        n = region // 2 % len(self.tabs)
        main, self.wanted = self.wanted, self.tabs[n] or self.wanted
        try:
            self.reload()
            if region in self.fails:
                self.passes.append((n, "failed"))
                raise RuntimeError("out of memory")
            self.p2.setup_conds()
            self.passes.append((n, list(self.dynamic.ref_latents)))
        finally:
            self.wanted = main

    def job(self, **host):
        neo = self

        class Pass(SimpleNamespace):
            def setup_conds(self):
                neo.encode("face", {})

        job = _Host([_tab() for _ in self.tabs], on_pass=self.on_pass, **host)
        host_globals = job.script.postprocess_image.__globals__
        host_globals["scripts"].scripts_data.append(SimpleNamespace(script_class=self.stitch))
        host_globals["preserve_prompts"] = lambda _p: nullcontext()
        host_globals["Processed"] = lambda *_args: SimpleNamespace()
        get_i2i_p = job.script.get_i2i_p

        def get_pass(*args):
            i2i = Pass(**vars(get_i2i_p(*args)))
            if neo.own_hook:  # another extension's, on the pass itself
                def hook():
                    neo.hooked += 1
                    Pass.setup_conds(i2i)

                i2i.setup_conds = hook
            return i2i

        def process_images(p2):
            neo.p2 = p2
            neo.p2s.append(p2)
            return job.process_images(p2)

        job.script.get_i2i_p = get_pass
        host_globals["process_images"] = process_images
        return job

    def run(self, pictures, *, images=1, batches=1):
        self.pictures, self.passes = pictures, []
        job = self.job()
        job.p.seed = 1
        job.p.scripts = SimpleNamespace(
            before_process=lambda _p: None, postprocess=lambda _p, _processed: None,
            process=self.stitch.process,
        )
        self.reload()
        job.start()
        self.stitch.process(job.p)
        for n in range(batches):
            self.reload()
            _host_before_process_batch(job, n)
            self.encode("a girl", {})
            for i in range(images):
                job.image_parameters(i)
        assert len(self.passes) == 2 * len(self.tabs) * images * batches
        return self.passes


_VAE_TAB, _SDXL_TAB, _ = _TAB_MODELS


@pytest.mark.parametrize("own_hook", [False, True])
@pytest.mark.parametrize(
    "tabs",
    [
        [_VAE_TAB, None],
        [_SDXL_TAB, None],
        [None, _VAE_TAB],
        [None, _SDXL_TAB, None],
        [_VAE_TAB, None, _SDXL_TAB, None],
        [None, None],
        # Its own checkpoint is the main one: the WebUI loads nothing again.
        [_VAE_TAB, ("main", True)],
    ],
)
def test_the_image_stitch_pictures_reach_every_tab_on_the_main_model(
    monkeypatch, tabs, own_hook
):
    # The tab after one with its own VAE, text encoder or checkpoint made the
    # WebUI load the main model again inside its pass, without the pictures;
    # so did the tabs of the second picture of Batch size.
    neo = _NeoTabs(monkeypatch, tabs, own_hook=own_hook)
    main = [tab is None or tab == ("main", True) for tab in tabs]

    passes = neo.run([_PHOTO], images=2, batches=2)

    assert [refs for n, refs in passes if main[n]] == [[_PHOTO]] * 8 * sum(main)
    # Encoded for the main model: a tab on another one never gets them.
    assert [refs for n, refs in passes if not main[n]] == [[]] * 8 * (len(tabs) - sum(main))
    # Nothing of it stays on the pass.
    assert all(("setup_conds" in vars(p2)) is own_hook for p2 in neo.p2s)
    assert neo.hooked == (len(passes) if own_hook else 0)
    # And the next generation still has them, once.
    assert neo.run([_PHOTO])[2 * main.index(True)][1] == [_PHOTO]


def test_a_later_tab_gets_no_picture_that_is_not_there(monkeypatch):
    neo = _NeoTabs(monkeypatch, [_VAE_TAB, None])

    assert [refs for _n, refs in neo.run([], images=2)] == [[]] * 8


def test_a_failed_region_does_not_keep_the_pictures_from_the_next_ones(monkeypatch):
    neo = _NeoTabs(monkeypatch, [_VAE_TAB, None], fails=(1, 2))

    assert neo.run([_PHOTO]) == [(0, []), (0, "failed"), (1, "failed"), (1, [_PHOTO])]
    assert all("setup_conds" not in vars(p2) for p2 in neo.p2s)


@pytest.mark.parametrize("case", ["no forge_hash", "no setup_conds"])
def test_a_webui_without_what_the_pictures_need_runs_the_pass_as_before(monkeypatch, case):
    neo = _NeoTabs(monkeypatch, [_VAE_TAB, None])
    if case == "no forge_hash":
        reload = neo.reload

        def without():
            reload()
            vars(neo.data).pop("forge_hash", None)

        neo.reload = without
        assert neo.run([_PHOTO]) == [(0, []), (0, []), (1, []), (1, [])]
        return
    job = neo.job()
    given = job.script._postprocess_image_inner.__globals__["_stitched_references_in_pass"]
    p2 = SimpleNamespace()
    assert given(SimpleNamespace(_ad_model_changed=True, _ad_stitched=([1], (), "x")), p2) is None
    assert vars(p2) == {}


class _NeoAgain(_NeoTabs):
    """The same after another model has drawn the last part of the image
    (`then`: a hires fix, or a refiner), with Image Stitch as a script of the
    main generation: Forge Neo's own process(), its picture gallery in the
    script's arguments, and one prompt cache for the whole WebUI.
    ``encodes``: False with the edit model's reference option off."""

    def __init__(self, monkeypatch, tabs, *, encodes=True, older=False, **kwargs):
        super().__init__(monkeypatch, tabs, **kwargs)
        self.encodes, self.breaks = encodes, False
        self.asked = 0  # times Image Stitch ran
        self.tries = 0  # times it encoded, with or without a result
        self.emptied = 0  # times the WebUI's prompt cache was emptied
        self.dynamic.is_referencing = False
        neo = self

        class ImageStitch:
            cached_parameters = None
            args_from, args_to = (1, 4) if older else (1, 3)

            def process(self, p, enable, references, *_max_dim):
                neo.asked += 1
                assert len(_max_dim) == older
                pictures = list(references or []) if enable and neo.loaded[1] else []
                key = (neo.wanted, tuple(map(id, pictures))) if pictures else None
                if ImageStitch.cached_parameters == key:
                    return
                p.clear_prompt_cache()
                model = neo.data.sd_model
                model.ref_latents.clear()
                ImageStitch.cached_parameters = key
                if not pictures:
                    return
                neo.tries += 1
                neo.dynamic.is_referencing = True
                if neo.encodes:
                    model.ref_latents.append(pictures[0])
                if neo.breaks:
                    # Up to October 2026 the host leaves it on here.
                    raise RuntimeError("out of memory")
                if neo.encodes:
                    model.ref_latents.extend(pictures[1:])
                neo.dynamic.is_referencing = False

        self.stitch = ImageStitch

    def empty_cache(self):
        self.emptied += 1
        self.cache = {}

    def on_pass(self):
        self.p2.clear_prompt_cache = self.empty_cache
        super().on_pass()

    def load(self, model, refiner=False):
        """Another model takes the main one's place, whose choices are back
        in the settings right after: a hires fix, or a refiner, which leaves
        the references the main one was sampling with."""
        main, self.wanted = self.wanted, model
        sampling = list(self.dynamic.ref_latents)
        self.reload()
        if refiner:
            self.dynamic.ref_latents = sampling
        self.wanted = main

    def generate(  # noqa: PLR0913
        self, then=None, *, pictures=(_PHOTO,), enabled=True, images=1, batches=1,
        found=True, button=False, refiner=False,
    ):
        """One Generate: what each region was redrawn with, and what the main
        picture of each batch was drawn with. ``found``: ADetailer has regions to
        detail. ``button``: the gallery's hires button, which leaves the model
        loaded where it is."""
        self.passes, mains = [], []
        job = self.job(main=("1girl",) * images)
        if not found:
            job.classes = []
        script = self.stitch()
        job.p.seed = 1
        job.p.script_args = ("another script's", enabled, list(pictures), 1024, "more")
        job.p.clear_prompt_cache = self.empty_cache

        def process(p):
            script.process(p, *job.p.script_args[script.args_from : script.args_to])

        job.p.scripts = SimpleNamespace(
            alwayson_scripts=[SimpleNamespace(), script],
            before_process=lambda _p: None, postprocess=lambda _p, _processed: None,
            process=process,
        )
        if not button:
            self.reload()
        job.start()
        process(job.p)
        for n in range(batches):
            if not button:
                self.reload()
            _host_before_process_batch(job, n)
            # With the prompt in cache, the references are the last ones read.
            self.encode("a girl", self.cache)
            mains.append(list(self.dynamic.ref_latents))
            if then:
                self.load(then, refiner)
            for i in range(images):
                emptied = self.emptied
                job.image_parameters(i)
                if i < images - 1:
                    assert self.emptied == emptied  # by no pass
        assert all("setup_conds" not in vars(p2) for p2 in self.p2s)
        assert self.dynamic.is_referencing is False
        self.p = job.p
        return [refs for _n, refs in self.passes], mains


_KLEIN_TAB = ("another edit model", True)
_WITH = [_PHOTO]


@pytest.mark.parametrize("older", [False, True])
@pytest.mark.parametrize("images", [1, 2])
@pytest.mark.parametrize("then", [None, _VAE_TAB, _KLEIN_TAB, _SDXL_TAB])
def test_the_image_stitch_pictures_are_there_after_another_model_drew_the_image(
    monkeypatch, then, images, older
):
    # A hires fix or a refiner with another checkpoint, VAE or text encoder:
    # the main model came back inside the first pass without the pictures,
    # and none had been kept from it.
    neo = _NeoAgain(monkeypatch, [None], older=older)

    passes, mains = neo.generate(then, batches=2, images=images)

    assert passes == [_WITH] * 4 * images
    assert mains[0] == _WITH
    # Encoded again once for each time the main model is loaded.
    assert neo.tries == (3 if then else 1)
    # And the next Generate starts with them.
    assert neo.generate(then) == ([_WITH] * 2, [_WITH])


@pytest.mark.parametrize("then", [_KLEIN_TAB, _SDXL_TAB])
def test_the_image_stitch_pictures_are_there_after_a_refiner(monkeypatch, then):
    # txt2img and img2img, without any hires fix.
    neo = _NeoAgain(monkeypatch, [None, None])

    assert neo.generate(then, refiner=True, batches=2) == ([_WITH] * 8, [_WITH] * 2)
    # And the main generation still has the references it was sampling with.
    assert neo.dynamic.ref_latents == _WITH


@pytest.mark.parametrize("then", [None, _VAE_TAB, _KLEIN_TAB, _SDXL_TAB])
def test_only_the_tabs_on_the_main_model_have_the_pictures_encoded_again(monkeypatch, then):
    neo = _NeoAgain(monkeypatch, [None, _SDXL_TAB, None])
    assert neo.generate(then)[0] == [_WITH, _WITH, [], [], _WITH, _WITH]

    neo = _NeoAgain(monkeypatch, [_KLEIN_TAB, None])
    assert neo.generate(then)[0] == [[], [], _WITH, _WITH]


def test_a_tab_on_the_hires_checkpoint_is_not_given_the_pictures(monkeypatch):
    # "With hires fix, detail with the hires checkpoint": the model loaded is
    # already the tab's, and the pictures are not encoded for it.
    neo = _NeoAgain(monkeypatch, [_KLEIN_TAB])

    assert neo.generate(_KLEIN_TAB)[0] == [[], []]
    assert neo.tries == 1


@pytest.mark.parametrize("then", [None, _KLEIN_TAB])
def test_pictures_the_webui_had_already_lost_are_encoded_again(monkeypatch, then):
    # A hires fix with another model and nothing to detail: Image Stitch
    # believes its pictures are still in the main model, loaded again since.
    neo = _NeoAgain(monkeypatch, [None])
    neo.generate(_KLEIN_TAB, found=False)

    # The main picture of this Generate is the WebUI's own limit.
    assert neo.generate(then) == ([_WITH] * 2, [[]])
    # The one after has them everywhere.
    assert neo.generate(then) == ([_WITH] * 2, [_WITH])


def test_pictures_kept_from_another_model_are_not_given_to_the_main_one(monkeypatch):
    # The gallery's hires button leaves the hires model of the last Generate
    # loaded, and Image Stitch encodes into that one.
    old, new = object(), object()
    neo = _NeoAgain(monkeypatch, [None, _SDXL_TAB, None])
    neo.generate(_KLEIN_TAB, pictures=[old], found=False)
    process = neo.stitch.process

    def encode(self, p, enable, references, *args):
        # What is encoded depends on the model: tell the two apart.
        process(self, p, enable, [(neo.loaded[0], pic) for pic in references], *args)

    neo.stitch.process = encode
    passes, mains = neo.generate(_KLEIN_TAB, pictures=[new], button=True)

    assert mains == [[(_KLEIN_TAB[0], new)]]
    assert passes == [[("main", new)]] * 2 + [[]] * 2 + [[("main", new)]] * 2


def test_the_main_generation_keeps_its_prompts_in_cache(monkeypatch):
    # Image Stitch empties the WebUI's prompt cache each time it encodes.
    neo = _NeoAgain(monkeypatch, [None, None])

    neo.generate(_KLEIN_TAB, images=2)

    assert neo.tries == 2
    assert neo.emptied == 1  # by the main generation's own process()


@pytest.mark.parametrize("off", [{"pictures": ()}, {"enabled": False}])
def test_without_pictures_in_image_stitch_nothing_is_encoded(monkeypatch, off):
    neo = _NeoAgain(monkeypatch, [None])

    assert neo.generate(_KLEIN_TAB, images=2, **off) == ([[]] * 4, [[]])
    assert neo.tries == neo.emptied == 0
    # By the main generation only, before its image and after the passes.
    assert neo.asked == 2


def test_with_the_reference_option_off_the_pictures_are_tried_once_per_load(monkeypatch):
    # The model keeps none of them: each region would encode them again.
    neo = _NeoAgain(monkeypatch, [None, None], encodes=False)
    assert neo.generate(images=3)[0] == [[]] * 12
    assert neo.tries == 2

    neo = _NeoAgain(monkeypatch, [None, _SDXL_TAB, None], encodes=False)
    assert neo.generate(_KLEIN_TAB)[0] == [[]] * 6
    assert neo.tries == 3


def test_with_the_reference_option_off_the_next_generation_keeps_its_prompts(monkeypatch):
    # The same Generate again and again: the prompt cache was emptied by each.
    neo = _NeoAgain(monkeypatch, [None, None], encodes=False)

    for _ in range(4):
        assert neo.generate() == ([[]] * 4, [[]])

    assert neo.emptied == 1  # by the first one's own process()


@pytest.mark.parametrize("then", [None, _KLEIN_TAB])
def test_after_an_error_in_image_stitch_the_next_generation_has_the_pictures(monkeypatch, then):
    neo, two = _NeoAgain(monkeypatch, [None]), [_PHOTO, _CROP]
    neo.generate(_KLEIN_TAB, pictures=two, found=False)
    neo.breaks = True
    # Out of memory at the second picture: the regions are redrawn without
    # the first one too, and generate() checks that the host is not left
    # adding their crops to the pictures.
    assert neo.generate(then, pictures=two, images=2)[0] == [[]] * 4

    neo.breaks = False
    assert neo.generate(then, pictures=two) == ([two] * 2, [two])


def test_a_failed_first_region_leaves_the_pictures_to_the_second(monkeypatch):
    neo = _NeoAgain(monkeypatch, [None], fails=(0,))

    assert neo.generate(_KLEIN_TAB)[0] == ["failed", _WITH]


def test_a_refiner_inside_the_pass_is_not_given_the_pictures(monkeypatch):
    # The refiner takes the model's place while the pass samples, and the
    # host calls setup_conds() a second time for it.
    neo = _NeoAgain(monkeypatch, [None])
    refined = []
    on_pass = neo.on_pass

    def with_refiner():
        on_pass()
        neo.load(_KLEIN_TAB)
        neo.p2.setup_conds()
        refined.append(list(neo.data.sd_model.ref_latents))

    neo.on_pass = with_refiner

    assert neo.generate(_KLEIN_TAB)[0] == [_WITH] * 2
    assert refined == [[]] * 2


def test_the_model_tried_is_not_kept_in_memory(monkeypatch):
    # Several GB: the WebUI must be able to free it, whoever still has `p`.
    neo = _NeoAgain(monkeypatch, [None])
    neo.generate(_KLEIN_TAB)
    model = weakref.ref(neo.data.sd_model)
    assert neo.p._ad_stitch_tried() is model()

    neo.data.sd_model = None
    gc.collect()

    assert model() is None


@pytest.mark.parametrize("case", ["no loading parameters", "no scripts", "another WebUI"])
def test_a_webui_without_what_image_stitch_needs_runs_the_pass_as_before(monkeypatch, case):
    neo = _NeoAgain(monkeypatch, [None])
    if case == "no loading parameters":
        del type(neo.data).forge_loading_parameters
    elif case == "another WebUI":
        neo.stitch.__name__ = "AnotherScript"
    else:
        # As "Run ADetailer on an image", which has none.
        start = neo.job

        def without(**host):
            job = start(**host)
            inner = job.script._postprocess_image_inner

            def pass_without(p, *args, **kwargs):
                runner, p.scripts = p.scripts, None
                try:
                    return inner(p, *args, **kwargs)
                finally:
                    p.scripts = runner

            job.script._postprocess_image_inner = pass_without
            return job

        neo.job = without

    assert neo.generate(_KLEIN_TAB)[0] == [[]] * 2
    assert neo.tries == 1


# ── AUTOMATIC1111: Token merging ────────────────────────────────────────────


def _a1111_token_merging(monkeypatch, *, ratio=0.5, new_model=False, **attributes):
    """A main job whose model process_images() gave the Token merging ratio,
    before its first batch; each pass is a process_images() of its own."""
    calls = []

    def apply_token_merging(model, value):
        # The host's, without tomesd: nothing when the ratio is already that.
        calls.append(value)
        if getattr(model, "applied_token_merged_ratio", 0) != value:
            model.applied_token_merged_ratio = value

    monkeypatch.setitem(
        sys.modules, "modules.sd_models",
        SimpleNamespace(apply_token_merging=apply_token_merging),
    )

    def on_pass():
        apply_token_merging(job.p.sd_model, ratio)
        apply_token_merging(job.p.sd_model, 0)
        if new_model:
            # A tab's checkpoint of another type: the main one comes back as
            # a new object at the next batch.
            job.p.sd_model = _Model(**attributes)

    job = _Host([_tab()], on_pass=on_pass)
    job.start()
    job.p.sd_model = _Model(**attributes)
    job.p.get_token_merging_ratio = lambda: ratio
    apply_token_merging(job.p.sd_model, ratio)
    return job, calls


@pytest.mark.parametrize("new_model", [False, True])
@pytest.mark.parametrize("ratio", [0.5, 0])
def test_token_merging_stays_on_for_the_next_batches(monkeypatch, ratio, new_model):
    # The end of the pass took it off the model, and the WebUI does not put
    # it back: the second image was drawn without, and saved as if with it.
    job, _calls = _a1111_token_merging(monkeypatch, ratio=ratio, new_model=new_model)
    seen = []
    for batch in range(3):
        _host_before_process_batch(job, batch)
        seen.append(getattr(job.p.sd_model, "applied_token_merged_ratio", 0))
        job.image_parameters()
    assert seen == [ratio] * 3


@pytest.mark.parametrize("case", ["Forge", "no function", "no ratio", "no pass"])
def test_token_merging_is_left_to_a_webui_that_does_it_itself(monkeypatch, case):
    # Forge and reForge apply it at each sampling: one more call would patch
    # the model twice.
    attributes = {"forge_objects": object()} if case == "Forge" else {}
    job, calls = _a1111_token_merging(monkeypatch, **attributes)
    if case == "no function":
        monkeypatch.setitem(sys.modules, "modules.sd_models", SimpleNamespace())
    if case == "no ratio":
        del job.p.get_token_merging_ratio
    if case != "no pass":
        job.p._ad_pass_ran = True
    job.p.extra_generation_params["ADetailer resolved prompt"] = "green eyes"
    calls.clear()

    _host_before_process_batch(job, 1)

    assert calls == []
    # The rest of the hook ran.
    assert "ADetailer resolved prompt" not in job.p.extra_generation_params


# ── AUTOMATIC1111, Forge Neo: Tiling ────────────────────────────────────────


def _tiling_host(monkeypatch, webui, *, tiling=True, reloads=True):
    """A main job whose model process_images() made tile, once, before its
    first batch. `reloads`: each pass loads the tab's own checkpoint, so the
    WebUI loads the main one again before the next batch, without tiling.
    (the job, batch(n), whether the model loaded tiles, the calls)."""
    calls = []
    made = lambda **more: _Model(tiling_enabled=False, **more)  # noqa: E731

    def apply_circular_forge(model, enable=False):
        calls.append(enable)
        model.tiling_enabled = enable

    if webui == "AUTOMATIC1111":
        # The weights change inside the same model; undo_hijack() stops tiling.
        hijack = SimpleNamespace(circular_enabled=False)

        def apply_circular(enable):
            calls.append(enable)
            hijack.circular_enabled = enable

        hijack.apply_circular = apply_circular
        reload = lambda: setattr(hijack, "circular_enabled", False)  # noqa: E731
        tiles = lambda: hijack.circular_enabled  # noqa: E731
        apply = apply_circular
        model = made()
        monkeypatch.setitem(
            sys.modules, "modules.sd_hijack", SimpleNamespace(model_hijack=hijack)
        )
        monkeypatch.delitem(sys.modules, "modules_forge.utils", raising=False)
    else:
        # A new model each time. An empty sd_hijack, as classic Forge has one.
        empty = SimpleNamespace(apply_circular=lambda _enable: None)
        reload = lambda: setattr(job.p, "sd_model", made(forge_objects=object()))  # noqa: E731
        tiles = lambda: job.p.sd_model.tiling_enabled  # noqa: E731
        apply = lambda enable: apply_circular_forge(job.p.sd_model, enable)  # noqa: E731
        model = made(forge_objects=object())
        monkeypatch.setitem(
            sys.modules, "modules.sd_hijack", SimpleNamespace(model_hijack=empty)
        )
        monkeypatch.setitem(
            sys.modules, "modules_forge.utils",
            SimpleNamespace(apply_circular_forge=apply_circular_forge),
        )

    job = _Host([_tab()])
    job.start()
    job.p.sd_model = model
    job.p.tiling = tiling
    apply(tiling)

    def batch(n):
        if n and reloads:
            reload()
        _host_before_process_batch(job, n)

    return job, batch, tiles, calls


@pytest.mark.parametrize("webui", ["AUTOMATIC1111", "Forge Neo"])
@pytest.mark.parametrize("tiling", [True, False])
@pytest.mark.parametrize("reloads", [True, False])
def test_tiling_stays_on_for_the_next_batches(monkeypatch, webui, tiling, reloads):
    # After a tab with its own checkpoint the main model came back without
    # tiling: only the first image of Batch count had no seams.
    job, batch, tiles, _calls = _tiling_host(
        monkeypatch, webui, tiling=tiling, reloads=reloads
    )
    seen = []
    for n in range(3):
        batch(n)
        seen.append(tiles())
        job.image_parameters()
    assert seen == [tiling] * 3


@pytest.mark.parametrize("webui", ["AUTOMATIC1111", "Forge Neo"])
@pytest.mark.parametrize("case", ["no function", "fails", "no field", "no pass", "first batch"])
def test_tiling_that_cannot_or_need_not_be_put_back_never_stops_the_batch(
    monkeypatch, webui, case
):
    job, _batch, _tiles, calls = _tiling_host(monkeypatch, webui)
    if case in ("no function", "fails"):
        def broken(*_args):
            msg = "no such layer"
            raise RuntimeError(msg)

        hijack = SimpleNamespace(apply_circular=broken) if case == "fails" else SimpleNamespace()
        utils = SimpleNamespace(apply_circular_forge=broken) if case == "fails" else SimpleNamespace()
        monkeypatch.setitem(
            sys.modules, "modules.sd_hijack", SimpleNamespace(model_hijack=hijack)
        )
        if webui == "Forge Neo":
            monkeypatch.setitem(sys.modules, "modules_forge.utils", utils)
    if case == "no field":
        del job.p.tiling
    if case != "no pass":
        job.p._ad_pass_ran = True
    job.p.extra_generation_params["ADetailer resolved prompt"] = "green eyes"
    calls.clear()

    _host_before_process_batch(job, 0 if case == "first batch" else 1)

    assert calls == []
    # The rest of the hook ran.
    assert "ADetailer resolved prompt" not in job.p.extra_generation_params


# ── Forge, Forge Neo: "Distilled CFG Scale" in the parameters ───────────────


_KEY = "Distilled CFG Scale"


class _DistilledHost:
    """A job on Forge Neo, whose parameters line names the Distilled CFG when
    the model loaded at that moment uses it. ``tabs``: whether the model of
    each tab uses it, None for a tab without a checkpoint of its own."""

    def __init__(self, monkeypatch, main, tabs, **p):
        self.data = SimpleNamespace(sd_model=None)
        monkeypatch.setitem(
            sys.modules, "modules.sd_models", SimpleNamespace(model_data=self.data)
        )
        self.main = main
        self.steps = []  # the parameters of each "-ad-step" image
        passes = [main if tab is None else tab for tab in tabs for _face in range(2)]
        self.job = _Host(
            [_tab() for _ in tabs],
            on_pass=lambda: self.load(passes[(len(self.job.passes) - 1) % len(passes)]),
        )
        self.job.p.distilled_cfg_scale = 4.5
        vars(self.job.p).update(p)
        self.job.script.save_image = (
            lambda *_args, suffix="", **_kwargs: suffix.startswith("-ad-step")
            and self.steps.append(self.line())
        )

    def load(self, uses):
        if self.data.sd_model is None or self.data.sd_model.use_distilled_cfg_scale != uses:
            self.data.sd_model = SimpleNamespace(use_distilled_cfg_scale=uses)

    def line(self):
        params = {"CFG scale": 1}
        if self.data.sd_model.use_distilled_cfg_scale:
            params[_KEY] = self.job.p.distilled_cfg_scale
        return _host_line({**params, **self.job.p.extra_generation_params})

    def batch(self, n, images=1):
        self.load(self.main)
        _host_before_process_batch(self.job, n)
        before = self.line()
        after = []
        for i in range(images):
            self.job.image_parameters(i)
            after.append(self.line())
        return before, after


@pytest.mark.parametrize("main", [True, False])
@pytest.mark.parametrize("tabs", [[True], [False], [None, True], [False, None], [True, False]])
def test_the_distilled_cfg_saved_is_the_one_of_the_main_model(monkeypatch, main, tabs):
    # After a tab with its own SDXL checkpoint the Distilled CFG of the Flux
    # image was not in its parameters; the other way round, an SDXL image
    # said one it never used.
    host = _DistilledHost(monkeypatch, main, tabs)
    host.load(main)
    own = host.job.start()
    for n in range(2):
        before, after = host.batch(n, images=2)
        assert (f"{_KEY}: 4.5" in before) is main
        for line in [*after, *host.steps]:
            assert line.count(f"{_KEY}: 4.5") == main
            assert _KEY in line or not main
        # Nothing is added when the two models agree.
        if host.data.sd_model.use_distilled_cfg_scale == main:
            assert host.job.p.extra_generation_params == own
    # The next X/Y/Z cell, or file of an img2img Batch, shares the dict.
    host.load(main)
    host.job.start()
    assert _KEY not in host.job.p.extra_generation_params


@pytest.mark.parametrize("main", [True, False])
@pytest.mark.parametrize("tab", [None, True, False])
def test_a_hires_checkpoint_of_another_type_is_not_the_main_model(monkeypatch, main, tab):
    # On Forge Neo the checkpoint of the hires fix is still loaded when the
    # image is handed to ADetailer: its type was taken for the main one's.
    host = _DistilledHost(monkeypatch, main, [tab])
    host.load(main)
    host.job.start()
    for n in range(2):
        host.load(main)
        _host_before_process_batch(host.job, n)
        host.load(not main)  # the hires fix
        for i in range(2):
            host.job.image_parameters(i)
            assert host.line().count(f"{_KEY}: 4.5") == main


@pytest.mark.parametrize("case", ["another script", "classic Forge hires", "standalone", "no field"])
def test_a_distilled_cfg_adetailer_did_not_write_is_left_alone(monkeypatch, case):
    extra = {"firstpass_use_distilled_cfg_scale": True} if case == "classic Forge hires" else {}
    if case == "standalone":
        extra["_ad_standalone"] = True
    host = _DistilledHost(monkeypatch, True, [False], **extra)
    host.load(True)
    if case == "no field":
        del host.job.p.distilled_cfg_scale
    if case == "another script":
        host.job.p.extra_generation_params[_KEY] = 2
    own = host.job.start()
    _host_before_process_batch(host.job, 0)

    assert host.job.image_parameters() == own
    host.load(True)
    _host_before_process_batch(host.job, 1)
    assert host.job.p.extra_generation_params == own


_FLUX, _SDXL, _ZIMAGE = (True, False), (False, False), (False, True)


class _ShiftHost(_DistilledHost):
    """The same up to Forge Neo 2.33, which writes the Shift the same way.
    A model is (uses the Distilled CFG, uses the Shift). ``new``: Forge Neo
    2.34 on, where the main sampling writes the Shift in the extra
    parameters and the line does not look at the model for it."""

    def __init__(self, monkeypatch, main, tabs, *, new=False, **p):
        super().__init__(monkeypatch, main, tabs, **p)
        self.new = new

    def load(self, uses):
        distilled, shift = uses
        self.data.sd_model = SimpleNamespace(
            use_distilled_cfg_scale=distilled, use_shift=shift
        )

    def line(self):
        params = {"CFG scale": 1}
        if self.data.sd_model.use_distilled_cfg_scale:
            params[_KEY] = self.job.p.distilled_cfg_scale
        if self.data.sd_model.use_shift and not self.new:
            params["Shift"] = self.job.p.distilled_cfg_scale
        return _host_line({**params, **self.job.p.extra_generation_params})

    def batch(self, n, images=1):
        if self.new and self.main[1]:
            self.job.p.extra_generation_params["Shift"] = 4.5
        return super().batch(n, images)


@pytest.mark.parametrize("new", [False, True])
@pytest.mark.parametrize("main", [_FLUX, _SDXL, _ZIMAGE])
@pytest.mark.parametrize(
    "tabs", [[_FLUX], [_SDXL], [_ZIMAGE], [None, _ZIMAGE], [_ZIMAGE, None], [_SDXL, _FLUX]]
)
def test_the_shift_saved_is_the_one_of_the_main_model(monkeypatch, main, tabs, new):
    # On Forge Neo up to 2.33 a Z-Image picture detailed with an SDXL
    # checkpoint lost its Shift, and an SDXL one detailed with Z-Image said
    # one it never used. With Flux in the tab the Z-Image picture lost both
    # lines, and pasting reads either into the same slider.
    host = _ShiftHost(monkeypatch, main, tabs, new=new)
    host.load(main)
    host.job.start()
    for n in range(2):
        before, after = host.batch(n, images=2)
        for line in [before, *after, *host.steps]:
            assert line.count(f"{_KEY}: 4.5") == main[0]
            assert line.count("Shift: 4.5") == main[1]
    # The next X/Y/Z cell shares the dict: only what the WebUI wrote stays.
    host.load(main)
    host.job.start()
    extra = host.job.p.extra_generation_params
    assert _KEY not in extra
    assert ("Shift" in extra) == (new and main[1])


class _ClipSkipHost(_DistilledHost):
    """Forge Neo writes "Clip skip" for an SD 1.5 model only, and the Epsilon
    Scaling for one that predicts the noise. A model is (SD 1.5, noise)."""

    def load(self, uses):
        sd1, eps = uses
        self.data.sd_model = SimpleNamespace(
            use_distilled_cfg_scale=False, is_sd1=sd1,
            model_config=SimpleNamespace(
                model_type=SimpleNamespace(name="EPS" if eps else "FLOW")
            ),
        )

    def __init__(self, monkeypatch, main, tabs):
        super().__init__(monkeypatch, main, tabs)
        self.monkeypatch = monkeypatch

    def writes(self, create_infotext):
        self.monkeypatch.setitem(
            sys.modules, "modules.processing", SimpleNamespace(create_infotext=create_infotext)
        )

    def line(self):
        return self.infotext(self.job.opts)

    def infotext(self, opts):
        model = self.data.sd_model
        return _host_line({
            "Clip skip": opts.CLIP_stop_at_last_layers if model.is_sd1 else None,
            "eps_scaling_factor": opts.scaling_factor
            if opts.scaling_factor > 1.0 and model.model_config.model_type.name == "EPS"
            else None,
            **self.job.p.extra_generation_params,
        })


_SD15, _XL, _ANIMA = (True, True), (False, True), (False, False)


@pytest.mark.parametrize("scaling", [1.0, 1.05])
@pytest.mark.parametrize("main", [_SD15, _XL, _ANIMA])
@pytest.mark.parametrize("tabs", [[_SD15], [_XL], [_ANIMA], [None, _XL], [_XL, None]])
def test_the_clip_skip_saved_is_the_one_of_the_main_model(monkeypatch, main, tabs, scaling):
    # An SD 1.5 picture detailed with an SDXL checkpoint lost its Clip skip,
    # and an SDXL one detailed with SD 1.5 said one it never used.
    host = _ClipSkipHost(monkeypatch, main, tabs)
    host.job.opts.CLIP_stop_at_last_layers = 2
    host.job.opts.scaling_factor = scaling
    host.writes(host.infotext)
    host.load(main)
    own = host.job.start()
    for n in range(2):
        before, after = host.batch(n, images=2)
        for line in [before, *after, *host.steps]:
            assert line.count("Clip skip: 2") == main[0]
            assert line.count("eps_scaling_factor: 1.05") == (main[1] and scaling > 1)
    host.load(main)
    host.job.start()
    assert host.job.p.extra_generation_params == own


class _Fp8Host(_ClipSkipHost):
    """AUTOMATIC1111 with "FP8 weight: Enable for SDXL". A model is (SDXL,)."""

    def load(self, uses):
        self.data.sd_model = SimpleNamespace(use_distilled_cfg_scale=False)
        self.monkeypatch.setitem(sys.modules, "modules.devices", SimpleNamespace(fp8=uses[0]))

    def infotext(self, opts):
        devices = sys.modules["modules.devices"]
        return _host_line({
            "FP8 weight": opts.fp8_storage if devices.fp8 else None,
            "Cache FP16 weight for LoRA": opts.cache_fp16_weight if devices.fp8 else None,
            **self.job.p.extra_generation_params,
        })


@pytest.mark.parametrize("main", [True, False])
@pytest.mark.parametrize("tabs", [[True], [False], [None, True], [False, None]])
def test_the_fp8_saved_is_the_one_of_the_main_model(monkeypatch, main, tabs):
    # An SDXL picture detailed with an SD 1.5 checkpoint lost its "FP8 weight".
    host = _Fp8Host(monkeypatch, (main,), [None if tab is None else (tab,) for tab in tabs])
    host.job.opts.fp8_storage, host.job.opts.cache_fp16_weight = "SDXL", True
    host.writes(host.infotext)
    host.load((main,))
    own = host.job.start()
    for n in range(2):
        before, after = host.batch(n, images=2)
        for line in [before, *after, *host.steps]:
            assert line.count("FP8 weight: SDXL") == main
            assert line.count("Cache FP16 weight for LoRA: True") == main
    host.load((main,))
    host.job.start()
    assert host.job.p.extra_generation_params == own


def test_a_webui_that_always_writes_the_clip_skip_is_left_alone(monkeypatch):
    # AUTOMATIC1111 and classic Forge have the same names in their models.
    host = _ClipSkipHost(monkeypatch, _XL, [_SD15])
    host.job.opts.CLIP_stop_at_last_layers, host.job.opts.scaling_factor = 2, 1.0
    host.writes(lambda: None)
    host.load(_XL)
    own = dict(host.job.start())
    host.load(_XL)
    _host_before_process_batch(host.job, 0)
    assert host.job.image_parameters() == own


def test_a_webui_without_distilled_cfg_saves_the_same_parameters(monkeypatch):
    model = SimpleNamespace()
    data = SimpleNamespace(sd_model=model)
    monkeypatch.setitem(sys.modules, "modules.sd_models", SimpleNamespace(model_data=data))
    job = _Host([_tab()], on_pass=lambda: setattr(data, "sd_model", SimpleNamespace()))
    own = job.start()

    assert job.image_parameters() == own


# ── Forge Neo: the photo of img2img as the reference picture ────────────────


class _NeoImg2Img:
    """Forge Neo's img2img with an edit model: init() leaves the photo on the
    model loaded, waiting for the prompt, and the prompt that is encoded takes
    it as its reference; a prompt found in the cache does not."""

    def __init__(self, monkeypatch, tab, *, reference=True):
        self.tab, self.reference = tab, reference
        self.dynamic = _forge_neo(monkeypatch)
        self.data = SimpleNamespace(sd_model=None)
        monkeypatch.setitem(
            sys.modules, "modules.sd_models", SimpleNamespace(model_data=self.data)
        )
        self.wanted, self.loaded = "main", None
        self.cache = [None, None]  # the class's own, shared by the generations
        self.encoded = 0  # main prompts encoded

    def reload(self):
        if self.loaded != self.wanted:
            self.dynamic.reset()
            self.data.sd_model = SimpleNamespace(ref_latents=[], ini_latent=None)
            self.loaded = self.wanted

    def init(self, photo):
        if self.reference:
            self.data.sd_model.ini_latent = photo

    def encode(self, prompt, photo, cache):
        key = (prompt, self.wanted, id(photo))
        if cache[0] == key:
            return
        model = self.data.sd_model
        waiting = [] if model.ini_latent is None else [model.ini_latent]
        self.dynamic.ref_latents, model.ini_latent = waiting, None
        cache[0] = key
        self.encoded += cache is self.cache

    def on_pass(self):
        main, self.wanted = self.wanted, self.tab or self.wanted
        self.reload()
        self.init(_CROP)
        self.encode("face", _CROP, [None, None])
        self.wanted = main

    def generate(self, prompts, photo=_PHOTO, *, crash=False):
        """The references each image of the job was drawn with."""
        job = _Host([_tab()], on_pass=self.on_pass)
        job.p.cached_c = self.cache
        self.reload()
        job.start()
        if photo is not None:
            job.p.init_images = [photo]
            self.init(photo)
        seen = []
        for n, prompt in enumerate(prompts):
            self.reload()
            _host_before_process_batch(job, n)
            self.encode(prompt, photo, job.p.cached_c)
            seen.append(list(self.dynamic.ref_latents))
            job.image_parameters()
        if not crash:
            job.script.postprocess(job.p, SimpleNamespace(images=[job.image]))
        return seen

    def run_on_an_image(self):
        job = _Host([_tab()], on_pass=self.on_pass, standalone=True)
        args = job.script.get_args(job.p, True, False, *job.tabs)[0]
        self.reload()
        job.script._postprocess_image_inner(job.p, SimpleNamespace(image=job.image), args)


@pytest.mark.parametrize("crash", [False, True])
@pytest.mark.parametrize("tab", ["main + own VAE", "SDXL", None])
def test_the_photo_of_img2img_stays_the_reference_of_the_next_generations(
    monkeypatch, tab, crash
):
    # The pass of a tab with a model of its own makes the WebUI load the main
    # one again, which empties the references, and the same prompt with the
    # same photo was found in the cache: the photo was not a reference any
    # more, from the second Generate on.
    neo = _NeoImg2Img(monkeypatch, tab)

    for _ in range(3):
        assert neo.generate(["a girl"], crash=crash) == [[_PHOTO]]
    assert neo.encoded == (1 if tab is None else 3)
    # Batch count 2: the photo waits only for the first batch.
    assert neo.generate(["a girl", "a girl"], crash=crash) == [[_PHOTO]] * 2


def test_the_photo_stays_the_reference_after_run_adetailer_on_an_image(monkeypatch):
    neo = _NeoImg2Img(monkeypatch, "main + own VAE")
    neo.generate(["a girl"])
    neo.run_on_an_image()
    assert neo.generate(["a girl"]) == [[_PHOTO]]


@pytest.mark.parametrize("case", ["reference off", "txt2img", "no model", "no cache", "not Neo"])
def test_the_prompt_in_cache_is_left_alone_without_a_photo_waiting(monkeypatch, case):
    neo = _NeoImg2Img(monkeypatch, "SDXL", reference=case != "reference off")
    photo = None if case == "txt2img" else _PHOTO
    for _ in range(2):
        assert neo.generate(["a girl"], photo) == [[] if photo is None or not neo.reference else [photo]]
    if case in ("reference off", "txt2img"):
        assert neo.encoded == 1
    neo.reload()
    neo.init(_PHOTO)
    job = _Host([_tab()])
    job.p.cached_c = ["key", "conds"]
    if case != "txt2img":
        job.p.init_images = [_PHOTO]
    if case == "no model":
        neo.data.sd_model = None
    elif case == "no cache":
        del job.p.cached_c
    elif case == "not Neo":
        monkeypatch.delitem(sys.modules, "backend.args")
    _host_before_process_batch(job, 0)
    assert getattr(job.p, "cached_c", ["key"])[0] == "key"


# ── Forge Neo: LoRA Control, the weights that change during the sampling ────


class _LoraControl:
    """Forge Neo's built-in script for <lora:name:[weight@step,...]>, as
    sd_forge_lora_schedule/scripts/control.py writes it: the weights of the
    last prompt it was given are on the class, and every sampling step of
    any generation reads them there."""

    filename = "webui/extensions-builtin/sd_forge_lora_schedule/scripts/control.py"
    mapping = {}  # noqa: RUF012 — the host's own

    def before_process(self, p):
        self.mapping.clear()
        for name, text in re.findall(r"<lora:([^\:\>]+):\[([^\]\>]+)\]>", p.prompt):
            self.mapping[name] = [tuple(map(float, c.split("@"))) for c in text.split(",")]

    def process(self, p):
        pass

    @classmethod
    def weight(cls, name, own, t):
        schedule = cls.mapping.get(name)
        if schedule is None:
            return own
        (w1, t1), (w2, t2) = schedule
        return round(w1 + (w2 - w1) * (t - t1) / (t2 - t1), 2)


class _LoraRunner:
    """The host's ScriptRunner, as far as these passes use it."""

    def __init__(self, *scripts):
        self.alwayson_scripts = list(scripts)

    def before_process(self, p):
        for script in self.alwayson_scripts:
            script.before_process(p)

    def process(self, p):
        pass

    def postprocess(self, p, processed):
        pass


class _LoraHost(_Host):
    """`weights`: the weight of each LoRA at 5 steps, region by region."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = []

    def process_images(self, p2):
        if p2.scripts is not None:
            p2.scripts.before_process(p2)
        tags = re.findall(r"<lora:([^:>]+):([^>]+)>", p2.prompt)
        # adjust_lora(): weights to change and no LoRA in the pass.
        assert tags or not _LoraControl.mapping
        self.weights.append({
            # The host reads a weight with a "@" as 0.
            name: [
                _LoraControl.weight(name, 0.0 if "@" in own else float(own), step / 5)
                for step in range(5)
            ]
            for name, own in tags
        })
        return super().process_images(p2)


_CHANGING = [0.0, 0.2, 0.4, 0.6, 0.8]


@pytest.mark.parametrize("run", ["generation", "controlnet", "image"])
@pytest.mark.parametrize(
    ("main", "tab", "weights"),
    [
        # Changing weights in the tab only: the LoRA stayed at 0.
        (
            "a girl", "face <lora:style:[1@0,0.2@1]>",
            {"style": [1.0, 0.84, 0.68, 0.52, 0.36]},
        ),
        # In the main prompt only: they replaced the tab's own weight.
        ("a girl <lora:style:[0@0,1@1]>", "face <lora:style:0.8>", {"style": [0.8] * 5}),
        # And without a LoRA in the tab every step was an error in the console.
        ("a girl <lora:style:[0@0,1@1]>", "face", {}),
        # The main prompt's text, as before.
        ("a girl <lora:style:[0@0,1@1]>", "", {"style": _CHANGING}),
        ("a girl <lora:style:0.5>", "face <lora:other:0.7>", {"other": [0.7] * 5}),
    ],
)
def test_the_changing_lora_weights_of_a_pass_are_the_ones_of_its_prompt(main, tab, weights, run):
    control = _LoraControl()
    runner = _LoraRunner(control)
    job = _LoraHost([_tab(ad_prompt=tab)], main=(main,), standalone=run == "image")
    host_globals = job.script.postprocess_image.__globals__
    host_globals["scripts"].scripts_img2img = runner
    host_globals["preserve_prompts"] = lambda _p: nullcontext()
    host_globals["Processed"] = lambda *_args: SimpleNamespace()
    # "Run ADetailer on an image" has no scripts, and on Forge and Forge Neo a
    # tab with a ControlNet model runs only ControlNet.
    job.runner = {
        "generation": lambda: _script_filter_of()(runner)[0],
        "controlnet": lambda: _LoraRunner(
            SimpleNamespace(
                filename="webui/extensions-builtin/sd_forge_controlnet/scripts/controlnet.py",
                before_process=lambda _p: None,
            )
        ),
        "image": lambda: None,
    }[run]()
    # The main generation: this one, or the last one before the Run.
    job.p.seed = 1
    control.before_process(job.p)
    of_main = dict(_LoraControl.mapping)
    job.start()

    if run == "image":
        args = job.script.get_args(job.p, True, False, *job.tabs)[0]
        job.script._postprocess_image_inner(job.p, SimpleNamespace(image=job.image), args)
    else:
        job.p.scripts = runner
        job.image_parameters()
        # The next image of the job has the main prompt's weights again.
        assert _LoraControl.mapping == of_main

    assert job.weights == [weights] * 2


@pytest.mark.parametrize("case", ["another WebUI", "no scripts", "it fails"])
def test_a_pass_runs_as_before_where_lora_control_cannot(case):
    _LoraControl.mapping.clear()

    class Fails(_LoraControl):
        def before_process(self, p):
            raise KeyError(p.prompt)

    job = _LoraHost([_tab(ad_prompt="face <lora:style:0.8>")], standalone=True)
    other = SimpleNamespace(filename=None, before_process=lambda _p: 1 / 0)
    if case != "no scripts":
        job.script.postprocess_image.__globals__["scripts"].scripts_img2img = _LoraRunner(
            Fails() if case == "it fails" else other
        )
    job.runner = None
    args = job.script.get_args(job.p, True, False, *job.tabs)[0]

    assert job.script._postprocess_image_inner(job.p, SimpleNamespace(image=job.image), args)
    assert job.weights == [{"style": [0.8] * 5}] * 2


@pytest.mark.parametrize("fails", [(), (1,)])
def test_the_hires_button_has_the_main_model_back_for_each_image(fails):
    # Batch count 3: a tab's own checkpoint is loaded by each region's pass,
    # and Forge Neo draws the next image with the model it finds. Also after a
    # region that failed; not after the last image, where nothing is drawn.
    events = []
    job = _Host([_tab()], fails=fails, on_pass=lambda: events.append("tab's model"))
    host = job.script.postprocess_image.__globals__
    host["_load_main_for_hires_button"] = lambda _p: events.append("main model")
    job.p.txt2img_upscale, job.p.n_iter = True, 3
    job.start()

    for batch in range(3):
        _host_before_process_batch(job, batch)
        events.append("image")
        job.image_parameters()

    image = ["image", "tab's model", "tab's model"]
    assert events == [*image, "main model", *image, "main model", *image]
