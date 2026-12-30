from __future__ import annotations

from contextlib import contextmanager

from modules import processing, shared

try:
    from modules import img2img
except Exception:  # some WebUI variants (e.g. Forge Neo) refactor img2img away
    img2img = None


class CNHijackRestore:
    def __init__(self):
        self.process = hasattr(processing, "__controlnet_original_process_images_inner")
        self.img2img = img2img is not None and hasattr(
            img2img, "__controlnet_original_process_batch"
        )

    def __enter__(self):
        if self.process:
            self.orig_process = processing.process_images_inner
            processing.process_images_inner = getattr(
                processing, "__controlnet_original_process_images_inner"
            )
        if self.img2img:
            self.orig_img2img = img2img.process_batch
            img2img.process_batch = getattr(
                img2img, "__controlnet_original_process_batch"
            )

    def __exit__(self, *args, **kwargs):
        if self.process:
            processing.process_images_inner = self.orig_process
        if self.img2img:
            img2img.process_batch = self.orig_img2img


_ALLOW = "control_net_allow_script_control"


@contextmanager
def cn_allow_script_control():
    """ControlNet lets another script set its units during the pass. Settings
    saved meanwhile (a quicksetting changed in the page) are written with the
    user's own value of that option."""
    opts = shared.opts
    if _ALLOW not in opts.data:
        yield
        return
    orig = opts.data[_ALLOW]
    own = vars(opts).get("save") if hasattr(opts, "save") else None
    save = getattr(opts, "save", None)

    def save_with_the_users_value(*args, **kwargs):
        during = opts.data.get(_ALLOW)
        if during is True:
            opts.data[_ALLOW] = orig
        try:
            return save(*args, **kwargs)
        finally:
            opts.data[_ALLOW] = during

    try:
        if save is not None:
            opts.save = save_with_the_users_value
        opts.data[_ALLOW] = True
        yield
    finally:
        # A value set from the page meanwhile stays.
        if opts.data.get(_ALLOW) is True:
            opts.data[_ALLOW] = orig
        if save is not None:
            if own is None:
                del opts.save
            else:
                opts.save = own
