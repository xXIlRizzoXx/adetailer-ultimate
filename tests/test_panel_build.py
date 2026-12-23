"""The whole panel built with the real Gradio of the WebUI.

The other tests run the functions of aaaaaa/ui.py one by one with a fake
Gradio: a wrong name, or an argument one Gradio version does not know, would
only show in a running WebUI, without ADetailer. Skipped without Gradio.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# In a process of its own: Gradio, aaaaaa.ui and the fake WebUI modules do not
# stay loaded for the other tests.
BUILD = r"""
import json
import sys
import warnings
from pathlib import Path
from types import ModuleType

root, scratch = map(Path, sys.argv[1:])
sys.path.insert(0, str(root))

import gradio as gr


def fake(name, **values):
    module = ModuleType(name)
    vars(module).update(values)
    sys.modules[name] = module


def accordion(value=False, label="", **kwargs):
    return gr.Accordion(label=label, **kwargs)


fake("modules", __path__=[])
fake("modules.processing", create_binary_mask=lambda mask: mask)
fake("modules.ui_components", InputAccordion=accordion)
fake("modules.sd_schedulers", schedulers=[])
fake(
    "controlnet_ext", __path__=[str(root / "controlnet_ext")],
    controlnet_exists=True, controlnet_type="standard",
    get_cn_models=lambda: ["control_inpaint [abc]"],
)

from adetailer import persistence, presets

# Not the presets and the settings remembered in this folder.
persistence._STATE_FILE = scratch / "user_state.json"
presets._PRESETS_FILE = scratch / "user_presets.json"

from aaaaaa import ui

models = ["face_yolov8n.pt", "yolov8x-worldv2.pt", "mediapipe_face_full"]
panels = []
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    for is_img2img in (False, True):
        with gr.Blocks() as demo:
            info = ui.WebuiInfo(
                ad_model_list=models, sampler_names=["Euler a"],
                scheduler_names=["Karras"], t2i_button=gr.Button("txt2img"),
                i2i_button=gr.Button("img2img"), checkpoints_list=["model"],
                vae_list=["Automatic"], model_mapping=dict.fromkeys(models, ""),
                main_prompt=gr.Textbox(),
            )
            components, _infotext_fields = ui.adui(2, is_img2img, info, script=None)
        config = demo.get_config_file()
        ids = [c["props"].get("elem_id") for c in config["components"]]
        panels.append({
            "components": len(components),
            "ids": [i for i in ids if i],
            "listeners": len(config["dependencies"]),
        })
    guide = ui.build_guide_blocks()
print("RESULT" + json.dumps({
    "panels": panels,
    "guide": isinstance(guide, gr.Blocks),
    # Gradio 3 only warns about an argument it does not know; Gradio 4 stops.
    "unknown arguments": [
        str(w.message) for w in caught
        if w.category.__name__ == "GradioUnusedKwargWarning"
    ],
}))
"""


@pytest.mark.skipif(
    importlib.util.find_spec("gradio") is None, reason="Gradio is not installed"
)
def test_the_panel_builds_with_the_gradio_of_the_webui(tmp_path):
    env = {
        **os.environ,
        "GRADIO_ANALYTICS_ENABLED": "False",
        "GRADIO_TEMP_DIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    # Some antivirus programs set it: importing Gradio then closes the whole
    # process ("OPENSSL_Uplink") with the Python of some WebUIs.
    env.pop("SSLKEYLOGFILE", None)
    result = subprocess.run(
        [sys.executable, "-c", BUILD, str(ROOT), str(tmp_path)],
        capture_output=True, encoding="utf-8", errors="replace", env=env,
        cwd=tmp_path, timeout=300, check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    built = json.loads(result.stdout.split("RESULT")[1])

    txt2img, img2img = built["panels"]
    for panel in (txt2img, img2img):
        assert panel["components"] == 2 + 2  # Enable, Skip img2img, the two tabs
        assert len(panel["ids"]) > 100
        assert len(panel["ids"]) == len(set(panel["ids"]))
    assert txt2img["listeners"] == img2img["listeners"] > 0
    assert built["guide"]
    assert built["unknown arguments"] == []
