import importlib.util
from pathlib import Path

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "__init__.py"
SPEC = importlib.util.spec_from_file_location("minimax_h3_turbo", MODULE_PATH)
TURBO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TURBO)


class _Adaln:
    def __init__(self, width):
        self.linear = torch.nn.Linear(width, width, bias=False)
        self.apply_silu = False
        self.modalities = 1
        self.expand = 1
        self.hidden = width


def test_continuation_video_audio_rows_match_core_adaln_shape():
    timestep = torch.tensor([1000.0])
    payload = {
        "cond_video_latents": [object()],
        "cond_audio_latents": [object()],
        "keyframes": [{"latent": object()}],
        "refs": [{"audio_latent": object()}],
    }

    unique_t = TURBO._unique_t(timestep, 12.0, 3.0, payload)
    assert unique_t == [0.0, 0.999, 1.0]

    width = 4
    shared = {
        "silu_temb": TURBO._interp_egrid(
            unique_t, torch.randn(1025, width), timestep.device, torch.float32
        )
    }
    forward = TURBO._make_adaln_forward(
        _Adaln(width), torch.randn(2, width), torch.randn(width, 2), shared
    )
    assert forward(torch.randn(3, width))[0].shape == (3, width)


def test_keyframe_ref_fallback_keeps_continuation_rows():
    payload = {
        "keyframes": [{"latent": object()}],
        "refs": [{"audio_latent": object()}],
    }

    assert TURBO._unique_t(torch.tensor([1000.0]), 12.0, 3.0, payload) == [
        0.0,
        0.999,
        1.0,
    ]
