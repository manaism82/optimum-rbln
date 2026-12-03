"""CPU-only checks that the Qwen3.5 vision patch embedding keeps its output while its weight is channels_last_3d.

`RBLNQwen3_5VisionModel.__post_init__` moves the host-side patch-embedding Conv3d to channels_last_3d for a faster
oneDNN kernel. Its output must stay bit-identical to the HF module's (contiguous weight): the vision encoder amplifies
even single bf16 rounding flips into different generated text. The reference is the HF module the artifacts were
saved from.
"""

import pytest
import torch

from .test_qwen3_5_vision_pos_embed import VISION_CONFIG, VISION_CONFIG_CLASSES, VISION_MODEL_CLASSES, _loaded_vision


def _pixels(num_patches, config, seed=0):
    """Flattened patches as the HF image processor gives them: [N, C * T * P * P] fp32."""
    generator = torch.Generator().manual_seed(seed)
    width = config["in_channels"] * config["temporal_patch_size"] * config["patch_size"] ** 2
    return torch.randn(num_patches, width, generator=generator)


@pytest.fixture
def threads():
    before = torch.get_num_threads()
    yield torch.set_num_threads
    torch.set_num_threads(before)


@pytest.mark.parametrize("model_cls, config_cls", list(zip(VISION_MODEL_CLASSES, VISION_CONFIG_CLASSES, strict=True)))
def test_loaded_patch_embed_is_channels_last_and_matches_hf(tmp_path, threads, model_cls, config_cls):
    model, hf_model = _loaded_vision(tmp_path, model_cls, config_cls)
    weight = model.patch_embed.proj.weight
    assert weight.is_contiguous(memory_format=torch.channels_last_3d)
    assert torch.equal(weight, hf_model.patch_embed.proj.weight)
    with torch.no_grad():
        for num_threads in (1, 4):
            threads(num_threads)
            for num_patches in (4, 64, 260):
                x = _pixels(num_patches, VISION_CONFIG, seed=num_patches)
                assert torch.equal(model.patch_embed(x), hf_model.patch_embed(x))


@pytest.mark.parametrize("model_cls", VISION_MODEL_CLASSES)
@pytest.mark.parametrize("num_patches", [4224, 8160, 28160], ids=["1408x768", "1920x1088", "8x1280x704"])
def test_served_size_patch_embed_channels_last_is_bit_identical(threads, model_cls, num_patches):
    """The served encoder's sizes (hidden 1152, 16px patches, 2 frames; one image, and eight 720p frames embedded in
    one call as a request does): the oneDNN kernels that a full-size Conv3d picks with a contiguous and a
    channels_last_3d weight give the same bits, at 1 and 8 threads."""
    config = model_cls._vision_model_class.config_class(**{**VISION_CONFIG, "hidden_size": 1152})
    torch.manual_seed(0)
    reference = model_cls._patch_embed_class(config=config).eval()
    channels_last = model_cls._patch_embed_class(config=config).eval()
    channels_last.load_state_dict(reference.state_dict())
    channels_last.to(memory_format=torch.channels_last_3d)
    x = _pixels(num_patches, VISION_CONFIG, seed=1)
    with torch.no_grad():
        for num_threads in (1, 8):
            threads(num_threads)
            assert torch.equal(channels_last(x), reference(x))
