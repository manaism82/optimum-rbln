"""CPU-only checks that the Qwen3.5 vision patch embedding is one linear in the compile dtype.

`RBLNQwen3_5VisionModel.embed_patches` runs on the host for every image and video frame pair. It computes the patch
embedding as vLLM's Conv3dLayer does for kernel == stride: the pixels, the Conv3d weight flattened to
[hidden, C * T * P * P] and the bias, all in the compile dtype (bf16 for the served RBLN-CR13 artifacts), and one
`F.linear`. The reference is that computation written out from the HF module the artifacts were saved from, plus an
fp64 Conv3d on the same rounded inputs to pin the weight layout.
"""

import pytest
import torch
import torch.nn.functional as F

from .test_qwen3_5_vision_pos_embed import VISION_CONFIG, VISION_CONFIG_CLASSES, VISION_MODEL_CLASSES, _loaded_vision


DTYPES = [torch.bfloat16, torch.float32]
MODEL_AND_CONFIG = list(zip(VISION_MODEL_CLASSES, VISION_CONFIG_CLASSES, strict=True))


def _pixels(num_patches, config, seed=0):
    """Flattened patches as the HF image processor gives them: [N, C * T * P * P] fp32."""
    generator = torch.Generator().manual_seed(seed)
    width = config["in_channels"] * config["temporal_patch_size"] * config["patch_size"] ** 2
    return torch.randn(num_patches, width, generator=generator)


def _reference(hf_model, pixels, dtype):
    """vLLM's Conv3dLayer for kernel == stride, from the HF module: one `F.linear` in `dtype`."""
    proj = hf_model.patch_embed.proj
    weight = proj.weight.detach().reshape(proj.out_channels, -1).to(dtype)
    return F.linear(pixels.to(dtype), weight, proj.bias.detach().to(dtype))


def _conv3d_fp64(hf_model, pixels, dtype):
    """The HF Conv3d in fp64 on the pixels, weight and bias rounded to `dtype`: the exact value of each output."""
    proj = hf_model.patch_embed.proj
    patches = pixels.to(dtype).double().view(-1, *proj.weight.shape[1:])
    weight = proj.weight.detach().to(dtype).double()
    bias = proj.bias.detach().to(dtype).double()
    return F.conv3d(patches, weight, bias, stride=proj.stride).view(-1, proj.out_channels)


@pytest.fixture
def threads():
    before = torch.get_num_threads()
    yield torch.set_num_threads
    torch.set_num_threads(before)


@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp32"])
@pytest.mark.parametrize("model_cls, config_cls", MODEL_AND_CONFIG)
def test_loaded_patch_embedding_is_one_linear_in_the_compile_dtype(tmp_path, threads, model_cls, config_cls, dtype):
    model, hf_model = _loaded_vision(tmp_path, model_cls, config_cls, dtype=dtype)
    assert model.rbln_config.dtype == dtype
    with torch.no_grad():
        for num_threads in (1, 4):
            threads(num_threads)
            for num_patches in (4, 64, 260):
                pixels = _pixels(num_patches, VISION_CONFIG, seed=num_patches)
                embedded = model.embed_patches(pixels)
                assert embedded.dtype == dtype
                assert embedded.shape == (num_patches, VISION_CONFIG["hidden_size"])
                assert torch.equal(embedded, _reference(hf_model, pixels, dtype))
                # Pixels already in the compile dtype (RBLN-CR13 serving) give the same bits as fp32 pixels.
                assert torch.equal(model.embed_patches(pixels.to(dtype)), embedded)
                # The flattened weight keeps the Conv3d layout: within about one step of the dtype (fp32: plus the
                # accumulation error) of the exact convolution; a permuted layout misses by far more.
                ulp = 2**-7 if dtype == torch.bfloat16 else 2**-20
                torch.testing.assert_close(
                    embedded.double(), _conv3d_fp64(hf_model, pixels, dtype), rtol=ulp, atol=1e-5
                )


@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp32"])
@pytest.mark.parametrize("model_cls, config_cls", MODEL_AND_CONFIG)
def test_forward_feeds_the_linear_patches_plus_position_embeddings(tmp_path, model_cls, config_cls, dtype):
    """`forward` sends the encoder the linear patch embedding plus the position embeddings, for images and for video
    frame pairs (t > 1); the NPU runtime is replaced by a stub that records its input. Like the runtime, the stub
    returns a new tensor and the test copies what it records: `forward` refills one set of input buffers per bucket."""
    model, hf_model = _loaded_vision(tmp_path, model_cls, config_cls, dtype=dtype)
    grid_thw = torch.tensor([[1, 4, 6], [2, 4, 4], [1, 2, 2]])
    num_patches = int(grid_thw.prod(-1).sum())
    pixels = _pixels(num_patches, VISION_CONFIG, seed=7)
    received = []

    def transformer(hidden_states, attn_mask, cos, sin):
        received.append(hidden_states[: int(attn_mask[0, 0, 0].float().sum())].clone())
        return hidden_states[:: model.spatial_merge_unit].clone()

    model.transformer = transformer
    with torch.no_grad():
        model.forward(pixels, grid_thw)
        expected = _reference(hf_model, pixels, dtype) + model.fast_pos_embed_interpolate(grid_thw).to(dtype)
    assert [len(h) for h in received] == [24, 16, 16, 4]
    assert all(h.dtype == dtype for h in received)
    assert torch.equal(torch.cat(received), expected)


@pytest.mark.parametrize("model_cls, config_cls", MODEL_AND_CONFIG)
@pytest.mark.parametrize(
    "num_images, patches_per_image",
    [(1, 4224), (1, 8160), (8, 3520), (10, 8160)],
    ids=["1408x768", "1920x1088", "8x1280x704", "10x1920x1088"],
)
def test_served_size_patch_embedding_is_deterministic(
    tmp_path, threads, model_cls, config_cls, num_images, patches_per_image
):
    """The served encoder's sizes (hidden 1152, 16px patches, 2 frames; one image, and the images of a request
    embedded in one call), with bf16 pixels as RBLN-CR13 serving passes them: the same bits as the reference at 1 and
    8 threads and on a repeated call, and every image embedded alone gives the same bits as inside the request's
    call, so the images of a request can be embedded one at a time."""
    model, hf_model = _loaded_vision(
        tmp_path, model_cls, config_cls, vision_config={**VISION_CONFIG, "hidden_size": 1152}, dtype=torch.bfloat16
    )
    pixels = _pixels(num_images * patches_per_image, VISION_CONFIG, seed=1).to(torch.bfloat16)
    with torch.no_grad():
        reference = _reference(hf_model, pixels, torch.bfloat16)
        for num_threads in (1, 8, 8):
            threads(num_threads)
            assert torch.equal(model.embed_patches(pixels), reference)
            for image in torch.arange(len(pixels)).split(patches_per_image):
                assert torch.equal(model.embed_patches(pixels[image]), reference[image])
