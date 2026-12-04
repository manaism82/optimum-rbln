"""CPU-only checks of the encoder inputs the Qwen3.5 vision model builds on the host.

For each image (and each frame of a video) `RBLNQwen3_5VisionModel.forward` hands the NPU runtime four tensors padded
to the image's bucket: the patch embedding plus the position embeddings, the rotary cos and sin, and an attention mask
that hides the padding. Each bucket keeps one set of these tensors and refills it for every image, and the position
embeddings are cached in the compile dtype and added in place. The runtime must still receive, bit for bit, what the
earlier code built from scratch for every image (`_reference_inputs`, optimum-rbln 300ed7d6). The NPU runtime is
replaced by a stub that records its inputs.
"""

import pytest
import torch

from .test_qwen3_5_vision_patch_embed import MODEL_AND_CONFIG, _pixels
from .test_qwen3_5_vision_pos_embed import VISION_CONFIG, _loaded_vision


DTYPES = [torch.bfloat16, torch.float32]
# Images and a video in one request, all in the 256-patch bucket of `_loaded_vision`: a shorter image after a longer
# one (the buffer tail must be zero again), a video whose two frames are encoded one at a time, an image that fills the
# bucket exactly (no padding) and sizes that repeat.
GRID_THW = [[1, 6, 10], [1, 4, 6], [2, 4, 4], [1, 16, 16], [1, 2, 2], [1, 6, 10]]


def _reference_inputs(model, pixels, grid_thw):
    """(hidden_states, attn_mask, cos, sin) of every encoder call as optimum-rbln 300ed7d6 built them: fp32 position
    embeddings cast to the compile dtype and added out of place, then new zero-padded tensors and a new mask per call."""
    hidden_states = model.embed_patches(pixels)
    pos_embeds = torch.cat(
        [model._interpolate_pos_embed(torch.tensor([[1, h, w]])).repeat(t, 1) for t, h, w in grid_thw.tolist()]
    )
    hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
    cos, sin = model.rot_pos_emb(grid_thw)
    cos, sin = torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)

    inputs, start = [], 0
    for t, h, w in grid_thw.tolist():
        for _ in range(t):
            end = start + h * w
            bucket = int(model.max_seq_len[torch.searchsorted(model.max_seq_len, end - start)])
            pad = bucket - (end - start)
            hidden = torch.cat([hidden_states[start:end], hidden_states.new_zeros(pad, hidden_states.shape[-1])])
            image_cos = torch.cat([cos[start:end], cos.new_zeros(pad, cos.shape[-1])])
            image_sin = torch.cat([sin[start:end], sin.new_zeros(pad, sin.shape[-1])])
            mask = torch.ones(1, 1, bucket, bucket, dtype=hidden.dtype)
            mask[:, :, end - start :, :] = 0
            mask[:, :, :, end - start :] = 0
            inputs.append((hidden, mask, image_cos[None, None], image_sin[None, None]))
            start = end
    return inputs


def _recording_transformer(model):
    """Stand-in for the NPU runtime: records its input tensors (the objects and a copy of their values) and returns a
    new tensor, as the runtime does."""
    calls = []

    def transformer(hidden_states, attn_mask, cos, sin):
        tensors = (hidden_states, attn_mask, cos, sin)
        calls.append((tensors, tuple(t.clone() for t in tensors)))
        return hidden_states[:: model.spatial_merge_unit].clone()

    model.transformer = transformer
    return calls


@pytest.mark.parametrize("cache_size", [0, 16])
@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp32"])
@pytest.mark.parametrize("model_cls, config_cls", MODEL_AND_CONFIG)
def test_runtime_receives_the_inputs_built_per_image(tmp_path, model_cls, config_cls, dtype, cache_size):
    model, _ = _loaded_vision(tmp_path, model_cls, config_cls, dtype=dtype, pos_embed_cache_size=cache_size)
    grid_thw = torch.tensor(GRID_THW)
    pixels = _pixels(int(grid_thw.prod(-1).sum()), VISION_CONFIG, seed=3)
    pixels_before = pixels.clone()
    calls = _recording_transformer(model)
    with torch.no_grad():
        for _ in range(2):  # the second request reuses the buffers and, with a cache, the cached position embeddings
            calls.clear()
            output = model.forward(pixels, grid_thw)
            reference = _reference_inputs(model, pixels, grid_thw)
            assert len(calls) == len(reference)
            for (_, received), expected in zip(calls, reference, strict=True):
                for got, want in zip(received, expected, strict=True):
                    assert got.dtype == want.dtype and torch.equal(got, want)
            expected_output = torch.cat(
                [
                    hidden[:: model.spatial_merge_unit][: int(mask[0, 0, 0].sum()) // model.spatial_merge_unit]
                    for hidden, mask, _, _ in reference
                ]
            )
            assert torch.equal(output, expected_output)
    assert torch.equal(pixels, pixels_before)  # the request's pixels are only read


@pytest.mark.parametrize("model_cls, config_cls", MODEL_AND_CONFIG)
def test_each_bucket_reuses_one_set_of_input_tensors(tmp_path, model_cls, config_cls):
    model, _ = _loaded_vision(tmp_path, model_cls, config_cls, dtype=torch.bfloat16)
    grid_thw = torch.tensor(GRID_THW)
    pixels = _pixels(int(grid_thw.prod(-1).sum()), VISION_CONFIG, seed=4)
    calls = _recording_transformer(model)
    with torch.no_grad():
        model.forward(pixels, grid_thw)
        model.forward(pixels, grid_thw)
    first = calls[0][0]
    for tensors, _ in calls[1:]:
        assert all(got is want for got, want in zip(tensors, first, strict=True))


@pytest.mark.parametrize("model_cls, config_cls", MODEL_AND_CONFIG)
def test_buffers_serve_calls_in_and_out_of_inference_mode(tmp_path, model_cls, config_cls):
    """vLLM runs the encoder under torch.inference_mode and HF generate under torch.no_grad; one model may see both,
    in either order, so the reused buffers must not be inference tensors."""
    model, _ = _loaded_vision(tmp_path, model_cls, config_cls, dtype=torch.bfloat16)
    grid_thw = torch.tensor(GRID_THW[:3])
    pixels = _pixels(int(grid_thw.prod(-1).sum()), VISION_CONFIG, seed=5)
    calls = _recording_transformer(model)
    for mode in (torch.inference_mode, torch.no_grad, torch.inference_mode):
        calls.clear()
        with mode():
            model.forward(pixels, grid_thw)
        with torch.no_grad():
            reference = _reference_inputs(model, pixels, grid_thw)
        for (_, received), expected in zip(calls, reference, strict=True):
            assert all(torch.equal(got, want) for got, want in zip(received, expected, strict=True))
