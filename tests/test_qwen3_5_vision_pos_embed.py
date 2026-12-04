"""CPU-only checks for the Qwen3.5 vision position-embedding interpolation and its per-size cache.

`RBLNQwen3_5VisionModel.fast_pos_embed_interpolate` runs on the host, so most tests bind the methods to a stand-in that
carries only the attributes they read; no vision runtime is created. `test_loaded_model_*` builds the real model class
from a saved torch_artifacts.pth (without an NPU runtime), so `__post_init__` and the real config are covered too. The
reference is the uncached v0.12.0 implementation (one `get_vision_interpolation_indices_and_weights` call over the
whole `grid_thw`).
"""

import json
import types
from collections import OrderedDict

import pytest
import torch
from transformers.vision_utils import get_vision_interpolation_indices_and_weights

from optimum.rbln import (
    RBLNQwen3_5ForConditionalGenerationConfig,
    RBLNQwen3_5MoeForConditionalGenerationConfig,
    RBLNQwen3_5MoeVisionModel,
    RBLNQwen3_5MoeVisionModelConfig,
    RBLNQwen3_5VisionModel,
    RBLNQwen3_5VisionModelConfig,
)


NUM_GRID_PER_SIDE = 8
HIDDEN = 16
MERGE = 2
VISION_CONFIG = {
    "depth": 1,
    "hidden_size": 64,
    "num_heads": 2,
    "intermediate_size": 128,
    "out_hidden_size": 128,
    "patch_size": 16,
    "spatial_merge_size": MERGE,
    "temporal_patch_size": 2,
    "num_position_embeddings": NUM_GRID_PER_SIDE**2,
    "in_channels": 3,
}

VISION_MODEL_CLASSES = [RBLNQwen3_5VisionModel, RBLNQwen3_5MoeVisionModel]
VISION_CONFIG_CLASSES = [RBLNQwen3_5VisionModelConfig, RBLNQwen3_5MoeVisionModelConfig]


def _vision(
    cache_size,
    model_cls=RBLNQwen3_5VisionModel,
    num_grid_per_side=NUM_GRID_PER_SIDE,
    hidden=HIDDEN,
    dtype=torch.float32,
):
    """Stand-in with the attributes `fast_pos_embed_interpolate` reads; `dtype` is the compile dtype."""
    torch.manual_seed(0)
    model = types.SimpleNamespace(
        rbln_config=types.SimpleNamespace(pos_embed_cache_size=cache_size, dtype=dtype),
        pos_embed=torch.nn.Embedding(num_grid_per_side**2, hidden),
        num_grid_per_side=num_grid_per_side,
        spatial_merge_size=MERGE,
        _pos_embed_cache=OrderedDict(),
    )
    for name in ("fast_pos_embed_interpolate", "_frame_pos_embed", "_interpolate_pos_embed"):
        setattr(model, name, types.MethodType(getattr(model_cls, name), model))
    return model


def _reference(model, grid_thw):
    """`fast_pos_embed_interpolate` of optimum-rbln v0.12.0, before the cache: all images in one call."""
    interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
        grid_thw,
        num_grid_per_side=model.num_grid_per_side,
        mode="bilinear",
        align_corners=True,
        spatial_merge_size=model.spatial_merge_size,
    )
    return (model.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)


GRIDS = [
    [[1, 6, 10]],
    [[1, 6, 10], [1, 4, 4], [1, 6, 10], [1, 12, 8]],  # repeated size within one request
    [[3, 4, 6], [1, 4, 6]],  # video frames share the per-frame embeddings of an image of the same size
    [[1, 14, 22], [2, 2, 2]],
    [[2, 68, 120], [1, 2, 2]],  # a full-HD frame pair (1920x1088 at 16px patches)
]


@pytest.mark.parametrize("model_cls", VISION_MODEL_CLASSES)
@pytest.mark.parametrize("cache_size", [0, 1, 16])
def test_matches_reference_bit_for_bit(cache_size, model_cls):
    model = _vision(cache_size, model_cls)
    with torch.no_grad():
        for _ in range(2):  # the second pass is served from the cache when it is enabled
            for grid in GRIDS:
                grid_thw = torch.tensor(grid)
                out, ref = model.fast_pos_embed_interpolate(grid_thw), _reference(model, grid_thw)
                assert out.dtype == ref.dtype and torch.equal(out, ref)


@pytest.mark.parametrize("pos_embed_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("num_threads", [1, 8])
def test_matches_reference_bit_for_bit_on_random_grids(pos_embed_dtype, num_threads):
    """Production-like table (48 x 48 positions, hidden 1152) and random multi-image / video requests."""
    model = _vision(16, num_grid_per_side=48, hidden=1152)
    model.pos_embed.to(pos_embed_dtype)
    generator = torch.Generator().manual_seed(0)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    try:
        with torch.no_grad():
            for _ in range(20):
                num_images = int(torch.randint(1, 4, (1,), generator=generator))
                t = torch.randint(1, 3, (num_images, 1), generator=generator)
                hw = 2 * torch.randint(1, 48, (num_images, 2), generator=generator)
                grid_thw = torch.cat([t, hw], dim=1)
                assert torch.equal(model.fast_pos_embed_interpolate(grid_thw), _reference(model, grid_thw))
    finally:
        torch.set_num_threads(previous_threads)


def test_cache_keeps_the_most_recently_used_sizes():
    model = _vision(2)
    with torch.no_grad():
        for grid in ([[1, 4, 4]], [[1, 6, 6]], [[1, 4, 4]], [[1, 8, 8]]):
            model.fast_pos_embed_interpolate(torch.tensor(grid))
    assert list(model._pos_embed_cache) == [(4, 4), (8, 8)]


def test_cache_stores_one_frame_per_size():
    model = _vision(16)
    model.fast_pos_embed_interpolate(torch.tensor([[3, 4, 6], [1, 4, 6], [2, 6, 4]]))
    assert list(model._pos_embed_cache) == [(4, 6), (6, 4)]
    assert all(v.shape == (24, HIDDEN) and not v.requires_grad for v in model._pos_embed_cache.values())


def test_zero_disables_the_cache():
    model = _vision(0)
    with torch.no_grad():
        model.fast_pos_embed_interpolate(torch.tensor(GRIDS[1]))
    assert len(model._pos_embed_cache) == 0


def test_cached_tensor_is_not_returned_to_the_caller():
    model = _vision(16)
    grid_thw = torch.tensor([[1, 4, 4]])
    with torch.no_grad():
        model.fast_pos_embed_interpolate(grid_thw).add_(1.0)
        assert torch.equal(model.fast_pos_embed_interpolate(grid_thw), _reference(model, grid_thw))


def _loaded_vision(tmp_path, model_cls, config_cls, vision_config=VISION_CONFIG, dtype=torch.float32, **config_kwargs):
    """The real vision model as loading a compiled directory builds it, minus the NPU runtime (`models=[None]`):
    `__init__` -> `__post_init__` loads `visual/torch_artifacts.pth` and creates the position-embedding cache.
    The compile dtype is the HF model's (`update_rbln_config`), so the HF model is built in `dtype`."""
    hf_cls = model_cls._vision_model_class
    hf_config = hf_cls.config_class(**vision_config)
    torch.manual_seed(0)
    hf_model = hf_cls(hf_config).to(dtype).eval()
    rbln_config = model_cls.update_rbln_config(
        preprocessors=None,
        model=hf_model,
        model_config=hf_config,
        rbln_config=config_cls(max_seq_len=[256], npu="RBLN-CR13", **config_kwargs),
    )
    rbln_config.freeze()
    (tmp_path / "visual").mkdir()
    model_cls.save_torch_artifacts(hf_model, tmp_path, "visual", rbln_config)
    model = model_cls([None], hf_config, rbln_config, model_save_dir=tmp_path, subfolder="visual")
    return model, hf_model


@pytest.mark.parametrize("model_cls, config_cls", list(zip(VISION_MODEL_CLASSES, VISION_CONFIG_CLASSES)))
@pytest.mark.parametrize(
    "config_kwargs, cached_sizes",
    [
        ({}, [(6, 6), (4, 4), (8, 8)]),  # default: 16 sizes
        ({"pos_embed_cache_size": 2}, [(4, 4), (8, 8)]),
        ({"pos_embed_cache_size": 0}, []),
    ],
    ids=["default", "2", "0"],
)
def test_loaded_model_honours_the_cache_size(tmp_path, model_cls, config_cls, config_kwargs, cached_sizes):
    model, hf_model = _loaded_vision(tmp_path, model_cls, config_cls, **config_kwargs)
    assert torch.equal(model.pos_embed.weight, hf_model.pos_embed.weight)
    assert model.rbln_config.pos_embed_cache_size == config_kwargs.get("pos_embed_cache_size", 16)
    assert model._pos_embed_cache == OrderedDict()
    with torch.no_grad():
        for grid in ([[1, 4, 4]], [[1, 6, 6]], [[2, 4, 4], [1, 8, 8]]):
            grid_thw = torch.tensor(grid)
            assert torch.equal(model.fast_pos_embed_interpolate(grid_thw), _reference(model, grid_thw))
    assert list(model._pos_embed_cache) == cached_sizes


@pytest.mark.parametrize("model_cls, config_cls", list(zip(VISION_MODEL_CLASSES, VISION_CONFIG_CLASSES, strict=True)))
def test_loaded_bf16_model_caches_in_the_compile_dtype(tmp_path, model_cls, config_cls):
    """The position table stays fp32 and each size is interpolated in fp32 as before; the cache keeps that result
    rounded once to the compile dtype, the value `forward` adds to the bf16 patch embedding."""
    model, _ = _loaded_vision(tmp_path, model_cls, config_cls, dtype=torch.bfloat16)
    assert model.pos_embed.weight.dtype == torch.float32
    with torch.no_grad():
        for _ in range(2):  # the second pass is served from the cache
            for grid in ([[1, 4, 4]], [[2, 6, 4], [1, 4, 4]]):
                grid_thw = torch.tensor(grid)
                out = model.fast_pos_embed_interpolate(grid_thw)
                assert out.dtype == torch.bfloat16
                assert torch.equal(out, _reference(model, grid_thw).to(torch.bfloat16))
    assert set(model._pos_embed_cache) == {(4, 4), (6, 4)}
    assert all(v.dtype == torch.bfloat16 for v in model._pos_embed_cache.values())


@pytest.mark.parametrize("config_cls", VISION_CONFIG_CLASSES)
def test_config_cache_size_is_a_load_time_option(tmp_path, config_cls):
    assert config_cls(max_seq_len=[256]).pos_embed_cache_size == 16
    config = config_cls(max_seq_len=[256], pos_embed_cache_size=4)
    assert config.pos_embed_cache_size == 4
    config.save(tmp_path)
    assert "pos_embed_cache_size" not in (tmp_path / "rbln_config.json").read_text()

    # A parent model reloads its `visual` config from the submodule's own rbln_config.json, passing the config it
    # built from the user's overrides; the cache size must survive that reload.
    assert config_cls.from_pretrained(tmp_path).pos_embed_cache_size == 16
    assert config_cls.from_pretrained(tmp_path, rbln_config=config).pos_embed_cache_size == 4
    reloaded = config_cls.from_pretrained(tmp_path, rbln_config={"pos_embed_cache_size": 2})
    assert reloaded.pos_embed_cache_size == 2


@pytest.mark.parametrize(
    "parent_cls, vision_cls",
    [
        (RBLNQwen3_5ForConditionalGenerationConfig, RBLNQwen3_5VisionModelConfig),
        (RBLNQwen3_5MoeForConditionalGenerationConfig, RBLNQwen3_5MoeVisionModelConfig),
    ],
)
def test_parent_visual_override_reaches_the_reloaded_submodule(tmp_path, parent_cls, vision_cls):
    """`rbln_config={"visual": {"pos_embed_cache_size": N}}` on a compiled VL model: the parent reads its
    rbln_config.json, applies the `visual` override, and the submodule is then rebuilt from visual/rbln_config.json
    with the parent's `visual` config (RBLNBaseModel._from_pretrained / _load_submodules_from_compiled_models)."""
    visual = vision_cls(max_seq_len=[256], npu="RBLN-CR13")
    parent = parent_cls(visual=visual, npu="RBLN-CR13", batch_size=1, max_seq_len=4096)
    parent.save(tmp_path)
    (tmp_path / "visual").mkdir()
    visual.save(tmp_path / "visual")
    saved = json.loads((tmp_path / "rbln_config.json").read_text())
    assert "pos_embed_cache_size" not in json.dumps(saved)

    for override, expected in ((None, 16), ({"pos_embed_cache_size": 3}, 3), ({"pos_embed_cache_size": 0}, 0)):
        kwargs = {} if override is None else {"rbln_visual": override}
        reloaded_parent, _ = parent_cls.from_pretrained(tmp_path, return_unused_kwargs=True, **kwargs)
        assert reloaded_parent.visual.pos_embed_cache_size == expected
        reloaded_visual = vision_cls.from_pretrained(tmp_path / "visual", rbln_config=reloaded_parent.visual)
        assert reloaded_visual.pos_embed_cache_size == expected


@pytest.mark.parametrize("config_cls", VISION_CONFIG_CLASSES)
@pytest.mark.parametrize("value", [-1, True, 2.0, "4"])
def test_config_rejects_invalid_cache_size(value, config_cls):
    with pytest.raises(ValueError, match="pos_embed_cache_size"):
        config_cls(max_seq_len=[256], pos_embed_cache_size=value)
