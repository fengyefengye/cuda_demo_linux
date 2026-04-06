import torch

from bench.models import build_model_variants
from bench.utils import set_global_seed


def test_smoke_inference_shapes_and_finite():
    if not torch.cuda.is_available():
        return

    set_global_seed(123)
    device = torch.device("cuda")

    models, _ = build_model_variants(
        device=device,
        enable_compile=True,
        try_load_extension=True,
        build_extension_if_missing=False,
    )

    x = torch.randn(2, 1, 32, 32, device=device, dtype=torch.float32)

    for name, model in models.items():
        with torch.no_grad():
            y = model(x)

        assert y.shape == (2, 10), f"unexpected output shape in mode={name}: {tuple(y.shape)}"
        assert torch.isfinite(y).all(), f"non-finite output in mode={name}"


def test_smoke_inference_cudagraph_modes():
    if not torch.cuda.is_available():
        return

    set_global_seed(124)
    device = torch.device("cuda")

    models, _ = build_model_variants(
        device=device,
        enable_compile=False,
        enable_cudagraph=True,
        try_load_extension=True,
        build_extension_if_missing=False,
    )

    x = torch.randn(2, 1, 32, 32, device=device, dtype=torch.float32)

    for name, model in models.items():
        if not name.endswith("_graph"):
            continue

        with torch.no_grad():
            y = model(x)

        assert y.shape == (2, 10), f"unexpected output shape in mode={name}: {tuple(y.shape)}"
        assert torch.isfinite(y).all(), f"non-finite output in mode={name}"


def test_smoke_mixed_precision_and_auto_mode():
    if not torch.cuda.is_available():
        return

    set_global_seed(125)
    device = torch.device("cuda")

    dtypes = [torch.float16]
    if torch.cuda.is_bf16_supported():
        dtypes.append(torch.bfloat16)

    for dtype in dtypes:
        models, _ = build_model_variants(
            device=device,
            dtype=dtype,
            enable_compile=False,
            try_load_extension=True,
            build_extension_if_missing=False,
            enable_auto_mode=True,
            auto_fused_max_batch=32,
        )

        for batch in (8, 64):
            x = torch.randn(batch, 1, 32, 32, device=device, dtype=dtype)
            for name in ("eager", "fused", "auto"):
                with torch.no_grad():
                    y = models[name](x)
                assert y.shape == (batch, 10), f"unexpected output shape in mode={name}, dtype={dtype}: {tuple(y.shape)}"
                assert torch.isfinite(y).all(), f"non-finite output in mode={name}, dtype={dtype}"
