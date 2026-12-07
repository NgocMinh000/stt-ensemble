"""Select a supported Cohere precision on server and Colab GPUs."""

import os


def cohere_dtype(torch):
    """Prefer native BF16; T4 and older GPUs use FP32, avoiding FP16 instability."""
    requested = os.environ.get("CG_COHERE_DTYPE", "auto").lower()
    if requested not in {"auto", "bfloat16", "float32"}:
        raise ValueError("CG_COHERE_DTYPE must be auto, bfloat16 or float32")
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if requested == "bfloat16" and not native_bf16:
        raise RuntimeError("GPU has no native BF16 support; use auto or float32")
    if requested == "float32":
        return torch.float32
    return torch.bfloat16 if native_bf16 else torch.float32
