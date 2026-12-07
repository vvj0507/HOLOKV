"""HoloKV: Block-Local RoPE-Tracking Unitary Holographic Progressive Bit-Plane KV-Cache Compression."""

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "HoloKVReasoningController",
    "SealedBlockBitPlaneBuffer",
    "attach_holokv_controller",
    "compute_optimal_channel_scales",
    "rfwht_forward",
    "rfwht_inverse",
    "RealPackedBitPlaneKV",
    "pack_q4_to_bitplanes",
    "unpack_bitplanes_to_q4",
    "triton_holokv_single_pass_decode",
    "triton_holokv_decode",
]


def __getattr__(name: str):
    """Lazy attribute loader so CPU-only environments can import holokv without torch/triton."""
    if name in {
        "HoloKVReasoningController",
        "SealedBlockBitPlaneBuffer",
        "attach_holokv_controller",
        "compute_optimal_channel_scales",
        "rfwht_forward",
        "rfwht_inverse",
    }:
        from holokv import reasoning_progressive_cache as _rpc

        return getattr(_rpc, name)
    if name in {
        "RealPackedBitPlaneKV",
        "pack_q4_to_bitplanes",
        "unpack_bitplanes_to_q4",
        "triton_holokv_single_pass_decode",
        "triton_holokv_decode",
    }:
        from holokv import triton_bitplane_kernel as _tbk

        return getattr(_tbk, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
