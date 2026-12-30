#!/usr/bin/env python3
"""Pack the pinned Mat-TTS v3 INT8 release for audio.cpp, without importing model code.

Requires numpy and gguf. Source: matreek/mat-tts-v3, weights remain OpenRAIL.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import gguf
import numpy as np

REV = "221edba97e34718eef57f7ed257f6c8002f7acfe"
FILES = {
    "config.json": (10500, "44b1c4a8a612aa8a4233b3bbf142b34cdedfb294ce44d1dd22a9b7d5d6172aca"),
    "weights/int8.safetensors": (426677500, "34a2cb3eb66f345e1b4fc69b32ba193c9c06c156d49bae66ef1cbadfbde70fda"),
    "weights/vocos_ru.safetensors": (54138712, "f4b207c7a7e816cf47f7d1eaaaebaa8c16b7b8fcceb7d1e091f00f8500c3297a"),
    "weights/voice_prior_gmm.npz": (696088, "b04d16b8e8fd19d88f26c994048225a349cf05b0ddf39beb9fe18518e578696e"),
}
DTYPES = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "I8": "i1", "I64": "<i8"}


def checked(root, name):
    size, digest = FILES[name]
    path = root / name
    if path.stat().st_size != size:
        raise ValueError(f"{name}: unexpected size")
    with path.open("rb") as f:
        payload = f.read(size + 1)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"{name}: SHA-256 mismatch")
    return payload


def tensors(payload):
    length, = struct.unpack_from("<Q", payload)
    info = json.loads(payload[8:8+length])
    info.pop("__metadata__", None)
    result = {}
    for name, spec in info.items():
        a, b = spec["data_offsets"]
        arr = np.frombuffer(memoryview(payload)[8+length+a:8+length+b], DTYPES[spec["dtype"]])
        # GGUF readers require a non-empty dimension list, even for a scalar.
        result[name] = arr.reshape(spec["shape"] or [1])
    return result


def pack_linear(w, scale):
    if w.ndim != 2 or w.dtype != np.int8 or scale.shape != (w.shape[0], 1):
        raise ValueError("bad row scale or linear shape")
    if not np.isfinite(scale).all() or np.any(scale < 0):
        raise ValueError("bad linear scale")
    if w.shape[1] % 32:
        # cfm.in_proj (356), ncm.dur_trunk.0 (1030): do not pad the input.
        return w.astype(np.float32) * scale, gguf.GGMLQuantizationType.F32
    # A Q8_0 block holds one f16 scale and 32 signed bytes. The release
    # uses one scale per output row. Repeat it, do not requantize the bytes.
    out = np.empty((w.shape[0], w.shape[1] // 32, 34), dtype=np.uint8)
    out[:, :, :2] = scale.astype("<f2", copy=False).view(np.uint8)[:, None, :]
    out[:, :, 2:] = w.view(np.uint8).reshape(w.shape[0], -1, 32)
    return out.reshape(w.shape[0], -1), gguf.GGMLQuantizationType.Q8_0


def convert(root, dst, q4=False):
    import io
    config = checked(root, "config.json")
    cfg = json.loads(config)
    core = tensors(checked(root, "weights/int8.safetensors"))
    vocos = tensors(checked(root, "weights/vocos_ru.safetensors"))
    prior = checked(root, "weights/voice_prior_gmm.npz")
    quant = {f"{group}.{name}" for group, names in cfg["int8_quant_layers"].items() for name in names}
    if quant != {k.removesuffix(".weight_q") for k in core if k.endswith(".weight_q")}:
        raise ValueError("quantization map mismatch")
    if dst.resolve() in {(root / f).resolve() for f in FILES}:
        raise ValueError("output aliases model source")
    writer = gguf.GGUFWriter(dst, "mat_tts_v3")
    writer.add_string("general.license", "openrail")
    if q4:
        writer.add_string("mat_tts_v3.experimental", "Q4_0 aligned INT8 linear layers")
    writer.add_string("mat_tts_v3.revision", REV)
    writer.add_uint32("mat_tts_v3.version", 1)
    writer.add_uint32("mat_tts_v3.sample_rate", cfg["sample_rate"])
    writer.add_string("mat_tts_v3.config", config.decode("utf-8"))
    for name, arr in sorted(core.items()):
        if name.endswith((".weight_scale", "._ema_steps")):
            continue
        if name.endswith(".weight_q"):
            key = name.removesuffix("_q")
            data, dtype = pack_linear(arr, core[key + "_scale"])
            if q4 and dtype == gguf.GGMLQuantizationType.Q8_0:
                dtype = gguf.GGMLQuantizationType.Q4_0
                data = gguf.quantize(arr.astype(np.float32) * core[key + "_scale"], dtype)
            writer.add_tensor(key, data, raw_dtype=dtype)
        elif arr.dtype == np.uint16:
            writer.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            writer.add_tensor(name, arr)
    for name, arr in sorted(vocos.items()):
        writer.add_tensor("vocos." + name, arr)
    with np.load(io.BytesIO(prior), allow_pickle=False) as bank:
        for key, count in (("all", 168), ("female", 60), ("male", 108)):
            centers = bank[key + "_centroids"]
            if centers.shape != (count, 512) or not np.isfinite(centers).all():
                raise ValueError("invalid voice prior")
            writer.add_tensor("prior." + key, np.ascontiguousarray(centers, dtype="<f4"))
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        writer.write_header_to_file(path=stage)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        os.replace(stage, dst)
    finally:
        writer.close()
        stage.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--q4", action="store_true", help="Experimental lossy Q4_0; not the release INT8")
    args = parser.parse_args()
    convert(args.root, args.out, args.q4)
    print(f"{args.out}: {args.out.stat().st_size} bytes")
