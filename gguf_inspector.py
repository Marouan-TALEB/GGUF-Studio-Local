"""Pure-Python GGUF binary header and metadata inspector."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

FILE_TYPE_NAMES: dict[int, str] = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1",
    10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M",
    13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K",
    19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S",
    22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S",
    25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M",
    28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS",
    31: "MOSTLY_IQ1_M",
    32: "MOSTLY_BF16",
    36: "MOSTLY_TQ1_0",
    37: "MOSTLY_TQ2_0",
}


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise EOFError(f"Unexpected EOF while reading {n} bytes")
    return data


def _read_string(f: BinaryIO, version: int) -> str:
    len_fmt = "<I" if version == 1 else "<Q"
    len_size = 4 if version == 1 else 8
    (length,) = struct.unpack(len_fmt, _read_exact(f, len_size))
    if length > 16 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    raw = _read_exact(f, length)
    return raw.decode("utf-8", errors="replace")


def _skip_value(f: BinaryIO, vtype: int, version: int) -> None:
    if vtype in _SCALAR_FORMATS:
        _, size = _SCALAR_FORMATS[vtype]
        f.seek(size, os.SEEK_CUR)
    elif vtype == GGUF_TYPE_STRING:
        len_fmt = "<I" if version == 1 else "<Q"
        len_size = 4 if version == 1 else 8
        (length,) = struct.unpack(len_fmt, _read_exact(f, len_size))
        f.seek(length, os.SEEK_CUR)
    elif vtype == GGUF_TYPE_ARRAY:
        (elem_type,) = struct.unpack("<I", _read_exact(f, 4))
        count_fmt = "<I" if version == 1 else "<Q"
        count_size = 4 if version == 1 else 8
        (count,) = struct.unpack(count_fmt, _read_exact(f, count_size))
        if elem_type in _SCALAR_FORMATS:
            _, size = _SCALAR_FORMATS[elem_type]
            f.seek(size * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(f, elem_type, version)
    else:
        raise ValueError(f"Unknown GGUF value type: {vtype}")


def _read_value(f: BinaryIO, vtype: int, version: int, max_array_items: int = 32) -> Any:
    if vtype in _SCALAR_FORMATS:
        fmt, size = _SCALAR_FORMATS[vtype]
        return struct.unpack(fmt, _read_exact(f, size))[0]

    if vtype == GGUF_TYPE_STRING:
        return _read_string(f, version)

    if vtype == GGUF_TYPE_ARRAY:
        (elem_type,) = struct.unpack("<I", _read_exact(f, 4))
        count_fmt = "<I" if version == 1 else "<Q"
        count_size = 4 if version == 1 else 8
        (count,) = struct.unpack(count_fmt, _read_exact(f, count_size))

        if count > max_array_items:
            if elem_type in _SCALAR_FORMATS:
                _, size = _SCALAR_FORMATS[elem_type]
                f.seek(size * count, os.SEEK_CUR)
            else:
                for _ in range(count):
                    _skip_value(f, elem_type, version)
            return f"<array[{count} items]>"

        return [_read_value(f, elem_type, version, max_array_items) for _ in range(count)]

    raise ValueError(f"Unknown GGUF value type: {vtype}")


def format_bytes(num_bytes: int) -> str:
    """Return a human-readable byte size string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def inspect_gguf(file_path: str | Path) -> dict[str, Any]:
    """Parse a GGUF file header and return structured metadata and summary."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    file_size = path.stat().st_size

    with path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file (magic={magic!r}, expected b'GGUF')")

        (version,) = struct.unpack("<I", _read_exact(f, 4))
        if version not in (1, 2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        count_fmt = "<I" if version == 1 else "<Q"
        count_size = 4 if version == 1 else 8
        (tensor_count,) = struct.unpack(count_fmt, _read_exact(f, count_size))
        (kv_count,) = struct.unpack(count_fmt, _read_exact(f, count_size))

        metadata: dict[str, Any] = {}
        # Guard against malformed headers with absurd KV counts
        safe_kv_count = min(kv_count, 4096)
        for _ in range(safe_kv_count):
            key = _read_string(f, version)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            val = _read_value(f, vtype, version)
            metadata[key] = val

    arch = str(metadata.get("general.architecture", "unknown"))
    file_type_id = metadata.get("general.file_type")
    file_type_name = (
        FILE_TYPE_NAMES.get(int(file_type_id), f"TYPE_{file_type_id}")
        if isinstance(file_type_id, int)
        else "unknown"
    )

    summary = {
        "file_name": path.name,
        "file_path": str(path.resolve()),
        "file_size_bytes": file_size,
        "file_size_human": format_bytes(file_size),
        "gguf_version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "architecture": arch,
        "model_name": metadata.get("general.name", path.stem),
        "quantization": file_type_name,
        "context_length": metadata.get(f"{arch}.context_length"),
        "embedding_length": metadata.get(f"{arch}.embedding_length"),
        "block_count": metadata.get(f"{arch}.block_count"),
        "head_count": metadata.get(f"{arch}.attention.head_count"),
        "head_count_kv": metadata.get(f"{arch}.attention.head_count_kv"),
        "has_chat_template": "tokenizer.chat_template" in metadata,
        "chat_template": metadata.get("tokenizer.chat_template"),
        "estimated_min_ram_gb": round((file_size / (1024**3)) * 1.2 + 0.5, 2),
    }

    return {
        "summary": summary,
        "metadata": metadata,
    }
