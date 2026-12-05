#!/usr/bin/env python3
"""HF -> GGUF converter for ``baidu/Unlimited-SVG`` (plan item N3).

Produces two artefacts from the vendor checkpoint (nothing is downloaded):

  1. a ``deepseek2-ocr`` TEXT GGUF (f32 by default; a later step quantises it
     to q8_0 with ``llama-quantize-modchip-svg``), and
  2. a vision ``mmproj`` GGUF whose SAM / CLIP position tables are BAKED for
     the vendor's 2048 px single-view recipe (``v.sam.pos_embd.weight``
     ``[768,128,128,1]`` and ``v.position_embd.weight`` ``[1024,1025]``) and
     which declares ``clip.vision.preproc_image_size=2048`` /
     ``preproc_min_tiles=0`` / ``preproc_max_tiles=0`` - the three keys the
     N1 engine patch reads (ARCHITECTURE_PLAN_unlimited-svg-helper.md F11/F12).

Why a bespoke converter: at the pinned engine sha (b12604 /
``46eb1742d``) ``conversion/deepseek.py`` registers
``DeepseekOCRForCausalLM`` / ``UnlimitedOCRForCausalLM`` but this checkpoint's
``architectures[0]`` is ``UnlimitedSVGForCausalLM``, which upstream does not
know (plan notes: "that is why N3 exists").

Every name, shape, dtype and metadata value in this file was READ from a
working artefact (``markldn/Unlimited-SVG-GGUF`` = the ``ref`` channel) or
from the pinned llama.cpp source - not guessed.  The two position tables were
additionally verified bit-exact against the independent 2048 implementation
(``Xylolabs`` = the ``oracle`` channel) by :func:`compare_pos_tables`.

GGUF layout rule used throughout: a GGML tensor's ``ne`` is the *reversed*
shape of the source (HF/torch) array and its bytes are the source array's raw
C-contiguous bytes.  That is exactly what upstream's ``gguf_writer`` does
(``gguf-py/gguf/gguf_writer.py`` writes ``shape[n_dims-1-j]``) and it was
verified against ``ref`` (``v.sam.blk.0.attn.qkv.weight`` etc., max abs error
3e-8 bf16-vs-f16, and the expert stacking proven by dequantising
``ref``'s q8_0 ``blk.1.ffn_{up,gate,down}_exps.weight`` slabs against
``model.layers.1.mlp.experts.<k>.*``).

Python contract: plan section 4.1 N3 says ``[3.11]`` - this module parses
under CPython 3.11, imports only the standard library at module scope, and
imports ``numpy`` / ``torch`` LAZILY inside the functions that need them
(``torch`` is only needed by the two interpolation helpers, and the CI box has
none).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Sequence

# --------------------------------------------------------------------------
# constants (plan section 4.1 N3 contract)
# --------------------------------------------------------------------------

#: shapes (GGML ``ne`` order) the two position tables must have at 2048 px
pos_table_shapes: dict[str, tuple[int, ...]] = {
    "v.sam.pos_embd.weight": (768, 128, 128, 1),
    "v.position_embd.weight": (1024, 1025),
}


def grids_for(image_size: int) -> tuple:
    """(sam_grid, clip_grid) per side for an ``image_size`` px single view.

    SAM patch 16 -> sam_grid = V/16; downsample_ratio 4 -> clip_grid = V/64.
    At the shipped VENDOR_IMAGE_SIZE this is (128, 32); at the checkpoint's
    native 1024 it is (64, 16) — the un-interpolated source grids, so the two
    interp helpers return the native tables verbatim.
    """
    return image_size // 16, image_size // 64


def pos_table_shapes_for(image_size: int) -> dict:
    """The position-table ``ne`` contract for an arbitrary (multiple-of-64) view."""
    sam_grid, clip_grid = grids_for(image_size)
    return {
        "v.sam.pos_embd.weight": (768, sam_grid, sam_grid, 1),
        "v.position_embd.weight": (1024, clip_grid * clip_grid + 1),
    }

TEXT_ARCH = "deepseek2-ocr"
CLIP_ARCH = "clip"
PROJECTOR_TYPE = "deepseekocr"          # NOT "unlimitedsvg" (F19: unknown to b12604)
VENDOR_IMAGE_SIZE = 2048                # F6/F7: single 2048 px global view
SAM_GRID = 128                          # 2048 / sam patch 16
CLIP_GRID = 32                          # 128 / downsample_ratio 4
MODEL_NAME = "Unlimited SVG"
SOURCE_REPO = "baidu/Unlimited-SVG"
SOURCE_URL = "https://huggingface.co/baidu/Unlimited-SVG"
LICENSE = "mit"
TAGS = ["baidu", "vision-language", "image-text-to-text"]
CKPT_SAFETENSORS = "model-00001-of-000001.safetensors"
CKPT_SAFETENSORS_BYTES = 6672547088
DEFAULT_TEXT_OUT = "Unlimited-SVG-f32.gguf"
DEFAULT_MMPROJ_OUT = "mmproj-Unlimited-SVG-2048-F16.gguf"

#: ``ref`` (markldn) writes ``tokenizer.ggml.pre`` = "deepseek-v3"; upstream
#: derives it by hashing a probe string through the HF tokenizer, which needs
#: ``transformers``.  We take the value from the working GGUF (see report).
TOKENIZER_PRE = "deepseek-v3"
TOKENIZER_MODEL = "gpt2"

# GGUF value type ids (GGUF spec v3)
G_TYPE_UINT32 = 4
G_TYPE_INT32 = 5
G_TYPE_FLOAT32 = 6
G_TYPE_BOOL = 7
G_TYPE_STRING = 8
G_TYPE_ARRAY = 9

# ggml tensor type ids we are able to write
GGML_F32 = 0
GGML_F16 = 1

_GGML_TYPE_NAME = {GGML_F32: "f32", GGML_F16: "f16"}
_GGML_TYPE_SIZE = {GGML_F32: 4, GGML_F16: 2}

_G_TYPE_NAME = {
    G_TYPE_UINT32: "u32", G_TYPE_INT32: "i32", G_TYPE_FLOAT32: "f32",
    G_TYPE_BOOL: "bool", G_TYPE_STRING: "str", G_TYPE_ARRAY: "arr",
}

#: llama.cpp ``LlamaFileType`` values
FILE_TYPE_ALL_F32 = 0
FILE_TYPE_MOSTLY_F16 = 1
FILE_TYPE_MOSTLY_Q8_0 = 7

# llama.cpp ``TokenType`` values
TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_USER_DEFINED = 4
TOKEN_TYPE_UNUSED = 5

# --------------------------------------------------------------------------
# chat templates (arm V_A vs V_A2 of the bake-off; plan decision 14)
# --------------------------------------------------------------------------

#: verbatim from ``ref/Unlimited-SVG-Q8_0.gguf`` (read out of the GGUF, byte
#: for byte): the client is expected to put the mtmd media marker
#: (``<__media__>``) into the message content itself, which is what
#: ``TEXT_AFTER_IMAGE = " SVG:"`` in N8 does.
TEMPLATE_PASSTHROUGH = "{% for m in messages %}{{m['content']}}{% endfor %}"

#: the ``deepseek`` conversation format of the checkpoint's own
#: ``conversation.py``: ``roles=("<|User|>", "<|Assistant|>")``,
#: ``sep="\\n\\n"``, ``sep2="<｜end▁of▁sentence｜>"``, empty system
#: prompt -> ``<|User|>: {content}\n\n<|Assistant|>``.
#: NOTE (finding, reported by N3): ``UnlimitedSVGForCausalLM.infer()`` calls
#: ``format_messages(..., sft_format='plain')`` - i.e. the vendor prompt is
#: the *bare* ``"<image> SVG:"`` with NO role wrappers, so ``passthrough`` is
#: the template that reproduces ``infer()`` and this one is the hypothesis
#: that ``V_A`` vs ``V_A2`` measures.
TEMPLATE_SFT = (
    "{% for m in messages %}"
    "{% if m['role'] == 'assistant' %}"
    "{{ '<|Assistant|>:' + m['content'] + '\u003c\uff5cend\u2581of\u2581sentence\uff5c\u003e\\n\\n' }}"
    "{% else %}"
    "{{ '<|User|>: ' + m['content'] + '\\n\\n' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|Assistant|>:' }}{% endif %}"
)

#: the template the SHIPPED (``local``) channel bakes: upstream's idea
#: (``6f5b3a8``, Synchopate/Unlimited-SVG-GGUF) of a REAL Jinja template that
#: renders a *content array* the vendor way, plus the part type this engine
#: actually hands the template.  Why it exists: ``passthrough`` renders
#: ``{{ m['content'] }}``, which is correct for a STRING content and garbage
#: (a Python-list repr of the part dicts) for the OpenAI content ARRAY a
#: generic GGUF loader -- or ``--jinja`` on a client that does not flatten it
#: -- sends.
#:
#: Contract, all three clauses measured, not assumed:
#:  (a) content array -> image part renders the media marker, text part renders
#:      its text, IN ORDER; string content renders verbatim.
#:  (b) NO ChatML / ``<|User|>`` / system / instruction wrapper, and NO
#:      whitespace of its own: every Jinja tag is ``{%- ... -%}`` so the
#:      tag's surrounding whitespace is stripped and the template emits only
#:      what the parts say.  The vendor prompt is exactly ``<image> SVG:``
#:      (``UnlimitedSVGForCausalLM.infer()`` -> ``format_messages(...,
#:      sft_format='plain')``) and the prompt this repo MEASURED on the
#:      shipping artefacts is ``BOS + ' SVG:'`` -- the marker is a
#:      zero-width placeholder that mtmd replaces with the 1057 image tokens
#:      (docs/UNLIMITED_SVG_OPTIMIZATIONS.md row 5/7), so anything the
#:      template adds around it would be a real token in the vendor's slot.
#:  (c) ``scripts/test_svg_chat_template.py`` RENDERS this string (jinja2 when
#:      the interpreter has it, a self-contained mini-renderer otherwise) and
#:      asserts the three required outputs.
#:
#: Media marker: the literal ``<__media__>`` for an ``image``/``image_url``
#: part, exactly as upstream bakes it.  It must agree with
#: ``svg_helper.MEDIA_MARKER_DEFAULT`` / ``MODCHIP_SVG_MEDIA_MARKER``
#: (scripts/start_svg_server.sh always exports it as LLAMA_MEDIA_MARKER).
#: The engine is NOT asked for the marker at render time: at the pinned sha
#: ``media_marker`` is not a template global (grep of common/chat.cpp shows it
#: only as a content-part type), and a ``{{ media_marker }}`` reference would
#: render empty on an undefined variable.
#:
#: The ``media_marker`` part type is what llama-server hands a template that
#: asks for typed content: it rewrites an ``image_url`` part into
#: ``{"type": "media_marker", "text": <marker>}`` before rendering
#: (tools/server/server-common.cpp ``oaicompat_content_load_media``), so a
#: template that only knows ``image_url`` would skip such a part.  MEASURED on
#: this engine, the chat path is even less fussy: a message that contains media
#: is FLATTENED back into one string with the marker in place
#: (common/chat.cpp:167 ``if (concat_typed_text || contains_media())``), which is
#: why ``--jinja`` on the OLD ``passthrough`` GGUF still rendered the vendor
#: prompt (docs row 5, and the /slots reading of TASK A).  The typed branches are
#: therefore for the loaders that do pass an array (HF-style, and any future
#: server that keeps the parts) -- and they render the marker, never a repr.
TEMPLATE_VENDOR = (
    "{%- for message in messages -%}"
    "{%- if message['content'] is string -%}"
    "{{ message['content'] }}"
    "{%- else -%}"
    "{%- for part in message['content'] -%}"
    "{%- if part['type'] == 'image' or part['type'] == 'image_url' -%}"
    "<__media__>"
    "{%- elif part['type'] == 'media_marker' -%}"
    "{{ part['text'] }}"
    "{%- elif part['type'] == 'text' -%}"
    "{{ part['text'] }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
)

CHAT_TEMPLATES = {
    "passthrough": TEMPLATE_PASSTHROUGH,
    "sft": TEMPLATE_SFT,
    "vendor": TEMPLATE_VENDOR,
}

#: the template the ``local`` (shipping) channel is built with; N4 passes it to
#: ``--template`` and stamps it in the manifest, so the artefact and its pin
#: cannot disagree about what was baked.  ``passthrough`` stays the CLI default:
#: an explicit ``--template`` is still how you ask for a different one.
SHIPPED_TEMPLATE = "vendor"


class ConvertError(RuntimeError):
    """Raised for anything this converter refuses to guess."""


# --------------------------------------------------------------------------
# safetensors range reader
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class TensorRef:
    """One tensor of a safetensors file: name, dtype, shape and byte range."""
    path: str
    name: str
    dtype: str            # "BF16" | "F16" | "F32" | ...
    shape: tuple[int, ...]
    start: int            # relative to the end of the header
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.start


_ST_DTYPES = {
    "F32": ("<f4", 4), "F16": ("<f2", 2), "BF16": ("<u2", 2),
    "F64": ("<f8", 8), "I64": ("<i8", 8), "I32": ("<i4", 4), "I16": ("<i2", 2),
    "I8": ("<i1", 1), "U8": ("|u1", 1), "BOOL": ("|u1", 1),
}


def read_safetensors_index(p: str) -> dict[str, TensorRef]:
    """Parse the safetensors *file header* and return name -> TensorRef.

    ``p`` may be the ``.safetensors`` file itself or a directory containing
    exactly one.  Only the (small) JSON header is read - never the weights.
    """
    path = p
    if os.path.isdir(path):
        cands = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
        if len(cands) != 1:
            raise ConvertError("no unique .safetensors in %s (found %r)" % (path, cands))
        path = os.path.join(path, cands[0])
    if not os.path.isfile(path):
        raise ConvertError("safetensors file not found: %s" % path)
    with open(path, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        if hdr_len <= 0 or hdr_len > 1 << 28:
            raise ConvertError("implausible safetensors header length %d in %s" % (hdr_len, path))
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
    refs: dict[str, TensorRef] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        refs[name] = TensorRef(path, name, meta["dtype"], tuple(meta["shape"]), int(s), int(e))
    return refs


def load_tensor(ref: TensorRef, dtype: Any = None) -> Any:
    """Range-read ONE tensor into a numpy array (numpy imported lazily).

    ``dtype`` is a numpy dtype (or None = native).  BF16 is widened to F32 by
    a left shift (exact), F16 is widened losslessly for our sources.
    """
    import numpy as np
    np_dtype = _ST_DTYPES[ref.dtype][0]
    with open(ref.path, "rb") as fh:
        fh.seek(_data_start(ref) + ref.start)
        raw = fh.read(ref.end - ref.start)
    arr = np.frombuffer(raw, dtype=np.dtype(np_dtype))
    if ref.dtype == "BF16":
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    arr = arr.reshape(ref.shape)
    if dtype is not None:
        arr = arr.astype(dtype)
    return arr


def _header_len(fh: Any) -> int:
    fh.seek(0)
    n = struct.unpack("<Q", fh.read(8))[0]
    return 8 + n


def _data_start(ref: TensorRef) -> int:
    """Absolute file offset of byte 0 of the safetensors data section."""
    cached = getattr(load_tensor, "_ds_cache", None)
    if cached is None:
        cached = {}
        load_tensor._ds_cache = cached  # type: ignore[attr-defined]
    if ref.path not in cached:
        with open(ref.path, "rb") as fh:
            cached[ref.path] = _header_len(fh)
    return cached[ref.path]


# --------------------------------------------------------------------------
# GGUF metadata reader + tensor range reader (used by the parity checks;
# they must work on third-party GGUFs without loading their data)
# --------------------------------------------------------------------------

@dataclass
class GGUFKV:
    key: str
    vtype: int
    value: Any
    elem_type: int = -1        # for arrays


@dataclass
class GGUFTensorInfo:
    name: str
    shape: tuple[int, ...]     # GGML ne order (ne[0] first)
    dtype: int
    offset: int                # relative to the data section


@dataclass
class GGUFMeta:
    path: str
    version: int
    n_tensors: int
    kv: dict
    order: list
    tensors: list
    data_start: int
    alignment: int = 32

    def tensor(self, name: str) -> GGUFTensorInfo | None:
        for t in self.tensors:
            if t.name == name:
                return t
        return None

    def get(self, key: str, default: Any = None) -> Any:
        item = self.kv.get(key)
        return default if item is None else item.value


def _read_str(fh: Any) -> str:
    n = struct.unpack("<Q", fh.read(8))[0]
    return fh.read(n).decode("utf-8")


def _read_val(fh: Any, vtype: int) -> Any:
    if vtype == G_TYPE_STRING:
        return _read_str(fh)
    if vtype == G_TYPE_ARRAY:
        elem = struct.unpack("<I", fh.read(4))[0]
        n = struct.unpack("<Q", fh.read(8))[0]
        return [_read_val(fh, elem) for _ in range(n)]
    if vtype in (10, 11, 12, 13):        # u64 / i64 / f64 / f32-array-ish
        fmt, size = {10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}[vtype]
        return struct.unpack(fmt, fh.read(size))[0]
    fmt = {
        0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
        G_TYPE_UINT32: ("<I", 4), G_TYPE_INT32: ("<i", 4), G_TYPE_FLOAT32: ("<f", 4),
        G_TYPE_BOOL: ("<B", 1),
    }.get(vtype)
    if fmt is None:
        raise ConvertError("unknown GGUF value type %d (file truncated or v+ spec)" % vtype)
    return struct.unpack(fmt[0], fh.read(fmt[1]))[0]


def read_gguf_meta(path: str) -> GGUFMeta:
    """Read header + KV + tensor-info of a GGUF (no tensor data)."""
    with open(path, "rb") as fh:
        if fh.read(4) != b"GGUF":
            raise ConvertError("not a GGUF file: %s" % path)
        version = struct.unpack("<I", fh.read(4))[0]
        n_tensors = struct.unpack("<Q", fh.read(8))[0]
        n_kv = struct.unpack("<Q", fh.read(8))[0]
        kv: dict[str, GGUFKV] = {}
        order: list[str] = []
        for _ in range(n_kv):
            key = _read_str(fh)
            vtype = struct.unpack("<I", fh.read(4))[0]
            if vtype == G_TYPE_ARRAY:
                elem = struct.unpack("<I", fh.read(4))[0]
                n = struct.unpack("<Q", fh.read(8))[0]
                value = [_read_val(fh, elem) for _ in range(n)]
                kv[key] = GGUFKV(key, vtype, value, elem)
            else:
                kv[key] = GGUFKV(key, vtype, _read_val(fh, vtype))
            order.append(key)
        tensors: list[GGUFTensorInfo] = []
        for _ in range(n_tensors):
            name = _read_str(fh)
            n_dims = struct.unpack("<I", fh.read(4))[0]
            shape = tuple(struct.unpack("<Q", fh.read(8))[0] for _ in range(n_dims))
            dtype = struct.unpack("<I", fh.read(4))[0]
            offset = struct.unpack("<Q", fh.read(8))[0]
            tensors.append(GGUFTensorInfo(name, shape, dtype, offset))
        info_end = fh.tell()
    align = 32
    if "general.alignment" in kv:
        align = int(kv["general.alignment"].value)
    return GGUFMeta(path, version, n_tensors, kv, order, tensors,
                    (info_end + align - 1) // align * align, align)


def read_gguf_tensor(meta: GGUFMeta, name: str, n_elements: int = 0,
                     element_offset: int = 0) -> Any:
    """Range-read (part of) one GGUF tensor as a numpy array in ne order.

    Supported: f32, f16, bf16, q8_0 (dequantised).  ``element_offset`` /
    ``n_elements`` count *elements* along the tensor's flat (ne) order.
    """
    import numpy as np
    info = meta.tensor(name)
    if info is None:
        raise ConvertError("%s: no tensor %s" % (os.path.basename(meta.path), name))
    nel = 1
    for d in info.shape:
        nel *= int(d)
    if n_elements <= 0:
        element_offset, n_elements = 0, nel
    if info.dtype == GGML_F32:
        per, dt, size = 1, np.dtype("<f4"), 4
    elif info.dtype == GGML_F16:
        per, dt, size = 1, np.dtype("<f2"), 2
    elif info.dtype == 30:            # BF16
        per, dt, size = 1, np.dtype("<u2"), 2
    elif info.dtype == 8:             # Q8_0: 34 bytes per 32 elements
        per, dt, size = 32, np.dtype("<u1"), 34
    else:
        raise ConvertError("%s: tensor %s has unsupported ggml type %d"
                           % (os.path.basename(meta.path), name, info.dtype))
    if element_offset % per or n_elements % per:
        raise ConvertError("range must be block aligned for %s" % name)
    with open(meta.path, "rb") as fh:
        fh.seek(meta.data_start + info.offset + (element_offset // per) * size)
        raw = np.frombuffer(fh.read((n_elements // per) * size), dtype=dt)
    if info.dtype == 8:
        blocks = raw.reshape(-1, 34)
        d = blocks[:, :2].copy().view(np.dtype("<f2")).astype(np.float32).reshape(-1, 1)
        qs = blocks[:, 2:].astype(np.int8).astype(np.float32)
        return (d * qs).reshape(-1)
    return raw.astype(np.float32)


# --------------------------------------------------------------------------
# GGUF v3 writer
# --------------------------------------------------------------------------

@dataclass
class KV:
    """One GGUF key/value pair (what ``text_gguf_kv`` / ``vision_gguf_kv`` return)."""
    key: str
    vtype: int
    value: Any
    elem_type: int = -1


def kv_str(key: str, value: str) -> KV:
    return KV(key, G_TYPE_STRING, str(value))


def kv_u32(key: str, value: int) -> KV:
    return KV(key, G_TYPE_UINT32, int(value))


def kv_f32(key: str, value: float) -> KV:
    return KV(key, G_TYPE_FLOAT32, float(value))


def kv_bool(key: str, value: bool) -> KV:
    return KV(key, G_TYPE_BOOL, bool(value))


def kv_arr(key: str, values: Sequence[Any], elem_type: int) -> KV:
    return KV(key, G_TYPE_ARRAY, list(values), elem_type)


def _enc_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _enc_val(value: Any, vtype: int) -> bytes:
    if vtype == G_TYPE_STRING:
        return _enc_str(value)
    if vtype == G_TYPE_BOOL:
        return struct.pack("<B", 1 if value else 0)
    if vtype == G_TYPE_UINT32:
        return struct.pack("<I", int(value))
    if vtype == G_TYPE_INT32:
        return struct.pack("<i", int(value))
    if vtype == G_TYPE_FLOAT32:
        return struct.pack("<f", float(value))
    raise ConvertError("cannot encode GGUF type %d" % vtype)


def _enc_kv(item: KV) -> bytes:
    out = _enc_str(item.key) + struct.pack("<I", item.vtype)
    if item.vtype != G_TYPE_ARRAY:
        return out + _enc_val(item.value, item.vtype)
    buf = out + struct.pack("<I", item.elem_type) + struct.pack("<Q", len(item.value))
    for v in item.value:
        buf += _enc_val(v, item.elem_type)
    return buf


@dataclass
class TensorSpec:
    """A tensor to write.  ``producer`` returns the source array (HF/torch axis
    order) or an iterable of such arrays; the GGML ``ne`` is ``reversed(shape)``
    and the bytes are the raw C-contiguous data, converted to ``dtype``."""
    name: str
    shape: tuple[int, ...]        # source (HF/torch) axis order
    dtype: int                    # GGML_F32 | GGML_F16
    producer: Callable[[], Any]

    @property
    def ne(self) -> tuple[int, ...]:
        return tuple(reversed(self.shape))

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    @property
    def nbytes(self) -> int:
        return self.n_elements * _GGML_TYPE_SIZE[self.dtype]


def _tensor_chunks(spec: TensorSpec) -> Iterator[bytes]:
    import numpy as np
    obj = spec.producer()
    if isinstance(obj, (bytes, bytearray, memoryview)):
        yield bytes(obj)
        return
    if isinstance(obj, np.ndarray):
        yield np.ascontiguousarray(obj).astype(np.float32 if spec.dtype == GGML_F32 else np.float16,
                                             copy=False).tobytes()
        return
    for part in obj:                     # iterable of arrays (streamed stacking)
        yield np.ascontiguousarray(part).astype(np.float32 if spec.dtype == GGML_F32 else np.float16,
                                                copy=False).tobytes()


def write_gguf(out: str, kvs: Sequence[KV], tensors: Sequence[TensorSpec],
               alignment: int = 32, quiet: bool = False) -> int:
    """Write a GGUF v3 file (little-endian, F16/F32 data, ``alignment`` padding).

    Tensors are produced lazily, one at a time, so peak memory stays at one
    tensor (the largest stacked MoE tensor is streamed expert by expert).
    Returns the file size.
    """
    names = [t.name for t in tensors]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ConvertError("duplicate tensor names: %s" % ", ".join(dupes))

    # pass 1: assign offsets
    offset = 0
    infos = []
    for spec in tensors:
        offset = (offset + alignment - 1) // alignment * alignment
        infos.append((spec, offset))
        offset += spec.nbytes

    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors))
    header += struct.pack("<Q", len(kvs))
    body = b"".join(_enc_kv(k) for k in kvs)
    tinfo = b""
    for spec, off in infos:
        tinfo += _enc_str(spec.name) + struct.pack("<I", len(spec.ne))
        for d in spec.ne:
            tinfo += struct.pack("<Q", int(d))
        tinfo += struct.pack("<I", spec.dtype) + struct.pack("<Q", off)

    tmp = out + ".part"
    with open(tmp, "wb") as fh:
        fh.write(header)
        fh.write(body)
        fh.write(tinfo)
        info_end = fh.tell()
        pad = (-info_end) % alignment
        fh.write(b"\0" * pad)
        pos = info_end + pad
        for spec, off in infos:
            if pos != off:                  # defensive: should never happen
                fh.write(b"\0" * (off - pos))
                pos = off
            for chunk in _tensor_chunks(spec):
                fh.write(chunk)
                pos += len(chunk)
            if pos != off + spec.nbytes:
                raise ConvertError("%s: wrote %d bytes, expected %d"
                                   % (spec.name, pos - off, spec.nbytes))
            pos = off + spec.nbytes
    os.replace(tmp, out)
    size = os.path.getsize(out)
    if not quiet:
        print("wrote %s: %d tensors, %d B (%.2f GiB)"
              % (out, len(tensors), size, size / 2**30))
    return size


# --------------------------------------------------------------------------
# position-table interpolation - a faithful port of the checkpoint's own
# deepencoder.py (get_abs_pos lines 199-233, get_abs_pos_sam lines 548-565)
# --------------------------------------------------------------------------

def _torch():
    """Lazy torch import (CI has none; the venv used for conversion does)."""
    try:
        import torch                      # noqa: F401
        import torch.nn.functional as F   # noqa: F401
    except ImportError as exc:              # pragma: no cover - CI box
        raise ConvertError(
            "torch is required to bake the position tables (it is imported lazily "
            "so this module still imports without it). Install it in the build venv "
            "or run with --components text. (%s)" % exc) from exc
    import torch
    return torch


def interp_sam_pos_emb(src: Any, n: int = SAM_GRID) -> Any:
    """SAM-ViT-B absolute position table -> ``n x n`` grid.

    Port of ``deepencoder.py::get_abs_pos_sam`` (lines 548-565): NO class
    token, ``F.interpolate(mode='bicubic', antialias=True,
    align_corners=False)`` in fp32, NHWC -> NCHW -> NHWC.

    ``src``: numpy ``(1, 64, 64, 768)`` (the checkpoint's ``pos_embed``).
    Returns a numpy array in the checkpoint's own ``(1, n, n, 768)`` layout,
    which the writer emits as GGML ``ne = (768, n, n, 1)`` - i.e. exactly
    ``pos_table_shapes["v.sam.pos_embd.weight"]``.
    """
    import numpy as np
    torch = _torch()
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(src)).to(torch.float32)
    if t.dim() == 3:                       # (n, n, C) accepted too
        t = t.unsqueeze(0)
    src_size = t.size(1)
    if src_size == n:
        return np.ascontiguousarray(t.numpy())
    old = t.permute(0, 3, 1, 2)            # (1, C, H, W)
    new = F.interpolate(old, size=(n, n), mode="bicubic", antialias=True, align_corners=False)
    new = new.permute(0, 2, 3, 1)          # (1, n, n, C)
    return np.ascontiguousarray(new.numpy())


def interp_clip_pos(src: Any, n: int = CLIP_GRID) -> Any:
    """CLIP-L-14-224 learned position table -> ``n x n`` patch grid.

    Port of ``deepencoder.py::get_abs_pos`` (lines 199-233): row 0 is the
    ``[CLS]`` position and is PRESERVED (kept first), the remaining
    ``src_size*src_size`` rows are reshaped NHWC -> NCHW, interpolated
    ``bicubic / antialias=True / align_corners=False`` in fp32, then the CLS
    row is concatenated back in front.

    ``src``: numpy ``(257, 1024)``.  Returns ``(n*n + 1, 1024)`` (CLS first),
    emitted as GGML ``ne = (1024, n*n + 1)``
    == ``pos_table_shapes["v.position_embd.weight"]``.
    """
    import numpy as np
    torch = _torch()
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(src)).to(torch.float32)
    if t.dim() == 3:
        t = t.squeeze(0)
    dim = t.size(-1)
    cls_token, old_pos_embed = t[:1], t[1:]
    src_size = int(math.sqrt(t.shape[0] - 1))
    if src_size == n:
        return np.ascontiguousarray(t.numpy())
    old = old_pos_embed.view(1, src_size, src_size, dim).permute(0, 3, 1, 2).contiguous()
    new = F.interpolate(old, size=(n, n), mode="bicubic", antialias=True, align_corners=False)
    new = new.permute(0, 2, 3, 1).reshape(n * n, dim)
    out = torch.cat([cls_token, new], dim=0)
    return np.ascontiguousarray(out.numpy())


def _interp_alt(src: Any, n: int, kind: str, sam: bool) -> Any:
    """Straw-man resamplers, for the method-attribution table only."""
    import numpy as np
    torch = _torch()
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(src)).to(torch.float32)
    if sam:
        t4 = t if t.dim() == 4 else t.unsqueeze(0)
        old = t4.permute(0, 3, 1, 2)
        cls = None
    else:
        t2 = t.squeeze(0) if t.dim() == 3 else t
        cls = t2[:1]
        src_size = int(math.sqrt(t2.shape[0] - 1))
        old = t2[1:].view(1, src_size, src_size, t2.size(-1)).permute(0, 3, 1, 2).contiguous()
    if kind == "bicubic_no_antialias":
        new = F.interpolate(old, size=(n, n), mode="bicubic", antialias=False,
                            align_corners=False)
    elif kind == "bilinear":
        new = F.interpolate(old, size=(n, n), mode="bilinear", antialias=True,
                            align_corners=False)
    else:
        raise ConvertError("unknown straw man %s" % kind)
    new = new.permute(0, 2, 3, 1)
    if sam:
        return np.ascontiguousarray(new.numpy())
    dim = new.size(-1)
    flat = new.reshape(n * n, dim)
    return np.ascontiguousarray(torch.cat([cls, flat], dim=0).numpy())


# --------------------------------------------------------------------------
# config + metadata
# --------------------------------------------------------------------------

def load_checkpoint_config(checkpoint_dir: str) -> dict:
    """config.json + processor_config.json + the tensor index, as one dict."""
    cfg_path = os.path.join(checkpoint_dir, "config.json")
    if not os.path.isfile(cfg_path):
        raise ConvertError("no config.json in %s" % checkpoint_dir)
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    proc_path = os.path.join(checkpoint_dir, "processor_config.json")
    proc = {}
    if os.path.isfile(proc_path):
        with open(proc_path, "r", encoding="utf-8") as fh:
            proc = json.load(fh)
    lang = dict(cfg.get("language_config") or {})
    for k, v in (cfg.items()):
        lang.setdefault(k, v)
    cfg["lang"] = lang
    cfg["proc"] = proc
    vis = cfg.get("vision_config") or {}
    widths = vis.get("width") or {}
    cfg["clip_cfg"] = widths.get("clip-l-14-224") or {}
    cfg["sam_cfg"] = widths.get("sam_vit_b") or {}
    cfg["proj_cfg"] = cfg.get("projector_config") or {}
    refs = read_safetensors_index(checkpoint_dir)
    cfg["refs"] = refs
    # cross-check against the index json shipped with the checkpoint
    idx_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as fh:
            idx = json.load(fh)
        want = set(idx.get("weight_map") or {})
        have = set(refs)
        if want != have:
            raise ConvertError("safetensors header vs index.json mismatch: only-in-header=%r "
                               "only-in-index=%r" % (sorted(have - want)[:5], sorted(want - have)[:5]))
    return cfg


def _size_number(n: float) -> str:
    """gguf-py ``model_weight_count_rounded_notation`` (min_digits=2)."""
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n > div:
            scaled = n / div
            fix = max(2 - len(str(round(scaled)).lstrip("0")), 0)
            return "%.*f%s" % (fix, scaled, suf)
    return "%.2f" % n


def _size_label(total: int, shared: int, expert: int, expert_count: int) -> str:
    """gguf-py ``size_label``."""
    if expert_count > 0:
        return "%dx%s" % (expert_count, _size_number(abs(shared) + abs(expert)))
    return _size_number(abs(total))


def text_gguf_kv(cfg: dict) -> list:
    """The full KV list of the text GGUF (plan N3 contract)."""
    lang = cfg["lang"]
    kvs = [
        kv_str("general.architecture", TEXT_ARCH),
        kv_str("general.type", "model"),
        kv_str("general.name", MODEL_NAME),
        kv_str("general.author", "baidu"),
        kv_str("general.version", cfg.get("rev") or "unknown"),
        kv_str("general.url", SOURCE_URL),
        kv_str("general.source.url", SOURCE_URL),
        kv_str("general.source.huggingface.repository", SOURCE_REPO),
        kv_str("general.license", LICENSE),
        kv_arr("general.tags", TAGS, G_TYPE_STRING),
        kv_str("general.size_label", cfg.get("text_size_label") or _size_number(
            cfg.get("text_params") or 0)),
        kv_u32("general.file_type", cfg.get("text_file_type", FILE_TYPE_ALL_F32)),
        kv_u32("general.quantization_version", 2),
        # --- deepseek2-ocr.* (exactly the set observed in the ref GGUF) ---
        kv_u32("%s.block_count" % TEXT_ARCH, lang["num_hidden_layers"]),
        kv_u32("%s.context_length" % TEXT_ARCH, lang["max_position_embeddings"]),
        kv_u32("%s.embedding_length" % TEXT_ARCH, lang["hidden_size"]),
        kv_u32("%s.feed_forward_length" % TEXT_ARCH, lang["intermediate_size"]),
        kv_u32("%s.attention.head_count" % TEXT_ARCH, lang["num_attention_heads"]),
        kv_u32("%s.attention.head_count_kv" % TEXT_ARCH, lang["num_key_value_heads"]),
        kv_f32("%s.attention.layer_norm_rms_epsilon" % TEXT_ARCH,
               float(lang.get("rms_norm_eps", 1e-6))),
        # MHA (q_lora_rank / kv_lora_rank are null): no MLA, nothing rotated
        # from the rope table -> the working GGUF writes 0 and
        # llama_model_deepseek2ocr::get_rope_params overrides n_rot anyway.
        kv_u32("%s.rope.dimension_count" % TEXT_ARCH, int(lang.get("qk_rope_head_dim") or 0)),
        kv_u32("%s.expert_count" % TEXT_ARCH, lang["n_routed_experts"]),
        kv_u32("%s.expert_used_count" % TEXT_ARCH, lang["num_experts_per_tok"]),
        kv_u32("%s.expert_shared_count" % TEXT_ARCH, lang["n_shared_experts"]),
        kv_u32("%s.expert_group_count" % TEXT_ARCH, lang["n_group"]),
        kv_u32("%s.expert_group_used_count" % TEXT_ARCH, lang["topk_group"]),
        kv_u32("%s.expert_feed_forward_length" % TEXT_ARCH, lang["moe_intermediate_size"]),
        kv_u32("%s.leading_dense_block_count" % TEXT_ARCH, lang["first_k_dense_replace"]),
        kv_u32("%s.vocab_size" % TEXT_ARCH, lang["vocab_size"]),
    ]
    return kvs


def vision_gguf_kv(cfg: dict, image_size: int = VENDOR_IMAGE_SIZE) -> list:
    """The full KV list of the mmproj (the ``ref`` GGUF's set + the 3 preproc keys)."""
    clip = cfg["clip_cfg"]
    sam = cfg["sam_cfg"]
    proj = cfg["proj_cfg"]
    proc = cfg["proc"]
    mean = proc.get("image_mean", [0.5, 0.5, 0.5])
    std = proc.get("image_std", [0.5, 0.5, 0.5])
    n_embed_text = proj.get("n_embed") or cfg["lang"]["hidden_size"]
    kvs = [
        kv_str("general.architecture", CLIP_ARCH),
        kv_str("general.type", "mmproj"),
        kv_str("general.name", MODEL_NAME),
        kv_str("general.author", "baidu"),
        kv_str("general.version", cfg.get("rev") or "unknown"),
        kv_str("general.url", SOURCE_URL),
        kv_str("general.source.url", SOURCE_URL),
        kv_str("general.source.huggingface.repository", SOURCE_REPO),
        kv_str("general.license", LICENSE),
        kv_arr("general.tags", TAGS, G_TYPE_STRING),
        kv_str("general.size_label", cfg.get("vision_size_label") or "0M"),
        kv_u32("general.file_type", FILE_TYPE_MOSTLY_F16),
        kv_u32("general.quantization_version", 2),
        kv_bool("clip.has_vision_encoder", True),
        kv_u32("clip.vision.projection_dim", int(n_embed_text)),
        kv_u32("clip.vision.image_size", int(clip.get("image_size", 224))),
        kv_u32("clip.vision.patch_size", int(clip.get("patch_size", 14))),
        kv_u32("clip.vision.embedding_length", int(clip["width"])),
        # upstream conversion/deepseek.py: intermediate_size := heads * 4
        kv_u32("clip.vision.feed_forward_length", int(clip["heads"]) * 4),
        kv_u32("clip.vision.block_count", int(clip["layers"])),
        kv_u32("clip.vision.attention.head_count", int(clip["heads"])),
        kv_arr("clip.vision.image_mean", [float(x) for x in mean], G_TYPE_FLOAT32),
        kv_arr("clip.vision.image_std", [float(x) for x in std], G_TYPE_FLOAT32),
        kv_str("clip.projector_type", PROJECTOR_TYPE),
        # conversion/deepseek.py: hparams.get("layer_norm_eps", 1e-6)
        kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6),
        kv_bool("clip.use_gelu", True),
        kv_u32("clip.vision.projector.scale_factor", 1),
        kv_u32("clip.vision.window_size", 14),
        kv_u32("clip.vision.sam.block_count", int(sam["layers"])),
        kv_u32("clip.vision.sam.embedding_length", int(sam["width"])),
        kv_u32("clip.vision.sam.head_count", int(sam["heads"])),
        # --- the three keys our N1 patch is about (exact spellings from
        #     tools/mtmd/mtmd-impl.h:57-59; F12: b12604 never reads
        #     KEY_PREPROC_IMAGE_SIZE without the patch) ---
        kv_u32("clip.vision.preproc_image_size", image_size),
        kv_u32("clip.vision.preproc_min_tiles", 0),
        kv_u32("clip.vision.preproc_max_tiles", 0),
    ]
    return kvs


# --------------------------------------------------------------------------
# tokenizer (stdlib + numpy; reproduces upstream's _set_vocab_gpt2 output)
# --------------------------------------------------------------------------

def _bytes_to_unicode() -> dict:
    """The standard GPT-2 byte -> unicode mapping (openai/gpt-2 encoder.py)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) \
        + list(range(ord("\xae"), ord("\xff") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _bpe_walk(word: str, ranks: dict, cache: dict, max_len: int) -> list:
    """Minimal but faithful BPE merge loop over the same vocab/merges as HF."""
    if word in cache:
        return cache[word]
    sym = list(word)
    while True:
        best_rank, pair = None, None
        for i in range(len(sym) - 1):
            bigram = (sym[i], sym[i + 1])
            if len(bigram[0]) + len(bigram[1]) > max_len:
                continue
            r = ranks.get(bigram)
            if r is not None and (best_rank is None or r < best_rank):
                pair, best_rank = bigram, r
        if pair is None:
            break
        first = pair[0]
        merged = pair[0] + pair[1]
        new, i = [], 0
        while i < len(sym):
            if i < len(sym) - 1 and sym[i] == pair[0] and sym[i + 1] == pair[1]:
                new.append(merged)
                i += 2
            else:
                new.append(sym[i])
                i += 1
        sym = new
        if len(sym) == 1:
            break
    cache[word] = sym
    return sym


def compute_byte_scores(vocab: dict, merges: list) -> list:
    """llama.cpp's historic ``byte_scores``: for every byte 0..255, the BPE
    score of the token that the byte encoder maps it to (None if the byte does
    not encode to a single token, i.e. byte fallback would be lossy).

    Implemented with our own BPE over the same vocab/merges (no transformers,
    no HF fast tokenizer).
    """
    encoder = _bytes_to_unicode()
    ranks = {(a, b): i for i, m in enumerate(merges) for a, b in [tuple(m.split(" ")[:2])]}
    cache: dict = {}
    max_len = max((len(k) for k in ranks), default=0)
    out: list[Any] = []
    for b in range(256):
        piece = encoder[b]
        pieces = _bpe_walk(piece, ranks, cache, max_len)
        if len(pieces) != 1 or pieces[0] not in vocab:
            out.append(None)
        else:
            out.append(-float(vocab[pieces[0]]) or -1e-9)
    return out


def build_tokenizer_arrays(checkpoint_dir: str, vocab_size: int) -> dict:
    """tokens / token_type / merges / scores / byte_scores + special ids.

    Replicates ``conversion/base.py::get_vocab_base`` + ``_set_vocab_gpt2`` from
    ``tokenizer.json`` / ``tokenizer_config.json`` / ``special_tokens_map.json``
    with stdlib only, and was verified element-for-element against the
    ``ref`` (markldn) GGUF: 129280 tokens, 129280 token_types, 124292 merges,
    0 differences.
    """
    tj_path = os.path.join(checkpoint_dir, "tokenizer.json")
    if not os.path.isfile(tj_path):
        raise ConvertError("tokenizer.json not found in %s" % checkpoint_dir)
    with open(tj_path, "r", encoding="utf-8") as fh:
        tj = json.load(fh)
    tcfg: dict = {}
    tcfg_path = os.path.join(checkpoint_dir, "tokenizer_config.json")
    if os.path.isfile(tcfg_path):
        with open(tcfg_path, "r", encoding="utf-8") as fh:
            tcfg = json.load(fh)
    model = tj["model"]
    if model.get("type") != "BPE":
        raise ConvertError("tokenizer.json model.type is %r, expected BPE" % model.get("type"))
    vocab: dict = model["vocab"]
    merges: list = ["%s %s" % (a, b) for a, b in model["merges"]]
    added = {int(a["id"]): a for a in tj.get("added_tokens") or []}
    # tokenizer_config.added_tokens_decoder carries the same 'special' flags;
    # prefer it when present (that is what transformers exposes to upstream)
    for k, v in (tcfg.get("added_tokens_decoder") or {}).items():
        kid = int(k)
        if kid not in added:
            added[kid] = {"content": v.get("content"), "special": bool(v.get("special", False))}
    rev = {}
    for tok, idx in vocab.items():
        rev.setdefault(int(idx), tok)

    def looks_special(tok: str) -> bool:
        return (tok in ("<pad>", "<mask>", "<2mass>", "[@BOS@]")
                or (tok.startswith("<|") and tok.endswith("|>"))
                or (tok.startswith("<｜") and tok.endswith("｜>"))
                or (tok.startswith("<unused") and tok.endswith(">")))

    tokens: list[str] = []
    token_types: list[int] = []
    scores: list[float] = []
    for i in range(vocab_size):
        if i in added:
            tok = added[i]["content"]
            if added[i]["special"] or looks_special(tok):
                token_types.append(TOKEN_TYPE_CONTROL)
            else:
                # upstream pre-normalises user-defined tokens: U+2581 -> space
                tok = tok.replace("\u2581", " ")
                token_types.append(TOKEN_TYPE_USER_DEFINED)
            tokens.append(tok)
            scores.append(0.0)
        elif i in rev:
            tokens.append(rev[i])
            token_types.append(TOKEN_TYPE_NORMAL)
            scores.append(-float(i))
        else:
            tokens.append("[PAD%d]" % i)
            token_types.append(TOKEN_TYPE_UNUSED)
            scores.append(0.0)

    def find_id(name: str, default: int = -1) -> int:
        val = tcfg.get(name) or tj.get(name)
        if val is None:
            st = os.path.join(checkpoint_dir, "special_tokens_map.json")
            if os.path.isfile(st):
                with open(st, "r", encoding="utf-8") as fh:
                    val = json.load(fh).get(name)
                if isinstance(val, dict):
                    val = val.get("content")
        if not isinstance(val, str):
            return default
        for k, v in added.items():
            if v["content"] == val:
                return k
        return vocab.get(val, default)

    bos = find_id("bos_token", 0)
    eos = find_id("eos_token", 1)
    pad = find_id("pad_token", 2)
    unk = find_id("unk_token", -1)
    byte_scores = compute_byte_scores(vocab, merges)
    return {
        "tokens": tokens,
        "token_type": token_types,
        "scores": scores,
        "merges": merges,
        "byte_scores": byte_scores,
        "bos": bos,
        "eos": eos,
        "pad": pad,
        "unk": unk,
        "add_bos_token": bool(tcfg.get("add_bos_token", True)),
        "add_eos_token": bool(tcfg.get("add_eos_token", False)),
        "add_sep_token": False,
        "vocab": vocab,
    }


def add_tokenizer_kv(kvs: list, tok: dict, template: str) -> None:
    """Append the ``tokenizer.*`` keys (the key names are the ones llama.cpp
    b12604 actually reads - see src/llama-arch.cpp:471-508)."""
    kvs.append(kv_str("tokenizer.chat_template", template))
    kvs.append(kv_str("tokenizer.ggml.model", TOKENIZER_MODEL))
    kvs.append(kv_str("tokenizer.ggml.pre", TOKENIZER_PRE))
    kvs.append(kv_arr("tokenizer.ggml.tokens", tok["tokens"], G_TYPE_STRING))
    kvs.append(kv_arr("tokenizer.ggml.scores", [float(x) for x in tok["scores"]], G_TYPE_FLOAT32))
    kvs.append(kv_arr("tokenizer.ggml.token_type", [int(x) for x in tok["token_type"]], G_TYPE_INT32))
    kvs.append(kv_arr("tokenizer.ggml.merges", tok["merges"], G_TYPE_STRING))
    kvs.append(kv_u32("tokenizer.ggml.bos_token_id", tok["bos"]))
    kvs.append(kv_u32("tokenizer.ggml.eos_token_id", tok["eos"]))
    kvs.append(kv_u32("tokenizer.ggml.padding_token_id", tok["pad"]))
    kvs.append(kv_bool("tokenizer.ggml.add_bos_token", tok["add_bos_token"]))
    kvs.append(kv_bool("tokenizer.ggml.add_eos_token", tok["add_eos_token"]))
    kvs.append(kv_bool("tokenizer.ggml.add_sep_token", tok["add_sep_token"]))


# --------------------------------------------------------------------------
# tensor maps
# --------------------------------------------------------------------------

def _mm_dtype(hf_name: str, gguf_name: str, n_dims: int) -> int:
    """Per-tensor ggml type for the mmproj.

    Mirrors ``conversion/deepseek.py::tensor_force_quant`` + the
    ``MmprojModel``/``ModelBase`` defaults, and reproduces the dtype of EVERY
    tensor of the ``ref`` mmproj (checked in --dry-run / --check).
    """
    for nq in (".embeddings.", "pos_embed", ".rel_pos_h", ".rel_pos_w", ".neck.", ".net_"):
        if nq in hf_name:
            return GGML_F32
    if ".patch_embd.weight" in gguf_name:
        return GGML_F16
    if n_dims <= 1:
        return GGML_F32
    return GGML_F16


def _spec(refs: dict, hf_name: str, gguf_name: str, dtype: int,
           transform: Callable[[Any], Any] | None = None) -> TensorSpec:
    ref = refs.get(hf_name)
    if ref is None:
        raise ConvertError("checkpoint tensor %r (for %s) is missing" % (hf_name, gguf_name))
    shape = ref.shape
    if transform is not None:
        shape = transform(shape)

    def prod(_ref=ref, _tf=transform) -> Any:
        arr = load_tensor(_ref)
        return arr if _tf is None else _tf(arr)

    return TensorSpec(gguf_name, tuple(int(x) for x in shape), dtype, prod)


def build_text_tensors(cfg: dict) -> list:
    """DeepSeek-V2 MoE GGUF names, derived from the ref GGUF's tensor list."""
    refs: dict = cfg["refs"]
    lang = cfg["lang"]
    n_layer = int(lang["num_hidden_layers"])
    n_expert = int(lang["n_routed_experts"])
    dense = int(lang["first_k_dense_replace"])
    vocab = int(lang["vocab_size"])
    specs: list[TensorSpec] = []
    specs.append(_spec(refs, "model.embed_tokens.weight", "token_embd.weight", GGML_F32))
    if "lm_head.weight" in refs:
        specs.append(_spec(refs, "lm_head.weight", "output.weight", GGML_F32))
    specs.append(_spec(refs, "model.norm.weight", "output_norm.weight", GGML_F32))
    for i in range(n_layer):
        p = "model.layers.%d." % i
        g = "blk.%d." % i
        specs.append(_spec(refs, p + "input_layernorm.weight", g + "attn_norm.weight", GGML_F32))
        specs.append(_spec(refs, p + "post_attention_layernorm.weight", g + "ffn_norm.weight",
                           GGML_F32))
        specs.append(_spec(refs, p + "self_attn.q_proj.weight", g + "attn_q.weight", GGML_F32))
        specs.append(_spec(refs, p + "self_attn.k_proj.weight", g + "attn_k.weight", GGML_F32))
        specs.append(_spec(refs, p + "self_attn.v_proj.weight", g + "attn_v.weight", GGML_F32))
        specs.append(_spec(refs, p + "self_attn.o_proj.weight", g + "attn_output.weight", GGML_F32))
        if i < dense:
            specs.append(_spec(refs, p + "mlp.gate_proj.weight", g + "ffn_gate.weight", GGML_F32))
            specs.append(_spec(refs, p + "mlp.up_proj.weight", g + "ffn_up.weight", GGML_F32))
            specs.append(_spec(refs, p + "mlp.down_proj.weight", g + "ffn_down.weight", GGML_F32))
            continue
        specs.append(_spec(refs, p + "mlp.gate.weight", g + "ffn_gate_inp.weight", GGML_F32))
        for proj, tgt in (("gate_proj", "ffn_gate_exps"), ("up_proj", "ffn_up_exps"),
                          ("down_proj", "ffn_down_exps")):
            names = ["%smlp.experts.%d.%s.weight" % (p, k, proj) for k in range(n_expert)]
            missing = [x for x in names if x not in refs]
            if missing:
                raise ConvertError("missing expert tensors: %r" % missing[:3])
            first = refs[names[0]]

            def stacked(_names=names) -> Iterator[Any]:
                for nm in _names:
                    yield load_tensor(refs[nm])

            # stacked torch shape = (n_expert, *hf_shape) -> GGML ne = reversed
            specs.append(TensorSpec(g + tgt + ".weight",
                                    tuple([n_expert] + list(first.shape)), GGML_F32, stacked))
        for proj, tgt in (("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"),
                          ("down_proj", "ffn_down_shexp")):
            specs.append(_spec(refs, p + "mlp.shared_experts.%s.weight" % proj, g + tgt + ".weight",
                               GGML_F32))
    return specs


def build_vision_tensors(cfg: dict, image_size: int = VENDOR_IMAGE_SIZE) -> list:
    refs: dict = cfg["refs"]
    sam_grid, clip_grid = grids_for(image_size)
    specs: list[TensorSpec] = []

    def add(hf: str, gg: str, dtype: int | None = None, transform=None) -> None:
        d = dtype if dtype is not None else _mm_dtype(hf, gg, len(refs[hf].shape) if hf in refs else 0)
        specs.append(_spec(refs, hf, gg, d, transform))

    # --- projector / fusion -------------------------------------------------
    add("model.image_newline", "v.image_newline")
    add("model.view_seperator", "v.view_seperator")
    add("model.projector.layers.weight", "mm.model.fc.weight")
    add("model.projector.layers.bias", "mm.model.fc.bias")

    # --- SAM-ViT-B ----------------------------------------------------------
    sam = cfg["sam_cfg"]
    n_layer = int(sam["layers"])
    add("model.sam_model.patch_embed.proj.weight", "v.sam.patch_embd.weight")
    add("model.sam_model.patch_embed.proj.bias", "v.sam.patch_embd.bias")
    pos_ref = refs["model.sam_model.pos_embed"]

    def sam_baked(_ref=pos_ref, _n=sam_grid) -> Any:
        return interp_sam_pos_emb(load_tensor(_ref), _n)

    specs.append(TensorSpec("v.sam.pos_embd.weight", (1, sam_grid, sam_grid, int(sam["width"])),
                            GGML_F32, sam_baked))
    for il in range(n_layer):
        p = "model.sam_model.blocks.%d." % il
        g = "v.sam.blk.%d." % il
        add(p + "norm1.weight", g + "pre_ln.weight")
        add(p + "norm1.bias", g + "pre_ln.bias")
        add(p + "norm2.weight", g + "post_ln.weight")
        add(p + "norm2.bias", g + "post_ln.bias")
        add(p + "attn.qkv.weight", g + "attn.qkv.weight")
        add(p + "attn.qkv.bias", g + "attn.qkv.bias")
        add(p + "attn.proj.weight", g + "attn.out.weight")
        add(p + "attn.proj.bias", g + "attn.out.bias")
        add(p + "attn.rel_pos_h", g + "attn.pos_h.weight")
        add(p + "attn.rel_pos_w", g + "attn.pos_w.weight")
        add(p + "mlp.lin1.weight", g + "mlp.lin1.weight")
        add(p + "mlp.lin1.bias", g + "mlp.lin1.bias")
        add(p + "mlp.lin2.weight", g + "mlp.lin2.weight")
        add(p + "mlp.lin2.bias", g + "mlp.lin2.bias")
    for k in range(4):
        for suf in ("weight", "bias"):
            nm = "model.sam_model.neck.%d.%s" % (k, suf)
            if nm in refs:
                add(nm, "v.sam.neck.%d.%s" % (k, suf))
    for k in (2, 3):
        add("model.sam_model.net_%d.weight" % k, "v.sam.net_%d.weight" % k)

    # --- CLIP-L-14-224 ------------------------------------------------------
    clip = cfg["clip_cfg"]
    add("model.vision_model.embeddings.class_embedding", "v.class_embd")
    add("model.vision_model.embeddings.patch_embedding.weight", "v.patch_embd.weight")
    pos_clip = refs["model.vision_model.embeddings.position_embedding.weight"]

    def clip_baked(_ref=pos_clip, _n=clip_grid) -> Any:
        return interp_clip_pos(load_tensor(_ref), _n)

    specs.append(TensorSpec("v.position_embd.weight",
                            (clip_grid * clip_grid + 1, int(clip["width"])), GGML_F32, clip_baked))
    add("model.vision_model.pre_layrnorm.weight", "v.pre_ln.weight")
    add("model.vision_model.pre_layrnorm.bias", "v.pre_ln.bias")
    for il in range(int(clip["layers"])):
        p = "model.vision_model.transformer.layers.%d." % il
        g = "v.blk.%d." % il
        add(p + "layer_norm1.weight", g + "ln1.weight")
        add(p + "layer_norm1.bias", g + "ln1.bias")
        add(p + "layer_norm2.weight", g + "ln2.weight")
        add(p + "layer_norm2.bias", g + "ln2.bias")
        add(p + "self_attn.qkv_proj.weight", g + "attn_qkv.weight")
        add(p + "self_attn.qkv_proj.bias", g + "attn_qkv.bias")
        add(p + "self_attn.out_proj.weight", g + "attn_out.weight")
        add(p + "self_attn.out_proj.bias", g + "attn_out.bias")
        add(p + "mlp.fc1.weight", g + "ffn_up.weight")
        add(p + "mlp.fc1.bias", g + "ffn_up.bias")
        add(p + "mlp.fc2.weight", g + "ffn_down.weight")
        add(p + "mlp.fc2.bias", g + "ffn_down.bias")
    return specs


def count_params(specs: Sequence[TensorSpec]) -> tuple:
    """(total, shared, expert, expert_count) following gguf_writer's rule."""
    total = shared = expert = 0
    expert_sum, n_expert_tensors = 0, 0
    for s in specs:
        n = s.n_elements
        total += n
        if "_exps." in s.name and len(s.shape) >= 3:
            n_expert = s.shape[0]
            expert += n // n_expert
            expert_sum += n_expert
            n_expert_tensors += 1
        else:
            shared += n
    expert_count = (expert_sum // n_expert_tensors) if n_expert_tensors else 0
    return total, shared, expert, expert_count


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------

@dataclass
class Diff:
    """One contract / parity / numeric violation."""
    kind: str
    key: str
    detail: str

    def __str__(self) -> str:
        return "[%s] %s: %s" % (self.kind, self.key, self.detail)


#: keys (and expected values) the shipped artefacts MUST carry
TEXT_KV_CONTRACT = {
    "general.architecture": TEXT_ARCH,
    "general.name": MODEL_NAME,
    "general.license": LICENSE,
    "general.type": "model",
    "tokenizer.ggml.model": TOKENIZER_MODEL,
    "tokenizer.ggml.pre": TOKENIZER_PRE,
    "tokenizer.ggml.bos_token_id": 0,
    "tokenizer.ggml.eos_token_id": 1,
    "tokenizer.ggml.padding_token_id": 2,
    "tokenizer.ggml.add_bos_token": True,
    "deepseek2-ocr.block_count": 12,
    "deepseek2-ocr.context_length": 32768,
    "deepseek2-ocr.embedding_length": 1280,
    "deepseek2-ocr.feed_forward_length": 6848,
    "deepseek2-ocr.attention.head_count": 10,
    "deepseek2-ocr.attention.head_count_kv": 10,
    "deepseek2-ocr.rope.dimension_count": 0,
    "deepseek2-ocr.expert_count": 64,
    "deepseek2-ocr.expert_used_count": 6,
    "deepseek2-ocr.expert_shared_count": 2,
    "deepseek2-ocr.expert_group_count": 1,
    "deepseek2-ocr.expert_group_used_count": 1,
    "deepseek2-ocr.expert_feed_forward_length": 896,
    "deepseek2-ocr.leading_dense_block_count": 1,
    "deepseek2-ocr.vocab_size": 129280,
}

TEXT_KV_REQUIRED = [
    "tokenizer.chat_template",
    "general.file_type",
    "general.quantization_version",
    "general.size_label",
    "deepseek2-ocr.attention.layer_norm_rms_epsilon",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.scores",
]

VISION_KV_CONTRACT = {
    "general.architecture": CLIP_ARCH,
    "general.type": "mmproj",
    "general.name": MODEL_NAME,
    "clip.has_vision_encoder": True,
    "clip.projector_type": PROJECTOR_TYPE,
    "clip.vision.projection_dim": 1280,
    "clip.vision.image_size": 224,
    "clip.vision.patch_size": 14,
    "clip.vision.embedding_length": 1024,
    "clip.vision.block_count": 24,
    "clip.vision.attention.head_count": 16,
    "clip.vision.sam.block_count": 12,
    "clip.vision.sam.embedding_length": 768,
    "clip.vision.sam.head_count": 12,
    # the F11/F12/F18 provenance triple - wrong values here == silent 1024 px
    "clip.vision.preproc_image_size": VENDOR_IMAGE_SIZE,
    "clip.vision.preproc_min_tiles": 0,
    "clip.vision.preproc_max_tiles": 0,
}

VISION_KV_REQUIRED = [
    "clip.vision.image_mean",
    "clip.vision.image_std",
    "clip.vision.attention.layer_norm_epsilon",
    "clip.use_gelu",
    "clip.vision.projector.scale_factor",
    "clip.vision.window_size",
    "general.file_type",
    "general.quantization_version",
]


def assert_contract(model: str | None, mmproj: str | GGUFMeta | None,
                    template: str | None = None,
                    image_size: int = VENDOR_IMAGE_SIZE) -> None:
    """Fail CLOSED, naming every wrong/missing key (plan N3 acceptance).

    This is the gate that catches F12 (a GGUF that cannot express the 2048 px
    global view) and F18 (an artefact with no ``preproc_*`` keys at all).
    Either file may be given as a path or as an already-read ``GGUFMeta``;
    pass ``None`` to skip that side.
    """
    diffs: list[Diff] = []
    metas = []
    for path in (model, mmproj):
        if path is None:
            continue
        metas.append(path if isinstance(path, GGUFMeta) else read_gguf_meta(path))
    for meta in metas:
        is_text = meta.get("general.architecture") == TEXT_ARCH
        contract = dict(TEXT_KV_CONTRACT) if is_text else dict(VISION_KV_CONTRACT)
        if not is_text:
            # the preproc triple describes the VIEW that was baked, which is
            # --image-size, not necessarily the shipped VENDOR_IMAGE_SIZE
            contract["clip.vision.preproc_image_size"] = int(image_size)
        required = TEXT_KV_REQUIRED if is_text else VISION_KV_REQUIRED
        base = os.path.basename(meta.path)
        for key, want in sorted(contract.items()):
            got = meta.get(key, "<MISSING>")
            if isinstance(want, bool):
                ok = (got != "<MISSING>") and (bool(got) == want)
            else:
                ok = got == want
            if not ok:
                diffs.append(Diff("contract", "%s :: %s" % (base, key),
                                  "expected %r, got %r" % (want, got)))
        for key in required:
            if key not in meta.kv:
                diffs.append(Diff("contract", "%s :: %s" % (base, key), "key is missing"))
        if is_text:
            if template is not None:
                got = meta.get("tokenizer.chat_template")
                if got != template:
                    diffs.append(Diff("contract", "%s :: tokenizer.chat_template" % base,
                                      "does not match the --template that was requested"))
        else:
            for name, want in pos_table_shapes_for(image_size).items():
                info = meta.tensor(name)
                if info is None:
                    diffs.append(Diff("contract", "%s :: %s" % (base, name), "tensor is missing"))
                    continue
                if tuple(info.shape) != tuple(want):
                    diffs.append(Diff("contract", "%s :: %s" % (base, name),
                                      "expected ne %r (2048 px single view, F19), got %r"
                                      % (want, info.shape)))
            tiles = meta.get("clip.vision.preproc_max_tiles")
            if tiles not in (0, None):
                pass  # already reported by the contract table above
    if diffs:
        raise AssertionError("assert_contract FAILED (%d):\n  %s"
                             % (len(diffs), "\n  ".join(str(d) for d in diffs)))
    print("assert_contract: OK (%s)" % ", ".join(os.path.basename(m.path) for m in metas))


def assert_tensor_parity(ours: str | GGUFMeta, ref: str | GGUFMeta) -> list:
    """Name+shape diff list against a reference GGUF ([] == identical map)."""
    a = ours if isinstance(ours, GGUFMeta) else read_gguf_meta(ours)
    b = ref if isinstance(ref, GGUFMeta) else read_gguf_meta(ref)
    da = {t.name: tuple(int(x) for x in t.shape) for t in a.tensors}
    db = {t.name: tuple(int(x) for x in t.shape) for t in b.tensors}
    diffs: list[Diff] = []
    for name in sorted(set(db) - set(da)):
        diffs.append(Diff("missing", name, "in ref, not in ours (ne=%r)" % (db[name],)))
    for name in sorted(set(da) - set(db)):
        diffs.append(Diff("extra", name, "in ours, not in ref (ne=%r)" % (da[name],)))
    for name in sorted(set(da) & set(db)):
        if da[name] != db[name]:
            diffs.append(Diff("shape", name, "ours %r vs ref %r" % (da[name], db[name])))
    return diffs


def assert_dtype_parity(ours: str | GGUFMeta, ref: str | GGUFMeta) -> list:
    """ggml dtype (f32/f16) diff list - proves the per-tensor dtype rule used by
    the mmproj is the same one upstream's ``tensor_force_quant`` produces."""
    a = ours if isinstance(ours, GGUFMeta) else read_gguf_meta(ours)
    b = ref if isinstance(ref, GGUFMeta) else read_gguf_meta(ref)
    da = {t.name: t.dtype for t in a.tensors}
    db = {t.name: t.dtype for t in b.tensors}
    diffs: list[Diff] = []
    for name in sorted(set(da) & set(db)):
        if da[name] != db[name]:
            diffs.append(Diff("dtype", name, "ours %s vs ref %s"
                              % (_GGML_TYPE_NAME.get(da[name], da[name]),
                                 _GGML_TYPE_NAME.get(db[name], db[name]))))
    return diffs


def _dtype_eps(dtype: int) -> float:
    return {GGML_F32: 2.0 ** -23, GGML_F16: 2.0 ** -11, 30: 2.0 ** -8}.get(dtype, 2.0 ** -8)


def compare_pos_tables(ours: str | GGUFMeta, oracle: str | GGUFMeta, *,
                       tol: float = 2.0 ** -11, checkpoint: str | None = None,
                       straw_men: bool = True, quiet: bool = False,
                       image_size: int = VENDOR_IMAGE_SIZE) -> list:
    """Compare our baked 2048 position tables with the independent
    implementation (the ``oracle`` channel), element-wise.

    The plan's ``tol=2**-11`` is the F16 rounding step and is the WRONG yardstick
    here: the oracle stores these two tables as F32 (its other tensors are
    BF16 = ~2**-8), so the honest criterion is

      * pass if p95 relative error <= max(tol, dtype_eps(oracle)) and, when the
        oracle is F32, if the tables are bit-identical (they are: max abs
        error 0.0), AND
      * our error must be strictly smaller than BOTH straw-men (bicubic without
        antialias, bilinear) - which is what proves the oracle used the
        vendor's ``antialias=True`` call and not some other resize.

    Returns the list of failing tables as ``Diff``s (empty == PASS).
    """
    import numpy as np
    a = ours if isinstance(ours, GGUFMeta) else read_gguf_meta(ours)
    b = oracle if isinstance(oracle, GGUFMeta) else read_gguf_meta(oracle)
    refs = read_safetensors_index(checkpoint) if checkpoint else None
    want_shapes = pos_table_shapes_for(image_size)
    sam_grid, clip_grid = grids_for(image_size)
    rows = []
    fails: list[Diff] = []

    def flat(meta: GGUFMeta, name: str) -> tuple:
        info = meta.tensor(name)
        if info is None:
            raise ConvertError("%s has no %s" % (os.path.basename(meta.path), name))
        data = read_gguf_tensor(meta, name)
        return data, info

    def stats(label: str, ours_f: Any, them: Any) -> dict:
        d = np.abs(ours_f - them)
        rel = d / np.maximum(np.abs(them), 1e-12)
        return {
            "method": label, "n": int(d.size),
            "abs_mean": float(d.mean()), "abs_med": float(np.median(d)),
            "abs_p95": float(np.percentile(d, 95)), "abs_max": float(d.max()),
            "rel_mean": float(rel.mean()), "rel_med": float(np.median(rel)),
            "rel_p95": float(np.percentile(rel, 95)), "rel_max": float(rel.max()),
        }

    plan = [
        ("v.sam.pos_embd.weight", "model.sam_model.pos_embed", "sam"),
        ("v.position_embd.weight", "model.vision_model.embeddings.position_embedding.weight", "clip"),
    ]
    for name, hf_name, kind in plan:
        want = want_shapes[name]
        info_a = a.tensor(name)
        if info_a is None or tuple(info_a.shape) != tuple(want):
            fails.append(Diff("pos_table", name, "ours ne=%r, expected %r"
                              % (None if info_a is None else info_a.shape, want)))
            continue
        ours_f, ia = flat(a, name)
        if b.tensor(name) is None:
            fails.append(Diff("pos_table", name, "absent from the oracle file"))
            continue
        oracle_f, ib = flat(b, name)
        if ours_f.shape != oracle_f.shape:
            fails.append(Diff("pos_table", name, "element count %d vs oracle %d"
                              % (ours_f.shape[0], oracle_f.shape[0])))
            continue
        eps = _dtype_eps(ib.dtype)
        table = [stats("OURS: bicubic antialias=True align_corners=False (vendor)",
                       ours_f, oracle_f)]
        if straw_men and refs is not None and hf_name in refs:
            src = load_tensor(refs[hf_name])
            n = sam_grid if kind == "sam" else clip_grid
            for label, how in (("straw A: bicubic, antialias=False", "bicubic_no_antialias"),
                               ("straw B: bilinear, antialias=True", "bilinear")):
                alt = _interp_alt(src, n, how, sam=(kind == "sam"))
                alt_f = np.ascontiguousarray(alt).reshape(-1)
                if alt_f.shape == oracle_f.shape:
                    table.append(stats(label, alt_f, oracle_f))
        rows.append((name, table, ib.dtype, eps))
        ours_row = table[0]
        # criterion 1: within the yardstick the plan asked for (or the oracle's
        # own rounding step, whichever is looser)
        if ours_row["rel_p95"] > max(tol, eps):
            fails.append(Diff("pos_table", name, "p95 relative error %.3e exceeds threshold %.3e"
                              % (ours_row["rel_p95"], max(tol, eps))))
        # criterion 2: the oracle stores these two tables in F32 -> demand bits
        if ib.dtype == GGML_F32 and ours_row["abs_max"] != 0.0:
            fails.append(Diff("pos_table", name,
                              "oracle stores F32 and our table is NOT bit-identical "
                              "(max abs error %.3e)" % ours_row["abs_max"]))
        # criterion 3: strictly better than every straw man == method attribution
        for other in table[1:]:
            if ours_row["rel_p95"] >= other["rel_p95"]:
                fails.append(Diff("pos_table", name,
                                  "not better than %s (p95 rel %.3e vs %.3e)"
                                  % (other["method"], ours_row["rel_p95"], other["rel_p95"])))

    if not quiet:
        for name, table, odtype, eps in rows:
            print("\n%s  (oracle dtype=%s, rounding step=%.3e, plan tol=%.3e)"
                  % (name, _GGML_TYPE_NAME.get(odtype, odtype), eps, tol))
            print("  %57s %9s | %9s %9s %9s %9s | %9s %9s %9s %9s"
                  % ("method vs oracle", "n", "abs:mean", "abs:med", "abs:p95", "abs:max",
                     "rel:mean", "rel:med", "rel:p95", "rel:max"))
            for r in table:
                print("  %57s %9d | %.2e %.2e %.2e %.2e | %.2e %.2e %.2e %.2e"
                      % (r["method"], r["n"], r["abs_mean"], r["abs_med"], r["abs_p95"],
                         r["abs_max"], r["rel_mean"], r["rel_med"], r["rel_p95"], r["rel_max"]))

    verdict = "PASS" if not fails else "FAIL"
    print("compare_pos_tables: %s (%d failing table(s))" % (verdict, len(fails)))
    return fails


def compare_tokenizer_arrays(ours: str | GGUFMeta, ref: str | GGUFMeta) -> list:
    """Element-for-element comparison of the tokenizer arrays vs the ref GGUF."""
    a = ours if isinstance(ours, GGUFMeta) else read_gguf_meta(ours)
    b = ref if isinstance(ref, GGUFMeta) else read_gguf_meta(ref)
    diffs: list[Diff] = []
    for key in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges",
                "tokenizer.ggml.scores", "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id",
                "tokenizer.ggml.add_bos_token", "tokenizer.ggml.model", "tokenizer.ggml.pre"):
        if key not in b.kv:
            print("tokenizer %-34s : ref GGUF does not carry this key (skipped)" % key)
            continue
        if key not in a.kv:
            diffs.append(Diff("tokenizer", key, "missing from ours but present in ref"))
            continue
        va, vb = a.kv[key].value, b.kv[key].value
        if isinstance(va, list):
            if len(va) != len(vb):
                diffs.append(Diff("tokenizer", key, "length %d vs ref %d" % (len(va), len(vb))))
                continue
            bad = [i for i in range(len(va)) if va[i] != vb[i]]
            if bad:
                diffs.append(Diff("tokenizer", key,
                                  "%d/%d elements differ, first at %d: %r vs %r"
                                  % (len(bad), len(va), bad[0], va[bad[0]], vb[bad[0]])))
            else:
                print("tokenizer %-34s : %d elements IDENTICAL to ref" % (key, len(va)))
        else:
            if va != vb:
                diffs.append(Diff("tokenizer", key, "ours %r vs ref %r" % (va, vb)))
            else:
                print("tokenizer %-34s : %r == ref" % (key, va))
    return diffs


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def _print_kv(kvs: Sequence[KV]) -> None:
    for item in kvs:
        val = item.value
        if item.vtype == G_TYPE_ARRAY:
            val = "[%s x%d] %r%s" % (_G_TYPE_NAME.get(item.elem_type, item.elem_type), len(val),
                                     val[:2], " ..." if len(val) > 2 else "")
        elif isinstance(val, str) and len(val) > 60:
            val = val[:57] + "..."
        print("  %-52s %-5s %s" % (item.key, _G_TYPE_NAME.get(item.vtype, item.vtype), val))


def _print_tensors(specs: Sequence[TensorSpec]) -> None:
    for s in specs:
        print("  %-40s ne=%-22s %s %10d B"
              % (s.name, "x".join(str(d) for d in s.ne), _GGML_TYPE_NAME[s.dtype], s.nbytes))


def prepare(cfg: dict, rev: str | None, image_size: int = VENDOR_IMAGE_SIZE) -> dict:
    cfg = dict(cfg)
    cfg["rev"] = rev or "unknown"
    text_specs = build_text_tensors(cfg)
    vision_specs = build_vision_tensors(cfg, image_size)
    total, shared, expert, n_expert = count_params(text_specs)
    cfg["text_size_label"] = _size_label(total, shared, expert, n_expert)
    cfg["text_params"] = total
    vtotal = sum(s.n_elements for s in vision_specs)
    cfg["vision_size_label"] = _size_number(vtotal)
    return {"text_specs": text_specs, "vision_specs": vision_specs, "cfg": cfg,
            "text_params": total, "vision_params": vtotal}


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="convert_unlimited_svg.py",
        description="Convert baidu/Unlimited-SVG to a deepseek2-ocr text GGUF + a "
                    "2048 px single-view mmproj (plan item N3).")
    ap.add_argument("--checkpoint", required=True, help="directory of the HF checkpoint")
    ap.add_argument("--rev", default=None, help="40-hex checkpoint revision (recorded as metadata)")
    ap.add_argument("--out-dir", default=None, help="where the GGUFs are written")
    ap.add_argument("--template", choices=sorted(CHAT_TEMPLATES), default="passthrough",
                    help="chat_template to write (V_A vs V_A2 of the bake-off). "
                         "Default 'passthrough' (unchanged behaviour for a caller "
                         "that does not ask); the SHIPPED artefact set is built "
                         "with '%s' by scripts/build_unlimited_svg_gguf.sh."
                         % SHIPPED_TEMPLATE)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the full KV list and the tensor name/shape list, write nothing")
    ap.add_argument("--components", choices=("text", "vision", "both"), default="both")
    ap.add_argument("--text-out", default=DEFAULT_TEXT_OUT)
    ap.add_argument("--mmproj-out", default=DEFAULT_MMPROJ_OUT)
    ap.add_argument("--ref-text", default=None, help="reference text GGUF (parity check)")
    ap.add_argument("--ref-mmproj", default=None, help="reference mmproj (parity check)")
    ap.add_argument("--oracle-mmproj", default=None, help="oracle mmproj (position tables)")
    ap.add_argument("--check-only", action="store_true",
                    help="do not convert; run the checks on what is already in --out-dir")
    ap.add_argument("--alignment", type=int, default=32)
    ap.add_argument("--image-size", type=int, default=VENDOR_IMAGE_SIZE,
                    help="single-view size V baked into the mmproj: written as "
                         "clip.vision.preproc_image_size AND used as the "
                         "position-table interpolation target grid "
                         "(V/16 sam, V/64 clip per side). Must be a multiple of "
                         "64. Default %d == the shipped vendor recipe; at the "
                         "checkpoint-native 1024 the tables are the "
                         "un-interpolated natives." % VENDOR_IMAGE_SIZE)
    args = ap.parse_args(argv)

    if args.image_size % 64 != 0 or args.image_size <= 0:
        ap.error("--image-size must be a positive multiple of 64, got %d" % args.image_size)

    if args.rev is not None and not re.fullmatch(r"[0-9a-f]{40}", args.rev):
        ap.error("--rev must be 40 hex characters, got %r" % args.rev)
    if not args.dry_run and not args.check_only and not args.out_dir:
        ap.error("--out-dir is required unless --dry-run / --check-only")
    if not os.path.isdir(args.checkpoint):
        ap.error("no such checkpoint dir: %s" % args.checkpoint)

    cfg = load_checkpoint_config(args.checkpoint)
    if not args.dry_run and not args.check_only:
        path = os.path.join(args.checkpoint, CKPT_SAFETENSORS)
        if os.path.isfile(path) and os.path.getsize(path) != CKPT_SAFETENSORS_BYTES:
            raise ConvertError("%s is %d B, expected %d"
                               % (path, os.path.getsize(path), CKPT_SAFETENSORS_BYTES))
    prepared = prepare(cfg, args.rev, image_size=args.image_size)
    cfg = prepared["cfg"]
    text_specs, vision_specs = prepared["text_specs"], prepared["vision_specs"]
    tok = build_tokenizer_arrays(args.checkpoint, int(cfg["lang"]["vocab_size"]))

    text_kvs = text_gguf_kv(cfg)
    add_tokenizer_kv(text_kvs, tok, CHAT_TEMPLATES[args.template])
    vision_kvs = vision_gguf_kv(cfg, image_size=args.image_size)

    print("== %s (rev %s)" % (SOURCE_REPO, args.rev))
    print("   text tensors : %d (%d params, size_label %s)"
          % (len(text_specs), prepared["text_params"], cfg["text_size_label"]))
    print("   vision params: %d (size_label %s)" % (prepared["vision_params"],
                                                     cfg["vision_size_label"]))
    bs = tok["byte_scores"]
    print("   byte_scores  : %d/256 bytes encode to a single vocab token%s"
          % (sum(1 for x in bs if x is not None),
             "" if all(x is not None for x in bs) else " (the rest fall back to multi-token)"))

    if args.dry_run:
        print("\n=== text KV (%d keys) ===" % len(text_kvs))
        _print_kv(text_kvs)
        print("\n=== text tensors (%d) ===" % len(text_specs))
        _print_tensors(text_specs)
        print("\n=== vision KV (%d keys) ===" % len(vision_kvs))
        _print_kv(vision_kvs)
        print("\n=== vision tensors (%d) ===" % len(vision_specs))
        _print_tensors(vision_specs)
        print("\ndry run: nothing written")
        return 0

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    text_path = os.path.join(out_dir, args.text_out)
    mmproj_path = os.path.join(out_dir, args.mmproj_out)
    want_text = args.components in ("text", "both")
    want_vision = args.components in ("vision", "both")

    if not args.check_only:
        if want_vision:
            print("\n-- baking mmproj (torch bicubic for the two position tables)")
            write_gguf(mmproj_path, vision_kvs, vision_specs, args.alignment)
        if want_text:
            print("\n-- writing text model (f32; quantise to q8_0 afterwards)")
            write_gguf(text_path, text_kvs, text_specs, args.alignment)
    else:
        want_text = os.path.isfile(text_path)
        want_vision = os.path.isfile(mmproj_path)

    rc = 0
    if want_text and args.ref_text:
        diffs = assert_tensor_parity(text_path, args.ref_text)
        print("assert_tensor_parity TEXT  vs ref: %d name/shape diffs" % len(diffs))
        for d in diffs[:40]:
            print("   " + str(d))
        rc |= 1 if diffs else 0
    if want_vision and args.ref_mmproj:
        diffs = assert_tensor_parity(mmproj_path, args.ref_mmproj)
        # the two position tables are EXPECTED to differ in shape from the
        # 1024 px reference (F17: [768,64,64,1] / [1024,257]); everything else
        # must be identical
        allowed = set(pos_table_shapes_for(args.image_size))
        real = [d for d in diffs if not (d.key in allowed and d.kind == "shape")]
        baked = [d for d in diffs if d.key in allowed and d.kind == "shape"]
        print("assert_tensor_parity MMPROJ vs ref: %d diffs (%d expected: the 2048-baked "
              "position tables)" % (len(real), len(baked)))
        our_mmproj_meta = read_gguf_meta(mmproj_path)
        for d in real[:40]:
            print("   " + str(d))
        for name, want in sorted(pos_table_shapes_for(args.image_size).items()):
            info = our_mmproj_meta.tensor(name)
            got = None if info is None else tuple(info.shape)
            ok = got == tuple(want)
            print("   %-26s ne=%r expected %r %s" % (name, got, want, "OK" if ok else "WRONG"))
            if not ok:
                rc |= 1
        rc |= 1 if real else 0
        dt = assert_dtype_parity(mmproj_path, args.ref_mmproj)
        print("assert_dtype_parity MMPROJ vs ref: %d dtype diffs (f32/f16 rule)" % len(dt))
        for d in dt[:40]:
            print("   " + str(d))
        rc |= 1 if dt else 0
    if want_text and args.ref_text:
        diffs = compare_tokenizer_arrays(text_path, args.ref_text)
        if diffs:
            rc |= 1
            for d in diffs:
                print("   " + str(d))
    try:
        assert_contract(text_path if want_text else None,
                        mmproj_path if want_vision else None,
                        template=CHAT_TEMPLATES[args.template] if want_text else None,
                        image_size=args.image_size)
    except AssertionError as exc:
        print(str(exc))
        rc |= 1
    if want_vision and args.oracle_mmproj:
        fails = compare_pos_tables(mmproj_path, args.oracle_mmproj, checkpoint=args.checkpoint,
                                   image_size=args.image_size)
        if fails:
            rc |= 1
            for d in fails:
                print("   " + str(d))
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ConvertError, AssertionError) as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        sys.exit(2)
