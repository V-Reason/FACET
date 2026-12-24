"""Strict 64-Byte header .facet binary serializer/deserializer and SHA256 manifest exporter (FR-09, IR-01, LLD v1.1)."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from py_facet.models import (
    MODEL_NAME_BY_TYPE,
    MODEL_PRIORITY_TIER,
    FacetNeuralMaterial,
    FacetPayload,
    ModelBudgetSpec,
    build_model_from_spec,
)
from py_facet.models.budget import (
    CANONICAL_RES,
    FACET_HEADER_BYTES,
    META_BASE_BYTES,
    MODEL_TYPE_FOURIER_MLP,
    MODEL_TYPE_GRID_KAN,
    MODEL_TYPE_HASH_GRID,
    MODEL_TYPE_LOCAL_RBF,
    MODEL_TYPE_MULTISCALE_GRID,
    MODEL_TYPE_SIREN,
    align16,
    compute_mlp_macs,
)

FACET_MAGIC = b"FCT1"
FACET_VERSION = 1

FLAG_OPENGL_NORMAL = 0x1
FLAG_VKIMAGE_UNORM = 0x2
FLAG_STE_ENABLED = 0x4
FLAG_HAS_UNORM_META = 0x8

HEADER_STRUCT = struct.Struct("<4s15I")
META_BASE_STRUCT = struct.Struct("<8I")

assert HEADER_STRUCT.size == FACET_HEADER_BYTES == 64
assert META_BASE_STRUCT.size == META_BASE_BYTES == 32


class FacetFormatError(ValueError):
    """Raised when a .facet file fails header, alignment, bounds, or CRC32 validation."""


@dataclass(frozen=True)
class FacetHeader:
    magic: bytes
    version: int
    model_type: int
    loss_tag: int
    width: int
    height: int
    total_bytes: int
    flags: int
    meta_offset: int
    meta_size: int
    grid_offset: int
    grid_size: int
    decoder_offset: int
    decoder_size: int
    crc32: int
    reserved: int


@dataclass(frozen=True)
class FacetExportStats:
    path: str
    sha256: str
    crc32: int
    model_type: int
    model_name: str
    loss_tag: int
    flags: int
    total_bytes: int
    actual_bpp: float
    target_bpp: float
    budget_err_pct: float
    meta_offset: int
    meta_size: int
    grid_offset: int
    grid_size: int
    decoder_offset: int
    decoder_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pad16(data: bytes) -> bytes:
    rem = len(data) & 15
    return data if rem == 0 else data + (b"\x00" * (16 - rem))


def _pack_meta_bytes(payload: FacetPayload) -> bytes:
    base = META_BASE_STRUCT.pack(
        payload.num_levels,
        payload.channels_per_lv,
        payload.mlp_in_dim,
        payload.mlp_hidden_dim,
        payload.mlp_num_hidden,
        payload.mlp_out_dim,
        payload.extra_u32_0,
        payload.extra_u32_1,
    )
    parts = [base]
    if payload.num_levels > 0:
        if len(payload.level_res) != payload.num_levels:
            raise FacetFormatError(f"level_res length {len(payload.level_res)} != num_levels {payload.num_levels}")
        parts.append(struct.pack(f"<{payload.num_levels}I", *payload.level_res))

    has_unorm = bool(payload.flags & FLAG_HAS_UNORM_META)
    if has_unorm:
        expected_n = payload.num_levels * payload.channels_per_lv
        if payload.unorm_scale is None or payload.unorm_bias is None:
            raise FacetFormatError("FLAG_HAS_UNORM_META set but unorm_scale/unorm_bias missing.")
        sc = np.ascontiguousarray(payload.unorm_scale, dtype="<f4").reshape(-1)
        bi = np.ascontiguousarray(payload.unorm_bias, dtype="<f4").reshape(-1)
        if sc.size != expected_n or bi.size != expected_n:
            raise FacetFormatError(f"UNORM meta size mismatch: {sc.size}/{bi.size} != {expected_n}")
        parts.append(sc.tobytes())
        parts.append(bi.tobytes())
    return b"".join(parts)


def serialize_facet_bytes(
    model: FacetNeuralMaterial,
    loss_tag: int = 0,
    width: int = CANONICAL_RES,
    height: int = CANONICAL_RES,
) -> tuple[bytes, FacetHeader]:
    payload = model.export_payload()
    meta_raw = _pack_meta_bytes(payload)
    grid_raw = payload.grid_bytes
    dec_raw = payload.decoder_bytes

    meta_offset = FACET_HEADER_BYTES
    meta_size = len(meta_raw)
    meta_padded = _pad16(meta_raw)

    grid_offset = meta_offset + len(meta_padded)
    grid_size = len(grid_raw)
    grid_padded = _pad16(grid_raw)

    decoder_offset = grid_offset + len(grid_padded)
    decoder_size = len(dec_raw)
    decoder_padded = _pad16(dec_raw)

    body = meta_padded + grid_padded + decoder_padded
    total_bytes = FACET_HEADER_BYTES + len(body)
    crc = zlib.crc32(body) & 0xFFFFFFFF

    header = FacetHeader(
        magic=FACET_MAGIC,
        version=FACET_VERSION,
        model_type=payload.model_type,
        loss_tag=int(loss_tag),
        width=int(width),
        height=int(height),
        total_bytes=total_bytes,
        flags=payload.flags,
        meta_offset=meta_offset,
        meta_size=meta_size,
        grid_offset=grid_offset,
        grid_size=grid_size,
        decoder_offset=decoder_offset,
        decoder_size=decoder_size,
        crc32=crc,
        reserved=0,
    )
    header_bytes = HEADER_STRUCT.pack(
        header.magic,
        header.version,
        header.model_type,
        header.loss_tag,
        header.width,
        header.height,
        header.total_bytes,
        header.flags,
        header.meta_offset,
        header.meta_size,
        header.grid_offset,
        header.grid_size,
        header.decoder_offset,
        header.decoder_size,
        header.crc32,
        header.reserved,
    )
    full_bytes = header_bytes + body
    if total_bytes != model.spec.actual_bytes:
        raise FacetFormatError(
            f"Exported .facet total_bytes ({total_bytes}) != budget spec actual_bytes ({model.spec.actual_bytes})"
        )
    return full_bytes, header


def export_facet(
    model: FacetNeuralMaterial,
    out_path: Path,
    loss_tag: int = 0,
    width: int = CANONICAL_RES,
    height: int = CANONICAL_RES,
) -> FacetExportStats:
    """Atomically write a strictly compliant 64B-header .facet binary file and return stats."""
    full_bytes, header = serialize_facet_bytes(model, loss_tag=loss_tag, width=width, height=height)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_bytes(full_bytes)
    tmp_path.replace(out_path)

    sha256 = hashlib.sha256(full_bytes).hexdigest()
    actual_bpp = 8.0 * header.total_bytes / float(header.width * header.height)
    target_bpp = model.spec.target_bpp
    err_pct = (actual_bpp - target_bpp) / target_bpp * 100.0
    return FacetExportStats(
        path=str(out_path),
        sha256=sha256,
        crc32=header.crc32,
        model_type=header.model_type,
        model_name=model.spec.model_name,
        loss_tag=header.loss_tag,
        flags=header.flags,
        total_bytes=header.total_bytes,
        actual_bpp=actual_bpp,
        target_bpp=target_bpp,
        budget_err_pct=err_pct,
        meta_offset=header.meta_offset,
        meta_size=header.meta_size,
        grid_offset=header.grid_offset,
        grid_size=header.grid_size,
        decoder_offset=header.decoder_offset,
        decoder_size=header.decoder_size,
    )


def _reconstruct_spec_from_header_and_meta(header: FacetHeader, payload: FacetPayload) -> ModelBudgetSpec:
    """Rebuild ModelBudgetSpec from a standalone .facet header/meta payload.

    Note (PH2-04): .facet headers store exact actual_bytes / actual_bpp rather than nominal target_bpp;
    for Iso-bpp budget tolerance auditing, reference artifacts/export_manifest.json.
    """
    model_name = MODEL_NAME_BY_TYPE.get(header.model_type)
    if model_name is None:
        raise FacetFormatError(f"Unknown model_type={header.model_type}")
    texels = float(header.width * header.height)
    actual_bpp = 8.0 * header.total_bytes / texels

    if header.model_type in (MODEL_TYPE_FOURIER_MLP, MODEL_TYPE_SIREN):
        macs = compute_mlp_macs(payload.mlp_in_dim, payload.mlp_hidden_dim, payload.mlp_num_hidden, payload.mlp_out_dim)
        read_bytes = float(header.decoder_size)
    elif header.model_type == MODEL_TYPE_LOCAL_RBF:
        macs = 9.0 * 12.0
        read_bytes = 9.0 * 20.0
    elif header.model_type == MODEL_TYPE_GRID_KAN:
        macs = 12.0 * 4.0 + 228.0 * 5.0 + 24.0 * 8.0
        read_bytes = float(4 * 12 + header.decoder_size)
    elif header.model_type == MODEL_TYPE_MULTISCALE_GRID:
        macs = 4.0 * 4.0 * 4.0 + compute_mlp_macs(
            payload.mlp_in_dim, payload.mlp_hidden_dim, payload.mlp_num_hidden, payload.mlp_out_dim
        )
        read_bytes = float(4 * 4 * 4 + header.decoder_size)
    elif header.model_type == MODEL_TYPE_HASH_GRID:
        macs = 8.0 * 4.0 * 2.0 + compute_mlp_macs(
            payload.mlp_in_dim, payload.mlp_hidden_dim, payload.mlp_num_hidden, payload.mlp_out_dim
        )
        read_bytes = float(8 * 4 * 2 + header.decoder_size)
    else:
        raise FacetFormatError(f"Unhandled model_type={header.model_type}")

    return ModelBudgetSpec(
        model_name=model_name,
        model_type=header.model_type,
        priority_tier=MODEL_PRIORITY_TIER[model_name],
        target_bpp=actual_bpp,
        target_bytes=header.total_bytes,
        actual_bytes=header.total_bytes,
        actual_bpp=actual_bpp,
        budget_err_pct=0.0,
        bytes_header=FACET_HEADER_BYTES,
        bytes_meta=header.meta_size,
        bytes_meta_aligned=align16(header.meta_size),
        bytes_grid=header.grid_size,
        bytes_grid_aligned=align16(header.grid_size),
        bytes_decoder=header.decoder_size,
        bytes_decoder_aligned=align16(header.decoder_size),
        num_levels=payload.num_levels,
        channels_per_lv=payload.channels_per_lv,
        level_res=payload.level_res,
        mlp_in_dim=payload.mlp_in_dim,
        mlp_hidden_dim=payload.mlp_hidden_dim,
        mlp_num_hidden=payload.mlp_num_hidden,
        mlp_out_dim=payload.mlp_out_dim,
        extra_u32_0=payload.extra_u32_0,
        extra_u32_1=payload.extra_u32_1,
        has_unorm_meta=bool(header.flags & FLAG_HAS_UNORM_META),
        uses_vkimage=bool(header.flags & FLAG_VKIMAGE_UNORM),
        macs_per_texel=float(macs),
        bytes_per_texel=float(read_bytes),
    )


def parse_facet_bytes(raw: bytes) -> tuple[FacetHeader, FacetPayload]:
    """Validate and parse a .facet binary blob without instantiating tensors."""
    if len(raw) < FACET_HEADER_BYTES:
        raise FacetFormatError(f"File too small for 64B header: {len(raw)} bytes")

    fields = HEADER_STRUCT.unpack_from(raw, 0)
    header = FacetHeader(*fields)

    if header.magic != FACET_MAGIC:
        raise FacetFormatError(f"Invalid magic: {header.magic!r} (expected {FACET_MAGIC!r})")
    if header.version != FACET_VERSION:
        raise FacetFormatError(f"Unsupported version: {header.version} (expected {FACET_VERSION})")
    if header.reserved != 0:
        raise FacetFormatError(f"Non-zero reserved field: {header.reserved}")
    if header.total_bytes != len(raw):
        raise FacetFormatError(f"Header total_bytes ({header.total_bytes}) != file size ({len(raw)})")
    if header.meta_offset != FACET_HEADER_BYTES:
        raise FacetFormatError(f"meta_offset must be 64, got {header.meta_offset}")
    if (header.meta_offset & 15) or (header.grid_offset & 15) or (header.decoder_offset & 15):
        raise FacetFormatError("Section offsets must be 16-byte aligned.")

    expected_grid_off = align16(header.meta_offset + header.meta_size)
    expected_dec_off = align16(expected_grid_off + header.grid_size)
    expected_total = align16(expected_dec_off + header.decoder_size)
    if header.grid_offset != expected_grid_off or header.decoder_offset != expected_dec_off or header.total_bytes != expected_total:
        raise FacetFormatError(
            f"Section offset/size mismatch: grid_off={header.grid_offset} (exp {expected_grid_off}), "
            f"dec_off={header.decoder_offset} (exp {expected_dec_off}), total={header.total_bytes} (exp {expected_total})"
        )

    calc_crc = zlib.crc32(raw[FACET_HEADER_BYTES:]) & 0xFFFFFFFF
    if calc_crc != header.crc32:
        raise FacetFormatError(f"CRC32 mismatch: computed 0x{calc_crc:08X} != header 0x{header.crc32:08X}")

    # Parse ModelMetaBase + variable arrays
    meta_end = header.meta_offset + header.meta_size
    if header.meta_size < META_BASE_BYTES:
        raise FacetFormatError(f"meta_size ({header.meta_size}) < 32B ModelMetaBase")
    m_base = META_BASE_STRUCT.unpack_from(raw, header.meta_offset)
    num_levels, ch_per_lv, mlp_in, mlp_hid, mlp_nhid, mlp_out, extra0, extra1 = m_base

    cursor = header.meta_offset + META_BASE_BYTES
    level_res: tuple[int, ...] = ()
    if num_levels > 0:
        res_bytes = 4 * num_levels
        if cursor + res_bytes > meta_end:
            raise FacetFormatError("Truncated level_res array in meta section")
        level_res = struct.unpack_from(f"<{num_levels}I", raw, cursor)
        cursor += res_bytes

    unorm_scale: np.ndarray | None = None
    unorm_bias: np.ndarray | None = None
    if header.flags & FLAG_HAS_UNORM_META:
        n_floats = num_levels * ch_per_lv
        arr_bytes = 4 * n_floats
        if cursor + 2 * arr_bytes != meta_end:
            raise FacetFormatError(
                f"Meta section UNORM size mismatch: cursor+2*arr_bytes={cursor + 2 * arr_bytes} != meta_end={meta_end}"
            )
        unorm_scale = np.frombuffer(raw, dtype="<f4", count=n_floats, offset=cursor).copy()
        cursor += arr_bytes
        unorm_bias = np.frombuffer(raw, dtype="<f4", count=n_floats, offset=cursor).copy()
        cursor += arr_bytes
    elif cursor != meta_end:
        raise FacetFormatError(f"Unexpected trailing bytes in meta section: {cursor} != {meta_end}")

    grid_bytes = raw[header.grid_offset : header.grid_offset + header.grid_size]
    decoder_bytes = raw[header.decoder_offset : header.decoder_offset + header.decoder_size]

    payload = FacetPayload(
        model_type=header.model_type,
        flags=header.flags,
        num_levels=num_levels,
        channels_per_lv=ch_per_lv,
        mlp_in_dim=mlp_in,
        mlp_hidden_dim=mlp_hid,
        mlp_num_hidden=mlp_nhid,
        mlp_out_dim=mlp_out,
        extra_u32_0=extra0,
        extra_u32_1=extra1,
        level_res=level_res,
        unorm_scale=unorm_scale,
        unorm_bias=unorm_bias,
        grid_bytes=grid_bytes,
        decoder_bytes=decoder_bytes,
    )
    return header, payload


def verify_facet_file(path: Path) -> FacetHeader:
    header, _ = parse_facet_bytes(path.read_bytes())
    return header


def load_facet(path: Path, device: str = "cpu") -> tuple[FacetHeader, FacetNeuralMaterial]:
    """Verify and deserialize a .facet file into an exact PyTorch FacetNeuralMaterial."""
    raw = path.read_bytes()
    header, payload = parse_facet_bytes(raw)
    spec = _reconstruct_spec_from_header_and_meta(header, payload)
    model = build_model_from_spec(spec).to(device)
    model.load_payload(payload)
    model.eval()
    return header, model


def write_export_manifest(repo_root: Path) -> Path:
    """Scan all artifacts/models/*.facet and write artifacts/export_manifest.json with SHA256 & byte audit."""
    models_dir = repo_root / "artifacts" / "models"
    runs_dir = repo_root / "artifacts" / "runs"
    entries: list[dict[str, Any]] = []
    if models_dir.exists():
        for fpath in sorted(models_dir.glob("*.facet")):
            raw = fpath.read_bytes()
            header, _ = parse_facet_bytes(raw)
            run_id = fpath.stem
            meta_file = runs_dir / run_id / "meta.json"
            run_meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
            actual_bpp = 8.0 * header.total_bytes / float(header.width * header.height)
            target_bpp = float(run_meta.get("target_bpp", actual_bpp))
            entries.append(
                {
                    "run_id": run_id,
                    "path": str(fpath.relative_to(repo_root)).replace("\\", "/"),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "crc32": f"0x{header.crc32:08X}",
                    "model_type": header.model_type,
                    "model_name": MODEL_NAME_BY_TYPE.get(header.model_type, "unknown"),
                    "loss_tag": header.loss_tag,
                    "flags": f"0x{header.flags:02X}",
                    "total_bytes": header.total_bytes,
                    "target_bpp": round(target_bpp, 4),
                    "actual_bpp": round(actual_bpp, 6),
                    "budget_err_pct": round((actual_bpp - target_bpp) / target_bpp * 100.0, 4) if target_bpp > 0 else 0.0,
                    "meta_offset": header.meta_offset,
                    "meta_size": header.meta_size,
                    "grid_offset": header.grid_offset,
                    "grid_size": header.grid_size,
                    "decoder_offset": header.decoder_offset,
                    "decoder_size": header.decoder_size,
                }
            )
    out_path = repo_root / "artifacts" / "export_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"format_version": FACET_VERSION, "num_models": len(entries), "exports": entries}, indent=2),
        encoding="utf-8",
    )
    return out_path
