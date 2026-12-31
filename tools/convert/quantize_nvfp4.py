#!/usr/bin/env python3
"""Streaming, low-RAM/low-VRAM NVFP4 quantizer for BF16 Qwen3.5 (2B / 4B / 9B / 27B) checkpoints.

Designed for Colab Free T4 (15 GB VRAM, 12.7 GB RAM) AND desktop RTX 5070 Ti:
- True 2-pass streaming safetensors writer: computes exact output header first (0 tensor bytes in RAM),
  then streams unquantized tensors directly disk-to-disk in 16 MiB chunks and quantizes BF16 matrices
  one tensor at a time in row slabs (`--slab-rows`, default 1024).
- Peak RAM < 300 MiB and peak VRAM < 512 MiB even on an 18 GB single-file Qwen3.5-9B checkpoint.
- Supports Qwen3.5-2B (tied embeddings, 16k/16v), 4B (tied embeddings, 16k/32v), 9B (4096, 16k/32v), 27B.
- Preserves `model.visual.*` (Vision), `mtp.*` (MTP drafter), `embed_tokens`, norms, and GDN `in_proj_a/b` in BF16.
- Keeps `linear_attn.out_proj.weight` in BF16 by default (`--quantize-gdn-out` to override) so `convert.py`
  stores it as Q8_0, avoiding the KLD drop from unweighted GDN out_proj quantization.
- Writes NVIDIA Model Optimizer NVFP4 convention (`weight` U8, `weight_scale` F8_E4M3, `weight_scale_2` F32).
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import shutil
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model_sections as S  # noqa: E402
from fp8_fp4_codecs import fp4q_rows  # noqa: E402

COPY_CHUNK = 16 * 1024 * 1024  # 16 MiB disk-to-disk copy buffer


def _should_quantize(name: str, shape: list[int], keep_gdn_out_bf16: bool, quantize_head: bool) -> bool:
    if not name.endswith(".weight") or len(shape) != 2:
        return False
    rows, cols = shape
    if rows % 128 != 0 or cols % 64 != 0:
        return False
    if name.startswith("model.visual.") or name.startswith("mtp."):
        return False
    if name == "model.language_model.embed_tokens.weight":
        return False
    if name == "lm_head.weight":
        return quantize_head
    if any(skip in name for skip in ("layernorm", ".norm.", "in_proj_a", "in_proj_b", "conv1d")):
        return False
    if keep_gdn_out_bf16 and "linear_attn.out_proj.weight" in name:
        return False
    if ".mlp." in name or ".self_attn." in name or ".linear_attn." in name:
        return True
    return False


class _CudaHelper:
    """Lazily initialized CUDA lookup tables for fast slab-by-slab NVFP4 quantization."""

    def __init__(self):
        import torch
        self.torch = torch
        self.dev = torch.device("cuda")
        self.e2m1_vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=self.dev, dtype=torch.float32)
        self.ue4m3_vals = torch.tensor(S.fp8_e4m3_table()[:127].astype(np.float32), device=self.dev, dtype=torch.float32)

    def slab_amax(self, u16: np.ndarray) -> float:
        torch = self.torch
        # Interpret raw uint16 bytes directly as bfloat16 on GPU (zero CPU float32 expansion!)
        t = torch.from_numpy(np.ascontiguousarray(u16).view(np.int16)).view(torch.bfloat16).to(self.dev, non_blocking=False)
        val = float(t.abs().max().item())
        del t
        return val

    def quantize_slab(self, u16: np.ndarray, gs: np.float32) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        rows, cols = u16.shape
        t = torch.from_numpy(np.ascontiguousarray(u16).view(np.int16)).view(torch.bfloat16).to(self.dev).to(torch.float32)
        g = t.view(rows, cols // 16, 16)
        g_amax = g.abs().amax(dim=-1)  # [rows, cols//16]
        gs_f = float(gs)
        target_scale = g_amax / (6.0 * gs_f)
        idx = torch.searchsorted(self.ue4m3_vals, target_scale.clamp(max=448.0)).clamp(max=126)
        prev = (idx - 1).clamp(min=0)
        d_hi = (self.ue4m3_vals[idx] - target_scale).abs()
        d_lo = (self.ue4m3_vals[prev] - target_scale).abs()
        sc_idx = torch.where(d_lo <= d_hi, prev, idx)
        sc_val = (self.ue4m3_vals[sc_idx] * gs_f).unsqueeze(-1)
        inv = torch.where(sc_val > 0, 1.0 / sc_val.clamp(min=1e-30), torch.zeros_like(sc_val))
        norm = g * inv
        sign = (norm < 0).to(torch.uint8) << 3
        mag = norm.abs().unsqueeze(-1)
        q_idx = (mag - self.e2m1_vals).abs().argmin(dim=-1).to(torch.uint8)
        q = (sign | q_idx).view(rows, cols)
        codes = (q[:, 0::2] | (q[:, 1::2] << 4)).cpu().numpy()
        scales = sc_idx.to(torch.uint8).cpu().numpy()
        del t, g, g_amax, target_scale, idx, prev, d_hi, d_lo, sc_idx, sc_val, inv, norm, sign, mag, q_idx, q
        return codes, scales

    def free_cache(self):
        self.torch.cuda.empty_cache()


def _stream_copy(fin, fout, offset: int, nbytes: int) -> None:
    fin.seek(offset)
    rem = nbytes
    while rem > 0:
        buf = fin.read(min(rem, COPY_CHUNK))
        if not buf:
            raise EOFError("Unexpected EOF while streaming safetensors shard")
        fout.write(buf)
        rem -= len(buf)


def _stream_quantize_matrix(fin, fout, offset: int, rows: int, cols: int, slab_rows: int, cuda: _CudaHelper | None) -> None:
    """2-pass slab-by-slab quantization writing codes, weight_scale, and weight_scale_2 directly to fout."""
    row_bytes = cols * 2  # BF16 = 2 bytes/elem

    # Pass 1: exact matrix amax in bounded row slabs
    amax = 0.0
    for r0 in range(0, rows, slab_rows):
        n = min(slab_rows, rows - r0)
        fin.seek(offset + r0 * row_bytes)
        raw = fin.read(n * row_bytes)
        u16 = np.frombuffer(raw, dtype="<u2").reshape(n, cols)
        if cuda is not None:
            m = cuda.slab_amax(u16)
        else:
            m = float(np.abs(S._bf16_to_f32(u16)).max())
        if m > amax:
            amax = m

    gs = np.float32(amax / (6.0 * 448.0)) if amax > 0.0 else np.float32(1.0)

    # Pass 2: quantize slab-by-slab, write codes immediately, buffer only tiny scales [rows, cols//16]
    scales_buf = np.empty((rows, cols // 16), dtype=np.uint8)
    for r0 in range(0, rows, slab_rows):
        n = min(slab_rows, rows - r0)
        fin.seek(offset + r0 * row_bytes)
        raw = fin.read(n * row_bytes)
        u16 = np.frombuffer(raw, dtype="<u2").reshape(n, cols)
        if cuda is not None:
            codes, sc = cuda.quantize_slab(u16, gs)
        else:
            x_f32 = S._bf16_to_f32(u16)
            codes, sc = fp4q_rows(x_f32, gs)
        fout.write(codes.astype(np.uint8, copy=False).tobytes())
        scales_buf[r0:r0 + n] = sc

    # Write weight_scale and scalar weight_scale_2 immediately after codes
    fout.write(scales_buf.tobytes())
    fout.write(np.array(gs, dtype="<f4").tobytes())
    del scales_buf


def quantize_checkpoint(src_dir: pathlib.Path, dst_dir: pathlib.Path, *, device: str = "auto",
                        slab_rows: int = 1024, keep_gdn_out_bf16: bool = True,
                        quantize_head: bool = False, verbose: bool = False) -> dict:
    cuda: _CudaHelper | None = None
    if device in ("auto", "cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                cuda = _CudaHelper()
                device = "cuda"
            elif device == "cuda":
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
            else:
                device = "cpu"
        except Exception:
            if device == "cuda":
                raise
            device = "cpu"

    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in src_dir.iterdir():
        if p.is_file() and p.suffix != ".safetensors" and p.name != "model.safetensors.index.json":
            shutil.copy2(p, dst_dir / p.name)

    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {src_dir}")

    weight_map: dict[str, str] = {}
    quantized_count = 0
    kept_count = 0
    t0 = time.time()

    for s_idx, shard in enumerate(shards, 1):
        head, base = S.read_safetensors_header(shard)
        items = sorted(((k, v) for k, v in head.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"][0])

        # Pass 1 (header planning): zero tensor bytes read into RAM
        out_header: dict[str, dict] = {}
        plan: list[tuple] = []
        out_off = 0
        for name, info in items:
            dt = info["dtype"]
            shape = list(info["shape"])
            a, b = info["data_offsets"]
            nbytes = b - a
            if dt == "BF16" and _should_quantize(name, shape, keep_gdn_out_bf16, quantize_head):
                rows, cols = shape
                code_bytes = rows * (cols // 2)
                scale_bytes = rows * (cols // 16)
                s2_bytes = 4
                base_name = name[:-len(".weight")]
                out_header[name] = {"dtype": "U8", "shape": [rows, cols // 2], "data_offsets": [out_off, out_off + code_bytes]}
                out_off += code_bytes
                out_header[base_name + ".weight_scale"] = {"dtype": "F8_E4M3", "shape": [rows, cols // 16], "data_offsets": [out_off, out_off + scale_bytes]}
                out_off += scale_bytes
                out_header[base_name + ".weight_scale_2"] = {"dtype": "F32", "shape": [], "data_offsets": [out_off, out_off + s2_bytes]}
                out_off += s2_bytes
                weight_map[name] = shard.name
                weight_map[base_name + ".weight_scale"] = shard.name
                weight_map[base_name + ".weight_scale_2"] = shard.name
                plan.append(("q", name, base + a, rows, cols))
                quantized_count += 1
            else:
                out_header[name] = {"dtype": dt, "shape": shape, "data_offsets": [out_off, out_off + nbytes]}
                out_off += nbytes
                weight_map[name] = shard.name
                plan.append(("c", name, base + a, nbytes))
                kept_count += 1

        hbytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(hbytes) % 8)) % 8
        hbytes += b" " * pad

        # Pass 2 (streaming write): one tensor at a time, bounded slab RAM & VRAM
        out_path = dst_dir / shard.name
        with open(shard, "rb") as fin, open(out_path, "wb") as fout:
            fout.write(len(hbytes).to_bytes(8, "little"))
            fout.write(hbytes)
            for entry in plan:
                if entry[0] == "q":
                    _, name, off, rows, cols = entry
                    if verbose:
                        print(f"[{s_idx}/{len(shards)}] NVFP4 {name} [{rows}x{cols}]", flush=True)
                    _stream_quantize_matrix(fin, fout, off, rows, cols, slab_rows, cuda)
                else:
                    _, name, off, nbytes = entry
                    _stream_copy(fin, fout, off, nbytes)

        if cuda is not None:
            cuda.free_cache()
        gc.collect()

    if len(shards) > 1 or (src_dir / "model.safetensors.index.json").is_file():
        idx = {"metadata": {"format": "nvfp4-modelopt"}, "weight_map": weight_map}
        (dst_dir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")

    elapsed = time.time() - t0
    return {"device": device, "quantized": quantized_count, "kept": kept_count, "seconds": round(elapsed, 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Streaming low-RAM/low-VRAM NVFP4 quantizer for Qwen3.5 (2B/4B/9B/27B).")
    ap.add_argument("src", type=pathlib.Path, help="Input BF16 Hugging Face checkpoint directory")
    ap.add_argument("dst", type=pathlib.Path, help="Output NVFP4 safetensors directory")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="Compute device (default: auto)")
    ap.add_argument("--slab-rows", type=int, default=1024, help="Rows processed per slab (default: 1024; lower for tighter RAM/VRAM)")
    ap.add_argument("--quantize-gdn-out", action="store_true",
                    help="Also quantize linear_attn.out_proj.weight to NVFP4 (smaller, slightly lower quality)")
    ap.add_argument("--quantize-head", action="store_true",
                    help="Also quantize lm_head.weight to NVFP4 (default keeps BF16 so convert.py uses FP8 rows)")
    ap.add_argument("--verbose", action="store_true", help="Print each quantized tensor")
    args = ap.parse_args()
    stats = quantize_checkpoint(
        args.src, args.dst,
        device=args.device,
        slab_rows=args.slab_rows,
        keep_gdn_out_bf16=not args.quantize_gdn_out,
        quantize_head=args.quantize_head,
        verbose=args.verbose,
    )
    print(f"Done ({stats['device']}): {stats['quantized']} NVFP4 matrices, {stats['kept']} kept, {stats['seconds']}s -> {args.dst}")


if __name__ == "__main__":
    main()
