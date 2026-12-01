#!/usr/bin/env python3
"""forge-loop driver: AITER sparse_mla_fwd on calls captured from a DSV4.1-Flash 16K prefill step.

Each case is one real call (one per distinct layer signature), dumped by
capture/_sparse_mla_capture.py from vLLM serving the DeepInfer benchmark
(131K-context requests, 16384 new + 512 draft tokens per GPU step) on MI355X.
The dumps keep only the KV-cache blocks a call reads, with indices remapped, so
the kernel sees the production query, index streams, sink and cache bytes.

Reference: the pristine kernel's output for the same call, saved once with
SPARSE_MLA_GOLDEN_MODE=make (SPARSE_MLA_GOLDEN_DIR). MXFP8 outputs are compared
dequantized.

  python3 sparse_mla_driver.py                                  -> "SNR: X dB"
  python3 sparse_mla_driver.py --bench-mode --warmup 5 --iters 30  -> wall_ms / case_ms
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from graph_harness import cuda_graph_bench  # noqa: E402

DUMP_DIR = os.environ.get("SPARSE_MLA_DUMP_DIR", "")
GOLDEN_DIR = os.environ.get("SPARSE_MLA_GOLDEN_DIR", "")
GOLDEN_MAKE = os.environ.get("SPARSE_MLA_GOLDEN_MODE", "") == "make"
_DTYPES = {str(d): d for d in (torch.bfloat16, torch.float16, torch.float32, torch.uint8, torch.float8_e4m3fn)}


def _cases(bench: bool = False) -> list[dict]:
    """All captured cases; the bench scores only SPARSE_MLA_BENCH_CASES (comma-separated) if set."""
    with open(os.path.join(DUMP_DIR, "cases.jsonl")) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    keep = os.environ.get("SPARSE_MLA_BENCH_CASES", "") if bench else ""
    if keep:
        wanted = set(keep.split(","))
        rows = [r for r in rows if r["file"].removesuffix(".pt") in wanted]
    return rows


def _empty(spec, device):
    _, shape, dtype, stride = spec
    return torch.empty_strided(shape, stride, dtype=_DTYPES[dtype], device=device)


def _load(case: dict, device: str):
    rec = torch.load(os.path.join(DUMP_DIR, case["file"]), map_location="cpu", weights_only=False)
    to = lambda x: x.to(device) if isinstance(x, torch.Tensor) else x  # noqa: E731
    args = [to(rec["q"]), to(rec["kv_buffer"]), to(rec["kv_indptr"]), to(rec["kv_indices"]), rec["softmax_scale"]]
    kwargs = {}
    for name, value in rec["kwargs"].items():
        if name == "out":
            kwargs["out"] = None if value is None else _empty(value, device)
        elif name == "out_mxfp8":
            kwargs["out_mxfp8"] = None if value is None else tuple(_empty(v, device) for v in value)
        else:
            kwargs[name] = to(value)
    return args, kwargs


def _call(args, kwargs):
    from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

    sparse_mla_fwd(*args, **kwargs)


def _result(kwargs) -> torch.Tensor:
    """The call's output as float, MXFP8 dequantized (E8M0 scale per 32 lanes)."""
    if kwargs.get("out_mxfp8") is not None:
        data, scale = kwargs["out_mxfp8"]
        d = data.view(torch.float8_e4m3fn).float().reshape(data.shape[0], -1, 32)
        s = torch.exp2(scale.view(torch.uint8).float() - 127.0).reshape(data.shape[0], -1, 1)
        return (d * s).reshape(data.shape[0], -1)
    return kwargs["out"].float()


def _snr_db(got: torch.Tensor, want: torch.Tensor) -> float:
    noise = torch.sum((want - got) ** 2).item()
    signal = torch.sum(want**2).item()
    if noise == 0.0:
        return math.inf
    return 10.0 * math.log10(signal / noise) if signal > 0 else -math.inf


def _golden_path(case: dict) -> str:
    return os.path.join(GOLDEN_DIR, case["file"].replace(".pt", "_golden.pt"))


def _correctness(device: str) -> int:
    worst = math.inf
    for case in _cases():
        args, kwargs = _load(case, device)
        _call(args, kwargs)
        torch.cuda.synchronize()
        got = _result(kwargs)
        if not torch.isfinite(got).all():
            print(f"case_snr: {case['file']} non-finite output")
            worst = -math.inf
            continue
        if GOLDEN_MAKE:
            os.makedirs(GOLDEN_DIR, exist_ok=True)
            torch.save(got.to(torch.bfloat16).cpu(), _golden_path(case))
            want = got
        else:
            want = torch.load(_golden_path(case), map_location=device).float()
        snr = _snr_db(got, want)
        print(f"case_snr: {case['file']} {snr:.2f}")
        worst = min(worst, snr)
        del args, kwargs, got, want
        torch.cuda.empty_cache()
    print("allclose: True" if worst == math.inf else f"SNR: {worst:.2f} dB")
    return 0


def _bench(warmup: int, iters: int, device: str) -> int:
    for case in _cases(bench=True):
        args, kwargs = _load(case, device)
        want = torch.load(_golden_path(case), map_location=device).float()
        outs = [kwargs["out"]] if kwargs.get("out") is not None else list(kwargs["out_mxfp8"])
        result = cuda_graph_bench(
            lambda: _call(args, kwargs),
            warmup=warmup,
            iters=iters,
            dirty=lambda: [o.zero_() for o in outs],
            verify=lambda: _snr_db(_result(kwargs), want) > 20.0,
        )
        for t in result["times_ms"]:
            print(f"wall_ms: {t:.6f}")
        times = sorted(result["times_ms"])
        print(f"case_ms: {case['file'].removesuffix('.pt')} {times[len(times) // 2]:.6f}")
        del args, kwargs, want, outs
        torch.cuda.empty_cache()
    return 0


def _profile(device: str) -> int:
    case = _cases(bench=True)[0]
    args, kwargs = _load(case, device)
    for _ in range(3):
        _call(args, kwargs)
    torch.cuda.synchronize()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="forge-loop sparse MLA driver")
    parser.add_argument("--bench-mode", action="store_true")
    parser.add_argument("--profile-run", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    args, _unknown = parser.parse_known_args()
    if not DUMP_DIR or not GOLDEN_DIR:
        print("error: SPARSE_MLA_DUMP_DIR and SPARSE_MLA_GOLDEN_DIR must be set")
        return 1
    device = "cuda"
    if args.profile_run:
        return _profile(device)
    if args.bench_mode:
        return _bench(args.warmup, args.iters, device)
    return _correctness(device)


if __name__ == "__main__":
    sys.exit(main())
