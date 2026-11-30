#!/usr/bin/env python3
"""forge-loop driver: AITER FlyDSL MegaMoEV2 forward at the DSV4.1-Flash EP4 prefill shape.

One EP4 MoE layer as vLLM serves it in the DeepInfer prefill benchmark
(vllm/models/deepseek_v4/amd/mega_moe.py, VLLM_HL_MEGA_MOE_ROUTED=1, NO_LARGE_M=1):
96 routed experts per rank (384 global), top-6, hidden 5120, intermediate 2304,
A8W4 (FP8 activations, MXFP4 weights), swiglu_limit 10, one routed=True runtime
at max_tok_per_rank 32768, uniform-random routing.

Cases are the per-rank launch sizes of the benchmark's three batch points:
  t4224  -- 4K tokens/GPU step (4096 + DSpark drafts)
  t16896 -- 16K tokens/GPU step
  t32768 -- the 32768-token chunks a 64K step is split into

Reference: the output of the pristine workspace for the exact same inputs, saved
once with MEGAMOE_GOLDEN_MODE=make and loaded afterwards (MEGAMOE_GOLDEN_DIR).
Inputs are keyed by a fingerprint, so the harness's reseeded rebuilds find them.
The scored op is the whole forward (quantize, dispatch, stage 1, stage 2, combine).

Run directly; dist_harness relaunches under torchrun on 4 ranks:
  python3 megamoe_driver.py                                  # correctness -> "SNR: X dB"
  python3 megamoe_driver.py --bench-mode --warmup 5 --iters 30  # -> wall_ms / case_ms
"""

from __future__ import annotations

import hashlib
import os
import sys

os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "17179869184")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from dist_harness import Case, HarnessError, RankContext, run  # noqa: E402

MODEL_DIM = 5120
INTER_DIM = 2304
EXPERTS = 384
TOPK = 6
SWIGLU_LIMIT = 10.0
MTPR = 32768
WORLD = 4
CASE_TOKENS = (4224, 16896, 32768)

GOLDEN_DIR = os.environ.get("MEGAMOE_GOLDEN_DIR", "")
GOLDEN_MAKE = os.environ.get("MEGAMOE_GOLDEN_MODE", "") == "make"

_STATE: dict = {}


def _runtime(context: RankContext):
    """Build mori shmem and the one MegaMoEV2 runtime once per process."""
    if "mega" in _STATE:
        return _STATE["mega"]
    import mori.shmem as ms
    import torch._C._distributed_c10d as c10d

    import aiter
    from aiter import dtypes
    from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    # mori bootstraps over a CPU-capable group; dist_harness owns the NCCL world group.
    gloo = dist.new_group(backend="gloo")
    c10d._register_process_group("default", gloo)
    ms.shmem_torch_process_group_init("default")
    _STATE["gloo"] = gloo

    device = context.device
    epr = EXPERTS // context.world_size
    gen = torch.Generator(device=device).manual_seed(9000 + context.rank)
    quantize = aiter.get_torch_quant(aiter.QuantType.per_1x32)

    def one(rows, cols, gate_up):
        w = torch.randn((epr, rows, cols), dtype=torch.bfloat16, device=device, generator=gen)
        w.mul_(cols**-0.25)
        q, s = quantize(w, quant_dtype=dtypes.fp4x2)
        del w
        q = shuffle_weight_a16w4(q.view(epr, rows, cols // 2), 16, gate_up).contiguous()
        s = shuffle_scale_a16w4(s, epr, gate_up).contiguous()
        return q, s

    w1, w1_s = one(2 * INTER_DIM, MODEL_DIM, True)
    w2, w2_s = one(MODEL_DIM, INTER_DIM, False)
    torch.cuda.empty_cache()
    mega = MegaMoEV2(
        rank=context.rank, world_size=context.world_size, model_dim=MODEL_DIM, inter_dim=INTER_DIM,
        experts=EXPERTS, topk=TOPK, quant="a8w4",
        w1=w1, w1_scale=w1_s, w2=w2, w2_scale=w2_s,
        max_tok_per_rank=MTPR, swiglu_limit=SWIGLU_LIMIT,
        routed=True, large_m_state_slots=1,
    )
    _STATE["weights"] = (w1, w1_s, w2, w2_s)
    _STATE["mega"] = mega
    return mega


def _build_inputs(tokens: int):
    def build(context: RankContext):
        # Draw the harness seed before anything else can touch the global RNGs, so
        # every rebuild in every process reproduces the inputs the golden files hold.
        seed = int(torch.randint(0, 2**62, (1,)).item())
        _runtime(context)
        device = context.device
        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((tokens, MODEL_DIM), dtype=torch.bfloat16, device=device, generator=gen)
        scores = torch.rand((tokens, EXPERTS), device=device, generator=gen)
        # A stable sort, not topk: fp32 ties among a row's top 6 occur about once per
        # 16K tokens, and topk orders tied ids differently from run to run.
        vals, ids = torch.sort(scores, dim=-1, descending=True, stable=True)
        vals, ids = vals[:, :TOPK], ids[:, :TOPK]
        wts = vals.softmax(dim=-1).float().contiguous()
        return {"x": x.contiguous(), "wts": wts, "ids": ids.to(torch.int32).contiguous(), "seed": seed}

    return build


def _forward(context: RankContext, inputs):
    mega = _runtime(context)
    tokens = inputs["x"].shape[0]
    capturing = torch.cuda.is_current_stream_capturing()
    # vLLM's routed path: every rank passes the EP-wide row count, except under
    # graph capture above the small-input capacity (the large-input route is never captured).
    hint = {} if capturing and tokens > getattr(mega, "small_m_mtpr", 0) else {"max_tokens": tokens}
    out = mega.forward(inputs["x"], inputs["wts"], inputs["ids"], **hint)
    # The output is a view of a combine buffer the next call reuses; parity needs both answers.
    return out if capturing else out.clone()


def _fingerprint(inputs) -> dict[str, str]:
    torch.cuda.synchronize()
    return {
        name: hashlib.sha1(inputs[name].contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]
        for name in ("x", "wts", "ids")
    }


def _reference(context: RankContext, inputs):
    if not GOLDEN_DIR:
        raise HarnessError("MEGAMOE_GOLDEN_DIR is not set")
    path = os.path.join(GOLDEN_DIR, f"{context.case_id}_r{context.rank}_s{inputs['seed']:x}.pt")
    fingerprint = _fingerprint(inputs)
    if GOLDEN_MAKE:
        want = _forward(context, inputs)
        torch.cuda.synchronize()
        os.makedirs(GOLDEN_DIR, exist_ok=True)
        torch.save({"out": want.cpu(), "fingerprint": fingerprint}, path)
        return want
    if not os.path.exists(path):
        raise HarnessError(f"no golden output for these inputs: {path}")
    saved = torch.load(path, map_location=context.device)
    differ = [name for name, digest in fingerprint.items() if saved["fingerprint"].get(name) != digest]
    if differ:
        print(f"warning: rank {context.rank} {context.case_id}: inputs {differ} differ from the golden run's",
              file=sys.stderr)
    return saved["out"]


CASES = [
    Case(case_id=f"t{t}", build_inputs=_build_inputs(t), call_candidate=_forward, reference=_reference)
    for t in CASE_TOKENS
]


if __name__ == "__main__":
    sys.exit(run(CASES, world_size=WORLD))
