"""HC up (MXFP8, N=8192, K=256) kernel alternatives vs the pinned CUTLASS tactic 8."""
import argparse
import sys

import torch
from flashinfer import mxfp8_quantize
from flashinfer.gemm.gemm_base import (
    DEFAULT_WORKSPACE_SIZE,
    _cutedsl_low_latency_blockscaled_gemm_runner,
    _get_stream_cache_buf,
    get_cutlass_mxfp8_gemm_module,
)

BW = 236e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--ms", default="1,2,4,8,16")
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--bytes", type=float, default=160e6)
    args = ap.parse_args()
    N, K = args.n, args.k
    dev = "cuda"
    torch.manual_seed(0)
    copies = max(1, int(args.bytes // (N * K))) if args.time else 1
    ws = []
    for _ in range(copies):
        wq, wsc = mxfp8_quantize(torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05, is_sf_swizzled_layout=True)
        ws.append((wq, wsc))
    floor = (N * K + N * K // 32) / BW * 1e6
    cut = get_cutlass_mxfp8_gemm_module(11).cutlass_mxfp8_gemm_runner()
    lls = {True: _cutedsl_low_latency_blockscaled_gemm_runner(100, True),
           False: _cutedsl_low_latency_blockscaled_gemm_runner(100, False)}
    ll = lls[True]
    wspace = _get_stream_cache_buf("mm_mxfp8_workspace", DEFAULT_WORKSPACE_SIZE, torch.device(dev))
    for M in map(int, args.ms.split(",")):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        xq, xs = mxfp8_quantize(x, is_sf_swizzled_layout=True)

        def run_cut(t):
            def f(wq, wsc):
                out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
                cut.forward([xq, wq.t(), xs, wsc, torch.bfloat16, out, wspace], tactic=t)
                return out
            return f

        cands = {f"cutlass_t{t}": run_cut(t) for t in range(0, 40)}
        if M <= 8:
            try:
                inputs = [xq, ws[0][0].t(), xs, ws[0][1], torch.bfloat16, torch.empty((M, N), device=dev, dtype=torch.bfloat16), wspace]
                tacs = ll.get_valid_tactics(inputs, None)
            except Exception as e:  # noqa: BLE001
                print("cutedsl_ll tactics FAIL", type(e).__name__, str(e)[:200])
                tacs = []
            for tac in tacs:
                for pdl, runner in lls.items():
                    def g(wq, wsc, tac=tac, runner=runner):
                        out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
                        runner.forward([xq, wq.t(), xs, wsc, torch.bfloat16, out, wspace], tactic=tac)
                        return out
                    cands[f"ll_{tac}{'_pdl' if pdl else ''}"] = g
        ref = run_cut(8)(*ws[0]).float()
        res = []
        for name, f in cands.items():
            try:
                out = f(*ws[0]).float()
                torch.cuda.synchronize()
            except Exception as e:  # noqa: BLE001
                if not name.startswith("cutlass"):
                    print(f"  {name}: FAIL {type(e).__name__} {str(e)[:160]}")
                continue
            eq = (out == ref).float().mean().item()
            rel = ((out - ref).abs().max() / ref.abs().max()).item()
            t = float("nan")
            if args.time:
                g = torch.cuda.CUDAGraph()
                s = torch.cuda.Stream()
                with torch.cuda.stream(s):
                    for w in ws:
                        f(*w)
                    torch.cuda.synchronize()
                    with torch.cuda.graph(g, stream=s):
                        for w in ws:
                            f(*w)
                for _ in range(3):
                    g.replay()
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                e0.record()
                for _ in range(10):
                    g.replay()
                e1.record()
                torch.cuda.synchronize()
                t = e0.elapsed_time(e1) * 1000 / 10 / len(ws)
                del g
            res.append((t if t == t else 0, name, eq, rel))
        res.sort()
        t8 = next((r[0] for r in res if r[1] == "cutlass_t8"), float("nan"))
        print(f"== mxfp8 up N={N} K={K} M={M} floor {floor:.1f} us  cutlass_t8 {t8:.2f} us  copies {len(ws)}  ({len(res)} ok)")
        if not args.time:
            lls = [r for r in res if r[1].startswith("ll_")]
            cuts = [r for r in res if r[1].startswith("cutlass")]
            for lab, rr in (("ll", lls), ("cutlass", cuts)):
                if rr:
                    print(f"   {lab}: {len(rr)} tactics, min bitwise {min(r[2] for r in rr)*100:.2f}%, max rel {max(r[3] for r in rr):.2e}")
            continue
        for t, name, eq, rel in res[:14]:
            print(f"   {name:28s} {t:7.2f} us  bitwise-eq {eq*100:6.2f}%  rel {rel:.2e}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
