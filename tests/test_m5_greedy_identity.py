#!/usr/bin/env python3
"""Compare 512 exact greedy token IDs across fresh Nano CLI runs.

Run inside the rootless GPU test container with the model, draft and token
fixture mounted read-only. Only aggregate counts and timing leave this test.
"""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


N = 512


def check_run(report, mode, reference=None):
    """Reject silent AR/MTP fallback, wrong weights, truncated runs and token flips."""
    def require(ok, message):
        if not ok:
            raise ValueError(f"{mode} {message}")

    require(report.get("variant") == "mistral-5-nano" and report.get("dense_mode") == "fp8" and
            report.get("expert_format") == "mxfp4", "requires the native Nano checkpoint")
    require(report.get("vision_enabled") is True and report.get("vision_fp8") is False,
            "requires BF16 Pixtral")
    require(report.get("cuda_graph") and report.get("lm_head_q2_enabled"), "inactive graph or Q2")
    if mode == "ar":
        require(report.get("mtp_enabled") is False and report.get("mtp_cycles") == 0 and
                report.get("mtp_depth") == 0, "AR ran with speculation")
    else:
        require(report.get("mtp_enabled") and report.get("mtp_cycles", 0) > 0, "inactive speculative verifier")
        if mode != 1:
            require(report.get("mtp_multi_accept_cycles", 0) > 0, "no cycle accepted two or more tokens")
    ids = report.get("generated_token_ids")
    require(isinstance(ids, list) and len(ids) == N and
            all(type(t) is int and 0 <= t < 262144 for t in ids), "requires exactly 512 Tekken IDs")
    if mode in ("mtp", "ar"):
        require(report.get("dflash2_enabled") is False and report.get("dflash2_cycles") == 0,
                "reference must be independent of DFlash")
    else:
        hybrid = mode in ("hybrid", "hybrid-tree")
        tree = mode in ("tree", "hybrid-tree")
        cycles = report.get("dflash2_cycles", 0)
        native = report.get("dflash2_hybrid_mtp_cycles", 0)
        require(report.get("dflash2_enabled") and report.get("dflash2_hybrid_mtp") is hybrid and
                report.get("dflash2_head") == "q2" and report.get("dflash2_tap") == "next_post" and
                report.get("dflash2_screen_rows") == 262144, "wrong proposer, width or arbiter mode")
        require(cycles + native == report["mtp_cycles"] and (hybrid or native == 0),
                "unaccounted speculative cycles")
        switches = report.get("dflash2_hybrid_switches", 0)
        require(0 <= switches < cycles + native and bool(switches) == bool(cycles and native),
                "inconsistent proposer switches")
        # A whole prompt may stay in a thinking span. Separate pure arms
        # below must actually exercise both DFlash verification layouts.
        require(cycles > 0 or (hybrid and native > 0), "inactive proposer")
        require(report.get("dflash2_graph_replays") == cycles == report.get("dflash2_timed_proposals")
                and (not cycles or (report.get("dflash2_proposal_gpu_ms_mean") or 0) > 0),
                "missing proposal graph or timing")
        if tree:
            require(hybrid or report.get("dflash2_tree_cycles", 0) > 0, "no tree verification")
        else:
            require(report.get("dflash2_tree_cycles") == 0, "unexpected tree verification")
            if isinstance(mode, int):
                at = report.get("dflash2_proposed_at", [])
                require(len(at) == 15 and at[mode-1] > 0 and not any(at[mode:]), "wrong proposal depth")
        roots = report["dflash2_proposed_at"][0]
        accepted = report["dflash2_accepted_at"]
        require(roots == cycles and len(accepted) == 15 and
                0 <= report["dflash2_root_outside_screen"] <= roots - accepted[0] and
                (not roots or abs(report["dflash2_s0"] - accepted[0] / roots) <= 5.1e-7),
                "invalid root acceptance counts")
        if not hybrid and mode != 1:
            require(accepted[1] > 0, "no multi-accept DFlash cycle")
    if mode != "ar":
        require(reference is not None, "missing AR reference")
        for i, (actual, expected) in enumerate(zip(ids, reference, strict=True)):
            require(actual == expected, f"first token mismatch at zero-based index {i}")
    return ids


def check_steps(dump, ids, reference=None):
    """Check all committed tokens, including intermediate accepts and bonuses."""
    steps = dump.get("steps", [])
    k = dump.get("top_k")
    if (dump.get("generated_token_ids") != ids or len(steps) != len(ids) or
            not isinstance(k, int) or k < 5):
        raise ValueError("dump and generated sequence disagree")
    for i, (row, token) in enumerate(zip(steps, ids, strict=True)):
        top = row.get("top_k", [])
        if (row.get("step") != i or row.get("chosen_id") != token or
                not math.isfinite(row["chosen_logprob"]) or len(top) != k or
                len({t for t, _ in top}) != k or any(not math.isfinite(lp) for _, lp in top)):
            raise ValueError(f"invalid logprob record at step {i}")
        if reference is not None and row != reference[i]:
            raise ValueError(f"first AR logprob mismatch at step {i}")
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path("build/m5_engine"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--token-ids-file", type=Path, required=True)
    parser.add_argument("--max-ctx", type=int, default=8192)
    parser.add_argument("--no-suffix", action="store_true", help="disable suffix bypass on all arms")
    args = parser.parse_args()
    base = [args.engine.resolve(), "--model", args.model, "--token-ids-file", args.token_ids_file,
            "--dense-mode", "fp8", "--greedy", "--ignore-eos", "--max-tokens", str(N),
            "--max-ctx", str(args.max_ctx)]
    if args.no_suffix:
        base.append("--no-suffix")
    reference = None
    reference_steps = None
    for mode in ("ar", "mtp", 1, 3, 5, 7, "linear", "tree", "hybrid", "hybrid-tree"):
        with tempfile.TemporaryDirectory(prefix="m5-identity-") as work:
            output = Path(work) / "metrics.json"
            logprobs = Path(work) / "logprobs.json"
            cmd = base + ["--bench-json", output, "--dump-logprobs", logprobs]
            env = os.environ.copy()
            if mode == "ar":
                cmd.extend(["--mtp-depth", "0"])
            elif mode != "mtp":
                cmd.extend(["--dflash2", args.draft, "--dflash2-profile", "--dflash2-draft-len",
                            str(mode) if isinstance(mode, int) else "0"])
                env["SPARKLES_M5_DF2_HYBRID_MTP"] = "1" if mode in ("hybrid", "hybrid-tree") else "0"
                if mode in ("tree", "hybrid-tree"):
                    cmd.append("--dflash2-tree")
            result = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if result.returncode:
                raise SystemExit(f"{mode} engine exited with status {result.returncode}")
            report = json.loads(output.read_text(encoding="utf-8"))
            dump = json.loads(logprobs.read_text(encoding="utf-8"))
        try:
            trace = check_run(report, mode, reference)
            steps = check_steps(dump, trace, reference_steps)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if mode == "ar":
            reference, reference_steps = trace, steps
            print(f"[PASS] native AR reference, {N} tokens and logprob rows", flush=True)
        else:
            detail = "" if mode == "mtp" else (
                f", {report['dflash2_cycles']} proposals, {report['dflash2_screen_rows']} rows, "
                f"{report['dflash2_hybrid_mtp_cycles']} native cycles, {report['dflash2_hybrid_switches']} switches, "
                f"{report['dflash2_proposal_gpu_ms_mean'] or 0:.4f} ms mean, "
                f"s0={report['dflash2_s0'] or 0:.3%}, {report['dflash2_root_outside_screen']} roots outside screen")
            print(f"[PASS] {mode} matches AR on {N} IDs and logprob rows{detail}", flush=True)
    print("EXACT_512 all ten modes", flush=True)


if __name__ == "__main__":
    main()
