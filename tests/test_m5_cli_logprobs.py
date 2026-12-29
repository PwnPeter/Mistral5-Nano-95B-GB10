#!/usr/bin/env python3
"""Exercise the actual CLI logprob writer across multi-token acceptance.

The independent reference reads FP32 logits at explicit absolute positions.
Only aggregate results leave the temporary directory.
"""
import argparse
from array import array
import json
import math
from pathlib import Path
import subprocess
import tempfile

from test_m5_greedy_identity import check_steps
from test_logprob_vectors import run_engine_for_prompts_batch


def run(cmd):
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def test_cli(engine, parity, root):
    fixture = root / "fixture"
    run([parity, "--write-cli-fixture", fixture])
    subprocess.run([parity.with_name("test_m5_tree_gdp"), "--fixture-layers", fixture], check=True)
    prompt = [1, 17, 42, 99, 55, 88, 123, 77]
    tokens = root / "ids"
    tokens.write_text(",".join(map(str, prompt)))
    n, vocab, k = 96, 1040, 20
    base = [engine, "--model", fixture, "--dense-mode", "bf16", "--token-ids-file", tokens,
            "--greedy", "--ignore-eos", "--max-ctx", "256", "--prefill-chunk", "128", "--no-suffix"]
    ref = None
    for depth in (0, 3):
        report, dump = root / "metrics", root / "logprobs"
        run(base + ["--max-tokens", str(n), "--mtp-depth", str(depth), "--no-mtp-adaptive",
                    "--bench-json", report, "--dump-logprobs", dump, "--logprobs-top-k", str(k)])
        meta = json.loads(report.read_text())
        ids = meta["generated_token_ids"]
        if len(ids) != n or not meta["vision_enabled"] or meta["vision_fp8"]:
            raise ValueError("need a complete run with BF16 Pixtral")
        if not depth and (meta["mtp_enabled"] or meta["mtp_cycles"]):
            raise ValueError("unexpected speculative AR reference")
        if depth and (not meta["mtp_enabled"] or meta["mtp_multi_accept_cycles"] < 1):
            raise ValueError("no multi-token acceptance in CLI trace")
        ref = check_steps(json.loads(dump.read_text()), ids, ref)

    # Exercise the actual load-once vector harness. Interleave another
    # context before reusing the reference prompt to test session reset.
    dumps, _ = run_engine_for_prompts_batch(
        engine, "m5", fixture,
        [("ar", prompt), ("spec", prompt), ("other", prompt[::-1]), ("again", prompt)], n, k,
        ["--dense-mode", "bf16", "--ignore-eos", "--max-ctx", "256", "--prefill-chunk", "128",
         "--no-suffix", "--mtp-depth", "3", "--no-mtp-adaptive"],
        case_overrides={"ar": {"no_mtp": True}})
    for name in ("ar", "spec", "again"):
        check_steps(dumps[name], ids, ref)
    other = dumps["other"]
    if len(other["generated_token_ids"]) != n or check_steps(other, other["generated_token_ids"]) == ref:
        raise ValueError("the independent batch case must produce a distinct complete trace")
    print("[PASS] Four load-once batch cases with AR, speculation and session reset")

    tokens.write_text(",".join(map(str, prompt + ids[:-1])))
    out = root / "logits"
    pos = range(len(prompt) - 1, len(prompt) - 1 + n)
    run(base + ["--max-tokens", "0", "--mtp-depth", "0", "--eval-positions",
                ",".join(map(str, pos)), "--dump-logits", out])
    logits = array("f")
    logits.frombytes(out.read_bytes())
    if len(logits) != n*vocab:
        raise ValueError("incomplete FP32 logits")
    for i, step in enumerate(ref):
        row = logits[i*vocab:(i+1)*vocab]
        maximum = max(row)
        norm = maximum + math.log(math.fsum(math.exp(x - maximum) for x in row))
        best = sorted(range(vocab), key=lambda t: -row[t])[:k]
        if best != [t for t, _ in step["top_k"]]:
            raise ValueError(f"wrong top-K at position {i}")
        for t, lp in step["top_k"] + [[ids[i], step["chosen_logprob"]]]:
            if abs(row[t] - norm - lp) > 0.00000051:
                raise ValueError(f"logprob refers to wrong row at position {i}")
    print(f"[PASS] CLI AR/MTP dumps, {n} explicit FP32 positions, "
          f"{meta['mtp_multi_accept_cycles']} multi-accept cycles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--parity", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="m5-cli-") as work:
        test_cli(args.engine.resolve(), args.parity.resolve(), Path(work))
