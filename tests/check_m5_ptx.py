#!/usr/bin/env python3
"""Check M5's CUDA 13.0 conversion subset plus optional PTXAS and linked CUDA resource reports."""

import argparse
import re
import struct
import subprocess
from pathlib import Path


# Join adjacent C++ literals, including across comments and line splices.
# Looking at lines in isolation can miss a mnemonic split between two strings.
TOKEN = re.compile(
    r'//[^\n]*|/\*.*?\*/|'
    r'R"(?P<tag>[^\s()\\]{0,16})\((?P<raw>.*?)\)(?P=tag)"|'
    r'"(?P<quoted>(?:[^"\\]|\\.)*)"|'
    r"'(?:[^'\\\n]|\\.)*'|(?P<other>\S+?)",
    re.DOTALL,
)
FORBIDDEN = re.compile(r"\bcvt(?:\.[a-z0-9_]+)*\.bf16x2\.e(?:4m3|5m2|2m1)x2\b")


def forbidden_offset(source):
    source = source.replace("\\\n", "")
    parts = []
    start = None
    for m in TOKEN.finditer(source):
        if m["other"] or m[0].startswith("'"):
            if parts and FORBIDDEN.search("".join(parts)):
                return start
            parts.clear()
            start = None
        elif m["quoted"] is not None or m["raw"] is not None:
            if start is None:
                start = m.start()
            parts.append(m["quoted"] if m["quoted"] is not None else m["raw"])
    if parts and FORBIDDEN.search("".join(parts)):
        return start
    return None


def check_sources():
    repo = Path(__file__).resolve().parents[1]
    forbidden = "cvt.rn.bf16x2." + "e4m3x2"
    assert forbidden_offset('// "' + forbidden + '"') is None
    assert forbidden_offset('asm("cvt.rn." /* split */ "bf16x2.e2m1x2 %0");') is not None
    assert forbidden_offset('asm(R"ptx(' + forbidden + ' %0)ptx");') is not None
    files = 0
    for root in (repo / "src", repo / "tests"):
        for path in root.rglob("*"):
            if path.suffix not in {".cu", ".cuh", ".h", ".cpp", ".hpp", ".cc", ".c"}:
                continue
            files += 1
            source = path.read_text()
            offset = forbidden_offset(source)
            if offset is not None:
                line = source[:offset].count("\n") + 1
                raise SystemExit(f"{path}:{line} requires a newer PTX conversion")
    if not files:
        raise SystemExit("missing engine sources")
    print(f"PASS RAW_PTX91_SITES=0 across {files} C/C++ and CUDA files")


def check_widening():
    # Finite E4M3 and E2M1 have exact half and BF16 representations.
    for e, m, bias in ((4, 3, 7), (2, 1, 1)):
        mask = (1 << (e + m)) - 1
        for code in range(2 * (mask + 1)):
            mag = code & mask
            if e == 4 and mag == mask:  # Both E4M3 NaNs
                continue
            exponent, mantissa = divmod(mag, 1 << m)
            value = (int(exponent != 0) + mantissa / (1 << m)) * 2.0 ** (max(exponent, 1) - bias)
            if code > mask:
                value = -value
            half = struct.unpack("<e", struct.pack("<e", value))[0]
            word = struct.pack("<f", value)
            if struct.pack("<f", half) != word or word[:2] != bytes(2):
                raise SystemExit(f"inexact widening for E{e}M{m} code {code}")
    print("PASS exact widening of all 270 finite E4M3 and E2M1 codes including signed zeros")


def check_log(path, arch="sm_121a"):
    log = path.read_text(errors="replace")
    entries = re.findall(r"Compiling entry function .*? for '(sm_\w+)'", log)
    records = re.findall(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", log)
    if not entries or set(entries) != {arch} or len(entries) != len(records):
        raise SystemExit(f"expected verbose {arch} log, found {len(entries)} entries and {len(records)} reports")
    bad = sum(any(map(int, row)) for row in records)
    warnings = log.count("Local memory used for function")
    if bad or warnings:
        raise SystemExit(f"FAIL {bad}/{len(records)} nonzero stack or spill reports, {warnings} local-memory warnings")
    print(f"PASS all {len(entries)} {arch} entries have zero stack frames, spill stores and spill loads")


def check_linked(directory, arch, cuobjdump):
    """Count every copy of a function in the shipping binaries and M5 GPU tests."""
    total = 0
    for name in ("sparkles_server", "m5_engine", "test_m5_parity", "test_m5_tree_gdp",
                 "test_m5_dflash2_attn", "test_m5_df_q2"):
        binary = directory / name
        def dump(option):
            return subprocess.run([cuobjdump, option, str(binary)], check=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout

        report = dump("--dump-resource-usage")
        targets = set(re.findall(r"^arch = (\S+)", report, re.MULTILINE))
        if targets != {arch}:
            raise SystemExit(f"{binary} expected {arch}, found {sorted(targets)}")
        functions = re.findall(r"^ +Function (.+):$", report, re.MULTILINE)
        records = re.findall(r"^ +REG:\d+ STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", report, re.MULTILINE)
        if not functions or len(functions) != len(records):
            raise SystemExit(f"{binary} found {len(functions)} functions and {len(records)} reports")
        for func, (stack, local) in zip(functions, records):
            if int(stack) or int(local):
                raise SystemExit(f"{binary} {func} uses STACK={stack}, LOCAL={local}")
        if re.search(r"^PTX file\s+\d+", dump("--list-ptx"), re.MULTILINE):
            raise SystemExit(f"{binary} contains embedded PTX")
        print(f"PASS {name} has {len(records)} {arch} functions, STACK=LOCAL=0")
        total += len(records)
    print(f"PASS {total} linked function instances, no embedded PTX")


def validate_pdl_ops(family, binary, name, ops):
    def require(condition, why):
        if not condition:
            raise SystemExit(f"{binary} {name} {why}")

    if family == "dflash2_conv":
        require("PREEXIT" in ops, "missing PDL launch_dependents")
        sig = ops.index("PREEXIT")
        require(any(op.startswith("STG.") for op in ops[sig + 1:]),
                "folded conv_pre8_split4 signal did not precede output stores")
        return

    if family == "prefill_quant":
        require(not any(".CONSTANT" in op for op in ops),
                "prefill MXFP8 quantizer must not emit LDG.CONSTANT on dynamic activation X")
        require(any(op.startswith("LDG.E") and (".128" in op or ".256" in op) for op in ops),
                "prefill MXFP8 quantizer missing coherent vectorized LDG.E load of X")
        require("ACQBULK" in ops and "PREEXIT" in ops, "missing PDL wait/signal in prefill quantizer")
        require(ops.index("ACQBULK") < ops.index("PREEXIT"),
                "prefill quantizer PREEXIT preceded ACQBULK")
        return

    require("ACQBULK" in ops, "missing dependency wait")
    wait = ops.index("ACQBULK")
    last_wait = max(i for i, op in enumerate(ops) if op == "ACQBULK")
    before, after = ops[:wait], ops[wait + 1:]
    after_last = ops[last_wait + 1:]
    if family == "core":
        require(sum(".256" in op for op in before) == 2, "expected two early weight loads before ACQBULK")
        require(not any(".128" in op for op in before) and bool(after)
                and after[0].startswith("LDG.E") and ".128" in after[0] and ".CONSTANT" not in after[0],
                "activation vector is missing or precedes the wait")
        require(not any(".128" in op and ".CONSTANT" in op for op in after),
                "core activation loads after ACQBULK must not use LDG.E.128.CONSTANT")
        require("PREEXIT" in after, "missing PDL launch_dependents")
    elif family == "core_r1":
        require(sum(".256" in op for op in before) >= 1, "expected early ROWS_PER_W=1 weight load before ACQBULK")
        require(not any(".128" in op for op in before),
                "core_r1 activation vector precedes ACQBULK")
        require(not any(".128" in op and ".CONSTANT" in op for op in after),
                "core_r1 activation loads after ACQBULK must not use LDG.E.128.CONSTANT")
        require(any(op.startswith("LDG.E") and ".128" in op and ".CONSTANT" not in op for op in after),
                "core_r1 missing coherent LDG.E.128 activation load after ACQBULK")
        require("PREEXIT" in after, "missing PDL launch_dependents")
    elif family == "prefill":
        # Predicated cache-hinted and normal forms of the same W transfer.
        require(before == ["UTMALDG.2D"] * 2 and after[:1] == ["UTMALDG.2D"],
                "unexpected first W/X TMA sequence")
        if "ILb0ELb0ELb1ELb1E" in name:
            require("PREEXIT" in after and any(op.startswith("STG.") for op in after) and
                    after.index("PREEXIT") < next(i for i, op in enumerate(after) if op.startswith("STG.")),
                    "packed ReLU2 signal did not precede the epilogue stores")
    elif family == "attn":
        # One wait is on the out-of-range return path. Check the main path too.
        copies = [i for i, op in enumerate(ops) if op.startswith("LDGSTS.")]
        require(copies and min(copies) > last_wait
                and ops.count("DEPBAR.LE") >= 3, "missing sparse K/V copy pipeline or waits")
    elif family == "dflash2_proj":
        require(any(".256" in op for op in before), "expected hoisted tile-0 NVFP4 weight load before ACQBULK")
        require(not any(op.startswith("LDGSTS.") for op in before) and
                any(op.startswith("LDGSTS.") for op in after),
                "activation LDGSTS preceded ACQBULK or is missing")
    elif family == "sdsa_decode":
        # Independent idx_q prologue may load before last_wait (overlapped with KV write).
        # Producer-written idx_k_pool and idx_k_scale_pool must load coherently strictly after last_wait.
        require(not any(".128" in op and ".CONSTANT" in op for op in after_last),
                "SDSA decode idx_k_pool load after ACQBULK must not use LDG.E.128.CONSTANT")
        require(any(op.startswith("LDG.E") and ".128" in op and ".CONSTANT" not in op for op in after_last),
                "SDSA decode missing coherent LDG.E.128 load of idx_k_pool after ACQBULK")
        require(any(op in ("LDG.E", "LDG.E.STRONG.SM") for op in after_last),
                "SDSA decode missing coherent LDG.E load of idx_k_scale_pool after ACQBULK")
    elif family == "sdsa_verify_qmma":
        require(not any(".256" in op and ".CONSTANT" in op for op in ops),
                "SDSA verify idx_k_pool load must not use LDG.E.256.CONSTANT")
        require(not any(op.startswith("LDG.E") and ".256" in op for op in ops[:last_wait]),
                "SDSA verify dynamic 256-bit activation load must not precede ACQBULK")
        require(any(op.startswith("LDG.E") and ".256" in op and ".CONSTANT" not in op for op in after_last),
                "SDSA verify missing coherent LDG.E.256 load of idx_k_pool after ACQBULK")
    elif family == "moe_acc_rmsnorm":
        require("PREEXIT" in after_last, "missing PDL launch_dependents after ACQBULK")
        sig = last_wait + 1 + after_last.index("PREEXIT")
        require(not any(".CONSTANT" in op for op in ops[:sig]),
                "MoE acc_scratch load before PREEXIT must not use LDG.CONSTANT")
        require(any(op.startswith("LDG.E") and ".CONSTANT" not in op for op in ops[last_wait + 1:sig]),
                "MoE acc_scratch missing coherent LDG.E load between ACQBULK and PREEXIT")
    elif family == "gdp_finish":
        require(not any(".128" in op and ".CONSTANT" in op for op in ops),
                "GDP finish d_Z load must not use LDG.E.128.CONSTANT")
        require(not any((".64" in op or ".128" in op) and ".CONSTANT" in op for op in after_last),
                "GDP finish d_ssq_last/d_Z loads after ACQBULK must not use LDG.CONSTANT")
        require(any(op.startswith("LDG.E") and ".64" in op and ".CONSTANT" not in op for op in after_last),
                "GDP finish missing coherent LDG.E.64 load of d_ssq_last after ACQBULK")
        require(any(op.startswith("LDG.E") and ".128" in op and ".CONSTANT" not in op for op in after_last),
                "GDP finish missing coherent LDG.E.128 load of d_Z after ACQBULK")
    else:
        require(not before and len(after) >= 2 and all(op in ("LDG.E", "LDG.E.STRONG.SM") for op in after[:2]),
                "unexpected router loads")


def check_pdl_rules_self_test():
    def expect_reject(family, ops):
        try:
            validate_pdl_ops(family, "synthetic.o", family, ops)
        except SystemExit:
            return
        raise SystemExit(f"FAIL check_pdl self-test accepted invalid {family} ops: {ops}")

    # Positive cases
    validate_pdl_ops("core", "s.o", "f", ["LDG.E.256", "LDG.E.256", "ACQBULK", "LDG.E.128.STRONG.SM", "PREEXIT"])
    validate_pdl_ops("core_r1", "s.o", "f", ["LDG.E.256", "ACQBULK", "LDG.E.128.STRONG.SM", "PREEXIT"])
    validate_pdl_ops("moe", "s.o", "f", ["ACQBULK", "LDG.E.STRONG.SM", "LDG.E.STRONG.SM", "PREEXIT"])
    validate_pdl_ops("sdsa_decode", "s.o", "f", ["LDG.E.128.CONSTANT", "ACQBULK", "LDG.E.NA.128", "LDG.E.STRONG.SM", "PREEXIT"])
    validate_pdl_ops("sdsa_verify_qmma", "s.o", "f", ["ACQBULK", "LDG.E.256", "PREEXIT"])
    validate_pdl_ops("moe_acc_rmsnorm", "s.o", "f", ["ACQBULK", "LDG.E.STRONG.SM", "PREEXIT", "LDG.E.CONSTANT", "STG.E"])
    validate_pdl_ops("gdp_finish", "s.o", "f", ["LDG.E.64.CONSTANT", "ACQBULK", "LDG.E.64", "LDG.E.128", "PREEXIT"])
    validate_pdl_ops("prefill_quant", "s.o", "f", ["LDG.E.256", "STG.E.128", "ACQBULK", "PREEXIT"])

    # Negative counterexamples (hoisted .CONSTANT, pre-wait dynamic loads, missing d_ssq_last, reversed barriers)
    expect_reject("core", ["LDG.E.256", "LDG.E.256", "ACQBULK", "LDG.E.128.CONSTANT", "PREEXIT"])
    expect_reject("core_r1", ["LDG.E.256", "ACQBULK", "LDG.E.128.CONSTANT", "PREEXIT"])
    expect_reject("moe", ["ACQBULK", "LDG.E.CONSTANT", "LDG.E.STRONG.SM", "PREEXIT"])
    expect_reject("sdsa_decode", ["LDG.E.128.CONSTANT", "ACQBULK"])
    expect_reject("sdsa_decode", ["ACQBULK", "LDG.E.128.CONSTANT", "LDG.E.STRONG.SM"])
    expect_reject("sdsa_decode", ["ACQBULK", "LDG.E.NA.128"])
    expect_reject("sdsa_verify_qmma", ["LDG.E.256.CONSTANT", "ACQBULK"])
    expect_reject("sdsa_verify_qmma", ["ACQBULK", "LDG.E.256.CONSTANT"])
    expect_reject("sdsa_verify_qmma", ["LDG.E.256", "ACQBULK", "LDG.E.256"])
    expect_reject("moe_acc_rmsnorm", ["LDG.E.CONSTANT", "ACQBULK", "PREEXIT"])
    expect_reject("moe_acc_rmsnorm", ["ACQBULK", "LDG.E.CONSTANT", "PREEXIT"])
    expect_reject("gdp_finish", ["LDG.E.128.CONSTANT", "ACQBULK"])
    expect_reject("gdp_finish", ["ACQBULK", "LDG.E.64.CONSTANT", "LDG.E.128"])
    expect_reject("gdp_finish", ["ACQBULK", "LDG.E.128"])
    expect_reject("prefill_quant", ["LDG.E.256", "PREEXIT", "ACQBULK"])
    expect_reject("prefill_quant", ["LDG.E.256.CONSTANT", "ACQBULK", "PREEXIT"])
    print("PASS PDL SASS validator self-tests (8 positive + 16 negative cases)")


def check_pdl(directory, cuobjdump):
    """Inspect CUDA 13.0 SM121a instruction order. This does not execute a graph."""
    families = {
        "core": (directory / "models" / "m5" / "kernels_core.o",
                 r"k_nano_qkv_mxfp8ILi[468]E|k_linear_mxfp8_tm_smemILi[468]ELi8ELi2ELb[01]ELb[01]E", 12, True),
        "core_r1": (directory / "models" / "m5" / "kernels_core.o",
                    r"k_linear_mxfp8_tm_smemILi[3468]ELi8ELi1ELb[01]ELb[01]E", 12, True),
        "prefill": (directory / "models" / "m5" / "kernels_prefill.o",
                    r"k_m5_mxfp8_omma_tma_128t_128x128x64I", 7, True),
        "attn": (directory / "models" / "m5" / "kernels_attn.o",
                 r"k_nope_mqa_verify_pair_ldm_d256ILb1ELb0E", 1, True),
        "moe": (directory / "models" / "m5" / "kernels_moe.o",
                r"k_m5_ordered_routesILj[123]E", 3, True),
        "dflash2_proj": (directory / "models" / "m5" / "m5_dflash2.o",
                         r"project_splitkILj(?:8|16)ELj[34]ELj[24]E", 6, False),
        "dflash2_conv": (directory / "models" / "m5" / "m5_dflash2.o",
                         r"conv_pre8_split4E", 1, True),
        "sdsa_decode": (directory / "models" / "m5" / "kernels_attn.o",
                        r"k_sdsa_score_decode_fp8_d128I", 1, False),
        "sdsa_verify_qmma": (directory / "models" / "m5" / "kernels_attn.o",
                             r"k_sdsa_score_verify_grouped_fp8_d128_qmma_bf16I", 1, False),
        "moe_acc_rmsnorm": (directory / "models" / "m5" / "kernels_moe.o",
                            r"k_m5_moe_acc_f32_to_bf16_rmsnorm_768E", 1, True),
        "gdp_finish": (directory / "models" / "m5" / "kernels_gdp.o",
                       r"k_gdp_finish_prefillE", 1, True),
        "prefill_quant": (directory / "models" / "m5" / "kernels_prefill.o",
                          r"k_m5_quant_bf16_to_mxfp8E", 1, True),
    }
    opcode = re.compile(r"\b(ACQBULK|PREEXIT|LDG\.E[.\w]*|LDGSTS[.\w]*|STG\.E[.\w]*|UTMALDG\.2D|DEPBAR\.LE)\b")
    for family, (binary, pattern, expected, exact) in families.items():
        found = {}
        forbidden_full = []
        # Stream cuobjdump output. Only keep the selected memory instructions.
        with subprocess.Popen([cuobjdump, "--dump-sass", str(binary)], stdout=subprocess.PIPE,
                              text=True) as proc:
            selected = None
            for line in proc.stdout:
                if "Function : " in line:
                    name = line.partition("Function : ")[2].strip()
                    if family == "core" and re.search(r"k_linear_mxfp8_tm_smem.*ELb[01]ELb[01]ELb1E", name):
                        forbidden_full.append(name)
                    selected = found.setdefault(name, []) if re.search(pattern, name) else None
                elif selected is not None:
                    op = opcode.search(line)
                    if op:
                        selected.append(op[0])
            if proc.wait():
                raise SystemExit(f"cuobjdump failed for {binary}")
        if forbidden_full:
            raise SystemExit(f"{binary} unexpectedly instantiated excluded FULL=true tile kernels: {forbidden_full}")
        if (exact and len(found) != expected) or (not exact and len(found) < expected):
            raise SystemExit(f"{binary} expected {'exactly ' if exact else '>='}{expected} {family} variants, found {len(found)}")
        for name, ops in found.items():
            validate_pdl_ops(family, binary, name, ops)
        print(f"PASS {family} instruction order in {len(found)} SM121a variants")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptxas-log", type=Path, help="clean M5-only build with -Xptxas=-v,--warn-on-local-memory-usage")
    parser.add_argument("--arch", choices=("sm_121a", "sm_120a"), default="sm_121a")
    parser.add_argument("--build-dir", type=Path, help="directory with the two engines and all four CUDA tests")
    parser.add_argument("--cuobjdump", default="cuobjdump")
    parser.add_argument("--check-pdl", action="store_true", help="inspect CUDA 13.0 SM121a schedule in M5 objects")
    args = parser.parse_args()
    if args.check_pdl and (not args.build_dir or args.arch != "sm_121a"):
        parser.error("--check-pdl requires --build-dir and --arch sm_121a")
    check_sources()
    check_widening()
    check_pdl_rules_self_test()
    if args.ptxas_log:
        check_log(args.ptxas_log, args.arch)
    if args.build_dir:
        check_linked(args.build_dir, args.arch, args.cuobjdump)
    if args.check_pdl:
        check_pdl(args.build_dir, args.cuobjdump)
