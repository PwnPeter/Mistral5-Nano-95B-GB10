#!/usr/bin/env python3
"""Check M5's CUDA 13.0 conversion subset and optional verbose SM121a build log."""

import argparse
import re
import struct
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


def check_log(path):
    log = path.read_text(errors="replace")
    entries = re.findall(r"Compiling entry function .*? for '(sm_\w+)'", log)
    records = re.findall(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", log)
    if not entries or set(entries) != {"sm_121a"} or len(entries) != len(records):
        raise SystemExit(f"expected verbose sm_121a log, found {len(entries)} entries and {len(records)} reports")
    bad = sum(any(map(int, row)) for row in records)
    warnings = log.count("Local memory used for function")
    if bad or warnings:
        raise SystemExit(f"FAIL {bad}/{len(records)} nonzero stack or spill reports, {warnings} local-memory warnings")
    print(f"PASS all {len(entries)} sm_121a entries have zero stack frames, spill stores and spill loads")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptxas-log", type=Path, help="clean M5-only build with -Xptxas=-v,--warn-on-local-memory-usage")
    args = parser.parse_args()
    check_sources()
    check_widening()
    if args.ptxas_log:
        check_log(args.ptxas_log)
