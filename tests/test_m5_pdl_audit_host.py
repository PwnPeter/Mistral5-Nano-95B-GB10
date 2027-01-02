#!/usr/bin/env python3
"""Host-only static PDL coherence audit for Mistral 5 Nano/Flash SM121 CUDA kernels.

Verifies zero non-coherent (.nc / __ldg / raw const __restrict__) reads of dynamic
producer-written activation, KV-cache, route-scratch, or WY-scratch buffers across
PDL-coupled M5 kernels (PDL-01 .. PDL-08), including negative self-tests.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def strip_comments(src: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.DOTALL)


def extract_function_body(src: str, name: str) -> str:
    clean = strip_comments(src)
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", clean):
        # Skip calls or forward declarations; find the matching ')' then check for '{' before ';'.
        paren_depth = 0
        end_sig = -1
        for i in range(m.end() - 1, len(clean)):
            if clean[i] == "(":
                paren_depth += 1
            elif clean[i] == ")":
                paren_depth -= 1
                if paren_depth == 0:
                    end_sig = i + 1
                    break
        if end_sig < 0:
            continue
        tail = clean[end_sig : end_sig + 256]
        brace_rel = tail.find("{")
        semi_rel = tail.find(";")
        if brace_rel < 0 or (semi_rel >= 0 and semi_rel < brace_rel):
            continue
        brace = end_sig + brace_rel
        depth = 0
        for i in range(brace, len(clean)):
            ch = clean[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return clean[brace : i + 1]
    raise AssertionError(f"function definition {name!r} not found")


def check_pdl_helper_uses_ca(src: str, name: str) -> None:
    body = strip_comments(extract_function_body(src, name))
    if "ld.global.nc" in body:
        raise AssertionError(f"{name}: forbidden ld.global.nc in coherent PDL helper")
    if "ld.global.ca." not in body:
        raise AssertionError(f"{name}: expected explicit ld.global.ca.* in coherent PDL helper")


def check_rw_ef_helper_non_nc(src: str, name: str) -> None:
    body = strip_comments(extract_function_body(src, name))
    if "ld.global.nc" in body or "__ldg(" in body:
        raise AssertionError(f"{name}: forbidden .nc/__ldg in coherent RW evict_first helper")
    if "ld.global.L1::no_allocate" not in body:
        raise AssertionError(f"{name}: expected coherent ld.global.L1::no_allocate")


def check_no_pattern(body: str, pattern: str, label: str) -> None:
    m = re.search(pattern, body)
    if m:
        raise AssertionError(f"{label}: matched forbidden pattern {pattern!r} -> {m.group(0)!r}")


def check_has_pattern(body: str, pattern: str, label: str) -> None:
    if not re.search(pattern, body):
        raise AssertionError(f"{label}: missing required coherent pattern {pattern!r}")


def audit_repo(repo: Path) -> None:
    m5_common = (repo / "src/models/m5/m5_common.cuh").read_text()
    sm121 = (repo / "src/core/sm121_primitives.cuh").read_text()
    attn = (repo / "src/models/m5/kernels_attn.cu").read_text()
    moe = (repo / "src/models/m5/kernels_moe.cu").read_text()
    gdp = (repo / "src/models/m5/kernels_gdp.cu").read_text()
    prefill = (repo / "src/models/m5/kernels_prefill.cu").read_text()
    core = (repo / "src/models/m5/kernels_core.cu").read_text()
    mtp = (repo / "src/models/m5/m5_mtp.cu").read_text()
    df_kern = (repo / "src/models/m5/m5_df_kernels.cuh").read_text()

    # PDL-01: Coherent PDL load helpers emit explicit ld.global.ca.* and never .nc.
    for fn in (
        "m5_pdl_ld_u4",
        "m5_pdl_ld_f4",
        "m5_pdl_ld_f2",
        "m5_pdl_ld_u2",
        "m5_pdl_ld_u32",
        "m5_pdl_ld_i32",
        "m5_pdl_ld_f32",
        "m5_pdl_ld_bf16",
    ):
        check_pdl_helper_uses_ca(m5_common, fn)
    for fn in ("pdl_load_dep_f4", "pdl_load_dep_f32"):
        check_pdl_helper_uses_ca(sm121, fn)
    for fn in ("m5_pdl_ld_u32", "m5_pdl_ld_u2", "m5_pdl_ld_u4"):
        check_pdl_helper_uses_ca(prefill, fn)
    for fn in (
        "gdp_ld_coh_u16",
        "gdp_ld_coh_u32",
        "gdp_ld_coh_u2",
        "gdp_ld_coh_f2",
        "gdp_ld_coh_f4",
    ):
        check_pdl_helper_uses_ca(gdp, fn)
    for fn in (
        "m5_pdl_ld_u8",
        "m5_pdl_ld_bf16",
        "m5_pdl_ld_u2",
        "m5_pdl_ld_i32",
        "m5_pdl_ld_u32",
        "m5_pdl_ld_u4",
        "mqa_ld_256b_ca",
        "m5_pdl_ld_f4_pipe",
        "m5_pdl_ld_f32_pipe",
        "m5_pdl_ld_u4_pipe",
        "m5_pdl_ld_u2_pipe",
        "m5_pdl_ld_u16_pipe",
        "m5_pdl_ld_i32_pipe",
    ):
        check_pdl_helper_uses_ca(attn, fn)

    # PDL-02: RW evict_first streaming helpers are strictly non-.nc.
    for fn in ("m5_pdl_ld_rw_ef_u4", "m5_pdl_ld_rw_ef_256b"):
        check_rw_ef_helper_non_nc(m5_common, fn)

    # PDL-03: Direct producer-dependent attention/SDSA/MQA kernels.
    b = strip_comments(extract_function_body(attn, "k_sdsa_score_decode_fp8_d128"))
    check_no_pattern(b, r"ld_evict_first_u4\s*\(\s*&k_pool_u4", "k_sdsa_score_decode_fp8_d128")
    check_has_pattern(b, r"m5_pdl_ld_rw_ef_u4\s*\(\s*&k_pool_u4", "k_sdsa_score_decode_fp8_d128")

    b = strip_comments(extract_function_body(attn, "k_sdsa_score_verify_grouped_fp8_d128_qmma_bf16"))
    check_no_pattern(b, r"m5_ld_evict_first_256b\s*\(\s*&k_pool_u4", "k_sdsa_score_verify_grouped_fp8_d128_qmma_bf16")
    check_has_pattern(b, r"m5_pdl_ld_rw_ef_256b\s*\(\s*&k_pool_u4", "k_sdsa_score_verify_grouped_fp8_d128_qmma_bf16")

    for fn in ("k_sdsa_score_rows_fp8_d128_qmma_v2", "k_sdsa_score_rows_fp8_d128_qmma_v2_chunk"):
        b = strip_comments(extract_function_body(attn, fn))
        check_no_pattern(b, r"m5_ld_evict_first_256b\s*\(\s*src\b", fn)
        check_has_pattern(b, r"m5_pdl_ld_rw_ef_256b\s*\(\s*src\b", fn)

    b = strip_comments(extract_function_body(attn, "k_nope_mqa_prefill_hmma_sparse_d256"))
    check_no_pattern(b, r"__ldg\s*\(\s*&[kv]_pool_u4", "k_nope_mqa_prefill_hmma_sparse_d256")
    check_has_pattern(b, r"m5_pdl_ld_u4\s*\(\s*&k_pool_u4", "k_nope_mqa_prefill_hmma_sparse_d256")
    check_has_pattern(b, r"m5_pdl_ld_u4\s*\(\s*&v_pool_u4", "k_nope_mqa_prefill_hmma_sparse_d256")

    for fn in (
        "k_nope_mqa_prefill_hmma_sparse_d256_3cta",
        "k_nope_mqa_prefill_hmma_sparse_union_g2_d256",
        "k_nope_mqa_prefill_mq2_p2t_v2_fp8_d256",
    ):
        b = strip_comments(extract_function_body(attn, fn))
        check_no_pattern(b, r"__ldg\s*\([^)]*[kv]_scale_pool", fn)
        check_has_pattern(b, r"m5_pdl_ld_f4\s*\(\s*&k_scale_pool", fn)
        check_has_pattern(b, r"m5_pdl_ld_f4\s*\(\s*&v_scale_pool", fn)

    b = strip_comments(extract_function_body(attn, "k_nope_mqa_verify_v2_ldm_d256"))
    check_no_pattern(b, r"__ldg\s*\(\s*&(?:k_pool_u2|v_pool_u2|k_sc_f|v_sc_f)", "k_nope_mqa_verify_v2_ldm_d256")
    check_no_pattern(b, r"__ldg\s*\([^)]*\bq_in\b", "k_nope_mqa_verify_v2_ldm_d256")
    check_has_pattern(b, r"m5_pdl_ld_u2_pipe\s*\(\s*&k_pool_u2", "k_nope_mqa_verify_v2_ldm_d256")
    check_has_pattern(b, r"m5_pdl_ld_u4\s*\([^)]*\bq_in\b", "k_nope_mqa_verify_v2_ldm_d256")

    b = strip_comments(extract_function_body(attn, "k_nope_mqa_decode_merge_split_u4_d256"))
    check_has_pattern(b, r"m5_pdl_ld_f2\s*\(\s*&g_mqa_v2_ml", "k_nope_mqa_decode_merge_split_u4_d256")

    # PDL-04: MoE acc/route/down consumers.
    b = strip_comments(extract_function_body(moe, "k_m5_moe_acc_f32_to_bf16_rmsnorm_768"))
    check_has_pattern(b, r"m5_pdl_ld_f32\s*\(\s*&acc\[", "k_m5_moe_acc_f32_to_bf16_rmsnorm_768")
    check_no_pattern(b, r"__float2bfloat16_rn\s*\(\s*acc\[", "k_m5_moe_acc_f32_to_bf16_rmsnorm_768")

    for fn in ("k_m5_reduce_routes", "k_m5_reduce_routes_norm"):
        b = strip_comments(extract_function_body(moe, fn))
        check_has_pattern(b, r"m5_pdl_ld_bf16\s*\(\s*g_m5_route_out", fn)
        check_has_pattern(b, r"m5_pdl_ld_i32\s*\(\s*ids", fn)

    b = strip_comments(extract_function_body(moe, "dot_expert_2rows"))
    check_no_pattern(b, r"reinterpret_cast<const uint4\*>\(x_global\)\[", "dot_expert_2rows")
    check_no_pattern(b, r":\s*x_global\[", "dot_expert_2rows")
    check_has_pattern(b, r"m5_pdl_ld_u4", "dot_expert_2rows")
    check_has_pattern(b, r"m5_pdl_ld_bf16\s*\(\s*x_global", "dot_expert_2rows")

    # PDL-05: GDP finish WY scratch consumer.
    b = strip_comments(extract_function_body(gdp, "k_gdp_finish_prefill"))
    check_no_pattern(b, r"reinterpret_cast<const float[24]\*>\s*\(\s*d_(?:ssq_last|Z)", "k_gdp_finish_prefill")
    check_has_pattern(b, r"gdp_ld_coh_f2\s*\(\s*d_ssq_last", "k_gdp_finish_prefill")
    check_has_pattern(b, r"gdp_ld_coh_f4\s*\(\s*d_Z", "k_gdp_finish_prefill")

    # PDL-06: All 6 prefill quantizers.
    for fn in ("k_m5_quant_bf16_to_mxfp8", "k_m5_quant_bf16_to_nvfp4_2term", "k_m5_quant_bf16_to_nvfp4_1term"):
        b = strip_comments(extract_function_body(prefill, fn))
        check_no_pattern(b, r"\bm5_ld_evict_first_256b\s*\(", fn)
        check_no_pattern(b, r"\bld_evict_first_u4\s*\(", fn)
        check_no_pattern(b, r"const uint4 u[01]\s*=\s*src\[", fn)
        check_has_pattern(b, r"m5_pdl_ld_rw_ef_256b\s*\(", fn)

    b = strip_comments(extract_function_body(prefill, "k_m5_layernorm_quant_bf16_to_mxfp8_2pass"))
    check_no_pattern(b, r"__bfloat162float\s*\(\s*row_in\[", "k_m5_layernorm_quant_bf16_to_mxfp8_2pass")
    check_has_pattern(b, r"m5_pdl_ld_bf16\s*\(\s*row_in", "k_m5_layernorm_quant_bf16_to_mxfp8_2pass")

    for fn in ("k_m5_quant_x_mxfp4_2term", "k_m5_quant_x_mxfp4_1term"):
        b = strip_comments(extract_function_body(prefill, fn))
        check_no_pattern(b, r"src_u4\[\d\]", fn)
        check_has_pattern(b, r"m5_pdl_ld_u4\s*\(\s*src_u4", fn)

    # PDL-07: MTP rescore, DF2 refine, core fallback linear.
    b = strip_comments(extract_function_body(mtp, "mtp_q2_topk_rescore_split_kernel"))
    check_no_pattern(b, r"\bmtp_ld_nc_128b\b", "mtp_q2_topk_rescore_split_kernel")
    check_has_pattern(b, r"m5_pdl_ld_u4\s*\(", "mtp_q2_topk_rescore_split_kernel")

    b = strip_comments(extract_function_body(df_kern, "refine"))
    check_no_pattern(b, r"s_x\[v\]\s*=\s*x_u4\[v\]", "m5_df_kernels::refine")
    check_has_pattern(b, r"m5_pdl_ld_u4\s*\(\s*x_u4", "m5_df_kernels::refine")

    b = strip_comments(extract_function_body(core, "k_linear_bf16_tm"))
    check_no_pattern(b, r"xv_base\[", "k_linear_bf16_tm")
    check_no_pattern(b, r"x_base\[", "k_linear_bf16_tm")
    check_has_pattern(b, r"m5_pdl_ld_u4\s*\(\s*xv_base", "k_linear_bf16_tm")


def run_negative_self_tests() -> None:
    """PDL-08: Prove the audit catches synthetic .nc and raw-load regressions."""
    def expect_fail(fn, *args):
        try:
            fn(*args)
        except AssertionError:
            return
        raise SystemExit(f"FAIL negative self-test did not trigger for {fn.__name__}")

    expect_fail(check_pdl_helper_uses_ca, 'void f(const void* p){ asm volatile("ld.global.nc.u32 %0,[%1];"); }', "f")
    expect_fail(check_pdl_helper_uses_ca, 'void f(const void* p){ asm volatile("ld.global.u32 %0,[%1];"); }', "f")
    expect_fail(check_rw_ef_helper_non_nc, 'void g(const void* p){ asm volatile("ld.global.nc.L1::no_allocate.v4.u32"); }', "g")
    expect_fail(check_no_pattern, "k = __ldg(&k_pool_u2[0]);", r"__ldg\s*\(\s*&k_pool_u2", "neg-ldg")
    expect_fail(check_no_pattern, "r = __float2bfloat16_rn(acc[i]);", r"__float2bfloat16_rn\s*\(\s*acc\[", "neg-acc")
    expect_fail(check_no_pattern, "s_x[v] = x_u4[v];", r"s_x\[v\]\s*=\s*x_u4\[v\]", "neg-refine")


def main() -> int:
    run_negative_self_tests()
    audit_repo(REPO)
    print("PASS M5 PDL coherence static audit (PDL-01..PDL-08, 0 non-coherent dynamic reads, negative self-tests OK)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
