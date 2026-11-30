#!/usr/bin/env python3
"""Static AST audit for Neuron SDK 2.32/2.33 NKI compatibility in `trnrt/kernels/*.py`.

Checks:
  1. Non-constant `nc_matmul` `accumulate=` expressions or mixed `accumulate=` modes on one PSUM root (`[NCC_ILMM003]`).
  2. Direct calls to inner functions inside `@nki.jit` kernels (SDK 2.32 allows inner functions only as loop bodies).
  3. Comprehensions / generator expressions (`ListComp`, `DictComp`, `SetComp`, `GeneratorExp`) inside `@nki.jit`.

Use `--strict-covex` to enforce 0 violations across all COVEX-authored kernels while reporting frozen upstream ones.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
COVEX_KERNELS = frozenset(
    {
        "ffn_half_dedupe.py",
        "dsa_satwfc_dedupe.py",
        "mk_kda_moe_layer.py",
        "cc_world_sbuf.py",
        "moe_ep32.py",
        "moe_ep_fp8.py",
        "kda_verify_q3.py",
        "dsa_verify_union_q3.py",
    }
)


def _dst_root(node: ast.AST | None) -> str | None:
    while isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dst_root(node.value)}.{node.attr}"
    return None


def _is_nc_matmul(call: ast.Call) -> bool:
    f = call.func
    return isinstance(f, ast.Attribute) and f.attr == "nc_matmul"


def _acc_kind(call: ast.Call) -> tuple[str, str | None]:
    for kw in call.keywords:
        if kw.arg == "accumulate":
            val = kw.value
            if isinstance(val, ast.Constant) and isinstance(val.value, bool):
                return ("const_true" if val.value else "const_false"), None
            return "non_constant", ast.unparse(val)
    return "omitted", None


def _is_nki_jit(node: ast.FunctionDef) -> bool:
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Attribute) and target.attr == "jit":
            return True
        if isinstance(target, ast.Name) and target.id == "jit":
            return True
    return False


def scan_file(path: Path) -> list[dict[str, Any]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    findings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if _is_nki_jit(node):
            inner_defs = {
                sub.name for sub in ast.walk(node) if isinstance(sub, ast.FunctionDef) and sub is not node
            }
            if inner_defs:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in inner_defs:
                        findings.append(
                            {
                                "file": path.name,
                                "function": node.name,
                                "line": sub.lineno,
                                "dst": sub.func.id,
                                "reason": f"direct_inner_function_call: {sub.func.id}",
                            }
                        )
            for sub in ast.walk(node):
                if isinstance(sub, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
                    comp_kind = type(sub).__name__
                    findings.append(
                        {
                            "file": path.name,
                            "function": node.name,
                            "line": sub.lineno,
                            "dst": comp_kind,
                            "reason": f"nki_jit_comprehension: {comp_kind}",
                        }
                    )
        by_dst: dict[str, set[str]] = {}
        dst_lines: dict[str, list[int]] = {}
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call) or not _is_nc_matmul(sub):
                continue
            dst_node = next((kw.value for kw in sub.keywords if kw.arg == "dst"), sub.args[0] if sub.args else None)
            dst = _dst_root(dst_node) or "<unknown>"
            kind, expr = _acc_kind(sub)
            if kind == "non_constant":
                findings.append(
                    {
                        "file": path.name,
                        "function": node.name,
                        "line": sub.lineno,
                        "dst": dst,
                        "reason": f"non_constant_accumulate: {expr}",
                    }
                )
            by_dst.setdefault(dst, set()).add(kind)
            dst_lines.setdefault(dst, []).append(sub.lineno)
        for dst, kinds in sorted(by_dst.items()):
            real_kinds = kinds - {"non_constant"}
            if len(real_kinds) > 1 or ("const_true" in real_kinds and "const_false" in real_kinds):
                findings.append(
                    {
                        "file": path.name,
                        "function": node.name,
                        "line": dst_lines[dst][0],
                        "dst": dst,
                        "reason": f"mixed_accumulate_modes: {sorted(kinds)}",
                    }
                )
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--strict-covex", action="store_true", help="Exit 1 if any COVEX kernel has an NCC_ILMM003 issue")
    parser.add_argument("--strict-all", action="store_true", help="Exit 1 if any kernel in trnrt/kernels/ has an issue")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    kdir = REPO_ROOT / "trnrt" / "kernels"
    covex_findings: list[dict[str, Any]] = []
    upstream_findings: list[dict[str, Any]] = []
    for path in sorted(kdir.glob("*.py")):
        hits = scan_file(path)
        if path.name in COVEX_KERNELS:
            covex_findings.extend(hits)
        else:
            upstream_findings.extend(hits)

    summary = {
        "covex_kernels_checked": sorted(COVEX_KERNELS),
        "covex_violations": len(covex_findings),
        "upstream_violations": len(upstream_findings),
        "covex_findings": covex_findings,
        "upstream_findings": upstream_findings,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"COVEX kernels violations: {len(covex_findings)} (checked {len(COVEX_KERNELS)} files)")
        for f in covex_findings:
            print(f"  [COVEX] {f['file']}:{f['line']} {f['function']} dst={f['dst']} -> {f['reason']}")
        print(f"Frozen upstream kernels violations: {len(upstream_findings)}")

    if args.strict_all and (covex_findings or upstream_findings):
        return 1
    if args.strict_covex and covex_findings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
