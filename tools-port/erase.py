#!/usr/bin/env python3
"""Mechanical burn 0.21 -> 0.22 backend erasure over Rust files given as arguments."""
import re, sys

BACK = r"(?:B|AB|TB|IB|G|AB::InnerBackend|B::InnerBackend|<B as AutodiffBackend>::InnerBackend|G<AB::InnerBackend>|NdArray|Autodiff<NdArray>)"
BOUND = r"(?:burn::tensor::backend::)?(?:Autodiff|Quant)?Backend(?:\s*\+\s*(?:Autodiff|Quant)?Backend)?"

def run(s):
    s = re.sub(rf"<\s*(?:B|AB|IB|G): {BOUND}\s*>", "", s)
    s = re.sub(rf"(<\s*(?:'a,\s*)?)(?:B|AB|IB|G): {BOUND},\s*", r"\1", s)
    s = re.sub(rf"<'a, (?:B|AB): {BOUND}>", "<'a>", s)
    for _ in range(3):
        s = re.sub(rf"\b(Tensor(?:::)?<)\s*{BACK},\s*", r"\1", s)
        s = re.sub(rf"\b(register|get|remove|ModuleSnapshot|grad_remove)((?:::)?)<{BACK},\s*", r"\1\2<", s)
    s = re.sub(rf"::<{BACK}>", "", s)
    s = re.sub(rf"(\w)<{BACK}>", r"\1", s)
    s = re.sub(r"&(?:B|AB|TB)::Device\b", "&Device", s)
    s = re.sub(r"\b(?:B|AB|TB)::Device\b", "Device", s)
    s = re.sub(r"\b(?:B|AB|TB)::seed\(\s*&?(\w+),\s*", r"\1.seed(", s)
    s = re.sub(r"use burn::tensor::\{Tensor, backend::(?:Autodiff)?Backend\};", "use burn::tensor::{Device, Tensor};", s)
    s = re.sub(r"use burn::tensor::backend::[^;]+;", "use burn::tensor::Device;", s)
    return s

for p in sys.argv[1:]:
    a = open(p).read(); b = run(a)
    if a != b: open(p, "w").write(b)
