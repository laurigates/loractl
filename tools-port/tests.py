#!/usr/bin/env python3
"""Port burn 0.21 test files: pick a plain or autodiff device per function, then erase backends."""
import re, sys, importlib.util
spec = importlib.util.spec_from_file_location("erase", "/tmp/claude-0/s/979642881185/scratchpad/tools/erase.py")
sys.argv, files = [sys.argv[0]], sys.argv[1:]
erase = importlib.util.module_from_spec(spec); spec.loader.exec_module(erase)
AD = re.compile(r"\b(?:AB|AD|Ad)\b|Autodiff<|\.backward\(")
mixed = 0
for p in files:
    raw = open(p).read()
    # only `#[cfg(test)]` tails for src files
    cut = raw.find("#[cfg(test)]") if "/src/" in p or p.startswith("src/") else 0
    if cut < 0: continue
    head, s = raw[:cut], raw[cut:]
    lines = s.split("\n"); out = []
    for i, l in enumerate(lines):
        m = re.match(r"^(\s*)let (\w+)(?:: [^=]+)? = (?:Default::default\(\)|NdArrayDevice::default\(\));$", l)
        if m and "evice" in m[2]:
            j = i
            while j < len(lines) and not re.match(r"^(    )?\}$", lines[j]): j += 1
            body = "\n".join(lines[i+1:j])
            ad = bool(AD.search(body)); plain = bool(re.search(r"\bT?B\b", body))
            if ad and plain: mixed += 1; print("MIXED", p, i + 1)
            l = f"{m[1]}let {m[2]} = cpu_device(){'.autodiff()' if ad else ''};"
        out.append(l)
    s = "\n".join(out)
    s = re.sub(r"::<(?:TB|AB|AD|Ad|Cpu|Inner)>|(?<=\w)<(?:TB|AB|AD|Ad|Cpu|Inner)>", "", s)
    s = re.sub(r"\b((?:Tensor|register|get|remove)(?:::)?<)(?:TB|AB|AD|Ad|Cpu|Inner),\s*", r"\1", s)
    s = erase.run(s)
    s = re.sub(r"(?:\s*///[^\n]*)?\n\s*type (?:B|TB|AB|AD|Ad|Cpu|Inner) = [^;]+;", "", s)
    s = re.sub(r"\n\s*use burn::backend::(?:\{[^}]*\}|NdArray|Autodiff)(?:::\w+)*;", "", s)
    s = re.sub(r"\.into_scalar\(\)\.elem::<(\w+)>\(\)", r".into_scalar::<\1>()", s).replace(".into_scalar().elem()", ".into_scalar()")
    if "cpu_device()" in s and "fn cpu_device" not in s:
        if head: s = re.sub(r"(use super::\*;)", r"\1\n    use crate::cpu_device;", s, count=1)
        else: s = re.sub(r"\n(use )", r"\nuse loractl_core::cpu_device;\n\1", s, count=1)
    if head + s != raw: open(p, "w").write(head + s)
print("mixed", mixed)
