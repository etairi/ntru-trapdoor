#!/usr/bin/env python3
"""Checks that the compiled base sampler does not branch on the draw.

The width-3.1 base sampler compares the top 127 bits H of a draw with the top bits H_j of the
entries of `BASE_3_1_192`, in a scan of fixed length (docs/security.md, "Side channels"). The
source has no branch there, but a compiler may add one: an OR of the equalities H = H_j, for
example, compiles to a tree of branches on H. This script builds the library to LLVM IR
(optimized, one codegen unit) and fails if a `switch` has at least four of the H_j among its
cases, or if a conditional branch tests an `icmp` against one of the H_j of at least 2^40 (the
smaller ones also occur as unrelated constants). The comparisons are of 128-bit integers, which
the optimizer may also split into comparisons of their 64-bit halves, so the halves of the H_j
count as entries too. Both are what such a tree looks like before code generation. A check of
the IR, not of the machine code: the code generator may still turn selects into branches, which
this script does not see.

On x86-64 it also reads the machine code and fails if SampPre's functions (SampPre, ffSampling
and the leaf sampler) call the C library's floor or rounding functions. On processors without
SSE4.1 `f64::floor` and `f64::round_ties_even` compile to such calls, whose time depends on the
library (a portable one branches on the exponent of the value), so the sampler takes its floors
and roundings by conversions (`floor_i64` and `rint` in `sampler.rs`).

    python3 tools/sampler_branches.py [--target TRIPLE] [--features LIST]

Run from the repository root. The build goes to `target/sampler-branches/<target>-<features>`.
"""

import argparse
import glob
import os
import re
import subprocess
import sys


def table_tops(path):
    """The top 127 bits of the entries of BASE_3_1_192 (as `sampler.rs` derives them), and the
    two 64-bit halves of each, the nonzero ones."""
    src = open(path).read()
    body = src[src.index("pub const BASE_3_1_192"):]
    body = body[body.index("= [") + 3:]
    body = body[:body.index("];")]
    rows = re.findall(r"\[(0x[0-9a-f]+),\s*(0x[0-9a-f]+),\s*0x[0-9a-f]+\]", body)
    if len(rows) != 41:
        sys.exit(f"expected 41 rows in BASE_3_1_192, found {len(rows)}")
    out = set()
    for high, middle in rows:
        top = (int(high, 16) << 63) | (int(middle, 16) >> 1)
        out |= {top, top >> 64, top & (2**64 - 1)}
    return {t for t in out if t != 0}


def ir_bytes(literal):
    """The bytes of an LLVM string constant (the text between `c\"` and `\"`)."""
    out, i = bytearray(), 0
    while i < len(literal):
        if literal[i] == "\\":
            out.append(int(literal[i + 1:i + 3], 16))
            i += 3
        else:
            out.append(ord(literal[i]))
            i += 1
    return bytes(out)


def table_globals(ir, tops):
    """The names of the constant globals of the IR that hold at least four of the table's
    values, as integers of 64 or 128 bits or in the little-endian bytes of a string constant:
    the tables the base sampler scans."""
    encodings = set()
    for t in tops:
        for width in (8, 16):
            if t < 1 << (8 * width):
                encodings.add(t.to_bytes(width, "little"))
    names = set()
    for m in re.finditer(r"^(@[\w.$\"-]+) = [^\n]*constant [^\n]*$", ir, re.M):
        line = m.group(0)
        vals = {int(v) & (2**128 - 1) for v in re.findall(r"i(?:64|128) (-?\d+)", line)}
        found = len(vals & tops)
        for literal in re.findall(r'c"((?:[^"\\]|\\[0-9A-Fa-f]{2})*)"', line):
            data = ir_bytes(literal)
            found += sum(1 for e in encodings if e in data)
        if found >= 4:
            names.add(m.group(1))
    return names


def loaded_table_branches(fn, globals_):
    """The conditional branches and switches of one function whose condition comes from a
    comparison with a value loaded from one of `globals_`, through a pointer into it (a
    `getelementptr`, a `phi` or a `select` of such pointers, as a rolled loop over the table
    forms them), and boolean operations on such comparisons. Pointer comparisons, the bounds of
    such a loop, do not count."""
    lines = fn.split("\n")
    pointers, values, conditions = set(globals_), set(), set()
    changed = True
    while changed:
        changed = False
        for line in lines:
            m = re.match(r"\s*(%[\w.]+) = (.*)$", line)
            if not m:
                continue
            name, rhs = m.groups()
            operands = set(re.findall(r"(%[\w.]+|@[\w.$\"-]+)", rhs))
            new = None
            if re.match(r"(getelementptr|phi ptr|select i1 [^,]+, ptr)", rhs):
                if operands & pointers and name not in pointers:
                    pointers.add(name)
                    changed = True
                continue
            if rhs.startswith("load ") and re.search(r", ptr (%[\w.]+|@[\w.$\"-]+)", rhs):
                ptr = re.search(r", ptr (%[\w.]+|@[\w.$\"-]+)", rhs).group(1)
                if ptr in pointers:
                    new = values
            elif re.match(r"icmp \w+ i\d+ ", rhs) and operands & values:
                new = conditions
            elif re.match(r"(and|or|xor|select) i1 ", rhs) and operands & conditions:
                new = conditions
            elif re.match(r"(zext|sext|trunc|add|sub|and|or|xor|shl|lshr|ashr|mul|select) ", rhs) and operands & values:
                new = values
            if new is not None and name not in new:
                new.add(name)
                changed = True
    bad = []
    for line in lines:
        m = re.search(r"\bbr i1 (%[\w.]+),", line)
        if m and m.group(1) in conditions:
            bad.append("conditional branch on a comparison with a loaded table entry")
        m = re.search(r"\bswitch i\d+ (%[\w.]+),", line)
        if m and m.group(1) in values:
            bad.append("switch on a loaded table entry")
    return bad


def ir_files(target_dir):
    return glob.glob(os.path.join(target_dir, "**", "ntru_trapdoor-*.ll"), recursive=True)


def asm_files(target_dir):
    return glob.glob(os.path.join(target_dir, "**", "ntru_trapdoor-*.s"), recursive=True)


# The functions of SampPre (mangled names contain the identifiers verbatim), and the C library's
# floor and rounding functions.
SAMP_PRE_FNS = ("samp_pre", "ffsampling", "SamplerZ", "LeafSampler")
LIBM_ROUNDING = r"(floor|ceil|trunc|round|roundeven|rint|nearbyint|lrint|llrint|lround|llround)"


def libm_rounding_calls(asm):
    """(function, callee) for every call or tail jump of SampPre's functions into the C
    library's floor and rounding functions, in x86-64 assembly (AT&T syntax)."""
    found, fn = [], None
    for line in asm.split("\n"):
        m = re.match(r"^(_?[A-Za-z0-9_$.]+):\s*$", line)
        if m and not m.group(1).startswith(".L"):
            fn = m.group(1)
            continue
        m = re.search(r"\b(?:call|jmp)q?\s+\*?" + LIBM_ROUNDING + r"(?:@PLT|@GOTPCREL)?\b", line)
        if m and fn and any(k in fn for k in SAMP_PRE_FNS):
            found.append((fn, m.group(1)))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", help="target triple (default: the host)")
    ap.add_argument("--features", default="", help="cargo features, e.g. simd")
    args = ap.parse_args()

    tops = table_tops("src/tables.rs")
    config = f"{args.target or 'host'}-{args.features.replace(',', '+') or 'default'}"
    target_dir = os.path.join("target", "sampler-branches", config)
    cmd = ["cargo", "rustc", "--quiet", "--locked", "--release", "--lib"]
    if args.target:
        cmd += ["--target", args.target]
    if args.features:
        cmd += ["--features", args.features]
    cmd += ["--", "--emit", "llvm-ir,asm", "-C", "codegen-units=1"]
    subprocess.run(cmd, check=True, env={**os.environ, "CARGO_TARGET_DIR": target_dir})
    # A fresh build emits nothing new: its IR file from the last build is that of these sources.
    files = sorted(ir_files(target_dir), key=os.path.getmtime)
    if not files:
        sys.exit(f"no IR file under {target_dir}")
    ir = open(files[-1]).read()

    bad = []
    # The scan's comparisons take the entries as constants where the optimizer unrolls it, and
    # as loads from a table global where it does not: both are checked.
    globals_ = table_globals(ir, tops)
    for fn in re.split(r"\ndefine ", ir)[1:]:
        name = re.search(r"@(\S+?)\(", fn.split("\n", 1)[0])
        name = name.group(1) if name else "?"
        # Switches with entries among their cases.
        for width, cases in re.findall(
            r"switch i(64|128) [^,]+, label %[^\s]+ \[(.*?)\]", fn, re.S
        ):
            mask = 2 ** int(width) - 1
            vals = {int(v) & mask for v in re.findall(r"i(?:64|128) (-?\d+), label", cases)}
            if len(vals & tops) >= 4:
                bad.append(f"{name}: switch with {len(vals & tops)} table entries among its cases")
        # Conditional branches on a comparison with an entry.
        defs = {}
        for m in re.finditer(
            r"^\s*(%[\w.]+) = icmp \w+ i(64|128) ([^,]+), ([^\s,]+)", fn, re.M
        ):
            mask = 2 ** int(m.group(2)) - 1
            ops = {m.group(3).strip(), m.group(4).strip()}
            consts = {int(o) & mask for o in ops if re.fullmatch(r"-?\d+", o)}
            defs[m.group(1)] = consts
        for m in re.finditer(r"br i1 (%[\w.]+),", fn):
            if {c for c in defs.get(m.group(1), set()) if c >= 2**40} & tops:
                bad.append(f"{name}: conditional branch on a comparison with a table entry")
        # Branches on comparisons with entries loaded from the table (a rolled scan).
        for b in loaded_table_branches(fn, globals_):
            bad.append(f"{name}: {b}")
    target = args.target or subprocess.run(
        ["rustc", "-vV"], capture_output=True, text=True, check=True
    ).stdout.split("host: ")[1].split()[0]
    if target.startswith("x86_64"):
        asm = sorted(asm_files(target_dir), key=os.path.getmtime)
        if not asm:
            sys.exit(f"no assembly file under {target_dir}")
        for fn, callee in libm_rounding_calls(open(asm[-1]).read()):
            bad.append(f"{fn}: calls the C library's {callee}")
    where = f"{args.target or 'host'}{', features ' + args.features if args.features else ''}"
    if bad:
        print(f"side channels in the compiled sampler ({where}):")
        for b in sorted(set(bad)):
            print("  " + b)
        sys.exit(1)
    extra = ", no rounding call in SampPre" if target.startswith("x86_64") else ""
    print(
        f"no branch on the base draw's table entries{extra} ({where}, "
        f"{len(globals_)} table globals read)"
    )


if __name__ == "__main__":
    main()
