#!/usr/bin/env python3
"""Broad, resumable offline RLC on/off IR scan over every op dir.

Phase 1 (this script): for each <repo>/<op>/ttir/<hash>/<kernel>.ttir, pick one
variant per kernel name, run ir_gate with RLC off/on (same installed build),
summarize the layout delta, append one row per op to
verification/offline_ir_gate_scan/all_ops_coverage.tsv, then delete the raw
base/new TTGIRs (keep variants/rows/layout_summary/errors).

Usage: python3 repro/scan_all_ops.py [--limit N] [--timeout 600]
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path('/workspace/zl_bench')
RUN = ROOT / 'runs/ppu/full_1201/ab/r1_a'
PYPATH = '/tmp/opencode/pypath'
WORK = Path('/tmp/opencode/scan_all_ops')
BUNDLE = ROOT / 'runs/ppu/full_1201/rlc_regression_evidence'
SCAN = BUNDLE / 'verification/offline_ir_gate_scan'
MASTER = SCAN / 'all_ops_coverage.tsv'
FIELDS = ['repo', 'op', 'kernels', 'variants', 'changed', 'conv_lt0',
          'conv_eq0', 'conv_gt0', 'affected_rows', 'status']


def load_done():
    if not MASTER.exists():
        return set()
    with MASTER.open(newline='') as f:
        return {(r['repo'], r['op']) for r in csv.DictReader(f, delimiter='\t')}


def op_dirs():
    out = []
    for repo in ('main', 'vllm'):
        base = RUN / repo
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if (d / 'ttir').is_dir():
                n = sum(1 for _ in (d / 'ttir').glob('*/*.ttir'))
                out.append((n, repo, d.name))
    # small ops first to maximize coverage; deterministic
    out.sort(key=lambda x: (x[0], x[1], x[2]))
    return out


def build_input(repo, op):
    src = RUN / repo / op / 'ttir'
    dst = WORK / 'inputs' / f'{repo}__{op}'
    if dst.exists():
        shutil.rmtree(dst)
    (dst / 'ttir').mkdir(parents=True)
    first = {}
    for p in sorted(src.glob('*/*.ttir')):
        first.setdefault(p.stem, p)
    for p in first.values():
        d = dst / 'ttir' / p.parent.name
        d.mkdir(parents=True, exist_ok=True)
        (d / p.name).symlink_to(p)
        j = p.with_suffix('.json')
        if j.exists():
            (d / j.name).symlink_to(j)
    rows = RUN / repo / op / 'rows.tsv'
    if rows.exists():
        shutil.copy(rows, dst / 'rows.tsv')
    return dst, len(first)


def run(cmd, timeout):
    try:
        return subprocess.run(cmd, cwd=ROOT, timeout=timeout,
                              capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--timeout', type=int, default=600)
    ap.add_argument('--jobs', type=int, default=8)
    args = ap.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    SCAN.mkdir(parents=True, exist_ok=True)
    if not MASTER.exists():
        with MASTER.open('w', newline='') as f:
            csv.DictWriter(f, fieldnames=FIELDS, delimiter='\t').writeheader()

    done = load_done()
    ops = [x for x in op_dirs() if (x[1], x[2]) not in done]
    if args.limit:
        ops = ops[:args.limit]
    print(f'[scan] todo {len(ops)} ops, done {len(done)}', flush=True)

    for i, (nvar, repo, op) in enumerate(ops, 1):
        tag = f'{repo}/{op}'
        indir, nk = build_input(repo, op)
        out = WORK / 'out' / f'{repo}__{op}'
        if out.exists():
            shutil.rmtree(out)
        print(f'[scan] {i}/{len(ops)} {tag} variants={nvar} kernels={nk}',
              flush=True)
        r = run([sys.executable, 'ir_gate.py', str(indir),
                 '--base', PYPATH, '--new', PYPATH,
                 '--base-env', 'FLAGTREE_RLC_ENHANCE=0',
                 '--new-env', 'FLAGTREE_RLC_ENHANCE=1',
                 '--stage', 'ttgir', '--jobs', str(args.jobs),
                 '--out', str(out)], args.timeout)
        status = 'ok'
        if r is None:
            status = 'timeout'
        elif r.returncode != 0:
            status = 'fail'
        variants = out / 'variants.tsv'
        changed = lt = eq = gt = 0
        arows = set()
        if variants.exists():
            with variants.open(newline='') as f:
                for v in csv.DictReader(f, delimiter='\t'):
                    if v['changed'] != '1':
                        continue
                    changed += 1
                    import re
                    m = re.search(r'ttg\.convert_layout:([+-]?\d+)',
                                  v.get('op_count_diff') or '')
                    d = int(m.group(1)) if m else 0
                    if d < 0:
                        lt += 1
                    elif d > 0:
                        gt += 1
                    else:
                        eq += 1
            rows = out / 'rows.tsv'
            if rows.exists():
                with rows.open(newline='') as f:
                    for row in csv.DictReader(f, delimiter='\t'):
                        if row.get('changed') == '1':
                            arows.add(row.get('row'))
        with MASTER.open('a', newline='') as f:
            csv.DictWriter(f, fieldnames=FIELDS, delimiter='\t').writerow({
                'repo': repo, 'op': op, 'kernels': nk, 'variants': nvar,
                'changed': changed, 'conv_lt0': lt, 'conv_eq0': eq,
                'conv_gt0': gt, 'affected_rows': len(arows), 'status': status,
            })
        # keep summaries, drop raw IR
        for sub in ('base', 'new'):
            shutil.rmtree(out / sub, ignore_errors=True)
        shutil.rmtree(indir, ignore_errors=True)
        print(f'[scan]   -> changed={changed} conv<0={lt} =0={eq} >0={gt} '
              f'rows={len(arows)} {status}', flush=True)


if __name__ == '__main__':
    main()
