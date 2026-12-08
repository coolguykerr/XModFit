"""Single subprocess runner over every XModJointFit test harness.

    python tests/run_all.py [--quick] [--only SUBSTR] [--timeout SECONDS]
                            [--dir DIR ...] [--registry PATH]

Each harness runs in its own process (own interpreter, cwd=ROOT), its full output goes
to tests/_logs/<path with / as __>.log, and a table of status / seconds / interpreter /
note is printed. A timed-out harness has its whole process tree killed.

Statuses: PASS, FAIL, SKIP (exit 77 or --quick), TIMEOUT, KNOWN-FAIL,
KNOWN-FAIL NOW PASSES. Exit code 1 if any FAIL or TIMEOUT, 2 if --only matched no
harness, else 0.

A harness that exits 0 (or 77, SKIP) but whose log contains a Python traceback is FAIL,
with a note. pyqtgraph replaces sys.excepthook when xmodfit is imported, so an exception
raised in a Qt slot (signal handler, timer, cell edit) is printed and swallowed and the
process still exits 0; the log scan is what catches it. It also covers child processes
that print to the inherited stderr. A multiprocessing.Pool worker's exception is pickled
back to the parent and is seen only if the parent prints it (or dies of it).

Registry entry keys (all optional): interp ('cmc-py39' | 'cmcars'), external (str),
slow (bool), known (str: expected to fail), smoke (bool: assertion-free script),
timeout (int seconds), expected_tracebacks (True, or an exception type name, optionally
module-qualified in the log, that every traceback in the log must end with: the harness
prints one on purpose; the row note counts the allowed tracebacks).
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(ROOT, 'tests', '_logs')

INTERPS = {
    'cmc-py39': 'C:/Users/kerr/.conda/envs/cmc-py39/python.exe',
    'cmcars': 'C:/Users/kerr/AppData/Local/anaconda3/envs/cmcars/python.exe',
}

REGISTRY = {
    'validate_xpr.py': {
        'external': 'XPR-main/test_data, sibling of the repo',
        'interp': 'cmcars', 'slow': True,
        # its Julia warm-up and corpus runs exceed the default (WS1 final review)
        'timeout': 1500},
    # validate_fastscan.py Part B needs the Julia/XPR backend (see its header).
    'validate_fastscan.py': {'slow': True, 'interp': 'cmcars'},
    # Needs the REAL xraydb (spec 32, audit P5.2/P5.4): selects XLayers, XLayersPDB,
    # XFNTR_Plus and GIXOS in the GUI; also the fresh-env smoke test of SETUP.md.
    'validate_model_selection.py': {'interp': 'cmcars'},

    # --- recovered harnesses (P-3b) ---
    # repro_backend, repro_raw, repro_tab, test_gui_construct: assert via tests.harness
    # since the audit-gap fixes (W0.3), so they are no longer registered smoke.
    # Diagnostic probe of what does and does not pickle; documents, does not assert.
    'tests/recovered/test_pickle_fit.py': {'smoke': True},
    # Timing printout; a speed assertion would be machine-dependent.
    'tests/recovered/test_autocorr_window.py': {'smoke': True},
    # exercises XLayersPDB_dev_smooth, retired under D1; goes when WS1/B8 removes that variant
    'tests/recovered/compare_models.py': {'smoke': True, 'slow': True, 'timeout': 900},
    'tests/recovered/test_joint_abort.py': {
        'slow': True, 'timeout': 900,
        # It aborts a running MCMC on purpose. emcee's _FunctionWrapper prints the
        # traceback of the AbortFitException raised in the log-prob before re-raising
        # it, so these tracebacks are the expected path. Any other exception still fails.
        'expected_tracebacks': 'AbortFitException'},
    # smoke-shaped: prints fit diagnostics, asserts nothing (tests/recovered/README.md)
    'tests/recovered/smoke_fit.py': {'smoke': True},
    'tests/recovered/check_aproj.py': {
        'smoke': True, 'interp': 'cmcars',
        'external': 'XPR-main/test_data, sibling of the repo'},
    'tests/recovered/test_xpr_stage1.py': {
        'interp': 'cmcars', 'external': 'XPR-main/test_data, sibling of the repo'},
    'tests/recovered/test_xpr_fitting.py': {
        'interp': 'cmcars', 'external': 'XPR-main/test_data, sibling of the repo',
        'slow': True, 'timeout': 900},
    'tests/recovered/test_gui_listing.py': {'interp': 'cmcars'},

    # WS3 Task 14: the joint-fit library on the real TIM3 files (Data/) and the
    # bilayer bundle (outside the repo); exits 77 when the TIM3 files are absent.
    'validate_joint_library_real.py': {'external': 'bilayer bundle and TIM3 files',
                                       'slow': True},

    # WS6 (spec 34): joint MCMC under the covariance, pools, seeding, reporting. Each runs
    # real spawn pools and short emcee chains (several minutes).
    'validate_ws6_scope.py': {'slow': True, 'timeout': 1500},
    'validate_ws6_sampling.py': {'slow': True, 'timeout': 1500},
    'validate_ws6_seeding.py': {'slow': True, 'timeout': 2400},
    'validate_ws6_reporting.py': {'slow': True, 'timeout': 1500},
}

DEFAULT_TIMEOUT = 600
TRACEBACK = 'Traceback (most recent call last)'


def log_path(rel):
    return os.path.join(LOG_DIR, rel.replace('/', '__') + '.log')


def _exception_line(lines, i):
    """The exception line that ends the traceback whose header is lines[i].

    It is the first non-blank line after the frames at the header's OWN
    indentation: frame ('File ...'), code and caret lines sit deeper, so a
    traceback embedded in an indented message is read correctly. A line
    indented less than the header ends the block with no exception line ('?')."""
    hdr = lines[i]
    ind = hdr[:len(hdr) - len(hdr.lstrip())]
    for nxt in lines[i + 1:]:
        if not nxt.strip():
            continue
        if not nxt.startswith(ind):
            return '?'
        rest = nxt[len(ind):]
        if rest[:1] in (' ', '\t'):
            continue                      # a frame, code or caret line
        return rest.strip()
    return '?'


def _allowed(exc, allowed):
    """True if exception line `exc` is allowed by a registry expected_tracebacks
    value: True allows anything; a str must be the exception TYPE (optionally
    module-qualified), not merely appear in the message."""
    if allowed is True:
        return True
    if not isinstance(allowed, str) or not allowed:
        return False
    return re.match(r'^(?:[\w.]+\.)?%s(?::|$)' % re.escape(allowed), exc) is not None


def traceback_problem(log, allowed=None):
    """Scan a harness log for Python tracebacks.

    Returns (problem, n_allowed). problem is None if every traceback is allowed by
    the registry's expected_tracebacks, else a short note naming the first
    offending exception line. n_allowed counts the tracebacks that were allowed."""
    try:
        with open(log, 'rb') as fh:
            raw = fh.read()
    except OSError:
        return None, 0
    # harnesses run with PYTHONIOENCODING=utf-8; a child that wrote UTF-16 (BOM) is decoded too
    bom16 = raw[:2] in (b'\xff\xfe', b'\xfe\xff')
    text = raw.decode('utf-16' if bom16 else 'utf-8', 'replace')
    if TRACEBACK not in text:
        return None, 0
    lines = text.splitlines()
    n_tb = n_ok = 0
    for i, ln in enumerate(lines):
        if TRACEBACK not in ln:
            continue
        n_tb += 1
        exc = _exception_line(lines, i)
        if not _allowed(exc, allowed):
            return ('traceback in log, exit code overridden (traceback #%d): %s'
                    % (n_tb, exc[:100])), n_ok
        n_ok += 1
    return None, n_ok


def discover(dirs):
    if dirs:
        pats = [os.path.join(d, '*.py') for d in dirs]
    else:
        pats = [os.path.join(ROOT, 'validate_*.py'),
                os.path.join(ROOT, 'tests', 'recovered', '*.py'),
                os.path.join(ROOT, 'tests', 'test_*.py')]
    found = set()
    for p in pats:
        p = p if os.path.isabs(p) else os.path.join(ROOT, p)
        for f in glob.glob(p):
            found.add(os.path.relpath(f, ROOT).replace(os.sep, '/'))
    return sorted(found)


def run_one(rel, interp, timeout):
    """Run one harness. Returns (status_core, seconds) with status_core in
    PASS/FAIL/SKIP/TIMEOUT."""
    os.makedirs(LOG_DIR, exist_ok=True)
    log = log_path(rel)
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen', PYTHONIOENCODING='utf-8')
    t0 = time.time()
    with open(log, 'wb') as fh:
        proc = subprocess.Popen(
            [INTERPS[interp], os.path.join(ROOT, rel)], cwd=ROOT, env=env,
            stdout=fh, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill', '/T', '/F', '/PID', str(proc.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:      # taskkill failed: do not hang the suite
                proc.kill()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
            return 'TIMEOUT', time.time() - t0
    secs = time.time() - t0
    return ('PASS' if rc == 0 else 'SKIP' if rc == 77 else 'FAIL'), secs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--quick', action='store_true',
                    help='skip slow entries and entries with an external requirement')
    ap.add_argument('--only', metavar='SUBSTR')
    ap.add_argument('--timeout', type=int, default=None,
                    help='per-harness timeout in seconds (default %d; overrides '
                         'registry timeouts)' % DEFAULT_TIMEOUT)
    ap.add_argument('--dir', action='append', metavar='DIR')
    ap.add_argument('--registry', metavar='PATH')
    args = ap.parse_args(argv)

    registry = REGISTRY
    if args.registry:
        with open(args.registry, encoding='utf-8') as f:
            registry = json.load(f)

    rows = []
    n_bad = 0
    now_pass = []
    for rel in discover(args.dir):
        if args.only and args.only not in rel:
            continue
        ent = registry.get(rel, {})
        interp = ent.get('interp', 'cmc-py39')
        notes = []
        if ent.get('smoke'):
            notes.append('smoke')
        if ent.get('external'):
            notes.append('external: ' + ent['external'])
        if ent.get('slow'):
            notes.append('slow')
        if args.quick and (ent.get('slow') or ent.get('external')):
            rows.append((rel, 'SKIP', 0.0, interp, 'quick; ' + '; '.join(notes)))
            continue
        timeout = args.timeout or ent.get('timeout') or DEFAULT_TIMEOUT
        print('running %s ...' % rel, flush=True)
        status, secs = run_one(rel, interp, timeout)
        if status in ('PASS', 'SKIP'):    # a skip after a swallowed exception is a FAIL
            tb, n_ok = traceback_problem(log_path(rel), ent.get('expected_tracebacks'))
            if tb:
                status = 'FAIL'
                notes.append(tb)
            elif n_ok:
                notes.append('%d allowed traceback%s' % (n_ok, '' if n_ok == 1 else 's'))
        if ent.get('known'):
            notes.append('known: ' + ent['known'])
            if status == 'PASS':
                status = 'KNOWN-FAIL NOW PASSES'
                now_pass.append(rel)
            elif status in ('FAIL', 'TIMEOUT'):
                status = 'KNOWN-FAIL'
        if status in ('FAIL', 'TIMEOUT'):
            n_bad += 1
        rows.append((rel, status, secs, interp, '; '.join(notes)))

    if args.only and not rows:
        print('no harness matched --only %r' % args.only)
        return 2

    print()
    print('%-22s %8s  %-8s  %-50s %s' % ('status', 'seconds', 'interp', 'harness', 'note'))
    for rel, status, secs, interp, note in rows:
        print('%-22s %8.1f  %-8s  %-50s %s' % (status, secs, interp, rel, note))
    counts = {}
    for r in rows:
        counts[r[1]] = counts.get(r[1], 0) + 1
    print()
    print('summary: ' + ', '.join('%d %s' % (v, k) for k, v in sorted(counts.items())))
    for rel in now_pass:
        print('NOTE: %s is registered known-failing but now passes; remove its '
              'registry entry.' % rel)
    return 1 if n_bad else 0


if __name__ == '__main__':
    sys.exit(main())
