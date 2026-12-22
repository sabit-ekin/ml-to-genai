# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==1.26.4", "scipy==1.12.0", "scikit-learn==1.4.2"]
# ///
"""Check the Playgrounds' algorithms (site/js/play/*-algo.js) against closed forms and reference libraries.

    uv run tools/check_playgrounds.py              # every lab that has tests
    uv run tools/check_playgrounds.py classify     # one lab

Each lab's algorithm file has no DOM, so node can load it. A lab's tests live in
tools/play_tests/test_<slug>.py: functions named test_* that get a bridge `js` and return nothing
(they raise AssertionError with a message when a check fails). js(code) runs `code` in node with
A = the lab's algorithm module and M = site/js/play/pgmath.js; the code ends by assigning `out`,
which comes back as Python data (JSON). The math the Inspector shows is read from these same objects.
"""
import importlib.util, json, os, subprocess, sys, glob, time, traceback
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAY = os.path.join(ROOT, "site", "js", "play")


def bridge(slug):
    algo = os.path.join(PLAY, f"{slug}-algo.js")
    def js(code):
        script = (f"const A = require({json.dumps(algo)}); const M = require({json.dumps(os.path.join(PLAY, 'pgmath.js'))});\n"
                  "let out;\n" + code + "\nprocess.stdout.write(JSON.stringify(out, (k, v) => (typeof v === 'number' && !isFinite(v) ? String(v) : v)));")
        r = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise AssertionError("node failed:\n" + r.stderr[-2000:])
        return json.loads(r.stdout)
    return js


MODS = {}


def load(f):
    if f not in MODS:
        spec = importlib.util.spec_from_file_location("t_" + os.path.basename(f)[5:-3], f)
        MODS[f] = importlib.util.module_from_spec(spec); spec.loader.exec_module(MODS[f])
    return MODS[f]


def one(job):
    """run one test in a worker process: its name, the error message (None when it passes) and the seconds it took"""
    f, slug, name = job
    t = time.time()
    try:
        getattr(load(f), name)(bridge(slug))
        return slug, name, None, time.time() - t
    except Exception as e:
        return slug, name, str(e) if isinstance(e, AssertionError) else traceback.format_exc(), time.time() - t


def main():
    want = sys.argv[1:]
    files = [(f, os.path.basename(f)[5:-3]) for f in sorted(glob.glob(os.path.join(ROOT, "tools", "play_tests", "test_*.py")))]
    jobs = [(f, slug, n) for f, slug in files if not want or slug in want for n in sorted(dir(load(f))) if n.startswith("test_")]
    total, failed, times = len(jobs), 0, []
    workers = max(1, min(8, (os.cpu_count() or 2) // 2))          # half of the cores at most
    with ProcessPoolExecutor(workers) as pool:                     # results come back in the order of the jobs
        for slug, name, msg, sec in pool.map(one, jobs):
            failed += msg is not None
            times.append((sec, f"{slug}.{name}"))
            print(f"  ok    {slug}.{name}" if msg is None else f"  FAIL  {slug}.{name}: {msg}", flush=True)
    print("\nslowest: " + ", ".join(f"{n} {s:.0f} s" for s, n in sorted(times, reverse=True)[:3]))
    print(f"{total - failed} of {total} checks passed")
    sys.exit(1 if failed or not total else 0)


if __name__ == "__main__":
    main()
