#!/usr/bin/env python3
"""Does the checker see every exercise? Two exercises in one unit, one right after the other; the second solution is wrong
on purpose. The checker must run both and report exactly the second one.   uv run tools/test_check_lecture.py"""
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
import os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_lecture as c

EX = """<div class="exercise" data-ex="{id}" data-title="Exercise"><div class="ex-q"><p>Return 2.</p></div>
<script type="text/x-python" class="starter">
def two(): return 0
</script><script type="text/x-python" class="tests">
check("two() is 2", two() == 2, "return 2")
</script><script type="text/x-python" class="solution">
def two(): return {ans}
</script></div>
"""
unit = '<section class="unit py" data-id="cXX-ex" data-title="Two exercises"><h3 class="sub">Two</h3>\n%s</section>'
with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, "01-two.html")
    open(f, "w").write(unit % (EX.format(id="first", ans=2) + EX.format(id="second", ans=3)))
    errs = c.check_file(f, True, {}, c.widget_names())[1]
bad = [e for e in errs if "solution" in e.lower()]
print("\n".join(bad))
assert len(bad) == 1 and "second" in bad[0], "expected exactly one failing solution, the second one"
assert not c.duplicate_widgets(), c.duplicate_widgets()
print("ok: both exercises were run, and no widget name is defined twice")
