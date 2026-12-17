"""Count every certificate check and violation across research/cassq/runs (stdout)."""
import glob, json, os
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "cassq", "runs")
tot = viol = 0
lines = []
for p in sorted(glob.glob(os.path.join(ROOT, "**", "*.jsonl"), recursive=True)):
    n = v = 0
    for l in open(p):
        r = json.loads(l)
        n += r.get("n_checks", 0) + r.get("checks", 0) + r.get("y_checks", 0)
        v += r.get("violations", 0) + r.get("y_violations", 0)
        if r.get("violations_best") is not None:  # Wave 5 A4: second (H_mode=best) certificate on the same checks
            n += r["n_checks"]; v += r["violations_best"]
        if "t3_violations" in r:
            n += 24; v += r["t3_violations"]       # one T3 check per head (24 heads) per (window, layer, quant)
    if n:
        lines.append(f"{os.path.relpath(p, ROOT)}: checks={n} violations={v}")
        tot += n; viol += v
print("\n".join(lines))
print(f"TOTAL checks={tot} violations={viol}")
