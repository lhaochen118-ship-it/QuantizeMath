# CE-02 — worst-case SR caps (T7 v1) grow geometrically along a chain

Found: 16/12/2026, synthetic sweep run 1 (`runs/wave1/synthetic_run1.jsonl`), configurations `int4_sr`.

Symptom (not a violation: the certificate stayed valid): the T7 certificate / observed error ratio had median 806
and maximum 1.3e67 for INT4 SR on long sequential chains (T = 256).

Cause: v1 of `sr_caps` capped the scale of every SR node using the *worst-case* error of its children,
D_post = D_pre + noise(absmax + D_pre). Each node then multiplies the cap by about (1 + sqrt(g)/qmax);
with g = 32 and qmax = 7 that is about 1.8 per node, so 1.8^256 ~ 1e65.

Fix (v2): probabilistic caps through a stopped-martingale construction. The children's errors are bounded
by Ddet + z sqrt(V) on an event of probability >= 1 - delta_caps (union bound over nodes and rows). The
reported failure probability becomes delta + delta_caps. v1 results are kept in `synthetic_run1.jsonl`;
v2 results are in `synthetic_run2.jsonl`.
