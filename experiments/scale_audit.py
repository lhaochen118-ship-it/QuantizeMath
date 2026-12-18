"""Read only the stored evidence."""

import numpy as np
from schur_audit import read


def audit():
    c = np.asarray(read("circle")["rows"])
    np.testing.assert_array_equal(c[:, 0], np.arange(1, 65))
    gaps = np.arctan(1 / (2 * c[:, 0] - 1))
    assert np.max(abs(gaps - c[:, 1])) < 5.1e-16 and c[:, 3].max() < 1e-11
    np.testing.assert_allclose(c[:, 2], 4 * np.sin(gaps / 8) ** 2, rtol=1e-12)
    print("circle", len(c) * 17, c[:, 3].max())
    s = read("scale")
    assert (
        s["sha"] == "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796"
    )
    rows = {(v["layer"], v["mode"]): v for v in s["rows"]}
    assert len(rows) == 12
    gains = []
    for i in (0, 5, 10, 15, 20, 27):
        a, b = rows[i, "R"], rows[i, "J"]
        assert a["size"] == b["size"] == 15 + 512 * 48 * 15
        assert a["stats"]["ids"] == 512 * 48 and b["stats"]["ids"] == 48
        gains.append(1 - np.array(a["mse"]) / b["mse"])
        print(i, gains[-1] * 100)
    print("positive", (np.array(gains) > 0).sum(), np.median(gains) * 100)
    t = read("gemv")
    assert len(t["rows"]) == 12
    for mode in ["R", "J"]:
        times = []
        for row in t["rows"]:
            if row["mode"] != mode:
                continue
            assert max(row["errors"].values()) < 1e-5
            assert row["size"] == 15 + row["m"] * row["d"] * 117 // 256
            assert all(len(x) == 31 for x in row["ns"].values())
            stats = (
                np.array(
                    [
                        np.percentile(row["ns"][k], [50, 90])
                        for k in ("dense", "scalar", "avx")
                    ]
                )
                / 1e6
            )
            print(mode, row["model"], row["i"], stats.round(4).tolist())
            times.append(stats[:, 0])
        t0, t1, t2 = np.array(times).T
        print(
            mode,
            "avx vs dense",
            sum(t2 < t0),
            np.median(t0 / t2),
            "avx vs scalar",
            sum(t2 < t1),
            np.median(t1 / t2),
        )
    print("maximum error", max(max(r["errors"].values()) for r in t["rows"]))

    v = read("vbmi")
    assert v["cpu"] == t["cpu"]
    for mode in ("R", "J"):
        ratios = []
        for a, b in zip(t["rows"], v["rows"], strict=True):
            if a["mode"] != mode:
                continue
            assert a["sha"] == b["sha"] and b["errors"]["vbmi"] < 1e-5
            dt = np.percentile(b["ns"]["vbmi"], [50, 90])
            ratios.append([np.median(a["ns"][k]) / dt[0] for k in ("dense", "avx")])
            print(mode, a["model"], a["i"], dt * 1e-6)
        print(mode, (np.array(ratios) > 1).sum(0), np.median(ratios, axis=0))


if __name__ == "__main__":
    audit()
