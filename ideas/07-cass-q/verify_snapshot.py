"""Audit historical JSONL from a pinned Git object. Never run a model or change branches."""
import json
import statistics
import subprocess
from pathlib import Path

REV = "67ee02b25884668a0eb2f361cabcbea710b64a88"
PREFIX = "research/cassq/runs/"


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def load():
    paths = git("ls-tree", "-r", "--name-only", REV, "--", PREFIX).splitlines()
    return {p[len(PREFIX):]: [json.loads(x) for x in git("show", REV + ":" + p).splitlines()]
            for p in paths if p.endswith(".jsonl")}


def report(data):
    lines = ["# Số liệu CASS-Q đối chiếu từ Git", "",
             f"Nguồn cố định [`{REV[:7]}`](https://github.com/lhaochen118-ship-it/QuantizeMath/tree/{REV}/{PREFIX}). "
             "Mỗi đường dẫn trong bảng tính từ thư mục này. Sinh lại bằng `python ideas/07-cass-q/verify_snapshot.py --print` từ gốc Git.", ""]
    checks = violations = 0
    for rows in data.values():
        for r in rows:
            checks += sum(r.get(k, 0) for k in ("n_checks", "checks", "y_checks"))
            violations += sum(r.get(k, 0) for k in ("violations", "y_violations", "t3_violations"))
            if "t3_violations" in r:
                checks += r["t3_disc"]["n"]
    if (violations, checks) != (0, 593540432):
        raise ValueError((violations, checks))
    lines += [f"Tổng cộng **{violations} vi phạm / {checks:,} phép kiểm** trong {len(data)} tệp JSONL, "
              "gồm cả kết quả cũ đã được thay thế. Với T3, đếm số head từ trường `t3_disc.n`.", "",
              "## Prefill", "", "Trung vị tỷ số cận trên sai số quan sát khác 0. Tỷ lệ đạt yêu cầu cận trạng thái tương đối ≤ 1% tại mọi biên có chuẩn tham chiếu khác 0, tính theo bộ cửa sổ × lớp × head.", "",
              "| Tệp | Cửa sổ | Lượng tử | Trạng thái | Readout | Đạt |",
              "|---|---:|---|---:|---:|---:|"]
    paths = ["wave2/cert_130m_2048_main_v3.jsonl", "kaggle/setups/cert_130m_2048_main_outbound.jsonl",
             "kaggle/setups/cert_130m_2048_main_outreal.jsonl", "wave3/cert_370m_2048_main.jsonl",
             *[f"kaggle/big/cert_{size}_2048_{tag}.jsonl" for size in ("780m", "1.3b") for tag in ("main", "outreal")],
             "kaggle/long/cert_130m_32768_32k_l4.jsonl", "kaggle/long/cert_130m_32768_32k_l4_outreal.jsonl"]
    for p in paths:
        for r in data[p]:
            if r["topology"] != "sequential" or r["chunk"] != 256:
                raise ValueError(p)
            if "32k_l4" in p and r["layers"] != "0,6,12,18":
                raise ValueError(p)
            if r["quant"] not in ("int8_rn", "int8_rn_g32", "int8_sr", "bf16", "int8_rn_col"):
                continue
            lines.append(f"| `{p}` | {r['windows']} | {r['quant']} | {r['cert_over_obs']['median']:.2f} | "
                         f"{r['y_bound_over_obs']['median']:.2f} | {100*r['frac_heads_cert_rel_le_1e_2']:.2f}% |")
    lines += ["", "## Decode INT8 RN", "", "Trung vị của các trung vị từng cặp cửa sổ × lớp. T3 so trạng thái cuối.", "",
              "| Tệp | Số cặp | Trạng thái | T3 |", "|---|---:|---:|---:|"]
    for p in sorted(data):
        if "/decode_" in p:
            rows = [r for r in data[p] if r["quant"] == "int8_rn"]
            state, t3 = [statistics.median(r[k]["median"] for r in rows)
                         for k in ("cert_over_obs", "t3_bound_over_disc")]
            lines.append(f"| `{p}` | {len(rows)} | {state:.2f} | {t3:.2f} |")
    lines += ["", "## Phân bổ bit cho trạng thái cuối", "", "Nguồn `wave2/alloc_130m_2048.jsonl`. "
              "Trung vị mức tiết kiệm so với số bit nguyên đồng đều trong từng head trên các ca khả thi.", "",
              "| Mục tiêu | Khả thi | Tiết kiệm |", "|---|---:|---:|"]
    for target in (0.01, 0.001):
        cases = [r for r in data["wave2/alloc_130m_2048.jsonl"] if r["target_rel"] == target]
        savings = [r["saving_vs_uniform_int_per_head"] for r in cases if r["alloc_feasible"]]
        lines.append(f"| {target:.1%} | {len(savings)}/{len(cases)} | {statistics.median(savings):.2%} |")
    lines += ["", "## Perplexity", "", "Thay đổi tương đối so với exact_fp64 ở cùng mô hình và cửa sổ.", "",
              "| Tệp gốc và tệp R2 | Cửa sổ | INT4 RN | INT4 RN r1 g32 |", "|---|---:|---:|---:|"]
    for base, extra in [("wave2/ppl_130m_2048.jsonl", "kaggle/col_diag/ppl_130m_2048_r1.jsonl"),
                        ("kaggle/ppl/ppl_370m_2048.jsonl", "kaggle/r1ppl/ppl_370m_2048_r1.jsonl"),
                        ("kaggle/r1ppl/ppl_780m_2048_r1.jsonl", "kaggle/r1ppl/ppl_780m_2048_r1.jsonl")]:
        rows = data[base] + (data[extra] if base != extra else [])
        (size, seq, n, chunk), = {(r["size"], r["seqlen"], r["windows"], r["chunk"]) for r in rows}
        ppl = {r["cfg"]: r["ppl"] for r in rows}
        diff = [ppl[q] / ppl["exact_fp64"] - 1 for q in ("int4_rn", "int4_rn_r1_g32")]
        files = f"`{base}`" + (f" + `{extra}`" if base != extra else "")
        lines.append(f"| {files} | {n} | {diff[0]:+.2%} | {diff[1]:+.2%} |")
    lines += ["", "## Chi phí trên T4", "", "Nguồn `kaggle/gpu_cache_bench.jsonl`. Mỗi bước ở kích thước lớp 1.3B, PyTorch chưa hợp nhất kernel.", "",
              "| Batch | INT8 / FP32 | Chi phí bổ sung của cận so với INT8 |", "|---|---:|---:|"]
    for r in data["kaggle/gpu_cache_bench.jsonl"]:
        if r["size"] == "1.3b":
            x = r["ms_step_int8"]
            lines.append(f"| {r['batch']} | {x/r['ms_step_fp32']:.2f}× | {r['ms_step_int8_cert']/x-1:+.2%} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import sys
    expected = report(load())
    if sys.argv[1:] == ["--print"]:
        print(expected, end="")
    elif Path(__file__).with_name("RESULTS.md").read_text(encoding="utf-8") != expected:
        raise SystemExit("RESULTS.md khác dữ liệu tại " + REV)
    else:
        print("OK", REV)
