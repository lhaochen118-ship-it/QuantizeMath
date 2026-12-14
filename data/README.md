# Tabular benchmark data

Source: https://huggingface.co/datasets/inria-soda/tabular-benchmark (folders `reg_num` and `clf_num`).

- `reg_num.zip` – 19 regression CSVs (numerical features).
- `clf_num.zip.part00..02` – 16 classification CSVs (numerical features). The zip is 259 MB, so it is split into parts to stay under GitHub's 100 MB file limit.

## Extract

```bash
unzip data/reg_num.zip
cat data/clf_num.zip.part* > clf_num.zip && unzip clf_num.zip
```

Windows (PowerShell / cmd):

```
copy /b data\clf_num.zip.part00+data\clf_num.zip.part01+data\clf_num.zip.part02 clf_num.zip
```

SHA-256 of the rejoined `clf_num.zip`: `6ffcbb2c5cbb00f82f8db729845450db99837bbea9dbf975d1b0de63f7fedf50`
