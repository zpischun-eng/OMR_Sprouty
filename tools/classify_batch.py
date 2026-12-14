# -*- coding: utf-8 -*-
"""[v7.10] 일괄 검증 결과(폴더 또는 보낸 zip)를 오인식 분류 코드로 집계한다.
   python tools/classify_batch.py <결과 폴더|sprouty_verify_send_*.zip> [--list CODE]
   causes.csv(v7.10부터)가 있으면 틀린 마디를 첫 후보 코드로, 없으면 덩어리 유형으로만 집계한다."""
import csv
import io
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omr_bridge import misrec as mr          # noqa: E402


def _read(src, name):
    if os.path.isdir(src):
        p = os.path.join(src, name)
        if not os.path.exists(p):
            return None
        return list(csv.DictReader(open(p, encoding="utf-8-sig")))
    with zipfile.ZipFile(src) as z:
        if name not in z.namelist():
            return None
        return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))


def main():
    src = sys.argv[1]
    want = sys.argv[sys.argv.index("--list") + 1] if "--list" in sys.argv else None
    causes = _read(src, "causes.csv")
    blobs = _read(src, "blobs.csv") or []
    if causes is None:
        print("causes.csv 없음(v7.10 이전 결과) — 덩어리 유형으로만 집계")
    else:
        tally, by = {}, {}
        for r in causes:
            c = (r["codes"].split() or ["?"])[0]
            tally[c] = tally.get(c, 0) + 1
            by.setdefault(c, []).append(r)
        print(f"틀린 마디 {len(causes)}개 — 첫 후보 코드별")
        for c, n in sorted(tally.items(), key=lambda kv: -kv[1]):
            e = mr.CATALOG.get(c, {})
            print(f"  {c} {n:4d}  {e.get('name', '')}  → {e.get('where', '')}")
        if want:
            for r in by.get(want, []):
                print(f"    {r['file']}  {r['measure']}마디  [{r['codes']}]  {r['explain']}")
    t = {}
    for b in blobs:
        t[b["type"]] = t.get(b["type"], 0) + 1
    print(f"차이 덩어리 {len(blobs)}개 — 유형별(후보 코드)")
    for k, n in sorted(t.items(), key=lambda kv: -kv[1]):
        print(f"  {k:7s}{n:5d}  {' '.join(mr.BLOB_CODES.get(k, []))}")


if __name__ == "__main__":
    main()
