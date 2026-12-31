# omr_bridge/lost_measures.py
"""[v11.20] Audiveris가 내보내다 통째로 빠뜨린 마디를 되찾는다.

Audiveris 5.11은 여린·센 쐐기가 걸린 음의 시각을 정하지 못하면 그 마디를 내보내는 도중에 오류가 나고("Error visiting Measure{#9P1} …
timeOffset is null"), 그 악기의 그 마디를 **통째로** MusicXML에서 뺀다. 줄의 첫 마디가 빠지면 줄바꿈 표시까지 사라져 뒤의 마디가 모두
엉뚱한 줄에 놓인다(Le Rêve: 35마디 가운데 11곳이 빠지고 4쪽 마지막 줄이 사라짐).
쐐기와 음의 연결만 뗀 사본에서 다시 내보내면 빠진 마디가 온전히 나온다. 그 마디만 가져와 원래 결과의 제자리에 넣는다."""
import copy
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

MARK = "Error visiting Measure"


def _xml(z):
    return next(n for n in z.namelist() if n.endswith(".xml") and "META" not in n)


def _unlink_wedges(omr, out, n):
    k = 0
    with zipfile.ZipFile(omr) as zi, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zo:
        for i in zi.infolist():
            d = zi.read(i)
            if i.filename.endswith(f"sheet#{n}/sheet#{n}.xml"):
                t, k = re.subn(r"<relation\b[^>]*>\s*<chord-wedge\b[^>]*?(?:/>|>.*?</chord-wedge>)\s*</relation>", "", d.decode("utf-8"), flags=re.S)
                d = t.encode("utf-8")
            zo.writestr(i, d)
    return k


def merge(first, full):
    """first(빠진 마디가 있는 MusicXML)에 full의 마디를 채운다 → 넣은 마디 수. 있던 마디는 그대로(쐐기가 남는다)"""
    got = 0
    old = {p.get("id"): p for p in first.findall("part")}
    for p in full.findall("part"):
        q = old.get(p.get("id"))
        if q is None:
            continue
        mine = {m.get("number"): m for m in q.findall("measure")}
        new = []
        for m in p.findall("measure"):
            h = mine.get(m.get("number"))
            if h is None:
                new.append(copy.deepcopy(m))
                got += 1
                continue
            for tag in ("attributes", "print"):               # 빠진 마디 뒤의 첫 마디로 밀려 온 박자·줄바꿈 표시는 제자리의 것으로
                a, b = h.find(tag), m.find(tag)
                if a is not None and b is None:
                    h.remove(a)
                elif b is not None:
                    if a is not None:
                        h.remove(a)
                    h.insert(0, copy.deepcopy(b))
            new.append(h)
        extra = [m for k, m in mine.items() if not any(m is v for v in new)]
        for m in q.findall("measure"):
            q.remove(m)
        q.extend(new + extra)
    return got


def restore(omr, mxl, log, n=1, timeout_sec=300):
    """빠진 마디가 있으면 되찾아 mxl을 고쳐 쓴다 → 되찾은 마디 수. 한 번 한 것은 다시 하지 않는다"""
    omr, mxl, log = Path(omr), Path(mxl), Path(log)
    done = mxl.with_suffix(".restored")
    try:
        if not (omr.exists() and mxl.exists() and log.exists()) or (done.exists() and done.stat().st_mtime >= log.stat().st_mtime) or MARK not in log.read_text(encoding="utf-8", errors="replace"):
            return 0
        from omr_bridge import ocr_data
        from omr_bridge.audiveris_runner import find_audiveris_bin, jvm_env, outside_python
        from omr_bridge.watchdog import run_tree
        got, tmp = 0, Path(tempfile.mkdtemp(prefix="restore_", dir=str(mxl.parent)))
        try:
            if _unlink_wedges(omr, tmp / "book.omr", n):
                env = os.environ.copy()
                env["LANG"] = env["LC_ALL"] = "C.utf8"
                jvm_env(env)
                cmd = [find_audiveris_bin(), "-batch"] + ocr_data.apply(env, []) + ["-sheets", str(n), "-export", "-output", str(tmp), "--", str(tmp / "book.omr")]
                with open(tmp / "log.txt", "w", encoding="utf-8") as lf, outside_python():
                    run_tree(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_sec, env=env)
                out = sorted(tmp.glob("book*.mxl"))
                if len(out) == 1:
                    with zipfile.ZipFile(out[0]) as z:
                        full = ET.fromstring(z.read(_xml(z)))
                    with zipfile.ZipFile(mxl) as z:
                        name, items = _xml(z), [(i, z.read(i)) for i in z.infolist()]
                    first = ET.fromstring(next(d for i, d in items if i.filename == name))
                    got = merge(first, full)
                    if got:
                        with zipfile.ZipFile(tmp / "new.mxl", "w", zipfile.ZIP_DEFLATED) as zo:
                            for i, d in items:
                                zo.writestr(i, ET.tostring(first, encoding="utf-8", xml_declaration=True) if i.filename == name else d)
                        os.replace(tmp / "new.mxl", mxl)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        done.write_text(str(got), encoding="utf-8")
        return got
    except Exception:                                          # 되찾지 못해도 원래 결과로 계속한다
        import traceback
        traceback.print_exc()
        return 0
