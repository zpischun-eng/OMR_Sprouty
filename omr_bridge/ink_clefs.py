# omr_bridge/ink_clefs.py
"""[v10.90] 그림뿐인 악보에서 마디 가운데·줄 끝의 작은 음자리표(높은·낮은)를 모양으로 찾는다.

Audiveris는 작은 음자리표를 2분음표·점으로 읽거나 놓친다. 놓치면 그 뒤의 음이 모두 다른 음으로 읽히므로(Erstarrung 13·77마디) 피해가 크다.
글꼴이 든 PDF는 pdf_glyphs가 정확히 알려 주므로 여기서는 그림뿐인 쪽만 본다."""
import cv2
import numpy as np

_CP = {"clefG": (0xE050, 3), "clefF": (0xE062, 1)}              # 기준선이 놓이는 줄(위에서 0부터)


def _tpl(key, size):
    from .rebuild import _glyph
    a = _glyph(chr(_CP[key][0]), size)
    return None if a is None else np.asarray(a, dtype=np.float32)


def find(gray, staff_groups, staff_left):
    """[{key, x0, y0, x1, y1, size, sys, sn, score}] — 줄 머리 음자리표는 빼고"""
    from .source_extras import _no_staff
    out = []
    for sid, grp in (staff_groups or {}).items():
        for sn, ys in enumerate(grp, 1):
            il = (ys[4] - ys[0]) / 4.0
            y0, y1 = int(max(0, ys[0] - 2.5 * il)), int(min(gray.shape[0], ys[4] + 2.5 * il))
            ink = _no_staff((gray[y0:y1] < 140).astype(np.uint8), ys, y0, il)
            soft = cv2.GaussianBlur((ink > 0).astype(np.uint8) * 255, (0, 0), 0.07 * il)
            left = float((staff_left or {}).get(sid) or 0) if not isinstance((staff_left or {}).get(sid), (list, tuple)) else float(min(staff_left[sid]))
            cand = []
            for key in _CP:
                for k in (0.68, 0.74, 0.8, 0.86):
                    t = _tpl(key, il * k)
                    if t is None or t.shape[0] >= soft.shape[0]:
                        continue
                    t = cv2.GaussianBlur((t > 0).astype(np.uint8) * 255, (0, 0), 0.07 * il)
                    r = cv2.matchTemplate(soft, t, cv2.TM_CCOEFF_NORMED)
                    full = cv2.matchTemplate(soft, np.ones_like(t), cv2.TM_CCORR)      # 빈 자리는 계산 오차로 1.0이 나온다 — 잉크 양도 비슷해야 한다
                    r[(full < 0.6 * float(t.sum())) | (full > 1.7 * float(t.sum()))] = -1
                    while True:
                        _a, v, _b, p = cv2.minMaxLoc(r)
                        if v < 0.75:
                            break
                        cand.append((v, key, p[0], p[1], t.shape[1], t.shape[0], k))
                        r[max(0, p[1] - int(il)):p[1] + int(il), max(0, p[0] - int(1.5 * il)):p[0] + int(1.5 * il)] = -1
            got = []
            for v, key, x, y, w, h, k in sorted(cand, reverse=True):
                cy = y0 + y + h / 2.0
                # 세로 자리: 높은음자리표는 오선 가운데 조금 아래까지, 낮은음자리표는 윗부분에 놓인다
                want = (ys[2] + 0.15 * il) if key == "clefG" else (ys[1] + 0.55 * il)
                if abs(cy - want) > 0.6 * il or x < left + 4.5 * il or any(abs(x - q["x0"]) < 1.5 * il for q in got):
                    continue
                got.append({"key": key, "x0": float(x), "y0": float(y0 + y), "x1": float(x + w), "y1": float(y0 + y + h), "size": k, "sys": sid, "sn": sn, "score": float(v)})
            out += got
    return out


def run(score, gray, staff_groups, staff_left, staff_clefs):
    """찾은 음자리표를 음에 걸고, 그 자리를 음·점으로 잘못 읽은 것을 지운다. 반환: 마디들."""
    from .glyph_sync import sync_clefs, _cx, _il
    found = find(gray, staff_groups, staff_left)
    if not found:
        return []
    out = set()
    for g in found:
        il = _il(staff_groups[g["sys"]][g["sn"] - 1])
        for m in score.measures:
            if m.system != g["sys"]:
                continue
            bad = [e for e in m.elements if e.staff_no == g["sn"] and e.src_bbox and g["x0"] - 0.1 * il < _cx(e) < g["x1"] + 0.1 * il]
            if bad:
                ids = {id(e) for e in bad}
                m.elements[:] = [e for e in m.elements if id(e) not in ids]
                score.arcs[:] = [a for a in score.arcs if id(a.start) not in ids and id(a.stop) not in ids]
                out.add(m.number)
    fake = [dict(g) for g in found]
    for sid, grp in staff_groups.items():                    # 줄 머리 음자리표와, 이미 읽혀 있던 바뀜도 함께 넘긴다(빠진 것으로 여기지 않게)
        for sn, ys in enumerate(grp, 1):
            here = [g for g in found if g["sys"] == sid and g["sn"] == sn]
            if not here:
                continue
            il = _il(ys)
            cy = (ys[0] + ys[4]) / 2.0
            head = ((staff_clefs or {}).get(sid) or [])
            cur = head[sn - 1] if sn - 1 < len(head) else ("F" if sn >= 2 else "G")
            fake.append({"key": "clef" + cur, "x0": -9.0, "x1": -8.0, "y0": cy - il, "y1": cy + il, "size": 1.0, "sys": sid, "sn": sn})
            for m in score.measures:
                for e in m.elements:
                    if m.system == sid and e.staff_no == sn and e.clef_change in ("G", "F", "C", "C1", "C2", "C4") and e.src_bbox:
                        x = getattr(e, "clef_x", None) or _cx(e) - 2 * il
                        if not any(abs((g["x0"] + g["x1"]) / 2.0 - x) < 2.0 * il for g in here):
                            fake.append({"key": "clef" + e.clef_change, "x0": x - il, "x1": x + il, "y0": cy - il, "y1": cy + il, "size": 0.8, "sys": sid, "sn": sn})
    out.update(sync_clefs(score, fake, staff_groups, staff_clefs))
    return sorted(out)
