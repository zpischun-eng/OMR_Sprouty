"""[v10.02] 온음표 화음 — Audiveris는 온음표가 둘 이상 쌓이면(오페라의 유령 1·4·22·24·25마디) 통째로 놓치거나 하나만 읽고,
줄 첫 마디가 온음표 화음 하나뿐이면 그 마디 자체를 내놓지 않는다. 글꼴의 온음표 모양을 원본에 직접 대어 찾는다."""
import numpy as np
import cv2
from .finetune import _il, _runs

_T = {}


def _tmpl(il):
    k = round(il, 1)
    if k not in _T:
        from PIL import Image, ImageDraw
        from score import smufl
        f = smufl.get_match_font(int(round(4 * il)))
        s = int(4 * il)
        im = Image.new("L", (s, s), 0)
        ImageDraw.Draw(im).text((s / 2.0, s / 2.0), "\uE0A2", font=f, fill=255, anchor="mm")
        a = np.array(im)
        ys, xs = np.nonzero(a > 110)
        p = max(2, int(0.15 * il))
        _T[k] = a[max(0, ys.min() - p):ys.max() + 1 + p, max(0, xs.min() - p):xs.max() + 1 + p]
    return _T[k]


def rings(gray, ys, x0, x1, thr=0.66):
    """[(가운데 x, 가운데 y, 오선 자리(첫째 줄=0, 반 칸마다 1), 점수)] — 오선과 위아래 덧줄 둘까지."""
    from .source_extras import _no_staff
    il = _il(ys)
    H, W = gray.shape[:2]
    x0, x1 = int(max(0, x0)), int(min(W, x1))
    y0, y1 = int(max(0, ys[0] - 2.6 * il)), int(min(H, ys[4] + 2.6 * il))
    if x1 - x0 < 2 * il:
        return []
    reg = _no_staff((gray[y0:y1, x0:x1] < 140).astype(np.uint8), ys, y0, il).astype(np.uint8) * 255
    best = {}
    for f in (0.94, 1.0, 1.06):
        t = _tmpl(il * f)
        if t.shape[1] >= reg.shape[1] or t.shape[0] >= reg.shape[0]:
            continue
        r = cv2.matchTemplate(reg, t, cv2.TM_CCOEFF_NORMED)
        for st in range(-4, 13):
            cy = ys[0] + st * il / 2.0 - y0
            a = int(round(cy - t.shape[0] / 2.0))
            lo, hi = max(0, a - int(0.18 * il)), min(r.shape[0], a + int(0.18 * il) + 1)
            if hi <= lo:
                continue
            row = r[lo:hi].max(axis=0)
            while True:
                j = int(row.argmax())
                if row[j] < thr:
                    break
                cx = x0 + j + t.shape[1] / 2.0
                k = next((q for q in best if q[0] == st and abs(q[1] - cx) < il), None)
                if k is None or best[k][3] < row[j]:
                    if k is not None:
                        del best[k]
                    best[(st, cx)] = (cx, y0 + cy, st, float(row[j]))
                row[max(0, j - int(il)):j + int(il)] = 0
    out = sorted(best.values(), key=lambda q: -q[3])
    keep = []
    for q in out:                                             # 반 칸 옆의 약한 겹침은 버린다
        if not any(abs(q[0] - p[0]) < 0.8 * il and abs(q[2] - p[2]) == 1 and p[3] > q[3] for p in keep):
            keep.append(q)
    return sorted(keep)


def _mk(score, m, sn, ys, q, clef, voice):
    from score.model import Element, _alter_map
    from .ink_check import _DIA_TOP, _STEP
    il = _il(ys)
    dia = _DIA_TOP.get(clef, 38) - q[2]
    step, octave = _STEP[dia % 7], dia // 7
    e = Element(kind="note", duration_base=1, dotted=False, step=step, octave=octave, alter=_alter_map(score.key_at(m.number)).get(step, 0),
                src_bbox=(int(q[0] - 0.85 * il), int(q[1] - 0.5 * il), int(1.7 * il), int(il)), src_x=int(q[0] - 0.85 * il),
                staff_no=sn, voice_no=voice, synthetic=True)
    e.auto_added = True
    return e


def _bar_between(gray, grp, x0, x1):
    """x0~x1 사이에서 모든 보표를 꽉 채운 가는 세로줄 하나의 x."""
    x0, x1 = int(x0), int(x1)
    if x1 - x0 < 3:
        return None
    il = _il(grp[0])
    c = np.ones(x1 - x0, bool)
    for ys in grp:
        c &= (gray[int(ys[0]):int(ys[4]) + 1, x0:x1] < 150).mean(axis=0) > 0.95
    r = [q for q in _runs(c) if q[1] - q[0] <= 0.3 * il]
    return x0 + (r[-1][0] + r[-1][1] - 1) / 2.0 if r else None


def fix(score, gray, staff_groups, barlines):
    """빠진 온음표 화음을 채우고, 온음표 화음뿐이라 사라진 줄 첫 마디를 되살린다. 반환: 고친 마디 번호들."""
    from score.model import Measure
    clefs = getattr(score, "staff_clefs", None) or {}
    done = []
    if score.beats * 4.0 / max(1, score.beat_type) < 3.99:      # 온음표가 한 마디를 채우는 박자에서만
        return done
    for sid, grp in sorted((staff_groups or {}).items()):
        ms = sorted((m for m in score.measures if m.system == sid), key=lambda m: m.number)
        if not ms or not grp or not getattr(ms[0], "_src_bounds", None):
            continue
        il = _il(grp[0])
        W = gray.shape[1]
        found = {sn: rings(gray, ys, 3.5 * il, W, 0.64) for sn, ys in enumerate(grp, 1)}
        if not any(found.values()):
            continue
        clef = lambda sn: (clefs.get(sid) or [])[sn - 1] if sn - 1 < len(clefs.get(sid) or []) else ("F" if sn >= 2 else "G")
        # 줄 첫 마디가 통째로 없다
        b0 = ms[0]._src_bounds[0]
        pre = [q for v in found.values() for q in v if q[0] < b0 - 1.2 * il]
        if pre and ms[0].elements:
            bx = _bar_between(gray, grp, max(q[0] for q in pre) + 1.0 * il, b0 + 0.6 * il)
            fx = min((e.src_bbox[0] for e in ms[0].elements if e.src_bbox), default=b0)
            if bx is not None and bx < fx:
                m = Measure(number=ms[0].number, system=sid, first_in_system=True)
                m._src_bounds = (float(min(q[0] for q in pre) - 1.2 * il), float(bx))
                m.unexplained_heads = {}
                for k in ("time_sig_change", "ts_printed", "key_change", "ts_src_x"):
                    if getattr(ms[0], k, None) is not None:
                        setattr(m, k, getattr(ms[0], k))
                        setattr(ms[0], k, None)
                ms[0].first_in_system = False
                ms[0]._src_bounds = (float(bx),) + tuple(ms[0]._src_bounds[1:])
                at = score.measures.index(ms[0])
                for q in score.measures:
                    if q.number >= m.number:
                        q.number += 1
                for bl in getattr(score, "ink_blobs", None) or []:
                    if isinstance(bl.get("measure"), int) and bl["measure"] >= m.number:
                        bl["measure"] += 1
                score.measures.insert(at, m)
                if isinstance(barlines, dict) and not any(abs(x - bx) < 0.5 * il for x in barlines.get(sid, [])):
                    barlines.setdefault(sid, []).append(float(bx))
                    barlines[sid].sort()
                ms.insert(0, m)
        for m in ms:
            b = getattr(m, "_src_bounds", None)
            if not b:
                continue
            for sn, ys in enumerate(grp, 1):
                qs = [q for q in found[sn] if b[0] - 0.3 * il < q[0] < b[1]]
                if not qs or max(q[0] for q in qs) - min(q[0] for q in qs) > 0.9 * il:
                    continue
                mine = [e for e in m.elements if e.staff_no == sn]
                notes = [e for e in mine if e.kind == "note" and not e.is_grace]
                x = float(np.median([q[0] for q in qs]))
                if any(e.duration_base != 1 for e in notes):
                    continue
                rest = [e for e in mine if e.kind == "rest" and e.src_bbox and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - x) < 1.2 * il]
                if any(e.kind == "rest" and e not in rest for e in mine):
                    continue
                have = {int(round((e.src_bbox[1] + e.src_bbox[3] / 2.0 - ys[0]) / (il / 2.0))): e for e in notes if e.src_bbox}
                new = [q for q in qs if not any(abs(k - q[2]) <= 1 for k in have)]
                if not new or (len(qs) == 1 and rest):
                    continue
                for e in rest:
                    m.elements.remove(e)
                v = notes[0].voice_no if notes else 1
                add = [_mk(score, m, sn, ys, q, clef(sn), v) for q in new]
                al = notes + add
                m.elements.extend(add)
                if len(al) > 1:
                    cg = max([e.chord_group for q in score.measures for e in q.elements if e.chord_group is not None] + [0]) + 1
                    for e in al:
                        e.chord_group, e.voice_no = cg, v
                        e.src_x = min(z.src_x for z in al)
                done.append(m.number)
    return sorted(set(done))


def split_staves(score, gray, staff_groups, staff_left):
    """코다 앞에서 오선이 끊겼다가 음자리표·조표를 다시 찍고 이어지는 줄(지금 이 순간 26마디, 오페라의 유령 28마디): 끊긴 자리를 뒤 마디의
    staff_gap에 적고, 그 음자리표·조표를 음표로 읽은 것을 지운다. 반환: 마디 번호들."""
    out = []
    H, W = gray.shape[:2]
    for sid, grp in (staff_groups or {}).items():
        ms = sorted((m for m in score.measures if m.system == sid and getattr(m, "_src_bounds", None)), key=lambda m: m.number)
        if len(ms) < 2 or not grp:
            continue
        il = _il(grp[0])
        on = np.zeros(W, bool)
        for ys in grp:                                       # 어느 보표든 줄 셋 이상이 있으면 오선이 있는 열
            k = max(1, int(round(0.08 * il)))
            rows = sum((gray[max(0, int(round(y)) - k):int(round(y)) + k + 1] < 170).any(axis=0).astype(int) for y in ys)
            on |= rows >= 4
        r = [q for q in _runs(on)]
        r = [q for q in r if q[1] - q[0] >= 4 * il]
        for a, b in zip(r, r[1:]):
            if not 1.2 * il <= b[0] - a[1] <= 12 * il:
                continue
            xa, xb = float(a[1]), float(b[0])
            m = next((q for q in ms if q._src_bounds[0] - 1.5 * il <= xb < q._src_bounds[1]), None)
            if m is None or xa > m._src_bounds[0] + 1.5 * il:
                continue
            # 다시 찍은 음자리표가 있어야 한다: 오선 시작 뒤 0.3~3.5칸에 오선보다 키 큰 덩어리
            ys = grp[0]
            z = gray[int(max(0, ys[0] - 1.2 * il)):int(ys[4] + 1.2 * il), int(xb + 0.2 * il):int(xb + 4.0 * il)] < 140
            rr = np.nonzero(z.sum(axis=1) > 0)[0]
            if not len(rr) or rr[-1] - rr[0] < 5.0 * il:
                continue
            ks = abs(score.key_at(m.number))
            end = xb + (3.9 + (0.95 * ks + 0.3 if ks else 0.0)) * il
            for e in list(m.elements):
                if e.src_bbox and e.src_bbox[0] + e.src_bbox[2] / 2.0 < end:
                    m.elements.remove(e)
                    score.arcs[:] = [q for q in score.arcs if q.start is not e and q.stop is not e]
            m.staff_gap = (xa, xb, float((staff_left or {}).get(sid, 0) or 0))
            m._src_bounds = (float(end),) + tuple(m._src_bounds[1:])
            m.free_meter = False
            out.append(m.number)
    return out


if __name__ == "__main__":
    import sys, pickle
    s, P = pickle.load(open("/tmp/claude-0/pk_%s.pk" % sys.argv[1], "rb"))
    for g, st, il in P:
        for i, (_, a, b) in enumerate(st):
            ys = [a + (b - a) * k / 4.0 for k in range(5)]
            print("sys", i, [(round(q[0]), q[2], round(q[3], 2)) for q in rings(g, ys, 100, g.shape[1], 0.55)])
