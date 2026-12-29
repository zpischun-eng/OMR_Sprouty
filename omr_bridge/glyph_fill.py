"""[v10.60] PDF 글꼴에 찍혀 있는데 인식이 놓친 기호를 채운다. 글꼴 글자는 evidence에서 이미 잉크로 확인된 것만 들어온다.

  shared_flags   한 머리에 기둥이 둘(위 성부는 빔, 아래 성부는 꼬리) — 꼬리 쪽 음이 통째로 빠진 것
  missing_rests  쉼표 글자가 있는데 쉼표가 없는 자리(음표로 읽은 것 포함)
  ghost_fermatas 원본에 잉크가 없는 늘임표
  key_positions  마디 머리 조표의 기호마다의 가운데 x
"""
import cv2
import numpy as np

from .glyph_sync import _il, _cx, _cy, _line_glyphs


def _rank(score, m):
    """마디가 박자에서 얼마나 어긋났는가(0 = 맞음)."""
    from score import editing
    st, total, cap = (tuple(editing.validate(score).get(m.number, ("ok", 0, 0))) + (0, 0))[:3]
    return 0.0 if st in ("ok", "anacrusis", "time_change") else max(0.01, abs(float(total) - float(cap)))


def _place(m, e):
    """같은 보표·성부에서 가로 자리대로 넣는다."""
    same = [(i, q) for i, q in enumerate(m.elements) if q.staff_no == e.staff_no and q.voice_no == e.voice_no and q.src_bbox and not q.is_grace]
    later = [i for i, q in same if _cx(q) > _cx(e)]
    if later:
        m.elements.insert(min(later), e)
    elif same:
        m.elements.insert(max(i for i, _q in same) + 1, e)
    else:
        m.elements.insert(next((i for i, q in enumerate(m.elements) if q.src_bbox and _cx(q) > _cx(e)), len(m.elements)), e)


def _bounds(score, m):
    return getattr(m, "_src_bounds", None)


def _measure_at(score, staff_groups, x, y):
    for m in score.measures:
        grp, b = (staff_groups or {}).get(m.system) or [], _bounds(score, m)
        if grp and b and b[0] - 2 <= x < b[1] and grp[0][0] - 6 * _il(grp[0]) < y < grp[-1][4] + 6 * _il(grp[-1]):
            sn = min(range(1, len(grp) + 1), key=lambda k: max(grp[k - 1][0] - y, y - grp[k - 1][4], 0))
            return m, sn, grp[sn - 1]
    return None, None, None


def _try_voices(score, m, sn, els, extra, skip=()):
    """els를 어느 성부에 넣어야 박자가 가장 잘 맞는가. 전보다 나빠지면 넣지 않는다. 반환: 넣었나."""
    vs = sorted({q.voice_no for q in m.elements if q.staff_no == sn and not q.is_grace} - set(skip))
    top = max([q.voice_no for q in m.elements] or [0])
    r0, best = _rank(score, m), None
    from score import editing
    cap = editing._capacity_of(score, m)
    for v in vs + ([top + 1] if extra else []):
        for e in els:
            e.voice_no = v
        w = 0.7 * els[0].src_bbox[2]
        if any(q.staff_no == sn and q.voice_no == v and q.src_bbox and not q.is_grace and abs(_cx(q) - _cx(els[0])) < w for q in m.elements):
            continue                                          # 같은 성부의 같은 자리에 이미 음이 있다
        for e in els:
            _place(m, e)
        s = m.quarter_sum_by_voice(cap).get((sn, v), 0.0)
        k = (_rank(score, m), max(0.0, s - cap), abs(cap - s), v)
        for e in els:
            m.elements.remove(e)
        if best is None or k < best[0]:
            best = (k, v)
    if best is None or best[0][0] > r0 + 1e-6 or best[0][1] > 0.01:
        return False
    for e in els:
        e.voice_no = best[1]
        _place(m, e)
    return True


def shared_flags(score, gray, glyphs, staff_groups):
    """꼬리 글자가 있는데 그쪽으로 기둥을 가진 음이 없다(너를 보내고 16마디, 취중진담 58마디). 반환: 마디들."""
    from score.model import Element
    H, W = gray.shape[:2]
    out = set()
    for g in glyphs or ():
        k = g["key"]
        if not k.startswith("flag") or k[-1] not in "ud" or not k[4:-1].isdigit() or g.get("size", 1) < 0.75:
            continue
        up, base, gx, gy = k[-1] == "u", int(k[4:-1]), g["x0"], (g["y0"] + g["y1"]) / 2.0
        m, sn, ys = _measure_at(score, staff_groups, gx, gy)
        if m is None:
            continue
        il = _il(ys)
        near = [e for e in m.elements if e.kind == "note" and e.staff_no == sn and e.src_bbox and not e.is_grace
                and abs((e.src_bbox[0] + (e.src_bbox[2] if up else 0)) - gx) < 0.3 * il and (_cy(e) - gy) * (1 if up else -1) > 0]
        if not near:
            continue
        # 꼬리에서 머리까지 이어진 기둥이 실제로 찍혀 있는가
        def stem_to(e):
            a, b = sorted((gy, _cy(e)))
            z = gray[int(max(0, a)):int(min(H, b)), int(max(0, gx - 0.22 * il)):int(min(W, gx + 0.28 * il))] < 140
            return z.shape[0] > 0.8 * il and z.any(1).mean() > 0.97
        near = [e for e in near if stem_to(e)]

        def dirn(e):
            s = getattr(e, "src_stem", None)
            return None if not s else abs(_cy(e) - s[2]) < abs(_cy(e) - s[1])        # True = 위로
        if not near or any(e.duration_base == base and e.beam_group in (-1, None) for e in near) or not all(dirn(e) is (not up) for e in near):
            continue
        far = max(near, key=lambda e: abs(_cy(e) - gy))
        end = g["y0"] if up else g["y1"]
        cg = -1 if len(near) == 1 else 1 + max([q.chord_group for m_ in score.measures for q in m_.elements if q.chord_group is not None] or [0])
        els = []
        for e in near:
            n = Element(kind="note", duration_base=base, dotted=False, step=e.step, octave=e.octave, alter=e.alter, src_bbox=tuple(e.src_bbox), src_x=e.src_x,
                        staff_no=sn, voice_no=e.voice_no, chord_group=cg)
            n.src_stem = (float(gx), float(min(_cy(far), end)), float(max(_cy(far), end)))
            n.auto_added = True
            n._orig = (n.step, n.octave, n.duration_base, n.src_x)
            els.append(n)
        if _try_voices(score, m, sn, els, True, skip={e.voice_no for e in near}):
            out.add(m.number)
    return sorted(out)


def missing_rests(score, glyphs, staff_groups):
    """찍혀 있는 쉼표를 넣는다. 그 자리에 머리 글자가 없는 음표가 있으면 쉼표를 음표로 읽은 것이다(눈을 보고 말해요 36마디). 반환: 마디들."""
    from score.model import Element
    rs = [g for g in glyphs or () if g["key"].startswith("rest") and g["key"][4:].isdigit()]
    heads = [((g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0) for g in glyphs or () if g["key"] in ("head", "half", "whole")]
    if not heads:
        return []
    out = set()
    for g in rs:
        gx, gy = (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0
        m, sn, ys = _measure_at(score, staff_groups, gx, gy)
        if m is None or getattr(m, "multi_rest", None):
            continue
        il = _il(ys)
        if not ys[0] - 5 * il < gy < ys[4] + 5 * il:
            continue
        if any(e.kind == "rest" and e.src_bbox and abs(_cx(e) - gx) < 1.2 * il and abs(_cy(e) - gy) < 3.0 * il for e in m.elements):
            continue
        bad = [e for e in m.elements if e.kind == "note" and e.src_bbox and e.staff_no == sn and abs(_cx(e) - gx) < 0.8 * il and abs(_cy(e) - gy) < 1.4 * il
               and not any(abs(a - _cx(e)) < 0.6 * il and abs(b - _cy(e)) < 0.5 * il for a, b in heads)]
        b = int(g["key"][4:])
        dot = any(q["key"] == "dot" and 0.35 * il < (q["x0"] + q["x1"]) / 2.0 - gx < 1.9 * il and abs((q["y0"] + q["y1"]) / 2.0 - gy) < 0.8 * il for q in glyphs)
        box = (int(round(g["x0"])), int(round(g["y0"])), int(round(g["x1"] - g["x0"])), int(round(g["y1"] - g["y0"])))
        old = list(m.elements)
        r0 = _rank(score, m)
        if bad:
            m.elements[:] = [e for e in m.elements if e not in bad]
        best = None
        for base in ((2, 1) if b == 1 else (b,)):
            for v in [bad[0].voice_no] if bad else sorted({q.voice_no for q in m.elements if q.staff_no == sn and not q.is_grace}):
                keep = list(m.elements)
                e = Element(kind="rest", duration_base=base, dotted=dot, src_bbox=box, src_x=box[0], staff_no=sn, voice_no=v)
                e.auto_added = True
                e.rest_seen = base >= 4
                if any(q.staff_no == sn and q.voice_no == v and q.src_bbox and not q.is_grace and abs(_cx(q) - gx) < 0.7 * il for q in m.elements):
                    continue
                _place(m, e)
                from score import editing
                cap = editing._capacity_of(score, m)
                s = m.quarter_sum_by_voice(cap).get((sn, v), 0.0)
                k = (_rank(score, m), max(0.0, s - cap), abs(cap - s), v)
                now = list(m.elements)
                m.elements[:] = keep
                if best is None or k < best[0]:
                    best = (k, now)
        if best is not None and best[0][0] <= r0 + 1e-6 and (best[0][1] < 0.01 or bad):
            m.elements[:] = best[1]
            if bad:
                r = next(e for e in m.elements if e.kind == "rest" and e.src_bbox == box)
                for k, v in vars(bad[0]).items():              # 그 음에 붙어 있던 코드·셈여림은 쉼표가 이어받는다
                    if v and (k in ("dynamic", "clef_change") or "chord_sym" in k or "harmon" in k):
                        setattr(r, k, v)
                ids = {id(e) for e in bad}
                score.arcs[:] = [a for a in score.arcs if id(a.start) not in ids and id(a.stop) not in ids]
            out.add(m.number)
        else:
            m.elements[:] = old
    return sorted(out)


def ghost_fermatas(score, gray, staff_groups):
    """자리를 재지 못한 늘임표: 보표 밖 그 음의 위아래에 활만 한 잉크가 하나도 없으면 뺀다(거리에서 51마디, 눈의꽃 63마디). 반환: 마디들."""
    H, W = gray.shape[:2]
    out = set()
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if not getattr(e, "fermata", False) or getattr(e, "ferm_src", None) or not e.src_bbox or e.staff_no > len(grp):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            x0, x1 = int(max(0, _cx(e) - 2.6 * il)), int(min(W, _cx(e) + 2.6 * il))
            seen = False
            for a, b in ((min(ys[0], _cy(e)) - 7 * il, min(ys[0], _cy(e)) - 0.2 * il), (max(ys[4], _cy(e)) + 0.2 * il, max(ys[4], _cy(e)) + 7 * il)):
                z = (gray[int(max(0, a)):int(min(H, max(a, b))), x0:x1] < 140).astype(np.uint8)
                if z.size:
                    n, _l, st, _c = cv2.connectedComponentsWithStats(z, connectivity=8)
                    seen = seen or any(1.3 * il < st[j][2] < 4.2 * il and 0.5 * il < st[j][3] < 2.4 * il for j in range(1, n))
            if not seen:
                e.fermata = False
                out.add(m.number)
    return sorted(out)


def key_positions(score, glyphs, staff_groups):
    """줄 가운데에서 바뀐 조표의 기호마다 x를 글꼴 자리에서(귀로 2·6마디 ♮♮, 당신과의 키스를 48마디). 반환: 마디들."""
    acc = [g for g in glyphs or () if g["key"] in ("sharp", "flat", "natural")]
    out = []
    for m in score.measures:
        grp, b = (staff_groups or {}).get(m.system) or [], _bounds(score, m)
        if getattr(m, "key_change", None) is None or not grp or not b or not acc:
            continue
        il, ys = _il(grp[0]), grp[0]
        x1 = min([e.src_bbox[0] for e in m.elements if e.src_bbox and e.staff_no == 1] or [b[1]])
        run, x = [], None
        for g in sorted((g for g in _line_glyphs(acc, grp, 1, 1.6, 1.0) if b[0] - 0.4 * il < g["x0"] and g["x1"] < x1 - 0.1 * il), key=lambda g: g["x0"] + g["x1"]):
            if x is not None and g["x0"] - x > 1.6 * il:
                break
            run.append(g)
            x = g["x1"]
        prev = score.key_at(m.number - 1) if m.number > 1 else 0
        k = m.key_change
        n_new = abs(k)
        n_old = abs(prev) if prev and (k == 0 or (prev > 0) != (k > 0)) else max(0, abs(prev) - abs(k))
        kind = [g["key"] for g in run]
        want = "sharp" if k > 0 else "flat"
        if n_new + n_old == 0 or len([q for q in kind if q == "natural"]) != n_old or kind[n_old:] != [want] * n_new:
            continue
        m.key_xs = [float((g["x0"] + g["x1"]) / 2.0) for g in run]
        out.append(m.number)
    return out
