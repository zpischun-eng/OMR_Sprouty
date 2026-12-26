# omr_bridge/glyph_sync.py
"""[v10.10] PDF 음악 글꼴에서 정확히 읽은 기호(pdf_glyphs)로 모델을 맞춘다: 마디 가운데 음자리표, 임시표, 아르페지오.
중괄호와 아르페지오 물결은 글꼴이 없어도(그림뿐인 악보) 원본 잉크의 윤곽을 그대로 딴다."""
import cv2
import numpy as np

_ALT = {"sharp": 1, "flat": -1, "natural": 0, "double-sharp": 2, "flat-flat": -2}
_ACC = {"sharp": "sharp", "flat": "flat", "natural": "natural", "dsharp": "double-sharp", "dflat": "flat-flat"}
_CLEF = {"clefG": "G", "clefF": "F", "clefC": "C", "clefG8": "G"}


def _il(ys):
    return (ys[4] - ys[0]) / 4.0


def _cx(e):
    return e.src_bbox[0] + e.src_bbox[2] / 2.0


def _cy(e):
    return e.src_bbox[1] + e.src_bbox[3] / 2.0


def _line_glyphs(glyphs, grp, sn, up=6.0, dn=6.0):
    """sn 보표에 딸린 기호들(위아래 보표와의 가운데까지)."""
    ys = grp[sn - 1]
    il = _il(ys)
    lo = (grp[sn - 2][4] + ys[0]) / 2.0 if sn > 1 else ys[0] - up * il
    hi = (ys[4] + grp[sn][0]) / 2.0 if sn < len(grp) else ys[4] + dn * il
    return [g for g in glyphs if lo < (g["y0"] + g["y1"]) / 2.0 < hi]


def contour(gray, box, pad=2):
    """상자 안 잉크의 윤곽들 [[(x, y)…]…] — 원본 좌표."""
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = int(max(0, box[0] - pad)), int(max(0, box[1] - pad)), int(min(W, box[2] + pad)), int(min(H, box[3] + pad))
    a = cv2.copyMakeBorder((gray[y0:y1, x0:x1] < 140).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cs, _h = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if cv2.contourArea(c) >= 6:
            c = cv2.approxPolyDP(c, 0.6, True)[:, 0, :]
            if len(c) >= 3:
                out.append([(float(p[0] - 1 + x0), float(p[1] - 1 + y0)) for p in c])
    return out


def sync_clefs(score, glyphs, staff_groups, staff_clefs):
    """마디 가운데(또는 줄 끝)의 작은 음자리표. 음은 찍힌 자리가 옳으므로, 음자리표가 달라지면 음이름을 자리에 맞춰 옮긴다. 반환: 마디들."""
    from score.layout import CLEF_DIA
    from score.model import _alter_map
    from .ink_check import _STEP
    got = []
    for sid, grp in (staff_groups or {}).items():
        ms = sorted((m for m in score.measures if m.system == sid), key=lambda m: m.number)
        for sn in range(1, len(grp) + 1):
            il = _il(grp[sn - 1])
            gs = sorted((g for g in _line_glyphs(glyphs, grp, sn, 3, 3) if g["key"] in _CLEF), key=lambda g: g["x0"])
            els = [(m, e) for m in ms for e in sorted((q for q in m.elements if q.staff_no == sn and q.src_bbox), key=_cx)]
            if not gs or not els or gs[0]["x0"] > _cx(els[0][1]):
                continue                                     # 줄 머리 음자리표도 못 읽었으면 믿지 않는다
            head = ((staff_clefs or {}).get(sid) or [])
            cur = head[sn - 1] if sn - 1 < len(head) else ("F" if sn >= 2 else "G")
            if cur not in CLEF_DIA or _CLEF[gs[0]["key"]] != cur:
                continue
            old, c = {}, cur
            for _m, e in els:
                c = e.clef_change or c
                old[id(e)] = c
            put = {}
            for g in gs[1:]:
                t = next((e for _m, e in els if _cx(e) > g["x1"] - 0.1 * il), None)
                if t is not None:
                    put[id(t)] = g
            new, c = {}, cur
            for _m, e in els:
                g = put.get(id(e))
                c = _CLEF[g["key"]] if g else c
                new[id(e)] = c
            if all(new[id(e)] == old[id(e)] and bool(e.clef_change) == (id(e) in put) for _m, e in els):
                for _m, e in els:
                    if id(e) in put:
                        e.clef_x = (put[id(e)]["x0"] + put[id(e)]["x1"]) / 2.0
                continue
            for m, e in els:
                g = put.get(id(e))
                e.clef_change = _CLEF[g["key"]] if g else None
                e.clef_x = (g["x0"] + g["x1"]) / 2.0 if g else None
                if g:
                    got.append(m.number)
                if e.kind == "note" and new[id(e)] != old[id(e)]:
                    d = 7 * e.octave + _STEP.index(e.step) + CLEF_DIA[new[id(e)]][0] - CLEF_DIA[old[id(e)]][0]
                    e.step, e.octave = _STEP[d % 7], d // 7
                    e.alter = _ALT.get(e.accidental, _alter_map(score.key_at(m.number)).get(e.step, 0))
                    if getattr(e, "_orig", None):
                        e._orig = (e.step, e.octave) + tuple(e._orig[2:])
    return sorted(set(got))


def sync_accidentals(score, glyphs, staff_groups):
    """임시표: 글자로 찍힌 것은 넣고, 글자가 없는 것은 뺀다. 반환: 마디들."""
    from score.model import _alter_map
    acc = [g for g in glyphs if g["key"] in ("sharp", "flat", "natural", "dsharp", "dflat")]
    if not acc:
        return []
    got = set()
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for sn in range(1, len(grp) + 1):
            il = _il(grp[sn - 1])
            ns = [e for e in m.elements if e.kind == "note" and e.staff_no == sn and e.src_bbox]
            if not ns:
                continue
            xa, xb = min(_cx(e) for e in ns) - 4 * il, max(_cx(e) for e in ns)
            gs = [dict(g, a=((g["y0"] + g["y1"]) / 2.0 if g["key"] in ("sharp", "natural", "dsharp") else g["y1"] - 0.55 * il * min(1.0, g["size"])))
                  for g in _line_glyphs(acc, grp, sn) if xa < g["x0"] < xb]
            have = {}
            for g in sorted(gs, key=lambda q: -q["x0"]):       # 오른쪽부터: 왼쪽 것은 사이에 다른 임시표가 끼어도 된다
                c = []
                for e in ns:
                    gap = e.src_bbox[0] - g["x1"]
                    if id(e) in have or abs(_cy(e) - g["a"]) > 0.4 * il or not -0.35 * il <= gap <= 3.4 * il:
                        continue
                    mid = [q for q in gs if q is not g and g["x1"] - 0.3 * il < q["x0"] and q["x1"] < e.src_bbox[0] + 0.3 * il]
                    if gap <= 1.0 * il or mid:
                        c.append((gap, e))
                if c:
                    have[id(min(c, key=lambda t: t[0])[1])] = g
            ks = _alter_map(score.key_at(m.number))
            for e in ns:
                g = have.get(id(e))
                if g is not None and e.accidental != _ACC[g["key"]]:
                    e.accidental = _ACC[g["key"]]
                    e.alter = _ALT[e.accidental]
                elif g is None and e.accidental and not any(abs(_cy(e) - q["a"]) < 1.0 * il and 0 < _cx(e) - q["x0"] < 5 * il for q in gs):
                    e.accidental, e.alter = None, ks.get(e.step, 0)
                    e.acc_dx = None
                else:
                    if g is not None:
                        e.acc_dx = float((g["x0"] + g["x1"]) / 2.0 - _cx(e))
                    continue
                if g is not None:
                    e.acc_dx = float((g["x0"] + g["x1"]) / 2.0 - _cx(e))
                got.add(m.number)
            if m.number in got:                               # 같은 마디 뒤쪽의 같은 음에 이어서 적용
                on = {}
                for e in sorted(ns, key=_cx):
                    k = (e.step, e.octave)
                    if e.accidental:
                        on[k] = _ALT.get(e.accidental, 0)
                    elif not e.tie_stop:
                        e.alter = on.get(k, ks.get(e.step, 0))
    return sorted(got)


def _waves_from_glyphs(glyphs, il):
    out = []
    for g in sorted((g for g in glyphs if g["key"] == "wiggle"), key=lambda g: g["y0"]):
        s = next((s for s in out if abs(s[0] - g["x0"]) < 0.3 * il and -0.6 * il < g["y0"] - s[3] < 0.6 * il), None)
        if s:
            s[2], s[3] = max(s[2], g["x1"]), max(s[3], g["y1"])
        else:
            out.append([g["x0"], g["y0"], g["x1"], g["y1"]])
    return out


def _waves_from_ink(gray, ys, x1, ya, yb, il):
    """머리 왼쪽 끝 x1의 왼쪽에 선 세로 물결 [x0, y0, x1, y1] 하나(그림뿐인 악보)."""
    H, W = gray.shape[:2]
    xa, xb = int(max(0, x1 - 2.3 * il)), int(min(W, x1 - 0.12 * il))
    y0, y1 = int(max(0, ya - 1.8 * il)), int(min(H, yb + 1.8 * il))
    if xb - xa < 0.5 * il or y1 - y0 < 2 * il:
        return None
    a = (gray[y0:y1, xa:xb] < 140).astype(np.uint8)
    w = a.shape[1]
    a[a.sum(1) >= 0.9 * w] = 0                              # 오선·덧줄
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((max(3, int(0.22 * il)), 1), np.uint8))
    n, lab, st, _c = cv2.connectedComponentsWithStats(a, connectivity=8)
    for j in range(1, n):
        x, y, bw, bh, ar = (int(v) for v in st[j])
        if bh < 2.2 * il or not 0.3 * il <= bw <= 1.0 * il or x == 0 or x + bw >= w or y == 0 or y + bh >= a.shape[0]:
            continue
        b = lab[y:y + bh, x:x + bw] == j
        r = b.sum(1)
        if (r == 0).any() or np.median(r) > 0.42 * il or ar > 0.5 * bw * bh * 1.2:
            continue
        mid = (b * np.arange(bw)).sum(1) / r
        mid = np.convolve(mid, np.ones(5) / 5, mode="valid")
        d = np.sign(np.where(np.abs(mid - np.median(mid)) < 0.1 * bw, 0, mid - np.median(mid)))
        flips = int((np.diff(d[d != 0]) != 0).sum())
        if flips >= max(3, 0.75 * bh / il) and np.ptp(mid) > 0.3 * bw:
            return [float(xa + x), float(y0 + y), float(xa + x + bw), float(y0 + y + bh)]
    return None


def arpeggios(score, gray, glyphs, staff_groups):
    """화음 왼쪽의 세로 물결. 원본 잉크의 윤곽을 그대로 옮긴다. 반환: 마디들."""
    got = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for sn in range(1, len(grp) + 1):
            ys = grp[sn - 1]
            il = _il(ys)
            ns = sorted((e for e in m.elements if e.kind == "note" and e.staff_no == sn and e.src_bbox and not e.is_grace), key=_cx)
            if not ns:
                continue
            if glyphs:
                ws = [w for w in _waves_from_glyphs(_line_glyphs(glyphs, grp, sn), il) if w[3] - w[1] > 1.8 * il]
            else:
                ws, seen = [], []
                for e in ns:
                    if any(abs(_cx(e) - x) < 1.4 * il for x in seen):
                        continue
                    seen.append(_cx(e))
                    cl = [q for q in ns if abs(_cx(q) - _cx(e)) < 1.4 * il]
                    if len(cl) < 2:
                        continue
                    left = min(q.src_bbox[0] for q in cl)
                    accs = [_cx(q) + q.acc_dx - 0.55 * il for q in cl if q.accidental and q.acc_dx is not None]
                    w = _waves_from_ink(gray, ys, min([left] + accs), min(_cy(q) for q in cl), max(_cy(q) for q in cl), il)
                    if w:
                        ws.append(w)
            for w in ws:
                c = [e for e in ns if -0.3 * il < e.src_bbox[0] - w[2] < 3.2 * il and w[1] - 1.2 * il < _cy(e) < w[3] + 1.2 * il]
                if not c:
                    continue
                e = min(c, key=lambda q: (round(q.src_bbox[0] / il), _cy(q)))
                if any(a.get("kind") == "arpeggio" for q in ns if abs(_cx(q) - _cx(e)) < 1.4 * il for a in q.articulations or []):
                    continue
                hx, hy = _cx(e), _cy(e)
                poly = [[(x - hx, y - hy) for x, y in p] for p in contour(gray, w, 1)]
                e.articulations = list(e.articulations or []) + [
                    {"kind": "arpeggio", "above": True, "dx": (w[0] + w[2]) / 2.0 - hx, "dy": 0.0, "dy0": w[1] - hy, "dy1": w[3] - hy, "poly": poly}]
                got.append(m.number)
    return sorted(set(got))


def brace_shapes(score, gray, staff_groups, staff_left, staff_parts):
    """중괄호의 원본 윤곽 → header_x[줄][위 보표]["brace_poly"] = [x, y, x, y …](위 보표 첫 줄 = 0, 원본 화소). 반환: 수."""
    n = 0
    if getattr(score, "header_x", None) is None:
        score.header_x = {}
    for sid, grp in (staff_groups or {}).items():
        pp = (staff_parts or {}).get(sid) or [0] * len(grp)
        xl = (staff_left or {}).get(sid)
        if xl is None:
            continue
        k = 0
        while k < len(grp) - 1:
            j = k
            while j + 1 < len(grp) and j + 1 < len(pp) and pp[j + 1] == pp[k]:
                j += 1
            if j > k:
                il = _il(grp[k])
                y0, y1 = int(max(0, grp[k][0] - 0.6 * il)), int(min(gray.shape[0], grp[j][4] + 0.6 * il))
                x0, x1 = int(max(0, xl - 3.4 * il)), int(max(0, xl - 0.12 * il))
                if x1 - x0 > 0.5 * il:
                    a = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
                    q, lab, st, _c = cv2.connectedComponentsWithStats(a, connectivity=8)
                    c = [i for i in range(1, q) if st[i][2] <= 2.6 * il and st[i][0] > 0 and st[i][3] >= 0.35 * (grp[j][4] - grp[k][0])]
                    if 1 <= len(c) <= 2:                    # 가운데 뾰족한 곳에서 둘로 끊긴 것도 하나다
                        top, bot = min(st[i][1] for i in c), max(st[i][1] + st[i][3] for i in c)
                        lx, rx = min(st[i][0] for i in c), max(st[i][0] + st[i][2] for i in c)
                        if bot - top >= 0.9 * (grp[j][4] - grp[k][0]) and rx - lx >= 0.4 * il and sum(st[i][3] for i in c) < 1.15 * (bot - top):
                            polys = []
                            b = cv2.copyMakeBorder(np.isin(lab, c).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                            for cc in cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                                cc = cv2.approxPolyDP(cc, 0.6, True)[:, 0, :]
                                if len(cc) >= 3:
                                    polys.append([v for p in cc for v in (float(p[0] - 1 + x0), float(p[1] - 1 + y0 - grp[k][0]))])
                            d = score.header_x.setdefault(sid, {}).setdefault(k + 1, {})
                            for i_, p in enumerate(polys[:2]):
                                d["brace_poly" + ("" if i_ == 0 else "2")] = p
                            d["brace_l"], d["brace_r"] = float(x0 + lx), float(x0 + rx)
                            d["brace_h"] = float(grp[j][4] - grp[k][0])
                            n += 1
            k = j + 1
    return n


def clef_outlines(score, glyphs, staff_groups):
    """줄 머리 낮은음자리표의 윤곽(위 줄 = 0, 원본 화소) → header_x[줄][보표]["clef_poly0…2"]."""
    if getattr(score, "header_x", None) is None:
        score.header_x = {}
    for sid, grp in (staff_groups or {}).items():
        for sn in range(1, len(grp) + 1):
            ys = grp[sn - 1]
            il = _il(ys)
            gs = [g for g in _line_glyphs(glyphs, grp, sn, 3, 3) if g["key"] in _CLEF]
            g = min(gs, key=lambda q: q["x0"], default=None)
            if g is None or not g.get("poly") or len(g["poly"]) > 3 or g["size"] < 0.85:
                continue
            d = score.header_x.setdefault(sid, {}).setdefault(sn, {})
            for i, p in enumerate(g["poly"]):
                d[f"clef_poly{i}"] = [v for x, y in p for v in (g["x0"] + x, g["y0"] + y - ys[0])]
            d["clef_h"] = float(4 * il)


def tail_marks(score, glyphs, staff_groups):
    """줄 끝 예고 조표의 자리(제자리표 여럿 + 새 조표)와 예고 박자표의 자리."""
    for sid, xe in (getattr(score, "staff_tail", None) or {}).items():
        grp = (staff_groups or {}).get(sid) or []
        last = max((m for m in score.measures if m.system == sid), key=lambda q: q.number, default=None)
        b = getattr(last, "_src_bounds", None) if last is not None else None
        if not grp or not b or b[1] > 1e8:
            continue
        il = _il(grp[0])
        gs = [g for g in _line_glyphs(glyphs, grp, 1, 2, 2) if g["x0"] > b[1] - 0.2 * il and g["x1"] < xe + 0.8 * il]
        xs = sorted((g["x0"] + g["x1"]) / 2.0 for g in gs if g["key"] in ("sharp", "flat", "natural"))
        ts = [(g["x0"] + g["x1"]) / 2.0 for g in gs if g["key"].startswith("ts") or g["key"] in ("common", "cut")]
        score.header_x = getattr(score, "header_x", None) or {}
        d = score.header_x.setdefault(sid, {}).setdefault(1, {})
        if xs:
            d["tail_key_xs"] = [float(v) for v in xs]
        if ts:
            d["tail_ts"] = float(sum(ts) / len(ts))


def rests_and_dots(score, gray, glyphs, staff_groups):
    """쉼표의 자리와 점쉼표의 점 자리를 원본에서."""
    from .rebuild import _dot
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind != "rest" or not e.src_bbox or e.staff_no > len(grp) or getattr(e, "synthetic", False):
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            if glyphs:
                g = [g for g in glyphs if g["key"].startswith("rest") and abs((g["x0"] + g["x1"]) / 2.0 - _cx(e)) < 0.6 * il and abs((g["y0"] + g["y1"]) / 2.0 - _cy(e)) < 1.6 * il
                     and (int(g["key"][4:]) == e.duration_base or (g["key"] == "rest1" and e.duration_base in (1, 2)))]
                if len(g) == 1:
                    g = g[0]
                    e.src_bbox = (int(round(g["x0"])), int(round(g["y0"])), int(round(g["x1"] - g["x0"])), int(round(g["y1"] - g["y0"])))
            if not e.dotted or e.double_dot:
                continue
            c = None
            if glyphs:
                ds = [((g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0) for g in glyphs if g["key"] == "dot"]
                ds = [d for d in ds if 0.35 * il < d[0] - _cx(e) < 2.2 * il and abs(d[1] - _cy(e)) < 1.3 * il]
                c = min(ds, key=lambda d: d[0], default=None)
            c = c or _dot(gray, (_cx(e), _cy(e), 0, False, e.src_bbox[2], il), il, True)
            if c:
                e.rest_dot = (float(c[0] - _cx(e)), float((c[1] - ys[0]) / il))


def flag_outlines(score, glyphs, staff_groups):
    """꼬리 글자의 윤곽 → 음의 flag_poly = [[(기둥 x에서, 기둥 끝에서)…]] (원본 화소)."""
    fl = [g for g in glyphs if g["key"].startswith("flag") and g.get("poly")]
    if not fl:
        return
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind != "note" or e.is_grace or e.duration_base < 8 or e.beam_group not in (-1, None) or not e.src_stem or e.staff_no > len(grp):
                continue
            il = _il(grp[e.staff_no - 1])
            up = abs(_cy(e) - e.src_stem[2]) < abs(_cy(e) - e.src_stem[1])
            x, end = e.src_stem[0], e.src_stem[1] if up else e.src_stem[2]
            g = [g for g in fl if g["key"] == {8: "flag8", 16: "flag16", 32: "flag32"}.get(e.duration_base, "") + ("u" if up else "d")
                 and abs(g["x0"] - x) < 0.3 * il and abs((g["y0"] if up else g["y1"]) - end) < 0.7 * il]
            if len(g) == 1:
                g = g[0]
                e.flag_poly = [[(g["x0"] + a - x, g["y0"] + b - end) for a, b in p] for p in g["poly"]]


def brackets(score, gray, staff_groups):
    """셋잇단 괄호: 숫자 양옆 선을 한 직선으로 맞춰 기울기·높이·굵기·양 끝을 잰다(tup_line = (숫자 자리에서 선까지 dy, 굵기))."""
    from score.model import tuplet_groups
    H, W = gray.shape[:2]
    for m in score.measures:
        for els, _c in tuplet_groups(m.elements):
            els = [e for e in els if e.src_bbox]
            if len(els) < 2 or getattr(els[0], "tup_src", None) is None or getattr(els[0], "tup_hide", False) or els[0].staff_no > len((staff_groups or {}).get(m.system) or []):
                continue
            il = _il(staff_groups[m.system][els[0].staff_no - 1])
            xs = [_cx(e) for e in els]
            cx, cy = sum(xs) / len(xs) + els[0].tup_src[0], _cy(els[0]) + els[0].tup_src[1]
            seg = []
            for a, b in ((min(xs) - 1.5 * il, cx - 0.6 * il), (cx + 0.6 * il, max(xs) + 1.5 * il)):
                a, b = int(max(0, a)), int(min(W, b))
                y0, y1 = int(max(0, cy - 2.0 * il)), int(min(H, cy + 2.0 * il))
                if b - a < 1.2 * il or y1 - y0 < il:
                    continue
                r = (gray[y0:y1, a:b] < 140).astype(np.uint8)
                n, lab, st, _q = cv2.connectedComponentsWithStats(r, connectivity=8)
                right = a > cx
                for j in range(1, n):
                    x, y, w, h, ar = (int(v) for v in st[j])
                    if w < 1.0 * il or w < 0.35 * (b - a) or h > 1.6 * il or ar > 0.4 * il * w or x == 0 or x + w >= b - a:
                        continue
                    c = lab[y:y + h, x:x + w] == j
                    q = slice(int(0.04 * w), int(0.82 * w)) if right else slice(int(0.18 * w), int(0.96 * w))
                    cnt = c.sum(0)[q]
                    if (cnt == 0).any() or np.median(cnt) > 0.3 * il:
                        continue
                    px = np.arange(w)[q]
                    yc = ((c * np.arange(h)[:, None]).sum(0)[q]) / cnt
                    k, i = np.polyfit(px, yc, 1)
                    if np.abs(k * px + i - yc).max() > 0.1 * il or abs(k) > 0.6:
                        continue
                    seg.append((right, a + x, a + x + w - 1, float(k), float(i + y + y0 - k * (a + x)), float(np.median(cnt) * np.cos(np.arctan(k)))))
            if not seg:
                continue
            at = [k * cx + i for _r, _a, _b, k, i, _t in seg]
            if len(seg) > 2 or max(at) - min(at) > 0.2 * il or max(q[3] for q in seg) - min(q[3] for q in seg) > 0.05:
                continue
            if len(seg) == 2 and seg[0][0] == seg[1][0]:
                continue
            e = els[0]
            e.tup_slope = sum(q[3] for q in seg) / len(seg)
            e.tup_line = (float(sum(at) / len(at) - cy), float(sum(q[5] for q in seg) / len(seg)))
            lx = next((q[1] for q in seg if not q[0]), None)
            rx = next((q[2] for q in seg if q[0]), None)
            half = (cx - lx) if lx is not None else (rx - cx)       # 한쪽이 오선이나 글자에 붙었으면 숫자를 가운데로 같은 길이
            lx, rx = lx if lx is not None else cx - half, rx if rx is not None else cx + half
            first, last = min(els, key=_cx), max(els, key=_cx)
            e.tup_ext = (float(lx - _cx(first)), float(rx - _cx(last)))


def text_voltas(score, gray, items, staff_groups):
    """인식이 놓친 볼타: 오선 위의 '1.'·'2.' 글자 왼쪽에서 다리를 내리고 오른쪽으로 길게 뻗는 선(네버앤딩 27마디). 반환: 마디들."""
    import re
    H, W = gray.shape[:2]
    ink = gray < 140
    got = []
    for it in items or []:
        t = re.match(r"^\s*([1-9])\s*\.", it.get("text") or "") or re.match(r"^\s*([1-9])\s*$", it.get("text") or "")
        if not t:
            continue
        for sid, grp in (staff_groups or {}).items():
            il = _il(grp[0])
            if not 1.0 * il < grp[0][0] - it["y"] < 8 * il:
                continue
            ms = sorted((m for m in score.measures if m.system == sid and getattr(m, "_src_bounds", None)), key=lambda m: m.number)
            best = None
            for y in range(int(max(1, it["y"] - 2.2 * il)), int(max(1, it["y"] - 0.2 * il))):
                x = int(it["x0"])
                if x >= W or not ink[y, x]:
                    continue
                a = b = x
                while a > 0 and ink[y - 1:y + 2, a - 1].any():
                    a -= 1
                while b < W - 1 and ink[y - 1:y + 2, b + 1].any():
                    b += 1
                if b - a > 4 * il and 0.05 * il < it["x0"] - a < 1.6 * il and (best is None or b - a > best[1] - best[0]):
                    best = (a, b, y)
            if best is None:
                continue
            a, b, y = best
            leg = ink[y:y + int(1.0 * il), a:a + max(2, int(0.25 * il))]
            if not leg.size or not leg.any(axis=1).mean() > 0.95:
                continue
            i = next((k for k in range(len(ms)) if -2.0 * il < a - ms[k]._src_bounds[0] < 5.0 * il), None)      # 마디선 뒤 박자표 다음에서 시작하기도 한다
            if i is None or ms[i].ending:
                continue
            j = i
            while j < len(ms) and not ms[j].ending and ms[j]._src_bounds[0] < b - 1.5 * il:
                ms[j].ending = int(t.group(1))
                j += 1
            ms[i].ending_ys = [float(y)]
            got.append(ms[i].number)
    return got


def drop_chord_headers(items):
    """첫 오선 위의 코드 줄이나 쪽 머리글을 '빠르기말' 한 줄로도 읽어 한 번 더 찍던 것을 뺀다."""
    import re
    ch = re.compile(r"^\(?[A-G][#b♯♭]?(?:maj|min|dim|aug|sus|add|m|M|\+|°|ø|[0-9]|[#b♯♭]|\(|\)|,|-)*(?:/[A-G][#b♯♭]?)?\)?$")
    texts = [it for it in items if it.get("kind") == "text"]
    out = []
    for it in items:
        t = (it.get("text") or "").split()
        if it.get("kind") == "tempo" and t:
            if len(t) >= 2 and all(ch.match(w) for w in t):
                continue
            same = [q for q in texts if abs(q["y"] - it["y"]) < 0.8 * max(q["h"], it["h"]) and q["x1"] > it["x0"] - it["h"] and q["x0"] < it["x1"] + it["h"]]
            if same and "".join(t) == "".join("".join((q.get("text") or "").split()) for q in sorted(same, key=lambda q: q["x0"])):
                continue
        out.append(it)
    return out


def run(score, gray, glyphs, staff_groups, staff_clefs):
    """page_builder가 자기 점검 바로 앞에서 부른다. 반환: 안내 글들."""
    out = []
    glyphs = glyphs or []
    keys = {g["key"] for g in glyphs}
    rests_and_dots(score, gray, glyphs, staff_groups)
    if glyphs:
        clef_outlines(score, glyphs, staff_groups)
        flag_outlines(score, glyphs, staff_groups)
        for m in score.measures:                            # 세뇨: 글꼴마다 기울기가 달라 윤곽째
            for nv in getattr(m, "nav", None) or []:
                if nv.get("kind") == "segno" and nv.get("x") is not None:
                    g = next((g for g in glyphs if g["key"] == "segno" and g.get("poly") and abs((g["x0"] + g["x1"]) / 2.0 - nv["x"]) < 6 and abs((g["y0"] + g["y1"]) / 2.0 - nv["y"]) < 6), None)
                    if g:
                        w, h = (g["x1"] - g["x0"]) / 2.0, (g["y1"] - g["y0"]) / 2.0
                        nv["poly"] = [[(a - w, b - h) for a, b in p] for p in g["poly"]]
        tail_marks(score, glyphs, staff_groups)
        q = sync_clefs(score, glyphs, staff_groups, staff_clefs)
        if q:
            out.append("마디 가운데의 음자리표를 넣고 음이름을 맞췄습니다: " + ", ".join(f"{v}마디" for v in q))
        q = sync_accidentals(score, glyphs, staff_groups)
        if q:
            out.append("PDF에 찍힌 임시표대로 맞췄습니다: " + ", ".join(f"{v}마디" for v in q))
    q = arpeggios(score, gray, glyphs if "wiggle" in keys else [], staff_groups) if not glyphs or "wiggle" in keys else []
    if q:
        out.append("아르페지오(물결)를 넣었습니다: " + ", ".join(f"{v}마디" for v in q))
    return out
