# omr_bridge/glyph_sync.py
"""[v10.10] PDF 음악 글꼴에서 정확히 읽은 기호(pdf_glyphs)로 모델을 맞춘다: 마디 가운데 음자리표, 임시표, 아르페지오.
중괄호와 아르페지오 물결은 글꼴이 없어도(그림뿐인 악보) 원본 잉크의 윤곽을 그대로 딴다."""
import cv2
import numpy as np

_ALT = {"sharp": 1, "flat": -1, "natural": 0, "double-sharp": 2, "flat-flat": -2}
_ACC = {"sharp": "sharp", "flat": "flat", "natural": "natural", "dsharp": "double-sharp", "dflat": "flat-flat"}
_CLEF = {"clefG": "G", "clefF": "F", "clefC": "C", "clefG8": "G", "clefG8a": "G"}


def _clef_of(g, ys):
    """[v11.30] 음자리표 글리프의 내부 키 — 가온음자리표는 걸린 줄까지"""
    from score.layout import c_clef_name
    return c_clef_name((g["y0"] + g["y1"]) / 2.0, ys) if g["key"] == "clefC" else _CLEF[g["key"]]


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
            gs = sorted((g for g in _line_glyphs(glyphs, grp, sn, 3, 3) if g["key"] in _CLEF and grp[sn - 1][0] - 0.8 * il < (g["y0"] + g["y1"]) / 2.0 < grp[sn - 1][4] + 0.8 * il), key=lambda g: g["x0"])      # [v11.0] 오선 밖에 따로 찍은 음자리표는 뺀다
            els = [(m, e) for m in ms for e in sorted((q for q in m.elements if q.staff_no == sn and q.src_bbox), key=_cx)]
            if not gs or not els or gs[0]["x0"] > _cx(els[0][1]):
                continue                                     # 줄 머리 음자리표도 못 읽었으면 믿지 않는다
            head = ((staff_clefs or {}).get(sid) or [])
            cur = head[sn - 1] if sn - 1 < len(head) else ("F" if sn >= 2 else "G")
            if cur not in CLEF_DIA or _clef_of(gs[0], grp[sn - 1]) != cur:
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
                c = _clef_of(g, grp[sn - 1]) if g else c
                new[id(e)] = c
            if all(new[id(e)] == old[id(e)] and bool(e.clef_change) == (id(e) in put) for _m, e in els):
                for _m, e in els:
                    if id(e) in put:
                        e.clef_x = (put[id(e)]["x0"] + put[id(e)]["x1"]) / 2.0
                continue
            for m, e in els:
                g = put.get(id(e))
                e.clef_change = _clef_of(g, grp[sn - 1]) if g else None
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


def sync_accidentals(score, glyphs, staff_groups, only=None):
    """임시표: 글자로 찍힌 것은 넣고, 글자가 없는 것은 뺀다. 반환: 마디들."""
    from score.model import _alter_map
    acc = [g for g in glyphs if g["key"] in ("sharp", "flat", "natural", "dsharp", "dflat")]
    if not acc:
        return []
    got = set()
    for m in score.measures:
        if only is not None and m is not only:
            continue
        grp = (staff_groups or {}).get(m.system) or []
        for sn in range(1, len(grp) + 1):
            il = _il(grp[sn - 1])
            ns = [e for e in m.elements if e.kind == "note" and e.staff_no == sn and e.src_bbox]
            if not ns:
                continue
            lead = not any(q.system == m.system and q.number < m.number for q in score.measures)      # 줄 머리: 조표를 임시표로 잡지 않게 좁게
            xa, xb = min(_cx(e) for e in ns) - (4.0 if lead else 5.5) * il, max(_cx(e) for e in ns)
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


def _waves_from_ink(gray, ys, x1, ya, yb, il, more=2):
    """머리 왼쪽 끝 x1의 왼쪽에 선 세로 물결 [x0, y0, x1, y1] 하나(그림뿐인 악보)."""
    H, W = gray.shape[:2]
    xa, xb = int(max(0, x1 - 2.8 * il)), int(min(W, x1 - 0.12 * il))
    y0, y1 = int(max(0, ya - 1.8 * il)), int(min(H, yb + 1.8 * il))
    if xb - xa < 0.5 * il or y1 - y0 < 2 * il:
        return None
    a = (gray[y0:y1, xa:xb] < 140).astype(np.uint8)
    w = a.shape[1]
    a[a.sum(1) >= 0.9 * w] = 0                              # 오선·덧줄
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((max(3, int(0.28 * il)), 1), np.uint8))
    n, lab, st, _c = cv2.connectedComponentsWithStats(a, connectivity=8)
    for j in range(1, n):
        x, y, bw, bh, ar = (int(v) for v in st[j])
        if more and bh > 2.2 * il and 0.3 * il <= bw <= 1.0 * il and x > 0 and x + bw < w and (y == 0 or y + bh >= a.shape[0]):
            # [v10.60] 두 보표에 걸친 긴 물결이 찾는 범위에서 잘렸다(한남자 55마디) — 넓혀서 다시
            return _waves_from_ink(gray, ys, x1, ya - (8 * il if y == 0 else 0), yb + (8 * il if y + bh >= a.shape[0] else 0), il, more - 1)
        if bh < 2.2 * il or not 0.3 * il <= bw <= 1.0 * il or x == 0 or (x + bw >= w and (lab[y:y + bh, w - 1] == j).mean() > 0.12) or y == 0 or y + bh >= a.shape[0]:
            continue
        b = lab[y:y + bh, x:x + bw] == j
        r = b.sum(1)
        if (r == 0).any() or np.median(r) > (0.5 if bh > 3.2 * il else 0.42) * il or ar > (0.6 if bh < 3.2 * il else 0.75) * bw * bh:
            continue
        mid = (b * np.arange(bw)).sum(1) / r
        mid = np.convolve(mid, np.ones(5) / 5, mode="valid")
        bw_ = bw
        if bh > 3.2 * il:                                    # [v10.40] 비스듬히 기운 물결
            k_ = np.arange(len(mid))
            t_ = np.polyval(np.polyfit(k_, mid, 1), k_)
            mid, bw_ = mid - t_, bw - abs(t_[-1] - t_[0])
        d = np.sign(np.where(np.abs(mid - np.median(mid)) < 0.1 * bw_, 0, mid - np.median(mid)))
        flips = int((np.diff(d[d != 0]) != 0).sum())
        if flips >= max(3, 0.75 * bh / il) and np.ptp(mid) > 0.3 * bw_:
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
            # [v11.30] 두 보표에 걸친 물결은 보표 경계에서 잘라 읽으면 한쪽 토막만 남는다(Sur la plage) — 줄 전체에서 이은 뒤 이 보표에 닿는 것을 고른다
            mine = [g for g in glyphs or [] if grp[0][0] - 6 * il < (g["y0"] + g["y1"]) / 2.0 < grp[-1][4] + 6 * il]
            ws = [w for w in _waves_from_glyphs(mine, il) if w[3] - w[1] > 1.8 * il and w[1] < ys[4] + 1.8 * il and w[3] > ys[0] - 1.8 * il]
            from_g = len(ws)
            if True:                                          # [v10.60] 글꼴 물결이 하나라도 있으면 나머지 화음은 찾지 않던 것을 화음마다로(한남자 55마디)
                #                                               [v10.40] 물결이 글꼴로 읽히지 않은 PDF도 잉크에서(사랑하기 때문에 끝마디)
                seen = []
                for e in ns:
                    if any(-0.3 * il < e.src_bbox[0] - w[2] < 3.2 * il and w[1] - 1.2 * il < _cy(e) < w[3] + 1.2 * il for w in ws[:from_g]):
                        continue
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
            if from_g:                                        # 물결의 끝 꼬리는 다른 글자로 찍혀 빠진다 — 이어진 잉크 끝까지(오선 줄은 건너서)
                H, W = gray.shape[:2]
                for w in ws[:from_g]:
                    xa, xb = int(max(0, w[0] - 0.1 * il)), int(min(W, w[2] + 0.1 * il))
                    for k, s_ in ((1, -1), (3, 1)):
                        y, last = int(round(w[k])), int(round(w[k]))
                        while 0 < y < H - 1 and abs(y - w[k]) < 0.7 * il:
                            r_ = gray[y, xa:xb] < 140
                            if not r_.any():
                                break
                            if r_.mean() < 0.62:
                                last = y
                            y += s_
                        w[k] = float(last + (1 if s_ > 0 else 0))
            for w in ws:
                c = [e for e in ns if -0.3 * il < e.src_bbox[0] - w[2] < 3.2 * il and w[1] - 1.2 * il < _cy(e) < w[3] + 1.2 * il]
                if not c:
                    continue
                e = min(c, key=lambda q: (round(q.src_bbox[0] / il), _cy(q)))
                if any(a.get("kind") == "arpeggio" and abs(_cx(q) + a["dx"] - (w[0] + w[2]) / 2.0) < 0.6 * il and min(w[3], _cy(q) + a["dy1"]) - max(w[1], _cy(q) + a["dy0"]) > 0.5 * min(w[3] - w[1], a["dy1"] - a["dy0"])
                       for q in m.elements if q.kind == "note" and q.src_bbox for a in q.articulations or []):
                    continue                                  # 두 보표가 함께 쓰는 물결은 한 번만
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
        # [v10.20] 노래 줄이 빠진 전주에서 피아노 두 보표를 딴 파트로 읽은 것: 중괄호가 둘을 감싸면 한 파트다(눈을 보고 말해요 1쪽)
        for a in range(len(grp) - 1):
            if len(pp) > a + 1 and pp[a] != pp[a + 1] and pp.count(pp[a]) == 1 and pp.count(pp[a + 1]) == 1:
                il = _il(grp[a])
                r = (gray[int(max(0, grp[a][0])):int(grp[a + 1][4]), int(max(0, xl - 4.4 * il)):int(max(1, xl - 0.12 * il))] < 140).astype(np.uint8)
                if not r.size:
                    continue
                n_, _l, st_, _c = cv2.connectedComponentsWithStats(r, connectivity=8)
                hs = [int(q[3]) for q in st_[1:] if 0.3 * il <= q[2] <= 3.4 * il and q[3] >= 0.35 * r.shape[0]]
                # 합창을 묶는 대괄호는 마디선이 보표 사이를 잇지 않는다(첫눈·아 목동아) — 피아노는 잇는다
                g0, g1 = int(grp[a][4] + 0.4 * il), int(grp[a + 1][0] - 0.4 * il)
                bars = [m._src_bounds[1] for m in score.measures if m.system == sid and getattr(m, "_src_bounds", None) and m._src_bounds[1] < gray.shape[1] - 2]
                tied = [bool((gray[g0:g1, max(0, int(x) - int(0.4 * il)):int(x) + int(0.4 * il) + 1] < 140).mean(0).max() > 0.9) for x in bars if g1 > g0]
                if len(tied) < 1 or sum(tied) < 0.7 * len(tied):
                    continue
                if hs and 0.9 * r.shape[0] <= sum(hs) <= 1.1 * r.shape[0] and len(hs) <= 2:
                    pp[a + 1] = pp[a]
                    staff_parts[sid] = pp
        k = 0
        while k < len(grp) - 1:
            j = k
            while j + 1 < len(grp) and j + 1 < len(pp) and pp[j + 1] == pp[k]:
                j += 1
            if j > k:
                il = _il(grp[k])
                y0, y1 = int(max(0, grp[k][0] - 0.6 * il)), int(min(gray.shape[0], grp[j][4] + 0.6 * il))
                x0, x1 = int(max(0, xl - 4.4 * il)), int(max(0, xl - 0.12 * il))
                if x1 - x0 > 0.5 * il:
                    a = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
                    q, lab, st, _c = cv2.connectedComponentsWithStats(a, connectivity=8)
                    c = [i for i in range(1, q) if 0.3 * il <= st[i][2] <= 3.4 * il and st[i][0] > 0 and st[i][3] >= 0.35 * (grp[j][4] - grp[k][0])]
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


def c_heads(score, glyphs, staff_groups, staff_clefs, page_clefs=None):
    """[v11.30] 줄 머리에 찍힌 가온음자리표를 글꼴에서 걸린 줄까지 읽어 맞추고, 음은 적힌 자리를 지킨 채 이름을 바꾼다. 반환: 바꾼 보표 수"""
    from score.layout import CLEF_DIA
    from score.model import _alter_map
    from .ink_check import _STEP
    if staff_clefs is None:
        return 0
    n = 0
    for sid, grp in (staff_groups or {}).items():
        for sn in range(1, len(grp) + 1):
            ys, il = grp[sn - 1], _il(grp[sn - 1])
            gs = [g for g in _line_glyphs(glyphs, grp, sn, 3, 3) if g["key"] in _CLEF and ys[0] - 0.8 * il < (g["y0"] + g["y1"]) / 2.0 < ys[4] + 0.8 * il]
            g = min(gs, key=lambda q: q["x0"], default=None)
            ms = sorted((m for m in score.measures if m.system == sid), key=lambda m: m.number)
            els = [(m, e) for m in ms for e in sorted((q for q in m.elements if q.staff_no == sn and q.src_bbox), key=_cx)]
            if g is None or g["key"] != "clefC" or (els and g["x0"] > _cx(els[0][1])):
                continue
            new = _clef_of(g, ys)
            head = list(staff_clefs.get(sid) or [])
            head += ["F" if i else "G" for i in range(len(head), len(grp))]
            old = head[sn - 1]
            if old == new or old not in CLEF_DIA:
                continue
            head[sn - 1] = new
            for d_ in (staff_clefs, score.staff_clefs, page_clefs):     # 그리기·내보내기가 저마다 들고 있는 사본까지
                if d_ is not None:
                    d_[sid] = list(head)
            n += 1
            for m, e in els:
                if e.clef_change:
                    break
                if e.kind == "note" and e.step:
                    d = 7 * e.octave + _STEP.index(e.step) + CLEF_DIA[new][0] - CLEF_DIA[old][0]
                    e.step, e.octave = _STEP[d % 7], d // 7
                    e.alter = _ALT.get(e.accidental, _alter_map(score.key_at(m.number)).get(e.step, 0))
                    if getattr(e, "_orig", None):
                        e._orig = (e.step, e.octave) + tuple(e._orig[2:])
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
                if g["key"] in ("clefG8", "clefG8a"):
                    break
                d[f"clef_poly{i}"] = [v for x, y in p for v in (g["x0"] + x, g["y0"] + y - ys[0])]
            if g["key"] in ("clefG8", "clefG8a"):            # 음자리표 아래(위)의 작은 8만 옮긴다
                up = g["key"] == "clefG8a"                   # [v11.30] 위의 8 = 한 옥타브 높게
                hs = [q["y1"] - q["y0"] for q in glyphs if q["key"] == "clefG" and q["size"] > 0.85]      # 8이 없는 음자리표의 키
                full = float(np.median(hs)) if hs else 7.0 * il
                cut = min(full, g["y1"] - g["y0"] - 0.6 * il)
                if up:
                    cut = max(g["y1"] - g["y0"] - full, 0.6 * il)
                part = [[(x, y) for x, y in p if (y < cut - 0.1 * il if up else y > cut + 0.1 * il)] for p in g["poly"]]
                if any(part):
                    x_ = [x for p in part for x, _y in p]
                    y_ = [cut + 0.05 * il if up else cut - 0.05 * il] + [y for p in part for _x, y in p]
                    d["clef8"] = [float(g["x0"] + (min(x_) + max(x_)) / 2.0), float(g["y0"] + (min(y_) + max(y_)) / 2.0 - ys[0]), float(max(y_) - min(y_))]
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
        if ts and d.get("tail_ts") is None:
            d["tail_ts"] = float(sum(ts) / len(ts))


def ghost_rests(score, gray, glyphs, staff_groups):
    """[v10.40] 원본에 없는 온·2분쉼표: 쉼표를 글꼴로 읽은 쪽인데 그 자리에 쉼표 글자도 막대 잉크도 없고, 빼도 박자가 맞으면 지운다(봄날은 간다 12마디)."""
    from score import editing
    if sum(1 for g in glyphs or () if g["key"].startswith("rest")) < 3:
        return
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in list(m.elements):
            if e.kind != "rest" or not e.src_bbox or e.staff_no > len(grp) or getattr(e, "synthetic", False):
                continue
            if e.duration_base > 2:                          # [v10.50] 짧은 쉼표는 다른 획(볼타 다리·마디선)을 잘못 읽은 것일 수 있어 잉크로는 못 가린다 — 글자가 없고, 빼야 박자가 맞을 때만
                ys = grp[e.staff_no - 1]
                if any(g["key"].startswith("rest") and abs((g["x0"] + g["x1"]) / 2.0 - _cx(e)) < 1.2 * _il(ys) and abs((g["y0"] + g["y1"]) / 2.0 - _cy(e)) < 2.5 * _il(ys) for g in glyphs) \
                        or editing.validate(score).get(m.number, ("ok",))[0] != "over":
                    continue
                i = m.elements.index(e)
                m.elements.remove(e)
                if editing.validate(score).get(m.number, ("ok",))[0] != "ok":
                    m.elements.insert(i, e)
                continue
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            if any(g["key"].startswith("rest") and abs((g["x0"] + g["x1"]) / 2.0 - _cx(e)) < 1.2 * il and abs((g["y0"] + g["y1"]) / 2.0 - _cy(e)) < 2.5 * il for g in glyphs):
                continue
            if not any(q.kind == "note" and q.staff_no == e.staff_no and not q.is_grace for q in m.elements):
                continue
            x, y, w, h = (int(v) for v in e.src_bbox)
            rows = [r for r in range(max(0, int(y - 0.6 * il)), int(y + h + 0.6 * il)) if all(abs(r - v) > 0.2 * il for v in ys)]
            z = gray[rows, :][:, x + int(0.2 * w):x + max(int(0.8 * w), int(0.2 * w) + 1)] < 150
            if z.size and z.mean() > 0.12:
                continue
            i = m.elements.index(e)
            m.elements.remove(e)
            if editing.validate(score).get(m.number, ("ok",))[0] not in ("ok", "anacrusis", "time_change"):
                m.elements.insert(i, e)


def rests_and_dots(score, gray, glyphs, staff_groups):
    """쉼표의 자리와 점쉼표의 점 자리를 원본에서."""
    from .rebuild import _dot
    ghost_rests(score, gray, glyphs, staff_groups)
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
                    e.rest_seen = e.duration_base >= 4
            if not e.dotted and glyphs and getattr(e, "rest_seen", False) and not any(q.kind == "note" and q.src_bbox and 0 < _cx(q) - _cx(e) < 2.2 * il and q.staff_no == e.staff_no for q in m.elements):
                # [v10.40] 쉼표 옆의 점을 놓쳤다(Gloomy Sunday 4마디)
                e.dotted = any(g["key"] == "dot" and 0.35 * il < (g["x0"] + g["x1"]) / 2.0 - _cx(e) < 1.7 * il and abs((g["y0"] + g["y1"]) / 2.0 - ys[0] - 1.5 * il) < 0.3 * il for g in glyphs)
            if not e.dotted:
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


def double_dots(score, gray, glyphs, staff_groups):
    """겹점: 점음표의 첫 점 바로 오른쪽(1칸 안)에 같은 높이의 점이 또 있으면 겹점음표다. 반환: 마디들."""
    ds = [((g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0) for g in glyphs if g["key"] == "dot"]
    got = set()
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind not in ("note", "rest") or not e.dotted or getattr(e, "dot_gap", None) or not e.src_bbox or e.is_grace or e.staff_no > len(grp):
                continue
            il = _il(grp[e.staff_no - 1])
            r = e.src_bbox[0] + e.src_bbox[2]
            row = sorted(d for d in ds if 0.1 * il < d[0] - r < 3.4 * il and abs(d[1] - _cy(e)) < (0.75 if e.kind == "note" else 1.3) * il)
            for a in row:
                b = [d for d in row if 0.5 * il < d[0] - a[0] < 1.15 * il and abs(d[1] - a[1]) < 0.12 * il]
                if a[0] - r < 1.7 * il and b and not any(q.kind == "note" and q.src_bbox and r < _cx(q) < b[0][0] for q in m.elements if q.staff_no == e.staff_no):
                    e.double_dot = True
                    e.dot_gap = float(b[0][0] - a[0])
                    if e.kind == "note":
                        e.dot_dx = float(a[0] - _cx(e))
                    got.add(m.number)
                    break
    return sorted(got)


def octave_clefs(score, staff_groups):
    """작은 8이 붙은 높은음자리표: 인식기는 실제로 나는 음(한 옥타브 아래)을 주지만 우리 악보는 적힌 자리로 그린다.
    한 줄의 음 대부분이 꼭 한 옥타브 낮으면 적힌 음으로 올린다(소리는 재생할 때 다시 내린다). 반환: 줄 수."""
    from score.layout import CLEF_DIA
    from .ink_check import _STEP
    n = 0
    for sid, grp in (staff_groups or {}).items():
        for sn in range(1, len(grp) + 1):
            if not ((getattr(score, "header_x", None) or {}).get(sid, {}).get(sn) or {}).get("clef8"):
                continue
            ys, il = grp[sn - 1], _il(grp[sn - 1])
            ns = [e for m in score.measures if m.system == sid for e in m.elements if e.kind == "note" and e.staff_no == sn and e.src_bbox]
            off = {id(e): CLEF_DIA["G"][0] - int(round((_cy(e) - ys[0]) / (il / 2.0))) - (7 * e.octave + _STEP.index(e.step)) for e in ns}
            low = [e for e in ns if 6 <= off[id(e)] <= 8]
            if len(low) >= 0.6 * max(1, len(ns)):
                n += 1
                for e in low:
                    e.octave += 1
                    if getattr(e, "_orig", None):
                        e._orig = (e.step, e.octave) + tuple(e._orig[2:])
    return n


def key_changes(score, glyphs, staff_groups):
    """마디 머리에 나란히 찍힌 조표(제자리표 여럿 + 새 조표)를 글자에서 읽는다. 보표가 둘 이상이고 모두 같을 때만. 반환: 마디들."""
    from score.model import _alter_map
    acc = [g for g in glyphs if g["key"] in ("sharp", "flat", "natural")]
    ms = sorted(score.measures, key=lambda q: q.number)
    got = []
    for i, m in enumerate(ms):
        grp = (staff_groups or {}).get(m.system) or []
        b = getattr(m, "_src_bounds", None)
        if len(grp) < 2 or not b or i == 0 or ms[i - 1].system != m.system:
            continue
        per, xs0 = [], None
        for sn in range(1, len(grp) + 1):
            il = _il(grp[sn - 1])
            first = min((e.src_bbox[0] for e in m.elements if e.staff_no == sn and e.src_bbox and not e.is_grace), default=None)
            run, x = [], b[0]
            for g in sorted((g for g in _line_glyphs(acc, grp, sn, 1.5, 1.5) if b[0] - 0.4 * il < g["x0"] < b[1]), key=lambda g: g["x0"]):
                if g["x0"] - x > (2.2 if not run else 1.6 if run[-1]["key"] == "natural" and g["key"] != "natural" else 0.8) * il or (first is not None and g["x1"] > first - 0.2 * il):
                    break
                run.append(g)
                x = g["x1"]
            per.append(tuple(g["key"] for g in run))
            if sn == 1:
                xs0, gap = [(g["x0"] + g["x1"]) / 2.0 for g in run], (first - run[-1]["x1"]) / il if run and first is not None else 9
        if not per[0] or len(set(per)) != 1 or (len(per[0]) == 1 and gap < 1.6):
            continue
        ns, nf = per[0].count("sharp"), per[0].count("flat")
        if ns and nf or max(ns, nf) > 7:
            continue
        val = ns or -nf
        old = score.key_at(ms[i - 1].number)
        if val == old or (m.key_change is not None and (m.key_change == val or not (ns or nf))):
            continue
        m.key_change = val
        got.append(m.number)
        ks = _alter_map(val)
        for q in ms[i:]:                                      # 다음 조표까지: 임시표 없는 음을 새 조표대로
            if q is not m and q.key_change is not None:
                break
            seen = {}
            for e in sorted((e for e in q.elements if e.kind == "note"), key=lambda e: e.src_x or 0):
                k = (e.staff_no, e.step, e.octave)
                if e.accidental:
                    seen[k] = _ALT.get(e.accidental, e.alter)
                else:
                    e.alter = seen.get(k, ks.get(e.step, 0))
    return got


def ink_voltas(score, gray, staff_groups):
    """인식이 통째로 놓친 볼타를 원본 선에서: 마디 머리 근처에서 다리를 내리고 오른쪽으로 길게 뻗는 선 + 그 아래 왼쪽의 숫자 1~4. 반환: 마디들."""
    from .pdf_glyphs import looks_like
    H, W = gray.shape[:2]
    ink = gray < 140
    got = []
    lines = sorted(staff_groups or {})
    for li, sid in enumerate(lines):
        grp = staff_groups[sid]
        if not grp:
            continue
        il, top = _il(grp[0]), grp[0][0]
        up = staff_groups[lines[li - 1]][-1][4] + il if li and staff_groups[lines[li - 1]] else 1
        ms = sorted((m for m in score.measures if m.system == sid and getattr(m, "_src_bounds", None)), key=lambda q: q.number)
        for i, m in enumerate(ms):
            if m.ending:
                continue
            b0, b1 = m._src_bounds[0], min(m._src_bounds[1], W)
            for y in range(int(max(up, top - 7 * il, 2)), int(max(3, top - 1.2 * il))):
                xs = int(b0 + 3.2 * il) if i or b1 - b0 > 6 * il else int(b0 + 1.5 * il)
                if xs >= W or not ink[y, xs] or b1 - b0 < 4 * il:
                    continue
                row = ink[y - 1:y + 2].any(0)
                a = xs
                while a > 0 and row[a - 1]:
                    a -= 1
                e = xs
                while e < W - 1 and row[e + 1]:
                    e += 1
                if not (-1.5 if i else -4.5) * il < a - b0 < 3.0 * il or e - a < 4 * il or a < 2:
                    continue
                w = max(2, int(0.25 * il))
                leg = ink[y:y + int(1.0 * il), a:a + w]
                if leg.any(axis=1).mean() < 0.95 or leg.mean() > 0.95 or ink[max(0, y - int(0.5 * il)):y - 2, a:a + w].any(axis=1).mean() > 0.5:
                    continue
                # [v10.50] 볼타 선은 가늘다. 두꺼운 것은 빔이다(진혼 2쪽: 빔을 선으로, 코드 F를 숫자 1로 읽었다)
                mid = ink[max(0, y - int(0.6 * il)):y + int(0.6 * il), a + w + 2:max(a + w + 3, e - w - 2)]
                if mid.size and np.median(mid.sum(0)) > 0.35 * il:
                    continue
                best = None
                # 숫자는 선 아래 안쪽에, 또는 다리 바깥 왼쪽에 찍힌다(다시 사랑한다 말할까)
                for rx0, ry0, rx1, ry1 in ((a + 0.3 * il, y + 0.2 * il, a + 2.8 * il, y + 2.4 * il), (a - 2.6 * il, y - 2.4 * il, a - 1, y + 1.5 * il)):
                    rx0, ry0 = int(max(0, rx0)), int(max(0, ry0))
                    r = ink[ry0:int(ry1), rx0:int(rx1)].astype(np.uint8)
                    if best is not None and best[0][0] >= 0.7 or not r.size:
                        continue
                    n, lab, st, _c = cv2.connectedComponentsWithStats(r, connectivity=8)
                    for j in range(1, n):
                        x_, y_, w_, h_, ar = (int(v) for v in st[j])
                        if 0.6 * il <= h_ <= 1.7 * il and 0.2 * il <= w_ <= 1.2 * il and x_ > 0 and y_ + h_ < r.shape[0]:
                            s = (lab[y_:y_ + h_, x_:x_ + w_] == j).astype(np.uint8) * 255
                            v = max((looks_like(s, d) or 0, d) for d in "1234")
                            if best is None or v > best[0]:
                                best = (v, rx0 + x_, ry0 + y_ + h_ / 2.0, h_)
                src = {"text": best[0][1], "x0": float(best[1]), "y": float(best[2]), "h": float(best[3]), "lx": float(a)} if best else None
                best = best[0] if best else None
                if best is None or best[0] < 0.7:
                    continue
                j = i
                while j < len(ms) and not ms[j].ending and ms[j]._src_bounds[0] < e - 1.5 * il:
                    ms[j].ending = int(best[1])
                    j += 1
                m.ending_ys = [float(y + 1)]
                m.ending_src = src
                got.append(m.number)
                break
    return got


def volta_rows(score, gray, staff_groups):
    """보표마다 되풀이해 찍은 볼타 선(다시 사랑한다 말할까): 첫 보표의 볼타와 같은 자리에서 시작하는 선을 아래 보표 위에서 찾는다."""
    W = gray.shape[1]
    ms = sorted(score.measures, key=lambda q: q.number)
    for i, m in enumerate(ms):
        ys_ = getattr(m, "ending_ys", None)
        grp = (staff_groups or {}).get(m.system) or []
        b = getattr(m, "_src_bounds", None)
        if not m.ending or not ys_ or len(grp) < 2 or not b or (i and ms[i - 1].ending == m.ending and ms[i - 1].system == m.system):
            continue
        add = []
        for sn in range(2, len(grp) + 1):
            il = _il(grp[sn - 1])
            top = grp[sn - 1][0]
            if any(top - 7 * il < y < top for y in ys_):
                continue
            x0, x1 = int(max(0, b[0] + 1.0 * il)), int(min(W, b[1] - 1.0 * il))
            if x1 - x0 < 3 * il:
                continue
            up = grp[sn - 2][4] + 0.8 * il
            for y in range(int(max(up, top - 6 * il)), int(top - 0.6 * il)):
                if (gray[y - 1:y + 2, x0:x1] < 140).any(0).mean() > 0.97:
                    a = x0                                    # 왼쪽 끝에 아래로 뻗은 다리
                    while a > 0 and (gray[y - 1:y + 2, a - 1] < 140).any():
                        a -= 1
                    leg = gray[y:y + int(1.0 * il), a:a + max(2, int(0.25 * il))] < 140
                    if abs(a - b[0]) < 3.5 * il and leg.size and leg.any(axis=1).mean() > 0.95:
                        add.append(float(y + 1))
                        break
        if add:
            m.ending_ys = sorted(list(ys_) + add)


def drop_inner_voltas(score, staff_groups):
    """[v10.90] 볼타 꺾쇠는 줄의 맨 위 보표 위에 찍힌다. 맨 위 보표보다 아래(두 보표 사이)에만 있는 것은 셈여림 쐐기의 두 줄을 잘못 읽은 것이다
    (An die Tauben 10마디). 보표마다 되풀이해 찍은 볼타는 맨 위에도 있으므로 남는다. 반환: 마디들."""
    out = []
    for m in score.measures:
        ys = getattr(m, "ending_ys", None)
        grp = (staff_groups or {}).get(m.system) or []
        if getattr(m, "ending", None) and ys and len(grp) > 1 and min(ys) > grp[0][4]:
            m.ending, m.ending_ys, m.ending_src = None, None, None
            m.ending_cont = False
            out.append(m.number)
    return out


def volta_labels(score, gray):
    """[v10.50] 보표마다 되풀이된 볼타의 번호: 첫 줄의 번호와 같은 모양이 아랫줄의 같은 자리에도 찍혀 있으면 그 자리에 그린다
    (예전에는 줄이 둘 이상이면 원본 자리를 버리고 늘 선 안쪽에 '1.'로 그렸다). ending_src["rows"] = [첫 줄에서의 차이 또는 None]."""
    for m in score.measures:
        ys_, s = getattr(m, "ending_ys", None), getattr(m, "ending_src", None)
        if not ys_ or not s or len(ys_) < 2 or not s.get("h"):
            continue
        h, w = float(s["h"]), max(0.7 * float(s["h"]), float(s.get("x1", s["x0"])) - float(s["x0"]))
        cut = lambda dy: gray[int(max(0, s["y"] + dy - 0.65 * h)):int(max(0, s["y"] + dy - 0.65 * h)) + int(1.3 * h), int(max(0, s["x0"] - 2)):int(s["x0"] + w)].astype(float)
        k = min(range(len(ys_)), key=lambda i: abs(ys_[i] - s["y"]))      # 번호를 잰 줄
        t, rows = cut(0.0), []
        for i, y in enumerate(ys_):
            best = 1.0 if i == k else 0.0
            dy = float(y - ys_[k])
            for d in range(-3, 4) if i != k else ():
                c = cut(dy + d)
                if c.shape == t.shape and c.size and c.std() > 5 and t.std() > 5:
                    v = float(np.corrcoef(c.ravel(), t.ravel())[0, 1])
                    if v > best:
                        best, off = v, dy + d
            rows.append((0.0 if i == k else off) if best > 0.75 else None)
        s["rows"] = rows


def lone_fermatas(score, glyphs, staff_groups):
    """보표 사이의 늘임표 하나를 위아래 두 보표가 함께 가져 둘로 그려지던 것: 자리를 재지 못한 쪽에서 뺀다. 반환: 마디들."""
    keys = [g for g in glyphs if g["key"] in ("fermata", "fermatab")]
    got = []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        fs = [e for e in m.elements if getattr(e, "fermata", None) and e.src_bbox and e.staff_no <= len(grp)]
        for e in fs:
            if getattr(e, "ferm_src", None):
                continue
            il = _il(grp[e.staff_no - 1])
            pair = any(q is not e and q.staff_no != e.staff_no and getattr(q, "ferm_src", None) and abs(_cx(q) - _cx(e)) < 1.6 * il for q in fs)
            none = keys and not any(abs((g["x0"] + g["x1"]) / 2.0 - _cx(e)) < 2 * il for g in _line_glyphs(keys, grp, e.staff_no))
            if pair or none:
                e.fermata = False
                got.append(m.number)
    return got


def glyph_graces(score, gray, glyphs, staff_groups):
    """[v10.30] 글꼴 크기로 앞꾸밈음과 본음을 가린다: 보통 크기 머리를 꾸밈음으로 읽은 것은 본음으로, 작은 머리는 꾸밈음으로 넣는다. 반환: 마디들."""
    from . import grace_ink
    big = [((g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0) for g in glyphs if g["key"] in ("head", "half") and g["size"] > 0.9]
    if len(big) < 10:
        return []

    def groups(sid, sn, ys):
        grp = staff_groups[sid]
        lim = ((grp[sn - 2][4] + ys[0]) / 2.0 if sn > 1 else -1e9, (ys[4] + grp[sn][0]) / 2.0 if sn < len(grp) else 1e9)
        return grace_ink.from_glyphs(glyphs, gray, ys, ylim=lim)
    small = any(groups(sid, sn, ys) for sid, grp in staff_groups.items() for sn, ys in enumerate(grp, 1))
    if not small:
        return []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind == "note" and e.is_grace and e.src_bbox and e.staff_no <= len(grp):
                il = _il(grp[e.staff_no - 1])
                if e.src_bbox[2] > 1.05 * il and any(abs(x - _cx(e)) < 0.3 * il and abs(y - _cy(e)) < 0.3 * il for x, y in big):
                    e.is_grace = False
    return grace_ink.sync(score, gray, staff_groups, singles=True, groups=groups)


def heads_by_glyph(score, glyphs, staff_groups):
    """[v10.30] 글꼴로 읽은 온음표·2분음표 머리와 음길이를 맞춘다(겁쟁이 61마디: 온음표를 점4분으로). 반환: 마디들."""
    out = set()
    hs = [((g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0, g["key"]) for g in glyphs if g["key"] in ("whole", "half", "head") and g["size"] > 0.85]
    if len(hs) < 10:
        return []
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for e in m.elements:
            if e.kind != "note" or e.is_grace or not e.src_bbox or e.staff_no > len(grp) or getattr(e, "synthetic", False) or getattr(e, "head", "") or e.beam_group not in (-1, None):
                continue
            il = _il(grp[e.staff_no - 1])
            q = {k for x, y, k in hs if abs(x - _cx(e)) < 0.45 * il and abs(y - _cy(e)) < 0.3 * il}
            if len(q) != 1:
                continue
            k = q.pop()
            want = {"whole": 1, "half": 2}.get(k)
            if want and e.duration_base != want:
                e.duration_base = want
                e.dotted = any(g["key"] == "dot" and 0 < g["x0"] - e.src_bbox[0] - e.src_bbox[2] < 1.6 * il and abs((g["y0"] + g["y1"]) / 2.0 - _cy(e)) < 0.8 * il for g in glyphs)
                if want == 1:
                    e.src_stem = None
                out.add(m.number)
    # 온음표 글자 자리에 딱 맞는 음이 없고, 비스듬히 걸친 음이 하나 있으면 그 음을 온음표로 옮긴다(다행이다 14마디: 제자리표와 온음표를 묶어 2분음표로)
    from .ink_check import _DIA_TOP, _STEP
    from score.model import _alter_map
    for g in glyphs:
        if g["key"] != "whole" or g["size"] <= 0.85:
            continue
        x, y = (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0
        for m in score.measures:
            grp = (staff_groups or {}).get(m.system) or []
            near = [e for e in m.elements if e.kind == "note" and e.src_bbox and not e.is_grace and e.staff_no <= len(grp)
                    and abs(_cx(e) - x) < 0.95 * _il(grp[e.staff_no - 1]) and abs(_cy(e) - y) < 0.75 * _il(grp[e.staff_no - 1])]
            if not near:
                continue
            il = _il(grp[near[0].staff_no - 1])
            if len(near) != 1 or near[0].duration_base == 1 or any(abs(hx - _cx(near[0])) < 0.4 * il and abs(hy - _cy(near[0])) < 0.3 * il for hx, hy, _k in hs):
                break
            e = near[0]
            ys = grp[e.staff_no - 1]
            cl = ((getattr(score, "staff_clefs", None) or {}).get(m.system) or [])
            clef = cl[e.staff_no - 1] if e.staff_no - 1 < len(cl) else ("F" if e.staff_no >= 2 else "G")
            dia = _DIA_TOP.get(clef, 38) - int(round((y - ys[0]) / (il / 2.0)))
            e.src_bbox = (int(round(g["x0"])), int(round(g["y0"])), int(round(g["x1"] - g["x0"])), int(round(g["y1"] - g["y0"])))
            e.src_x, e.duration_base, e.dotted, e.src_stem, e.synthetic = int(g["x0"]), 1, False, None, False
            if (e.step, e.octave) != (_STEP[dia % 7], dia // 7):
                e.step, e.octave = _STEP[dia % 7], dia // 7
                e.alter, e.accidental = _alter_map(score.key_at(m.number)).get(e.step, 0), None
            e._orig = (e.step, e.octave, e.duration_base, e.src_x)
            out.add(m.number)
            break
    if out:
        sync_accidentals(score, glyphs, staff_groups)
    return sorted(out)


def ornaments(score, glyphs, staff_groups):
    """[v10.30] 글꼴로 읽은 모르덴트·프랄트릴러·트릴·턴을 가장 가까운 음에 원본 자리로 붙인다(사랑합니다 29·37마디). 반환: 마디들."""
    out = set()
    for g in glyphs:
        k = {"mordent": "mordent", "imordent": "imordent", "trill": "trill", "turn": "turn"}.get(g["key"])
        if not k or g["score"] < 0.85:
            continue
        gx, gy, best = (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0, None
        for m in score.measures:
            grp = (staff_groups or {}).get(m.system) or []
            for e in m.elements:
                if e.kind != "note" or not e.src_bbox or e.is_grace or e.staff_no > len(grp):
                    continue
                il = _il(grp[e.staff_no - 1])
                d = abs(gy - _cy(e))
                if abs(_cx(e) - gx) < 1.4 * il and d < 8 * il and (best is None or d < best[0]):
                    best = (d, e, m, il)
        if best is None:
            continue
        _d, e, m, il = best
        mates = [q for q in m.elements if q is e or (e.chord_group not in (None, -1) and q.chord_group == e.chord_group)]
        if any(a.get("kind") in ("mordent", "imordent", "trill", "turn") for q in mates for a in q.articulations or []):
            continue
        e.articulations = list(e.articulations or []) + [{"kind": k, "above": gy < _cy(e), "dx": float(gx - _cx(e)), "dy": float(gy - _cy(e))}]
        out.add(m.number)
    return sorted(out)


def tail_clefs(score, glyphs, staff_groups):
    """[v10.30] 줄 끝에 작게 찍힌 예고 음자리표를 음표·악센트로 읽은 것(체념 49마디): 그 자리의 거짓 음을 지우고 원본 윤곽대로 그린다.
    뒤에 음이 더 있는 자리(마디 중간의 음자리표 바뀜)는 건드리지 않는다. 반환: 마디들."""
    out = set()
    for g in glyphs:
        if g["key"] not in ("clefG", "clefF") or not g.get("poly") or not 0.6 <= g["size"] <= 0.92:
            continue
        gx, gy = (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0
        for sid, grp in (staff_groups or {}).items():
            for sn, ys in enumerate(grp, 1):
                il = _il(ys)
                if not ys[0] - il < gy < ys[4] + il:
                    continue
                ms = [m for m in score.measures if m.system == sid]
                al = [(m, e) for m in ms for e in m.elements if e.staff_no == sn and e.src_bbox]
                inside = [(m, e) for m, e in al if g["x0"] - 0.2 * il < _cx(e) < g["x1"] + 0.2 * il]
                if any(_cx(e) >= g["x1"] + 0.2 * il for _m, e in al) or any(e.clef_change and abs((getattr(e, "clef_x", None) or 1e9) - gx) < 2 * il for _m, e in al):
                    continue
                m = next((m for m in ms if getattr(m, "_src_bounds", None) and m._src_bounds[0] <= gx < m._src_bounds[1] + 0.5 * il), None)
                if m is None or not ms or gx < min(q._src_bounds[0] for q in ms if getattr(q, "_src_bounds", None)) + 5 * il:
                    continue
                for q, e in inside:
                    q.elements.remove(e)
                    score.arcs[:] = [a for a in score.arcs if a.start is not e and a.stop is not e]
                m.nav = list(getattr(m, "nav", None) or []) + [{"kind": "figure", "x": gx, "y": gy, "h": g["y1"] - g["y0"], "symbol_only": True,
                                                                  "poly": [[(a - (g["x1"] - g["x0"]) / 2.0, b - (g["y1"] - g["y0"]) / 2.0) for a, b in p] for p in g["poly"]],
                                                                  "holes": [[(a - (g["x1"] - g["x0"]) / 2.0, b - (g["y1"] - g["y0"]) / 2.0) for a, b in p] for p in g.get("holes") or []]}]
                out.add(m.number)
    return sorted(out)


def sync_fermatas(score, glyphs, staff_groups):
    """[v10.30] 글꼴로 읽은 늘임표마다 가장 가까운 음에 붙인다 — 뒤집힌 늘임표의 활을 이음줄로 읽어 점이 빠졌다(사랑해도 될까요 41마디).
    그 자리에 겹친 이음줄은 뺀다. 반환: 마디들."""
    out = set()
    for g in glyphs:
        if g["key"] not in ("fermata", "fermatab"):
            continue
        gx, gy, best = (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0, None
        have = False
        for m in score.measures:
            grp = (staff_groups or {}).get(m.system) or []
            for e in m.elements:
                if not e.src_bbox or e.is_grace or e.staff_no > len(grp):
                    continue
                il = _il(grp[e.staff_no - 1])
                fs = getattr(e, "ferm_src", None)
                if fs and abs(_cx(e) + fs[0] - gx) < 1.0 * il and abs(_cy(e) + fs[1] - gy) < 1.2 * il:
                    have = True
                d = gy - _cy(e)
                if abs(_cx(e) - gx) > 1.3 * il or abs(d) > 9 * il or (d < 0) != (g["key"] == "fermata"):
                    continue
                if best is None or abs(d) < best[0]:
                    best = (abs(d), e, m, il)
        if have or best is None:
            continue
        _d, e, m, il = best
        e.fermata, e.ferm_src = True, (float(gx - _cx(e)), float(gy - _cy(e)), g["key"] == "fermata")
        out.add(m.number)
        for a in list(getattr(score, "arcs", None) or []):
            c = getattr(a, "src_curve", None)
            if c and g["x0"] - 0.4 * il < min(c[0], c[6]) and max(c[0], c[6]) < g["x1"] + 0.4 * il and abs((c[1] + c[7]) / 2.0 - gy) < 1.2 * il:
                score.arcs.remove(a)
    return sorted(out)


def snap_dashes(score, gray):
    """가사 붙임표의 자리·길이·굵기를 원본 잉크에서(글자 상자는 실제 획보다 넓다 — 오직 너뿐인 나를)."""
    H, W = gray.shape[:2]
    for m in score.measures:
        for nv in list(getattr(m, "nav", None) or []):
            if nv.get("kind") != "lyric_dash" or not nv.get("hw"):
                continue
            hw, r = float(nv["hw"]), max(6.0, 0.35 * float(nv.get("h") or 20))
            far = max(10.0, 1.2 * float(nv.get("h") or 20))
            box = gray[int(max(0, nv["y"] - far)):int(min(H, nv["y"] + far)), int(max(0, nv["x"] - 1.2 * hw)):int(min(W, nv["x"] + 1.2 * hw))]
            if box.size:                                     # [v10.40] 붙임표처럼 생긴 가로획이 없으면 긋지 않는다(글꼴이 없는 PDF — 글자 정보에만 있는 붙임표).
                n, _l, st, _c = cv2.connectedComponentsWithStats((box < 140).astype(np.uint8), connectivity=8)      # 옆 글자의 잉크를 붙임표로 보지 않게 모양까지 본다
                if not any(st[j][2] >= 0.2 * hw and st[j][3] <= 0.35 * st[j][2] + 2 for j in range(1, n)):
                    m.nav.remove(nv)
                    continue
            x0, y0 = int(max(0, nv["x"] - hw)), int(max(0, nv["y"] - r))
            a = (gray[y0:int(min(H, nv["y"] + r)), x0:int(min(W, nv["x"] + hw))] < 140).astype(np.uint8)
            if a.size == 0:
                continue
            n, _l, st, c = cv2.connectedComponentsWithStats(a, connectivity=8)
            q = [j for j in range(1, n) if st[j][2] >= 0.25 * hw and st[j][3] <= 0.3 * st[j][2] + 2 and st[j][1] > 0 and st[j][1] + st[j][3] < a.shape[0]]
            q = sorted((j for j in q if st[j][0] > 0 or len(q) == 1), key=lambda j: abs(x0 + c[j][0] - nv["x"]))[:1]      # 옆 붙임표까지 걸치면 가운데 것
            if len(q) == 1:
                x, y, w, h, ar = (int(v) for v in st[q[0]])
                nv["x"], nv["y"], nv["hw"], nv["h"] = float(x0 + x + w / 2.0), float(y0 + c[q[0]][1]), float(w), float(max(2.0, ar / w) / 0.07)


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


def bare_stems(score, gray, glyphs, staff_groups):
    """[v10.30] 꼬리 수를 원본에서: 박자를 맞추려고 짧게 잡은 음이 원본에는 꼬리 없는 4분음표인 것(다행이다 13마디·겁쟁이 5마디).
    빔이 없는 검은 음표의 기둥 끝에 꼬리가 없으면 4분, 있으면 그 수대로 고친다. 글꼴로 읽은 꼬리와 잉크가 같은 말을 할 때만. 반환: 마디들."""
    from .rebuild import _glyph_flag, _ink_flags, _line_thickness, _runs
    fonts = sum(1 for g in glyphs if g["key"] == "head") >= 10
    H, W = gray.shape[:2]
    out = set()
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        done = set()
        for e in m.elements:
            if e.kind != "note" or e.is_grace or e.duration_base not in ((4, 8, 16, 32) if fonts else (8, 16, 32)) or e.beam_group not in (-1, None) or getattr(e, "src_beams", None) \
                    or not e.src_stem or not e.src_bbox or e.staff_no > len(grp) or getattr(e, "synthetic", False) or getattr(e, "head", "") or id(e) in done:
                continue
            ch = [q for q in m.elements if q is e or (e.chord_group not in (None, -1) and q.chord_group == e.chord_group and q.kind == "note" and q.src_bbox)]
            done.update(id(q) for q in ch)
            ys = grp[e.staff_no - 1]
            il = _il(ys)
            x, a, b = e.src_stem[0], min(e.src_stem[1:3]), max(e.src_stem[1:3])
            hy = [_cy(q) for q in ch]
            up = abs(max(hy) - b) < abs(min(hy) - a)
            if b - a < 1.8 * il or any(q.beam_group not in (-1, None) or getattr(q, "src_beams", None) for q in ch):
                continue
            c = {"stem": (x, a, b), "up": up, "heads": [(_cx(q), _cy(q)) for q in ch]}
            lt = _line_thickness(gray, ys, x - 3 * il, x + 3 * il)
            n = _ink_flags(gray, c, il, lt)
            if fonts:
                g = _glyph_flag(glyphs, c, il)
                if g != n and not (g and n):
                    continue
                n = g
            elif n:
                continue
            # 기둥 끝의 왼쪽·오른쪽에 빔이 붙어 있으면 빔을 놓친 것이다
            if n == 0:
                ya, yb = (a - 0.25 * il, a + 1.6 * il) if up else (b - 1.6 * il, b + 0.25 * il)
                ya, yb = int(max(0, ya)), int(min(H, yb))
                hit = False
                for f in (-0.7, -0.45, 0.45, 0.7):
                    xx = int(round(x + f * il))
                    if 0 <= xx < W and any(r[1] - r[0] >= 0.3 * il and r[1] - r[0] >= lt + 0.12 * il for r in _runs(gray[ya:yb, xx] < 140)
                                           if min(abs(ya + (r[0] + r[1]) / 2.0 - h) for h in hy) > 0.75 * il):
                        hit = True
                # 꼬리 자리(기둥 오른쪽 0.15~0.6칸, 끝에서 1.5칸)에 오선 말고 잉크가 있으면 고치지 않는다
                y0_, y1_ = (int(a), int(min(a + 1.5 * il, min(hy) - 0.6 * il))) if up else (int(max(b - 1.5 * il, max(hy) + 0.6 * il)), int(b))
                reg = gray[max(0, y0_):max(1, y1_), int(x + 0.15 * il):int(x + 0.6 * il)] < 140
                rows = [r for r in range(reg.shape[0]) if min(abs(max(0, y0_) + r - ly) for ly in ys) > 0.16 * il]
                if hit or (len(rows) and reg[rows].mean() > 0.08):
                    continue
                if not (gray[int(max(0, min(a, b))):int(max(a, b)), int(max(0, x - 2)):int(x + 3)].min(1) < 140).mean() > 0.9:
                    continue
            want = {0: 4, 1: 8, 2: 16, 3: 32}[n]
            if want != e.duration_base:
                for q in ch:
                    q.duration_base = want
                out.add(m.number)
    return sorted(out)


def column_dots(score, gray, glyphs, staff_groups):
    """[v10.30] 화음의 점 세로줄: 머리 수만큼 점이 찍혀 있으면 위에서부터 하나씩 짝짓는다. 2도로 붙은 머리들은 점 하나가 한 칸 더 밀려나는데
    둘이 같은 칸에 겹쳐 그려져 맨 아래 점이 빠졌다(내 여자라니까 48·52마디, 겁쟁이 22마디). 반환: 마디들."""
    H, W = gray.shape[:2]
    gd = [((g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0) for g in glyphs if g["key"] == "dot"]
    out = set()
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        by = {}
        for e in m.elements:
            if e.kind == "note" and e.src_bbox and not e.is_grace and e.chord_group not in (None, -1) and e.staff_no <= len(grp):
                by.setdefault((e.staff_no, e.chord_group), []).append(e)
        for (sn, _c), ch in by.items():
            if len(ch) < 2 or not all(e.dotted for e in ch) or any(getattr(e, "dot_gap", None) for e in ch):
                continue
            il = _il(grp[sn - 1])
            ch.sort(key=_cy)
            r = max(e.src_bbox[0] + e.src_bbox[2] for e in ch)
            box = (r + 0.05 * il, _cy(ch[0]) - 0.95 * il, r + 2.0 * il, _cy(ch[-1]) + 1.7 * il)
            ds = [d for d in gd if box[0] < d[0] < box[2] and box[1] < d[1] < box[3]]
            if len(ds) != len(ch):                          # 오선에 닿은 점은 글자로 안 잡히기도 한다 — 잉크로 다시
                x0, y0, x1, y1 = (int(v) for v in box)
                x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
                if x1 - x0 < 4 or y1 - y0 < 4:
                    continue
                from .source_extras import _no_staff
                n, _l, st, cc = cv2.connectedComponentsWithStats(_no_staff((gray[y0:y1, x0:x1] < 140).astype(np.uint8), grp[sn - 1], y0, il), connectivity=8)
                ds = [(x0 + cc[j][0], y0 + cc[j][1]) for j in range(1, n) if 0.22 * il <= st[j][2] <= 0.6 * il and 0.22 * il <= st[j][3] <= 0.6 * il
                      and abs(int(st[j][2]) - int(st[j][3])) <= 0.16 * il and st[j][4] >= 0.6 * st[j][2] * st[j][3]]
            if not ds:
                continue
            xm = min(d[0] for d in ds)
            ds = sorted((d for d in ds if d[0] - xm < 0.3 * il), key=lambda d: d[1])
            if len(ds) != len(ch) or any(abs(d[1] - _cy(e)) > 1.7 * il for d, e in zip(ds, ch)):
                continue
            if all(getattr(e, "dot_dy", None) is not None and abs(e.dot_dy + _cy(e) - d[1]) < 0.15 * il for d, e in zip(ds, ch)):
                continue
            for d, e in zip(ds, ch):
                e.dot_dx, e.dot_dy = float(d[0] - _cx(e)), float(d[1] - _cy(e))
            out.add(m.number)
    return sorted(out)


def tuplet_digits(score, glyphs, staff_groups):
    """[v10.40] 글꼴로 읽은 셋잇단 숫자가 있는데 '숫자를 생략한 셋잇단'으로 숨긴 것을 되살린다(진혼 6마디 — 숫자가 오선 안에 있다). 반환: 마디들."""
    from score.model import tuplet_groups
    ts = [((g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0) for g in glyphs if g["key"] == "tup3"]
    out = set()
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for els, _c in tuplet_groups(m.elements) if ts else ():
            els = [e for e in els if e.src_bbox]
            if len(els) < 2 or not getattr(els[0], "tup_hide", False) or els[0].staff_no > len(grp):
                continue
            il = _il(grp[els[0].staff_no - 1])
            xs = [_cx(e) for e in els]
            q = [t for t in ts if min(xs) + 0.2 * il < t[0] < max(xs) - 0.2 * il and min(abs(t[1] - _cy(e)) for e in els) < 7 * il]
            if len(q) == 1:
                els[0].tup_hide = False
                els[0].tup_src = (float(q[0][0] - sum(xs) / len(xs)), float(q[0][1] - _cy(els[0])))
                out.add(m.number)
    return sorted(out)


def bar_rests(score, gray, staff_groups, barlines):
    """[v10.40] 마디로 잡히지 않은 자리의 여러 마디 쉼표(전주·코다 앞의 '|——8——|'): 굵은 막대와 그 위의 숫자, 뒤따르는 마디선을 원본 자리에 그린다
    (진혼 첫 줄, 사랑하기 때문에 끝 줄). 반환: 줄 번호들."""
    H, W = gray.shape[:2]
    ink = (gray < 140).astype(np.uint8)
    out = []
    for sid, grp in sorted((staff_groups or {}).items()):
        ms = sorted((m for m in score.measures if m.system == sid and getattr(m, "_src_bounds", None)), key=lambda q: q.number)
        if not ms or not grp:
            continue
        ends = []
        for sn, ys in enumerate(grp, 1):
            il = _il(ys)
            ya, yb = int(ys[2] - 0.5 * il), int(ys[2] + 0.5 * il) + 1
            core = cv2.morphologyEx(ink[ya:yb], cv2.MORPH_OPEN, np.ones((max(3, int(0.3 * il)), int(4 * il)), np.uint8))
            n, _l, st, _c = cv2.connectedComponentsWithStats(core, connectivity=8)
            for j in range(1, n):
                x, y, w, h, _a = (int(v) for v in st[j])
                if w < 4 * il or h > 0.7 * il or abs(ya + y + h / 2.0 - ys[2]) > 0.25 * il:
                    continue
                ticks = [ink[int(ys[1]):int(ys[3]), max(0, v - 3):v + 4].any(1).mean() for v in (x, x + w - 1)]
                if min(ticks) < 0.95:
                    continue
                cx = x + w / 2.0
                if any(v.get("kind") == "multi_rest" and abs(v["x"] - cx) < 2 * il and abs(v["y"] - ys[2]) < il for m in ms for v in (getattr(m, "nav", None) or [])):
                    continue
                if any(e.kind == "note" and e.staff_no == sn and e.src_bbox and x < _cx(e) < x + w for m in ms for e in m.elements):
                    continue
                m = next((m for m in ms if m._src_bounds[0] <= cx < m._src_bounds[1]), ms[0])
                m.nav = list(getattr(m, "nav", None) or []) + [{"kind": "multi_rest", "x": float(cx), "y": float(ys[2]), "hw": float(w), "h": float(h), "symbol_only": True}]
                out.append(sid)
                y0, y1 = int(max(0, ys[0] - 3.0 * il)), int(ys[2] - 0.35 * il)
                r = ink[y0:y1, int(cx - 2 * il):int(cx + 2 * il)].copy()
                kk = max(2, int(round(0.17 * il)))
                for ly in ys[:2]:                             # 오선 걷기(숫자가 줄에 걸쳐 있다)
                    p, q = int(round(ly - y0)) - kk, int(round(ly - y0)) + kk
                    if p > 0 and q < r.shape[0]:
                        r[p:q + 1, (r[p] == 0) & (r[q] == 0)] = 0
                k, lab, s2, _c2 = cv2.connectedComponentsWithStats(r, connectivity=8)
                poly = []
                for i in range(1, k):
                    a, b, c, d, ar = (int(v) for v in s2[i])
                    if not (0.8 * il <= d <= 2.4 * il and 0.25 * il <= c <= 1.8 * il and a > 0 and a + c < r.shape[1] and b > 0):
                        continue
                    f = cv2.copyMakeBorder((lab == i).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                    cs, hi = cv2.findContours(f, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                    for q, hh in zip(cs, hi[0]):
                        if len(q) >= 3:
                            poly.append(([(float(p[0][0] - 1 + int(cx - 2 * il) - cx), float(p[0][1] - 1 + y0 - ys[0])) for p in q], bool(hh[3] >= 0)))
                if poly:
                    m.nav.append({"kind": "ink", "x": float(cx), "y": float(ys[0]), "ink": sorted(poly, key=lambda t: t[1]), "symbol_only": True})
                ends.append((x + w, il, m))
        if not ends:
            continue
        # 막대 뒤의 마디선(한 줄 전체를 꿰뚫는 세로줄) 가운데 마디 경계로 잡히지 않은 것
        xe, il, m = max(ends, key=lambda t: t[0])
        a, b = int(grp[0][0]), int(grp[-1][4])
        xs = [int(xe + 0.15 * il + i) for i in range(int(3.4 * il)) if xe + 0.15 * il + i < W]
        rows = np.concatenate([np.arange(int(ys[0]), int(ys[4]) + 1) for ys in grp])
        col = [x for x in xs if ink[rows, x].mean() > 0.97]
        runs = []
        for x in col:
            if runs and x == runs[-1][1] + 1:
                runs[-1][1] = x
            else:
                runs.append([x, x])
        for x0, x1 in runs[:2]:
            cx = (x0 + x1) / 2.0
            if x1 - x0 > 0.7 * il or any(abs(v - cx) < 0.5 * il for v in (barlines or {}).get(sid) or []):
                continue
            hw = (x1 - x0 + 1) / 2.0
            seg = [(a, b)] if ink[a:b, int(cx)].mean() > 0.97 else [(int(ys[0]), int(ys[4])) for ys in grp]
            m.nav.append({"kind": "ink", "x": float(cx), "y": float(a), "symbol_only": True,
                          "ink": [([(-hw, float(p - a)), (hw, float(p - a)), (hw, float(q - a)), (-hw, float(q - a))], False) for p, q in seg]})
    return out


def ottava_lines(score, gray, staff_groups):
    """[v10.40] 인식이 놓친 옥타브 표시(8va- - - -┐): 같은 길이·같은 간격의 가로 토막이 이어지고 왼쪽에 속이 둘인 글자(8)가 있는 것.
    그림은 원본 윤곽 그대로, 소리는 그 아래(위) 음표에 건다(사랑two 47·48마디). 반환: 수."""
    H, W = gray.shape[:2]
    ink = (gray < 150).astype(np.uint8)
    staves = [(sid, sn, ys) for sid, grp in sorted((staff_groups or {}).items()) for sn, ys in enumerate(grp, 1)]
    if not staves:
        return 0
    il = _il(staves[0][2])
    n, lab, st, _c = cv2.connectedComponentsWithStats(ink, connectivity=8)
    ds = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, _a in st[1:]
                if h <= max(4, 0.25 * il) and 0.25 * il <= w <= 1.3 * il and not any(ys[0] - 0.8 * il < y < ys[4] + 0.8 * il for _s, _n, ys in staves))
    used, out = set(), 0
    for i, d in enumerate(ds):
        if i in used:
            continue
        run, gap = [i], None
        for j in range(i + 1, len(ds)):
            q, p = ds[j], ds[run[-1]]
            g = q[0] - p[0] - p[2]
            if g > 2.5 * il:
                break
            if j in used or abs(q[1] - p[1]) > 0.12 * il + 1 or abs(q[2] - d[2]) > 0.2 * d[2] + 2 or g < 0.25 * d[2] or (gap is not None and abs(g - gap) > 0.25 * gap + 2) or g > 2 * d[2] + 2:
                continue
            gap = g if gap is None else gap
            run.append(j)
        if len(run) < 5:
            continue
        used.update(run)
        x0, y0 = ds[run[0]][0], ds[run[0]][1]
        a, b, c, e = int(max(0, x0 - 3.6 * il)), int(max(0, y0 - 1.8 * il)), int(x0 + 0.5 * il), int(min(H, y0 + 1.8 * il))
        ids = [int(k) for k in np.unique(lab[b:e, a:c]) if k]
        eight, left = None, []
        for k in ids:
            x, y, w, h, _a = (int(v) for v in st[k])
            if x < a or y < b or x + w > c or y + h > e:
                continue
            left.append(k)
            if 0.8 * il <= h <= 2.4 * il and 0.3 * il <= w <= 1.6 * il:
                _q, hi = cv2.findContours((lab[y:y + h, x:x + w] == k).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                if sum(1 for v in hi[0] if v[3] >= 0) == 2:
                    eight = k
        if eight is None:
            continue
        ks = left + [int(lab[ds[j][1]:ds[j][1] + ds[j][3], ds[j][0]:ds[j][0] + ds[j][2]].max()) for j in run]
        x2, hook = ds[run[-1]][0] + ds[run[-1]][2], 0
        for k in range(1, n):                                # 끝의 꺾인 갈고리
            x, y, w, h, _a = (int(v) for v in st[k])
            if -1 <= x - x2 <= 2.2 * gap + 2 and 0.3 * il < h < 2 * il and w < 3 * il and (abs(y - y0) < 0.2 * il + 1 or abs(y + h - y0) < 0.3 * il + 1):
                ks.append(k)
                x2, hook = x + w, 1 if abs(y - y0) < 0.2 * il + 1 else -1
                break
        below = min((s for s in staves if s[2][0] > y0), key=lambda s: s[2][0] - y0, default=None)
        above = min((s for s in staves if s[2][4] < y0), key=lambda s: y0 - s[2][4], default=None)
        t = above if hook < 0 or below is None else below
        if t is None:
            continue
        x1 = min(int(st[k][0]) for k in left)
        ns = sorted((q for m in score.measures if m.system == t[0] for q in m.elements if q.kind == "note" and q.staff_no == t[1] and q.src_bbox and x1 - 0.5 * il <= _cx(q) <= x2 + 0.5 * il), key=_cx)
        if not ns or any(abs(o["y"] - y0) < 2 * il and o["x1"] < x2 and o["x2"] > x1 for o in getattr(score, "ottavas", None) or []):
            continue
        poly = []
        for k in dict.fromkeys(ks):
            x, y, w, h, _a = (int(v) for v in st[k])
            f = cv2.copyMakeBorder((lab[y:y + h, x:x + w] == k).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            cs, hi = cv2.findContours(f, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            for q, hh in zip(cs, hi[0]):
                if len(q) >= 3:
                    poly.append(([(float(p[0][0] - 1 + x - x1), float(p[0][1] - 1 + y - y0)) for p in q], bool(hh[3] >= 0)))
        if getattr(score, "ottavas", None) is None:
            score.ottavas = []
        score.ottavas.append({"kind": "8vb" if t is above else "8va", "start": ns[0], "stop": ns[-1], "x1": float(x1), "x2": float(x2), "y": float(y0), "staff": (t[0], t[1]),
                              "ink": sorted(poly, key=lambda v: v[1])})
        out += 1
    return out


def anchor_ottavas(score, staff_groups):
    """마디를 다시 읽어 음표가 바뀐 뒤, 옥타브 표시의 처음·끝 음을 지금 음표로 다시 건다."""
    live = {id(e): m for m in score.measures for e in m.elements}
    for o in getattr(score, "ottavas", None) or []:
        if not o.get("ink") or (id(o["start"]) in live and id(o["stop"]) in live):
            continue
        sid, sn = o["staff"]
        il = _il(staff_groups[sid][sn - 1])
        ns = sorted((q for m in score.measures if m.system == sid for q in m.elements if q.kind == "note" and q.staff_no == sn and q.src_bbox
                     and o["x1"] - 0.5 * il <= _cx(q) <= o["x2"] + 0.5 * il), key=_cx)
        if ns:
            o["start"], o["stop"] = ns[0], ns[-1]


def _span(m, il):
    b = getattr(m, "_src_bounds", None)
    return (b[0] - 0.2 * il, b[1] + 0.2 * il) if b else None


def _groups(m, sn):
    """보표 하나의 음들을 기둥(화음)별로."""
    by = {}
    for e in m.elements:
        if e.kind == "note" and e.src_bbox and not e.is_grace and e.staff_no == sn and not getattr(e, "synthetic", False):
            by.setdefault((e.voice_no, e.chord_group) if e.chord_group not in (None, -1) else id(e), []).append(e)
    return list(by.values())


def lone_heads(score, glyphs, staff_groups, m, sn):
    """글꼴로 읽은 보통 크기 머리 가운데 우리 음표가 없는 것 [글자…]."""
    grp = (staff_groups or {}).get(m.system) or []
    ys = grp[sn - 1]
    il, b = _il(ys), _span(m, _il(ys))
    if not b:
        return []
    lo = (grp[sn - 2][4] + ys[0]) / 2.0 if sn > 1 else ys[0] - 6 * il
    hi = (ys[4] + grp[sn][0]) / 2.0 if sn < len(grp) else ys[4] + 6 * il
    ns = [e for q in score.measures if q.system == m.system for e in q.elements if e.kind == "note" and e.src_bbox]
    out = []
    for g in glyphs:
        if g["key"] not in ("head", "half", "whole") or g["size"] <= 0.88:
            continue
        x, y = (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0
        if not (b[0] < x < b[1] and lo < y < hi):
            continue
        ok = {"head": lambda e: e.duration_base >= 4, "half": lambda e: e.duration_base == 2, "whole": lambda e: e.duration_base == 1}[g["key"]]
        if not any(abs(_cx(e) - x) < 0.55 * il and abs(_cy(e) - y) < 0.35 * il and ok(e) for e in ns):
            out.append(g)
    return out


def split_pairs(gray, gs, il):
    """화음으로 묶였지만 사실은 이어진 두 음인 것: 비켜 선 머리에 제 기둥이 따로 있다(사랑two 45마디). [(음, 기둥 x, 위?)]."""
    out = []
    for ch in gs:
        if len(ch) != 2 or not all(e.src_stem for e in ch):
            continue
        l_, r = sorted(ch, key=_cx)
        if _cx(r) - _cx(l_) < 0.75 * il:
            continue
        up = abs(_cy(l_) - l_.src_stem[2]) < abs(_cy(l_) - l_.src_stem[1])
        e, x = (r, r.src_bbox[0] + r.src_bbox[2]) if up else (l_, l_.src_bbox[0])
        y0, y1 = (int(_cy(e) - 2.6 * il), int(_cy(e) - 0.5 * il)) if up else (int(_cy(e) + 0.5 * il), int(_cy(e) + 2.6 * il))
        x0 = max(0, int(x - 0.3 * il))
        z = gray[max(0, y0):max(0, y1), x0:int(x + 0.35 * il)] < 140
        if z.size and z.mean(0).max() > 0.95 and abs(x - e.src_stem[0]) > 0.6 * il:
            out.append((e, float(x0 + int(np.argmax(z.mean(0)))), up))
    return out


def split_chords(score, gray, staff_groups):
    """[v10.40] 위의 두 음을 풀어 차례로 울리게 한다. 박자 표시가 나빠지면 그대로 둔다. 반환: 마디들."""
    from score import editing
    good, out = ("ok", "anacrusis", "time_change"), []
    for m in score.measures:
        for sn, ys in enumerate((staff_groups or {}).get(m.system) or [], 1):
            sp = split_pairs(gray, _groups(m, sn), _il(ys))
            if not sp:
                continue
            was = editing.validate(score).get(m.number, ("ok",))[0]
            old = [(e, e.chord_group, e.src_stem, e.src_x) for q in m.elements for e in (q,)]
            for e, x, up in sp:
                for q in m.elements:
                    if q is not e and q.chord_group == e.chord_group and q.staff_no == sn:
                        q.chord_group = -1
                        q.src_x = q.src_bbox[0]
                e.chord_group, e.src_x = -1, e.src_bbox[0]
                e.src_stem = (x, e.src_stem[1], _cy(e)) if up else (x, _cy(e), e.src_stem[2])
            if was in good and editing.validate(score).get(m.number, ("ok",))[0] not in good:
                for e, c, st, sx in old:
                    e.chord_group, e.src_stem, e.src_x = c, st, sx
            else:
                out.append(m.number)
    return out


def _beam_runs(gray, x, q, s, il):
    """기둥 끝의 굵은 토막 q = (가운데 y, 굵기, x)가 s 쪽으로 한 칸 넘게 같은 굵기로 이어지는가 — 꼬리(휘어 가늘어진다)·머리와 가린다."""
    H, W = gray.shape[:2]
    y, n = float(q[0]), 0
    for d in range(int(0.3 * il), int(1.3 * il), 2):
        xx = int(round(x + s * d))
        if not 0 <= xx < W:
            return False
        y0 = int(max(0, y - 0.6 * il))
        c = gray[y0:int(min(H, y + 0.6 * il)) + 1, xx] < 140
        best, a = None, None
        for i, v in enumerate(list(c) + [False]):
            if v and a is None:
                a = i
            elif not v and a is not None:
                m = y0 + (a + i - 1) / 2.0
                if i - a >= 0.28 * il and (best is None or abs(m - y) < abs(best - y)):
                    best = m
                a = None
        if best is None or abs(best - y) > 0.25 * il:
            return False
        y = best
        n += 1
    return n > 0


def mismatch(score, gray, glyphs, staff_groups, m, sn):
    """[v10.40] 글꼴로 읽은 머리·점·빔·셋잇단 숫자와 우리 음표가 어긋난 수. 그림 차이는 작아도 음길이가 틀린 마디를 찾는다
    (사랑two 18마디: 16분+점8분을 점8분+8분으로)."""
    from .rebuild import _stroke_list
    grp = (staff_groups or {}).get(m.system) or []
    il, b = _il(grp[sn - 1]), _span(m, _il(grp[sn - 1]))
    if not b:
        return 0
    n = len(lone_heads(score, glyphs, staff_groups, m, sn))
    dots = [((g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0) for g in glyphs if g["key"] == "dot" and b[0] < g["x0"] < b[1]]
    gs = _groups(m, sn)
    have_dots = sum(1 for g in glyphs if g["key"] == "dot") >= 3
    for ch in gs:
        r = max(e.src_bbox[0] + e.src_bbox[2] for e in ch)
        l_ = min(e.src_bbox[0] for e in ch)
        crowd = any(o is not ch and min(e.src_bbox[0] for e in o) < r + 1.6 * il and max(e.src_bbox[0] + e.src_bbox[2] for e in o) > l_ - 0.3 * il
                    and min(abs(_cy(e) - _cy(q)) for e in o for q in ch) < 2.2 * il for o in gs)
        if have_dots:
            d = any(0.05 * il < x - r < 1.5 * il and any(abs(y - _cy(e)) <= 0.65 * il for e in ch) for x, y in dots)
            if d != bool(ch[0].dotted) and not (crowd and d):
                n += 1
        e = ch[0]
        if e.beam_group not in (-1, None) and e.src_stem and e.duration_base >= 8:
            hy = [_cy(q) for q in ch]
            up = abs(max(hy) - e.src_stem[2]) < abs(min(hy) - e.src_stem[1])
            k = max(len(_stroke_list(gray, e.src_stem, (min if up else max)(hy), up, il, s)) for s in (-1, 1))
            if k and 8 * 2 ** (k - 1) != e.duration_base:
                n += 1
        elif e.beam_group in (-1, None) and e.src_stem and e.duration_base >= 4 and e.src_stem[2] - e.src_stem[1] > 1.5 * il:
            # [v10.50] 묶이지 않았다고 읽은 음도 의심한다: 기둥 끝에 이웃 기둥까지 이어지는 빔이 붙어 있나(정말 사랑했을까 6·7마디)
            hy = [_cy(q) for q in ch]
            up = abs(max(hy) - e.src_stem[2]) < abs(min(hy) - e.src_stem[1])
            tip = e.src_stem[1] if up else e.src_stem[2]
            for s in (-1, 1):
                q = _stroke_list(gray, e.src_stem, (min if up else max)(hy), up, il, s)
                if q and abs(q[0][0] - tip) < 0.7 * il and _beam_runs(gray, e.src_stem[0], q[0], s, il):
                    n += 1
                    break
    n += len(split_pairs(gray, gs, il))
    ys = grp[sn - 1]
    # [v10.60] 찍혀 있는데 쓰이지 않은 쉼표: 다른 음을 길게 읽어 박자 합이 우연히 맞은 마디(습관 8마디)는 박자 검산으로 잡히지 않는다
    rs = [e for e in m.elements if e.kind == "rest" and e.src_bbox]
    n += sum(1 for g in _line_glyphs(glyphs, grp, sn, 3, 3) if g["key"].startswith("rest") and b[0] < (g["x0"] + g["x1"]) / 2.0 < b[1]
             and not any(abs(_cx(e) - (g["x0"] + g["x1"]) / 2.0) < 1.2 * il and abs(_cy(e) - (g["y0"] + g["y1"]) / 2.0) < 3 * il for e in rs))
    for g in glyphs:
        if g["key"] == "tup3" and b[0] < g["x0"] < b[1] and ys[0] - 5 * il < g["y0"] < ys[4] + 5 * il:
            x = (g["x0"] + g["x1"]) / 2.0
            near = [e for ch in gs for e in ch if abs(_cx(e) - x) < 3.2 * il]
            if near and not any(e.in_triplet for e in near):
                n += 1
    return n


def add_heads(score, gray, glyphs, staff_groups, m, sn):
    """[v10.40] 박자가 딱 맞지 않아 마디째 다시 읽지 못할 때, 글꼴로 읽은 머리만이라도 음표로 넣는다(사랑two 20마디·진혼 44마디).
    따로 울리는 성부로 넣어 다른 음의 자리는 건드리지 않는다. 반환: 넣은 수."""
    from score.model import Element, _alter_map
    from .ink_check import _DIA_TOP, _STEP
    from .rebuild import _stem_of
    hs = lone_heads(score, glyphs, staff_groups, m, sn)
    if not hs or len(hs) > 3:
        return 0
    ys = staff_groups[m.system][sn - 1]
    il = _il(ys)
    cl = ((getattr(score, "staff_clefs", None) or {}).get(m.system) or [])
    clef = cl[sn - 1] if sn - 1 < len(cl) else ("F" if sn >= 2 else "G")
    for q in sorted((q for q in score.measures if q.system == m.system and q.number <= m.number), key=lambda q: q.number):
        for e in sorted((e for e in q.elements if e.staff_no == sn and e.clef_change), key=lambda e: e.src_x or 0):
            if q is not m or (e.src_x or 0) <= hs[0]["x0"]:
                clef = e.clef_change
    ks, n = _alter_map(score.key_at(m.number)), 0
    v = max([e.voice_no for e in m.elements] + [0]) + 1
    for g in hs:
        x, y, w, h = (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0, g["x1"] - g["x0"], g["y1"] - g["y0"]
        st, up = None, True
        if g["key"] != "whole":
            hd = (x, y, 0, g["key"] == "half", w, h)
            u, d = _stem_of(gray, hd, il, True), _stem_of(gray, hd, il, False)
            st, up = (d, False) if d and (not u or d[2] - d[1] > u[2] - u[1]) else (u, True)
            if g["key"] == "head" or not st:                    # 검은 머리는 꼬리·빔까지 알아야 하므로 마디째 다시 읽을 때만
                continue
        dia = _DIA_TOP.get(clef, 38) - int(round((y - ys[0]) / (il / 2.0)))
        e = Element(kind="note", duration_base=1 if g["key"] == "whole" else 2, dotted=False, step=_STEP[dia % 7], octave=dia // 7, alter=ks.get(_STEP[dia % 7], 0),
                    src_bbox=(int(round(g["x0"])), int(round(g["y0"])), int(round(w)), int(round(h))), src_x=int(g["x0"]), staff_no=sn)
        same = [q for q in m.elements if q.kind == "note" and getattr(q, "gap_voice", False) and q.voice_no >= v] if n else []
        e.voice_no, e.chord_group, e.src_stem = v + len(same), -1, st
        e.stem_dir_img, e.gap_voice = ("up" if up else "down"), True
        r = x + w / 2.0
        e.dotted = any(q["key"] == "dot" and 0.05 * il < q["x0"] - r < 1.4 * il and abs((q["y0"] + q["y1"]) / 2.0 - y) < 0.65 * il for q in glyphs)
        e._orig = (e.step, e.octave, e.duration_base, e.src_x)
        m.elements.append(e)
        n += 1
    if n:
        m.elements.sort(key=lambda q: (q.src_x if q.src_x is not None else 0))
        sync_accidentals(score, glyphs, staff_groups, only=m)
    return n


def run(score, gray, glyphs, staff_groups, staff_clefs):
    """page_builder가 자기 점검 바로 앞에서 부른다. 반환: 안내 글들."""
    out = []
    glyphs = glyphs or []
    keys = {g["key"] for g in glyphs}
    gg = glyph_graces(score, gray, glyphs, staff_groups) if glyphs else []
    if gg:
        out.append("앞꾸밈음을 원본 글꼴에서 읽어 넣었습니다: " + ", ".join(f"{v}마디" for v in gg))
    if glyphs:
        for f_, t_ in ((heads_by_glyph, "음길이를 원본 머리 모양대로 고쳤습니다"), (ornaments, "꾸밈 기호(모르덴트·트릴)를 넣었습니다"), (tail_clefs, "줄 끝 예고 음자리표를 넣었습니다")):
            q_ = f_(score, glyphs, staff_groups)
            if q_:
                out.append(f"{t_}: " + ", ".join(f"{v}마디" for v in q_))
    sp = split_chords(score, gray, staff_groups)
    if sp:
        out.append("화음으로 묶인 이어진 음을 풀었습니다: " + ", ".join(f"{v}마디" for v in sp))
    if tuplet_digits(score, glyphs, staff_groups):
        out.append("숨긴 셋잇단 숫자를 되살렸습니다")
    bs = bare_stems(score, gray, glyphs, staff_groups)
    if bs:
        out.append("꼬리 수를 원본대로 고쳤습니다: " + ", ".join(f"{v}마디" for v in bs))
    rests_and_dots(score, gray, glyphs, staff_groups)
    column_dots(score, gray, glyphs, staff_groups)
    q = ink_voltas(score, gray, staff_groups)
    if q:
        from .source_extras import measure_volta_ends
        measure_volta_ends(score, gray, staff_groups)
        out.append("놓친 볼타(반복 꺾쇠)를 원본 선에서 찾아 넣었습니다: " + ", ".join(f"{v}마디" for v in q))
    volta_rows(score, gray, staff_groups)
    lone_fermatas(score, glyphs, staff_groups)
    sync_fermatas(score, glyphs, staff_groups)
    snap_dashes(score, gray)
    if glyphs:
        clef_outlines(score, glyphs, staff_groups)
        octave_clefs(score, staff_groups)
        flag_outlines(score, glyphs, staff_groups)
        for m in score.measures:                            # 세뇨: 글꼴마다 기울기가 달라 윤곽째
            for nv in getattr(m, "nav", None) or []:
                if nv.get("kind") in ("segno", "coda") and nv.get("x") is not None:
                    g = next((g for g in glyphs if g["key"] == nv["kind"] and g.get("poly") and abs((g["x0"] + g["x1"]) / 2.0 - nv["x"]) < 6 and abs((g["y0"] + g["y1"]) / 2.0 - nv["y"]) < 6), None)
                    if g:
                        w, h = (g["x1"] - g["x0"]) / 2.0, (g["y1"] - g["y0"]) / 2.0
                        nv["poly"] = [[(a - w, b - h) for a, b in p] for p in g["poly"]]
                        nv["holes"] = [[(a - w, b - h) for a, b in p] for p in g.get("holes") or []]
        for g in glyphs:                                    # 기타 코드 그림: 원본 윤곽 그대로
            if g["key"] == "fret" and g.get("poly"):
                gx, gy = (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0
                ln = min(staff_groups, key=lambda s: abs(staff_groups[s][0][0] - gy) if staff_groups[s] and staff_groups[s][0][0] > gy else 1e9, default=None)
                ms_ = [m for m in score.measures if m.system == ln and getattr(m, "_src_bounds", None)]
                if not ms_:
                    continue
                m = min(ms_, key=lambda q: 0 if q._src_bounds[0] <= gx < q._src_bounds[1] else min(abs(q._src_bounds[0] - gx), abs(q._src_bounds[1] - gx)))
                w, h = (g["x1"] - g["x0"]) / 2.0, (g["y1"] - g["y0"]) / 2.0
                m.nav = list(getattr(m, "nav", None) or []) + [
                    {"kind": "figure", "x": gx, "y": gy, "h": 2 * h, "symbol_only": True, "poly": [[(a - w, b - h) for a, b in p] for p in g["poly"]],
                     "holes": [[(a - w, b - h) for a, b in p] for p in g.get("holes") or []]}]
        tail_marks(score, glyphs, staff_groups)
        q = sync_clefs(score, glyphs, staff_groups, staff_clefs)
        if q:
            out.append("마디 가운데의 음자리표를 넣고 음이름을 맞췄습니다: " + ", ".join(f"{v}마디" for v in q))
        q = double_dots(score, gray, glyphs, staff_groups)
        if q:
            out.append("겹점을 넣었습니다: " + ", ".join(f"{v}마디" for v in q))
        q = key_changes(score, glyphs, staff_groups)
        if q:
            out.append("마디 머리의 조표를 넣었습니다: " + ", ".join(f"{v}마디" for v in q))
        q = sync_accidentals(score, glyphs, staff_groups)
        if q:
            out.append("PDF에 찍힌 임시표대로 맞췄습니다: " + ", ".join(f"{v}마디" for v in q))
    q = arpeggios(score, gray, glyphs if "wiggle" in keys else [], staff_groups)
    if q:
        out.append("아르페지오(물결)를 넣었습니다: " + ", ".join(f"{v}마디" for v in q))
    return out


def beam_breaks(score, gray, staff_groups):
    """[v10.50] 겹빔이 묶음 가운데에서 끊기는 자리(안되나요 26마디: 16분음표 여섯을 셋씩 — 둘째 빔만 끊긴다). 음길이만 보면 이어진 것으로
    그려지므로, 이웃한 두 음이 모두 겹빔을 가질 때마다 사이의 원본에서 빔 줄 수를 세어 본다. 반환: 마디들."""
    H, W = gray.shape[:2]
    out = set()
    by = {}
    for m in score.measures:
        for e in m.elements:
            e.beam_cut = None
            if e.kind == "note" and not e.is_grace and e.beam_group not in (-1, None) and e.duration_base >= 8:
                by.setdefault((m.system, e.beam_group), []).append((m, e))
    for (sid, _g), q in by.items():
        grp = (staff_groups or {}).get(sid) or []
        stems = {}
        for m, e in q:
            if not e.src_stem or not e.src_bbox or e.staff_no > len(grp):
                stems = None
                break
            stems.setdefault(round(e.src_stem[0]), []).append((m, e))
        if not stems or len(stems) < 2:
            continue
        il = _il(grp[q[0][1].staff_no - 1])
        cols = []
        for x in sorted(stems):
            es = [e for _m, e in stems[x]]
            st = es[0].src_stem
            top, bot = min(e.src_stem[1] for e in es), max(e.src_stem[2] for e in es)
            hy = sum(_cy(e) for e in es) / len(es)
            up = abs(hy - bot) < abs(hy - top)
            cols.append((st[0], top if up else bot, up, int(np.log2(es[0].duration_base)) - 2, es, stems[x][0][0]))
        for a, b in zip(cols, cols[1:]):
            k = min(a[3], b[3])
            if k < 2 or a[2] != b[2] or b[0] - a[0] < 0.7 * il:
                continue
            ns = []
            for f in (0.4, 0.5, 0.6):
                x = int(round(a[0] + f * (b[0] - a[0])))
                y = a[1] + f * (b[1] - a[1])
                y0, y1 = (y - 0.7 * il, y + (0.75 * k + 0.35) * il) if a[2] else (y - (0.75 * k + 0.35) * il, y + 0.7 * il)
                c = gray[int(max(0, y0)):int(min(H, y1)), min(W - 1, max(0, x))] < 140
                n = r = 0
                for v in list(c) + [False]:
                    if v:
                        r += 1
                    else:
                        n += int(r >= 0.3 * il) + int(r >= 1.0 * il)      # 붙어 보이는 두 줄
                        r = 0
                ns.append(n)
            if len(set(ns)) == 1 and 1 <= ns[0] < k:
                for e in a[4]:
                    e.beam_cut = ns[0]
                out.add(a[5].number)
    return sorted(out)


def split_beams(score, gray, staff_groups):
    """[v10.90] 빔이 오선 줄 위에 놓이면 이웃한 두 묶음 사이의 오선이 빔으로 이어진 것처럼 읽혀 한 묶음이 된다(Erstarrung 58·60·68마디).
    두 기둥 사이 세 곳 모두에 빔 굵기의 획이 하나도 없으면(오선 줄만 있으면) 거기서 묶음을 나누고 빔을 다시 잰다. 반환: 마디들."""
    from .rebuild import measure_beams
    H, W = gray.shape[:2]
    by, out = {}, set()
    for m in score.measures:
        for e in m.elements:
            if e.kind == "note" and not e.is_grace and e.beam_group not in (-1, None) and e.duration_base >= 8:
                by.setdefault((m.system, e.beam_group), []).append((m, e))
    nxt = max([e.beam_group for m in score.measures for e in m.elements if e.beam_group is not None] + [0]) + 1
    for (sid, _g), q in by.items():
        grp = (staff_groups or {}).get(sid) or []
        if any(not e.src_stem or not e.src_bbox or e.staff_no > len(grp) for _m, e in q) or len({e.staff_no for _m, e in q}) > 1:
            continue
        il = _il(grp[q[0][1].staff_no - 1])
        stems = {}
        for m, e in q:
            stems.setdefault(round(e.src_stem[0]), []).append(e)
        cols = []
        for x in sorted(stems):
            es = stems[x]
            top, bot = min(e.src_stem[1] for e in es), max(e.src_stem[2] for e in es)
            hy = sum(_cy(e) for e in es) / len(es)
            up = abs(hy - bot) < abs(hy - top)
            cols.append((es[0].src_stem, top if up else bot, up, hy, es))
        if len(cols) < 4 or len({c[2] for c in cols}) > 1:
            continue
        cut = []
        for i, (a, b) in enumerate(zip(cols, cols[1:])):
            d = b[0][0] - a[0][0]
            if d < 0.7 * il:
                continue
            free = 0
            for f in (0.3, 0.5, 0.7):
                x = int(round(a[0][0] + f * d))
                y = a[1] + f * (b[1] - a[1])
                c = gray[int(max(0, y - 0.8 * il)):int(min(H, y + 0.8 * il)), min(W - 1, max(0, x))] < 140
                r = best = 0
                for v in c:
                    r = r + 1 if v else 0
                    best = max(best, r)
                free += best < 0.25 * il
            if free == 3:
                cut.append(i + 1)
        if not cut:
            continue
        parts = [cols[i:j] for i, j in zip([0] + cut, cut + [len(cols)])]
        if min(len(p) for p in parts) < 2:                   # 혼자 남는 음이 생기면 빔을 잘못 본 것이다
            continue
        for k, p in enumerate(parts):
            bs = measure_beams(gray, [(c[0], c[3], c[2]) for c in p], il)
            for i, c in enumerate(p):
                for e in c[4]:
                    if k:
                        e.beam_group = nxt
                    e.src_beams = bs[i] if bs else None
            nxt += 1
        out.update(m.number for m, _e in q)
    return sorted(out)


TUP_NORMAL = {3: (2,), 5: (4,), 6: (4,), 7: (4, 8), 9: (8,)}


def tup_digit(key):
    """'tup7'·'text6' → 7·6, 아니면 None."""
    n = int(key[-1]) if key[:3] == "tup" and key[3:].isdigit() or key[:4] == "text" and key[4:].isdigit() else None
    return n if n in TUP_NORMAL else None


def _slots(m, sn):
    """보표의 음(화음)·쉼표를 왼쪽부터: [(가운데 x, 길이, [요소])]."""
    by = {}
    for e in m.elements:
        if e.staff_no == sn and e.kind in ("note", "rest") and not e.is_grace and e.src_bbox:
            by.setdefault(("c", e.chord_group) if e.kind == "note" and e.chord_group not in (-1, None) else ("e", id(e)), []).append(e)
    from score.model import raw_quarter
    return sorted(((sum(_cx(e) for e in q) / len(q), raw_quarter(q[0]), q) for q in by.values()), key=lambda t: t[0])


def tuplets_from_digits(score, glyphs, staff_groups):
    """[v10.50] 찍혀 있는 잇단 숫자(3·5·6·7·9)로 묶음을 찾는다: 숫자가 가운데에 선 이웃한 음들의 길이가 '숫자 × 가장 짧은 음'이면 그 묶음이다.
    Audiveris는 3과 6만 읽고, 숫자를 놓치면 박자가 넘친다(정말 사랑했을까 40마디 6잇단, 귀로 10마디 7잇단). 3은 쉼표가 섞인 묶음도 본다
    (바보 37마디: 8분쉼표 + 8분음표 둘). 박자가 나빠지면 그대로 둔다. 반환: 마디들."""
    from score import editing
    ds = [(tup_digit(g["key"]), (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0) for g in glyphs if tup_digit(g["key"])]
    good, out = ("ok", "anacrusis", "time_change"), set()
    if not ds:
        return []
    bad = lambda m: (lambda v: 0.0 if v[0] in good else abs(float(v[1]) - float(v[2])) if len(v) > 2 else 9.0)(editing.validate(score).get(m.number, ("ok",)))
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for sn, ys in enumerate(grp, 1):
            il = _il(ys)
            b = _span(m, il)
            if not b:
                continue
            here = [d for d in ds if b[0] < d[1] < b[1] and ys[0] - 10 * il < d[2] < ys[4] + 10 * il]
            sl = _slots(m, sn) if here else []
            todo = []
            for n, tx, ty in here:
                best = None
                for i in range(len(sl)):
                    for k in range(2, min(n, len(sl) - i) + 1):
                        r = sl[i:i + k]
                        es = [e for q in r for e in q[2]]
                        if any(e.in_triplet for e in es):
                            break
                        notes = [q for q in r if q[2][0].kind == "note"]
                        if len(notes) < 2 and n > 3 or not notes or (n > 3 and len(notes) < k):
                            continue
                        u = min(q[1] for q in r)
                        if abs(sum(q[1] for q in r) - n * u) > 1e-6 or u > 1.0:
                            continue
                        bg = {q[2][0].beam_group for q in notes}
                        if n > 3 and (len(bg) > 1 or -1 in bg or None in bg):
                            continue
                        if min(min(abs(ty - _cy(e)) for e in es), min([abs(ty - v) for e in es if e.src_stem for v in e.src_stem[1:3]] or [99 * il])) > 2.6 * il:
                            continue
                        c = [(r[0][0] + r[-1][0]) / 2.0]
                        st = [q[2][0].src_stem[0] for q in notes if q[2][0].src_stem]
                        if len(st) == len(r):
                            c.append((st[0] + st[-1]) / 2.0)
                        if len(notes) < k:                        # 쉼표가 낀 묶음: 숫자가 음표 쪽 가운데나 쉼표 위에 따로 찍히기도 한다
                            c.append((notes[0][0] + notes[-1][0]) / 2.0)
                            c += [q[0] for q in r if q[2][0].kind == "rest"]
                        d = min(abs(v - tx) for v in c)
                        if d < 1.0 * il and (best is None or (d, k) < best[0]):
                            best = ((d, k), es)
                if best:
                    todo.append((n, best[1]))
            for n, es in todo:
                if any(e.in_triplet for e in es):
                    continue
                was, old = bad(m), [(e, e.in_triplet, e.tup_actual, e.tup_normal) for e in es]
                pick = None
                for nm in TUP_NORMAL[n]:
                    for e in es:
                        e.in_triplet, e.tup_actual, e.tup_normal = True, n, nm
                    v = bad(m)
                    if pick is None or v < 1e-6 < pick[0]:         # 드문 비율(7:8)은 박자가 꼭 맞을 때만
                        pick = (v, nm)
                for e in es:
                    e.tup_normal = pick[1]
                # 5 이상은 숫자·개수·묶음이 모두 맞은 것이라 그대로 믿는다(쉼표를 생략한 성부는 고쳐도 셈이 비어 보인다 — 귀로 10마디 왼손)
                if n == 3 and pick[0] >= was or was < 1e-6 < pick[0]:
                    for e, a, c, d in old:
                        e.in_triplet, e.tup_actual, e.tup_normal = a, c, d
                else:
                    out.add(m.number)
    return sorted(out)


def place_digits(score, gray, glyphs, staff_groups):
    """[v10.50] 잇단음 묶음마다 원본 숫자의 자리를 건다. 숫자가 둘 찍힌 묶음(바보 37마디: 쉼표 위에 하나, 음표 위에 하나)은 둘 다,
    원본에 괄호가 없으면 괄호도 그리지 않는다."""
    from score.model import tuplet_groups
    ds = [(tup_digit(g["key"]), (g["x0"] + g["x1"]) / 2.0, (g["y0"] + g["y1"]) / 2.0) for g in glyphs if tup_digit(g["key"])]
    if not ds:
        return
    for m in score.measures:
        grp = (staff_groups or {}).get(m.system) or []
        for els, _c in tuplet_groups(m.elements):
            els = [e for e in els if e.src_bbox]
            if len(els) < 2 or els[0].staff_no > len(grp):
                continue
            il = _il(grp[els[0].staff_no - 1])
            rest = any(e.kind == "rest" for e in els)
            if els[0].tup_actual == 3 and not rest and any(getattr(e, "tup_src", None) for e in els):
                continue                                      # 음표만의 셋잇단은 이미 다른 단계에서 잰다
            xs = [_cx(e) for e in els]
            q = sorted(d for d in ds if d[0] == els[0].tup_actual and min(xs) - 0.8 * il < d[1] < max(xs) + 1.2 * il
                       and min(min(abs(d[2] - _cy(e)) for e in els), min([abs(d[2] - v) for e in els if e.src_stem for v in e.src_stem[1:3]] or [99 * il])) < 2.8 * il)
            if not 1 <= len(q) <= 2:
                continue
            e0, mx = els[0], sum(xs) / len(xs)
            e0.tup_hide = False
            e0.tup_src = (float(q[0][1] - mx), float(q[0][2] - _cy(e0)))
            e0.tup_more = [(float(d[1] - mx), float(d[2] - _cy(e0))) for d in q[1:]] or None
            y, a, b = q[0][2], int(min(xs)), int(q[0][1] - 0.8 * il)
            z = gray[int(max(0, y - 0.9 * il)):int(y + 0.9 * il), a:b] < 140
            on = [min(abs(y - 0.9 * il + i - v) for v in grp[e0.staff_no - 1]) > 0.2 * il for i in range(z.shape[0])] if z.size else []
            e0.tup_bare = len(q) > 1 or not (z.size and b - a > 0.5 * il and any(o and r > 0.85 for o, r in zip(on, z.mean(1))))


def chord_tie_strands(score, gray, staff_groups):
    """[v10.50] 화음에서 화음으로 가는 붙임줄의 빠진 가닥(귀로 23~32마디: 네 음 가운데 맨 아래만 빠짐). 한 가닥이라도 이어진 두 화음 사이에서만,
    두 화음에 모두 있는 같은 음에 아직 붙임줄이 없고 원본에 설명되지 않은 곡선이 남아 있을 때 그 곡선을 준다.
    함께 움직이는 음(도-미-솔 → 도-파-라의 미·솔)은 같은 음이 없으므로 건드리지 않는다. 반환: 마디들."""
    from score.model import Arc
    H, W = gray.shape[:2]
    out = set()
    where = {id(e): m for m in score.measures for e in m.elements}
    pairs = {}
    for a in list(score.arcs):
        s, t = a.start, a.stop
        if a.kind != "tie" or id(s) not in where or id(t) not in where or not s.src_bbox or not t.src_bbox or s.chord_group in (-1, None) or t.chord_group in (-1, None):
            continue
        ms, mt = where[id(s)], where[id(t)]
        if ms.system != mt.system or s.staff_no != t.staff_no:
            continue
        pairs.setdefault((id(ms), s.staff_no, s.chord_group, id(mt), t.chord_group), (ms, mt, []))[2].append(a)
    jobs = [(sn, ms, mt, arcs, [e for e in ms.elements if e.kind == "note" and e.chord_group == ca and e.src_bbox],
             [e for e in mt.elements if e.kind == "note" and e.chord_group == cb and e.src_bbox]) for (_a, sn, ca, _b, cb), (ms, mt, arcs) in pairs.items()]
    done = {(id(A[0]), id(B[0])) for *_q, A, B in jobs if A and B}
    n_sure = len(jobs)
    for sid in {m.system for m in score.measures}:             # [v10.60] 붙임줄을 하나도 읽지 못한 이웃: 두 화음의 음이 모두 같을 때만(안되나요 66마디)
        for sn in range(1, len((staff_groups or {}).get(sid) or []) + 1):
            il = _il(staff_groups[sid][sn - 1])
            col = []
            for m, e in sorted(((m, e) for m in score.measures if m.system == sid for e in m.elements if e.staff_no == sn and e.src_bbox and not e.is_grace), key=lambda t: _cx(t[1])):
                if col and _cx(e) - _cx(col[-1][1][0]) < 1.5 * il and col[-1][0] is m:
                    col[-1][1].append(e)
                else:
                    col.append((m, [e]))
            for (ma, A), (mb, B) in zip(col, col[1:]):
                pa, pb = [[(e.step, e.octave) for e in q] for q in (A, B)]
                if any(e.kind != "note" for e in A + B) or sorted(pa) != sorted(pb) or len(set(pa)) != len(pa) or any((id(a), id(b)) in done for a in A for b in B):
                    continue
                arcs = [a for a in score.arcs if any(a.start is e for e in A) and any(a.stop is e for e in B)]
                jobs.append((sn, ma, mb, arcs, A, B))
    for ji, (sn, ms, mt, arcs, A, B) in enumerate(jobs):
        grp = (staff_groups or {}).get(ms.system) or []
        if sn > len(grp):
            continue
        il = _il(grp[sn - 1])
        # [v10.60] 음이 모두 같은 두 화음 사이에 선이 둘 이상이면 가닥마다 붙임줄이다: 다른 음에 이어진 이음줄로 읽은 것을 같은 음으로(다행이다 8마디)
        across = [a for a in score.arcs if any(a.start is e for e in A) and any(a.stop is e for e in B)]
        pa, pb = {(e.step, e.octave): e for e in A}, {(e.step, e.octave): e for e in B}
        if len(across) >= 2 and set(pa) == set(pb) and len({id(a.start) for a in across}) == len(across):
            for a in across:
                q = pb[(a.start.step, a.start.octave)]
                if a.kind != "tie" or a.stop is not q:
                    a.kind, a.stop = "tie", q
                    a.start.tie_start, q.tie_stop = True, True
                    out.add(ms.number)
        tied = {id(a.start) for a in list(arcs) + across}
        miss = [(e, q) for e in A for q in B if id(e) not in tied and (q.step, q.octave) == (e.step, e.octave) and abs(_cy(e) - _cy(q)) < 0.4 * il]
        if not miss:
            continue
        xa, xb = max(e.src_bbox[0] + e.src_bbox[2] for e in A), min(e.src_bbox[0] for e in B)
        ya, yb = int(max(0, min(map(_cy, A)) - 2.0 * il)), int(min(H, max(map(_cy, A)) + 2.6 * il))
        x0 = int(max(0, min(e.src_bbox[0] for e in A)))
        x1 = int(min(W, max(e.src_bbox[0] + e.src_bbox[2] for e in B)))
        if xb - xa < 1.2 * il:
            continue
        r = (gray[ya:yb, x0:x1] < 140).astype(np.uint8)
        for e in A + B:
            bx, by, bw, bh = e.src_bbox
            r[max(0, by - 2 - ya):max(0, by + bh + 2 - ya), max(0, bx - 2 - x0):max(0, bx + bw + 2 - x0)] = 0
        k = max(1, int(round(0.1 * il)))
        for g in grp:
            for ly in g:
                p, q = int(round(ly - ya)) - k, int(round(ly - ya)) + k
                if p > 0 and q < r.shape[0]:
                    r[p:q + 1, (r[p] == 0) & (r[q] == 0)] = 0
        # [v10.60] 마디선·기둥에 닿으면 한 덩어리가 되어 걸러진다: 세로로 긴 획을 지우고 그 틈은 잇는다
        v_ = cv2.morphologyEx(r, cv2.MORPH_OPEN, np.ones((max(3, int(0.8 * il)), 1), np.uint8))
        r[v_ > 0] = 0
        n, lab, st, _c = cv2.connectedComponentsWithStats(cv2.dilate(r, np.ones((3, max(5, int(0.5 * il))), np.uint8)), connectivity=8)
        fresh = ji >= n_sure
        have = []
        for a in score.arcs:
            c = getattr(a, "src_curve", None)
            if c and c[0] < x1 and c[6] > x0:
                have.append(lambda x, c=c: None if not c[0] <= x <= c[6] else _bez_y(c, x))
        cand = []
        parts = [(j,) for j in range(1, n)]
        ts = [q for q in (getattr(mt, "ts_src_x", None),) if q is not None and xa < q < xb]
        if ts:                                                # [v10.60] 박자표가 선을 끊은 것: 앞뒤 두 토막을 하나로(네버엔딩스토리 42마디)
            parts += [(i, j) for i in range(1, n) for j in range(1, n) if st[i][0] + st[i][2] + x0 < ts[0] and st[j][0] + x0 > ts[0]
                      and st[i][2] > 1.0 * il and st[j][2] > 0.8 * il]
        for js in parts:
            x, y = int(min(st[j][0] for j in js)), int(min(st[j][1] for j in js))
            w, h = int(max(st[j][0] + st[j][2] for j in js)) - x, int(max(st[j][1] + st[j][3] for j in js)) - y
            if w < 0.62 * (xb - xa) or h > 2.6 * il or h < 0.12 * il:
                continue
            comp = np.isin(lab[y:y + h, x:x + w], js) & (r[y:y + h, x:x + w] > 0)
            cs = comp.sum(0)
            on = np.flatnonzero(cs)
            if len(on) < (0.75 if len(js) == 1 else 0.5) * w or np.median(cs[on]) > 0.35 * il:
                continue
            cy = (comp * np.arange(h)[:, None]).sum(0)[on] / cs[on] + ya + y
            xs = on + x0 + x
            m_ = len(on) // 2
            s_ = max(2, len(on) // 10)
            yl, yr, ym = float(cy[:s_].mean()), float(cy[-s_:].mean()), float(np.median(cy[m_ - s_ // 2:m_ + s_ // 2 + 1]))
            if abs(ym - (yl + yr) / 2.0) < 0.1 * il or abs(yl - yr) > 0.8 * il:
                continue
            if fresh:                                         # 붙임줄이 하나도 없던 자리는 더 엄하게: 덜 지워진 오선이 아니라 정말 휜 선인가
                t_ = (xs - xs[0]) / max(1.0, float(xs[-1] - xs[0]))
                c2 = np.polyfit(t_, cy, 2)
                off = np.array([min(abs(q - g_) for g_ in grp[sn - 1]) for q in cy])
                if abs(c2[0]) / 4.0 < 0.22 * il or not 0.3 < -c2[1] / (2 * c2[0]) < 0.7 or np.abs(np.polyval(c2, t_) - cy).mean() > 0.07 * il \
                        or (off > 0.2 * il).mean() < 0.55 or len(on) < (0.85 if len(js) == 1 else 0.5) * w \
                        or np.percentile(cs[on], 90) > 0.4 * il or np.abs(np.polyval(c2, t_) - cy).max() > 0.24 * il:
                    continue
            v = [f(float(xs[m_])) for f in have]
            if any(q is not None and abs(q - ym) < 0.3 * il for q in v):
                continue                                      # 이미 그린 가닥
            c_ = (ym - 0.125 * (yl + yr)) / 0.75
            a_, b_ = float(xs[0]), float(xs[-1])
            cand.append(((a_, yl, a_ + 0.25 * (b_ - a_), c_, b_ - 0.25 * (b_ - a_), c_, b_, yr), (yl + yr) / 2.0, ym))
        new = []
        for (e, q) in miss:
            best = min(cand, key=lambda t: abs(t[1] - _cy(e)), default=None)
            if best is None or abs(best[1] - _cy(e)) > 2.6 * il:
                continue
            cand.remove(best)
            a = Arc(start=e, stop=q, kind="tie", above=best[2] < best[1])
            a.src_curve = tuple(float(v) for v in best[0])
            new.append(a)
        if not new:
            continue
        for a in new:                                         # 끊긴 뒤 토막만 따로 이음줄로 읽었던 것은 뺀다
            c = a.src_curve
            for o in list(score.arcs):
                d = getattr(o, "src_curve", None)
                if d and o.stop is a.stop and not any(o.start is e for e in A) and c[0] < min(d[0], d[6]) and max(d[0], d[6]) < c[6] + 0.5 * il and abs(_bez_y(c, (d[0] + d[6]) / 2.0) - (d[1] + d[7]) / 2.0) < il:
                    score.arcs.remove(o)
        score.arcs.extend(new)
        for a in new:
            a.start.tie_start, a.stop.tie_stop = True, True
        full = sorted(arcs + new, key=lambda a: _cy(a.start))
        cs = [getattr(a, "src_curve", None) for a in full]
        if all(cs) and len({id(a.start) for a in full}) == len(full):      # 가닥은 위에서부터 음 순서대로다
            for a, c in zip(full, sorted(cs, key=lambda c: c[1] + c[7] + (c[3] + c[5]))):
                a.src_curve = c
                a.above = c[3] < c[1]
        out.add(ms.number)
    return sorted(out)


def _bez_y(c, x):
    """곡선(3차)의 x 자리 높이."""
    lo, hi = 0.0, 1.0
    f = lambda t, i: (1 - t) ** 3 * c[i] + 3 * (1 - t) ** 2 * t * c[i + 2] + 3 * (1 - t) * t * t * c[i + 4] + t ** 3 * c[i + 6]
    for _ in range(24):
        mid = (lo + hi) / 2.0
        if f(mid, 0) < x:
            lo = mid
        else:
            hi = mid
    return f(lo, 1)


def move_tail_keys(score, staff_groups):
    """[v10.50] 줄 끝 마지막 마디선 뒤의 예고 조표를 그 마디에서 바뀐 것으로 읽은 것(귀로 2·7마디): 조표는 다음 줄 첫 마디부터 바뀐다.
    그 마디의 음높이도 원래 조표로 되돌린다. 반환: 마디들."""
    from score.model import _alter_map
    ms = sorted(score.measures, key=lambda m: m.number)
    out = []
    for i, m in enumerate(ms):
        k = getattr(m, "key_change", None)
        if k is None or i == 0 or (i + 1 < len(ms) and ms[i + 1].system == m.system) or ms[i - 1].system != m.system:
            continue
        grp = (staff_groups or {}).get(m.system) or []
        b = getattr(m, "_src_bounds", None)
        xs = (((getattr(score, "header_x", None) or {}).get(m.system) or {}).get(1) or {}).get("tail_key_xs")
        if not grp or not b or not xs or min(xs) < b[1] + 0.2 * _il(grp[0]):
            continue
        old = score.key_at(ms[i - 1].number)
        # 이 마디 머리에도 조표가 찍혀 있으면(♮♮ — 귀로 2마디) 이 마디의 조표는 그것이다
        il, own = _il(grp[0]), None
        x1 = min([e.src_bbox[0] for e in m.elements if e.src_bbox] or [b[0] + 6 * il])
        ks = [g for g in getattr(score, "_glyphs", None) or [] if g["key"] in ("sharp", "flat", "natural") and b[0] - 0.3 * il < g["x0"] and g["x1"] < min(x1, b[0] + 8 * il)
              and grp[0][0] - 1.6 * il < (g["y0"] + g["y1"]) / 2.0 < grp[0][4] + il]
        if ks and {g["key"] for g in ks} == {"natural"} and len(ks) == abs(old):
            own = 0
        elif ks and "natural" not in {g["key"] for g in ks} and len({g["key"] for g in ks}) == 1 and len(ks) >= 2:
            own = len(ks) if ks[0]["key"] == "sharp" else -len(ks)
        if own is not None:
            old = own
        if old == k:
            continue
        nx = ms[i + 1] if i + 1 < len(ms) else None
        if nx is not None and getattr(nx, "key_change", None) not in (None, k):
            continue
        a_new, a_old, seen = _alter_map(k), _alter_map(old), set()
        for e in sorted((e for e in m.elements if e.kind == "note"), key=lambda e: e.src_x or 0):
            key = (e.staff_no, e.step, e.octave)
            if e.accidental:
                seen.add(key)
            elif key not in seen and e.alter == a_new.get(e.step, 0):
                e.alter = a_old.get(e.step, 0)
        m.key_change = own
        if nx is not None:
            nx.key_change = k
        out.append(m.number)
    return out
